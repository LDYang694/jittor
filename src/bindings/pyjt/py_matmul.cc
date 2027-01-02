#include "bindings/pyjt/py_matmul.h"
#include "bindings/pyjt/py_converter.h"
#include "bindings/pyjt/py_compat_fast.h"
#include "bindings/pyjt/py_kernel_select.h"
#include "bindings/pyjt/py_module_call.h"
#include "bindings/pyjt/py_tensor_frontend.h"
#include "bindings/pyjt/fast/py_fast_internal.h"
#include "core/graph.h"
#include "core/var_holder.h"
#include "ops/composite/tape_op.h"
#include "ops/op_register.h"
#include "ops/backend_dispatch.h"
#include "runtime/device.h"
#include "runtime/graph_capture.h"
#include "type/nano_string.h"
#include <atomic>

namespace jittor {

EXTERN_LIB std::atomic<int32> saved_tensors_hooks_active_count;
DECLARE_FLAG(int, amp_reg);
DECLARE_FLAG(int, keep_graph);
DECLARE_RUNTIME_FLAG(bool, no_grad);

namespace {
auto make_cublas_batched_matmul =
    op_constructor<VarPtr, Var*, Var*, bool, bool, float>("cublas_batched_matmul");

struct MatmulPrecisionScope {
    int saved = amp_reg;
    explicit MatmulPrecisionScope(bool half_operands) {
        // Half operands keep their result dtype while the generic reduction
        // accumulates in float32, as in matrix._contraction_scope.
        if (half_operands) amp_reg &= ~(amp_prefer16 | amp_prefer_bfloat16);
        amp_reg |= amp_keep_reduce;
    }
    ~MatmulPrecisionScope() { amp_reg = saved; }
};
} // namespace

PyObject* matmul_contraction_call(PyObject* body, PyObject* fallback,
                                PyObject* a, PyObject* b) {
    if (!PyObject_TypeCheck(a, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(b, &PyjtVarHolder.ht_type)) {
        return PyObject_CallFunctionObjArgs(fallback, a, b, nullptr);
    }
    Var* av = GET_RAW_PTR(VarHolder, a)->var;
    Var* bv = GET_RAW_PTR(VarHolder, b)->var;
    const auto& as = av->shape;
    const auto& bs = bv->shape;
    bool valid = as.size() >= 2 && as.size() == bs.size()
        && as[as.size()-1] == bs[bs.size()-2];
    if (valid) for (uint i = 0; i + 2 < as.size(); ++i) {
        if (as[i] != bs[i] && as[i] != 1 && bs[i] != 1) {
            valid = false;
            break;
        }
    }
    if (!valid)
        return PyObject_CallFunctionObjArgs(fallback, a, b, nullptr);
    auto ad = av->dtype(), bd = bv->dtype();
    MatmulPrecisionScope scope((ad == ns_float16 || ad == ns_bfloat16)
                               && (bd == ns_float16 || bd == ns_bfloat16));
    // RAII also restores the caller's flags when a provider raises or makes
    // a nested matrix product. No result or execution graph is retained.
    return PyObject_CallFunctionObjArgs(body, a, b, nullptr);
}

PyObject* cublas_matmul_matching_batch(PyObject* a, PyObject* b,
                                      bool trans_a, bool trans_b, float alpha) {
    if (!runtime_flag_no_grad() || accelerator_backend_id() != BackendId::Cuda
            || !has_op("cublas_batched_matmul")
            || !PyObject_TypeCheck(a, &PyjtVarHolder.ht_type)
            || !PyObject_TypeCheck(b, &PyjtVarHolder.ht_type))
        Py_RETURN_NONE;
    auto* left = GET_RAW_PTR(VarHolder, a);
    auto* right = GET_RAW_PTR(VarHolder, b);
    const auto& as = left->var->shape;
    const auto& bs = right->var->shape;
    if (as.size() < 3 || as.size() != bs.size() || left->var->num < 0 || right->var->num < 0)
        Py_RETURN_NONE;
    for (uint i = 0; i + 2 < as.size(); ++i)
        if (as[i] != bs[i]) Py_RETURN_NONE;
    PyObject* values[] = {a, b};
    PyTensorFrontendScope scope(nullptr, values, 2);
    auto* av = left->grad_input();
    auto* bv = right->grad_input();
    return to_py_object<VarHolder*>(
        new VarHolder(make_cublas_batched_matmul(av, bv, trans_a, trans_b, alpha)));
}

PyObject* cublas_matmul_frontend(PyObject* a, PyObject* b,
                                PyObject* tensor_type, PyObject* provider) {
    if (!runtime_flag_no_grad() || amp_reg || graph_capture_active()
            || reinterpret_cast<PyObject*>(Py_TYPE(a)) != tensor_type
            || reinterpret_cast<PyObject*>(Py_TYPE(b)) != tensor_type
            || !PyObject_TypeCheck(a, &PyjtVarHolder.ht_type)
            || accelerator_backend_id() != BackendId::Cuda
            || !has_op("cublas_batched_matmul"))
        Py_RETURN_NONE;
    auto* left = GET_RAW_PTR(VarHolder, a);
    auto* right = GET_RAW_PTR(VarHolder, b);
    Var* av = left->var;
    Var* bv = right->var;
    if (av->dtype() != ns_float32 || bv->dtype() != ns_float32
            || !av->placement.explicit_backend || av->placement.device.backend != BackendId::Cuda
            || av->placement != bv->placement || av->num <= 0 || bv->num <= 0)
        Py_RETURN_NONE;
    const auto& as = av->shape;
    const auto& bs = bv->shape;
    const auto rank = as.size();
    if (rank < 3 || rank != bs.size() || as[rank - 1] != bs[rank - 2]) Py_RETURN_NONE;
    for (int i = 0; i + 2 < rank; ++i)
        if (as[i] != bs[i]) Py_RETURN_NONE;
    if (!kernel_selects_cublas("batched_matmul", provider, ns_float32)) {
        if (PyErr_Occurred()) return nullptr;
        Py_RETURN_NONE;
    }

    // Preserve the standard relay's interpretation of last-two-axis views
    // and the frontend's precision and result type.
    PyTensorFrontendScope frontend(Py_TYPE(a));
    MatmulPrecisionScope precision(false);
    if (auto product = try_masked_attention_value(av, bv))
        return to_py_object<VarHolder*>(new VarHolder(move(product)));
    unique_ptr<VarHolder> a_base, b_base;
    if (left->is_last2_transpose_view()) a_base.reset(left->transpose_view_base());
    if (right->is_last2_transpose_view()) b_base.reset(right->transpose_view_base());
    av = (a_base ? a_base.get() : left)->grad_input();
    bv = (b_base ? b_base.get() : right)->grad_input();
    return to_py_object<VarHolder*>(new VarHolder(
        make_cublas_batched_matmul(av, bv, bool(a_base), bool(b_base), 1.0f)));
}

// ============================================================================
// Unified C++ fast dispatch for torch.matmul, torch.bmm, Tensor.__matmul__,
// and F.linear (2D/3D/4D+, fp32/fp16/bf16, BOTH no_grad & grad).
// ============================================================================
namespace compat_fast_detail {

static auto make_cublas_mm =
    op_constructor<VarPtr, Var*, Var*, bool, bool, bool>("cublas_matmul");
static auto make_mm_binary =
    op_constructor<VarPtr, Var*, Var*, NanoString>("binary");
static auto make_mm_unary =
    op_constructor<VarPtr, Var*, NanoString>("unary");
static auto make_mm_tape =
    op_constructor<VarPtr, Var*>("tape");

namespace {

struct CublasMatmulVarPin {
    VarPtr ptr;
    CublasMatmulVarPin() = default;
    ~CublasMatmulVarPin() {
        if (ptr.ptr) unregister_native_var_root(ptr.ptr);
    }
    CublasMatmulVarPin(const CublasMatmulVarPin&) = delete;
    CublasMatmulVarPin& operator=(const CublasMatmulVarPin&) = delete;
    void reset(Var* v) {
        VarPtr next(v);
        if (next.ptr) register_native_var_root(next.ptr);
        Var* old = ptr.ptr;
        if (old) unregister_native_var_root(old);
        ptr = move(next);
    }
    Var* get() const { return ptr.ptr; }
};

inline bool cublas_var_needs_grad(const Var* v) {
    return v && !v->is_stop_grad() && !v->flag(VarFlags::_requires_grad_disabled);
}

inline void save_cublas_var_version(Tapes* tapes, Var* v) {
    if (!v) return;
    auto tok = v->storage_version_token();
    const uint64 ver = tok->value.load(std::memory_order_relaxed);
    for (auto& existing : tapes->saved_storage_versions) {
        if (existing.original_id == v->id) {
            existing.token = move(tok);
            existing.version = ver;
            return;
        }
    }
    tapes->saved_storage_versions.push_back({move(tok), ver, v->id});
}

inline Var* cast_cublas_if_needed(Var* v, NanoString dtype, VarPtr& hold) {
    if (v->dtype() == dtype) return v;
    hold = make_mm_unary(v, dtype);
    return hold.ptr;
}

inline VarPtr make_cublas_gemm(Var* a, Var* b, bool trans_a, bool trans_b, bool is_batched) {
    if (is_batched)
        return make_cublas_batched_matmul(a, b, trans_a, trans_b, 1.0f);
    return make_cublas_mm(a, b, trans_a, trans_b, false);
}

struct CublasMatmulAdjointState {
    Var* view_raw = nullptr;
    CublasMatmulVarPin live_operand;
    CublasMatmulVarPin base;
    NanoString prod_dtype;
    TensorPlacement placement;
    bool is_batched = false;
    explicit CublasMatmulAdjointState(NanoString dt) : prod_dtype(dt) {}
};

struct CublasMatmulGradState {
    Var* a_raw = nullptr;
    Var* b_raw = nullptr;
    CublasMatmulVarPin aa;
    CublasMatmulVarPin bb;
    NanoString prod_dtype;
    TensorPlacement placement;
    bool trans_a = false;
    bool trans_b = false;
    bool wants_da = false;
    bool wants_db = false;
    bool is_batched = false;
    explicit CublasMatmulGradState(NanoString dt) : prod_dtype(dt) {}
};

VarPtr wrap_cublas_adjoint_b_t(Var* da, Var* g, Var* b, Var* bb,
                               const TensorPlacement& placement, bool is_batched) {
    // da = g @ b^T = g @ bb (where b = bb^T).
    auto st = std::make_shared<CublasMatmulAdjointState>(da->dtype());
    st->view_raw = b;
    st->live_operand.reset(g);
    st->base.reset(bb);
    st->placement = placement;
    st->is_batched = is_batched;

    VarPtr taped_ptr = make_mm_tape(da);
    VarHolder taped_h(taped_ptr.ptr);
    GradCallback cb(
        [st](int, Var** douts, int, VarPtr* dins) {
            TensorPlacementScope place(st->placement);
            MatmulPrecisionScope precision(
                st->prod_dtype == ns_float16 || st->prod_dtype == ns_bfloat16);
            VarPtr h_cast;
            Var* h = cast_cublas_if_needed(douts[0], st->prod_dtype, h_cast);
            if (cublas_var_needs_grad(st->live_operand.get())) {
                // d(g) = h @ b = h @ bb^T
                dins[0] = make_cublas_gemm(h, st->base.get(), false, true, st->is_batched);
            }
            if (cublas_var_needs_grad(st->view_raw)) {
                // d(b) = h^T @ g
                dins[1] = make_cublas_gemm(h, st->live_operand.get(), true, false, st->is_batched);
            }
        },
        []() {});
    auto* tapes = new Tapes(vector<Var*>{g, b}, &taped_h, move(cb));
    if (!runtime_flag_no_grad()) {
        save_cublas_var_version(tapes, g);
        save_cublas_var_version(tapes, bb);
        if (b != bb) save_cublas_var_version(tapes, b);
    }
    return taped_ptr;
}

VarPtr wrap_cublas_adjoint_a_t(Var* db, Var* a, Var* aa, Var* g,
                               const TensorPlacement& placement, bool is_batched) {
    // db = a^T @ g = aa @ g (where a = aa^T).
    auto st = std::make_shared<CublasMatmulAdjointState>(db->dtype());
    st->view_raw = a;
    st->live_operand.reset(g);
    st->base.reset(aa);
    st->placement = placement;
    st->is_batched = is_batched;

    VarPtr taped_ptr = make_mm_tape(db);
    VarHolder taped_h(taped_ptr.ptr);
    GradCallback cb(
        [st](int, Var** douts, int, VarPtr* dins) {
            TensorPlacementScope place(st->placement);
            MatmulPrecisionScope precision(
                st->prod_dtype == ns_float16 || st->prod_dtype == ns_bfloat16);
            VarPtr h_cast;
            Var* h = cast_cublas_if_needed(douts[0], st->prod_dtype, h_cast);
            if (cublas_var_needs_grad(st->view_raw)) {
                // d(a) = g @ h^T
                dins[0] = make_cublas_gemm(st->live_operand.get(), h, false, true, st->is_batched);
            }
            if (cublas_var_needs_grad(st->live_operand.get())) {
                // d(g) = a @ h = aa^T @ h
                dins[1] = make_cublas_gemm(st->base.get(), h, true, false, st->is_batched);
            }
        },
        []() {});
    auto* tapes = new Tapes(vector<Var*>{a, g}, &taped_h, move(cb));
    if (!runtime_flag_no_grad()) {
        save_cublas_var_version(tapes, aa);
        if (a != aa) save_cublas_var_version(tapes, a);
        save_cublas_var_version(tapes, g);
    }
    return taped_ptr;
}

PyObject* finish_cublas_matmul_with_transposes(
    VarHolder* left, VarHolder* right, NanoString dt, int rank,
    const TensorPlacement& placement, int device_id,
    bool ng, bool is_batched) {
    // Under active saved_tensors_hooks, keep the native cuBLAS op directly on
    // the caller's operands (without a Tapes wrapper) so Op-level pack/unpack
    // hooks observe and transform saved tensors during backward.
    const bool peel_ok = ng
        || saved_tensors_hooks_active_count.load(std::memory_order_relaxed) == 0;
    const bool ta = peel_ok && left->is_last2_transpose_view();
    const bool tb = peel_ok && right->is_last2_transpose_view();
    if (!ta && !tb) {
        return to_py_object<VarHolder*>(new VarHolder(
            make_cublas_gemm(left->grad_input(), right->grad_input(), false, false, is_batched)));
    }
    if (ng) {
        unique_ptr<VarHolder> a_base, b_base;
        if (ta) a_base.reset(left->transpose_view_base());
        if (tb) b_base.reset(right->transpose_view_base());
        Var* lhs = (a_base ? a_base.get() : left)->grad_input();
        Var* rhs = (b_base ? b_base.get() : right)->grad_input();
        return to_py_object<VarHolder*>(new VarHolder(
            make_cublas_gemm(lhs, rhs, ta, tb, is_batched)));
    }
    if (left->has_conj_in_view() || right->has_conj_in_view())
        return nullptr;
    Var* a_in = left->grad_input();
    Var* b_in = right->grad_input();
    if (!a_in || !b_in
            || a_in->flag(VarFlags::_inference_tensor)
            || b_in->flag(VarFlags::_inference_tensor))
        return nullptr;
    unique_ptr<VarHolder> a_base, b_base;
    if (ta) a_base.reset(left->transpose_view_base());
    if (tb) b_base.reset(right->transpose_view_base());
    Var* lhs = a_base ? a_base->grad_input() : a_in;
    Var* rhs = b_base ? b_base->grad_input() : b_in;
    if (!lhs || !rhs
            || a_in->dtype() != dt || b_in->dtype() != dt
            || lhs->dtype() != dt || rhs->dtype() != dt
            || lhs->placement != placement || rhs->placement != placement
            || lhs->device_id != device_id || rhs->device_id != device_id
            || static_cast<int>(a_in->shape.size()) != rank
            || static_cast<int>(b_in->shape.size()) != rank
            || static_cast<int>(lhs->shape.size()) != rank
            || static_cast<int>(rhs->shape.size()) != rank)
        return nullptr;
    for (int i = 0; i + 2 < rank; ++i) {
        if (a_in->shape[i] != b_in->shape[i]
                || a_in->shape[i] != lhs->shape[i]
                || b_in->shape[i] != rhs->shape[i])
            return nullptr;
    }
    if (ta) {
        if (a_in->shape[rank - 2] != lhs->shape[rank - 1]
                || a_in->shape[rank - 1] != lhs->shape[rank - 2])
            return nullptr;
    } else if (a_in != lhs) {
        return nullptr;
    }
    if (tb) {
        if (b_in->shape[rank - 2] != rhs->shape[rank - 1]
                || b_in->shape[rank - 1] != rhs->shape[rank - 2])
            return nullptr;
    } else if (b_in != rhs) {
        return nullptr;
    }
    if (a_in->shape[rank - 1] != b_in->shape[rank - 2]) return nullptr;
    // Preserve batched slice matmul grouping for large transposed 2D slices.
    if (!is_batched && !ta && tb
            && a_in->shape[0] >= 64 && a_in->shape[1] >= 128 && b_in->shape[1] >= 128
            && !rhs->is_finished() && rhs->input() && rhs->input()->is_op(op_ids::getitem()))
        return nullptr;

    VarPtr prod = make_cublas_gemm(lhs, rhs, ta, tb, is_batched);
    const bool wants_da = !a_in->is_stop_grad();
    const bool wants_db = !b_in->is_stop_grad();
    if ((!ta || !wants_da) && (!tb || !wants_db)) {
        return to_py_object<VarHolder*>(new VarHolder(move(prod)));
    }
    auto st = std::make_shared<CublasMatmulGradState>(prod->dtype());
    st->a_raw = a_in;
    st->b_raw = b_in;
    if (wants_db) st->aa.reset(lhs);
    if (wants_da) st->bb.reset(rhs);
    st->placement = placement;
    st->trans_a = ta;
    st->trans_b = tb;
    st->wants_da = wants_da;
    st->wants_db = wants_db;
    st->is_batched = is_batched;

    unique_ptr<VarHolder> taped(new VarHolder(make_mm_tape(prod.ptr)));
    GradCallback cb(
        [st](int, Var** douts, int, VarPtr* dins) {
            TensorPlacementScope place(st->placement);
            MatmulPrecisionScope precision(
                st->prod_dtype == ns_float16 || st->prod_dtype == ns_bfloat16);
            VarPtr g_cast;
            Var* g = cast_cublas_if_needed(douts[0], st->prod_dtype, g_cast);
            if (st->wants_da && cublas_var_needs_grad(st->a_raw)) {
                if (st->trans_b) {
                    VarPtr da = make_cublas_gemm(g, st->bb.get(), false, false, st->is_batched);
                    if (!runtime_flag_no_grad() && cublas_var_needs_grad(st->b_raw)) {
                        da = wrap_cublas_adjoint_b_t(
                            da.ptr, g, st->b_raw, st->bb.get(), st->placement, st->is_batched);
                    }
                    dins[0] = move(da);
                } else {
                    dins[0] = make_cublas_gemm(g, st->bb.get(), false, true, st->is_batched);
                }
            }
            if (st->wants_db && cublas_var_needs_grad(st->b_raw)) {
                if (st->trans_a) {
                    VarPtr db = make_cublas_gemm(st->aa.get(), g, false, false, st->is_batched);
                    if (!runtime_flag_no_grad() && cublas_var_needs_grad(st->a_raw)) {
                        db = wrap_cublas_adjoint_a_t(
                            db.ptr, st->a_raw, st->aa.get(), g, st->placement, st->is_batched);
                    }
                    dins[1] = move(db);
                } else {
                    dins[1] = make_cublas_gemm(st->aa.get(), g, true, false, st->is_batched);
                }
            }
        },
        []() {});
    auto* tapes = new Tapes(vector<Var*>{a_in, b_in}, taped.get(), move(cb));
    if (wants_db) {
        save_cublas_var_version(tapes, lhs);
        if (ta) save_cublas_var_version(tapes, a_in);
    }
    if (wants_da) {
        save_cublas_var_version(tapes, rhs);
        if (tb) save_cublas_var_version(tapes, b_in);
    }
    return to_py_object<VarHolder*>(taped.release());
}

} // namespace

thread_local int g_tf_disabled_depth = 0;

enum class ParamClass : uint8_t {
    NotParamSubclass = 0, // Not a subtype of param_type
    PlainDisabled = 1,    // Statically verified: no __torch_dispatch__, __torch_function__ disabled (or exact param_type)
    ActiveTFOnly = 2,     // Statically verified: no __torch_dispatch__, active static __torch_function__ (tp != param_type)
    NeedsPython = 3,      // Has __torch_dispatch__, dynamic descriptor, or custom metaclass -> defer without __get__ in C++
};

static PyObject* resolve_dispatch_linear_fallback() {
    static PyObject* cached = nullptr;
    if (cached) return cached;
    static PyObject* k_mod = PyUnicode_InternFromString("jittor.compat.torch.wrapper_subclass");
    static PyObject* k_attr = PyUnicode_InternFromString("dispatch_linear_fallback");
    PyObject* mods = PyImport_GetModuleDict();
    if (mods && k_mod && k_attr) {
        PyObject* mod = PyDict_GetItem(mods, k_mod);
        if (!mod) {
            mod = PyImport_Import(k_mod);
            if (!mod) {
                PyErr_Clear();
                return nullptr;
            }
            PyObject* fn = PyObject_GetAttr(mod, k_attr);
            Py_DECREF(mod);
            if (fn) {
                cached = fn;
                return cached;
            }
            PyErr_Clear();
            return nullptr;
        }
        PyObject* fn = PyObject_GetAttr(mod, k_attr);
        if (fn) {
            cached = fn;
            return cached;
        }
        PyErr_Clear();
    }
    return nullptr;
}

// Classify `tp` (exact `param_type` or a subclass) via the unified cached
// `tensor_type_dispatch_info()` classifier, preserving exact `nn.Parameter`
// __torch_function__ exemption and `ActiveTFOnly` trampoline semantics.
static ParamClass classify_param_subclass(PyTypeObject* tp, PyTypeObject* param_type) {
    if (!param_type || !PyType_IsSubtype(tp, param_type)) {
        return ParamClass::NotParamSubclass;
    }
    const TensorTypeDispatchInfo info = tensor_type_dispatch_info(tp);
    if (!info.has_ordinary_meta_lookup() || !info.has_no_torch_dispatch()) {
        return ParamClass::NeedsPython;
    }
    if (tp == param_type) {
        // Exact nn.Parameter never participates in __torch_function__
        // (matching PyTorch 2.11), even if nn.Parameter.__torch_function__
        // is mutated; inheriting subclasses still inspect info.tf below.
        return ParamClass::PlainDisabled;
    }
    switch (info.tf) {
        case TorchHookKind::Absent:
        case TorchHookKind::Disabled:
            return ParamClass::PlainDisabled;
        case TorchHookKind::ActiveStatic:
        case TorchHookKind::CanonicalTensorDefault:
            return ParamClass::ActiveTFOnly;
        case TorchHookKind::Dynamic:
        default:
            return ParamClass::NeedsPython;
    }
}

inline bool is_plain_mm_var(PyObject* obj, PyObject* tensor_type, PyObject* param_type,
                            bool allow_disabled_tf = false) {
    PyTypeObject* tp = Py_TYPE(obj);
    if (tp == reinterpret_cast<PyTypeObject*>(tensor_type)) {
        const TensorTypeDispatchInfo info = tensor_type_dispatch_info(tp);
        if (!info.has_ordinary_meta_lookup() || !info.has_no_torch_dispatch()) return false;
        if (info.has_disabled_or_default_torch_function()) return true;
        return allow_disabled_tf && g_tf_disabled_depth > 0
            && info.tf == TorchHookKind::ActiveStatic;
    }
    if (param_type && param_type != Py_None) {
        auto* pt = reinterpret_cast<PyTypeObject*>(param_type);
        ParamClass cls = classify_param_subclass(tp, pt);
        if (cls == ParamClass::PlainDisabled) return true;
        if (cls == ParamClass::ActiveTFOnly) {
            return allow_disabled_tf && g_tf_disabled_depth > 0;
        }
    }
    return false;
}

inline bool is_gemm_dtype(NanoString dt) {
    return dt == ns_float32 || dt == ns_float16 || dt == ns_bfloat16;
}

static bool has_custom_op_dispatch(PyObject* obj) {
    static PyObject* k_dispatch = PyUnicode_InternFromString("_jt_op_dispatch");
    static PyObject* k_batched_slice = PyUnicode_InternFromString("_jt_batched_slice");
    PyObject** dict = _PyObject_GetDictPtr(obj);
    if (!dict || !*dict || PyDict_GET_SIZE(*dict) == 0) return false;
    return PyDict_GetItem(*dict, k_dispatch) != nullptr
        || PyDict_GetItem(*dict, k_batched_slice) != nullptr;
}

PyObject* fast_matmul_dispatch(PyObject* a, PyObject* b, bool is_bmm,
                               PyObject* tensor_type, PyObject* param_type,
                               PyObject* autocast_order, uint64 thread_id,
                               PyObject* cublas_matmul_provider,
                               PyObject* cublas_bmm_provider) {
    const BackendId accel_backend = accelerator_backend_id();
    if (amp_reg || graph_capture_active() || keep_graph == 2
            || (accel_backend != BackendId::Cuda && accel_backend != BackendId::Acl)
            || (accel_backend == BackendId::Acl && !runtime_use_cuda())
            || !autocast_order
            || PyThreadState_GetID(PyThreadState_Get()) != thread_id
            || PyList_GET_SIZE(autocast_order) != 0
            || !is_plain_mm_var(a, tensor_type, param_type)
            || !is_plain_mm_var(b, tensor_type, param_type)
            || has_blocking_torch_wrapper_state(a)
            || has_blocking_torch_wrapper_state(b))
        return nullptr;

    if (accel_backend == BackendId::Acl) {
        return acl_eager_matmul_fast(a, b, is_bmm, tensor_type);
    }

    auto* left = GET_RAW_PTR(VarHolder, a);
    auto* right = GET_RAW_PTR(VarHolder, b);
    Var* av = left->var;
    Var* bv = right->var;
    const NanoString dt = av->dtype();
    if (!is_gemm_dtype(dt) || bv->dtype() != dt
            || !av->placement.explicit_backend || av->placement.device.backend != BackendId::Cuda
            || av->placement != bv->placement || av->device_id != bv->device_id
            || av->num <= 0 || bv->num <= 0)
        return nullptr;

    const auto& as = av->shape;
    const auto& bs = bv->shape;
    const int rank = static_cast<int>(as.size());
    if (rank != static_cast<int>(bs.size())) return nullptr;
    if (is_bmm) {
        if (rank != 3) return nullptr;
    } else {
        if (rank < 2) return nullptr;
    }
    if (as[rank - 1] != bs[rank - 2]) return nullptr;

    if (rank == 2) {
        if (!has_op("cublas_matmul") || !cublas_matmul_provider || cublas_matmul_provider == Py_None)
            return nullptr;
        // Preserve batched slice matmul grouping for large 2D slices
        if (as[0] >= 64 && as[1] >= 128 && bs[1] >= 128) {
            if (has_custom_op_dispatch(b)) return nullptr;
            if (!bv->is_finished() && bv->input() && bv->input()->is_op(op_ids::getitem()))
                return nullptr;
        }
        if (!kernel_selects_cublas("matmul", cublas_matmul_provider, dt)) {
            if (PyErr_Occurred()) return nullptr;
            return nullptr;
        }
        const bool ng = runtime_flag_no_grad();
        PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(tensor_type));
        TensorPlacementScope place(av->placement);
        MatmulPrecisionScope precision(dt == ns_float16 || dt == ns_bfloat16);
        return finish_cublas_matmul_with_transposes(
            left, right, dt, 2, av->placement, av->device_id, ng, /*is_batched=*/false);
    }

    // rank >= 3: matching batch dimensions
    for (int i = 0; i + 2 < rank; ++i) {
        if (as[i] != bs[i]) return nullptr;
    }
    if (!has_op("cublas_batched_matmul") || !cublas_bmm_provider || cublas_bmm_provider == Py_None)
        return nullptr;
    if (!kernel_selects_cublas("batched_matmul", cublas_bmm_provider, dt)) {
        if (PyErr_Occurred()) return nullptr;
        return nullptr;
    }
    const bool ng = runtime_flag_no_grad();
    if (ng && rank == 3 && !left->is_last2_transpose_view() && !right->is_last2_transpose_view()
            && av->is_finished() && bv->is_finished()) {
        if (auto direct_bmm = lookup_cuda_bmm_direct_dispatch()) {
            PyObject* direct = direct_bmm(a, b, tensor_type);
            if (direct || PyErr_Occurred()) return direct;
            // direct_bmm drains deferred Python releases; re-fetch and revalidate
            // Var pointers and shapes before falling back to lazy cuBLAS BMM.
            if (has_blocking_torch_wrapper_state(a) || has_blocking_torch_wrapper_state(b))
                return nullptr;
            av = left->var;
            bv = right->var;
            if (!av || !bv || av->dtype() != dt || bv->dtype() != dt
                    || !av->placement.explicit_backend
                    || av->placement.device.backend != BackendId::Cuda
                    || av->placement != bv->placement || av->device_id != bv->device_id
                    || av->num <= 0 || bv->num <= 0
                    || av->shape.size() != 3 || bv->shape.size() != 3
                    || av->shape[0] != bv->shape[0] || av->shape[2] != bv->shape[1])
                return nullptr;
        }
    }
    PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(tensor_type));
    TensorPlacementScope place(av->placement);
    MatmulPrecisionScope precision(dt == ns_float16 || dt == ns_bfloat16);
    if (ng && dt == ns_float32) {
        if (auto product = try_masked_attention_value(av, bv))
            return to_py_object<VarHolder*>(new VarHolder(move(product)));
    }
    return finish_cublas_matmul_with_transposes(
        left, right, dt, rank, av->placement, av->device_id, ng, /*is_batched=*/true);
}

} // namespace compat_fast_detail

namespace {

struct NullablePyRef {
    PyObject* obj = nullptr;
    explicit NullablePyRef(PyObject* p = nullptr) : obj(p) {}
    ~NullablePyRef() { Py_XDECREF(obj); }
    NullablePyRef(const NullablePyRef&) = delete;
    NullablePyRef& operator=(const NullablePyRef&) = delete;
    PyObject* release() { PyObject* p = obj; obj = nullptr; return p; }
};

static PyObject* lin_kw_bias = nullptr;
static PyObject* tmm_fallback = nullptr;
static PyObject* tmm_tensor_type = nullptr;
static PyObject* tmm_param_type = nullptr;
static PyObject* tmm_autocast_order = nullptr;
static PyObject* tmm_mm_prov = nullptr;
static PyObject* tmm_bmm_prov = nullptr;
static uint64 tmm_thread_id = 0;

inline void tmm_replace_ref(PyObject*& slot, PyObject* val) {
    Py_XINCREF(val);
    Py_XDECREF(slot);
    slot = val;
}

PyObject* fast_tensor_matmul_method(PyObject* self, PyObject* const* args,
                                    Py_ssize_t n, PyObject* kwnames) {
    try {
        if (!torch_dispatch_mode_active && n == 1 && !kwnames) {
            GraphEntryScope entry{true};
            PyObject* out = compat_fast_detail::fast_matmul_dispatch(
                self, args[0], false, tmm_tensor_type, tmm_param_type,
                tmm_autocast_order, tmm_thread_id, tmm_mm_prov, tmm_bmm_prov);
            if (out || PyErr_Occurred()) return out;
        }
        Py_ssize_t total = n + (kwnames ? PyTuple_GET_SIZE(kwnames) : 0);
        PyObject* stack_buf[8];
        vector<PyObject*> heap_buf;
        PyObject** argv = stack_buf;
        if (total + 1 > 8) {
            heap_buf.resize(total + 1);
            argv = heap_buf.data();
        }
        argv[0] = self;
        for (Py_ssize_t i = 0; i < total; ++i) argv[i + 1] = args[i];
        return PyObject_Vectorcall(tmm_fallback, argv, static_cast<size_t>(n + 1), kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in __matmul__");
        return nullptr;
    }
}

PyObject* fast_linear_call(PyObject* self_obj, PyObject* const* args,
                           size_t nargsf, PyObject* kwnames) {
    try {
    auto* fn = reinterpret_cast<compat_fast_detail::PyjtFastFuncObject*>(self_obj);
    Py_ssize_t n = PyVectorcall_NARGS(nargsf);
    PyObject* fallback = fn->fallback;
    if (PREDICT_BRANCH_NOT_TAKEN(torch_dispatch_mode_active))
        return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
    PyObject* ttype = fn->tensor_type;
    PyObject* ptype = fn->param_type;
    PyObject* ac = fn->autocast_order;
    uint64 tid = fn->tid;
    PyObject* mm_prov = fn->extra;
    PyObject* lt_header = fn->extra2;
    PyObject* lt_source = fn->extra3;

    PyObject* x_obj = nullptr;
    PyObject* w_obj = nullptr;
    PyObject* b_obj = Py_None;
    bool args_ok = false;
    if ((!kwnames)) {
        if (n == 2) { x_obj = args[0]; w_obj = args[1]; args_ok = true; }
        else if (n == 3) { x_obj = args[0]; w_obj = args[1]; b_obj = args[2]; args_ok = true; }
    } else if (n == 2 && PyTuple_GET_SIZE(kwnames) == 1) {
        if (!lin_kw_bias) lin_kw_bias = PyUnicode_InternFromString("bias");
        if (PyTuple_GET_ITEM(kwnames, 0) == lin_kw_bias) {
            x_obj = args[0]; w_obj = args[1]; b_obj = args[2]; args_ok = true;
        }
    }

    PyTypeObject* t_tp = reinterpret_cast<PyTypeObject*>(ttype);
    PyTypeObject* p_tp = (ptype && ptype != Py_None)
        ? reinterpret_cast<PyTypeObject*>(ptype) : nullptr;

    auto get_self_fn = [&]() -> PyObject* {
        return self_obj;
    };

    // Path 1: Fast C++ single-handler __torch_function__ trampoline for static
    // Parameter subclasses (e.g. vLLM BasevLLMParameter) when x is plain Tensor,
    // b is non-participating or same subclass, and dispatch is active.
    if (args_ok && !kwnames && compat_fast_detail::g_tf_disabled_depth == 0
            && p_tp
            && compat_fast_detail::is_plain_mm_var(x_obj, ttype, nullptr, false)
            && Py_TYPE(x_obj) == t_tp
            && Py_TYPE(w_obj) != t_tp
            && Py_TYPE(w_obj) != p_tp
            && !compat_fast_detail::has_blocking_torch_wrapper_state(x_obj)
            && !compat_fast_detail::has_blocking_torch_wrapper_state(w_obj)
            && !compat_fast_detail::has_custom_op_dispatch(x_obj)
            && !compat_fast_detail::has_custom_op_dispatch(w_obj)) {
        auto* w_tp = Py_TYPE(w_obj);
        auto w_cls = compat_fast_detail::classify_param_subclass(w_tp, p_tp);
        bool b_single_participant = (b_obj == Py_None
            || Py_TYPE(b_obj) == t_tp
            || Py_TYPE(b_obj) == w_tp
            || compat_fast_detail::classify_param_subclass(Py_TYPE(b_obj), p_tp)
                == compat_fast_detail::ParamClass::PlainDisabled);
        if (w_cls == compat_fast_detail::ParamClass::ActiveTFOnly
                && b_single_participant
                && (b_obj == Py_None
                    || (!compat_fast_detail::has_blocking_torch_wrapper_state(b_obj)
                        && !compat_fast_detail::has_custom_op_dispatch(b_obj)))) {
            PyObject* self_fn = get_self_fn();
            if (self_fn != Py_None) {
                Py_INCREF(self_fn);
                PyObjHolder self_hold(self_fn);
                static PyObject* k_tf = PyUnicode_InternFromString("__torch_function__");
                NullablePyRef tf_fn(PyObject_GetAttr(reinterpret_cast<PyObject*>(w_tp), k_tf));
                if (!tf_fn.obj) {
                    if (PyErr_ExceptionMatches(PyExc_AttributeError)) {
                        PyErr_Clear();
                    } else {
                        return nullptr;
                    }
                } else if (tf_fn.obj != Py_None) {
                    // PyTorch 2.11 passes only participating override types.
                    NullablePyRef types_tup(PyTuple_Pack(1, reinterpret_cast<PyObject*>(w_tp)));
                    NullablePyRef call_args(
                        (n == 2)
                            ? PyTuple_Pack(2, x_obj, w_obj)
                            : PyTuple_Pack(3, x_obj, w_obj, b_obj));
                    NullablePyRef empty_kw(PyDict_New());
                    if (!types_tup.obj || !call_args.obj || !empty_kw.obj) {
                        return nullptr;
                    }
                    PyObject* vargs[4] = {self_hold.obj, types_tup.obj, call_args.obj, empty_kw.obj};
                    PyObject* res = PyObject_Vectorcall(tf_fn.obj, vargs, 4, nullptr);
                    if (!res) return nullptr;
                    if (res != Py_NotImplemented) return res;
                    Py_DECREF(res);
                    NullablePyRef types_list(PySequence_List(types_tup.obj));
                    if (types_list.obj) {
                        PyErr_Format(
                            PyExc_TypeError,
                            "no implementation found for 'torch._C._nn.linear' on types that implement __torch_function__: %R",
                            types_list.obj);
                    }
                    return nullptr;
                }
            }
        }
    }

    // Path 2: Fast C++ CUDA GEMM for plain Tensor, exact Parameter, PlainDisabled
    // subclasses, and re-entrant ActiveTFOnly subclasses when TF is disabled.
    if (args_ok && !amp_reg && !graph_capture_active() && keep_graph == 0
            && !is_parallel_linear_scope_active()
            && accelerator_backend_id() == BackendId::Cuda
            && PyThreadState_GetID(PyThreadState_Get()) == tid
            && PyList_GET_SIZE(ac) == 0
            && compat_fast_detail::is_plain_mm_var(x_obj, ttype, ptype, true)
            && compat_fast_detail::is_plain_mm_var(w_obj, ttype, ptype, true)
            && (b_obj == Py_None
                || compat_fast_detail::is_plain_mm_var(b_obj, ttype, ptype, true))
            && !compat_fast_detail::has_blocking_torch_wrapper_state(x_obj)
            && !compat_fast_detail::has_blocking_torch_wrapper_state(w_obj)
            && !compat_fast_detail::has_custom_op_dispatch(x_obj)
            && !compat_fast_detail::has_custom_op_dispatch(w_obj)
            && (b_obj == Py_None
                || (!compat_fast_detail::has_blocking_torch_wrapper_state(b_obj)
                    && !compat_fast_detail::has_custom_op_dispatch(b_obj)))) {
        try {
            GraphEntryScope entry{true};
            auto* xh = GET_RAW_PTR(VarHolder, x_obj);
            auto* wh = GET_RAW_PTR(VarHolder, w_obj);
            Var* xv = xh->var;
            Var* wv = wh->var;
            const NanoString dt = xv->dtype();
            const int xrank = static_cast<int>(xv->shape.size());
            const bool has_bias = (b_obj != Py_None);
            VarHolder* bh = has_bias ? GET_RAW_PTR(VarHolder, b_obj) : nullptr;
            Var* bv = bh ? bh->var : nullptr;
            if (compat_fast_detail::is_gemm_dtype(dt) && wv->dtype() == dt
                    && (!has_bias || bv->dtype() == dt)
                    && xrank >= 2 && wv->shape.size() == 2
                    && xv->shape[xrank - 1] == wv->shape[1]
                    && (!has_bias || (bv->shape.size() == 1 && bv->shape[0] == wv->shape[0]))
                    && xv->num > 0 && wv->num > 0
                    && xv->placement.explicit_backend && xv->placement.device.backend == BackendId::Cuda
                    && xv->placement == wv->placement && xv->device_id == wv->device_id
                    && (!has_bias || (bv->placement == xv->placement && bv->device_id == xv->device_id))
                    && has_op("cublas_matmul")
                    && mm_prov != Py_None
                    && kernel_selects_cublas("matmul", mm_prov, dt)) {
                const bool ng = runtime_flag_no_grad();
                const int64 cin = wv->shape[1];
                const int64 cout = wv->shape[0];
                const int64 rows = xv->num / cin;
                if (!has_bias) {
                    // Decode GEMV fast path for rows<=4 FP16/BF16 inference
                    if (ng && (dt == ns_float16 || dt == ns_bfloat16)
                            && xv->is_contiguous() && wv->is_contiguous()) {
                        PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                        TensorPlacementScope place(xv->placement);
                        if (auto out = cuda_inference_row_linear(xv, wv))
                            return to_py_object<VarHolder*>(new VarHolder(move(out)));
                    }
                    // Large training products defer to lt_linear_train_cuda tuning
                    // (matching _MIN_PRODUCT_FP32 / _MIN_PRODUCT_BF16_NO_BIAS / _MIN_PRODUCT).
                    const double no_bias_lt_floor = (dt == ns_float32)
                        ? double(int64(1) << 32)
                        : (dt == ns_bfloat16
                            ? double(int64(1) << 33)
                            : double(int64(1) << 28));
                    if (ng || rows < 1024 || double(rows) * cout * cin < no_bias_lt_floor) {
                        PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                        TensorPlacementScope place(xv->placement);
                        MatmulPrecisionScope precision(dt == ns_float16 || dt == ns_bfloat16);
                        Var* xg = xh->grad_input();
                        Var* wg = wh->grad_input();
                        return to_py_object<VarHolder*>(new VarHolder(
                            compat_fast_detail::make_cublas_mm(xg, wg, false, true, false)));
                    }
                } else {
                    // Bias linear
                    if (ng && xv->is_contiguous() && wv->is_contiguous() && bv->is_contiguous()) {
                        PyObject* out = compat_fast_detail::build_lt_linear_inference_shared(
                            x_obj, w_obj, b_obj, lt_header, lt_source);
                        // None signals invalidated operands after a Python source
                        // callback. A plain decline can still use the generic GEMM.
                        if (out == Py_None) {
                            Py_DECREF(out);
                            return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
                        }
                        if (out || PyErr_Occurred()) return out;
                        // A declined BF16 inference shortcut may have a custom provider.
                        if (dt == ns_bfloat16)
                            return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
                    }
                    // General bias linear (fp32/fp16/bf16, both no_grad & grad, preserving 1-rounding bf16 accumulator!)
                    const double bias_lt_floor = (dt == ns_float32)
                        ? double(int64(1) << 32)
                        : double(int64(1) << 28);
                    if ((ng || rows < 1024 || double(rows) * cout * cin < bias_lt_floor)
                            && xv->is_contiguous() && wv->is_contiguous() && bv->is_contiguous()) {
                        PyTensorFrontendScope frontend(reinterpret_cast<PyTypeObject*>(ttype));
                        TensorPlacementScope place(xv->placement);
                        MatmulPrecisionScope precision(dt == ns_float16 || dt == ns_bfloat16);
                        Var* xg = xh->grad_input();
                        Var* wg = wh->grad_input();
                        Var* bg = bh->grad_input();
                        if (dt == ns_bfloat16) {
                            // Exact 1-rounding BF16 accumulator matching _linear_bias_accumulator:
                            // (cublas_matmul(x, w, False, True, fp32_output=True) + bias.float32()).cast(bf16)
                            VarPtr prod = compat_fast_detail::make_cublas_mm(xg, wg, false, true, true);
                            VarPtr bf32 = compat_fast_detail::make_mm_unary(bg, ns_float32);
                            VarPtr sum = compat_fast_detail::make_mm_binary(prod.ptr, bf32.ptr, ns_add);
                            VarPtr out = compat_fast_detail::make_mm_unary(sum.ptr, ns_bfloat16);
                            return to_py_object<VarHolder*>(new VarHolder(move(out)));
                        }
                        if (!ng && use_cublas_training_bias(dt, rows, cin, cout)) {
                            static auto make_biased_mm = op_constructor<VarPtr, Var*, Var*, bool, bool, bool, Var*>("cublas_matmul");
                            return to_py_object<VarHolder*>(new VarHolder(
                                make_biased_mm(xg, wg, false, true, false, bg)));
                        }
                        VarPtr prod = compat_fast_detail::make_cublas_mm(xg, wg, false, true, false);
                        VarPtr out = compat_fast_detail::make_mm_binary(prod.ptr, bg, ns_add);
                        return to_py_object<VarHolder*>(new VarHolder(move(out)));
                    }
                }
            }
        } catch (const std::exception& error) {
            if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
            return nullptr;
        }
    }

    // Path 3: When __torch_function__ is active and any positional or keyword
    // arg may override it (kwargs calls, bias/input-only subclasses, distinct
    // subclasses, dynamic descriptors, custom metaclasses, Buffer/Tensor
    // subclasses), dispatch Layer-1 ONCE with raw (args, kwargs) before
    // falling back to Python `_linear` so original kwargs/arity and single
    // descriptor evaluation are preserved on both CPU and CUDA.
    if (compat_fast_detail::g_tf_disabled_depth == 0) {
        Py_ssize_t nkw = kwnames ? PyTuple_GET_SIZE(kwnames) : 0;
        Py_ssize_t total = n + nkw;
        bool may_have_tf = false;
        for (Py_ssize_t i = 0; i < total; ++i) {
            PyObject* a = args[i];
            if (a == Py_None || PyBool_Check(a) || PyLong_CheckExact(a)
                    || PyFloat_CheckExact(a) || PyUnicode_CheckExact(a)) {
                continue;
            }
            PyTypeObject* a_tp = Py_TYPE(a);
            if (a_tp == t_tp) {
                const TensorTypeDispatchInfo t_info = tensor_type_dispatch_info(a_tp);
                if (t_info.has_ordinary_meta_lookup()
                        && t_info.has_no_torch_dispatch()
                        && t_info.has_disabled_or_default_torch_function()) {
                    continue;
                }
                may_have_tf = true;
                break;
            }
            if (p_tp && compat_fast_detail::classify_param_subclass(a_tp, p_tp)
                    == compat_fast_detail::ParamClass::PlainDisabled) {
                continue;
            }
            may_have_tf = true;
            break;
        }
        if (may_have_tf) {
            PyObject* self_fn = get_self_fn();
            PyObject* dispatch_fn = compat_fast_detail::resolve_dispatch_linear_fallback();
            if (self_fn != Py_None && dispatch_fn) {
                Py_INCREF(self_fn);
                PyObjHolder self_hold(self_fn);
                NullablePyRef raw_args(PyTuple_New(n));
                NullablePyRef raw_kwargs(PyDict_New());
                if (!raw_args.obj || !raw_kwargs.obj) return nullptr;
                for (Py_ssize_t i = 0; i < n; ++i) {
                    Py_INCREF(args[i]);
                    PyTuple_SET_ITEM(raw_args.obj, i, args[i]);
                }
                for (Py_ssize_t i = 0; i < nkw; ++i) {
                    if (PyDict_SetItem(raw_kwargs.obj, PyTuple_GET_ITEM(kwnames, i), args[n + i]) < 0) {
                        return nullptr;
                    }
                }
                PyObject* dargs[4] = {self_hold.obj, fallback, raw_args.obj, raw_kwargs.obj};
                return PyObject_Vectorcall(dispatch_fn, dargs, 4, nullptr);
            }
        }
    }

    return PyObject_Vectorcall(fallback, args, static_cast<size_t>(n), kwnames);
    } catch (const std::exception& error) {
        if (!PyErr_Occurred()) PyErr_SetString(python_error_class(error), error.what());
        return nullptr;
    } catch (...) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_RuntimeError, "unknown C++ exception in linear");
        return nullptr;
    }
}

} // namespace

PyObject* make_fast_tensor_matmul(PyObject* fallback, PyObject* tensor_type,
                                  PyObject* param_type, PyObject* autocast_order,
                                  PyObject* cublas_matmul_provider,
                                  PyObject* cublas_bmm_provider) {
    USER_CHECK(PyType_Check(tensor_type)) << "tensor_type must be a type";
    tmm_replace_ref(tmm_fallback, fallback);
    tmm_replace_ref(tmm_tensor_type, tensor_type);
    tmm_replace_ref(tmm_param_type, param_type == Py_None ? nullptr : param_type);
    tmm_replace_ref(tmm_autocast_order, autocast_order);
    tmm_replace_ref(tmm_mm_prov, cublas_matmul_provider == Py_None ? nullptr : cublas_matmul_provider);
    tmm_replace_ref(tmm_bmm_prov, cublas_bmm_provider == Py_None ? nullptr : cublas_bmm_provider);
    tmm_thread_id = PyThreadState_GetID(PyThreadState_Get());
    static PyMethodDef def = {"__matmul__", reinterpret_cast<PyCFunction>(fast_tensor_matmul_method),
        METH_FASTCALL | METH_KEYWORDS,
        "__matmul__($self, /, other)\n--\n\nReturn self@other."};
    return PyDescr_NewMethod(reinterpret_cast<PyTypeObject*>(tensor_type), &def);
}

void set_torch_function_disabled_depth(int depth) {
    compat_fast_detail::g_tf_disabled_depth = depth > 0 ? depth : 0;
}

PyObject* make_fast_linear(PyObject* fallback, PyObject* tensor_type,
                           PyObject* param_type, PyObject* autocast_order,
                           PyObject* cublas_matmul_provider,
                           PyObject* lt_linear_header,
                           PyObject* lt_linear_source) {
    uint64 tid = PyThreadState_GetID(PyThreadState_Get());
    PyObject* c_nn_mod = compat_fast_detail::lookup_torch_c_nn_module();
    PyObject* fn = compat_fast_detail::make_fast_func_object(
        fast_linear_call,
        fallback,
        tensor_type,
        param_type ? param_type : Py_None,
        autocast_order,
        tid,
        cublas_matmul_provider ? cublas_matmul_provider : Py_None,
        lt_linear_header ? lt_linear_header : Py_None,
        lt_linear_source ? lt_linear_source : Py_None,
        "linear",
        "linear",
        "torch._C._nn",
        "Applies a linear transformation to the incoming data.",
        "(input, weight, bias=None)",
        c_nn_mod,
        1);
    Py_XDECREF(c_nn_mod);
    return fn;
}

} // namespace jittor
