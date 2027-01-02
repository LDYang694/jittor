"""Contract tests for ``torch.rot90``, ``Tensor.rot90``, and ``aten.rot90.out``."""
import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

_DEVICES = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)


class _IndexLike:
    def __index__(self):
        return 1


@pytest.mark.parametrize("device", _DEVICES)
def test_rot90_values_dtypes_empty_and_autograd(device):
    a = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64, device=device)
    expected_k1 = [[3, 6], [2, 5], [1, 4]]
    expected_k2 = [[6, 5, 4], [3, 2, 1]]
    expected_k3 = [[4, 1], [5, 2], [6, 3]]
    expected_k0 = [[1, 2, 3], [4, 5, 6]]

    assert torch.rot90(a, 1, (0, 1)).tolist() == expected_k1
    assert torch.rot90(a, 2).tolist() == expected_k2
    assert torch.rot90(a, -1).tolist() == expected_k3
    assert torch.rot90(a, 5).tolist() == expected_k1
    assert torch.rot90(a, 0).tolist() == expected_k0
    assert torch.rot90(a, 0).data_ptr() != a.data_ptr()
    assert torch.rot90(a, (1 << 63) - 1).tolist() == expected_k3
    assert torch.rot90(a, -(1 << 63)).tolist() == expected_k0
    assert torch.rot90(a, 1, [0, 1]).tolist() == expected_k1
    assert torch.rot90(a, 1, torch.Size([0, 1])).tolist() == expected_k1
    assert torch.rot90(a, 1, (1, 0)).tolist() == expected_k3
    assert torch.rot90(a, 1, (-2, -1)).tolist() == expected_k1
    assert torch.rot90(a, np.int64(1), (np.int64(0), np.int64(1))).tolist() == expected_k1
    assert torch.rot90(a, torch.tensor(1, device=device), (0, 1)).tolist() == expected_k1
    assert torch.rot90(a, 1, (0, _IndexLike())).tolist() == expected_k1
    assert torch.rot90(a, 1, (_IndexLike(), 0)).tolist() == expected_k3
    assert torch.rot90(
        a, 1, (torch.tensor(0, device=device), torch.tensor(1, device=device))
    ).tolist() == expected_k1
    assert torch.rot90(a.t(), 1, (0, 1)).tolist() == [[4, 5, 6], [1, 2, 3]]
    r0_nc = torch.rot90(a.t(), 0, (0, 1))
    assert r0_nc.is_contiguous()
    assert r0_nc.data_ptr() != a.t().data_ptr()
    assert r0_nc.tolist() == a.t().tolist()
    assert torch.rot90(input=a, k=1, dims=(0, 1)).tolist() == expected_k1
    assert a.rot90(k=1, dims=(0, 1)).tolist() == expected_k1
    assert torch.ops.aten.rot90.default(a, k=1, dims=[0, 1]).tolist() == expected_k1
    assert torch.ops.aten.rot90.default(a, True, [0, 1]).tolist() == expected_k1
    assert torch.ops.aten.rot90.default(a, 1, [False, 1]).tolist() == expected_k1

    # PyTorch 2.11 IntArrayRef asymmetry: bool at pos 1 is accepted, bool at pos 0 is rejected.
    assert torch.rot90(a, 1, (0, True)).tolist() == expected_k1
    assert a.rot90(1, (0, True)).tolist() == expected_k1
    assert torch.rot90(a, 1, (1, False)).tolist() == expected_k3

    b = torch.arange(24, dtype=torch.int64, device=device).reshape(2, 3, 4)
    r3d = torch.rot90(b, 1, (0, 2))
    assert tuple(r3d.shape) == (4, 3, 2)
    assert r3d[0, 0].tolist() == [3, 15]
    assert r3d[3, 2].tolist() == [8, 20]

    # Empty tensors across all k values (exercises CUDA 0-element flip + transpose view).
    for empty_shape, dims in [((0, 3), (0, 1)), ((3, 0), (0, 1)), ((2, 0, 4), (0, 2))]:
        e = torch.empty(empty_shape, dtype=torch.int64, device=device)
        for k in (0, 1, 2, 3):
            r = torch.rot90(e, k, dims)
            exp_shape = list(empty_shape)
            if k % 2 == 1:
                exp_shape[dims[0]], exp_shape[dims[1]] = exp_shape[dims[1]], exp_shape[dims[0]]
            assert tuple(r.shape) == tuple(exp_shape)
            assert r.device == e.device
            assert r.dtype == e.dtype
            assert r.tolist() == torch.empty(exp_shape, dtype=torch.int64).tolist()

    for dt in (
        torch.float32, torch.float64, torch.float16, torch.bfloat16,
        torch.bool, torch.complex64, torch.complex128,
    ):
        t = a.to(dt)
        r = torch.rot90(t, 1, (0, 1))
        assert r.dtype == dt and tuple(r.shape) == (3, 2)
        assert r.tolist() == torch.tensor(expected_k1, dtype=dt).tolist()

    # Autograd first-order and second-order (create_graph=True) across k=0..3.
    w = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
    for k in (0, 1, 2, 3):
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device, requires_grad=True)
        y = torch.rot90(x, k, (0, 1))
        (gx,) = torch.autograd.grad((y * w).sum(), x, create_graph=True)
        expected_gx = torch.rot90(w, -k, (0, 1))
        np.testing.assert_allclose(gx.detach().cpu().numpy(), expected_gx.cpu().numpy())


@pytest.mark.parametrize("device", _DEVICES)
def test_rot90_public_out_kwarg_rejected(device):
    a = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64, device=device)
    out = torch.empty((3, 2), dtype=torch.int64, device=device)
    with pytest.raises(TypeError, match="unexpected keyword argument 'out'"):
        torch.rot90(a, 1, (0, 1), out=out)
    with pytest.raises(TypeError, match="unexpected keyword argument 'out'"):
        a.rot90(1, (0, 1), out=out)


@pytest.mark.parametrize("device", _DEVICES)
def test_rot90_k_type_validation(device):
    a = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64, device=device)
    bad_ks = [
        (1.5, "float"),
        (True, "bool"),
        (False, "bool"),
        ("1", "str"),
        (None, "NoneType"),
        (float("nan"), "float"),
        (float("inf"), "float"),
        (np.bool_(True), "numpy.bool_"),
        (_IndexLike(), "_IndexLike"),
        (torch.tensor(1.0, device=device), "Tensor"),
        (torch.tensor(True, device=device), "Tensor"),
        (torch.tensor([1], device=device), "Tensor"),
    ]
    for bad_k, label in bad_ks:
        with pytest.raises(
            TypeError,
            match=rf"rot90\(\): argument 'k' \(position 2\) must be int, not {label}",
        ):
            torch.rot90(a, bad_k)
        with pytest.raises(
            TypeError,
            match=rf"rot90\(\): argument 'k' must be int, not {label}",
        ):
            torch.rot90(a, k=bad_k)
        with pytest.raises(
            TypeError,
            match=rf"rot90\(\): argument 'k' \(position 1\) must be int, not {label}",
        ):
            a.rot90(bad_k)
        with pytest.raises(
            TypeError,
            match=rf"rot90\(\): argument 'k' must be int, not {label}",
        ):
            a.rot90(k=bad_k)

    for overflow_k in (1 << 63, -(1 << 63) - 1, 10**30):
        with pytest.raises(ValueError, match="Overflow when unpacking long long"):
            torch.rot90(a, overflow_k)


@pytest.mark.parametrize("device", _DEVICES)
def test_rot90_dims_type_validation(device):
    a = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64, device=device)
    for bad_dims, label in [(1, "int"), ("01", "str"), (None, "NoneType"), (range(2), "range")]:
        with pytest.raises(
            TypeError,
            match=rf"rot90\(\): argument 'dims' \(position 3\) must be tuple of ints, not {label}",
        ):
            torch.rot90(a, 1, bad_dims)
        with pytest.raises(
            TypeError,
            match=rf"rot90\(\): argument 'dims' must be tuple of ints, not {label}",
        ):
            torch.rot90(a, dims=bad_dims)
        with pytest.raises(
            TypeError,
            match=rf"rot90\(\): argument 'dims' \(position 2\) must be tuple of ints, not {label}",
        ):
            a.rot90(1, bad_dims)

    for bad_elem, label in [
        ((0.0, 1.0), "float"),
        ((False, 1), "bool"),
        ((True, 1), "bool"),
        ((False,), "bool"),
        ((torch.tensor(0.0, device=device), 1), "Tensor"),
    ]:
        with pytest.raises(
            TypeError,
            match=(
                r"rot90\(\): argument 'dims' \(position 3\) must be tuple of ints, "
                rf"but found element of type {label} at pos 0"
            ),
        ):
            torch.rot90(a, 1, bad_elem)
        with pytest.raises(
            TypeError,
            match=(
                r"rot90\(\): argument 'dims' \(position 2\) must be tuple of ints, "
                rf"but found element of type {label} at pos 0"
            ),
        ):
            a.rot90(1, bad_elem)

    for bad_second, label in [
        ((0, 1.0), "float"),
        ((0, "1"), "str"),
        ((0, None), "NoneType"),
        ((0, torch.tensor(1.0, device=device)), "Tensor"),
    ]:
        with pytest.raises(
            TypeError,
            match=(
                r"rot90\(\): argument 'dims' failed to unpack the object at pos 2 "
                rf'with error "type must be tuple of ints,but got {label}"'
            ),
        ):
            torch.rot90(a, 1, bad_second)
        with pytest.raises(
            TypeError,
            match=(
                r"rot90\(\): argument 'dims' failed to unpack the object at pos 2 "
                rf'with error "type must be tuple of ints,but got {label}"'
            ),
        ):
            a.rot90(1, bad_second)

    with pytest.raises(TypeError, match="Overflow when unpacking long long"):
        torch.rot90(a, 1, (1 << 63, 1))
    with pytest.raises(TypeError, match="Overflow when unpacking long long"):
        torch.rot90(a, 1, (0, 1 << 63))

    # NumPy 2.x removes __index__ from np.bool_ (rejected at pos 0 and pos 1);
    # NumPy 1.x keeps __index__ (deprecated but accepted by PyTorch's PyIndex_Check).
    if not hasattr(np.bool_(True), "__index__"):
        np_bool_label = f"numpy.{np.bool_.__name__}"
        with pytest.raises(
            TypeError,
            match=(
                r"rot90\(\): argument 'dims' \(position 3\) must be tuple of ints, "
                rf"but found element of type {np_bool_label} at pos 0"
            ),
        ):
            torch.rot90(a, 1, (np.bool_(False), 1))
        with pytest.raises(
            TypeError,
            match=(
                r"rot90\(\): argument 'dims' failed to unpack the object at pos 2 "
                rf'with error "type must be tuple of ints,but got {np_bool_label}"'
            ),
        ):
            torch.rot90(a, 1, (0, np.bool_(True)))
    else:
        assert torch.rot90(a, 1, (np.bool_(False), 1)).tolist() == [[3, 6], [2, 5], [1, 4]]
        assert torch.rot90(a, 1, (0, np.bool_(True))).tolist() == [[3, 6], [2, 5], [1, 4]]


@pytest.mark.parametrize("device", _DEVICES)
def test_rot90_rank_duplicate_and_oob_dims(device):
    a = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64, device=device)
    b = torch.arange(24, dtype=torch.int64, device=device).reshape(2, 3, 4)

    for bad_len_dims in [(), (0,), (0, 1, 2), (0, 1, False)]:
        with pytest.raises(
            RuntimeError,
            match=rf"expected total rotation dims == 2, but got dims = {len(bad_len_dims)}",
        ):
            torch.rot90(a, 1, bad_len_dims)

    with pytest.raises(RuntimeError, match="expected total rotation dims == 2, but got dims = 3"):
        torch.rot90(torch.tensor(5, device=device), 1, (0, 1, 2))
    with pytest.raises(RuntimeError, match="expected total dims >= 2, but got total dims = 1"):
        torch.rot90(torch.tensor([1, 2, 3], device=device), 1, (0, 1))
    with pytest.raises(RuntimeError, match="expected total dims >= 2, but got total dims = 0"):
        torch.rot90(torch.tensor(5, device=device), 1, (0, 1))
    with pytest.raises(RuntimeError, match="expected total dims >= 2, but got total dims = 1"):
        torch.tensor([1, 2, 3], device=device).rot90()
    with pytest.raises(RuntimeError, match="expected total dims >= 2, but got total dims = 0"):
        torch.tensor(5, device=device).rot90()

    for tensor, d0, d1 in [
        (a, 0, 0), (a, 0, -2), (a, -2, 0), (a, 1, -1),
        (a, 0, 2), (a, 2, 0), (a, 2, 2), (a, -3, -1), (a, 1, 3),
        (b, 0, 3), (b, 1, 4), (b, 1, -2), (b, -4, -1),
    ]:
        with pytest.raises(
            RuntimeError,
            match=rf"expected rotation dims to be different, but got dim0 = {d0} and dim1 = {d1}",
        ):
            torch.rot90(tensor, 1, (d0, d1))

    for tensor, d0, d1 in [(a, 1, 2), (a, -2, 2)]:
        with pytest.raises(RuntimeError, match=rf"Rotation dim1 out of range, dim1 = {d1}"):
            torch.rot90(tensor, 1, (d0, d1))

    for tensor, d0, d1 in [(a, -3, 1), (a, -3, 2), (a, 2, -3), (b, -4, 1)]:
        with pytest.raises(RuntimeError, match=rf"Rotation dim0 out of range, dim0 = {d0}"):
            torch.rot90(tensor, 1, (d0, d1))


@pytest.mark.parametrize("device", _DEVICES)
def test_rot90_non_tensor_input(device):
    del device
    for bad_in, label in [
        ([[1, 2], [3, 4]], "list"),
        (5, "int"),
        (None, "NoneType"),
        (np.array([[1, 2], [3, 4]]), "numpy.ndarray"),
    ]:
        with pytest.raises(
            TypeError,
            match=rf"rot90\(\): argument 'input' \(position 1\) must be Tensor, not {label}",
        ):
            torch.rot90(bad_in)
    with pytest.raises(TypeError, match=r"rot90\(\): argument 'input' must be Tensor, not list"):
        torch.rot90(input=[[1, 2], [3, 4]])


@pytest.mark.parametrize("device", _DEVICES)
def test_aten_rot90_out_contracts(device):
    aten = torch.ops.aten
    assert "default" in aten.rot90.overloads()
    assert "out" in aten.rot90.overloads()
    assert not aten.rot90.default.has_kernel_for_dispatch_key("CPU")
    assert not aten.rot90.out.has_kernel_for_dispatch_key("CPU")

    a = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int64, device=device)
    expected = [[3, 6], [2, 5], [1, 4]]

    # Same shape, packet dispatch, default args, resize from (1,)/(0,)/(2, 3), non-contiguous out.
    for call, out_buf in [
        (lambda o: aten.rot90.out(a, 1, [0, 1], out=o), torch.empty((3, 2), dtype=torch.int64, device=device)),
        (lambda o: aten.rot90(a, 1, [0, 1], out=o), torch.empty((3, 2), dtype=torch.int64, device=device)),
        (lambda o: aten.rot90.out(a, out=o), torch.empty((3, 2), dtype=torch.int64, device=device)),
        (lambda o: aten.rot90.out(a, 1, [0, 1], out=o), torch.empty((1,), dtype=torch.int64, device=device)),
        (lambda o: aten.rot90.out(a, 1, [0, 1], out=o), torch.empty((0,), dtype=torch.int64, device=device)),
        (lambda o: aten.rot90.out(a, 1, [0, 1], out=o), torch.empty((2, 3), dtype=torch.int64, device=device)),
        (lambda o: aten.rot90.out(a, 1, [0, 1], out=o), torch.empty((2, 3), dtype=torch.int64, device=device).t()),
    ]:
        ret = call(out_buf)
        assert ret is out_buf
        assert tuple(out_buf.shape) == (3, 2)
        assert out_buf.tolist() == expected

    out_f32 = torch.empty((3, 2), dtype=torch.float32, device=device)
    assert aten.rot90.out(a.float(), 1, [0, 1], out=out_f32) is out_f32
    assert out_f32.tolist() == [[3.0, 6.0], [2.0, 5.0], [1.0, 4.0]]

    # Exact dtype mismatch must raise exact ATen dtype error without mutating destination.
    for src, dst_dt, exp_name, got_name in [
        (a, torch.float32, "long int", "float"),
        (a.float(), torch.float64, "float", "double"),
        (a.bool(), torch.int64, "bool", "long int"),
        (a, torch.bool, "long int", "bool"),
    ]:
        dst = torch.full((3, 2), 1, dtype=dst_dt, device=device)
        snap = dst.tolist()
        with pytest.raises(
            RuntimeError,
            match=rf"Expected out tensor to have dtype {exp_name}, but got {got_name} instead",
        ):
            aten.rot90.out(src, 1, [0, 1], out=dst)
        assert dst.tolist() == snap

    # Non-Tensor out and positional out errors.
    with pytest.raises(RuntimeError) as exc_info:
        aten.rot90.out(a, 1, [0, 1], out=[])
    msg = str(exc_info.value)
    assert "Expected a value of type 'Tensor' for argument 'out' but instead found type 'list'." in msg
    assert "Position: 3" in msg
    assert (
        "Declaration: aten::rot90.out(Tensor self, int k=1, int[] dims=[0, 1], *, Tensor(a!) out) -> Tensor(a!)"
        in msg
    )
    assert "Cast error details: Unable to cast [] to Tensor" in msg

    with pytest.raises(RuntimeError):
        aten.rot90.out(a, 1, [0, 1], torch.empty((3, 2), dtype=torch.int64, device=device))

    # Invalid dims do not mutate out.
    guard_out = torch.full((3, 2), 7, dtype=torch.int64, device=device)
    with pytest.raises(
        RuntimeError, match="expected rotation dims to be different, but got dim0 = 0 and dim1 = 2"
    ):
        aten.rot90.out(a, 1, [0, 2], out=guard_out)
    assert guard_out.tolist() == [[7, 7], [7, 7], [7, 7]]

    # Aliasing / self-write (same shape, shape change, transposed view).
    s2 = a.clone()
    assert aten.rot90.out(s2, 2, [0, 1], out=s2) is s2
    assert s2.tolist() == [[6, 5, 4], [3, 2, 1]]

    s1 = a.clone()
    assert aten.rot90.out(s1, 1, [0, 1], out=s1) is s1
    assert tuple(s1.shape) == (3, 2)
    assert s1.tolist() == expected

    st = a.clone()
    st_view = st.t()
    assert aten.rot90.out(st, 1, [0, 1], out=st_view) is st_view
    assert st_view.tolist() == expected
    assert st.tolist() == [[3, 2, 1], [6, 5, 4]]

    st_data = a.clone()
    st_data_view = st_data.data.t()
    assert aten.rot90.out(st_data, 1, [0, 1], out=st_data_view) is st_data_view
    assert st_data_view.tolist() == expected
    assert st_data.tolist() == [[3, 2, 1], [6, 5, 4]]

    st_data2 = a.clone()
    st_data_same = st_data2.data
    assert aten.rot90.out(st_data2, 2, [0, 1], out=st_data_same) is st_data_same
    assert st_data_same.tolist() == [[6, 5, 4], [3, 2, 1]]
    assert st_data2.tolist() == [[6, 5, 4], [3, 2, 1]]

    # Autograd contracts: trainable leaf out raises immediately; trainable input defers to backward.
    af = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device, requires_grad=True)
    leaf_out = torch.empty((2, 2), dtype=torch.float32, device=device, requires_grad=True)
    with pytest.raises(RuntimeError, match="don't support automatic differentiation"):
        aten.rot90.out(af.detach(), 1, [0, 1], out=leaf_out)

    plain_out = torch.empty((2, 2), dtype=torch.float32, device=device)
    res = aten.rot90.out(af, 1, [0, 1], out=plain_out)
    assert res is plain_out
    assert plain_out.tolist() == [[2.0, 4.0], [1.0, 3.0]]
    with pytest.raises(RuntimeError, match="derivative for aten::rot90 is not implemented"):
        res.sum().backward()

    ng_out = torch.empty((2, 2), dtype=torch.float32, device=device)
    with torch.no_grad():
        res_ng = aten.rot90.out(af, 1, [0, 1], out=ng_out)
    assert res_ng is ng_out and not ng_out.requires_grad
    assert ng_out.tolist() == [[2.0, 4.0], [1.0, 3.0]]


def test_rot90_meta_and_cross_device():
    m = torch.empty((2, 3), dtype=torch.float32, device="meta")
    for k, exp_shape in [(0, (2, 3)), (1, (3, 2)), (2, (2, 3)), (3, (3, 2))]:
        r = torch.rot90(m, k, (0, 1))
        assert r.device.type == "meta" and tuple(r.shape) == exp_shape
    m_nc = torch.rot90(m.t(), 0, (0, 1))
    assert m_nc.device.type == "meta" and tuple(m_nc.shape) == (3, 2) and m_nc.is_contiguous()

    out_m = torch.empty((1,), dtype=torch.float32, device="meta")
    assert torch.ops.aten.rot90.out(m, 1, [0, 1], out=out_m) is out_m
    assert out_m.device.type == "meta" and tuple(out_m.shape) == (3, 2)

    a_cpu = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    with pytest.raises(RuntimeError, match="cross-device"):
        torch.ops.aten.rot90.out(a_cpu, 1, [0, 1], out=torch.empty((3, 2), device="meta"))

    if torch.cuda.is_available():
        a_cuda = a_cpu.cuda()
        with pytest.raises(
            RuntimeError,
            match=r"Expected out tensor to have device cuda:0, but got cpu instead",
        ):
            torch.ops.aten.rot90.out(a_cuda, 1, [0, 1], out=torch.empty((3, 2), device="cpu"))


def test_rot90_torch_function_and_dispatch_mode():
    tf_calls = []

    class Sub(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            tf_calls.append((func, types, args, dict(kwargs or {})))
            with torch._C.DisableTorchFunctionSubclass():
                return func(*args, **(kwargs or {}))

    a = torch.tensor([[1, 2, 3], [4, 5, 6]])
    s = a.as_subclass(Sub)

    tf_calls.clear()
    r1 = torch.rot90(s, 1, (0, 1))
    assert len(tf_calls) == 1
    assert tf_calls[0][0] is torch.rot90
    assert tf_calls[0][1] == (Sub,)
    assert len(tf_calls[0][2]) == 3 and tf_calls[0][3] == {}
    assert r1.tolist() == [[3, 6], [2, 5], [1, 4]]

    tf_calls.clear()
    r2 = torch.rot90(s, k=2, dims=(0, 1))
    assert len(tf_calls) == 1
    assert tf_calls[0][0] is torch.rot90
    assert len(tf_calls[0][2]) == 1 and tf_calls[0][3] == {"k": 2, "dims": (0, 1)}
    assert r2.tolist() == [[6, 5, 4], [3, 2, 1]]

    tf_calls.clear()
    r3 = s.rot90(1, (0, 1))
    assert len(tf_calls) == 1
    assert tf_calls[0][0] is torch.Tensor.rot90
    assert tf_calls[0][1] == (Sub,)
    assert r3.tolist() == [[3, 6], [2, 5], [1, 4]]

    # Unbound Tensor.rot90 on subclass and plain receiver with subclass in dims.
    tf_calls.clear()
    r4 = torch.Tensor.rot90(s, 1, (0, 1))
    assert len(tf_calls) == 1
    assert tf_calls[0][0] is torch.Tensor.rot90
    assert tf_calls[0][1] == (Sub,)
    assert r4.tolist() == [[3, 6], [2, 5], [1, 4]]

    sk = torch.tensor(1).as_subclass(Sub)
    tf_calls.clear()
    r5 = a.rot90(1, (sk, 0))
    assert len(tf_calls) == 1
    assert tf_calls[0][0] is torch.Tensor.rot90
    assert tf_calls[0][1] == (Sub,)
    assert r5.tolist() == [[4, 1], [5, 2], [6, 3]]

    tf_calls.clear()
    r6 = torch.rot90(a, 1, (sk, 0))
    assert len(tf_calls) == 1
    assert tf_calls[0][0] is torch.rot90
    assert tf_calls[0][1] == (Sub,)
    assert r6.tolist() == [[4, 1], [5, 2], [6, 3]]

    # Direct aten.rot90.default must never invert back into internal clone/reindex/reshape/transpose TF calls.
    expected_by_k = {
        0: [[1, 2, 3], [4, 5, 6]],
        1: [[3, 6], [2, 5], [1, 4]],
        2: [[6, 5, 4], [3, 2, 1]],
        3: [[4, 1], [5, 2], [6, 3]],
    }
    for k, exp_vals in expected_by_k.items():
        tf_calls.clear()
        rk = torch.ops.aten.rot90.default(s, k, [0, 1])
        assert all(fn is torch.ops.aten.rot90.default for fn, *_ in tf_calls)
        assert type(rk) is torch.Tensor
        assert rk.tolist() == exp_vals

    td_calls = []

    class RecMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            td_calls.append(func)
            return func(*args, **(kwargs or {}))

    for call in (
        lambda: torch.rot90(a, 0),
        lambda: torch.rot90(a, 1),
        lambda: a.rot90(1),
        lambda: torch.ops.aten.rot90.default(a, 1, [0, 1]),
    ):
        td_calls.clear()
        with RecMode():
            call()
        assert td_calls == [torch.ops.aten.rot90.default]

    out = torch.empty((3, 2), dtype=torch.int64)
    td_calls.clear()
    with RecMode():
        res = torch.ops.aten.rot90.out(a, 1, [0, 1], out=out)
    assert res is out
    assert td_calls == [torch.ops.aten.rot90.out]

    # Wrapper subclass outside TorchDispatchMode hits __torch_dispatch__ with aten.rot90.default.
    wrap_calls = []

    class Wrap(torch.Tensor):
        @staticmethod
        def __new__(cls, inner):
            return torch.Tensor._make_wrapper_subclass(
                cls, inner.shape, dtype=inner.dtype, device=inner.device
            )

        def __init__(self, inner):
            self._inner = inner

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            wrap_calls.append(func)

            def _unwrap(x):
                return x._inner if isinstance(x, cls) else x

            unwrapped_args = tuple(_unwrap(x) for x in args)
            unwrapped_kwargs = {k: _unwrap(v) for k, v in (kwargs or {}).items()}
            return cls(func(*unwrapped_args, **unwrapped_kwargs))

    w = Wrap(a)
    wrap_calls.clear()
    rw1 = torch.rot90(w, 1, (0, 1))
    assert isinstance(rw1, Wrap) and wrap_calls == [torch.ops.aten.rot90.default]
    assert rw1._inner.tolist() == [[3, 6], [2, 5], [1, 4]]

    wrap_calls.clear()
    rw2 = w.rot90(1, (0, 1))
    assert isinstance(rw2, Wrap) and wrap_calls == [torch.ops.aten.rot90.default]
    assert rw2._inner.tolist() == [[3, 6], [2, 5], [1, 4]]
