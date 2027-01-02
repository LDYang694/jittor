"""Regression tests for torch.argwhere, Tensor.argwhere, nonzero, and empty reshape contracts."""

import unittest

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

try:
    from _helpers.device_types import JittorTestCase, instantiate_device_type_tests
except ImportError:
    JittorTestCase = unittest.TestCase

    def instantiate_device_type_tests(cls, globals_dict, only_for=None):
        devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        if only_for is not None:
            devs = [d for d in devs if d in only_for]
        for dev in devs:
            attrs = {}
            for name in dir(cls):
                if name.startswith("test_"):
                    fn = getattr(cls, name)
                    attrs[name] = (lambda self, _fn=fn, _d=dev: _fn(self, _d))
            globals_dict[f"{cls.__name__}{dev.upper()}"] = type(
                f"{cls.__name__}{dev.upper()}", (cls,), attrs
            )
        globals_dict.pop(cls.__name__, None)


class TestArgwhereContracts(JittorTestCase):
    def test_normal_paths_dtypes_and_empty_inputs(self, device):
        a = torch.tensor([[1, 0, 2], [0, 3, 0]], device=device)
        expected = [[0, 0], [0, 2], [1, 1]]

        r = torch.argwhere(a)
        self.assertTrue(r.dtype == torch.int64)
        self.assertEqual(r.cpu().tolist(), expected)
        self.assertEqual(torch.argwhere(input=a).cpu().tolist(), expected)
        self.assertEqual(a.argwhere().cpu().tolist(), expected)
        self.assertEqual(torch.ops.aten.argwhere.default(a).cpu().tolist(), expected)
        self.assertEqual(torch.ops.aten.argwhere.default(self=a).cpu().tolist(), expected)

        self.assertEqual(
            torch.argwhere(torch.tensor([[True, False], [False, False]], device=device))
            .cpu()
            .tolist(),
            [[0, 0]],
        )
        self.assertEqual(
            torch.argwhere(torch.tensor([[1.0, 0.0], [0.0, 2.0]], device=device)).cpu().tolist(),
            [[0, 0], [1, 1]],
        )
        self.assertEqual(
            torch.argwhere(torch.tensor([[1, 0], [0, 2]], dtype=torch.int32, device=device))
            .cpu()
            .tolist(),
            [[0, 0], [1, 1]],
        )
        self.assertEqual(
            torch.argwhere(torch.tensor([0, 4, 0, 5], device=device)).cpu().tolist(),
            [[1], [3]],
        )
        af3 = torch.arange(8, device=device).reshape(2, 2, 2) % 2
        self.assertEqual(
            torch.argwhere(af3).cpu().tolist(),
            [[0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 1, 1]],
        )
        self.assertEqual(
            torch.argwhere(torch.ones((2, 2), dtype=torch.bool, device=device)).cpu().tolist(),
            [[0, 0], [0, 1], [1, 0], [1, 1]],
        )

        # Static empty inputs (also validates CUDA empty-tensor path)
        e03 = torch.argwhere(torch.empty((0, 3), dtype=torch.int64, device=device))
        self.assertEqual(tuple(e03.shape), (0, 2))
        self.assertTrue(e03.dtype == torch.int64)
        e0 = torch.argwhere(torch.empty((0,), dtype=torch.int64, device=device))
        self.assertEqual(tuple(e0.shape), (0, 1))
        self.assertTrue(e0.dtype == torch.int64)

        # Non-contiguous, requires_grad, float16, bfloat16, negative zero
        self.assertEqual(torch.argwhere(a.t()).cpu().tolist(), [[0, 0], [1, 1], [2, 0]])
        ar = torch.tensor([[1.0, 0.0], [0.0, 2.0]], device=device, requires_grad=True)
        r_rg = torch.argwhere(ar)
        self.assertFalse(r_rg.requires_grad)
        self.assertIsNone(r_rg.grad_fn)
        self.assertEqual(r_rg.cpu().tolist(), [[0, 0], [1, 1]])

        self.assertEqual(
            torch.argwhere(
                torch.tensor([[1.0, 0.0], [0.0, 2.0]], dtype=torch.float16, device=device)
            )
            .cpu()
            .tolist(),
            [[0, 0], [1, 1]],
        )
        self.assertEqual(
            torch.argwhere(
                torch.tensor([[0.0, 1.5], [-0.0, 0.0]], dtype=torch.bfloat16, device=device)
            )
            .cpu()
            .tolist(),
            [[0, 1]],
        )
        self.assertEqual(
            torch.argwhere(torch.tensor([[-0.0, 0.0], [1.0, -0.0]], device=device)).cpu().tolist(),
            [[1, 0]],
        )

    def test_zero_dim_and_all_zero_inputs(self, device):
        scalar_true = torch.tensor(5, device=device)
        scalar_false = torch.tensor(0, device=device)
        scalar_ffalse = torch.tensor(0.0, device=device)
        scalar_bf = torch.tensor(False, device=device)
        scalar_nan = torch.tensor(float("nan"), device=device)

        for t in (scalar_true, scalar_nan):
            res = torch.argwhere(t)
            self.assertEqual(tuple(res.shape), (1, 0))
            self.assertTrue(res.dtype == torch.int64)
            self.assertEqual(res.cpu().tolist(), [[]])

        for t in (scalar_false, scalar_ffalse, scalar_bf):
            res = torch.argwhere(t)
            self.assertEqual(tuple(res.shape), (0, 0))
            self.assertTrue(res.dtype == torch.int64)
            self.assertEqual(res.cpu().tolist(), [])

        self.assertEqual(tuple(scalar_false.argwhere().shape), (0, 0))
        self.assertEqual(tuple(torch.ops.aten.argwhere.default(scalar_false).shape), (0, 0))

        # Runtime all-zero inputs of various ranks
        z1 = torch.argwhere(torch.zeros(3, dtype=torch.int64, device=device))
        self.assertEqual(tuple(z1.shape), (0, 1))
        self.assertTrue(z1.dtype == torch.int64)

        z2 = torch.argwhere(torch.zeros((2, 3), dtype=torch.bool, device=device))
        self.assertEqual(tuple(z2.shape), (0, 2))
        self.assertTrue(z2.dtype == torch.int64)

        z3 = torch.argwhere(torch.zeros((2, 2, 2), dtype=torch.float32, device=device))
        self.assertEqual(tuple(z3.shape), (0, 3))
        self.assertTrue(z3.dtype == torch.int64)

        # Sibling torch.nonzero (as_tuple=False / True)
        self.assertEqual(tuple(torch.nonzero(scalar_false).shape), (0, 0))
        nz0_t = torch.nonzero(scalar_false, as_tuple=True)
        self.assertEqual(len(nz0_t), 1)
        self.assertEqual(tuple(nz0_t[0].shape), (0,))

        z2_in = torch.zeros((2, 3), dtype=torch.int64, device=device)
        self.assertEqual(tuple(torch.nonzero(z2_in).shape), (0, 2))
        nz2_t = torch.nonzero(z2_in, as_tuple=True)
        self.assertEqual(len(nz2_t), 2)
        self.assertEqual([tuple(c.shape) for c in nz2_t], [(0,), (0,)])

    def test_complex_inputs_argwhere_and_nonzero(self, device):
        ac = torch.tensor([[0 + 0j, 1 + 0j], [0 + 2j, 0 + 0j]], device=device)
        self.assertEqual(torch.argwhere(ac).cpu().tolist(), [[0, 1], [1, 0]])
        self.assertEqual(torch.nonzero(ac).cpu().tolist(), [[0, 1], [1, 0]])
        nz_t = torch.nonzero(ac, as_tuple=True)
        self.assertEqual([c.cpu().tolist() for c in nz_t], [[0, 1], [1, 0]])

        ac128 = torch.tensor(
            [[0 + 0j, 0 - 3j], [-0.0 - 0.0j, float("nan") + 0j]],
            dtype=torch.complex128,
            device=device,
        )
        self.assertEqual(torch.argwhere(ac128).cpu().tolist(), [[0, 1], [1, 1]])

        cz = torch.argwhere(torch.zeros((2, 2), dtype=torch.complex64, device=device))
        self.assertEqual(tuple(cz.shape), (0, 2))
        self.assertTrue(cz.dtype == torch.int64)

        self.assertEqual(tuple(torch.argwhere(torch.tensor(0 + 0j, device=device)).shape), (0, 0))
        self.assertEqual(tuple(torch.argwhere(torch.tensor(0 + 1j, device=device)).shape), (1, 0))
        self.assertEqual(
            tuple(torch.argwhere(torch.tensor(complex(0.0, float("nan")), device=device)).shape),
            (1, 0),
        )

        # Native jt.nonzero called on torch.Tensor complex inputs under JITTOR_TORCH_SHIM=1
        try:
            import jittor as jt
        except ImportError:
            jt = None
        if jt is not None:
            for c_dt in (torch.complex64, torch.complex128):
                ct = torch.tensor([0 + 0j, 1 + 0j, 0 + 2j, 0 + 0j], dtype=c_dt, device=device)
                self.assertEqual(jt.nonzero(ct).cpu().tolist(), [[1], [2]])

    def test_empty_tensor_reshape_and_view_inference(self, device):
        e = torch.empty(0, device=device)
        self.assertEqual(tuple(e.reshape(-1, 1).shape), (0, 1))
        self.assertEqual(tuple(e.reshape(2, -1).shape), (2, 0))
        self.assertEqual(tuple(e.view(-1, 1).shape), (0, 1))

        for bad_shape in ((-1, 0), (0, -1)):
            with self.assertRaisesRegex(
                RuntimeError,
                r"cannot reshape tensor of 0 elements into shape .* ambiguous",
            ):
                e.reshape(*bad_shape)
            with self.assertRaisesRegex(
                RuntimeError,
                r"cannot reshape tensor of 0 elements into shape .* ambiguous",
            ):
                e.view(*bad_shape)

        with self.assertRaisesRegex(RuntimeError, r"only one dimension can be inferred"):
            e.reshape(-1, -1)

        # numpy integer dimensions follow the same ambiguity check
        with self.assertRaisesRegex(
            RuntimeError, r"cannot reshape tensor of 0 elements into shape \[-1, 0\]"
        ):
            e.reshape(np.int64(-1), np.int64(0))
        with self.assertRaisesRegex(
            RuntimeError, r"cannot reshape tensor of 0 elements into shape \[-1, 0\]"
        ):
            e.view(np.int64(-1), np.int64(0))

        # Non-scalar / float tensor shape args must raise TypeError (not scalar-conversion RuntimeError)
        t6 = torch.empty(6, device=device)
        with self.assertRaises(TypeError):
            t6.view(torch.tensor([2, 3], device=device))
        with self.assertRaises(TypeError):
            t6.reshape(torch.tensor([2, 3], device=device))
        with self.assertRaises(TypeError):
            t6.view(torch.tensor(2.0, device=device), torch.tensor(3, device=device))
        with self.assertRaises(TypeError):
            t6.reshape(torch.tensor(2.0, device=device), torch.tensor(3, device=device))

        # Scalar integer tensor dims still work cleanly
        self.assertEqual(
            tuple(t6.view(torch.tensor(2, device=device), torch.tensor(3, device=device)).shape),
            (2, 3),
        )

        # Meta dim tensor must raise RuntimeError cleanly
        with self.assertRaises(RuntimeError):
            torch.empty(6, device="cpu").view(
                torch.empty((), dtype=torch.int64, device="meta"), 3
            )

    def test_validation_signatures_and_aten_errors(self, device):
        a = torch.tensor([[1, 0, 2], [0, 3, 0]], device=device)

        for bad, label in (
            ([[1, 0], [0, 2]], "list"),
            (5, "int"),
            (None, "NoneType"),
            ((1, 0), "tuple"),
            (np.array([[1, 0], [0, 2]]), r"numpy\.ndarray"),
        ):
            with self.assertRaisesRegex(
                TypeError,
                rf"argwhere\(\): argument 'input' \(position 1\) must be Tensor, not {label}",
            ):
                torch.argwhere(bad)

        with self.assertRaisesRegex(
            TypeError, r'argwhere\(\) missing 1 required positional arguments: "input"'
        ):
            torch.argwhere()

        with self.assertRaisesRegex(
            TypeError, r"argwhere\(\) takes 1 positional argument but 2 were given"
        ):
            torch.argwhere(a, a)

        with self.assertRaisesRegex(
            TypeError, r"argwhere\(\) got multiple values for argument 'input'"
        ):
            torch.argwhere(a, input=a)

        with self.assertRaisesRegex(
            TypeError, r"argwhere\(\) got an unexpected keyword argument 'out'"
        ):
            torch.argwhere(a, out=torch.empty((3, 2), dtype=torch.int64, device=device))

        with self.assertRaisesRegex(
            TypeError, r"argwhere\(\) got an unexpected keyword argument 'as_tuple'"
        ):
            torch.argwhere(a, as_tuple=True)

        with self.assertRaisesRegex(
            TypeError, r"TensorBase\.argwhere\(\) takes no keyword arguments"
        ):
            a.argwhere(input=a)

        with self.assertRaisesRegex(
            TypeError, r"TensorBase\.argwhere\(\) takes no keyword arguments"
        ):
            a.argwhere(out=torch.empty((3, 2), dtype=torch.int64, device=device))

        with self.assertRaisesRegex(
            TypeError, r"TensorBase\.argwhere\(\) takes no arguments \(1 given\)"
        ):
            a.argwhere(a)

        with self.assertRaisesRegex(
            TypeError, r"TensorBase\.argwhere\(\) takes no arguments \(2 given\)"
        ):
            a.argwhere(a, a)

        with self.assertRaisesRegex(
            RuntimeError,
            r"aten::argwhere\(\) is missing value for argument 'self'\. "
            r"Declaration: aten::argwhere\(Tensor self\) -> Tensor",
        ):
            torch.ops.aten.argwhere.default(input=a)

        with self.assertRaisesRegex(
            AttributeError, r"The underlying op of 'aten\.argwhere' has no overload name 'out'"
        ):
            torch.ops.aten.argwhere.out(
                a, out=torch.empty((3, 2), dtype=torch.int64, device=device)
            )

        self.assertFalse(torch.ops.aten.argwhere.default.has_kernel_for_dispatch_key("CPU"))

    def test_torch_function_and_dispatch_mode(self, device):
        seen = []

        class TrackedTensor(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                seen.append(func)
                return super().__torch_function__(func, types, args, kwargs or {})

        a = torch.tensor([[1, 0, 2], [0, 3, 0]], device=device)
        expected = [[0, 0], [0, 2], [1, 1]]

        sub_a = a.as_subclass(TrackedTensor)
        res = torch.argwhere(sub_a)
        self.assertEqual(seen, [torch.argwhere])
        self.assertEqual(res.cpu().tolist(), expected)

        seen.clear()
        res_m = sub_a.argwhere()
        self.assertEqual(seen, [torch.Tensor.argwhere])
        self.assertEqual(res_m.cpu().tolist(), expected)

        # Layer-2 ATen kernel must NOT invert into Layer-1 torch.argwhere / Tensor.argwhere
        seen.clear()
        res_aten = torch.ops.aten.argwhere.default(sub_a)
        self.assertNotIn(torch.argwhere, seen)
        self.assertNotIn(torch.Tensor.argwhere, seen)
        self.assertEqual(res_aten.cpu().tolist(), expected)

        # Subclass delegating torch.argwhere -> aten.argwhere.default must not recurse
        class DelegateToAten(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                if func is torch.argwhere:
                    return torch.ops.aten.argwhere.default(*args, **(kwargs or {}))
                return super().__torch_function__(func, types, args, kwargs or {})

        del_a = a.as_subclass(DelegateToAten)
        self.assertEqual(torch.argwhere(del_a).cpu().tolist(), expected)

        # TorchDispatchMode on torch.argwhere, Tensor.argwhere, and aten.argwhere.default
        dispatched = []

        class RecordDispatch(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                dispatched.append(str(func))
                return func(*args, **(kwargs or {}))

        with RecordDispatch():
            r_fn = torch.argwhere(a)
        self.assertTrue(any("argwhere" in name or "nonzero" in name for name in dispatched))
        self.assertEqual(r_fn.cpu().tolist(), expected)

        dispatched.clear()
        with RecordDispatch():
            r_me = a.argwhere()
        self.assertTrue(any("argwhere" in name or "nonzero" in name for name in dispatched))
        self.assertEqual(r_me.cpu().tolist(), expected)

        # Wrapper subclass Layer-2 __torch_dispatch__
        wrapper_ops = []

        class WrapperTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, elem):
                r = torch.Tensor._make_wrapper_subclass(
                    cls,
                    elem.shape,
                    dtype=elem.dtype,
                    device=elem.device,
                    requires_grad=elem.requires_grad,
                )
                r._elem = elem
                return r

            def __init__(self, elem):
                pass

            @classmethod
            def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                wrapper_ops.append(str(func))
                u_args = tuple(x._elem if isinstance(x, cls) else x for x in args)
                u_kwargs = {
                    k: (v._elem if isinstance(v, cls) else v) for k, v in kwargs.items()
                }
                res = func(*u_args, **u_kwargs)
                if isinstance(res, torch.Tensor):
                    return cls(res)
                return res

        w_a = WrapperTensor(a)
        w_res = torch.argwhere(w_a)
        self.assertTrue(any("argwhere" in name or "nonzero" in name for name in wrapper_ops))
        self.assertEqual(w_res._elem.cpu().tolist(), expected)


instantiate_device_type_tests(TestArgwhereContracts, globals())
