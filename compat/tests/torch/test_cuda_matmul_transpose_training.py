"""Regression tests for C++ transposed cuBLAS matmul/bmm training fast path."""
import unittest

import jittor as jt
import numpy as np
import torch


def _np_matmul_ref(a_np, b_np, g_np):
    a64 = a_np.astype(np.float64)
    b64 = b_np.astype(np.float64)
    g64 = g_np.astype(np.float64)
    y = np.matmul(a64, b64)
    da = np.matmul(g64, np.swapaxes(b64, -2, -1))
    db = np.matmul(np.swapaxes(a64, -2, -1), g64)
    return y, da, db


class TestCudaMatmulTransposeTraining(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")

    def test_2d_3d_4d_all_transpose_combinations_and_view_grads(self):
        rng = np.random.default_rng(123)
        cases = (
            # (a_shape, b_shape) in logical (post-transpose) layout
            ((11, 17), (17, 13)),
            ((6, 11, 17), (6, 17, 13)),
            ((4, 3, 19, 16), (4, 3, 16, 19)),
            ((4, 3, 19, 19), (4, 3, 19, 16)),
        )
        for a_shape, b_shape in cases:
            out_shape = a_shape[:-1] + (b_shape[-1],)
            a_np = rng.standard_normal(a_shape).astype(np.float32)
            b_np = rng.standard_normal(b_shape).astype(np.float32)
            g_np = rng.standard_normal(out_shape).astype(np.float32)
            y_ref, da_ref, db_ref = _np_matmul_ref(a_np, b_np, g_np)

            for ta in (False, True):
                for tb in (False, True):
                    a_base_np = np.swapaxes(a_np, -2, -1).copy() if ta else a_np.copy()
                    b_base_np = np.swapaxes(b_np, -2, -1).copy() if tb else b_np.copy()

                    a_base = torch.tensor(a_base_np, device="cuda", requires_grad=True)
                    b_base = torch.tensor(b_base_np, device="cuda", requires_grad=True)
                    a = a_base.transpose(-2, -1) if ta else a_base
                    b = b_base.transpose(-2, -1) if tb else b_base
                    g = torch.tensor(g_np, device="cuda")

                    y = a @ b
                    y.backward(g)
                    jt.sync_all(True)

                    np.testing.assert_allclose(y.detach().cpu().numpy(), y_ref, rtol=1e-4, atol=1e-4)
                    expected_da_base = np.swapaxes(da_ref, -2, -1) if ta else da_ref
                    expected_db_base = np.swapaxes(db_ref, -2, -1) if tb else db_ref
                    np.testing.assert_allclose(
                        a_base.grad.cpu().numpy(), expected_da_base, rtol=1e-4, atol=1e-4
                    )
                    np.testing.assert_allclose(
                        b_base.grad.cpu().numpy(), expected_db_base, rtol=1e-4, atol=1e-4
                    )

                    # Gradient directly with respect to the transposed view itself
                    a_base2 = torch.tensor(a_base_np, device="cuda", requires_grad=True)
                    b_base2 = torch.tensor(b_base_np, device="cuda", requires_grad=True)
                    a2 = a_base2.transpose(-2, -1) if ta else a_base2
                    b2 = b_base2.transpose(-2, -1) if tb else b_base2
                    y2 = torch.matmul(a2, b2)
                    ga2, gb2 = torch.autograd.grad(y2, (a2, b2), grad_outputs=g)
                    jt.sync_all(True)
                    np.testing.assert_allclose(ga2.cpu().numpy(), da_ref, rtol=1e-4, atol=1e-4)
                    np.testing.assert_allclose(gb2.cpu().numpy(), db_ref, rtol=1e-4, atol=1e-4)

    def test_strided_qkv_unbind_zero_python_functions_and_parity(self):
        torch.manual_seed(7)
        B, N, H, D = 8, 17, 4, 16
        qkv = torch.randn(B, N, 3 * H * D, device="cuda", requires_grad=True)
        qkv_v = qkv.reshape(B, N, 3, H, D).permute(2, 0, 3, 1, 4)
        q, k, v = qkv_v.unbind(0)

        fn_calls = []
        orig_call = jt.Function.__call__

        def spy(self_fn, *args, **kwargs):
            fn_calls.append(type(self_fn).__name__)
            return orig_call(self_fn, *args, **kwargs)

        jt.Function.__call__ = spy
        try:
            attn = (q * 0.25) @ k.transpose(-2, -1)
            out = attn @ v
            out.sum().backward()
            jt.sync_all(True)
        finally:
            jt.Function.__call__ = orig_call

        self.assertEqual(fn_calls, [])

        # Compare against explicit contiguous matmul reference
        qkv_ref = qkv.detach().clone().requires_grad_(True)
        qr, kr, vr = qkv_ref.reshape(B, N, 3, H, D).permute(2, 0, 3, 1, 4).unbind(0)
        attn_ref = (qr * 0.25).contiguous() @ kr.transpose(-2, -1).contiguous()
        out_ref = attn_ref @ vr.contiguous()
        out_ref.sum().backward()
        jt.sync_all(True)

        np.testing.assert_allclose(
            out.detach().cpu().numpy(), out_ref.detach().cpu().numpy(), rtol=1e-4, atol=1e-4
        )
        np.testing.assert_allclose(
            qkv.grad.cpu().numpy(), qkv_ref.grad.cpu().numpy(), rtol=1e-4, atol=1e-4
        )

    def test_higher_order_create_graph_all_transpose_combinations(self):
        rng = np.random.default_rng(99)
        for rank_prefix in ((), (3,), (2, 2)):
            a_shape = rank_prefix + (5, 7)
            b_shape = rank_prefix + (7, 4)
            a_np = rng.standard_normal(a_shape).astype(np.float32)
            b_np = rng.standard_normal(b_shape).astype(np.float32)
            u_np = rng.standard_normal(a_shape).astype(np.float32)
            v_np = rng.standard_normal(b_shape).astype(np.float32)

            for ta in (False, True):
                for tb in (False, True):
                    a_base_np = np.swapaxes(a_np, -2, -1).copy() if ta else a_np.copy()
                    b_base_np = np.swapaxes(b_np, -2, -1).copy() if tb else b_np.copy()

                    # Fast transposed path
                    a0 = torch.tensor(a_base_np, device="cuda", requires_grad=True)
                    b0 = torch.tensor(b_base_np, device="cuda", requires_grad=True)
                    at0 = a0.transpose(-2, -1) if ta else a0
                    bt0 = b0.transpose(-2, -1) if tb else b0
                    loss0 = ((at0 @ bt0) ** 2).sum()
                    ga0, gb0 = torch.autograd.grad(loss0, (a0, b0), create_graph=True)
                    u = torch.tensor(np.swapaxes(u_np, -2, -1) if ta else u_np, device="cuda")
                    v = torch.tensor(np.swapaxes(v_np, -2, -1) if tb else v_np, device="cuda")
                    h_a0, h_b0 = torch.autograd.grad((ga0 * u).sum() + (gb0 * v).sum(), (a0, b0))

                    # Reference using materialized contiguous operands
                    a1 = torch.tensor(a_base_np, device="cuda", requires_grad=True)
                    b1 = torch.tensor(b_base_np, device="cuda", requires_grad=True)
                    at1 = a1.transpose(-2, -1).contiguous() if ta else a1
                    bt1 = b1.transpose(-2, -1).contiguous() if tb else b1
                    loss1 = ((at1 @ bt1) ** 2).sum()
                    ga1, gb1 = torch.autograd.grad(loss1, (a1, b1), create_graph=True)
                    h_a1, h_b1 = torch.autograd.grad((ga1 * u).sum() + (gb1 * v).sum(), (a1, b1))
                    jt.sync_all(True)

                    np.testing.assert_allclose(
                        h_a0.cpu().numpy(), h_a1.cpu().numpy(), rtol=1e-3, atol=1e-3
                    )
                    np.testing.assert_allclose(
                        h_b0.cpu().numpy(), h_b1.cpu().numpy(), rtol=1e-3, atol=1e-3
                    )

    def test_inplace_version_checks_and_non_grad_operand_mutation(self):
        # 1) Mutating a saved operand needed for backward must raise RuntimeError
        for mutate_which in ("a", "b"):
            x = (torch.randn(2, 4, 6, device="cuda") * 1.0).requires_grad_(True)
            k = (torch.randn(2, 5, 6, device="cuda") * 1.0).requires_grad_(True)
            y = x @ k.transpose(-2, -1)
            with torch.no_grad():
                if mutate_which == "a":
                    x.add_(1.0)
                else:
                    k.add_(1.0)
            with self.assertRaisesRegex(RuntimeError, "modified by an inplace operation"):
                y.sum().backward()

        # 2) When b does not require grad, a is not saved so mutating a is allowed,
        #    whereas b IS saved for da so mutating b must raise.
        x = (torch.randn(2, 4, 6, device="cuda") * 1.0).requires_grad_(True)
        k = torch.randn(2, 5, 6, device="cuda")
        y = x @ k.transpose(-2, -1)
        with torch.no_grad():
            x.add_(1.0)
        y.sum().backward()
        jt.sync_all(True)
        self.assertIsNotNone(x.grad)

        x2 = (torch.randn(2, 4, 6, device="cuda") * 1.0).requires_grad_(True)
        k2 = torch.randn(2, 5, 6, device="cuda")
        y2 = x2 @ k2.transpose(-2, -1)
        k2.add_(1.0)
        with self.assertRaisesRegex(RuntimeError, "modified by an inplace operation"):
            y2.sum().backward()

        # 3) When a does not require grad, b is not saved so mutating b is allowed.
        x3 = torch.randn(2, 4, 6, device="cuda")
        k3 = (torch.randn(2, 5, 6, device="cuda") * 1.0).requires_grad_(True)
        y3 = x3 @ k3.transpose(-2, -1)
        with torch.no_grad():
            k3.add_(1.0)
        y3.sum().backward()
        jt.sync_all(True)
        self.assertIsNotNone(k3.grad)

    def test_self_alias_half_dtypes_and_saved_tensors_hooks(self):
        # Self-aliasing v @ v and x @ x.T
        x = torch.randn(3, 6, 6, device="cuda", requires_grad=True)
        v = x.transpose(-2, -1)
        y = v @ v
        y.sum().backward()
        jt.sync_all(True)

        x_ref = x.detach().clone().requires_grad_(True)
        v_ref = x_ref.transpose(-2, -1).contiguous()
        y_ref = v_ref @ v_ref
        y_ref.sum().backward()
        jt.sync_all(True)
        np.testing.assert_allclose(
            x.grad.cpu().numpy(), x_ref.grad.cpu().numpy(), rtol=1e-4, atol=1e-4
        )

        # Half / BF16 parity with promoted float32 loss
        for dt in (torch.float16, torch.bfloat16):
            a = torch.randn(2, 3, 8, 16, device="cuda", dtype=dt, requires_grad=True)
            b = torch.randn(2, 3, 12, 16, device="cuda", dtype=dt, requires_grad=True)
            y = a @ b.transpose(-2, -1)
            y.float().sum().backward()
            jt.sync_all(True)
            self.assertEqual(y.dtype, dt)
            self.assertEqual(a.grad.dtype, dt)
            self.assertEqual(b.grad.dtype, dt)

            a_r = a.detach().clone().requires_grad_(True)
            b_r = b.detach().clone().requires_grad_(True)
            y_r = a_r @ b_r.transpose(-2, -1).contiguous()
            y_r.float().sum().backward()
            jt.sync_all(True)
            tol = 2e-2 if dt == torch.bfloat16 else 5e-3
            np.testing.assert_allclose(
                a.grad.float().cpu().numpy(), a_r.grad.float().cpu().numpy(), rtol=tol, atol=tol
            )
            np.testing.assert_allclose(
                b.grad.float().cpu().numpy(), b_r.grad.float().cpu().numpy(), rtol=tol, atol=tol
            )

        # saved_tensors_hooks must still observe saved tensors
        packed = []
        unpacked = []

        def pack(t):
            packed.append(tuple(t.shape))
            return t

        def unpack(t):
            unpacked.append(tuple(t.shape))
            return t

        a = torch.randn(2, 4, 6, device="cuda", requires_grad=True)
        b = torch.randn(2, 5, 6, device="cuda", requires_grad=True)
        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            y = a @ b.transpose(-2, -1)
        y.sum().backward()
        jt.sync_all(True)
        self.assertGreater(len(packed), 0)
        self.assertGreater(len(unpacked), 0)


if __name__ == "__main__":
    unittest.main()
