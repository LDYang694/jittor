"""Regression tests for the C++ F.batch_norm eval fast path."""
import inspect
import unittest

import jittor as jt
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from jittor._runtime.dispatch import override_kernel
from jittor.nn.functional import normalization as jt_norm


def _np_ref(x, rm, rv, w=None, b=None, eps=1e-5):
    x_np = x.detach().double().cpu().numpy()
    rm_np = rm.detach().double().cpu().numpy()
    rv_np = rv.detach().double().cpu().numpy()
    scale = 1.0 / np.sqrt(rv_np + eps)
    if w is not None:
        scale = scale * w.detach().double().cpu().numpy()
    shift = -rm_np * scale
    if b is not None:
        shift = shift + b.detach().double().cpu().numpy()
    shape = [1] * x_np.ndim
    shape[1] = -1
    return x_np * scale.reshape(shape) + shift.reshape(shape)


class TestFastFunctionalBatchNormEval(unittest.TestCase):
    def test_eval_parity_ranks_dtypes_and_affine_variants(self):
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            for shape in ((2, 4), (2, 4, 5), (2, 4, 5, 6), (2, 4, 2, 3, 3)):
                torch.manual_seed(7)
                x = torch.randn(*shape, device=dev)
                rm = torch.randn(4, device=dev)
                rv = torch.rand(4, device=dev) + 0.5
                w = torch.randn(4, device=dev)
                b = torch.randn(4, device=dev)
                ref = _np_ref(x, rm, rv, w, b, eps=1e-4)
                with torch.inference_mode():
                    y0 = F.batch_norm(x, rm, rv, w, b, training=False, eps=1e-4)
                    y1 = F.batch_norm(x, rm, rv, weight=w, bias=b, training=False, momentum=0.2, eps=1e-4)
                    jt.sync_all(True)
                np.testing.assert_allclose(y0.cpu().numpy(), ref, rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(y1.cpu().numpy(), ref, rtol=1e-5, atol=1e-5)
                np.testing.assert_array_equal(y0.cpu().numpy(), y1.cpu().numpy())

            # Affine variants: None/None, weight-only, bias-only
            x4 = torch.randn(2, 4, 4, 4, device=dev)
            rm = torch.randn(4, device=dev)
            rv = torch.rand(4, device=dev) + 0.5
            w = torch.randn(4, device=dev)
            b = torch.randn(4, device=dev)
            for ww, bb in ((None, None), (w, None), (None, b)):
                ref = _np_ref(x4, rm, rv, ww, bb)
                with torch.inference_mode():
                    y0 = F.batch_norm(x4, rm, rv, ww, bb, training=False)
                    y1 = F.batch_norm(x4, rm, rv, ww, bb, training=False)
                    jt.sync_all(True)
                np.testing.assert_allclose(y0.cpu().numpy(), ref, rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(y1.cpu().numpy(), ref, rtol=1e-5, atol=1e-5)

            if dev == "cuda":
                for dt in (torch.float16, torch.bfloat16, torch.float64):
                    xh = x4.to(dt)
                    rm_h = rm.to(torch.float32 if dt != torch.float64 else torch.float64)
                    rv_h = rv.to(torch.float32 if dt != torch.float64 else torch.float64)
                    w_h = w.to(rm_h.dtype)
                    b_h = b.to(rm_h.dtype)
                    ref = _np_ref(xh, rm_h, rv_h, w_h, b_h)
                    with torch.inference_mode():
                        y0 = F.batch_norm(xh, rm_h, rv_h, w_h, b_h, training=False)
                        y1 = F.batch_norm(xh, rm_h, rv_h, w_h, b_h, training=False)
                        jt.sync_all(True)
                    self.assertEqual(y0.dtype, dt)
                    self.assertEqual(y1.dtype, dt)
                    tol = 2e-2 if dt == torch.bfloat16 else (5e-3 if dt == torch.float16 else 1e-10)
                    got = y1.cpu().numpy() if dt == torch.float64 else y1.float().cpu().numpy()
                    np.testing.assert_allclose(got, ref, rtol=tol, atol=tol)

    def test_invalidation_on_inplace_mutation_eps_and_exposed_storage(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        x = torch.randn(2, 4, 4, 4, device="cuda")
        rm = torch.randn(4, device="cuda")
        rv = torch.rand(4, device="cuda") + 0.5
        w = torch.nn.Parameter(torch.randn(4, device="cuda"))
        b = torch.nn.Parameter(torch.randn(4, device="cuda"))
        with torch.inference_mode():
            # Warm cache + hit C++ fast path
            _ = F.batch_norm(x, rm, rv, w, b, training=False, eps=1e-5)
            _ = F.batch_norm(x, rm, rv, w, b, training=False, eps=1e-5)

            # In-place mutation of each buffer/param must invalidate cache
            for target in (rm, rv, w, b):
                target.add_(0.25)
                y = F.batch_norm(x, rm, rv, w, b, training=False, eps=1e-5)
                jt.sync_all(True)
                np.testing.assert_allclose(
                    y.cpu().numpy(), _np_ref(x, rm, rv, w, b, eps=1e-5), rtol=1e-5, atol=1e-5
                )

            # Different eps must not reuse stale coefficients
            y_eps = F.batch_norm(x, rm, rv, w, b, training=False, eps=1e-1)
            jt.sync_all(True)
            np.testing.assert_allclose(
                y_eps.cpu().numpy(), _np_ref(x, rm, rv, w, b, eps=1e-1), rtol=1e-5, atol=1e-5
            )

            # Exposed raw storage pointer disables host cache cleanly
            _ = rv._storage_address
            rv.add_(0.5)
            y_exp = F.batch_norm(x, rm, rv, w, b, training=False, eps=1e-5)
            jt.sync_all(True)
            np.testing.assert_allclose(
                y_exp.cpu().numpy(), _np_ref(x, rm, rv, w, b, eps=1e-5), rtol=1e-5, atol=1e-5
            )

    def test_wrapped_attribute_and_fx_target_contract(self):
        self.assertTrue(hasattr(F.batch_norm, "__wrapped__"))
        self.assertIs(F.batch_norm.__wrapped__, jt_norm.batch_norm)
        self.assertIs(inspect.unwrap(F.batch_norm), jt_norm.batch_norm)
        self.assertFalse(hasattr(F.relu, "__wrapped__"))
        self.assertIs(inspect.unwrap(F.relu), F.relu)

        class Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("rm", torch.zeros(4))
                self.register_buffer("rv", torch.ones(4))

            def forward(self, inp):
                return F.batch_norm(inp, self.rm, self.rv, training=False)

        gm = torch.fx.symbolic_trace(Mod())
        ops = [node.target for node in gm.graph.nodes if node.op == "call_function"]
        self.assertIn(F.batch_norm.__wrapped__, ops)

    def test_respects_overrides_training_autograd_and_dispatch_mode(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        x = torch.randn(2, 4, 4, 4, device="cuda")
        rm = torch.randn(4, device="cuda")
        rv = torch.rand(4, device="cuda") + 0.5
        w = torch.nn.Parameter(torch.randn(4, device="cuda"))
        b = torch.nn.Parameter(torch.randn(4, device="cuda"))

        with torch.inference_mode():
            # Populate cache first
            _ = F.batch_norm(x, rm, rv, w, b, training=False)

            # 1) override_kernel("nn.batch_norm.eval", ...) must bypass C++ fast path
            seen = []
            def custom_eval(inp, weight, bias, rmean, rvar, eps):
                seen.append(True)
                return inp + 1.0

            with override_kernel("nn.batch_norm.eval", "*", custom_eval, priority=100):
                y = F.batch_norm(x, rm, rv, w, b, training=False)
                jt.sync_all(True)
                self.assertEqual(len(seen), 1)
                np.testing.assert_allclose(y.cpu().numpy(), (x + 1.0).cpu().numpy(), rtol=1e-6, atol=1e-6)

            # 2) Monkeypatching normalization._batch_norm_eval must invalidate C++ fast path
            orig_eval = jt_norm._batch_norm_eval
            monkey_seen = []
            def patched_eval(*args, **kwargs):
                monkey_seen.append(True)
                return orig_eval(*args, **kwargs)

            jt_norm._batch_norm_eval = patched_eval
            try:
                _ = F.batch_norm(x, rm, rv, w, b, training=False)
                self.assertEqual(len(monkey_seen), 1)
            finally:
                jt_norm._batch_norm_eval = orig_eval

        # 3) Autograd enabled (eval mode with requires_grad=True) must compute gradients
        xg = x.detach().clone().requires_grad_(True)
        w.grad = None
        b.grad = None
        yg = F.batch_norm(xg, rm, rv, w, b, training=False)
        yg.sum().backward()
        jt.sync_all(True)
        self.assertIsNotNone(xg.grad)
        self.assertIsNotNone(w.grad)
        self.assertIsNotNone(b.grad)

        # 4) training=True must update running stats
        rm_before = rm.detach().cpu().numpy().copy()
        _ = F.batch_norm(x, rm, rv, w, b, training=True, momentum=0.5)
        jt.sync_all(True)
        self.assertFalse(np.allclose(rm.detach().cpu().numpy(), rm_before))

        # 5) TorchDispatchMode must observe ops even after CUDA eval cache is warm
        class RecordDispatch(TorchDispatchMode):
            def __init__(self):
                self.seen = []

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                self.seen.append(str(func))
                return func(*args, **(kwargs or {}))

        with torch.inference_mode():
            _ = F.batch_norm(x, rm, rv, w, b, training=False)
            _ = F.batch_norm(x, rm, rv, w, b, training=False)
            mode = RecordDispatch()
            with mode:
                y_dm = F.batch_norm(x, rm, rv, w, b, training=False)
            jt.sync_all(True)
            self.assertGreater(len(mode.seen), 0)
            np.testing.assert_allclose(
                y_dm.cpu().numpy(), _np_ref(x, rm, rv, w, b), rtol=1e-5, atol=1e-5
            )

        # 6) _jt_conv_affine / _jt_depthwise_affine offer on x must fall back to Python
        with torch.inference_mode():
            _ = F.batch_norm(x, rm, rv, w, b, training=False)
            x_offer = x + 0.0
            offer_seen = []
            def fake_offer(scale, shift):
                offer_seen.append((scale, shift))
                return x_offer * 2.0
            x_offer._jt_depthwise_affine = (x_offer.id, fake_offer)
            y_offer = F.batch_norm(x_offer, rm, rv, w, b, training=False)
            jt.sync_all(True)
            self.assertEqual(len(offer_seen), 1)
            np.testing.assert_allclose(y_offer.cpu().numpy(), (x * 2.0).cpu().numpy(), rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
