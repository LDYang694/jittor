"""Regression and parity tests for general head-dim (1 <= D <= 160) SM80+ CUDA SDPA."""

from unittest import mock

import numpy as np
import pytest
import jittor as jt
import torch
import torch.nn.functional as F

from jittor._runtime.dispatch import backend_op
from jittor.backends.cuda.kernels.nn import flash_attention_cuda, short_attention_cuda
from tests._helpers import capability


def _active_cuda_supports_sm80():
    archs = tuple(int(a) for a in (getattr(jt.flags, "cuda_archs", None) or ()))
    return bool(archs) and min(archs) >= 80


def _ref_sdpa_fp32(q, k, v, *, is_causal=False, scale=None, enable_gqa=False):
    qf = q.float()
    kf = k.float()
    vf = v.float()
    if enable_gqa and qf.shape[1] != kf.shape[1]:
        rep = qf.shape[1] // kf.shape[1]
        kf = kf.repeat_interleave(rep, dim=1)
        vf = vf.repeat_interleave(rep, dim=1)
    s = (1.0 / (qf.shape[-1] ** 0.5)) if scale is None else float(scale)
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * s
    if is_causal:
        lq, lk = qf.shape[2], kf.shape[2]
        mask = torch.triu(torch.ones((lq, lk), device=q.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, vf)


@pytest.fixture(autouse=True)
def _require_cuda_sm80():
    capability.require_accelerator("cuda")
    if not _active_cuda_supports_sm80():
        pytest.skip("SM80+ required for 16-bit TensorCore SDPA")
    with jt.flag_scope(use_cuda=1, amp_reg=0):
        yield


@pytest.mark.parametrize("dtype,tol", [(torch.float16, 1e-2), (torch.bfloat16, 2e-2)])
@pytest.mark.parametrize("d", [1, 7, 16, 33, 40, 48, 63, 72, 80, 96, 127, 144, 159, 160])
@pytest.mark.parametrize("is_causal", [False, True])
def test_fast_sdpa_general_head_dims_direct_and_graph_parity(dtype, tol, d, is_causal):
    """Direct-exec and FastSdpaOp graph node match FP32 reference across 1 <= D <= 160."""
    torch.manual_seed(1000 + d)
    b, hq, hkv, lq, lk = 2, 4, 2, 70, 97
    q = torch.randn((b, hq, lq, d), device="cuda", dtype=dtype) * 0.2
    k = torch.randn((b, hkv, lk, d), device="cuda", dtype=dtype) * 0.2
    v = torch.randn((b, hkv, lk, d), device="cuda", dtype=dtype) * 0.2
    jt.sync_all(True)

    sdpa_op = backend_op("sdpa")
    with torch.no_grad():
        out_direct = sdpa_op(q, k, v, is_causal, False, None)
        assert out_direct is not None and out_direct.is_finished
        assert out_direct.shape == (b, hq, lq, d)

        qp = q + 0.0
        assert not qp.is_finished
        out_graph = sdpa_op(qp, k, v, is_causal, True, None)
        assert out_graph is not None and out_graph._producer_op() == "fast_sdpa"
        ref = _ref_sdpa_fp32(q, k, v, is_causal=is_causal, enable_gqa=True)
    jt.sync_all(True)

    np.testing.assert_allclose(
        out_direct.float().cpu().numpy(), out_graph.float().cpu().numpy(), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(out_direct.float().cpu().numpy(), ref.cpu().numpy(), rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype,tol", [(torch.float16, 1e-2), (torch.bfloat16, 2e-2)])
@pytest.mark.parametrize(
    "shape_q,shape_kv",
    [
        ((2, 8, 256, 40), (2, 8, 256, 40)),
        ((2, 8, 256, 40), (2, 8, 77, 40)),
        ((2, 8, 128, 80), (2, 8, 128, 80)),
        ((2, 8, 128, 80), (2, 8, 77, 80)),
        ((2, 8, 128, 160), (2, 8, 128, 160)),
        ((2, 8, 64, 160), (2, 8, 77, 160)),
    ],
)
def test_sdpa_functional_routes_sd15_and_non_pow2_shapes_to_backend_sdpa(
    dtype, tol, shape_q, shape_kv
):
    """F.scaled_dot_product_attention routes FP16 (Lq,Lk>=64) and BF16 (Lq,Lk>=128) to backend_op('sdpa')."""
    torch.manual_seed(42)
    b, h, lq, d = shape_q
    lk = shape_kv[2]
    q = (torch.randn((b, lq, h, d), device="cuda", dtype=dtype) * 0.2).transpose(1, 2)
    k = (torch.randn((b, lk, h, d), device="cuda", dtype=dtype) * 0.2).transpose(1, 2)
    v = (torch.randn((b, lk, h, d), device="cuda", dtype=dtype) * 0.2).transpose(1, 2)
    jt.sync_all(True)

    hits = []
    mod = short_attention_cuda if dtype == torch.float16 else flash_attention_cuda
    orig = mod._BACKEND_SDPA

    def spy(*args, **kwargs):
        res = orig(*args, **kwargs)
        if res is not None:
            hits.append(tuple(res.shape))
        return res

    expect_hit = (dtype == torch.float16 and lq >= 64 and lk >= 64) or (
        dtype == torch.bfloat16 and lq >= 128 and lk >= 128
    )
    with torch.no_grad():
        with mock.patch.object(mod, "_BACKEND_SDPA", side_effect=spy):
            out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        ref = _ref_sdpa_fp32(q, k, v, is_causal=False)
    jt.sync_all(True)

    if expect_hit:
        assert len(hits) == 1, f"Expected backend_op('sdpa') hit for {dtype} {shape_q}/{shape_kv}"
    np.testing.assert_allclose(out.float().cpu().numpy(), ref.cpu().numpy(), rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("d", [33, 40, 80, 160])
@pytest.mark.parametrize("scale", [None, 0.0, -0.25])
def test_fast_sdpa_general_head_dims_edge_scales_offsets_and_overflow(dtype, d, scale):
    """Edge scales (0, negative), misaligned offsets, large finite values, and bounds decline."""
    sdpa_op = backend_op("sdpa")
    # 1. Large finite Q=K=12288 must not overflow softmax exp2
    q_big = torch.full((1, 2, 65, d), 12288.0, device="cuda", dtype=dtype)
    k_big = torch.full((1, 2, 65, d), 12288.0, device="cuda", dtype=dtype)
    v_big = torch.ones((1, 2, 65, d), device="cuda", dtype=dtype)
    jt.sync_all(True)
    with torch.no_grad():
        out = sdpa_op(q_big, k_big, v_big, True, False, scale)
        assert out is not None and out.is_finished
    arr = out.float().cpu().numpy()
    assert np.all(np.isfinite(arr))
    np.testing.assert_allclose(arr, 1.0, rtol=1e-2, atol=1e-2)

    # 2. Misaligned storage offset (offset=3) with seq_major_out=True
    b, h, lq = 1, 2, 67
    n = b * h * lq * d
    off = 3
    torch.manual_seed(77 + d)
    q_s = (torch.randn((n + off + 8,), device="cuda", dtype=dtype) * 0.2)[off:off + n].view(b, h, lq, d)
    k_s = (torch.randn((n + off + 8,), device="cuda", dtype=dtype) * 0.2)[off:off + n].view(b, h, lq, d)
    v_s = (torch.randn((n + off + 8,), device="cuda", dtype=dtype) * 0.2)[off:off + n].view(b, h, lq, d)
    jt.sync_all(True)
    with torch.no_grad():
        out_off = sdpa_op(q_s, k_s, v_s, False, True, scale)
        assert out_off is not None and out_off.is_finished
        ref_off = _ref_sdpa_fp32(q_s, k_s, v_s, is_causal=False, scale=scale)
    tol = 1e-2 if dtype == torch.float16 else 2e-2
    np.testing.assert_allclose(out_off.float().cpu().numpy(), ref_off.cpu().numpy(), rtol=tol, atol=tol)


def test_fast_sdpa_unsupported_head_dims_decline_cleanly():
    sdpa_op = backend_op("sdpa")
    with torch.no_grad():
        # D > 160 declines for FP16/BF16
        q161 = torch.randn((1, 2, 64, 161), device="cuda", dtype=torch.float16)
        assert sdpa_op(q161, q161, q161, False, False, None) is None
        # Non-(64, 128) still declines for FP32
        q40_f32 = torch.randn((1, 2, 64, 40), device="cuda", dtype=torch.float32)
        assert sdpa_op(q40_f32, q40_f32, q40_f32, False, False, None) is None
