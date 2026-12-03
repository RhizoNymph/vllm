# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The mHC custom ops' native path against their CUDA (TileLang) path.

`forward_native` of `MHCPreOp` / `MHCFusedPostPreOp` must honour the fused
RMSNorm (`norm_weight`, `norm_eps`) the CUDA and ROCm paths apply to
`layer_input`. On CUDA the default dispatch (TileLang, plus DeepGEMM's TF32
prenorm GEMM where supported) is compared with the native path at the
GLM-5.3-Flash geometry (hidden 4096, hc_mult 4); this is what checks the
TileLang kernels JIT and run correctly on SM8x.
"""

import pytest
import torch

import vllm.model_executor.kernels.mhc  # noqa: F401  (registers the custom ops)
from vllm.model_executor.layers.mhc import MHCFusedPostPreOp, MHCPostOp, MHCPreOp



@pytest.fixture(autouse=True)
def _vllm_config():
    """The mHC CustomOps read the current vLLM config when built."""
    from vllm.config import VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig()):
        yield


HC = 4
RMS_EPS, NORM_EPS, HC_EPS, POST_MULT, REPEAT = 1e-6, 1e-5, 1e-6, 2.0, 20

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _case(num_tokens: int, hidden: int, device: str, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    n_out = HC * (2 + HC)
    residual = torch.randn(num_tokens, HC, hidden, generator=g).bfloat16()
    x = torch.randn(num_tokens, hidden, generator=g).bfloat16()
    post = torch.rand(num_tokens, HC, 1, generator=g) * POST_MULT
    comb = torch.softmax(torch.randn(num_tokens, HC, HC, generator=g), dim=-1)
    fn = (torch.randn(n_out, HC * hidden, generator=g) * 1e-2).bfloat16().float()
    scale = torch.rand(3, generator=g) + 0.5
    base = torch.randn(n_out, generator=g) * 0.1
    norm = (1.0 + 0.2 * torch.randn(hidden, generator=g)).bfloat16()
    tensors = dict(
        residual=residual,
        x=x,
        post=post,
        comb=comb,
        fn=fn,
        scale=scale,
        base=base,
        norm=norm,
    )
    return {k: v.to(device) for k, v in tensors.items()}


def _mix_args(t):
    return (t["fn"], t["scale"], t["base"], RMS_EPS, HC_EPS, HC_EPS, POST_MULT, REPEAT)


def _rms_norm_ref(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x32 = x.float()
    normed = x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + eps)
    return (normed.to(weight.dtype) * weight).to(x.dtype)


def _pre(op: MHCPreOp, t, method: str, norm: bool):
    kwargs = dict(norm_weight=t["norm"], norm_eps=NORM_EPS) if norm else {}
    return getattr(op, method)(t["residual"], *_mix_args(t), **kwargs)


def _fused(op: MHCFusedPostPreOp, t, method: str, norm: bool):
    kwargs = dict(norm_weight=t["norm"], norm_eps=NORM_EPS) if norm else {}
    return getattr(op, method)(
        t["x"], t["residual"], t["post"], t["comb"], *_mix_args(t), **kwargs
    )


# ---------------------------------------------------------------------------
# forward_native applies the fused RMSNorm weight
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
@torch.inference_mode()
def test_pre_native_applies_norm_weight(device):
    t = _case(9, 256, device)
    op = MHCPreOp()
    post, comb, layer_input = _pre(op, t, "forward_native", norm=False)
    n_post, n_comb, n_layer_input = _pre(op, t, "forward_native", norm=True)

    assert torch.equal(n_post, post) and torch.equal(n_comb, comb)
    assert n_layer_input.dtype == torch.bfloat16
    torch.testing.assert_close(
        n_layer_input, _rms_norm_ref(layer_input, t["norm"], NORM_EPS)
    )


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
@torch.inference_mode()
def test_fused_post_pre_native_applies_norm_weight(device):
    t = _case(9, 256, device)
    op = MHCFusedPostPreOp()
    residual, post, comb, layer_input = _fused(op, t, "forward_native", norm=False)
    n_residual, n_post, n_comb, n_layer_input = _fused(
        op, t, "forward_native", norm=True
    )

    assert torch.equal(n_residual, residual)
    assert torch.equal(n_post, post) and torch.equal(n_comb, comb)
    torch.testing.assert_close(
        n_layer_input, _rms_norm_ref(layer_input, t["norm"], NORM_EPS)
    )


@torch.inference_mode()
def test_fused_post_pre_native_is_post_then_pre():
    t = _case(9, 256, "cpu")
    residual, post, comb, layer_input = _fused(
        MHCFusedPostPreOp(), t, "forward_native", norm=True
    )
    expected_residual = MHCPostOp().forward_native(
        t["x"], t["residual"], t["post"], t["comb"]
    )
    expected = MHCPreOp().forward_native(
        expected_residual, *_mix_args(t), norm_weight=t["norm"], norm_eps=NORM_EPS
    )
    assert torch.equal(residual, expected_residual)
    for got, want in zip((post, comb, layer_input), expected):
        assert torch.equal(got, want)


# ---------------------------------------------------------------------------
# CUDA dispatch (TileLang) against native
# ---------------------------------------------------------------------------

# Mixing coefficients are FP32; the TileLang path may use a TF32 prenorm GEMM
# and a different reduction order. BF16 outputs are compared at a couple of
# BF16 ulps.
MIX_TOL = dict(atol=5e-3, rtol=5e-3)
BF16_TOL = dict(atol=3e-2, rtol=2e-2)
# Up to 32 rows the fused kernel projects the unrounded FP32 post output; the
# native path projects the BF16-rounded stream, which moves the coefficients
# by more than the GEMM's own error.
FUSED_MIX_TOL = dict(atol=2e-2, rtol=2e-2)

TOKENS = [1, 7, 32, 33, 257, 2048]


@requires_cuda
@pytest.mark.parametrize("num_tokens", TOKENS)
@pytest.mark.parametrize("hidden", [4096])
@pytest.mark.parametrize("norm", [False, True])
@torch.inference_mode()
def test_pre_cuda_matches_native(num_tokens, hidden, norm):
    t = _case(num_tokens, hidden, "cuda", seed=num_tokens)
    op = MHCPreOp()
    got = _pre(op, t, "forward_cuda", norm)
    want = _pre(op, t, "forward_native", norm)
    torch.testing.assert_close(got[0], want[0], **MIX_TOL)
    torch.testing.assert_close(got[1], want[1], **MIX_TOL)
    torch.testing.assert_close(got[2], want[2], **BF16_TOL)


@requires_cuda
@pytest.mark.parametrize("num_tokens", TOKENS)
@pytest.mark.parametrize("hidden", [4096])
@torch.inference_mode()
def test_post_cuda_matches_native(num_tokens, hidden):
    t = _case(num_tokens, hidden, "cuda", seed=num_tokens)
    op = MHCPostOp()
    args = (t["x"], t["residual"], t["post"], t["comb"])
    torch.testing.assert_close(
        op.forward_cuda(*args), op.forward_native(*args), **BF16_TOL
    )


@requires_cuda
@pytest.mark.parametrize("num_tokens", TOKENS)
@pytest.mark.parametrize("hidden", [4096])
@pytest.mark.parametrize("norm", [False, True])
@torch.inference_mode()
def test_fused_post_pre_cuda_matches_native(num_tokens, hidden, norm):
    t = _case(num_tokens, hidden, "cuda", seed=num_tokens)
    op = MHCFusedPostPreOp()
    got = _fused(op, t, "forward_cuda", norm)
    want = _fused(op, t, "forward_native", norm)
    torch.testing.assert_close(got[0], want[0], **BF16_TOL)
    torch.testing.assert_close(got[1], want[1], **FUSED_MIX_TOL)
    torch.testing.assert_close(got[2], want[2], **FUSED_MIX_TOL)
    torch.testing.assert_close(got[3], want[3], **BF16_TOL)


@requires_cuda
@torch.inference_mode()
def test_default_dispatch_is_cuda_path():
    """On CUDA the ops dispatch to forward_cuda (TileLang), not native."""
    for op in (MHCPreOp(), MHCPostOp(), MHCFusedPostPreOp()):
        assert op._forward_method == op.forward_cuda
