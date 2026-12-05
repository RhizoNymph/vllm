# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash pipeline parallelism: the decoder stack split across stages.

An mHC decoder layer defers its final ``hc_post`` into the next layer's fused
post + pre op, returning ``(x, residual, post, comb)`` instead of the completed
multi-stream residual. A pipeline stage has no next layer for its last layer, so
it must complete that ``hc_post`` and send the ``[T, hc_mult, H]`` residual
stream; the next stage's first layer then runs a standalone pre op on it.

These tests run the real ``Glm5NextModel.forward`` and the real mHC ops over a
few decoder layers whose attention and MLP are deterministic stand-ins (the
KDA and sparse MLA kernels need a forward context and an attention backend),
once on a single stage and once split over two or three stages with the
intermediate tensors handed across, and compare the outputs.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.model_executor.layers.mhc import (
    MHCFusedPostPreOp,
    MHCPostOp,
    MHCPreOp,
)
from vllm.models.glm5next.common import model as glm
from vllm.sequence import IntermediateTensors


@pytest.fixture(autouse=True)
def _vllm_config():
    """The mHC CustomOps read the current vLLM config when built."""
    from vllm.config import VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig()):
        yield


N = 4  # hc_mult, as in GLM-5.3-Flash
NUM_LAYERS = 6
VOCAB = 97
RMS_EPS = 1e-6
HC_EPS = 1e-6
SINKHORN_ITERS = 20


def _cases() -> list:
    cases = [pytest.param("cpu", "native", 256, id="cpu-native")]
    cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
    cases += [
        pytest.param("cuda", "native", 4096, id="cuda-native", marks=cuda),
        pytest.param("cuda", "dispatch", 4096, id="cuda-dispatch", marks=cuda),
    ]
    return cases


# ---------------------------------------------------------------------------
# Stand-ins
# ---------------------------------------------------------------------------


class _Mix(nn.Module):
    """A deterministic token-wise sublayer: tanh(x @ W), in the input dtype."""

    def __init__(self, hidden: int, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        weight = torch.randn(hidden, hidden, generator=gen) / hidden**0.5
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.o_proj = SimpleNamespace(reduce_results=True)

    def forward(self, hidden_states=None, positions=None, x=None):
        h = hidden_states if hidden_states is not None else x
        return torch.tanh(h.float() @ self.weight.float()).to(h.dtype)


class _Norm(nn.Module):
    """The fields the mHC path reads from an RMSNorm (weight, epsilon)."""

    def __init__(self, hidden: int, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        weight = 1.0 + 0.1 * torch.randn(hidden, generator=gen)
        self.weight = nn.Parameter(weight.bfloat16(), requires_grad=False)
        self.variance_epsilon = RMS_EPS


class _FinalNorm(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        return (x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + 1e-6)).to(
            x.dtype
        )


def _ops(backend: str) -> tuple[MHCPreOp, MHCPostOp, MHCFusedPostPreOp]:
    ops = MHCPreOp(), MHCPostOp(), MHCFusedPostPreOp()
    if backend == "native":
        for op in ops:
            op._forward_method = op.forward_native
    return ops


def _mhc_layer(idx: int, hidden: int, backend: str) -> glm.Glm5NextDecoderLayer:
    gen = torch.Generator().manual_seed(1000 + idx)
    mix_hc = (2 + N) * N

    def _param(*shape: int, scale: float) -> nn.Parameter:
        value = scale * torch.randn(*shape, generator=gen)
        return nn.Parameter(value, requires_grad=False)

    pre, post, fused = _ops(backend)
    layer = object.__new__(glm.Glm5NextDecoderLayer)
    nn.Module.__init__(layer)
    attrs = dict(
        layer_idx=idx,
        hidden_size=hidden,
        num_hidden_layers=NUM_LAYERS,
        rms_norm_eps=RMS_EPS,
        is_mtp_layer=False,
        mhc=True,
        is_sequence_parallel=False,
        _mlp_is_moe=False,
        n=N,
        hc_mult=N,
        hc_eps=HC_EPS,
        mhc_sinkhorn_iterations=SINKHORN_ITERS,
        mhc_post_mult_value=glm._MHC_POST_MULT_VALUE,
        use_mega_mhc=False,
        mega_mhc_min_tokens=0,
        hc_attn_fn_split=None,
        hc_ffn_fn_split=None,
        input_layernorm=_Norm(hidden, 2000 + idx),
        post_attention_layernorm=_Norm(hidden, 3000 + idx),
        self_attn=_Mix(hidden, 4000 + idx),
        mlp=_Mix(hidden, 5000 + idx),
        hc_attn_fn=_param(mix_hc, N * hidden, scale=0.02),
        hc_attn_base=_param(mix_hc, scale=0.5),
        hc_attn_scale=_param(3, scale=0.5),
        hc_ffn_fn=_param(mix_hc, N * hidden, scale=0.02),
        hc_ffn_base=_param(mix_hc, scale=0.5),
        hc_ffn_scale=_param(3, scale=0.5),
        mhc_pre_op=pre,
        mhc_post_op=post,
        mhc_fused_post_pre_op=fused,
    )
    for name, value in attrs.items():
        setattr(layer, name, value)
    return layer


_FakePPGroup = SimpleNamespace


def _model(
    layers: list[nn.Module], hidden: int, backend: str, mhc: bool = True
) -> glm.Glm5NextModel:
    gen = torch.Generator().manual_seed(7)
    model = object.__new__(glm.Glm5NextModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(
        hc_mult=N, mhc=mhc, hidden_size=hidden, num_hidden_layers=NUM_LAYERS
    )
    model.embed_tokens = nn.Embedding(VOCAB, hidden)
    with torch.no_grad():
        model.embed_tokens.weight.copy_(torch.randn(VOCAB, hidden, generator=gen))
    model.norm = _FinalNorm()
    model.layers = nn.ModuleList(layers)
    model.is_sequence_parallel = False
    model.aux_hidden_state_layers = ()
    _, model._hc_post_op, _ = _ops(backend)
    return model


def _stage(model: glm.Glm5NextModel, start: int, end: int) -> None:
    model.start_layer, model.end_layer = start, end
    model._active_layers = model.layers[start:end]


def _run(monkeypatch, model, input_ids, positions, cuts: list[int]):
    """Run the stack as stages [0, c0), [c0, c1), ..., handing tensors over."""
    bounds = [0, *cuts, NUM_LAYERS]
    stages = list(zip(bounds[:-1], bounds[1:]))
    intermediate = None
    out = None
    for rank, (start, end) in enumerate(stages):
        group = _FakePPGroup(
            is_first_rank=rank == 0,
            is_last_rank=rank == len(stages) - 1,
            rank_in_group=rank,
            world_size=len(stages),
        )
        monkeypatch.setattr(glm, "get_pp_group", lambda group=group: group)
        _stage(model, start, end)
        out = model.forward(input_ids, positions, intermediate)
        if not group.is_last_rank:
            assert isinstance(out, IntermediateTensors)
            # Only the completed residual stream crosses the boundary.
            assert set(out.tensors) == {"hidden_states"}
            # The transport delivers a copy, never the sender's storage.
            intermediate = IntermediateTensors(
                {k: v.clone() for k, v in out.tensors.items()}
            )
            intermediate = _check_and_pad(model, intermediate, input_ids.numel())
    return out


def _check_and_pad(model, intermediate, num_tokens: int) -> IntermediateTensors:
    """The received tensors match `make_empty_intermediate_tensors`, and the
    receiver sees them through a (padded) persistent buffer like the runner."""
    sample = intermediate["hidden_states"]
    padded = model.make_empty_intermediate_tensors(
        batch_size=num_tokens + 3, dtype=sample.dtype, device=sample.device
    )
    assert set(padded.tensors) == set(intermediate.tensors)
    for key, buffer in padded.tensors.items():
        tensor = intermediate[key]
        assert buffer.shape[1:] == tensor.shape[1:], key
        assert buffer.dtype == tensor.dtype, key
        buffer[:num_tokens].copy_(tensor)
    return padded[:num_tokens]


def _tolerance(backend: str) -> dict[str, float]:
    # The forward-native path composes post + pre exactly as the fused op does;
    # the fused TileLang kernel projects the unrounded FP32 post output while a
    # stage boundary rounds it to BF16 first.
    if backend == "native":
        return dict(atol=0.0, rtol=0.0)
    return dict(atol=3e-2, rtol=3e-2)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device,backend,hidden", _cases())
@pytest.mark.parametrize("num_tokens", [5, 70])
@pytest.mark.parametrize(
    "cuts", [[1], [3], [5], [2, 4], [1, 5]], ids=lambda c: "cut" + "-".join(map(str, c))
)
@torch.inference_mode()
def test_mhc_stack_split_equals_single_stage(
    monkeypatch, device, backend, hidden, num_tokens, cuts
):
    layers = [_mhc_layer(i, hidden, backend) for i in range(NUM_LAYERS)]
    model = _model(layers, hidden, backend).to(device)
    model.embed_tokens.to(torch.bfloat16)
    gen = torch.Generator().manual_seed(11)
    input_ids = torch.randint(0, VOCAB, (num_tokens,), generator=gen).to(device)
    positions = torch.arange(num_tokens, device=device)

    reference = _run(monkeypatch, model, input_ids, positions, cuts=[])
    split = _run(monkeypatch, model, input_ids, positions, cuts=cuts)

    assert reference.shape == (num_tokens, hidden)
    assert reference.dtype == torch.bfloat16
    assert torch.isfinite(reference.float()).all()
    torch.testing.assert_close(split, reference, **_tolerance(backend))


@torch.inference_mode()
def test_mhc_stage_sends_completed_residual_stream(monkeypatch):
    """The tensor a stage sends is hc_post of its last layer's deferred state,
    i.e. what the next layer's fused op would have used as its residual."""
    hidden, num_tokens = 256, 6
    layers = [_mhc_layer(i, hidden, "native") for i in range(NUM_LAYERS)]
    model = _model(layers, hidden, "native")
    model.embed_tokens.to(torch.bfloat16)
    input_ids = torch.arange(num_tokens)
    positions = torch.arange(num_tokens)

    monkeypatch.setattr(
        glm,
        "get_pp_group",
        lambda: _FakePPGroup(is_first_rank=True, is_last_rank=False),
    )
    _stage(model, 0, 3)
    sent = model.forward(input_ids, positions, None)["hidden_states"]

    # Recompute layer by layer and complete the deferred post by hand.
    x = model.embed_tokens(input_ids)
    residual = post = comb = None
    for layer in layers[:3]:
        x, residual, post, comb = layer(positions, x, residual, post, comb)
    expected = layers[2].mhc_post_op(x, residual, post, comb)

    assert sent.shape == (num_tokens, N, hidden)
    assert sent.dtype == torch.bfloat16
    assert torch.equal(sent, expected)
    # The next layer's fused op produces this same stream as its residual.
    fused_residual, *_ = layers[3].hc_fused_post_pre(
        x,
        residual,
        post,
        comb,
        layers[3].hc_attn_fn,
        layers[3].hc_attn_scale,
        layers[3].hc_attn_base,
        norm_weight=layers[3].input_layernorm.weight.data,
        norm_eps=RMS_EPS,
    )
    assert torch.equal(sent, fused_residual)


@pytest.mark.parametrize("mhc,expected_shape", [(True, (9, N, 64)), (False, (9, 64))])
def test_make_empty_intermediate_tensors(mhc, expected_shape):
    model = _model([], 64, "native", mhc=mhc)
    tensors = model.make_empty_intermediate_tensors(
        batch_size=9, dtype=torch.bfloat16, device=torch.device("cpu")
    )
    assert set(tensors.tensors) == {"hidden_states"}
    assert tensors["hidden_states"].shape == expected_shape
    assert tensors["hidden_states"].dtype == torch.bfloat16

    causal_lm = object.__new__(glm.Glm5NextForCausalLM)
    nn.Module.__init__(causal_lm)
    causal_lm.model = model
    from_lm = causal_lm.make_empty_intermediate_tensors(
        9, torch.bfloat16, torch.device("cpu")
    )
    assert from_lm["hidden_states"].shape == expected_shape

    mm = object.__new__(glm.Glm5NextForConditionalGeneration)
    nn.Module.__init__(mm)
    mm.language_model = causal_lm
    from_mm = mm.make_empty_intermediate_tensors(9, torch.bfloat16, torch.device("cpu"))
    assert from_mm["hidden_states"].shape == expected_shape


def test_both_architectures_implement_pp():
    from vllm.model_executor.models.interfaces import supports_pp

    assert supports_pp(glm.Glm5NextForCausalLM)
    assert supports_pp(glm.Glm5NextForConditionalGeneration)


def test_mtp_rejects_pipeline_parallelism():
    from vllm.models.glm5next.common import mtp

    def config(pp: int):
        return SimpleNamespace(
            parallel_config=SimpleNamespace(pipeline_parallel_size=pp)
        )

    mtp.check_mtp_parallel_config(config(1))
    with pytest.raises(NotImplementedError, match="pipeline parallel"):
        mtp.check_mtp_parallel_config(config(3))
