# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hook wiring that the 12.23.26 upstream sync re-homed onto new forwards.

* Gemma4 fuses the post-attention residual add into the pre-MLP norm; a layer
  whose ``post_attn`` site is live keeps the add as its own op.
* The XPU Qwen3.5 decoder layer has its own forward (residual sequence
  parallelism) and carries the Qwen3Next hook set itself.
* A Qwen4Exp decoder layer with live hooks builds an MoE whose output is one
  tensor (no deferred shared-expert add).
"""

from types import SimpleNamespace

import pytest
import torch

from tests.model_executor.models.steering_hook_utils import (
    ALL_HOOKS,
    Const,
    Scale,
    bare,
    calls,
    fake_vllm_config,
    record_hooks,
)
from vllm.model_executor.layers import activation_capture as cap
from vllm.model_executor.models import gemma4
from vllm.models.qwen3_5.xpu import model as q35_xpu
from vllm.models.qwen4_exp.common import interventions as q4_iv
from vllm.models.qwen4_exp.nvidia import model as q4_nv

T, H = 3, 4


# ---------------------------------------------------------------------------
# Gemma4: post_attn vs the fused add + norm
# ---------------------------------------------------------------------------


class _FusedOnly(torch.nn.Module):
    """A norm that only accepts the fused ``(x, residual)`` call."""

    def forward(self, x, residual):
        s = x + residual
        return s * 2.0, s


class _PlainOnly(torch.nn.Module):
    def forward(self, x):
        return x * 2.0


def _gemma4_layer(*, hooked: bool, norm):
    return bare(
        gemma4.Gemma4DecoderLayer,
        layer_idx=5,
        _post_attn_hooked=hooked,
        enable_moe_block=False,
        per_layer_input_gate=None,
        layer_scalar=1.0,
        input_layernorm=Scale(1.0),
        self_attn=Const(3.0),
        post_attention_layernorm=Scale(1.0),
        pre_feedforward_layernorm=norm,
        mlp=Const(5.0),
        post_feedforward_layernorm=Scale(1.0),
    )


def _gemma4_run(layer):
    return layer.forward(
        positions=torch.arange(T), hidden_states=torch.ones(T, H), residual=None
    )


def _gemma4_recorder(monkeypatch):
    rec = record_hooks(monkeypatch, gemma4)
    monkeypatch.setattr(gemma4, "maybe_capture_residual", lambda *a, **k: None)
    return rec


def test_gemma4_unhooked_layer_runs_the_fused_add_norm(monkeypatch):
    rec = _gemma4_recorder(monkeypatch)
    monkeypatch.setattr(gemma4, "get_active_capture_manager", lambda: None)
    out = _gemma4_run(_gemma4_layer(hooked=False, norm=_FusedOnly()))
    # No post_attn site: the sum only exists inside the fused norm.
    assert rec.order == ["pre_attn", "mlp_in", "mlp_out", "post_block"]
    # mlp_in is the norm of (attention 3 + residual 1).
    assert torch.equal(rec.seen("mlp_in"), torch.full((T, H), 8.0))
    assert torch.equal(out[0], torch.full((T, H), 9.0))  # 5 + (3 + 1)


def test_gemma4_hooked_layer_materializes_post_attn(monkeypatch):
    rec = _gemma4_recorder(monkeypatch)
    monkeypatch.setattr(gemma4, "get_active_capture_manager", lambda: None)
    out = _gemma4_run(_gemma4_layer(hooked=True, norm=_PlainOnly()))
    assert rec.order == ["pre_attn", "post_attn", "mlp_in", "mlp_out", "post_block"]
    assert torch.equal(rec.seen("post_attn"), torch.full((T, H), 4.0))
    assert torch.equal(rec.seen("mlp_in"), torch.full((T, H), 8.0))
    assert torch.equal(out[0], torch.full((T, H), 9.0))


@pytest.mark.parametrize(("allowed", "live"), [(True, True), (False, False)])
def test_gemma4_capture_alone_keeps_post_attn(monkeypatch, allowed, live):
    """A capture manager makes the site live where --interp-site allows it."""
    monkeypatch.setattr(gemma4, "get_active_capture_manager", lambda: object())
    monkeypatch.setattr(gemma4, "capture_site_allowed", lambda idx, hook: allowed)
    layer = _gemma4_layer(hooked=False, norm=None)
    assert layer._post_attn_site_live() is live


def test_gemma4_bare_layer_keeps_the_hook_site():
    assert bare(gemma4.Gemma4DecoderLayer)._post_attn_hooked is True


def test_gemma4_post_attn_follows_the_build_config(monkeypatch):
    from vllm.config.interp_sites import parse_interp_sites

    def _under(cfg):
        monkeypatch.setattr(gemma4, "get_current_vllm_config_or_none", lambda: cfg)
        return gemma4._post_attn_hook_configured

    assert _under(None)(3) is True  # outside a model build
    off = fake_vllm_config(steering=False)
    off.interp_sites = None
    assert _under(off)(3) is False
    on = fake_vllm_config()
    on.interp_sites = None
    assert _under(on)(3) is True
    on.interp_sites = parse_interp_sites(["3:post_attn", "4:post_block"], 8)
    assert _under(on)(3) is True
    assert _under(on)(4) is False


def test_gemma4_kv_only_split_off_under_interventions():
    cfg = SimpleNamespace(
        cache_config=SimpleNamespace(kv_sharing_fast_prefill=True),
        lora_config=None,
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        steering_config=object(),
        patch_config=None,
        capture_consumers_config=None,
    )
    # Returns before it reads the layers or the compilation config.
    assert gemma4._get_kv_reader(cfg, None, 4) is None
    assert calls(gemma4._get_kv_reader, "interventions_configured")


# ---------------------------------------------------------------------------
# Qwen3.5 on XPU: the hook set of the forward this layer replaces
# ---------------------------------------------------------------------------


def _xpu_layer():
    return bare(
        q35_xpu.Qwen3_5DecoderLayer,
        layer_idx=2,
        layer_type="full_attention",
        layer_scale=False,
        use_attn_reduce_scatter_for_moe=False,
        input_layernorm=Scale(1.0),
        self_attn=Const(3.0),
        post_attention_layernorm=Scale(2.0),
        mlp=Const(5.0),
    )


def test_qwen3_5_xpu_forward_hook_order_and_values(monkeypatch):
    rec = record_hooks(monkeypatch, q35_xpu)
    monkeypatch.setattr(q35_xpu, "is_residual_sp_active", lambda: False)
    out, residual = _xpu_layer()(
        torch.ones(T, H), torch.full((T, H), 2.0), torch.arange(T)
    )
    assert rec.order == ALL_HOOKS
    assert torch.equal(rec.seen("pre_attn"), torch.full((T, H), 3.0))
    assert torch.equal(rec.seen("post_attn"), torch.full((T, H), 6.0))
    assert torch.equal(rec.seen("mlp_in"), torch.full((T, H), 12.0))
    assert torch.equal(rec.seen("mlp_out"), torch.full((T, H), 5.0))
    assert torch.equal(rec.seen("post_block"), torch.full((T, H), 11.0))
    assert torch.equal(out + residual, torch.full((T, H), 11.0))


def _xpu_sp_config(*, steering):
    cfg = fake_vllm_config(steering=steering)
    cfg.parallel_config = SimpleNamespace(
        tensor_parallel_size=2,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
    )
    cfg.speculative_config = None
    cfg.lora_config = None
    cfg.attention_config = SimpleNamespace(hisparse_config=None)
    return cfg


def test_qwen3_5_xpu_residual_sp_off_under_interventions(monkeypatch):
    monkeypatch.setattr(q35_xpu.envs, "VLLM_RESIDUAL_SP_MIN_TOKENS", 1024)
    monkeypatch.setattr(q35_xpu.envs, "VLLM_BATCH_INVARIANT", False)
    assert q35_xpu._residual_sp_enabled(_xpu_sp_config(steering=False))
    assert not q35_xpu._residual_sp_enabled(_xpu_sp_config(steering=True))


# ---------------------------------------------------------------------------
# Qwen4Exp: no deferred shared-expert add under a live hook
# ---------------------------------------------------------------------------


def test_qwen4_exp_hooks_live_only_on_backbone_layers_of_hooked_servers():
    on, off = fake_vllm_config(), fake_vllm_config(steering=False)
    live = q4_iv.qwen4_exp_hooks_live
    assert live(on, layer_idx=3, num_hidden_layers=4)
    assert not live(on, layer_idx=4, num_hidden_layers=4)  # MTP drafter layer
    assert not live(off, layer_idx=3, num_hidden_layers=4)


def test_qwen4_exp_hooked_layer_builds_the_materialized_moe():
    init = (q4_nv.Qwen4ExpDecoderLayer, "__init__")
    assert calls(init, "qwen4_exp_hooks_live")
    block = q4_nv.Qwen4ExpMaterializedMoeBlock
    assert issubclass(block, q4_nv.Qwen4ExpSparseMoeBlock)
    assert block._run_shared_expert_outside_moe(object(), None) is False
    assert block.defer_shared_add is False


def test_qwen4_exp_layer_rejects_a_deferred_shared_add_under_hooks():
    """The hooks never see a GatedSharedMoEOutput (asserted in the forward)."""
    import inspect

    src = inspect.getsource(q4_nv.Qwen4ExpDecoderLayer.forward)
    assert "assert isinstance(mlp_out, torch.Tensor)" in src


def test_no_capture_manager_is_installed_by_these_tests():
    assert cap.get_active_capture_manager() is None
