# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``--interp-site`` at model build: buffer registration and capture ops.

With an allowlist, :func:`register_steering_buffers` attaches steering,
patch and clamp buffers only at the allowed hooks of a layer (none at all on
an excluded layer), and the capture helpers emit no capture op at an
excluded ``(layer, hook)``.
"""

import pytest
import torch
import torch.nn as nn

import vllm.model_executor.layers.activation_capture as activation_capture
import vllm.model_executor.layers.steering as steering
from vllm.config.interp_sites import InterpSites
from vllm.model_executor.layers.patch import (
    PATCH_TABLE_ATTR,
    get_patch_buffer_slots,
    set_patch_buffer_slots,
)
from vllm.model_executor.layers.steering import (
    HOOK_POINT_TABLE_ATTR,
    MHC_STREAM_HOOKS,
    STANDARD_STEERING_HOOKS,
    SteeringHookPoint,
    register_steering_buffers,
)

HIDDEN = 16


@pytest.fixture
def interp_sites(monkeypatch):
    """Set the allowlist the registration helper reads from the config."""

    def _set(*keys: tuple[int, str]) -> None:
        sites = InterpSites(frozenset(keys)) if keys else None
        monkeypatch.setattr(steering, "_current_interp_sites", lambda: sites)

    return _set


@pytest.fixture
def patch_slots():
    prev = get_patch_buffer_slots()
    set_patch_buffer_slots(4)
    yield
    set_patch_buffer_slots(prev)


def _layer(idx: int | None) -> nn.Module:
    mod = nn.Module()
    if idx is not None:
        mod.layer_idx = idx
    return mod


def _register(mod: nn.Module, hook_widths=None, configs: int = 2) -> None:
    register_steering_buffers(
        mod,
        HIDDEN,
        max_steering_tokens=8,
        max_steering_configs=configs,
        dtype=torch.float32,
        hook_widths=hook_widths,
    )


def _steering_hooks(mod: nn.Module) -> set[SteeringHookPoint]:
    return {hp for hp, attr in HOOK_POINT_TABLE_ATTR.items() if hasattr(mod, attr)}


def _patch_hooks(mod: nn.Module) -> set[SteeringHookPoint]:
    return {hp for hp, attr in PATCH_TABLE_ATTR.items() if hasattr(mod, attr)}


class TestRegistration:
    def test_no_allowlist_registers_every_standard_hook(self, interp_sites):
        interp_sites()
        mod = _layer(3)
        _register(mod)
        assert _steering_hooks(mod) == set(STANDARD_STEERING_HOOKS)

    def test_only_allowed_hooks_on_layer(self, interp_sites):
        interp_sites((3, "post_block"), (3, "mlp_out"), (5, "pre_attn"))
        mod = _layer(3)
        _register(mod)
        assert _steering_hooks(mod) == {
            SteeringHookPoint.POST_BLOCK,
            SteeringHookPoint.MLP_OUT,
        }
        # Per-layer shared state still exists for the remaining hooks.
        assert hasattr(mod, "steering_index")

    def test_excluded_layer_gets_nothing(self, interp_sites, patch_slots):
        interp_sites((3, "post_block"))
        mod = _layer(4)
        _register(mod)
        assert not list(mod.buffers())

    def test_patch_buffers_follow_allowlist(self, interp_sites, patch_slots):
        interp_sites((2, "post_attn"))
        mod = _layer(2)
        _register(mod, configs=0)  # steering off, patching on
        assert _patch_hooks(mod) == {SteeringHookPoint.POST_ATTN}
        assert _steering_hooks(mod) == set()

    def test_explicit_hook_widths_are_intersected(self, interp_sites):
        # A model that registers a subset (Dory) keeps only what is allowed.
        interp_sites((1, "post_block"), (1, "pre_attn"))
        mod = _layer(1)
        _register(
            mod,
            hook_widths={
                SteeringHookPoint.MLP_IN: HIDDEN,
                SteeringHookPoint.POST_BLOCK: HIDDEN,
            },
        )
        assert _steering_hooks(mod) == {SteeringHookPoint.POST_BLOCK}

    def test_wide_hook_keeps_its_width(self, interp_sites):
        wide = next(iter(MHC_STREAM_HOOKS))
        interp_sites((0, wide.value))
        mod = _layer(0)
        _register(mod, hook_widths={wide: 4 * HIDDEN, SteeringHookPoint.MLP_IN: HIDDEN})
        assert _steering_hooks(mod) == {wide}
        assert getattr(mod, HOOK_POINT_TABLE_ATTR[wide]).shape[1] == 4 * HIDDEN

    def test_missing_layer_idx_with_allowlist_raises(self, interp_sites):
        interp_sites((0, "post_block"))
        with pytest.raises(AttributeError, match="layer_idx"):
            _register(_layer(None))

    def test_missing_layer_idx_without_allowlist_is_fine(self, interp_sites):
        interp_sites()
        mod = _layer(None)
        _register(mod)
        assert _steering_hooks(mod) == set(STANDARD_STEERING_HOOKS)

    def test_index_sharing_skips_excluded_layers(self, interp_sites):
        interp_sites((0, "post_block"), (2, "post_block"))
        layers = [_layer(i) for i in range(3)]
        for mod in layers:
            _register(mod)
        steering.share_steering_index_across_layers(layers)
        assert layers[0].steering_index is layers[2].steering_index
        assert not hasattr(layers[1], "steering_index")


class _FakeManager:
    """Records ``on_hook`` calls; carries an allowlist like CaptureManager."""

    def __init__(self, keys):
        self.interp_site_keys = keys
        self.calls: list[tuple[int, str]] = []

    def on_hook(self, layer_idx, hook_name, hidden_states):
        self.calls.append((layer_idx, hook_name))


@pytest.fixture
def capture_manager():
    managers = []

    def _install(keys):
        mgr = _FakeManager(keys)
        activation_capture.set_active_capture_manager(mgr)  # type: ignore[arg-type]
        managers.append(mgr)
        return mgr

    yield _install
    activation_capture.set_active_capture_manager(None)


class TestCaptureGate:
    def test_no_manager_disallows_nothing(self):
        activation_capture.set_active_capture_manager(None)
        assert activation_capture.capture_site_allowed(0, "post_block")

    def test_allowlist_follows_manager(self, capture_manager):
        capture_manager(frozenset({(2, "post_block")}))
        assert activation_capture.capture_site_allowed(2, "post_block")
        assert not activation_capture.capture_site_allowed(2, "pre_attn")
        assert not activation_capture.capture_site_allowed(3, "post_block")

    def test_none_keys_allow_everything(self, capture_manager):
        capture_manager(None)
        assert activation_capture.capture_site_allowed(7, "mlp_in")

    def test_uninstall_clears_keys(self, capture_manager):
        capture_manager(frozenset({(2, "post_block")}))
        activation_capture.set_active_capture_manager(None)
        assert activation_capture.capture_site_allowed(3, "post_block")

    def test_excluded_site_emits_no_capture(self, capture_manager):
        mgr = capture_manager(frozenset({(2, "post_block")}))
        x = torch.zeros(3, HIDDEN)
        activation_capture.maybe_capture_residual(x, 1, "post_block")
        activation_capture.maybe_capture_residual_add(x, x, 2, "pre_attn")
        assert mgr.calls == []

    @pytest.mark.skipif(
        not torch.cuda.is_available(), reason="capture ops are registered for CUDA"
    )
    def test_allowed_site_captures(self, capture_manager):
        mgr = capture_manager(frozenset({(2, "post_block"), (2, "pre_attn")}))
        x = torch.zeros(3, HIDDEN, device="cuda")
        activation_capture.maybe_capture_residual(x, 2, "pre_attn")
        activation_capture.maybe_capture_residual_add(x, x, 2, "post_block")
        assert mgr.calls == [(2, "pre_attn"), (2, "post_block")]


def test_manager_without_allowlist_captures_everywhere():
    """Managers that predate the allowlist (no ``interp_site_keys``) still work."""

    class _Bare:
        def on_hook(self, layer_idx, hook_name, hidden_states):
            pass

    activation_capture.set_active_capture_manager(_Bare())  # type: ignore[arg-type]
    try:
        assert activation_capture.capture_site_allowed(5, "post_block")
    finally:
        activation_capture.set_active_capture_manager(None)
