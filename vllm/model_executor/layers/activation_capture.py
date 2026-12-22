# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capture custom op + global manager slot.

This module is the layer-side surface of the capture-consumer
framework. Responsibilities:

- Hold the process-global active ``CaptureManager`` reference (set by
  the model runner once per worker).
- Expose ``torch.ops.vllm.capture_residual`` as a custom op registered
  via :func:`vllm.utils.torch_utils.direct_register_custom_op` plus an
  FX-friendly fake impl.
- Expose :func:`maybe_capture_residual`, a ``None``-check gate that
  :func:`vllm.model_executor.layers.steering.apply_layer_steering` calls
  **before** adding the steering vector. Under ``torch.compile`` with
  no active manager, the gate constant-folds and the custom op never
  enters the compiled graph (spec invariant 3).

See ``docs/design/capture_consumers.md`` for the framework design. The
manager implementation lives in ``vllm/v1/capture/manager.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm.utils.torch_utils import direct_register_custom_op

if TYPE_CHECKING:
    from vllm.v1.capture.manager import CaptureManager


# ---------------------------------------------------------------------------
# Hook-name / hook-id encoding
# ---------------------------------------------------------------------------
#
# The custom op takes an ``int hook_id`` rather than a string because
# ``torch.library`` cannot serialize Python strings across the compiled
# boundary. The manager internally stores capture state keyed by
# ``(layer_idx, hook_name)`` so the lookup tables below translate
# between the two representations.

# Ids are baked into compiled graphs, so existing entries must keep their
# values; new hooks append. Mirrors ``HookName`` in
# ``vllm/v1/capture/types.py``.
_HOOK_NAME_TO_ID: dict[str, int] = {
    "pre_attn": 0,
    "post_attn": 1,
    "post_block": 2,
    "mlp_in": 3,
    "mlp_out": 4,
    # DeepSeek-V4 mHC targets (multi-stream residual + mixing coefficients).
    "mhc_streams_pre_attn": 5,
    "mhc_streams_pre_mlp": 6,
    "mhc_streams_final": 7,
    "mhc_attn_post_mix": 8,
    "mhc_ffn_post_mix": 9,
    "mhc_attn_res_mix": 10,
    "mhc_ffn_res_mix": 11,
}
_HOOK_ID_TO_NAME: dict[int, str] = {v: k for k, v in _HOOK_NAME_TO_ID.items()}


def capture_hook_id(hook_name: str) -> int:
    """The integer id a capture custom op carries for ``hook_name``.

    For model-specific capture ops that must form their tapped tensor inside
    the op (see :func:`maybe_capture_residual_add` for why) and so cannot go
    through :func:`maybe_capture_residual`.
    """
    return _HOOK_NAME_TO_ID[hook_name]


def capture_hook_name(hook_id: int) -> str:
    """Inverse of :func:`capture_hook_id`."""
    return _HOOK_ID_TO_NAME[hook_id]


# ---------------------------------------------------------------------------
# Module-global active manager
# ---------------------------------------------------------------------------
#
# The model runner calls :func:`set_active_capture_manager` once per
# worker. Tests may install fake/real managers via the same setter.
# ``None`` means the cold path is active and the custom op is
# constant-folded out of compiled graphs.

_ACTIVE_CAPTURE_MANAGER: CaptureManager | None = None
# ``--interp-site`` keys of the active manager; ``None`` allows every key.
_CAPTURE_SITE_KEYS: frozenset[tuple[int, str]] | None = None


def set_active_capture_manager(mgr: CaptureManager | None) -> None:
    """Install ``mgr`` as the process-global active capture manager.

    Passing ``None`` disables capture entirely and restores the cold
    path. Subsequent calls to :func:`maybe_capture_residual` become
    no-ops that ``torch.compile`` constant-folds away.
    """
    global _ACTIVE_CAPTURE_MANAGER, _CAPTURE_SITE_KEYS
    # Any object with ``on_hook`` can be installed; one without an allowlist
    # captures at every site. Read it before assigning so a failure can't
    # leave the manager installed without its keys.
    keys = getattr(mgr, "interp_site_keys", None)
    _ACTIVE_CAPTURE_MANAGER = mgr
    _CAPTURE_SITE_KEYS = keys


def capture_site_allowed(layer_idx: int, hook_name: str) -> bool:
    # A frozenset membership test on a module global (not a method call on
    # the manager) so ``torch.compile`` folds it to a constant per hook site.
    keys = _CAPTURE_SITE_KEYS
    return keys is None or (layer_idx, hook_name) in keys


def get_active_capture_manager() -> CaptureManager | None:
    """Return the currently installed capture manager, if any."""
    return _ACTIVE_CAPTURE_MANAGER


# ---------------------------------------------------------------------------
# Hook helper + custom op
# ---------------------------------------------------------------------------


def maybe_capture_residual(
    hidden_states: torch.Tensor,
    layer_idx: int,
    hook_name: str,
) -> None:
    """Cold-path-free gate around the capture custom op.

    Called from :func:`vllm.model_executor.layers.steering.apply_layer_steering`
    **before** the steering op is applied so captures always read the
    pristine residual stream.

    When no manager is installed (cold path / server started without
    any ``--capture-consumers``), or ``--interp-site`` excludes this
    ``(layer, hook)``, this is a pure Python check and returns early. Under ``torch.compile`` the
    early return constant-folds away and the compiled graph contains
    no ``capture_residual`` ops at all — spec invariant 3.
    """
    if _ACTIVE_CAPTURE_MANAGER is None or not capture_site_allowed(
        layer_idx, hook_name
    ):
        return
    hook_id = _HOOK_NAME_TO_ID[hook_name]
    torch.ops.vllm.capture_residual(hidden_states, layer_idx, hook_id)


def maybe_capture_residual_add(
    a: torch.Tensor,
    b: torch.Tensor,
    layer_idx: int,
    hook_name: str,
) -> None:
    """Capture the sum ``a + b`` while keeping both summands as live anchors.

    The block-output hook (``post_block``) wants ``residual + mlp_branch``,
    but vLLM defers that add into the next layer's fused add+norm, so the sum
    is never bound to a value the model consumes. Forming it eagerly and
    passing it to :func:`maybe_capture_residual` yields a tensor that is
    *dead* everywhere except the capture op; ``torch.compile`` then DCEs the
    op (its ``mutates_args`` anchor is a throwaway) and the persistent global
    buffer is never written under CUDA graphs — all-zeros at replay.

    Passing ``a`` and ``b`` separately keeps both anchors **live** (they flow
    on into the next layer), so the op survives DCE exactly like the live
    ``apply_layer_steering`` capture. The sum is formed inside the op, a real
    kernel recorded into each graph at warmup.
    """
    if _ACTIVE_CAPTURE_MANAGER is None or not capture_site_allowed(
        layer_idx, hook_name
    ):
        return
    hook_id = _HOOK_NAME_TO_ID[hook_name]
    torch.ops.vllm.capture_residual_add(a, b, layer_idx, hook_id)


def _capture_residual_impl(
    hidden_states: torch.Tensor,
    layer_idx: int,
    hook_id: int,
) -> torch.Tensor:
    """Real impl of ``torch.ops.vllm.capture_residual``.

    Looks up the process-global active manager and forwards to
    :meth:`CaptureManager.on_hook`. When the manager is ``None`` the
    op degenerates to returning ``hidden_states`` unchanged; in
    practice :func:`maybe_capture_residual` gates the call so this
    branch is only reached in compiled graphs that baked in a
    previous manager reference.

    We mark the op as ``mutates_args=["hidden_states"]`` (see
    registration below) so ``torch.compile`` does not dead-code
    eliminate the call when its return value is discarded by the
    caller. The implementation itself never writes to
    ``hidden_states`` — we only need the side-effect annotation to
    preserve the op in the compiled graph.
    """
    mgr = _ACTIVE_CAPTURE_MANAGER
    if mgr is None:
        return hidden_states
    hook_name = _HOOK_ID_TO_NAME[hook_id]
    mgr.on_hook(layer_idx, hook_name, hidden_states)
    return hidden_states


def _capture_residual_fake(
    hidden_states: torch.Tensor,
    layer_idx: int,
    hook_id: int,
) -> torch.Tensor:
    """FX-tracing fake impl for the capture custom op."""
    return torch.empty_like(hidden_states)


# ``mutates_args=["hidden_states"]`` is a deliberate white lie: the
# real impl does not mutate its argument, but the annotation tells
# ``torch.compile`` the op has observable side effects and therefore
# must not be DCE'd even though the return value is discarded by
# ``apply_layer_steering``. Without this annotation some compile
# passes elide the op when its return equals its input and the
# return value is unused.
direct_register_custom_op(
    op_name="capture_residual",
    op_func=_capture_residual_impl,
    fake_impl=_capture_residual_fake,
    mutates_args=["hidden_states"],
)


def _capture_residual_add_impl(
    a: torch.Tensor,
    b: torch.Tensor,
    layer_idx: int,
    hook_id: int,
) -> torch.Tensor:
    """Real impl of ``torch.ops.vllm.capture_residual_add``.

    Captures ``a + b`` (the block output) via :meth:`CaptureManager.on_hook`.
    The add is formed here, inside the op, so ``torch.compile`` never sees a
    dead summed tensor to DCE — see :func:`maybe_capture_residual_add`.
    Returns ``a`` unchanged; the ``mutates_args`` white lie below anchors the
    op on its live inputs.
    """
    mgr = _ACTIVE_CAPTURE_MANAGER
    if mgr is None:
        return a
    hook_name = _HOOK_ID_TO_NAME[hook_id]
    mgr.on_hook(layer_idx, hook_name, a + b)
    return a


def _capture_residual_add_fake(
    a: torch.Tensor,
    b: torch.Tensor,
    layer_idx: int,
    hook_id: int,
) -> torch.Tensor:
    """FX-tracing fake impl for the summed-capture custom op."""
    return torch.empty_like(a)


# ``mutates_args=["a", "b"]`` anchors the op on both summands. Both flow on
# into the next layer (the deferred residual add), so they are live in the
# compiled graph and the op survives DCE even though its return is discarded
# and the captured sum is never otherwise materialized. The impl mutates
# neither — the annotation only marks the side effect.
direct_register_custom_op(
    op_name="capture_residual_add",
    op_func=_capture_residual_add_impl,
    fake_impl=_capture_residual_add_fake,
    mutates_args=["a", "b"],
)
