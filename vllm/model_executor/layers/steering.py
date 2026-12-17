# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-request activation steering custom op and hook-point definitions.

Registered as ``torch.ops.vllm.apply_steering`` so that torch.compile
treats the operation as an opaque splitting point.  The real Python
implementation executes at runtime between compiled graph segments,
reading the live buffer values rather than baked-in constants.
"""

from enum import Enum
from typing import TYPE_CHECKING, NamedTuple

import torch
from torch import nn

from vllm.model_executor.layers.activation_capture import (
    maybe_capture_residual,
    maybe_capture_residual_add,
)
from vllm.model_executor.layers.intervention_common import derived_attrs
from vllm.model_executor.layers.steering_table_layout import (
    NUM_RESERVED_ROWS,
    TableLayout,
)
from vllm.utils.torch_utils import direct_register_custom_op

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.interp_sites import InterpSites


class SteeringHookPoint(str, Enum):
    """Positions in a decoder layer where steering can be applied.

    ``PRE_ATTN``/``POST_ATTN``/``POST_BLOCK`` operate on the residual skip
    tensor carried through the decoder layer, not on the post-norm sublayer
    input tensor. ``MLP_IN``/``MLP_OUT`` operate on the MLP *branch* tensor
    bracketing the MLP sublayer; both are ``hidden_size``-wide and
    TP-replicated (``mlp_out`` is tapped after the down-projection
    all-reduce), so these five share one width and injection contract.

    The ``MHC_STREAMS_*`` hooks operate on the *multi-stream* residual of
    manifold-constrained-hyperconnection models (DeepSeek-V4), which carry
    ``hc_mult`` parallel hidden-size streams instead of one residual. Their
    tables are ``hc_mult * hidden_size`` wide (the per-stream vectors
    concatenated stream-major) and they are registered only on mHC models,
    which pass an explicit ``hook_widths`` map to
    :func:`register_steering_buffers`. Every intervention family (additive,
    patch, clamp, SAE, monitor) is registered at the hook's own width, so
    the apply path is width-agnostic — see
    :func:`apply_layer_steering_streams`.
    """

    PRE_ATTN = "pre_attn"
    """Steer the residual skip tensor in the pre-attention region."""

    POST_ATTN = "post_attn"
    """Steer the residual skip tensor in the post-attention region."""

    POST_BLOCK = "post_block"  # block output: residual + mlp branch (true hs[L+1])
    """Steer the block-output residual stream (``residual + mlp_branch``), the
    true ``hidden_states[L + 1]`` -- see :func:`apply_block_steering`.  Also
    the SAE feature-surgery / full-reconstruction site (the historical
    ``post_mlp`` hook, renamed and semantically corrected to the true block
    output)."""

    MLP_IN = "mlp_in"
    """Steer the normed MLP input (the branch tensor entering the MLP)."""

    MLP_OUT = "mlp_out"
    """Steer the MLP branch output before its deferred residual add. An
    additive steer here propagates identically to ``POST_BLOCK``; the hook
    exists chiefly for *patching* (replace/ablate the MLP branch)."""

    # --- mHC (manifold-constrained hyper-connection) hook points ---
    # Registered only on mHC models via ``hook_widths``; the string values
    # match the capture framework's hook names so a tensor can be both
    # captured and steered under one identifier.

    MHC_STREAMS_PRE_ATTN = "mhc_streams_pre_attn"
    """Steer the multi-stream residual entering the attention sublayer."""

    MHC_STREAMS_PRE_MLP = "mhc_streams_pre_mlp"
    """Steer the multi-stream residual entering the FFN sublayer."""

    MHC_STREAMS_FINAL = "mhc_streams_final"
    """Steer the final multi-stream residual before the head fold. A
    model-level hook: registered only on the last decoder layer."""


# Buffer attribute names on decoder layer modules, keyed by hook point.
HOOK_POINT_TABLE_ATTR: dict[SteeringHookPoint, str] = {
    SteeringHookPoint.PRE_ATTN: "steering_table_pre_attn",
    SteeringHookPoint.POST_ATTN: "steering_table_post_attn",
    SteeringHookPoint.POST_BLOCK: "steering_table_post_block",
    SteeringHookPoint.MLP_IN: "steering_table_mlp_in",
    SteeringHookPoint.MLP_OUT: "steering_table_mlp_out",
    SteeringHookPoint.MHC_STREAMS_PRE_ATTN: "steering_table_mhc_streams_pre_attn",
    SteeringHookPoint.MHC_STREAMS_PRE_MLP: "steering_table_mhc_streams_pre_mlp",
    SteeringHookPoint.MHC_STREAMS_FINAL: "steering_table_mhc_streams_final",
}

# The single-stream hook points wired into every standard decoder
# architecture, all at the model ``hidden_size``.
# :func:`register_steering_buffers` registers exactly these unless a model
# passes an explicit ``hook_widths`` map, so adding a ``SteeringHookPoint``
# member above does NOT change what standard models register.
STANDARD_STEERING_HOOKS: tuple[SteeringHookPoint, ...] = (
    SteeringHookPoint.PRE_ATTN,
    SteeringHookPoint.POST_ATTN,
    SteeringHookPoint.POST_BLOCK,
    SteeringHookPoint.MLP_IN,
    SteeringHookPoint.MLP_OUT,
)

# The multi-stream mHC residual hook points. Width is ``hc_mult *
# hidden_size`` and they are never part of the standard registration set.
MHC_STREAM_HOOKS: tuple[SteeringHookPoint, ...] = (
    SteeringHookPoint.MHC_STREAMS_PRE_ATTN,
    SteeringHookPoint.MHC_STREAMS_PRE_MLP,
    SteeringHookPoint.MHC_STREAMS_FINAL,
)

# Per-hook ``any-active`` flag attribute names. The flag is a single-element
# bool tensor co-located with each hook point's table buffer; the apply
# kernel reads it at launch and short-circuits the gather + add when no row
# is currently active for that hook point. The attribute name is derived
# from the table attribute so the two are always discoverable together.
HOOK_POINT_ANY_ACTIVE_ATTR = derived_attrs(HOOK_POINT_TABLE_ATTR, "_any_active")

# Per-hook dedicated dynamic-tier vector attribute names (§5.4). A single
# fp32 ``(hidden,)`` buffer per hook point holding that hook's global
# dynamic-tier vector; the apply kernel adds ``dynamic_vec * token_scales``
# on top of the row gather, gated per token (decode-only). Derived from the
# table attribute so the two are discoverable together.
HOOK_POINT_DYNVEC_ATTR = derived_attrs(HOOK_POINT_TABLE_ATTR, "_dynvec")

# Per-hook in-graph monitor buffers (Phase 2, §8). At a probe site one
# ``(layer, hook)`` carries a probe vector ``(hidden,)``, a ``(3,)`` param
# buffer ``[threshold, sharpness, gate_rows]``, and a single-element bool
# ``active``
# flag. The monitor op reads the residual at this hook and writes a
# per-token gate into the shared ``steering_token_scales`` buffer, which
# the §5.4 dynamic tier then multiplies by. Derived from the table
# attribute so they are discoverable together.
HOOK_POINT_MONITOR_PROBE_ATTR = derived_attrs(HOOK_POINT_TABLE_ATTR, "_monitor_probe")
HOOK_POINT_MONITOR_PARAMS_ATTR = derived_attrs(HOOK_POINT_TABLE_ATTR, "_monitor_params")
HOOK_POINT_MONITOR_ACTIVE_ATTR = derived_attrs(HOOK_POINT_TABLE_ATTR, "_monitor_active")

# Per-hook PER-ROW monitor buffers (per-request in-graph monitor). Unlike the
# single global probe above, these hold one probe + ``[threshold, sharpness]``
# PER TABLE ROW, so each request's row is gated by its OWN probe condition
# (``gate = sigmoid(sharpness*(residual@probe[row] - threshold[row]))``). The
# kernel gathers ``probe_table[row]`` like it gathers ``table[row]`` and folds
# the gate into the row term only (decode-only). Opt-in: the buffers are
# registered at a ``(1, 1)`` dummy size and resized to ``(rows, hidden)`` by
# :func:`resize_steering_row_monitor_buffers` only when the engine enables the
# row monitor — so the op signature stays stable without per-model edits.
HOOK_POINT_ROW_PROBE_ATTR = derived_attrs(HOOK_POINT_TABLE_ATTR, "_monitor_probe_table")
HOOK_POINT_ROW_PARAMS_ATTR = derived_attrs(HOOK_POINT_TABLE_ATTR, "_monitor_row_params")
HOOK_POINT_ROW_ACTIVE_ATTR = derived_attrs(HOOK_POINT_TABLE_ATTR, "_monitor_row_active")

# Default per-row monitor params: threshold -1e30, sharpness 1.0. With a
# default-zero probe this gives ``sigmoid(1*(0 - (-1e30))) == 1.0`` exactly, so
# an unconfigured row passes through ungated with no extra branch.
_ROW_MONITOR_DEFAULT_PARAMS: tuple[float, float] = (-1.0e30, 1.0)

# Valid hook point string values for validation.
VALID_HOOK_POINT_NAMES: frozenset[str] = frozenset(hp.value for hp in SteeringHookPoint)

DEFAULT_HOOK_POINT = SteeringHookPoint.POST_BLOCK


# SAE feature-surgery slot-list attribute names, kept as plain strings
# here so the no-SAE hot path can short-circuit without importing
# ``sae_steering`` on every decoder-layer hook call (``sae_steering`` imports
# ``SteeringHookPoint`` from this module, so a top-level import would cycle).
# These mirror ``_sae_slots_attr`` in ``sae_steering.py`` (the attr strings
# must match): the attribute holds the ordered per-site slot records and is
# present iff at least one SAE delta module holds a buffer slot at the site.
HOOK_POINT_SAE_SLOTS_ATTR: dict[SteeringHookPoint, str] = {
    SteeringHookPoint.PRE_ATTN: "sae_slots_pre_attn",
    SteeringHookPoint.POST_ATTN: "sae_slots_post_attn",
    SteeringHookPoint.POST_BLOCK: "sae_slots_post_block",
    SteeringHookPoint.MHC_STREAMS_PRE_ATTN: "sae_slots_mhc_streams_pre_attn",
    SteeringHookPoint.MHC_STREAMS_PRE_MLP: "sae_slots_mhc_streams_pre_mlp",
    SteeringHookPoint.MHC_STREAMS_FINAL: "sae_slots_mhc_streams_final",
}

# Full-reconstruction (Phase 4) site marker.  Same pattern as the delta
# marker above — kept as plain strings so the no-FR hot path doesn't import
# ``sae_full_reconstruction`` on every decoder-layer hook call.
HOOK_POINT_SAE_FR_CLAMP_KIND_ATTR: dict[SteeringHookPoint, str] = {
    SteeringHookPoint.PRE_ATTN: "sae_fr_clamp_kind_pre_attn",
    SteeringHookPoint.POST_ATTN: "sae_fr_clamp_kind_post_attn",
    SteeringHookPoint.POST_BLOCK: "sae_fr_clamp_kind_post_block",
    SteeringHookPoint.MHC_STREAMS_PRE_ATTN: "sae_fr_clamp_kind_mhc_streams_pre_attn",
    SteeringHookPoint.MHC_STREAMS_PRE_MLP: "sae_fr_clamp_kind_mhc_streams_pre_mlp",
    SteeringHookPoint.MHC_STREAMS_FINAL: "sae_fr_clamp_kind_mhc_streams_final",
}


def _maybe_apply_layer_sae(
    module: nn.Module,
    hidden_states: torch.Tensor,
    hook_point: SteeringHookPoint,
) -> torch.Tensor:
    """Run SAE feature-surgery (delta) then full-reconstruction at ``hook_point``.

    Composition order (per ``docs/features/sae_steering.md``):

    1. Additive steering (applied by the caller before this runs).
    2. SAE feature-surgery delta (encode → clamp → decoder-direction add).
       Runs on the additively-steered residual so additive behaviour is
       unchanged when SAE is layered on top.
    3. SAE full reconstruction (replacement) — replaces the residual at
       tokens whose ``sae_recon_index != 0``.  Runs last so upstream
       additive / delta perturbations are still observable on tokens that
       don't opt into reconstruction.

    Each stage short-circuits via a marker presence check (the slot-list
    attribute for delta, a marker buffer for FR); the local imports keep
    this module free of a load-time dependency on the SAE modules (they
    import ``SteeringHookPoint`` from here).
    """
    # MLP branch hooks are not SAE sites (the SAE tiers operate on the
    # residual hooks only), so hooks absent from the attr dicts short-circuit.
    slots_attr = HOOK_POINT_SAE_SLOTS_ATTR.get(hook_point)
    fr_attr = HOOK_POINT_SAE_FR_CLAMP_KIND_ATTR.get(hook_point)
    has_sae_delta = slots_attr is not None and hasattr(module, slots_attr)
    has_sae_fr = fr_attr is not None and fr_attr in module._buffers
    if not has_sae_delta and not has_sae_fr:
        return hidden_states
    if has_sae_delta:
        from vllm.model_executor.layers.sae_steering import apply_layer_sae_delta

        hidden_states = apply_layer_sae_delta(module, hidden_states, hook_point)
    if has_sae_fr:
        from vllm.model_executor.layers.sae_full_reconstruction import (
            apply_layer_sae_full_reconstruction,
        )

        hidden_states = apply_layer_sae_full_reconstruction(
            module, hidden_states, hook_point
        )
    return hidden_states


def _current_interp_sites() -> "InterpSites | None":
    """The ``--interp-site`` allowlist of the ``VllmConfig`` being built.

    Models are built under ``set_current_vllm_config``; outside a build (unit
    tests) there is no config and every site is allowed.
    """
    from vllm.config import get_current_vllm_config_or_none

    vllm_config = get_current_vllm_config_or_none()
    return vllm_config.interp_sites if vllm_config is not None else None


def _filter_hook_widths_to_interp_sites(
    module: nn.Module,
    hook_widths: dict[SteeringHookPoint, int],
) -> dict[SteeringHookPoint, int]:
    """Drop the hooks ``--interp-site`` does not allow on ``module``'s layer."""
    sites = _current_interp_sites()
    if sites is None:
        return hook_widths
    if not hasattr(module, "layer_idx"):
        raise AttributeError(
            f"{type(module).__name__}.layer_idx must be set before registering "
            "steering buffers when interp_sites is configured"
        )
    allowed = sites.hooks_at(module.layer_idx)
    return {hp: w for hp, w in hook_widths.items() if hp.value in allowed}


def register_steering_buffers(
    module: nn.Module,
    hidden_size: int,
    *,
    max_steering_tokens: int,
    max_steering_configs: int,
    dtype: torch.dtype | None = None,
    hook_widths: dict[SteeringHookPoint, int] | None = None,
) -> None:
    """Attach per-hook steering buffers to a decoder layer.

    ``hook_widths`` selects which hook points get buffers and, for each, the
    per-row width. When ``None`` (the default for every standard decoder
    architecture) exactly the :data:`STANDARD_STEERING_HOOKS` are registered,
    each ``hidden_size`` wide — historical behaviour. mHC models (DeepSeek-V4)
    pass an explicit map so the multi-stream residual hooks get
    ``hc_mult * hidden_size``-wide buffers while single-stream hooks stay
    ``hidden_size`` wide. Every family — additive table, dynamic-tier vector,
    monitor probes, patch, clamp — is registered at the hook's own width, and
    the apply path reads each buffer's width from the buffer itself, so mixed
    widths coexist on one layer.

    ``dtype`` controls the storage dtype of the steering table buffers.
    When ``None`` (the default), the buffers fall back to fp32 to
    preserve historical behaviour.  Callers in vLLM models pass the
    model's compute dtype (typically bf16) so the indexed gather in
    :func:`apply_steering` returns rows already aligned with the residual
    tensor and no dtype cast is required at the gather site.

    When ``max_steering_configs == 0`` (steering disabled at the engine
    level — ``vllm_config.steering_config is None``), this is a no-op.
    No buffers are attached to ``module``, which causes
    :func:`apply_layer_steering` to short-circuit so the steering
    kernel never launches.  This keeps disabled-mode forwards free of
    steering overhead.

    Activation-patching buffers piggyback here (independent of whether
    steering itself is enabled) so they attach to exactly the decoder
    layers — PP-local — that register steering buffers, with no model
    file changes.  This must run before the steering early-return so
    patch buffers are attached even when ``max_steering_configs == 0``.

    With ``--interp-site`` configured (``vllm_config.interp_sites``), only the
    hooks it allows on this layer get buffers of any family; a layer with no
    allowed hook gets none, so its hooks compile to the stock forward.
    """
    if hook_widths is None:
        hook_widths = {hp: hidden_size for hp in STANDARD_STEERING_HOOKS}
    hook_widths = _filter_hook_widths_to_interp_sites(module, hook_widths)
    if not hook_widths:
        return
    # Lazy import: ``patch`` imports hook-point constants from this module,
    # so a module-level import here would be circular.
    from vllm.model_executor.layers.patch import maybe_register_patch_buffers

    maybe_register_patch_buffers(
        module,
        hidden_size,
        max_patch_tokens=max_steering_tokens,
        dtype=dtype,
        hook_widths=hook_widths,
    )
    if max_steering_configs == 0:
        return
    table_dtype = dtype if dtype is not None else torch.float32
    # ``max_steering_configs`` here is the COMBINED pool from
    # ``get_steering_buffer_config`` (static + dynamic); the row space adds
    # the reserved sentinel/global rows on top.
    num_rows = NUM_RESERVED_ROWS + max_steering_configs
    # Directional-clamp buffers ride the steering row space (row-congruent
    # with the steering tables, gathered via the shared ``steering_index``),
    # so unlike patch they are registered after the steering-disabled early
    # return.  Lazy import: ``clamp`` imports hook-point constants from this
    # module.  No-op unless ``max_clamp_directions > 0``.
    from vllm.model_executor.layers.clamp import maybe_register_clamp_buffers

    maybe_register_clamp_buffers(
        module,
        hidden_size,
        num_rows=num_rows,
        dtype=table_dtype,
        hook_widths=hook_widths,
    )
    for hp, width in hook_widths.items():
        module.register_buffer(
            HOOK_POINT_TABLE_ATTR[hp],
            torch.zeros(num_rows, width, dtype=table_dtype),
            persistent=False,
        )
        # Per-hook activity flag.  A single-element bool tensor that the
        # ``apply_steering`` kernel reads at launch and uses to skip the
        # gather + add when no rows are currently active for this hook
        # point.  The flag is a tensor (not a Python bool) so the
        # ``torch.compile`` graph topology stays stable across batches
        # with different active-hook sets — only the data in the tensor
        # changes between forward passes.
        module.register_buffer(
            HOOK_POINT_ANY_ACTIVE_ATTR[hp],
            torch.zeros(1, dtype=torch.bool),
            persistent=False,
        )
        # Per-hook dedicated dynamic-tier vector (§5.4): fp32 (width,),
        # default 0 ⇒ no tier. The manager writes it from
        # ``dynamic_tier_vectors`` in populate; the kernel adds
        # ``dynamic_vec * token_scales`` on top of the row gather.
        module.register_buffer(
            HOOK_POINT_DYNVEC_ATTR[hp],
            torch.zeros(width, dtype=torch.float32),
            persistent=False,
        )
        # Per-hook in-graph monitor buffers (Phase 2, §8). The probe is a
        # fp32 (width,) detector vector; params is
        # [threshold, sharpness, gate_rows];
        # active is a bool flag the monitor op reads at launch and uses to
        # short-circuit (a tensor, not a Python bool, so the compiled graph
        # topology stays stable). All default to the inactive/no-op state —
        # ``register_steering_buffers`` registers them on every layer, but
        # the monitor only runs where the manager set a probe and flipped
        # ``active`` (one site). Sharpness default 1.0 keeps the sigmoid
        # finite if ever read while inactive.
        module.register_buffer(
            HOOK_POINT_MONITOR_PROBE_ATTR[hp],
            torch.zeros(width, dtype=torch.float32),
            persistent=False,
        )
        # [threshold, sharpness, gate_rows]. gate_rows (0/1) ⇒ the monitor
        # also gates the per-request row term (not just the §5.4 tier).
        module.register_buffer(
            HOOK_POINT_MONITOR_PARAMS_ATTR[hp],
            torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32),
            persistent=False,
        )
        module.register_buffer(
            HOOK_POINT_MONITOR_ACTIVE_ATTR[hp],
            torch.zeros(1, dtype=torch.bool),
            persistent=False,
        )
        # Per-row monitor buffers (per-request in-graph monitor). Registered
        # at a ``(1, 1)`` / ``(1, 2)`` dummy size so the ``apply_steering`` op
        # signature is always present without touching the ~70 model files.
        # When the engine enables the row monitor, the runner resizes these to
        # ``(rows, width)`` / ``(rows, 2)`` once across all layers via
        # :func:`resize_steering_row_monitor_buffers` (which reads each hook's
        # width off its own table, so mHC hooks resize wider). The active
        # flag is never set while the buffers are dummies, so the kernel/eager
        # per-row block (guarded by this flag) never indexes them.
        module.register_buffer(
            HOOK_POINT_ROW_PROBE_ATTR[hp],
            torch.zeros(1, 1, dtype=torch.float32),
            persistent=False,
        )
        module.register_buffer(
            HOOK_POINT_ROW_PARAMS_ATTR[hp],
            torch.tensor([list(_ROW_MONITOR_DEFAULT_PARAMS)], dtype=torch.float32),
            persistent=False,
        )
        module.register_buffer(
            HOOK_POINT_ROW_ACTIVE_ATTR[hp],
            torch.zeros(1, dtype=torch.bool),
            persistent=False,
        )

    module.register_buffer(
        "steering_index",
        torch.zeros(max_steering_tokens, dtype=torch.long),
        persistent=False,
    )

    # Per-token dynamic-tier gate (§5.4): fp32 (max_tokens,), default 0,
    # shared across layers like ``steering_index`` (shared in
    # ``_init_steering_state``). The runner writes it each step —
    # ``dynamic_tier_gain`` for decode tokens of a tier-active state, 0
    # otherwise (so the tier stays decode-only). Phase 2 replaces the
    # runner write with an in-graph monitor.
    module.register_buffer(
        "steering_token_scales",
        torch.zeros(max_steering_tokens, dtype=torch.float32),
        persistent=False,
    )

    # Per-token row gate (Phase 2 row gating): fp32 (max_tokens,), default
    # 1.0 ⇒ rows apply at full strength. Shared across layers like
    # ``steering_index``. The kernel multiplies the gathered row by
    # ``row_gate[token]``; the runner resets it to 1.0 each step and the
    # in-graph monitor reduces it for decode tokens (prefill stays 1.0, so
    # prefill rows — which feed prefix-cache keys — are never gated). See
    # docs/design/dynamic_steering_row_gating.md.
    module.register_buffer(
        "steering_row_gate",
        torch.ones(max_steering_tokens, dtype=torch.float32),
        persistent=False,
    )

    # Per-token decode mask (Phase 2 row gating): fp32 (max_tokens,),
    # default 0.0. Shared across layers. The runner writes 1.0 for decode
    # tokens / 0.0 for prefill; the in-graph monitor reads it so it only
    # gates DECODE rows, never prefill rows (which feed prefix-cache keys).
    module.register_buffer(
        "steering_decode_mask",
        torch.zeros(max_steering_tokens, dtype=torch.float32),
        persistent=False,
    )

    # Always-False monitor flag. When the cross-layer monitor is enabled
    # (``enable_cross_layer_monitor``), ``apply_layer_steering`` emits the
    # standalone mutating ``steering_monitor`` op and passes THIS flag (never
    # written) as ``apply_steering``'s monitor-active arg, so the same-hook
    # fused gate is bypassed and the per-token gate is applied exactly once via
    # the shared ``token_scales``/``row_gate`` buffers the standalone op writes
    # (avoids double-gating at the probe site). See docs/design/dynamic_steering.md §8.
    module.register_buffer(
        "steering_monitor_off",
        torch.zeros(1, dtype=torch.bool),
        persistent=False,
    )

    # Per-row strength scale (the §5.3 "how much" knob): one fp32 buffer
    # per layer, shared across that layer's hook points (the row index is
    # hook-independent — row 3 = config X for every hook). Default 1.0 ⇒
    # unscaled steering; the kernel multiplies the gathered row by
    # ``scales[row]``. The manager writes the same per-row values into
    # every layer's buffer during populate.
    module.register_buffer(
        "steering_scales",
        torch.ones(num_rows, dtype=torch.float32),
        persistent=False,
    )


def get_steering_buffer_config(vllm_config: "VllmConfig") -> tuple[int, int]:
    """Return ``(max_tokens, max_configs)`` for steering buffers.

    ``max_configs`` is the total row budget above the three reserved
    rows: the scheduler-admitted per-request pool
    (``max_steering_configs``) plus the dynamic-override pool
    (``max_dynamic_steering_configs`` — rows allocated at runtime by
    dynamic steering; see docs/design/dynamic_steering.md §5.2). Every
    model sizes its tables through this single function, so the pool
    split needs no model-file knowledge.
    """
    max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    steering_config = getattr(vllm_config, "steering_config", None)
    if steering_config is None:
        return max_tokens, 0
    return max_tokens, TableLayout.from_steering_config(steering_config).pool_rows


def get_steering_buffer_dtype(vllm_config: "VllmConfig") -> torch.dtype:
    """Return the dtype that steering table buffers should be allocated in.

    Mirrors :func:`get_steering_buffer_config`. Returns the resolved
    ``torch.dtype`` that the model was loaded with so steering table
    rows can be gathered into ``hidden_states`` without an extra cast.
    """
    return vllm_config.model_config.dtype


def share_steering_index_across_layers(layers: list[nn.Module]) -> None:
    """Reuse one ``steering_index`` tensor across all steerable layers."""
    shared_index: torch.Tensor | None = None
    for layer in layers:
        if not hasattr(layer, "steering_index"):
            continue
        if shared_index is None:
            shared_index = layer.steering_index
        else:
            layer.steering_index = shared_index
        # A clamp-capable MLP (see ``neuron_clamp.py``) reads the same
        # per-token row index; keep it pointing at the shared tensor.
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "steering_index"):
            mlp.steering_index = shared_index


def share_steering_token_scales_across_layers(layers) -> None:
    """Reuse one ``steering_token_scales`` tensor across all steerable layers.

    The per-token dynamic-tier gate (§5.4) is layer-independent and
    ``max_tokens``-sized, so it is shared (one per-step H2D, not per
    layer) exactly like ``steering_index``. Called once from the mixin's
    ``_init_steering_state`` (not per model file) since it has every
    steerable layer in hand at that point.
    """
    shared: torch.Tensor | None = None
    for layer in layers:
        if not hasattr(layer, "steering_token_scales"):
            continue
        if shared is None:
            shared = layer.steering_token_scales
            continue
        layer.steering_token_scales = shared


def share_steering_row_gate_across_layers(layers) -> None:
    """Reuse one ``steering_row_gate`` tensor across all steerable layers.

    Per-token row gate (Phase 2 row gating), ``max_tokens``-sized and
    layer-independent — shared like ``steering_token_scales`` (one per-step
    H2D). Called once from the mixin's ``_init_steering_state``.
    """
    shared: torch.Tensor | None = None
    for layer in layers:
        if not hasattr(layer, "steering_row_gate"):
            continue
        if shared is None:
            shared = layer.steering_row_gate
            continue
        layer.steering_row_gate = shared


def share_steering_decode_mask_across_layers(layers) -> None:
    """Reuse one ``steering_decode_mask`` tensor across all steerable layers.

    Per-token decode mask for Phase 2 row gating, shared like
    ``steering_row_gate``. Called once from ``_init_steering_state``.
    """
    shared: torch.Tensor | None = None
    for layer in layers:
        if not hasattr(layer, "steering_decode_mask"):
            continue
        if shared is None:
            shared = layer.steering_decode_mask
            continue
        layer.steering_decode_mask = shared


def resize_steering_row_monitor_buffers(layers, *, enable: bool) -> None:
    """Size up the per-row monitor probe/params buffers when enabled.

    :func:`register_steering_buffers` always registers ``(1, 1)`` / ``(1, 2)``
    dummies so the ``apply_steering`` op signature is stable without touching
    every model file. When the engine sets ``enable_row_monitor``, this
    replaces them with full ``(rows, hidden)`` probe tables and ``(rows, 2)``
    param tables (default ``[-1e30, 1.0]`` ⇒ ungated pass-through) on every
    steerable layer/hook — called once from the runner's steering init, the
    single site with all layers in hand (mirrors the ``share_*`` helpers).
    Per-(layer, hook) so a row configured at one site never imposes its
    threshold on the same row index at another site where the probe is zero.
    """
    if not enable:
        return
    for layer in layers:
        for hp in SteeringHookPoint:
            table = getattr(layer, HOOK_POINT_TABLE_ATTR[hp], None)
            if table is None:
                continue
            rows, hidden = int(table.shape[0]), int(table.shape[1])
            probe_attr = HOOK_POINT_ROW_PROBE_ATTR[hp]
            existing = getattr(layer, probe_attr, None)
            if existing is None or tuple(existing.shape) == (rows, hidden):
                continue
            dev = existing.device
            setattr(
                layer,
                probe_attr,
                torch.zeros(rows, hidden, dtype=torch.float32, device=dev),
            )
            thr, sharp = _ROW_MONITOR_DEFAULT_PARAMS
            setattr(
                layer,
                HOOK_POINT_ROW_PARAMS_ATTR[hp],
                torch.tensor([thr, sharp], dtype=torch.float32, device=dev)
                .expand(rows, 2)
                .clone(),
            )


class SteeringOpArgs(NamedTuple):
    """Canonical positional order of the ``apply_steering`` op's 15 tensors.

    The op takes 15 same-typed tensors; a transposition type-checks and only
    fails behaviorally. This NamedTuple is the single source of truth for that
    order — :func:`_emit_steering_op`, warmup, and tests build calls by
    splatting it, so no site hand-lists the positional tensors. The registered
    op, its fake, and the Triton wrapper keep flat signatures (torch custom-op
    schemas require flat tensors) mirroring these fields; a schema-lock test
    asserts ``_fields`` matches the registered op's argument names in order.
    """

    hidden_states: torch.Tensor
    steering_table: torch.Tensor
    steering_index: torch.Tensor
    any_active: torch.Tensor
    steering_scales: torch.Tensor
    steering_dynamic_vec: torch.Tensor
    steering_token_scales: torch.Tensor
    steering_row_gate: torch.Tensor
    steering_monitor_probe: torch.Tensor
    steering_monitor_params: torch.Tensor
    steering_monitor_active: torch.Tensor
    steering_decode_mask: torch.Tensor
    steering_monitor_probe_table: torch.Tensor
    steering_monitor_row_params: torch.Tensor
    steering_monitor_row_active: torch.Tensor


def _build_steering_op_args(
    module: nn.Module,
    hook_point: SteeringHookPoint,
    hidden_states: torch.Tensor,
    monitor_active: torch.Tensor,
) -> SteeringOpArgs:
    """Assemble the canonical op args from a layer's steering buffers.

    ``monitor_active`` is passed explicitly because the caller substitutes the
    always-False ``steering_monitor_off`` flag in cross-layer monitor mode; all
    other tensors are read from ``module`` for ``hook_point``.
    """
    return SteeringOpArgs(
        hidden_states=hidden_states,
        steering_table=getattr(module, HOOK_POINT_TABLE_ATTR[hook_point]),
        steering_index=module.steering_index,
        any_active=getattr(module, HOOK_POINT_ANY_ACTIVE_ATTR[hook_point]),
        steering_scales=module.steering_scales,
        steering_dynamic_vec=getattr(module, HOOK_POINT_DYNVEC_ATTR[hook_point]),
        steering_token_scales=module.steering_token_scales,
        steering_row_gate=module.steering_row_gate,
        steering_monitor_probe=getattr(
            module, HOOK_POINT_MONITOR_PROBE_ATTR[hook_point]
        ),
        steering_monitor_params=getattr(
            module, HOOK_POINT_MONITOR_PARAMS_ATTR[hook_point]
        ),
        steering_monitor_active=monitor_active,
        steering_decode_mask=module.steering_decode_mask,
        steering_monitor_probe_table=getattr(
            module, HOOK_POINT_ROW_PROBE_ATTR[hook_point]
        ),
        steering_monitor_row_params=getattr(
            module, HOOK_POINT_ROW_PARAMS_ATTR[hook_point]
        ),
        steering_monitor_row_active=getattr(
            module, HOOK_POINT_ROW_ACTIVE_ATTR[hook_point]
        ),
    )


def _emit_steering_op(
    module: nn.Module,
    x: torch.Tensor,
    hook_point: SteeringHookPoint,
) -> torch.Tensor:
    """Emit the in-graph monitor (when enabled) and the ``apply_steering`` op
    for ``hook_point`` on ``x``.

    Shared by :func:`apply_layer_steering` and :func:`apply_block_steering` so
    the 12-argument op signature and the monitor wiring live in exactly one
    place; the two call sites previously drifted apart.
    """
    monitor_active = getattr(module, HOOK_POINT_MONITOR_ACTIVE_ATTR[hook_point])
    # Cross-layer monitor (Phase 2, §8): when enabled, emit the standalone
    # *mutating* ``steering_monitor`` op at this hook — it reads the
    # pre-steering residual and writes a per-token gate into the SHARED
    # ``steering_token_scales``/``steering_row_gate`` buffers, which every
    # later layer/hook's ``apply_steering`` then reads ("detect at L, gate at
    # layers ≥ L"). The op is a no-op unless the manager activated a probe at
    # this site, so the compiled topology stays stable and unconfigured sites
    # cost nothing (the mutating op is cudagraph-free — measured, see
    # docs/design/dynamic_steering.md §8). The same-hook fused gate is then
    # bypassed (pass the always-False ``steering_monitor_off`` flag) so the
    # gate is applied exactly once via the shared buffers, not twice at L.
    # ``module._cross_layer_monitor`` is stamped once at steering init, so
    # torch.compile traces this as a static branch (stable per process).
    if getattr(module, "_cross_layer_monitor", False):
        torch.ops.vllm.steering_monitor(
            x,
            getattr(module, HOOK_POINT_MONITOR_PROBE_ATTR[hook_point]),
            getattr(module, HOOK_POINT_MONITOR_PARAMS_ATTR[hook_point]),
            monitor_active,
            module.steering_token_scales,
            module.steering_decode_mask,
            module.steering_row_gate,
        )
        fused_active = module.steering_monitor_off
    else:
        # Default: the in-graph monitor is **fused into** ``apply_steering`` —
        # the kernel computes the per-token gate from the pre-steering residual
        # and folds it into the tier/row terms in registers, never writing a
        # shared buffer. Non-mutating (cudagraph-fusable) and same-hook (it
        # gates only this ``(layer, hook)``). Buffers are passed
        # unconditionally; the kernel skips the gate reduction unless the
        # ``active`` flag is set, so the topology stays stable and an
        # unconfigured monitor costs nothing.
        fused_active = monitor_active
    return torch.ops.vllm.apply_steering(
        *_build_steering_op_args(module, hook_point, x, fused_active)
    )


def apply_layer_steering(
    module: nn.Module,
    hidden_states: torch.Tensor,
    hook_point: SteeringHookPoint,
) -> torch.Tensor:
    """Apply the steering table for ``hook_point`` to ``hidden_states``.

    Capture consumers (when configured) see the pre-steering residual via
    :func:`maybe_capture_residual`.

    When the layer has no steering table buffer registered (engine
    started with ``enable_steering=False``, so
    :func:`register_steering_buffers` was a no-op), this short-circuits
    and returns ``hidden_states`` unchanged.  The ``hasattr`` check is
    decided once at module ``__init__`` and is constant for the rest
    of the layer's lifetime, so ``torch.compile`` traces it as a static
    branch and the disabled path emits no steering kernel at all.
    """
    maybe_capture_residual(hidden_states, module.layer_idx, hook_point.value)
    return apply_layer_interventions(module, hidden_states, hook_point)


def apply_layer_interventions(
    module: nn.Module,
    hidden_states: torch.Tensor,
    hook_point: SteeringHookPoint,
) -> torch.Tensor:
    """Run the editing stages of :func:`apply_layer_steering` without capture.

    The stack is patch -> steer -> sae -> clamp. Each stage returns its input
    object unchanged when its family has no buffers at ``hook_point``, so
    ``out is hidden_states`` identifies the fully-disabled path.

    Models whose hook tensor is a *derived view* of the carried state (the
    Qwen4Exp stream mean, for example) capture through their own
    live-anchored op and call this for the edits, then fold
    ``out - view`` back into the state.
    """
    from vllm.model_executor.layers.clamp import maybe_apply_clamp
    from vllm.model_executor.layers.patch import maybe_apply_patch

    hidden_states = maybe_apply_patch(module, hidden_states, hook_point)
    table_attr = HOOK_POINT_TABLE_ATTR[hook_point]
    if hasattr(module, table_attr):
        hidden_states = _emit_steering_op(module, hidden_states, hook_point)
    # SAE feature-surgery runs after the additive op on the same hook.  It is
    # gated on its own marker buffers (not the additive table) so SAE can be
    # enabled independently of additive steering, and short-circuits to a
    # static no-op when no SAE buffers are attached at this site.
    hidden_states = _maybe_apply_layer_sae(module, hidden_states, hook_point)
    # Clamp runs LAST (capture -> patch -> steer -> sae -> clamp): it is a
    # constraint on whatever leaves the site, so neither the additive term
    # nor an SAE delta can push the projection back out of bounds.
    return maybe_apply_clamp(module, hidden_states, hook_point)


def apply_layer_steering_streams(
    module: nn.Module,
    streams: torch.Tensor,
    hook_point: SteeringHookPoint,
) -> torch.Tensor:
    """Apply the intervention stack at ``hook_point`` to a multi-stream residual.

    ``streams`` is ``(num_tokens, num_streams, hidden)`` — the mHC residual
    carried as ``num_streams`` parallel hidden-size streams. Every buffer at an
    mHC hook is registered at ``num_streams * hidden`` width (stream-major
    concatenation), so this flattens to ``(num_tokens, num_streams * hidden)``,
    runs the *same* pipeline as :func:`apply_layer_steering` (capture -> patch
    -> steer -> sae -> clamp — every op's hidden dim is a runtime arg), and
    reshapes back.

    The disabled path (no buffers registered for this hook) is decided once at
    ``__init__`` so ``torch.compile`` traces it as a static branch; the
    flattened view is then dead and folds out of the compiled graph, leaving
    the capture tap's own ``None`` gate as the only residual cost. Every
    ``maybe_*`` stage returns its input object unchanged when its family is not
    attached here, so ``out is flat`` identifies the fully-disabled path and
    ``streams`` is handed straight back with no reshape at all.
    """
    from vllm.model_executor.layers.clamp import maybe_apply_clamp
    from vllm.model_executor.layers.patch import maybe_apply_patch

    flat = streams.flatten(1)
    maybe_capture_residual(flat, module.layer_idx, hook_point.value)
    out = maybe_apply_patch(module, flat, hook_point)
    if hasattr(module, HOOK_POINT_TABLE_ATTR[hook_point]):
        out = _emit_steering_op(module, out, hook_point)
    out = _maybe_apply_layer_sae(module, out, hook_point)
    out = maybe_apply_clamp(module, out, hook_point)
    if out is flat:
        return streams
    return out.view_as(streams)


def apply_block_steering(
    module: nn.Module,
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-output hook (``post_block``), replacing the old ``post_mlp``.

    vLLM defers each branch-add into the *next* fused add+norm, so at the end
    of a decoder layer ``residual`` does NOT yet include this layer's MLP
    output -- the true block output (what HF exposes as
    ``hidden_states[L + 1]``) is ``residual + hidden_states``. The old
    ``post_mlp`` hook captured bare ``residual`` (post-attention, pre-MLP-add),
    which is also byte-identical to what ``post_attn`` captures -- a footgun
    for anyone reading the residual stream.

    Capture consumers therefore see ``residual + hidden_states`` here. The
    sum is computed only when a capture manager is installed on this rank
    (a static property for the process lifetime, so ``torch.compile`` traces
    it as a constant branch; non-capture servers pay nothing).

    Steering is still applied to ``residual`` -- identical propagation to the
    old ``post_mlp`` behavior, because the steering delta rides the residual
    stream into the next layer's fused add either way.
    """
    from vllm.model_executor.layers.activation_capture import (
        get_active_capture_manager,
    )
    from vllm.model_executor.layers.clamp import maybe_apply_clamp_block
    from vllm.model_executor.layers.patch import maybe_apply_patch_block

    if get_active_capture_manager() is not None:
        # Pass the summands separately: the block output (residual + branch)
        # is never bound to a value the model uses (vLLM defers the add), so a
        # pre-summed tensor is dead in the compiled graph and the capture op
        # gets DCE'd under CUDA graphs. ``maybe_capture_residual_add`` keeps
        # both summands as live anchors and forms the sum inside the op.
        maybe_capture_residual_add(
            residual,
            hidden_states,
            module.layer_idx,
            SteeringHookPoint.POST_BLOCK.value,
        )
    residual = maybe_apply_patch_block(module, hidden_states, residual)
    table_attr = HOOK_POINT_TABLE_ATTR[SteeringHookPoint.POST_BLOCK]
    if hasattr(module, table_attr):
        residual = _emit_steering_op(module, residual, SteeringHookPoint.POST_BLOCK)
    # SAE feature-surgery / full-reconstruction at the block output.  Unlike
    # additive steering (where adding to either summand is propagation-
    # equivalent), SAE encode/decode must see the TRUE block output
    # ``residual + hidden_states`` — encoding the bare ``residual`` would
    # miss this layer's MLP branch, and full reconstruction would drop it
    # entirely.  Write back through ``residual`` as a delta so tokens the
    # SAE ops leave untouched stay bit-identical, and the extra adds only
    # run when SAE buffers are attached at this site (static per-process).
    if (
        hasattr(module, HOOK_POINT_SAE_SLOTS_ATTR[SteeringHookPoint.POST_BLOCK])
        or HOOK_POINT_SAE_FR_CLAMP_KIND_ATTR[SteeringHookPoint.POST_BLOCK]
        in module._buffers
    ):
        block_out = residual + hidden_states
        steered = _maybe_apply_layer_sae(
            module, block_out, SteeringHookPoint.POST_BLOCK
        )
        residual = residual + (steered - block_out)
    # Clamp runs LAST (capture -> patch -> steer -> sae -> clamp); the
    # two-tensor variant constrains the true block output (residual +
    # hidden) and folds the correction into residual.
    residual = maybe_apply_clamp_block(module, hidden_states, residual)
    return hidden_states, residual


def apply_steering(
    hidden_states: torch.Tensor,
    steering_table: torch.Tensor,
    steering_index: torch.Tensor,
    any_active: torch.Tensor,
    steering_scales: torch.Tensor,
    steering_dynamic_vec: torch.Tensor,
    steering_token_scales: torch.Tensor,
    steering_row_gate: torch.Tensor,
    steering_monitor_probe: torch.Tensor,
    steering_monitor_params: torch.Tensor,
    steering_monitor_active: torch.Tensor,
    steering_decode_mask: torch.Tensor,
    steering_monitor_probe_table: torch.Tensor,
    steering_monitor_row_params: torch.Tensor,
    steering_monitor_row_active: torch.Tensor,
) -> torch.Tensor:
    """Apply per-request activation steering via indexed gather, with the
    in-graph monitor gate fused in (non-mutating, same-hook).

    ``steering_monitor_probe_table`` / ``steering_monitor_row_params`` /
    ``steering_monitor_row_active`` are the **per-request** (per-row) monitor:
    when ``row_active`` is set, the gate that scales the row term is computed
    from each token's own row's probe (``probe_table[row]``) and params
    (``row_params[row] = [threshold, sharpness]``), so concurrent requests at a
    site can carry DIFFERENT probes — unlike the single global
    ``steering_monitor_probe`` above. Decode-only via ``steering_decode_mask``
    (prefill rows stay ungated); orthogonal to and composes with the global
    monitor. Opt-in: ``(1, 1)`` dummy buffers + a never-set flag when disabled.

    Two additive terms: the per-row gather
    ``table[index[i]] * scales[index[i]] * row_gate[i]`` plus the
    **dedicated dynamic tier** ``dynamic_vec * token_scales[i]`` (§5.4).

    ``steering_row_gate`` is a shared per-token gate (fp32,
    ``(max_tokens,)``, default 1.0) on the row term — the Phase 2 row-gating
    knob. 1.0 ⇒ the row applies at full strength (and prefill tokens stay
    1.0, so prefill rows are never gated); the in-graph monitor reduces it
    for decode tokens to make per-request steering token-conditional. See
    docs/design/dynamic_steering_row_gating.md.

    ``steering_scales`` is a shared buffer of shape ``(max_configs + 3,)``
    (fp32, default 1.0) holding a per-row strength multiplier — the
    runtime "how much" knob. The gathered row is scaled by
    ``scales[index[i]]`` before the add, so changing strength needs only
    a cheap scales write, no vector re-upload (see §5.3). A scale of 1.0
    reproduces the unscaled steering.

    ``steering_dynamic_vec`` is this (layer, hook)'s dynamic-tier vector
    (fp32, ``(hidden,)``, default 0); ``steering_token_scales`` is a
    shared per-token gate (fp32, ``(max_tokens,)``, default 0, and 0 for
    prefill tokens). The tier add ``dynamic_vec * token_scales[i]`` lets
    global dynamic steering be modulated per token and stay decode-only;
    with the default-0 gate it contributes nothing.

    ``steering_table`` is a per-layer buffer of shape
    ``(max_configs + 3, hidden_size)`` where row 0 is always zeros
    (no-steering sentinel), row 1 holds the global prefill effective
    vector, row 2 holds the global decode effective vector, and rows
    3+ hold combined phase-appropriate global + per-request vectors.

    ``steering_index`` is a shared buffer of shape ``(max_tokens,)``
    mapping each token position to its steering table row.  Updated
    in-place by the model runner before each forward pass.

    ``any_active`` is a single-element bool tensor co-located with the
    ``steering_table`` buffer that the model runner sets to ``True``
    whenever at least one non-zero row exists for this hook point in
    the current batch and ``False`` otherwise.  When ``False``, the
    kernel skips the gather + add and emits a copy of
    ``hidden_states`` so the output value is unchanged.  The flag is a
    tensor (not a Python bool) so the ``torch.compile`` graph topology
    stays stable across batches whose active-hook set differs — only
    the data in the tensor changes between forward passes.

    The compute path dispatches to a fused Triton kernel on CUDA which
    folds the gather and add into a single pass over ``hidden_states``.
    The CPU path is a plain eager add. ``steering_table`` is allocated in
    the model's compute dtype via :func:`register_steering_buffers`, so
    the gather already matches ``hidden_states.dtype`` and no cast is
    needed in either path. The output is always a freshly allocated
    tensor so the ``torch.compile`` graph keeps value semantics — never
    in place.

    Note: even with ``any_active`` False the kernel still launches and
    writes ``hidden_states`` into a fresh output tensor (a memcpy).  A
    full no-op skip — the kernel returns immediately without touching
    output memory — requires combining with the in-place sibling branch
    (``mutates_args=["hidden_states"]``) so the op can elide the output
    copy entirely.
    """
    # ``steering_monitor_params`` is a ``(3,)`` buffer
    # ``[threshold, sharpness, gate_rows]``; both the Triton kernel and the
    # eager path read slot 2 unconditionally. Fail loudly on both paths so a
    # hand-built ``(2,)`` buffer never silently OOB-reads slot 2 on GPU.
    if steering_monitor_params.numel() < 3:
        raise ValueError(
            "steering_monitor_params must have >= 3 elements "
            "[threshold, sharpness, gate_rows]; got shape "
            f"{tuple(steering_monitor_params.shape)}"
        )
    if hidden_states.is_cuda:
        from vllm.model_executor.layers.steering_kernel import (
            apply_steering_triton,
        )

        return apply_steering_triton(
            hidden_states,
            steering_table,
            steering_index,
            any_active,
            steering_scales,
            steering_dynamic_vec,
            steering_token_scales,
            steering_row_gate,
            steering_monitor_probe,
            steering_monitor_params,
            steering_monitor_active,
            steering_decode_mask,
            steering_monitor_probe_table,
            steering_monitor_row_params,
            steering_monitor_row_active,
        )
    # CPU eager: short-circuit on the host so we don't even materialize
    # the gather. ``.item()`` synchronizes against the device producer
    # for the flag tensor — irrelevant for the CPU path (the flag is
    # always written from the same thread before this op runs).
    if not bool(any_active.item()):
        # Match the freshly-allocated-output contract of the CUDA path so
        # callers never see an alias of ``hidden_states``.
        return hidden_states.clone()
    n = hidden_states.shape[0]
    rows = steering_index[:n]
    tscale = steering_token_scales[:n]
    rgate_t = steering_row_gate[:n]
    # Fused in-graph monitor gate (same-hook): fold the per-token gate
    # ``sigmoid(sharp·(hidden@probe − thr))`` into tscale (tier) and, when
    # gate_rows, rgate (decode-only via the mask) — locally, no buffer write.
    if bool(steering_monitor_active.item()):
        score = hidden_states.to(torch.float32) @ steering_monitor_probe.to(
            torch.float32
        )
        threshold = steering_monitor_params[0]
        sharpness = steering_monitor_params[1]
        gate_rows = steering_monitor_params[2]
        gate = torch.sigmoid(sharpness * (score - threshold))
        tscale = tscale * gate
        if bool(gate_rows.item() != 0.0):
            dm = steering_decode_mask[:n]
            rgate_t = rgate_t * (dm * gate + (1.0 - dm))
    # Per-row (per-request) monitor: gate each token's row term by ITS OWN
    # row's probe + params, decode-only. Orthogonal to the global monitor
    # above (both multiply into rgate_t). Guarded by the row-active flag so an
    # unconfigured site (incl. the (1,1) dummy buffers) never indexes them.
    if bool(steering_monitor_row_active.item()):
        pr = steering_monitor_probe_table[rows].to(torch.float32)
        rscore = (hidden_states.to(torch.float32) * pr).sum(dim=1)
        rthr = steering_monitor_row_params[rows, 0]
        rsharp = steering_monitor_row_params[rows, 1]
        rgate = torch.sigmoid(rsharp * (rscore - rthr))
        dm = steering_decode_mask[:n]
        rgate_t = rgate_t * (dm * rgate + (1.0 - dm))
    # Per-row scale (fp32, default 1.0) × per-token row gate (default 1.0);
    # both broadcast over hidden dim. The row gate keeps prefill rows at
    # full strength (1.0) and lets the monitor gate decode rows per token.
    #
    # Cast every factor to ``hidden_states.dtype`` and multiply in that dtype,
    # mirroring the frozen Triton kernel's cast order
    # (``t_vals.to(h) * scale.to(h) * rgate.to(h)``). This keeps the eager
    # output dtype equal to the hidden dtype — matching the CUDA path and
    # ``apply_steering_fake``'s ``empty_like`` — instead of letting torch type
    # promotion widen an fp32-table row term (``hidden + fp32``) to fp32.
    h_dtype = hidden_states.dtype
    scale = steering_scales[rows].unsqueeze(-1).to(h_dtype)
    rgate = rgate_t.unsqueeze(-1).to(h_dtype)
    out = hidden_states + steering_table[rows].to(h_dtype) * scale * rgate
    # Dedicated dynamic tier: dvec * per-token gate (0 ⇒ no-op). Cast both
    # factors to the hidden dtype BEFORE the multiply, matching the kernel's
    # ``d_vals.to(h) * tscale.to(h)`` (a low-precision multiply). The kernel's
    # cast order is the frozen reference, so eager follows it rather than
    # multiplying in fp32 and casting the product.
    tier = steering_dynamic_vec.unsqueeze(0).to(h_dtype)
    tier = tier * tscale.unsqueeze(-1).to(h_dtype)
    return out + tier


def apply_steering_fake(
    hidden_states: torch.Tensor,
    steering_table: torch.Tensor,
    steering_index: torch.Tensor,
    any_active: torch.Tensor,
    steering_scales: torch.Tensor,
    steering_dynamic_vec: torch.Tensor,
    steering_token_scales: torch.Tensor,
    steering_row_gate: torch.Tensor,
    steering_monitor_probe: torch.Tensor,
    steering_monitor_params: torch.Tensor,
    steering_monitor_active: torch.Tensor,
    steering_decode_mask: torch.Tensor,
    steering_monitor_probe_table: torch.Tensor,
    steering_monitor_row_params: torch.Tensor,
    steering_monitor_row_active: torch.Tensor,
) -> torch.Tensor:
    """FX-tracing fake — correct shape, no computation."""
    return torch.empty_like(hidden_states)


direct_register_custom_op(
    op_name="apply_steering",
    op_func=apply_steering,
    fake_impl=apply_steering_fake,
    mutates_args=[],
    extra_dispatch_keys=("CPU",),
)


def steering_monitor(
    hidden_states: torch.Tensor,
    probe: torch.Tensor,
    params: torch.Tensor,
    monitor_active: torch.Tensor,
    steering_token_scales: torch.Tensor,
    steering_decode_mask: torch.Tensor,
    steering_row_gate: torch.Tensor,
) -> None:
    """In-graph monitor (Phase 2, §8): per-token gate into the tier and,
    optionally, the per-request row term.

    Reads the pre-steering residual at a probe site, computes a per-token
    score against ``probe``, maps it through the fixed elementwise policy
    ``gate = sigmoid(sharpness * (score - threshold))`` (``params =
    [threshold, sharpness, gate_rows]``), and **multiplies** the gate into
    ``steering_token_scales[:n]`` (the §5.4 tier gate) in place. When
    ``gate_rows`` is set it ALSO gates the per-request row term by
    multiplying ``steering_row_gate[t]`` by ``mask[t]·gate[t] + (1 −
    mask[t])`` — i.e. decode tokens (``decode_mask=1``) get ``·gate``,
    prefill tokens (``decode_mask=0``) are left at full strength so prefill
    rows (which feed prefix-cache keys) are never gated. See
    docs/design/dynamic_steering_row_gating.md.

    The multiply (not overwrite) is deliberate: the runner writes
    ``token_scales``/``row_gate`` fresh each step (the per-step reset) and
    the monitor modulates within the step. Tier prefill-safety holds
    because ``token_scales=0`` for prefill; row prefill-safety holds
    because ``decode_mask=0`` for prefill ⇒ ``row_gate *= 1``.

    ``monitor_active`` is a single-element bool tensor; when ``False`` this
    is a no-op. The op mutates ``steering_token_scales`` and
    ``steering_row_gate`` and returns ``None``.
    """
    # ``params`` is a ``(3,)`` buffer ``[threshold, sharpness, gate_rows]``;
    # the Triton kernel reads slot 2 unconditionally, so reject a short buffer
    # loudly on both paths rather than OOB-reading slot 2 on GPU.
    if params.numel() < 3:
        raise ValueError(
            "steering_monitor params must have >= 3 elements "
            "[threshold, sharpness, gate_rows]; got shape "
            f"{tuple(params.shape)}"
        )
    if hidden_states.is_cuda:
        from vllm.model_executor.layers.steering_monitor_kernel import (
            steering_monitor_triton,
        )

        steering_monitor_triton(
            hidden_states,
            probe,
            params,
            monitor_active,
            steering_token_scales,
            steering_decode_mask,
            steering_row_gate,
        )
        return
    # CPU eager: short-circuit on the host (the flag is written from the
    # same thread before this op runs, so ``.item()`` never blocks).
    if not bool(monitor_active.item()):
        return
    n = hidden_states.shape[0]
    if n == 0:
        return
    threshold = params[0]
    sharpness = params[1]
    gate_rows = bool(params[2].item())
    score = hidden_states.to(torch.float32) @ probe.to(torch.float32)
    gate = torch.sigmoid(sharpness * (score - threshold))
    steering_token_scales[:n] = steering_token_scales[:n] * gate.to(
        steering_token_scales.dtype
    )
    if gate_rows:
        mask = steering_decode_mask[:n]
        # decode → ·gate ; prefill → ·1 (untouched)
        row_factor = mask * gate.to(mask.dtype) + (1.0 - mask)
        steering_row_gate[:n] = steering_row_gate[:n] * row_factor.to(
            steering_row_gate.dtype
        )


def steering_monitor_fake(
    hidden_states: torch.Tensor,
    probe: torch.Tensor,
    params: torch.Tensor,
    monitor_active: torch.Tensor,
    steering_token_scales: torch.Tensor,
    steering_decode_mask: torch.Tensor,
    steering_row_gate: torch.Tensor,
) -> None:
    """FX-tracing fake — declares the mutation, computes nothing."""
    return None


direct_register_custom_op(
    op_name="steering_monitor",
    op_func=steering_monitor,
    fake_impl=steering_monitor_fake,
    mutates_args=["steering_token_scales", "steering_row_gate"],
    extra_dispatch_keys=("CPU",),
)
