# Overview

This document indexes the interpretability-infrastructure features built on this
vLLM fork. They share one data plane — the residual-stream hook points
(`pre_attn`, `post_attn`, `post_block`) and the persistent-buffer + opaque-op
discipline that keeps interventions CUDA-graph-safe — and layer on each other:
capture taps the residual, steering adds to it, patching overwrites it, the
patch source store reuses the capture pipeline, and the dynamic-steering
control plane closes the capture → steering feedback loop in-process.

GPU/e2e validation for all of these is mapped in
[docs/testing/interpretability_e2e.md](testing/interpretability_e2e.md).

```yaml
Overview:
  description: >
    Residual-stream interpretability primitives for vLLM — capture, steering,
    and activation patching — sharing one graph-safe data plane and reusing
    each other's machinery, plus a dynamic-steering control plane that closes
    the activation -> steering feedback loop (monitor a residual, decide a
    policy, actuate steering) at the engine step granularity.
  subsystems:
    data_plane: >
      Per-(layer, hook) residual-stream hook points folded into
      apply_layer_steering / apply_block_steering. Persistent buffers + opaque
      ops (mutates_args=[]) so a FULL cudagraph replay reads each step's values.
      Buffers attach at model build via register_steering_buffers, limited to
      the --interp-site allowlist when one is set (natively
      implemented decoders use vllm/models/common/interventions.py:
      register_layer_steering_buffers, plus interventions_configured to turn
      off fusions that hide or split a hook site only when an intervention is
      configured); disabled mode constant-folds out of the forward. Tier-agnostic scaffolding (hook-attr
      dicts, buffer-sizing knob, kernel warmup harness, phase-tier storage,
      vector-spec validation core) is shared via intervention_common.py /
      intervention_kernel_common.py / phase_tiers.py; the steering row space
      (sentinel/global rows + static/dynamic pools) is defined once in
      steering_table_layout.py — see "Intervention Tier Template" in
      docs/features/steering.md.
    control_plane: >
      Per-request specs on SamplingParams / RequestMetadata, resolved
      rank-locally in the model runner (v1 and v2), with scheduler
      admission/backpressure and prefix-cache floors. Runner-agnostic mixins
      hold the shared logic; thin per-runner accessors project the batch.
    stores: >
      Capture consumers (entry-point plugins) sink tapped activations; the
      run-id-keyed PatchSourceStore holds clean-run activations for patching.
    dynamic_steering: >
      The loop joining capture and steering: an action vocabulary
      (SteeringVectorUpdate / RequestSteeringOverride / SteeringScaleUpdate /
      SteeringMonitorUpdate) carried from consumers to the runner via a sync
      on_step return or an async action queue, applied before the next step.
      Steering state lives in per-layer persistent GPU tables (global
      prefill/decode rows, per-request rows, a dynamic additive tier, per-row
      scales, in-graph monitor gates) mutated between steps and visible to
      CUDA-graph replay.
  data_flow: >
    Steering loop: forward pass -> capture hook writes residual to persistent
    buffers -> (sync) StepCaptureView handed to each sync consumer's on_step on
    the step thread -> consumer returns steering actions -> runner applies them
    to the steering tables before the next step builds its steering_index; OR
    (async) chunks dispatched -> consumer.on_capture -> action queue -> drained
    at the top of the next step.
    Patching: a clean prompt is captured once (patch_source consumer ->
    PatchSourceStore); destination requests carry patch specs; the runner
    resolves source vectors and writes per-(layer, hook) buffers before the
    forward; the apply path overwrites/interpolates the residual, then steering
    adds on top. The /v1/patch_sweep endpoint fans a (hooks x layers x
    positions) grid through continuous batching for one-call causal-tracing
    sweeps; when the referenced source run is missing and clean_prompt is given
    it auto-captures the clean run first. Large grids can stream per-cell
    results over SSE (stream: true / client on_cell).

Features Index:
  activation_capture:
    description: >
      Tap residual-stream activations during inference and content-address them
      into a CPU store via pluggable capture consumers (async chunks off the
      critical path, or sync consumers reading zero-copy GPU views on the step
      thread immediately post-forward).
    entry_points:
      - vllm.capture_consumers (entry-point group)
      - "SamplingParams.capture"
      - vllm/v1/capture/consumer.py (CaptureConsumer, SyncCaptureConsumer)
      - vllm/v1/capture/registry.py (entry-point load, build, sync validation)
      - vllm/v1/capture/config.py (graphsafe-key resolution at config build)
    depends_on: []
    doc: docs/features/capture_consumers.md
  activation_steering:
    description: >
      Per-request, per-token, CUDA-graph-safe intervention on the residual
      stream (three tiers, five hook points): additive vectors, plus
      directional clamps that bound a feature's projection along up to
      max_clamp_directions unit directions per site and run after the add.
      Multi-stream hyper-connection models add stream-width hooks:
      DeepSeek-V4 (mHC) and Qwen4Exp, whose standard hooks are a stream-mean
      view (vllm/models/qwen4_exp/common/interventions.py).
    entry_points:
      ["SamplingParams.steering_vectors", "SamplingParams.steering_clamps", "--enable-steering"]
    depends_on: [activation_capture]
    doc: docs/features/steering.md
  neuron_clamps:
    description: >
      Per-request set / add / scale of single MLP neurons (the SiLU-gated
      down_proj input) per phase, on native Qwen3 decoders. Clamps are part of
      the request's steering config and physical-row hash; per-layer
      (rows, K) tables on each Qwen3MLP are read through the shared
      steering_index by the apply_neuron_clamp op (Triton on CUDA).
    entry_points:
      - SamplingParams.neuron_clamps
      - --max-neuron-clamps-per-layer
      - vllm/model_executor/layers/neuron_clamp.py (apply_mlp_neuron_clamp)
      - vllm/v1/worker/steering_manager.py (_populate_neuron_clamp_tables)
    depends_on: [activation_steering]
    doc: docs/design/neuron_clamp.md
  transformers_backend_interventions:
    description: >
      Gives decoder layers built by the Transformers modeling backend the
      native hook points (pre_attn, post_attn, mlp_in, mlp_out, post_block)
      by analysing each layer's forward source for its residual adds and
      rewriting them into calls to apply_layer_steering / apply_block_steering.
      Installed only when an intervention is configured; unsupported layouts
      fail loudly with UnsupportedInterventionLayout.
    entry_points:
      - vllm/model_executor/models/transformers/base.py (Base._install_interventions)
      - vllm/model_executor/models/transformers/interventions/ (analysis, rewrite, hooks, install)
    depends_on: [activation_capture, activation_steering]
    doc: docs/features/transformers_backend_interventions.md
  steering_site_validation:
    description: >
      Model-aware admission of client steering specs. SteeringSiteGeometry
      (per-hook row width + layer-key bound, resolved once per process from
      the capture hook schema) gates every seam that admits per-request or
      named-module vectors/clamps: rejects hooks the model does not steer,
      rows not as wide as their hook (mHC stream hooks are hc * hidden), and
      out-of-range layers, with a typed SteeringSiteValidationError -> 400.
    entry_points:
      - vllm/config/steering_geometry.py (SteeringSiteGeometry, resolve_steering_site_geometry)
      - vllm/config/steering_types.py (maybe_pack_inline_steering_for_request)
      - vllm/v1/engine/input_processor.py (InputProcessor._validate_steering)
      - vllm/entrypoints/openai/steering/registry.py (SteeringModuleRegistry.register)
    depends_on: [activation_steering, activation_capture]
    doc: docs/features/steering_site_validation.md
  interp_site_allowlist:
    description: >
      --interp-site LAYER:HOOK allowlist shared by every intervention family.
      Steering/patch/clamp buffers register and capture ops are emitted only
      at allowed (layer, hook) sites, so unused sites compile to the stock
      forward and cost no KV-cache memory; requests, probe sites, graph-safe
      keys and SAE sites outside it are rejected. Unset = every site.
    entry_points:
      - vllm/config/interp_sites.py (InterpSites, parse_interp_sites)
      - "--interp-site / LLM(interp_sites=...)"
      - vllm/model_executor/layers/steering.py (register_steering_buffers)
      - vllm/model_executor/layers/activation_capture.py (capture_site_allowed)
    depends_on: [activation_steering, activation_capture, activation_patching, steering_site_validation]
    doc: docs/features/interp_sites.md
  activation_patching:
    description: >
      Overwrite/interpolate residual activations at (layer, hook, position)
      sites with a source vector — a prior clean run's captured activations
      (causal tracing), a named steering module / reserved "zeros", or a
      client-provided packed patch_vectors row — optionally through a per-dim
      mask (alpha·mask folded into a per-dim alpha table). Includes a
      server-side (hooks × layers × positions) sweep endpoint (capture- or
      vector-sourced) with SSE streaming and source-run lifecycle. A Dash
      dashboard example renders streamed sweeps as a live heatmap
      (examples/online_serving/patch_dashboard/).
    entry_points:
      ["SamplingParams.patch", "SamplingParams.patch_vectors", "--enable-patching", "POST /v1/patch_sweep"]
    depends_on: [activation_capture, activation_steering]
    doc: docs/features/activation_patching.md
  dynamic_steering:
    description: >
      Monitor -> policy -> actuate control plane; sync/async consumers emit
      steering actions applied with 1 (sync) or 1-3 (async) step latency.
    entry_points:
      - vllm/v1/capture/step_view.py (StepCaptureView / StepRequestView)
      - vllm/v1/worker/steering_action_queue.py (action vocabulary + queue)
    depends_on: [activation_capture, activation_steering]
    doc: docs/design/dynamic_steering.md
  consumer_controller_base:
    description: >
      The SyncCaptureConsumer contract ABC and the SteeringController base.
      SyncCaptureConsumer encodes the sync contract (on_step +
      global_capture_spec abstract; declared_graphsafe_keys defaulted to [])
      so an incomplete consumer fails clearly at construction instead of deep
      in config-build. SteeringController sits on top and owns per-request
      lifecycle, conversation scoping (bounded FIFO), and the
      trigger->latch->bridge pattern; subclasses implement only decide().
    entry_points:
      - vllm/v1/capture/consumer.py (SyncCaptureConsumer)
      - vllm/v1/capture/controller.py (SteeringController)
      - examples/.../minimal_examples.py (_SyncBase, ConversationLatchExample)
    depends_on: [activation_capture, dynamic_steering]
    doc: docs/design/dynamic_steering.md  # §5.6
  declarative_per_request_steering:
    description: >
      A client attaches its own conditional steering to a request (a nested list
      of when x scope x apply gates in RequestMetadata.steering) with NO
      server-registered consumer. A built-in auto-registered consumer maps gates
      to the steering substrate: probe x this_token gates run in-graph via the
      per-row monitor; other scopes are host-latched (reusing SteeringController).
      Vector sources are name-first (a probe/steer registry mirrored to every
      worker) with an inline base64 packed escape hatch; a NamedVec rides the wire
      un-inflated and resolves worker-side at admission. rest_of_conversation add
      persists server-side by reference to a registered name (inline refused) and
      bridges later turns by re-resolving the name with a digest guard; operator
      consumers win over client gates.
    entry_points:
      - vllm/v1/steering_schema.py (gate schema + resolve/build)
      - vllm/v1/capture/declarative.py (DeclarativeSteeringConsumer)
      - vllm/v1/capture/controller.py (ByRefLatch + latch/bridge)
      - vllm/v1/worker/steering_vector_registry.py (worker named-vector registry)
      - vllm/entrypoints/openai/steering/vector_registry.py (frontend mirror)
      - vllm/entrypoints/serve/steering/vectors_router.py (admin endpoints)
    depends_on: [dynamic_steering, consumer_controller_base]
    doc: docs/design/dynamic_steering.md  # §8.2
  sae_steering:
    description: >
      Per-(layer, hook) SAE feature surgery in two variants. Delta: encode the
      live residual, replace a small set of feature activations with
      caller-supplied clamp values, add the resulting decoder-direction delta
      back into the residual. Full reconstruction: replace the residual with
      decode(activate(encode(h))) + b_dec, optionally with the same clamps
      applied to the activation before decode (Scaling Monosemanticity /
      Golden Gate semantics). Clamp tables use row 0 as no-op sentinel, rows
      1/2 as global prefill/decode tiers, rows 3+ per-request; full-recon rows
      are gated per-site by an active-row table and keyed by FR-only phase
      hashes. Both variants compose with the additive tier and reuse its
      admission, scheduler-capacity, TP/PP, and prefix-cache machinery, with
      independent capacity pools per manager. Specs may opt into monitor
      gating (gated=True): per-row gate-participation buffers scale the
      clamp effect (delta scaled, FR clamp-blend; never the reconstruction)
      by the shared steering_row_gate the in-graph monitor writes —
      decode-only, prefill row gates stay 1.0.
      independent capacity pools per manager. Modules can opt into fp8
      (e4m3) weight-table storage with per-row fp32 scales via the manifest
      field storage_dtype, halving weight memory versus bf16; quantization
      happens worker-side at attach time.
    entry_points:
      - vllm/model_executor/layers/sae_steering.py (apply_layer_sae_delta)
      - vllm/model_executor/layers/sae_full_reconstruction.py (apply_layer_sae_full_reconstruction)
      - vllm/v1/worker/sae_clamp_manager.py (SAEClampManager)
      - vllm/v1/worker/sae_full_reconstruction_manager.py (SAEFullReconstructionManager)
      - "SamplingParams.sae_clamp_specs / SamplingParams.sae_full_reconstruction_specs"
      - "POST /v1/steering/modules/register with kind: sae_delta | sae_full_reconstruction"
    depends_on: [activation_steering]
    doc: docs/features/sae_steering.md
  qwen4_moe:
    description: >
      Qwen4-35B-A3B (HF qwen4_moe / Qwen4MoeForConditionalGeneration) served
      on the existing Qwen4Exp model: qwen4_moe configs parsed as qwen4_exp
      with the architecture kept, registry and architecture-list entries, the
      checkpoint's native Qwen4 tokenizer and chat encoder (tokenizer_mode
      qwen4), and the qwen4 reasoning/tool parsers. Port of upstream
      937ab3837e's functional parts. MTP drafts from GGUFs under pipeline
      parallelism, optionally scoring a vocabulary subset
      (VLLM_MTP_DRAFT_VOCAB_SIZE).
    entry_points:
      - vllm/transformers_utils/config.py (HFConfigParser.parse, qwen4_moe)
      - vllm/renderers/qwen4.py (Qwen4Renderer)
      - vllm/parser/qwen4.py (Qwen4Parser)
      - "--reasoning-parser qwen4 / --tool-call-parser qwen4"
      - vllm/models/qwen4_exp/nvidia/mtp.py (Qwen4ExpMTP.compute_logits)
    depends_on: []
    doc: docs/features/qwen4_moe.md
  sm8x_sparse_mla:
    description: >
      TRITON_MLA_SPARSE attention backend: DSA-style sparse MLA (GLM-5.3-Flash
      NoPE 512, DeepSeek-style 576) on CUDA compute capability 8.x with a
      bf16/fp16 KV cache, running the absorbed-MQA step on the Triton sparse
      attention kernels shared with the ROCm backend (split-K decode,
      single-pass prefill) with SM86-tuned tiles. Not an interpretability
      feature; listed for the GLM-5.3-Flash on 3090 deployment.
    entry_points:
      - vllm/v1/attention/backends/mla/triton_mla_sparse.py (TritonMLASparseBackend)
      - vllm/platforms/cuda.py (_get_backend_priorities, major == 8)
      - vllm/v1/attention/ops/rocm_aiter_mla_sparse.py (SparseAttnLaunch)
    depends_on: []
    doc: docs/features/sm8x_sparse_mla.md
  glm5next_pipeline_parallel:
    description: >
      Pipeline parallelism for GLM-5.3-Flash (glm5next): a non-last stage
      completes its last mHC layer's deferred hc_post and sends the
      [T, hc_mult, H] residual stream; the next stage's first layer runs a
      standalone hc_pre on it. MTP rejects PP; the mHC native ops apply the
      fused RMSNorm weight.
    entry_points:
      - vllm/models/glm5next/common/model.py (Glm5NextModel.forward, make_empty_intermediate_tensors)
      - vllm/models/glm5next/common/mtp.py (check_mtp_parallel_config)
      - vllm/model_executor/layers/mhc.py (MHCPreOp, MHCFusedPostPreOp forward_native)
    depends_on: []
    doc: docs/features/glm5next_pipeline_parallel.md
  pp_decode_balance:
    description: >
      Under async scheduling with pipeline parallelism, spreads decode
      requests evenly over the in-flight microbatches: a decode is deferred
      by a step while the current step holds more decodes than the lightest
      upcoming one, so streams that start together stop sharing one
      microbatch (4 streams on 3 stages: 2/1/1 instead of 4/0/0).
    entry_points:
      - vllm/v1/core/sched/scheduler.py (_DecodeBalancer, Scheduler._decode_balancer)
      - vllm/v1/core/sched/async_scheduler.py (decode_balance_window)
      - vllm/envs.py (VLLM_PP_DECODE_BALANCE)
    depends_on: []
    doc: docs/features/pp_decode_balance.md
  glm5next_sm8x_indexer:
    description: >
      The GLM-5.3-Flash kpool sparse-attention indexer on CUDA below SM90
      without DeepGEMM, and below SM89 without hardware fp8: a software e4m3
      codec (bit-identical to torch's saturating cast) for the kpool / FWHT
      cache-writing Triton kernels, and Triton prefill / paged-decode MQA
      logits kernels on the e4m3 bytes in place of DeepGEMM's. Cache format
      and top-k index interface unchanged; selected by device capability.
    entry_points:
      - vllm/models/glm5next/nvidia/sparse_indexer.py (SparseAttnIndexerKpool)
      - vllm/models/glm5next/nvidia/ops/sm8x_mqa_logits.py (sm8x_mqa_logits, sm8x_paged_mqa_logits)
      - vllm/models/glm5next/nvidia/ops/fp8_e4m3_sw.py (e4m3_encode, store_e4m3)
    depends_on: []
    doc: docs/features/glm5next_sm8x_indexer.md
```
