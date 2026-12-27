# Activation Steering

Activation steering adds precomputed vectors into the residual stream of
decoder layers during inference. It can be used to shift model behavior
without fine-tuning, for example for tone/style changes, behavioral
interventions, or SAE-derived steering vectors.

Alongside additive vectors, steering supports **directional clamps** that
bound a feature's projection instead of shifting every token
([below](#directional-clamps)).

This page is the user-facing guide to *static* steering in vLLM — vectors and
clamps a client or operator sets. For internal runtime details, see
[Steering Runtime Design](../design/steering_runtime.md). Two neighboring
pages cover the rest of the intervention stack:

- [Dynamic Steering](../design/dynamic_steering.md) — activation-conditioned
  steering (the model's own activations decide when/how much to steer), the
  in-graph monitor, and the declarative per-request `when × scope × apply`
  gates a client can attach to a request.
- [Activation Patching](activation_patching.md) — overwrite/interpolate an
  activation from a prior run at a `(layer, hook, position)` site, and the
  `/v1/patch_sweep` causal-tracing endpoint.

## Supported Scope

Steering is wired into the following decoder architectures:

- Llama family: `llama`, `llama4`, `nemotron`, `nemotron_nas`,
  `granite`, `solar`, `minicpm`, `minicpm3`, `mistral`, `apertus`
- Qwen family: `qwen3`, `qwen3_moe`, `qwen3_next`, `qwen3_5`
- Gemma family: `gemma2`, `gemma3`, `gemma3n`, `gemma4`
- Mixtral / MoE: `mixtral`, `phimoe`, `deepseek_v2`, `glm4_moe`,
  `glm4_moe_lite`, `exaone_moe`, `granitemoe`, `granitemoeshared`,
  `ernie45_moe`, `openpangu`, `minimax_m2`
- GLM / ChatGLM: `glm4`
- InternLM family: `internlm2`, `interns1_pro`, `iquest_loopcoder`
- Olmo family: `olmo_hybrid`
- Exaone family: `exaone4`
- Plamo family: `plamo3`
- Step family: `step1`, `step3_text`, `step3p5`
- Molmo family: `molmo`, `molmo2`
- Falcon / Command: `falcon`, `commandr`
- Other: `hyperclovax`, `opt`, `orion`, `mimo_v2`
- Added upstream after the 08-19 sync, all with the five-hook set unless
  noted: `ricursive`, `k2_horizon`, `lfm3` (conv and attention layers; also
  the LFM3 VL / audio / omni wrappers), `domyn_edge`, `zaya`, `cohere_compass`
  (text decoder of `CohereCompassForConditionalGeneration`), `alice_ai`
  (block attention residuals: the hooks steer the carried block-local partial
  sum and the newest committed source, so `post_block` captures are
  block-local and steering reaches later sublayers through the depth softmax),
  `dory` (each physical layer is attention-only, with `pre_attn` / `post_attn`,
  or MLP-only, with `mlp_in` / `mlp_out` / `post_block`; recurrent layers fire
  once per loop, and the nGPT renormalization makes vectors act non-linearly),
  and `unlimited_ocr` (`UnlimitedOCR2TextForCausalLM`; `pre_attn` / `post_attn`
  / `post_block` through the inherited `deepseek_v2` forward)

`llama` here means the native `vllm/model_executor/models/llama.py`, which
still serves architectures the registry maps to it (`InternLM3ForCausalLM`,
`IQuestCoderForCausalLM`) and the inner Llama language model of composite
models. Inner Qwen2 language models of composite models (Qwen2-VL, Qwen2.5-VL,
Qwen2-Audio, dots.ocr, MiniCPM-V, ...) are built as `qwen3` with Qwen2-style
attention and carry the `qwen3` hook set.

### Transformers modeling backend

Architectures served by the Transformers modeling backend
(`vllm/model_executor/models/transformers/`) are hooked generically: when
steering, patching, or capture is configured, the backend rewrites each
decoder layer's forward so its residual adds go through the same
`apply_layer_steering` / `apply_block_steering` sites as native layers, with
all five hook points (`pre_attn`, `post_attn`, `mlp_in`, `mlp_out`,
`post_block`) and the full capture → patch → steer → SAE → clamp stack. See
[Transformers Backend Interventions](transformers_backend_interventions.md).
This covers, among the registry's Transformers-backed entries:

- Llama family: top-level `llama` (`LlamaForCausalLM`), the `LlamaModel` and
  `MistralModel` embedding entries, `arcee`, `cwm`, `smollm3`
- Qwen family: `qwen2` (`Qwen2ForCausalLM`, `Qwen2Model`), `qwen2_moe`
- Gemma family: `gemma`, `vaultgemma`
- MoE: `olmoe`, `flex_olmo`, `hunyuan_v1` (dense and MoE), `mellum`,
  `kolibri1`
- Olmo family: `olmo`, `olmo2`, `olmo3`
- Phi family: `phi` (parallel block), `phi3`
- GLM: `glm`
- Other: `gpt_neox` (parallel and sequential), `stablelm` (parallel and
  sequential), `jais2`, `seed_oss`, `starcoder2`, `gpt_bigcode`
- Composite models built through the backend (e.g. `aria`, or Llava with
  `--model-impl transformers`): their language model is hooked; vision towers
  are not
- Moved to the backend by upstream in the 12-23 sync: `AXK1`, `param2moe`
  (both `TransformersMoEForCausalLM`) and `exaone`
  (`TransformersForCausalLM`). Their native files, which carried hand-placed
  hooks, are gone; the generic installer now covers them. The backend needs
  `transformers>=5.23.0` for `AXK1` and `>=5.25.0` for `param2moe` and refuses
  to load them on older versions. Since the move only `AXK1` has been run
  with steering enabled (dummy weights, steerable-layer discovery, on
  `transformers` 5.25.1); `exaone` and `param2moe` have not

`dbrx` was removed upstream in the same sync, and its hooks with it.

A decoder layer whose forward the backend cannot analyse fails model loading
with `UnsupportedInterventionLayout` when an intervention is configured,
rather than serving with the intervention silently inert. Servers with no
intervention configured run the upstream forward unchanged. `arctic`
(`ArcticForCausalLM`), `StableLMEpochForCausalLM`, `LLaMAForCausalLM`,
`TeleChat2ForCausalLM`, `TeleChat3ForCausalLM`, `RWForCausalLM`,
`Fairseq2LlamaForCausalLM`, and `GritLM` were removed upstream outright.

Architectures that live in the hardware-split `vllm/models/` packages (a
per-vendor `nvidia/` and `amd/` implementation behind one registry entry) are
hooked per implementation, so coverage can differ by platform:

- `deepseek_v4` — both the NVIDIA and ROCm implementations are hooked
  (multi-stream mHC hook set; see [mHC Steering](#mhc-steering))
- `qwen3_5` — serves `Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM`, and the
  two `*ForConditionalGeneration` entries. The NVIDIA, ROCm, and XPU
  implementations are all hooked with the full five-hook set; other platforms
  fall back to `vllm/model_executor/models/qwen3_5.py`, which is hooked too.
  On NVIDIA and ROCm, configuring steering, patching, or capture turns off the
  decoder's deferred MLP all-reduce (TP>1) and, on NVIDIA, the norm→`gate_up_proj`
  input-quant fusion, so `mlp_in`/`mlp_out`/`post_block` see complete,
  full-precision activations. On XPU it turns off residual sequence
  parallelism, which would hand every hook a token shard. Servers with none of
  them configured keep the fused path.
- `qwen4_exp` — serves `Qwen4ExpForCausalLM` and
  `Qwen4ExpForConditionalGeneration` (Qwen3.8-Flash-Next). The NVIDIA and ROCm
  implementations are both hooked. Their decoder forwards are near copies and
  call the shared helpers in `vllm/models/qwen4_exp/common/interventions.py`.
  The hook set is the five standard hooks on a stream-mean view plus three
  multi-stream hooks; see
  [Hyper-Connection Steering (Qwen4Exp)](#hyper-connection-steering-qwen4exp).
  The fused HC combine+norm, the sm_90+ down+SiLU and up+gate-mix kernels, and
  the ROCm two-stage combine+mix all still return the materialized streams the
  hooks act on. One fusion is given up: on NVIDIA, upstream defers the
  shared-expert add into the HC combine kernel, so the MoE output is never a
  tensor; backbone layers of an intervened server build the materialized MoE
  block instead (the MTP drafter keeps the deferral). On ROCm, `--monokernel`
  is rejected when an intervention is configured. The XPU and CPU
  implementations are not hooked. HC sequence parallelism
  (`enable_hc_sp`, or sequence-parallel MoE at TP>1) is rejected at model
  build when steering, patching, or capture is configured, because it shards
  the streams over the token axis. The `Qwen4ExpMTP` drafter is not hooked,
  like the other MTP drafters.
- `kimi_k3` — serves `KimiLinearForCausalLM` and `KimiK3ForConditionalGeneration`.
  Only the NVIDIA implementation (`vllm/models/kimi_k3/nvidia/model.py`) is
  hooked. The ROCm implementation (`vllm/models/kimi_k3/amd/linear.py`) carries
  its own `KimiDecoderLayer` with a separate attention-residual forward path and
  is **not** hooked, so steering, capture, and patching are inert for this
  architecture on ROCm; the same holds for the XPU implementation
  (`vllm/models/kimi_k3/xpu/`). Known gap on NVIDIA: sequence parallelism is
  not turned off under interventions, so with expert parallelism at TP>1 (and,
  since the 12-23 sync, PP>1 with MegaMoE) the hooks see a token shard.
- `step5` — `Step5ForCausalLM` and `Step5ForConditionalGeneration`, NVIDIA and
  ROCm. On NVIDIA, configuring an intervention turns off sequence parallelism
  (and with it the reduce-scattered `o_proj`), so the MegaMoE path dispatches
  every token on each TP rank. The MTP drafter registers no buffers.
- `beam` — NVIDIA and ROCm. The fused `beam_norm_residual_norm` boundary never
  materializes the branch, so an intervened server runs the same arithmetic
  unfused and, on NVIDIA, skips the MNNVL all-reduce workspace. Each sublayer
  join rescales the stream, so a `pre_attn` vector reaches the block output
  scaled by the two downstream residual scales and a `post_attn` vector by one.
- `flint` — single implementation. The low-latency kernels that fold the input
  add-norm into the QKV GEMV and the post-attention add-norm into the MoE are
  skipped when an intervention is configured.
- `muse_spark` — NVIDIA and ROCm. The FP32 stream is a gated blend whose FFN
  half is deferred into the next layer's fused boundary, so an intervened layer
  does the blend itself and exposes `post_block` on the blended stream;
  `pre_attn` / `post_attn` vectors reach the block output scaled by the
  downstream gate. `decode_backend=latency_specialized` (NVIDIA) and
  `--monokernel` (ROCm) are rejected at startup when an intervention is
  configured. On ROCm with online FP8 dense linears, an intervened layer
  applies `pre_attn` on the FP8 attention branch and skips the quantizing
  pre-FFN norm, whose FP8 rows are written before `mlp_in` could edit them;
  the FP8 pooler then quantizes the hooked input itself.
- `mistral_large4` — NVIDIA and ROCm; the deferred all-reduce is off when an
  intervention is configured, and the ROCm specialized/monokernel decode is
  rejected.
- `deepseek_v41`, `glm5next`, `hy_v4`, `hy_v4_flash` — multi-stream residuals
  (DeepSeek-style mHC for V4.1 and GLM-5.3; HY V4's gated iHC channels), wired
  with the [mHC hook set](#mhc-steering): single-stream `pre_attn` /
  `post_attn` / `mlp_in` / `mlp_out` plus `mhc_streams_*`, no `post_block`.
  Single-stream configurations (GLM `mhc=False`, HY `enable_ihc=False`) get
  the standard five hooks. NVIDIA and ROCm are hooked for V4.1, GLM-5.3 (one
  shared forward) and HY V4; HY V4 Flash is hooked on NVIDIA only (its ROCm
  implementation, new upstream, is not). With an intervention configured,
  sequence-parallel MoE / iHC sequence parallelism, HY's fused iHC boundaries,
  the V4.1 ROCm `amd_kernels` routes, the mHC side stream and fused mHC
  all-reduce, decoder replay, and specialized/mono decode are turned off (`auto` falls back; an explicit `latency_specialized` or
  `--monokernel` is rejected, as is V4.1 MegaMoE, which requires sequence
  parallelism). Capture picks the mHC schema from the top-level
  `hf_config.hc_mult`, so the GLM-5.3 VL wrapper and single-stream GLM / HY
  configurations get a mismatched capture schema (known gap).

- `inkling2` — serves `Inkling2ForConditionalGeneration` (Inkling 2 Small) and
  `Inkling2LoopForConditionalGeneration` (Inkling 2 Mini, looped). NVIDIA only
  (the ROCm implementation, new upstream, is not hooked), all backends (native
  NVFP4 / MXFP8, which upstream now also runs on SM8x; quant-method / GGUF /
  BF16 on SM8x when the checkpoint has no native quant config), full five-hook set
  with one site per layer *visit*. Block attention residuals replace the
  residual stream with the running block state; configuring steering,
  patching, or capture runs the unfused short convs and AttnRes mixes so
  each hook edits what the next sublayer reads. See
  [Looped Models](#looped-models-inkling-2-mini).

- `zaya` — `vllm/models/zaya/nvidia/` (upstream moved it out of
  `model_executor/models/` in the 12-23 sync). Upstream's forward joins each
  branch inside the next norm kernel and stages or defers the MoE, so the
  residual stream, the MoE input and the MoE output are never tensors. A layer
  with an allowed site on an intervened server runs the unfused
  `forward_intervened` instead; stock and intervened layers can mix in one
  model, so `--interp-site` keeps the fused path on the other layers.
  `single_forward` / `double_forward` drafting is rejected when an
  intervention is configured. Upstream's router kernel (`_router_top1`)
  asks for 152 KiB of shared memory per block, more than an RTX 3090 (SM86,
  99 KiB) has, so since the sync the model does not start on that GPU with or
  without interventions, and `forward_intervened` has only been run against
  stubbed sublayers.
- `gemma4` — upstream fuses the post-attention residual add into the pre-MLP
  norm. A layer whose `post_attn` site is live does the add itself and calls
  the plain norm; other layers keep the fused call. The fast-prefill KV-only
  split of the last self-decoder layer is off on an intervened server.

Not hooked: `deepseek_v32` (`DeepseekV32ForCausalLM`, `GlmMoeDsaForCausalLM`)
and `dots3_note`, whose decoder layers never carried hooks; `inkling`,
`minimax_m3`, and `mistral5` and `clipstral` (both new upstream).

End-to-end tested with real weights:

- Gemma 3 (primary test target)
- StableLM (Transformers backend), step3p5, Mixtral, DeepSeek V2, PhiMoE,
  GLM4 MoE, Exaone MoE
  (via `*_real_weights` tests in
  `tests/models/language/generation/test_steering.py`)

Other listed architectures have hook wiring and pass small-decoder fixture
tests but have not been validated against released checkpoints.

Manifold-constrained hyper-connection (mHC) steering is wired for
DeepSeek-V4 (`deepseek_v4`), which carries a multi-stream residual rather
than a single residual. See [mHC Steering](#mhc-steering) for the extra
hook points and the per-stream vector format. Qwen4Exp (`qwen4_exp`) also
carries a multi-stream hyper-connection residual. It keeps the standard
hook names on a stream-mean view and adds the same multi-stream hooks; see
[Hyper-Connection Steering (Qwen4Exp)](#hyper-connection-steering-qwen4exp).

The full HTTP surface (packed per-request vectors, clamps and their
exactness edges, `/v1/steering/set|clear`, named modules, request-level
400s) is exercised against a live `vllm serve` process by the collected,
CUDA-gated suite in
`tests/entrypoints/e2e/serve/interp/test_server_steering_e2e.py`; the manual
`tests/gpu_clamp_validate.py` script remains for ad-hoc runs.

Also supported:

- Global steering through HTTP endpoints
- Per-request steering through `SamplingParams`
- Three additive tiers (base / prefill-specific / decode-specific)
- Five hook points on standard models: `pre_attn`, `post_attn`, `post_block`
  (residual stream) plus `mlp_in`, `mlp_out` (MLP branch; wired on
  gemma3/gemma4 and the qwen3 family). mHC models expose an additional
  multi-stream hook set — see [mHC Steering](#mhc-steering)
- Directional clamps on the same three tiers (see
  [Directional Clamps](#directional-clamps))
- Phase-aware scheduler admission for per-request steering
- Prefix-cache separation for different prefill steering configs
- Continuous batching
- `torch.compile` and CUDA graph execution
- Both GPU model runners: the v1 runner and the v2 runner (the control plane
  is shared via `SteeringModelRunnerMixin`; see
  [Steering + Capture on the V2 Model Runner](../design/v2_runner_steering_capture.md))
- Activation-conditioned (dynamic) steering, where the model's own activations
  decide when and how much to steer — see
  [Dynamic Steering](../design/dynamic_steering.md)

## Steering Model

Steering uses a three-tier additive composition model:

```text
effective_prefill = global_base + global_prefill + request_base + request_prefill
effective_decode  = global_base + global_decode  + request_base + request_decode
```

Each vector entry can be written either as:

- a bare vector: `list[float]`
- a scaled entry: `{"vector": [...], "scale": float}`

Scaled entries are multiplied before addition.

## Directional Clamps

In addition to additive vectors, steering supports **directional
projection clamps**: constrain the hidden state's scalar coordinate along
a direction to an interval, per token, at any hook point:

```text
p  = h · v̂                      # current expression of the feature
h' = h + strength · (clip(p, min, max) − p) · v̂
```

A token whose projection is already inside `[min, max]` is untouched, and
everything orthogonal to the direction is always preserved — unlike an
additive vector, which shifts every token by the same amount.

Clamp entries live in `steering_clamps` / `prefill_steering_clamps` /
`decode_steering_clamps` (per-request), the same tier names on
`/v1/steering/set` (`clamps` / `prefill_clamps` / `decode_clamps`,
global), and an optional clamps tier on named modules:

```json
"steering_clamps": {
  "post_block": {
    "20": [
      {"vector": [/* hidden_size floats */], "max": 4.0},
      {"vector": [/* ... */], "value": 8.0, "strength": 0.5}
    ]
  }
}
```

Entry semantics:

- `{"vector": v, "min": lo, "max": hi}` — clamp the projection to
  `[lo, hi]`; either bound may be omitted (one-sided).
- `{"vector": v, "value": c}` — sugar for `min = max = c` (pin the
  feature to a constant expression; `c = 0` is directional ablation).
- `strength` in `[0, 1]` applies a partial correction (default 1.0).
- Directions are **unit-normalized server-side**, so bounds are in
  unit-projection space and portable across vectors. Zero vectors are
  rejected.
- Unlike vectors, tiers merge by **concatenation** (base entries first,
  then phase entries) — each direction is an independent constraint. Up
  to `--steering-config.max_clamp_directions` (default 4) directions per
  (hook, layer) site after composing global + per-request tiers.

Clamps run **after** additive steering at each hook, so the bound holds on
whatever leaves the site. They participate in the steering config hash,
so prefix caching stays correct, and clamp-only requests are admitted
exactly like vector requests.

Test anchors: clamp math in
`tests/model_executor/layers/test_clamp_op.py` (eager) and
`test_clamp_gpu.py` (Triton parity, CUDA); engine-level behavior
(exactness edges, clamp-after-add ordering, decode-only phase, global
RPC tier, prefix-cache separation, CUDA-graph batching, packed-vs-JSON)
in `tests/models/language/generation/test_steering_clamps.py`; TP/PP
equivalence in `test_steering_distributed.py`; live-server HTTP checks
in the manual `tests/gpu_clamp_validate.py` script.

### Gating clamps with a probe ("clamp when a feature fires")

Clamps can be **modulated by the in-graph monitor**: when the monitor's
probe fires, every clamp's effective strength scales with the per-token
gate value (`effective = strength × gate`, `gate ∈ [0, 1]`). This
expresses "detect a condition at layer L, clamp a feature at layers ≥ L".
The gate is row-level — it scales all of a token's clamp directions at a
site uniformly, the same per-token gate the additive steering row term
reads.

**The working flow is server-side and global** (not per-request):

1. Start the server with `--steering-config.enable_cross_layer_monitor`
   (a.k.a. *monitor writes gates*): the monitor then materializes the
   per-token gate into the shared row-gate buffer that both the additive
   steering path and the clamp ops read.
2. Install a **global** steering monitor with `gate_rows` at the probe site
   (via a server-registered steering consumer emitting an untargeted
   `SteeringMonitorUpdate`). All steered rows — and all clamps — at layers
   ≥ the probe layer are then modulated by that probe.

Without `enable_cross_layer_monitor` (the default fused mode) the gate is
computed inside the additive steering kernel and never reaches the separate
clamp op, so clamps always run ungated.

**Per-request clamp gates are not supported.** The declarative gate wire
schema reserves `apply.kind = "clamp"` for a future materializing per-row
monitor, but requests carrying it are **rejected with HTTP 400** in every
server mode: the shared row-gate buffer is written only by the global
monitor, so a per-request probe could never reach the clamp op — the
request's declared probe/threshold/scope would be silently ignored.
`add` / `attenuate` gates (which target additive steering) are unaffected.

Picking bounds: capture activations at the target site (the capture
feature), compute `h · v̂` over representative traffic to see the
projection's natural range, then set `min`/`max` relative to it.

### Packed clamp submission format

Each of the three per-request clamp fields (and the `clamps` /
`prefill_clamps` / `decode_clamps` tiers of `/v1/steering/set` and named
modules) also accepts a **binary packed** form that avoids re-sending clamp
directions as JSON float lists and re-parsing/normalizing them per request.
Per hook point, mirroring `SteeringHookPacked`:

```json
"steering_clamps": {
  "post_block": {
    "dtype": "float64",
    "shape": [3, 4096],
    "layer_indices": [20, 20, 21],
    "data": "<base64 contiguous [n, hidden] tensor>",
    "bounds": [[-2.0, 2.0], [null, 4.0], [0.0, 0.0]],
    "strengths": [1.0, 0.5, 1.0]
  }
}
```

- Row `i` is the direction for `layer_indices[i]`; a layer may appear in
  several rows (one per clamp direction). **Row order within a layer is
  preserved** — it is the tier-concat order that the per-site `K` budget
  applies to.
- `bounds` is one `[lo, hi]` pair per row; `strengths` is one value per row
  (both stay as small JSON lists — only the direction vectors are bulk). An
  **infinite** bound is written as JSON `null` (`lo` null → `-inf`, `hi` null
  → `+inf`); all present bounds must be finite.
- Pack directions at **`float64`** for a bit-identical prefix-cache hash
  versus the equivalent JSON submission. Narrower dtypes are accepted but may
  cost a one-time cache miss when the same config is also sent as JSON
  (same trade-off as the packed steering-vector path).
- Both this packed form and the JSON entry-list form are **client input
  shapes only**: ingestion normalizes every clamp tier into one canonical
  in-process type (`SteeringClamps`, `vllm/config/steering_types.py` — raw
  float64 rows + bounds/strengths per hook), which is also exactly what
  crosses the APIServer→EngineCore wire (msgpack map with binary row data,
  no base64). Directions are unit-normalized at consumption, so a packed
  and a JSON submission of the same logical config are interchangeable.

Legacy JSON and packed clamp tiers can be mixed across fields in the same
request (e.g. `steering_clamps` packed, `prefill_steering_clamps` JSON). The
gRPC API carries the same layout as a `ClampHookPacked` message (with
`bounds` flattened to `[lo0, hi0, lo1, hi1, ...]` and infinities as native
`±inf` doubles).

## Enabling Steering

Global steering is always available for steerable models. Per-request
steering must be enabled explicitly.

```bash
# Global steering only
vllm serve google/gemma-3-4b-it

# Per-request steering
vllm serve google/gemma-3-4b-it \
  --enable-steering \
  --max-steering-configs 4
```

| Flag | Default | Meaning |
| --- | --- | --- |
| `--enable-steering` | `False` | Enables per-request steering tables and scheduler admission |
| `--max-steering-configs` | `4` | Maximum distinct per-request steering configs in one batch |

Without `--enable-steering`, global steering still works, but per-request
`SamplingParams.steering_vectors` are not admitted as distinct configs.

## Hook Points

Steering is applied to the carried residual stream, not to a post-norm
activation that is discarded immediately afterward.

| Hook Point | Meaning |
| --- | --- |
| `pre_attn` | Residual stream before attention |
| `post_attn` | Residual stream after attention |
| `post_block` | Residual stream after MLP |
| `mlp_in` | MLP branch: normed input entering the MLP sublayer |
| `mlp_out` | MLP branch: sublayer output before its residual add |

For supported models, these hooks are wired directly into each decoder
layer's forward path. Unused hook points are zero-valued no-ops.

The three residual-stream hooks steer the carried residual and are wired on
every steerable model. `mlp_in`/`mlp_out` steer the MLP *branch* tensor and
are wired on gemma3, gemma4, the qwen3 family (`qwen3`, `qwen3_moe`,
`qwen3_next`/Qwen3.5), `qwen4_exp`, every Transformers-backend architecture,
and the families added after the 08-19 sync listed above; on other models
they are silent no-ops (buffers exist
but no emission site). Note an additive steer at `mlp_out` propagates
identically to `post_block` — the branch is added to the residual stream —
so `mlp_out` exists chiefly for patching (replace/ablate the MLP branch);
`mlp_in` is the genuinely new steering site (its effect passes *through*
the MLP nonlinearity).

## mHC Steering

DeepSeek-V4 uses manifold-constrained hyper-connections (mHC): instead of
one residual stream it carries `hc_mult` parallel hidden-size streams that
are mixed per token. Steering is wired at both the single-stream sublayer
boundaries and the multi-stream residual. The string names match the
[capture](capture_consumers.md) framework's mHC hook names, so a tensor can
be both captured and steered under one identifier.

| Hook Point | Tensor | Vector shape | Width |
| --- | --- | --- | --- |
| `pre_attn` | normed single-stream attention input | `(hidden,)` | `hidden` |
| `post_attn` | single-stream attention output | `(hidden,)` | `hidden` |
| `mlp_in` | normed single-stream FFN input | `(hidden,)` | `hidden` |
| `mlp_out` | single-stream FFN output | `(hidden,)` | `hidden` |
| `mhc_streams_pre_attn` | multi-stream residual entering attention | `(hc_mult, hidden)` | `hc_mult * hidden` |
| `mhc_streams_pre_mlp` | multi-stream residual entering the FFN | `(hc_mult, hidden)` | `hc_mult * hidden` |
| `mhc_streams_final` | final multi-stream residual before the head fold | `(hc_mult, hidden)` | `hc_mult * hidden` |

The single-stream hooks tap the tensor **after** the sublayer norm — the mHC
pre kernels fuse `attn_norm`/`ffn_norm`, so the pre-norm tensor is never
materialized. This matches the standard `mlp_in` contract (the normed branch
input) and holds on both the nvidia and AMD paths.

DeepSeek-V4 has no single-stream `post_block` hook — its end-of-layer
residual is the multi-stream tensor, so steer `mhc_streams_pre_mlp` of the
next layer (or `mhc_streams_final` at the tail) instead.

Note the apply timing at the multi-stream hooks: the sublayer input and
the mixing coefficients are computed from the streams *before* the steer
runs, so a vector at `mhc_streams_pre_attn` / `mhc_streams_pre_mlp` takes
effect through the sublayer's mix-back and the residual carried into
subsequent layers — not through that sublayer's own input. To steer the
tensor the sublayer itself consumes, use the single-stream hook
(`pre_attn` / `mlp_in`) at the same layer.

Every intervention family works at an mHC hook: additive vectors, the
dynamic tier, in-graph monitors, patch, and directional clamps are all
registered at the hook's own width, so a clamp direction at
`mhc_streams_pre_attn` is a unit vector in the full `hc_mult * hidden`
stream space. Budget for the memory: clamp direction buffers scale with
hook width, so the multi-stream hooks cost `hc_mult x` a single-stream hook.

Multi-stream hooks take an **independent vector per stream**. The vector is
supplied flattened to `hc_mult * hidden` values in stream-major order
(stream 0's full hidden vector, then stream 1's, …); to steer every stream
identically, repeat the same `hidden`-length block `hc_mult` times. The
wire format is unchanged from single-stream steering — the packed
`(num_layers, width)` blob and the `SamplingParams` list-of-floats both
just carry the wider row:

```python
import numpy as np

# Steer stream 1 only, on mhc_streams_pre_attn of layer 20.
hc_mult, hidden = 4, 4096
row = np.zeros((hc_mult, hidden), dtype=np.float32)
row[1] = my_direction  # (hidden,)
params = SamplingParams(
    steering_vectors={"mhc_streams_pre_attn": {20: row.reshape(-1).tolist()}},
)
```

`mhc_streams_final` is a model-level hook: it is keyed to the last decoder
layer index, so request it on that layer.

Per-request and named-module rows are width-checked per hook (see
[Request Validation](#request-validation)), so a stream-hook row must be
`hc_mult * hidden` wide and a single-stream row `hidden` wide on the same
request.

## Hyper-Connection Steering (Qwen4Exp)

Qwen4Exp (Qwen3.8-Flash-Next) carries `hc_count` hyper-connection streams of
`hidden_size` each (4 × 2560 on the released model), stored stream-major as
`[tokens, hc_count * hidden]`. Each sublayer reads one `hidden`-wide input,
the *mix*: a learned, gated mean of the per-stream RMS-normalized streams.
It writes its output back to every stream through a learned per-stream
injection weight, the *combine*:
`stream_i += out * 2 * sigmoid(logit_i / hc_count)`. The embedding enters as
`hc_count` identical copies. A final mixer collapses the streams for the LM
head. There is no single tensor that is "the residual".

| Hook Point | Tensor | Vector shape | Width |
| --- | --- | --- | --- |
| `pre_attn` | stream mean of the streams entering the attention mix (after PLE) | `(hidden,)` | `hidden` |
| `post_attn` | stream mean after the attention combine | `(hidden,)` | `hidden` |
| `post_block` | stream mean after the MoE combine (HF `hidden_states[L+1]`, averaged) | `(hidden,)` | `hidden` |
| `mlp_in` | MoE input (the MoE mix output) | `(hidden,)` | `hidden` |
| `mlp_out` | MoE output, before the combine | `(hidden,)` | `hidden` |
| `mhc_streams_pre_attn` | full streams entering the attention mix | `(hc_count, hidden)` | `hc_count * hidden` |
| `mhc_streams_pre_mlp` | full streams after the attention combine | `(hc_count, hidden)` | `hc_count * hidden` |
| `mhc_streams_final` | full streams the final mixer reads (last layer only) | `(hc_count, hidden)` | `hc_count * hidden` |

**Residual hooks take a stream-mean view.** At `pre_attn`, `post_attn`, and
`post_block`, every family reads the mean over the streams: capture, patch,
additive, SAE, clamp, and the dynamic-tier monitors. An edit to that view is
added as the same delta to every stream. An additive vector `v` therefore
adds `v` to each stream, and the captured mean moves by exactly `v`. The
reasons for this choice:

- It is what "steer the residual stream at layer L" means on a standard
  model, generalized. At `hc_count == 1` it is ordinary residual steering.
  Broadcasting a delta keeps the streams' relative structure, just as an
  additive steer leaves the rest of a standard residual alone.
- Capture and steering share the coordinate. A difference of means captured
  at `post_attn` of layer L, fed back as a `post_attn` vector, shifts the
  next capture by that difference. Hidden-width SAEs and probes trained on
  these captures can be served at the same hook.
- The hooks stay `hidden` wide, so `:all` captures, existing tooling, and
  hidden-width steering vectors work unchanged.

The alternatives were rejected. Making `pre_attn` the attention input (the
mix output) would steer a branch tensor that is discarded after the
sublayer; `mlp_in` already covers that for the MoE. Making the residual
hooks full-width would break every hidden-width consumer. The full streams
are still available through the `mhc_streams_*` hooks, which use DeepSeek-V4's
names, widths, and stream-major layout. Those hooks carry an independent
vector per stream: a `hidden` vector `v` repeated `hc_count` times at
`mhc_streams_pre_attn` steers identically to `v` at `pre_attn`, and the
`pre_attn` capture is the mean of the `mhc_streams_pre_attn` capture.

**Timing** matches standard models. `pre_attn` / `mhc_streams_pre_attn`
(and `post_attn` / `mhc_streams_pre_mlp`) edit the carried streams *after*
that sublayer's mix has read them, the same way a standard `pre_attn` edit
lands after `input_layernorm` has read the residual. The edit reaches every
later sublayer and layer, but not that sublayer's own input. To steer what
the MoE reads, use `mlp_in`. At one site the full-width hook runs before
the mean hook, so a mean-hook capture sees a stream-hook edit made at the
same site.

**Block output.** The NVIDIA and ROCm layers defer each combine into the next
layer's fused combine+norm kernel, so `post_block` and `mhc_streams_final`
form the combine themselves: in fp32, only when something reads or edits the
hook. Edits are folded back into the pre-combine streams. The combine is
affine in the streams, so the fused kernels run unchanged and see exactly
the edited block output. Under PP, a non-last rank materializes the combine
before shipping the streams, so the edit crosses the stage boundary.

**`mlp_out` vs `post_block`.** Unlike on standard models, a vector at
`mlp_out` does not propagate like the same vector at `post_block`. The
branch is scaled by each stream's injection weight, so `stream_i` gains
`v * 2 * sigmoid(logit_i / hc_count)` rather than `v`.

**Precision.** Edits at the derived views (the stream mean and the block
output) are applied as `edited_view - view` added in fp32, then rounded once
to the model dtype. This costs one extra bf16 rounding on top of a direct
add, at most `ulp(view) / 2` per element. `mhc_streams_pre_attn` and
`mhc_streams_pre_mlp` edit the streams directly. A zero or inactive row is
a bitwise no-op.

**Coverage and limits.**

- Both NVIDIA (`vllm/models/qwen4_exp/nvidia/model.py`) and ROCm
  (`.../amd/model.py`) are hooked through the shared
  `vllm/models/qwen4_exp/common/interventions.py`.
- `mhc_streams_final` is model-level, registered only on the last decoder
  layer, which lives on the last PP rank. It is keyed to layer
  `num_hidden_layers - 1`.
- HC sequence parallelism is rejected when any intervention is configured.
- MTP drafter layers carry no hooks.
- There are no mixing-coefficient hooks; the injection weights and gates are
  not captured.
- Without steering, patching, or capture configured, the layers run
  upstream's forward unchanged.

## Looped Models (Inkling 2 Mini)

Inkling 2 Mini runs its core layers 6-17 three times per token (a prelude,
three passes of the core, a coda: 48 layer visits). Every visit is its own
intervention site with its own steering rows, clamp directions, patch slots,
SAE slots and capture rows; the per-token index / gate buffers are shared.

**Addressing.** Wherever a layer index is accepted (per-request vectors and
clamps in dict or packed `layer_indices` form, global set, named modules,
patch entries, SAE clamp specs):

| Reference | Targets |
|---|---|
| `7` (plain index) | every pass of layer 7 (all three visits) |
| `"7@1"` | layer 7 in pass 1 only (passes are 0-based) |
| `{"layer": 7, "pass": 1}` | same, in list-shaped specs (patch entries) |
| `20`, `"20@0"` | coda layer 20 (prelude / coda layers have only pass 0) |

An all-pass entry and a pass entry for the same layer compose: vectors add,
clamp rows concatenate, SAE clamp entries concatenate (a feature at most
once per site). Non-looped models reject a pass index (400); `"7@3"` (no
such pass) and `"3@1"` (layer outside the core) are rejected too.

**Layer keys.** Ingestion rewrites references to integer *layer keys*: `L`
for a prelude / coda layer, `L + (p + 1) * 24` for core layer `L` in pass
`p` (layer 7: 31, 55, 79). They are what `/v1/steering/layers` lists, what
capture results and capture file names (`55_post_block.bin`) use, and what
SAE manifests name their sites by (an SAE is trained on one visit, so a
core layer must be named with its pass, `"7@1"`, and its weight file is the
site file of key 55). The rewrite is idempotent, so specs re-validated in
every process stay stable. `vllm.config.loop_layers.LoopLayerSpace.decode`
maps a key back to `(layer, pass)`.

**Hook semantics** (`vllm/models/inkling2/interventions.py`). Inkling2 has
no single residual stream: block attention residuals keep completed blocks
plus the running block, and every sublayer reads a softmax mix of them. The
residual hooks act on the running block state `h`:

- `pre_attn`: `h` entering the visit (at a block's first layer, the block
  just completed, which every later mix reads);
- `post_attn`: `h + attn_out` (`attn_out` alone at a block's first layer),
  `attn_out` after its short conv;
- `post_block`: `h` leaving the visit;
- `mlp_in`: the normalized MoE input, after the loop message blend in
  passes 1-2;
- `mlp_out`: the MoE output before the MLP short conv.

The three residual hooks share one space, so a captured vector can be fed
back as a steering vector at any of them. Edits are written back as deltas,
so a zero vector (or an inactive row) is an exact no-op. Each pass restarts
from the prelude's `post_block` state of layer 5: a pass-0 edit reaches
passes 1-2 only through the cross-pass messages (and through later
passes' reads of the per-pass KV / conv caches it changed for later tokens).
The gated cross-pass messages are **not** separate sites: they are fp32
mixes of the previous pass's blocks (already captured at that pass's
`post_block`), blended into `pre_attn`'s attention inputs and `mlp_in`.

**Memory and graphs.** Per-row tables are per site (48 instead of 24 on
Mini); at `hidden_size` 2304 that is ~4.6 KB per row and hook per site,
small next to the per-pass KV caches. Per-token buffers are shared across
sites. Sites are static `nn.Module`s and the hooks are the usual custom ops,
so breakable CUDA graphs and the per-pass caches are unaffected; the
unfused path is chosen once per process (when steering, patching, or
capture is configured).

**Not covered yet:** the Rust frontend forwards plain indices (all passes)
but has no `"L@p"` form (its packed `layer_indices` are `u32`); capture
requests select layers, not passes (every pass of a requested layer is
captured).

## Global Steering API

Global steering endpoints are mounted whenever the server runs (they answer
with a clear error when `--enable-steering` is not set). Mutation endpoints
should be protected with a steering API key on any shared deployment.

### Gating Mutation Endpoints Behind a Steering API Key

Mutating steering endpoints (`POST /v1/steering/set`, `POST
/v1/steering/clear`, `POST /v1/steering/modules/register`, `POST
/v1/steering/modules/unregister`) can optionally be gated behind a
dedicated steering API key, separate from the server-wide `--api-key`.
This lets operators issue a narrower credential for mutating steering
state without handing out the main server key.

Configure it with either the CLI flag or the env var:

```bash
vllm serve google/gemma-3-4b-it --steering-api-key my-steering-secret

# or
VLLM_STEERING_API_KEY=my-steering-secret vllm serve google/gemma-3-4b-it
```

The CLI flag accepts multiple values to support key rotation:

```bash
vllm serve google/gemma-3-4b-it \
  --steering-api-key primary-key --steering-api-key rotation-key
```

When configured, requests to the mutation endpoints must include an
`Authorization: Bearer <key>` header; anything else returns
`401 Unauthorized` without dispatching the mutation.  This check
is additive with the server-wide `--api-key` middleware: if both are
set, requests must satisfy both.

The Rust frontend honors the same key for its steering-module routes
(`POST /v1/steering/modules`, `DELETE /v1/steering/modules/{name}`) —
`--steering-api-key` is forwarded to the Rust process, and
`VLLM_STEERING_API_KEY` works there too.

Read-only endpoints (`GET /v1/steering`, `GET /v1/steering/layers`,
`GET /v1/steering/modules`) are **not** gated by this key.

### Set Steering

```bash
curl -X POST http://localhost:8000/v1/steering/set \
  -H "Content-Type: application/json" \
  -d '{
    "vectors": {
      "post_block": {
        "15": {"vector": [0.1, 0.2], "scale": 2.0}
      }
    },
    "prefill_vectors": {
      "pre_attn": {
        "15": [0.3, 0.4]
      }
    },
    "decode_vectors": {
      "pre_attn": {
        "15": [0.5, 0.6]
      }
    },
    "replace": false
  }'
```

Important behavior:

- `vectors` affects both prefill and decode
- `prefill_vectors` is additive during prefill only
- `decode_vectors` is additive during decode only
- `replace=true` clears all current steering before applying the new state
- changing global base or prefill steering invalidates prefix-cache reuse

Each tier in `/v1/steering/set` also accepts the binary wire shape used by
per-request steering (`SteeringHookPacked`: base64-encoded
`(num_layers, hidden_size)` blob + `layer_indices` + `dtype`/`shape`,
optional per-row `scales`). The server detects the shape per hook and
decodes via `np.frombuffer`, so a single client-side packing helper works
across global and per-request paths:

```python
import base64

import numpy as np
import requests

vec = np.asarray([0.1, 0.2, 0.3], dtype=np.float32)
stacked = np.stack([vec], axis=0)  # (num_layers, hidden_size)

packed_hook = {
    "dtype": str(stacked.dtype),
    "shape": list(stacked.shape),
    "layer_indices": [15],
    "data": base64.b64encode(stacked.tobytes()).decode("ascii"),
    "scales": [2.0],  # optional per-row scales
}

requests.post(
    "http://localhost:8000/v1/steering/set",
    json={"vectors": {"post_block": packed_hook}},
)
```

Legacy and packed shapes can be mixed across tiers in the same request —
e.g. `vectors` packed, `prefill_vectors` legacy.

### Clear Steering

```bash
curl -X POST http://localhost:8000/v1/steering/clear
```

### Inspect Steering Status

```bash
curl http://localhost:8000/v1/steering
```

The response reports active hook points and norms for base/prefill/decode
global vectors when present.

## Per-Request Steering

Per-request steering uses the same three-tier model via `SamplingParams`.

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="google/gemma-3-4b-it",
    enable_steering=True,
    max_steering_configs=4,
)

params = SamplingParams(
    max_tokens=64,
    temperature=0.0,
    steering_vectors={
        "post_block": {
            15: {"vector": [0.1, 0.2], "scale": 2.0},
        },
    },
    prefill_steering_vectors={
        "pre_attn": {
            15: [0.3, 0.4],
        },
    },
    decode_steering_vectors={
        "pre_attn": {
            15: [0.5, 0.6],
        },
    },
)

outputs = llm.generate(["Hello"], params)
```

### OpenAI-Compatible Server

Per-request steering is also available through the OpenAI-compatible server
using `extra_body`. The HTTP fields use a binary wire format: each hook
carries one base64-encoded `(num_layers, hidden_size)` blob plus a sibling
`layer_indices` list. The server decodes via `np.frombuffer` (zero-copy
view) — microseconds vs. the ~10–15 ms per request a JSON `list[float]`
payload would cost on the API-server event loop.

```python
import base64

import numpy as np
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")

vec = np.random.standard_normal(2560).astype(np.float16)
stacked = np.stack([vec], axis=0)  # (num_layers, hidden_size)

base = {
    "post_block": {
        "dtype": str(stacked.dtype),  # "float16" | "float32" | "float64"
        "shape": list(stacked.shape),
        "layer_indices": [15],
        "data": base64.b64encode(stacked.tobytes()).decode("ascii"),
        # Optional: per-row scales, matched 1:1 with layer_indices.
        # Mirrors the {"vector": [...], "scale": float} form available
        # to the in-process SamplingParams API without baking the
        # multiplier into the bytes.
        "scales": [2.0],
    }
}

response = client.chat.completions.create(
    model="google/gemma-3-4b-it",
    messages=[{"role": "user", "content": "Hello"}],
    extra_body={"steering_vectors": base},
)
```

`prefill_steering_vectors` and `decode_steering_vectors` accept the same
packed shape for phase-specific additions.

See [`examples/online_serving/openai_steering_client.py`](../../examples/online_serving/openai_steering_client.py)
for a runnable end-to-end client.

### Request Validation

Per-request vectors and clamps (and named-module tiers) are checked against
the served model before admission:

- the hook must be one the model steers (`mhc_*` stream hooks only on
  hyper-connection models; no `post_block` on DeepSeek-V4);
- each row must be as wide as **its hook** — `hidden_size` for the
  single-stream hooks, `hc_mult * hidden_size` for the multi-stream hooks
  (so a packed stream-hook blob is `(num_layers, hc_mult * hidden_size)`);
- each layer index must be below `num_hidden_layers` (for a looped model's
  `"layer@pass"` key, the layer part).

A violation is answered with HTTP 400 naming the field, hook, layer and
widths, e.g. `steering_vectors['pre_attn'][0]: vector width 100 != expected
steering row width 2560 for hook 'pre_attn'` or `steering_vectors['pre_attn']
[48]: layer index 48 out of range for num_hidden_layers=48`. See
[Steering Site Validation](steering_site_validation.md) for the seams and
types.

## Named Steering Modules

Named steering modules let you pre-register steering vector configurations
and reference them by name in requests, avoiding the need to send large
inline vector arrays with every request.

### Registering at Startup (CLI)

```bash
vllm serve google/gemma-3-4b-it \
  --enable-steering \
  --max-steering-configs 4 \
  --steering-modules creativity=/path/to/creativity.json \
                      safety=/path/to/safety.json
```

The JSON file uses the same three-tier format as the global steering API:

```json
{
  "vectors": {
    "post_block": {
      "15": [0.1, 0.2, 0.3],
      "20": {"vector": [0.4, 0.5, 0.6], "scale": 2.0}
    }
  },
  "prefill_vectors": {
    "pre_attn": {
      "15": [0.3, 0.4, 0.5]
    }
  },
  "decode_vectors": null
}
```

Any tier in the file may instead use the binary-wire `SteeringHookPacked`
shape — the loader detects the shape per hook. Useful when steering banks
are large enough that the JSON list-of-floats parse becomes the dominant
startup cost:

```json
{
  "vectors": {
    "post_block": {
      "dtype": "float32",
      "shape": [2, 2560],
      "layer_indices": [15, 20],
      "data": "<base64 of the (2, 2560) buffer>",
      "scales": [1.0, 2.0]
    }
  }
}
```

### Registering at Runtime (API)

Runtime registration is a steering *mutation*: when `--steering-api-key` /
`VLLM_STEERING_API_KEY` is configured, these requests need the
`Authorization: Bearer <key>` header.

```bash
# Register a module (legacy JSON form)
curl -X POST http://localhost:8000/v1/steering/modules/register \
  -H "Content-Type: application/json" \
  -d '{
    "name": "creativity",
    "vectors": {
      "post_block": {"15": [0.1, 0.2, 0.3]}
    }
  }'

# List modules
curl http://localhost:8000/v1/steering/modules

# Unregister a module
curl -X POST http://localhost:8000/v1/steering/modules/unregister \
  -H "Content-Type: application/json" \
  -d '{"name": "creativity"}'
```

`/v1/steering/modules/register` accepts the same binary-wire shape as
`/v1/steering/set` and the per-request paths. The example below
registers a module whose `vectors` tier is packed; the registry
normalizes back to the legacy shape before storing so worker broadcast
and per-request resolution stay unchanged:

```python
import base64

import numpy as np
import requests

vec = np.asarray([0.1, 0.2, 0.3], dtype=np.float32)
stacked = np.stack([vec], axis=0)

requests.post(
    "http://localhost:8000/v1/steering/modules/register",
    json={
        "name": "creativity",
        "vectors": {
            "post_block": {
                "dtype": str(stacked.dtype),
                "shape": list(stacked.shape),
                "layer_indices": [15],
                "data": base64.b64encode(stacked.tobytes()).decode("ascii"),
            }
        },
    },
)
```

### Using Named Modules in Requests

Reference a named module via `steering_name` in the OpenAI-compatible API:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")

response = client.chat.completions.create(
    model="google/gemma-3-4b-it",
    messages=[{"role": "user", "content": "Write a poem"}],
    extra_body={
        "steering_name": "creativity",
    },
)
```

### Composing Named and Inline Vectors

Named modules and inline vectors compose additively. When both are
provided, the named module's vectors are merged with inline vectors
per-tier before being processed:

```python
import base64

import numpy as np

extra = np.asarray([[0.05, 0.1, 0.15]], dtype=np.float32)  # (num_layers, hidden_size)

response = client.chat.completions.create(
    model="google/gemma-3-4b-it",
    messages=[{"role": "user", "content": "Write a poem"}],
    extra_body={
        "steering_name": "creativity",
        "steering_vectors": {
            "post_block": {
                "dtype": str(extra.dtype),
                "shape": list(extra.shape),
                "layer_indices": [15],
                "data": base64.b64encode(extra.tobytes()).decode("ascii"),
            },
        },
    },
)
```

Over HTTP, per-request `steering_vectors` (and the prefill/decode tiers)
take only the packed shape shown above; the `{layer: [floats]}` form is
for named-module registration, `/v1/steering/set` and in-process
`SamplingParams`.

In this example, the effective base vectors are `creativity.vectors + inline steering_vectors` (additive per hook/layer).

## Neuron Clamps

A request can also override individual MLP neurons: coordinates of the
SiLU-gated MLP activation `silu(gate) * up` that feeds `down_proj`, at
chosen decoder layers. This gives exact zero and mean ablations, and
composes with steering vectors in the same request.

Each entry in `neuron_clamps` is:

| Field    | Type                                  | Meaning |
|----------|---------------------------------------|---------|
| `layer`  | int                                   | decoder layer index |
| `neuron` | int                                   | global MLP intermediate index (`< intermediate_size`) |
| `mode`   | `"set"` \| `"add"` \| `"scale"`       | replace with `value`, add `value`, or multiply by `value` |
| `value`  | finite float                          | the clamp operand |
| `phase`  | `"both"` (default) \| `"prefill"` \| `"decode"` | when the clamp applies |

Zero ablation is `{"mode": "set", "value": 0}`; mean ablation is
`{"mode": "set", "value": <mean>}`.

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-8b",
    "messages": [{"role": "user", "content": "Who created the universe?"}],
    "max_tokens": 64,
    "neuron_clamps": [
      {"layer": 9,  "neuron": 3757, "mode": "set", "value": 0.0},
      {"layer": 8,  "neuron": 1931, "mode": "set", "value": 0.0, "phase": "decode"},
      {"layer": 18, "neuron": 7807, "mode": "scale", "value": 0.5}
    ]
  }'
```

With the Python client, pass the field through `extra_body`. Offline:
`SamplingParams(neuron_clamps=[{"layer": 9, "neuron": 3757, "mode": "set",
"value": 0.0}])`.

Semantics:

- Clamps are part of the request's per-phase steering config. They are
  folded into the prefill/decode steering hash, so vectors + clamps (or
  clamps alone) take **one** steering-table row per phase and count once
  against `--max-steering-configs`.
- Prefill clamps (`both` or `prefill`) change the prompt KV and are part of
  the prefix-cache key; decode-only clamps leave prompt KV shareable.
- `set` writes the value exactly; `add`/`scale` are computed in fp32 and
  rounded once to the model dtype.
- Under tensor parallelism the global neuron index is mapped to the rank
  that owns it (`down_proj` is row-parallel); other ranks do nothing.

Validation (HTTP 400 on failure): malformed entries, two clamps on the same
`(layer, neuron)` with overlapping phases, `layer >= num_hidden_layers`,
`neuron >= intermediate_size`, more than `--max-neuron-clamps-per-layer`
clamps (default 16) on one layer in one phase, steering not enabled, or a
model whose MLP is not wired.

Supported models: `Qwen3ForCausalLM` (the `Qwen3MLP` forward).
`Qwen2ForCausalLM` now runs on the Transformers backend and is rejected. `--max-neuron-clamps-per-layer 0` disables clamps and
removes the op from the forward. Requests with decode clamps reject dynamic
per-request overrides (dynamic-override rows carry vectors only). See
[Neuron Clamp Design](../design/neuron_clamp.md).

## Runtime Semantics

The main operational rules are:

- Prefill and decode use separate effective steering configs
- Per-request admission is phase-aware
- A request may prefill under one hash and later decode under another
- Prefix-cache keys include prefill steering, not decode-only steering
- Streaming continuation folds prior outputs back into the prompt, so
  prompt/decode boundaries can move between turns
- Deferred steering registrations use a two-queue priority model:
  prefill→decode transitions are retried before new-request deferrals,
  ensuring in-flight requests get table rows first

These rules matter for cache correctness and batch admission. See
[Steering Runtime Design](../design/steering_runtime.md) for details.

## Prefix Caching

Steering interacts with automatic prefix caching as follows:

- Different prefill steering must produce different cache keys
- Decode-only steering must not fork prompt KV cache entries
- Global base/prefill changes require cache invalidation
- Streaming continuation must rebuild any block-hash chain whose
  prompt/decode phase boundaries changed. Only a session that carries
  steering or patch keys has such a chain; any other session keeps the
  hashes of its resident blocks, as upstream does

If you use steering with APC, those semantics are required for correctness,
not just performance. See also [Automatic Prefix Caching](automatic_prefix_caching.md).

## Continuous Batching, `torch.compile`, and CUDA Graphs

Steering is designed to work under continuous batching:

- different requests in one batch can use different steering configs
- prefill and decode can coexist in the same batch
- transition from prefill to decode is tracked per request

Steering is also compatible with compiled and graphed execution:

- steering uses persistent GPU buffers updated between steps
- CUDA graph replay reads the current steering table contents
- steering does not require graph partitioning to remain correct

In practice this means steering changes are visible across CUDA graph replays
as long as the model has been wired correctly.

## Operational Limits

- See [Supported Scope](#supported-scope) for the list of wired decoder
  architectures
- Mutating HTTP endpoints (`/v1/steering/set`, `/v1/steering/clear`,
  `/v1/steering/modules/register`, `/v1/steering/modules/unregister`) can
  be gated behind `--steering-api-key` / `VLLM_STEERING_API_KEY`; protect
  them on any shared deployment
- Per-request steering requires `--enable-steering`
- Distinct steering configs in flight are capped by `--max-steering-configs`
- Neuron clamps per layer per phase are capped by
  `--max-neuron-clamps-per-layer` (default 16, `0` disables clamps)

## Distributed Execution

Steering is compatible with tensor and pipeline parallelism.

| Configuration        | Supported | Notes                                                   |
| -------------------- | --------- | ------------------------------------------------------- |
| `TP=1, PP=1`         | yes       | baseline                                                |
| `TP>1, PP=1`         | yes       | vectors replicated on every TP rank                     |
| `TP=1, PP>1`         | yes       | vectors sharded by layer ownership                      |
| `TP>1, PP>1`         | yes       | both behaviors compose                                  |
| Expert parallelism   | untested  |                                                         |
| Speculative decoding | partial   | target model only; draft-model support is separate      |

Global-vector API calls (`/v1/steering/set`, `/v1/steering/clear`) fan out
to every worker with identical arguments via `collective_rpc`. Each worker
stores vectors only for layers it physically owns but allocates table rows
independently for every config it sees — that keeps row IDs in lock-step
across ranks without any cross-rank coordination in the hot path. See
[Distributed Execution](../design/steering_runtime.md#distributed-execution)
in the design doc for the full contract.

### Debug endpoint: `GET /v1/steering/layers`

Returns per-layer hook-point availability aggregated across TP × PP ranks:

```bash
curl http://localhost:8000/v1/steering/layers
# {"layers": {"0": {"hook_points": ["post_block"]}, "1": {"hook_points": ["post_block", "pre_attn"]}, ...}}
```

Useful to confirm which layers of the loaded model are steerable before
sending a `/v1/steering/set` request.

### TP-rank divergence

TP ranks within the same PP stage must own identical layer sets. If they
do not, `/v1/steering/set` returns HTTP 500 labelled "Server-side
invariant violation" naming the diverging ranks. This indicates a
model-loading asymmetry (e.g., different weights loaded on different
ranks) and not a user error.

## Intervention Tier Template

Steering is one of several residual-stream intervention tiers (activation
patching is another; clamping follows the same shape). The payload-agnostic
scaffolding a new tier reuses instead of hand-copying:

- `vllm/model_executor/layers/intervention_common.py` — `hook_attrs` /
  `derived_attrs` for the per-hook buffer attribute-name dicts (the values
  are a runtime contract read by `getattr`-by-string), and `BufferKnob` for
  config-first buffer sizing with a TEST-ONLY process-global fallback.
- `vllm/model_executor/layers/intervention_kernel_common.py` — the kernel
  warmup harness (`normalize_warmup_sizes` + `run_kernel_warmup` with
  Triton-version-tolerant compiled-variant accounting); a tier's warmup
  keeps only buffer allocation and a per-size `drive(n)` closure.
- `vllm/v1/worker/phase_tiers.py` — `PhaseTiers`, the generic
  base/prefill/decode container behind `SteeringManager`'s global tiers.
- `vllm/v1/worker/steering_action_queue.py` —
  `validate_vector_entries(vectors, steerable_layers, style)`, the single
  vector-spec check core; callers supply a `VectorValidationStyle` (message
  templates + unknown-layer skip/reject strictness).
- `vllm/model_executor/layers/steering_table_layout.py` — `TableLayout` and
  the reserved-row constants, the single definition of the steering row
  space (row 0 sentinel, rows 1/2 global prefill/decode effective, then the
  static and dynamic pools). Every buffer family that rides the steering
  rows (scales, row monitors, clamp dirs/bounds/strength) must be congruent
  with it — kernels gather through the shared `steering_index`, so a size
  mismatch fails as silent garbage, not an error.

The ops, kernels, and `register_*_buffers` bodies stay per-tier — payload
semantics (add vs. lerp vs. bound) differ by design.

## References

- [Steering Runtime Design](../design/steering_runtime.md)
- [Dynamic Steering](../design/dynamic_steering.md) — activation-conditioned
  steering, the in-graph monitor, and declarative per-request gates
- [Activation Patching](activation_patching.md)
- [Capture Consumers](capture_consumers.md) — the tap side of the same hooks
- [Steering + Capture on the V2 Model Runner](../design/v2_runner_steering_capture.md)
- [Neuron Clamp Design](../design/neuron_clamp.md)
- [Automatic Prefix Caching](automatic_prefix_caching.md)
- [OpenAI-Compatible Server](../serving/openai_compatible_server.md)
