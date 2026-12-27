# Steering Runtime Design

This document describes the runtime design of activation steering in vLLM.
It is intended for contributors working on scheduler, worker, model wiring,
prefix caching, or graph execution.

For user-facing setup and examples, see [Activation Steering](../features/steering.md).

## Design Goals

The runtime has to satisfy all of the following at once:

- support global and per-request steering
- distinguish prefill and decode behavior
- preserve prefix-cache correctness
- work under continuous batching
- work with `torch.compile` and CUDA graph replay
- avoid per-step graph recompilation or graph invalidation

That combination is what makes steering more subtle than a simple residual add.

## Core Model

Steering is represented as effective phase-specific configs:

```text
effective_prefill = base + prefill_specific
effective_decode  = base + decode_specific
```

This exists independently for:

- global steering state
- per-request steering state

At runtime, the effective per-token steering seen by the model is:

```text
prefill token -> global_prefill_effective + request_prefill_effective
decode token  -> global_decode_effective  + request_decode_effective
```

A phase-effective config may also carry per-request MLP neuron clamps,
which are folded into the same phase hash and table row; see
[Neuron Clamp Design](neuron_clamp.md).

## Main Components

### `SamplingParams`

`SamplingParams` owns the user-facing fields:

- `steering_vectors`
- `prefill_steering_vectors`
- `decode_steering_vectors`

It resolves them into phase-specific effective vectors and hashes.

### `Request`

Each request carries:

- `prefill_steering_config_hash`
- `decode_steering_config_hash`

These are phase-specific identities used by:

- scheduler admission
- worker registration
- prefix-cache key generation for prefill

### `Scheduler`

The scheduler admits requests subject to steering-capacity limits and must
reason about phase transitions:

- prefill requests consume prefill steering capacity
- decode requests consume decode steering capacity
- requests near the prefill/decode boundary may require transition-aware
  reservation so decode admission does not fail mid-step

### `SteeringManager`

The worker-side `SteeringManager` owns:

- per-request config registration
- refcounting
- table row assignment
- global vector caches
- population of per-layer steering tables

Rows are phase-aware. A config hash is not enough on its own; the manager
must also know whether that hash is registered as prefill or decode.

### Model Runner

The model runner assembles:

- request-to-row mappings
- token-to-row steering index buffers
- per-layer steering tables

It assumes the scheduler has already reserved a row for any per-request
steering hash that flows through. If the worker ever sees a hash it has not
registered, that is a scheduler accounting bug and the worker raises rather
than silently substituting global rows.

## Table and Index Layout

Each steerable layer owns a steering table per hook point. Conceptually:

| Row | Meaning |
| --- | --- |
| 0 | no steering (sentinel, always zeros) |
| 1 | global effective prefill |
| 2 | global effective decode |
| `3 .. 3+C-1` | scheduler-admitted per-request config pool (`max_steering_configs`) |
| `3+C .. 3+C+D-1` | dynamic-override pool (`max_dynamic_steering_configs`, runtime-allocated) |

This row space is defined once, in
`vllm/model_executor/layers/steering_table_layout.py` (`TableLayout`), and
every buffer family that rides it — vector tables, per-row scales, row-monitor
tables, clamp dirs/bounds/strength — must be sized congruently: kernels gather
through the shared `steering_index`, so a mismatch fails as silent garbage
rather than an error.

All layers share the same token-to-row index for a step. Different hook
points reuse the same row mapping but look up different per-hook tables.

That is why steering supports multiple hook points without multiplying the
per-token bookkeeping cost.

### Per-hook table width

A hook point's table is `(NUM_RESERVED_ROWS + max_configs, width)`. Standard
decoder layers register exactly the `STANDARD_STEERING_HOOKS` (`pre_attn`,
`post_attn`, `post_block`, `mlp_in`, `mlp_out`), all `width = hidden_size`.
mHC models (DeepSeek-V4) instead pass an explicit `hook_widths` map to
`register_steering_buffers`, registering single-stream sublayer hooks at
`hidden_size` and multi-stream residual hooks at `hc_mult * hidden_size`
on the same layer.

`hook_widths` governs *every* buffer family at a hook, not just the vector
table: the dynamic-tier vector, the global and per-row monitor probes, the
patch table/alpha, and the clamp dirs are all registered at the hook's own
width, so an mHC stream hook supports the full intervention stack in the
`hc_mult * hidden` stream space. Note the memory consequence — clamp dirs
are `(rows, K, width)` per hook per layer, so the multi-stream hooks cost
`hc_mult x` a single-stream hook.

The apply path stays uniform: `apply_layer_steering_streams` flattens a
`(tokens, hc_mult, hidden)` residual to 2-D, runs the same
capture → patch → steer → sae → clamp pipeline as `apply_layer_steering`
(every op's hidden dim is a runtime arg), and reshapes back. The per-token
row index, the row layout, and the `any_active` short-circuit are all
width-agnostic. `SteeringManager`'s table population groups active tables
by `(width, dtype)` so each width is stacked and cast in one launch — a
single group in the non-mHC case. Kernel warmup likewise iterates the
distinct registered widths.

Because a multi-stream row is just the per-stream vectors concatenated,
the wire format (`(num_layers, width)` packed blob; `SamplingParams`
list-of-floats) needs no change: the row is simply `hc_mult * hidden` long.
`mhc_streams_final` is model-level — it is registered only on the last
decoder layer and keyed to that layer's index.

## Directional Clamps

Clamping is a third intervention methodology (alongside additive steering
and patch/replace) that constrains the hidden state's scalar projection
along up to K unit directions per steering row:

```text
p     = h · v̂                       # fp32 accumulate
delta = strength · (clip(p, lo, hi) − p)
h'    = h + delta · v̂               # orthogonal complement untouched
```

`lo == hi` pins a feature, `lo == hi == 0` is directional ablation,
one-sided bounds suppress only over/under-expression. It is the first
*state-dependent* intervention: the delta depends on `h` itself, so a
token already in bounds is untouched.

Runtime design decisions:

- **Clamps ride the steering row machinery.** They are part of a request's
  steering config identity: folded into the prefill/decode config hashes
  (behind a domain separator; vector-only hashes are bit-for-bit
  unchanged), so scheduler admission, row allocation, refcounting, and
  prefix-cache keys all work unchanged. A clamp-only request has a nonzero
  hash and registers a (possibly vector-empty) manager row.
- **Per-layer per-hook buffers**, row-congruent with the steering tables
  and gathered via the shared `steering_index`:
  `steering_clamp_dirs_{hook}` `(rows, K, hidden)` in model dtype (row 0 is
  the all-zero no-op sentinel), `steering_clamp_bounds_{hook}`
  `(rows, K, 2)` fp32 (default `[-inf, +inf]`),
  `steering_clamp_strength_{hook}` `(rows, K)` fp32, plus a per-hook
  `any_active` flag. `K = steering_config.max_clamp_directions` (part of
  `compute_hash`; 0 disables clamping and no buffers attach).
- **Row composition is concatenation, not addition** — clamps are
  independent constraints. Row 1 = concat(global base, global prefill);
  row 2 = concat(global base, global decode); config rows =
  concat(global base, global phase, per-request), capped at K with a loud
  error naming the site; dynamic-override rows =
  concat(global base, global decode, that override's own clamps) — a live
  override can carry per-override bounds so a closed-loop controller
  tightens/loosens them mid-decode without free-list churn. The K-cap
  error names the offending `(hook, layer)` site and the row owner
  (`dynamic id=…` for override rows). A re-emit that changes only the
  override's vectors keeps its clamps (`clamps=None`); an empty spec
  (`clamps={}`) clears them.
- **Two custom ops**, `apply_clamp` and `apply_clamp_block`
  (non-mutating, fresh output — cudagraph-safe; Triton on CUDA, eager
  reference on CPU). The `post_block` variant reconstructs the true block
  output `residual + hidden` and folds the correction into `residual`,
  because clamping (like replace) does not commute through the deferred
  MLP add.
- **Emission order** at every hook: capture → patch → steer (add) →
  **clamp last**, so the additive term cannot push the projection back
  out of bounds. Emission is a `hasattr` static branch — servers without
  clamping trace no clamp ops.
- **Directions are unit-normalized at ingestion**
  (`SamplingParams.__post_init__`, which msgspec runs on decode, so one
  seam covers the Python HTTP, offline LLM, and Rust msgpack paths).
  Bounds live in unit-projection space.
- Named modules may carry a clamps tier (concatenated before inline
  entries at worker resolution; the module-level scale does NOT apply to
  clamps). Global clamps ride `/v1/steering/set` (`clamps` /
  `prefill_clamps` / `decode_clamps`) and share its prefix-cache reset.
- **Canonical clamp type + accepted input shapes.** Post-ingestion every
  clamp tier is one canonical msgspec Struct, `SteeringClamps`
  (`{hook: ClampHookTable}`; each table = raw float64 LE rows as `bytes` +
  `layer_indices`/`lo`/`hi`/`strength` lists, true `±inf` bounds). Clients
  may submit either the JSON entry-list shape or the legacy base64-packed
  shape (`ClampHookPacked`: `{dtype, shape:[n,hidden], layer_indices:[n],
  data:<base64>, bounds:[[lo,hi]×n], strengths:[n]}`, `null` = `±inf`);
  `SteeringClamps.from_obj` is the single decoder at every boundary
  (SamplingParams `__post_init__`, global set, module register, dynamic
  overrides, worker RPC receivers) and fully validates rows at ingestion.
  The canonical Struct itself rides the APIServer→EngineCore hop (msgpack
  map, row data as native `bin` — no base64, no repack), so the strict
  engine-side decoder accepts exactly what the API server sends;
  `forbid_unknown_fields` makes any legacy verbatim dict fail decode
  loudly rather than silently dropping clamps. collective_rpc's type-less
  decode flattens the Struct to its plain wire map (bytes preserved);
  receivers revive via `from_obj`. The gRPC path (`ClampHookPacked`
  proto) still converts to the packed-JSON input shape in
  `grpc/convert.rs`. **Hash invariant:** rows are stored as submitted and
  unit-normalized (float64) only at the consumption boundaries (config
  hash, worker materialization), so packed and JSON submissions of the
  same logical config produce bit-identical prefill/decode hashes.
- **Materialized (`enable_cross_layer_monitor = true`)** — the standalone
  mutating `steering_monitor` op writes the per-token gate into the shared
  `steering_row_gate` buffer at the probe layer L, and every layer ≥ L reads
  it ("detect at L, clamp at layers ≥ L"). The runner stamps each hook's
  clamp `gate_active` flag `True` once at steering init, so clamps at those
  layers honor the same materialized gate the additive term honors. This is
  the only mode in which anything can modulate clamps — and the writer is
  the **global** monitor (installed untargeted, with `gate_rows`); the
  mutating op has no per-row form.
- **Fused (default)** — the gate is recomputed inside the `apply_steering`
  kernel and folded into the additive row term in registers, never written
  to the shared buffer. Clamps are a separate op and cannot see it, so
  `gate_active` stays `False` and clamps run ungated. The fused probe
  machinery is deliberately NOT duplicated into the clamp kernel.

**Per-request clamp gates are rejected outright** (`ClampApply` in
`vllm/v1/steering_schema.py` is a forward-compat wire member only). The
per-row (per-request) monitor is itself fused — non-mutating, same-hook,
gating the additive row term in registers — so a per-request probe can
never materialize gate values into `steering_row_gate` for the clamp op to
read. Accepting a per-request clamp gate would therefore either silently do
nothing (no global monitor installed) or silently follow the global
monitor's probe instead of the declared one. `_validate_gate_semantics`
rejects it unconditionally at the frontend (HTTP 400, both engine modes;
`validate_clamp_gate_support` carries the mode-tailored messages), and the
declarative consumer skip-and-warns once as the backstop for non-frontend
producers. When a materializing per-row monitor lands, acceptance can be
enabled in `validate_clamp_gate_support` without a wire change.

Because `row_gate` is per-**token**, the materialized global gate modulates
each token's row — per-request rows 3+ and, for tokens mapped to the global
rows 1/2, those too — uniformly under one global probe condition.
Declarative gate specs do not participate in `hash_steering_config` (they
ride `RequestMetadata`, not the config-row identity), and monitor state is
runtime state outside any config hash, so gated clamps do not change the
clamp hash segment — identical to how gated additive steering behaves.

## Phase Semantics

The critical invariant is:

- prefill semantics are tied to prompt-token KV creation
- decode semantics are tied to generated-token continuation

This affects both admission and APC.

Phase detection cannot rely on trivial heuristics like "one token means
decode". It has to use the actual request state, because chunked prefill,
full cache hits, and resumed streaming requests all complicate that boundary.

## Prefix Cache Semantics

Prefix caching must separate requests whose prompt KV differs.

That means:

- prefill steering is part of the cache identity
- decode-only steering is not part of prompt KV identity
- global base/prefill steering changes invalidate cache reuse

The cache key integration happens through extra block-hash components attached
to prefill hashing.

### Why Streaming Continuation Is Tricky

In resumable streaming, prior output tokens can be folded back into the prompt
for the next turn. That means a block that was previously decode-only can
become a prompt block in the continued request.

When that happens, the request must refresh all APC-related state:

- phase-specific steering hashes
- block-hash override fields used by cache hashing
- any block-hash chain whose old phase interpretation is now stale
- prefix-cache read policy derived from current sampling params

If those are not refreshed together, cache hits and misses become incorrect.

The chain rebuild applies only to a session whose block keys carry steering or
patch components, before or after the update
(`Request.has_intervention_block_hash_keys`). A session with neither keeps
upstream's incremental update: the hashes of its kept blocks are left alone.
Under lookahead hashing (MTP and EAGLE drafters) such a hash can be keyed by
the sampled token the continuation discards, and upstream re-keys it only when
the KV is recomputed.

## Strict Capacity Contract

Capacity bookkeeping is owned by the scheduler. Before a request that uses
per-request steering can be dispatched, the scheduler must reserve a row for
its phase-specific hash in the running set; if no row is available, the
request stays in the waiting queue.

The worker enforces the contract loudly:

- `SteeringManager.register_config` raises `RuntimeError` when called past
  `max_steering_configs`. The scheduler should never let this fire — when it
  does, that is a scheduler bug and the exception propagates up through the
  runner.
- `SteeringManager.get_row_for_config` raises `RuntimeError` for unregistered
  nonzero hashes for the same reason. There is no silent fallback to row 1/2
  ("global"); a worker miss can no longer mask itself as the request running
  with global-only steering.

The runner has no pending-registration retry loop and no pending-globals
queue. State is initialised eagerly during `load_model`, so by the time the
HTTP API or the scheduler can talk to the runner the manager already exists,
and `set_steering_vectors` writes straight through.

This is the place where scheduler capacity logic and worker state are most
tightly coupled. The scheduler tracks `scheduled_steering_configs` for both
the running set (including transition reservations for requests about to
finish prefill) and the waiting admission check; reaching the worker without
that reservation now crashes loudly rather than degrading silently.

## Continuous Batching

Steering has to work with mixed batches containing:

- unsteered requests
- globally steered requests
- distinct per-request steered requests
- prefill and decode tokens in the same step

The key runtime requirement is that every token in the flattened batch maps
to the correct steering row for its request and phase.

That is why the system uses request-aware row assignment plus a per-step token
index buffer rather than trying to mutate model weights directly.

## `torch.compile` and CUDA Graphs

Steering correctness under compiled execution depends on one core rule:

- graph replay must read live steering buffers, not constants specialized at trace time

The current design achieves that by using persistent GPU buffers and an opaque
custom steering op. Steering data is updated in-place between steps, and graph
replay observes the updated buffer contents.

Important consequences:

- steering changes do not require recompiling the model
- graph replay can serve requests with different steering configs across steps
- correctness depends on buffer updates and row/index population happening
  before the forward pass

## Extending Steering to New Models

To add steering to another model family, contributors need to wire:

- layer indices
- per-hook steering tables
- the shared steering index
- `apply_steering` calls at the intended residual-stream hook points

The standard wiring uses `apply_layer_steering(self, residual, hook_point)`
at the three single-stream hooks (see `deepseek_v2.py` for a MoE reference).

For a multi-stream (mHC) residual, pass an explicit `hook_widths` map to
`register_steering_buffers` (single-stream hooks at `hidden_size`,
multi-stream hooks at `hc_mult * hidden_size`) and apply with
`apply_layer_steering_streams(self, streams, hook_point)`, which handles the
flatten/reshape. `deepseek_v4` is the reference; its registration and
per-sublayer routing live once in
`vllm/models/deepseek_v4/common/interventions.py` (shared by the nvidia and
amd decoder layers), which routes the steerable tensors through these
helpers while the fp32 mixing coefficients remain capture-only.

When a hook's tensor is a *derived view* of the carried state rather than a
tensor the model holds, capture through a custom op that forms the view
inside the op, anchored on a live input, and edit through
`apply_layer_interventions` (the capture-free half of
`apply_layer_steering`). Then fold `edited - view` back into the state.
`qwen4_exp` is the reference (`vllm/models/qwen4_exp/common/interventions.py`).
Its hidden-width residual hooks are the mean over hyper-connection streams,
and its `post_block` is a combine the next layer would otherwise fuse. A view
formed outside the op is dead in a compiled graph whenever nothing edits it,
and the capture would be eliminated.

The extension work is model-specific, but the runtime invariants above do not
change.

## Scope Boundaries

This document describes the runner-agnostic steering runtime. What lives
elsewhere:

- The control plane is shared by both GPU model runners
  (`SteeringModelRunnerMixin`); each runner supplies only thin batch-state
  accessors. See
  [Steering + Capture on the V2 Model Runner](v2_runner_steering_capture.md)
  for the v2 specifics and its validation matrix.
- Activation-conditioned (dynamic) steering — the runtime tiers that mutate
  steering state between steps, the dynamic-override row pool, and the
  in-graph monitor — is specified separately in
  [Dynamic Steering](dynamic_steering.md).
- see [Activation Steering](../features/steering.md#supported-scope) for the
  current list of wired decoder architectures

## Distributed Execution

Steering runs on every tensor-parallel (TP) and pipeline-parallel (PP) rank
and relies on a *determinism contract* rather than cross-rank collectives in
the hot path.

### Determinism contract

> Steering state is shared-nothing with deterministic replay. Every worker
> executes identical `set_steering_vectors` / `clear_steering_vectors` calls
> (via `collective_rpc`) and sees an identical `SchedulerOutput` stream, so
> every worker's `SteeringManager` derives identical `config_to_row`
> assignments, identical `free_rows` state, and an identical
> `steering_index` tensor each step — even though each worker stores
> vectors only for layers it physically owns. No cross-rank collectives
> are needed in the hot path.

### What each rank stores vs. doesn't

Per rank:

- **Full** `config_to_row`, `free_rows`, `pending` queues on the local
  `SteeringManager`. Row allocation is fully rank-local and runs for every
  config on every rank, even configs whose layers are all owned by other
  PP stages. Row ids flow through `steering_index` into the
  `apply_steering` gather on every rank, so they *must* match across ranks.
- **Only locally-owned tensors** in `global_base_vectors`,
  `global_prefill_vectors`, `global_decode_vectors`, and per-config tensor
  dicts (PR 1 filters these by `locally_owned_layers`).
- A `steering_index` tensor shared across all layers on this worker.

What does *not* happen at the worker layer:

- NCCL all-reduce / broadcast of steering tables.
- Any inter-rank coordination of row ids.
- Any inter-rank coordination of `SchedulerOutput`.

### Collective operations

- `POST /v1/steering/set`, `POST /v1/steering/clear`: one
  `collective_rpc` per endpoint call (two for set — validate then apply).
  All ranks receive identical kwargs.
- `GET /v1/steering`, `GET /v1/steering/layers`: one read-only
  `collective_rpc` each; router aggregates.
- Per-forward-step: none.

### Row-allocation invariants

Because every rank processes the same sequence of `register_config` calls
(driven by the shared `SchedulerOutput`), their `SteeringManager` state
stays in lock-step:

- `config_to_row` is identical on every rank.
- `free_rows` is identical on every rank.
- `steering_index` is identical on every rank.

This holds even for configs whose layers are not locally owned: row
allocation is independent of whether tensors actually materialize on this
rank.

### Failure modes and debugging

- **TP divergence** (TP ranks within the same PP stage reporting different
  valid layer sets from `set_steering_vectors` validate) is a *server-side
  invariant violation*, not user error. The router returns HTTP 500 with a
  message naming the diverging ranks. Typical root cause: model-loading
  asymmetry (one rank loaded different weights).
- **PP disjointness** is expected. PP ranks report disjoint layer sets;
  the router unions them.
- Deep-merge of `GET /v1/steering` payloads asserts per-triple equality.
  If two workers report the same `(layer, hook, norm_key)` with different
  values, the merge raises and the router returns HTTP 500.
- Debug endpoints:
    - `GET /v1/steering/layers` — per-layer hook-point availability
    aggregated across ranks. Useful to confirm which layers are
    steerable on the current model shape.
    - `GET /v1/steering` — per-layer active norms aggregated across
    ranks.

## Named Steering Modules (runtime)

Named steering modules are pre-registered vector configurations that requests
reference by name instead of sending vectors inline. The runtime shape is:

- The registry lives on FastAPI app state
  (`app.state.steering_module_registry`), populated either at startup via
  `--steering-modules` or at runtime via
  `POST /v1/steering/modules/register`. The registry implementation is in
  `vllm/entrypoints/openai/steering/registry.py`.
- Resolution happens in the OpenAI serving handlers
  (`chat_completion/serving.py`, `completion/serving.py`) when a request
  specifies `steering_name` in `extra_body`. The resolver looks up the named
  module, merges it with any inline `steering_vectors` fields via
  `merge_steering_specs`, and writes the merged spec back onto
  `SamplingParams` before the request enters the scheduler.
- The scheduler and worker do not distinguish named from inline vectors once
  the spec is on `SamplingParams` — the rest of the runtime sees only the
  final resolved vectors.
