# Interpretability Site Allowlist (`--interp-site`)

Restricts every intervention family to the `(layer, hook)` sites a deployment
declares, so the sites it never uses cost no VRAM and no forward-pass work.

By default each family registers at every hook of every decoder layer:
steering tables, patch tables and clamp buffers attach to all five standard
hooks, and once any capture consumer is installed (`--enable-patching` and the
default-on declarative gates both imply one) the capture op is emitted at each
of them. Every registered hook also returns a fresh copy of the hidden states
per forward. On Qwen3-8B with steering (8 + 48 rows), patching, a declarative
probe site and three graph-safe capture keys, that cost 1.80 GiB of KV cache
on a 24 GB card (21,504 → 8,704 tokens): ~0.7 GiB of persistent buffers,
~1.0 GiB of extra activation peak in the profiling forward, and ~0.36 GiB of
CUDA-graph pool.

## Scope

- Engine option `interp_sites` (`--interp-site LAYER:HOOK`, repeatable;
  `LLM(interp_sites=[...])`). `LAYER` is an index, an inclusive range `A-B`
  or `all`; `HOOK` is any capture hook name or `all`.
- Model build: steering tables, dynamic-tier vectors, monitor probes, patch
  tables and clamp buffers attach only at allowed hooks. A layer with no
  allowed hook gets no buffers at all (no `steering_index` either), so every
  hook on it compiles to the stock forward.
- Capture: `capture_residual` / `capture_residual_add` (and Qwen4Exp's
  HC-view capture) are emitted only at allowed keys.
- Request admission: steering vectors and clamps (via `SteeringSiteGeometry`),
  patch entries (input processor) and capture specs (`CaptureManager`)
  naming a site outside the allowlist are rejected with a typed error
  instead of being skipped silently by the workers.
- Startup: declarative probe sites, graph-safe capture keys and SAE module /
  spare-slot sites must lie inside the allowlist.
- Compile cache: the allowlist is a `VllmConfig.compute_hash` factor.

## Non-scope

- Neuron clamps (`--max-neuron-clamps-per-layer`): MLP-level buffers, not
  hook sites; unaffected.
- SAE module buffers: already registered only at their declared sites; the
  allowlist only has to contain those sites (checked at startup).
- Looped models: sites are physical layer indices (`layer_idx`); a
  `"layer@pass"` key is checked by its layer part.
- No change when `interp_sites` is unset: every site stays available.

## Data and control flow

1. **Parse** — `EngineArgs.create_engine_config` expands the shorthands with
   `parse_interp_sites(shorthands, hf_text_config.num_hidden_layers)` into a
   frozen `InterpSites` and passes it to `VllmConfig(interp_sites=...)`.
   Malformed shorthands raise `InterpSitesError` (a `ValueError`).
2. **Declarative default** — `VllmConfig._maybe_enable_declarative_steering`
   normally lets the consumer default its probe site to `0:post_block`. With
   an allowlist and no `--declarative-probe-sites`, it passes the lowest
   allowed `post_block` site (else the lowest allowed site) instead, so the
   consumer's per-request global capture is servable.
3. **Validate** — `VllmConfig._validate_interp_sites` (after the implied
   consumers are added) rejects declared probe sites, graph-safe keys and
   SAE sites outside the allowlist.
4. **Build** — every decoder calls `register_steering_buffers`; it reads the
   allowlist from the current config (`_current_interp_sites`) and
   intersects the layer's hook widths (default or model-supplied) with
   `InterpSites.hooks_at(module.layer_idx)`. Empty ⇒ return before any
   family registers. The apply path's existing `hasattr` checks then emit
   no op at the excluded hooks.
5. **Capture install** — the runner passes `interp_sites` to both the full
   and the slim `CaptureManager`; `set_active_capture_manager` copies
   `mgr.interp_site_keys` into the module global `_CAPTURE_SITE_KEYS`.
   `maybe_capture_residual(_add)` check it with `capture_site_allowed`, a
   frozenset membership test that `torch.compile` folds per hook site.
6. **Admission** — `InputProcessor.steering_site_geometry` and the API
   server's module registry resolve `SteeringSiteGeometry` with the
   allowlist; `layer_of` raises `SteeringSiteValidationError` (HTTP 400)
   for a disallowed `(layer, hook)`. `InputProcessor._validate_patch_sites`
   does the same for `SamplingParams.patch` entries.
   `CaptureManager.register_request` raises `ValueError` for a merged
   (global or client) capture spec outside the allowlist. Global steering
   (`/v1/steering/set`) needs no new check: the workers already reject a
   hook a layer does not register ("Hook point … not active on layer …").

## Files

| File | Role |
|---|---|
| `vllm/config/interp_sites.py` | `InterpSites` (frozen key set: `allows`, `hooks_at`, `missing`, `shorthands`, `compute_hash`), `parse_interp_sites`, `InterpSitesError` |
| `vllm/config/vllm.py` | `VllmConfig.interp_sites` field and hash factor; `_validate_interp_sites`; declarative default probe site |
| `vllm/engine/arg_utils.py` | `EngineArgs.interp_sites`, `--interp-site`, parse into `InterpSites` |
| `vllm/model_executor/layers/steering.py` | `_current_interp_sites`, `_filter_hook_widths_to_interp_sites`, applied in `register_steering_buffers` |
| `vllm/model_executor/layers/activation_capture.py` | `_CAPTURE_SITE_KEYS`, `capture_site_allowed`, gated `maybe_capture_residual(_add)` |
| `vllm/models/qwen4_exp/common/interventions.py` | gates the HC-view capture op |
| `vllm/v1/capture/manager.py` | `CaptureManager(interp_sites=...)`, `interp_site_keys`, `site_allowed`, rejection in `register_request` |
| `vllm/v1/worker/capture_runner_mixin.py` | passes the allowlist to both managers |
| `vllm/config/steering_geometry.py` | `SteeringSiteGeometry.sites`; `resolve_steering_site_geometry(model_config, interp_sites)` |
| `vllm/v1/engine/input_processor.py` | geometry with the allowlist; `_validate_patch_sites` |
| `vllm/entrypoints/launchers/api_server/app_state.py` | module registry geometry with the allowlist |
| `vllm/v1/worker/patch_runner_mixin.py` | patch geometry read from any registered table, not only `post_block` |

## Invariants

- `interp_sites is None` ⇔ historical behaviour (every site registered).
- A hook has buffers of some family ⇒ it is allowed; an excluded hook has no
  buffers and no capture op on any rank.
- Every admission seam rejects a disallowed site before it reaches a worker;
  workers skip layers they do not own, so a silent skip would otherwise
  drop the intervention.
- Startup-captured sites (probe sites, graph-safe keys) and SAE sites are
  subsets of the allowlist.
- The capture gate is a module-global frozenset lookup, never a call into
  the manager, so it stays traceable without graph breaks.
- Changing the allowlist changes `VllmConfig.compute_hash`, so compiled
  artifacts are never reused across allowlists.
