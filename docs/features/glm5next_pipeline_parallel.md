# GLM-5.3-Flash pipeline parallelism

Pipeline parallelism (PP) for `Glm5NextForCausalLM` and
`Glm5NextForConditionalGeneration` (`vllm/models/glm5next/common/model.py`), and
the mHC ops it relies on (`vllm/model_executor/layers/mhc.py`).

## Scope

- Splitting the decoder stack across pipeline stages: what each stage receives,
  computes and sends, for mHC (`config.mhc`, hc_mult residual streams) and
  single-stream configs.
- `make_empty_intermediate_tensors` for both architectures (the runner's
  persistent receive buffers on non-first stages).
- The native (`forward_native`) mHC pre / fused post+pre ops applying the fused
  RMSNorm weight, matching the CUDA (TileLang) and ROCm paths.
- Guards: MTP speculative decoding rejects PP; the SM100 specialized decode
  already falls back to the stock decode under PP.

## Non-scope

- EAGLE aux hidden states across stages: `supports_aux_hidden_states_over_pp`
  stays `False`; aux layers on earlier stages are not relayed.
- MTP under PP (rejected, see below), and the SM100 specialized decode under PP.
- Attention backends: KDA, sparse MLA and the sparse indexer are untouched; PP
  only changes what crosses between stages.
- The CPU-platform mHC ops (`forward_cpu`, `mhc_pre_cpu`), which also ignore
  `norm_weight`.

## Data and control flow

An mHC decoder layer keeps `hc_mult` residual streams `[T, hc_mult, H]`. Each
layer defers its final `hc_post` (mixing its MLP output back into the streams)
into the next layer, which fuses it with its own attention `hc_pre`
(`MHCFusedPostPreOp`). Between layers the state is therefore the tuple
`(x [T, H], residual [T, hc_mult, H], post [T, hc_mult, 1] fp32,
comb [T, hc_mult, hc_mult] fp32)`, not a completed stream.

`Glm5NextModel.forward` per stage:

1. First stage: `hidden_states` = token embedding (or `inputs_embeds`) `[T, H]`.
   Layer 0 sees no deferred state and runs `hc_expand` (replicate to
   `[T, hc_mult, H]`) then a standalone `hc_pre`.
   Later stage: `hidden_states = intermediate_tensors["hidden_states"]`, the
   completed stream `[T, hc_mult, H]`. Its first layer (`layer_idx != 0`) sees no
   deferred state and runs a standalone `hc_pre` on it directly.
   Both start with `residual = post = comb = None`.
2. With sequence-parallel MoE the stage shards the tokens (`sp_shard`) and runs
   its layers `[start_layer, end_layer)`.
3. Non-last stage: if the last layer deferred its `hc_post`, the stage completes
   it with the model-level `MHCPostOp` (`_hc_post_op`), all-gathers the SP shard,
   and returns `IntermediateTensors({"hidden_states": stream})`.
   Last stage: the global last layer (`num_hidden_layers - 1`) runs its own
   `hc_post`, steers `mhc_streams_final`, `hc_contract`s (stream mean) to
   `[T, H]`; then the final `norm`, as without PP.

Single-stream (non-mHC) configs return `residual + mlp_out` from each layer and
start each layer from `hidden_states` alone, so only `[T, H]` crosses.

What crosses a stage boundary:

| key | shape | dtype | config |
|---|---|---|---|
| `hidden_states` | `[T, hc_mult, H]` | model dtype (bf16) | mHC |
| `hidden_states` | `[T, H]` | model dtype | single-stream |

(`positions` is added by the runner's PP handler, not the model.)

Numerics: the stage boundary computes `hc_post` then `hc_pre` where one rank
would run the fused op. On the native path these are the same operations, so a
split stack is bitwise equal to the single-stage one. The TileLang fused kernel,
up to 32 rows, projects the unrounded FP32 post output while the boundary
rounds the stream to BF16 first: coefficients differ by ~1e-3 and outputs by
BF16 rounding.

## Files

| file | role | key exports |
|---|---|---|
| `vllm/models/glm5next/common/model.py` | stage hand-off, receive buffers | `Glm5NextModel.forward`, `Glm5NextModel.make_empty_intermediate_tensors`, `Glm5NextForCausalLM.make_empty_intermediate_tensors`, `Glm5NextForConditionalGeneration.make_empty_intermediate_tensors` |
| `vllm/models/glm5next/common/mtp.py` | MTP PP guard | `check_mtp_parallel_config` |
| `vllm/model_executor/layers/mhc.py` | mHC custom ops | `MHCPreOp`, `MHCPostOp`, `MHCFusedPostPreOp` (`forward_native` applies `norm_weight`) |
| `vllm/models/glm5next/nvidia/specialized_decode/runtime/__init__.py` | specialized decode gating (unchanged) | `unsupported` lists "pipeline parallelism" |
| `tests/models/glm5next/test_pipeline_parallel.py` | split-stack equivalence, buffers, guards | |
| `tests/kernels/mhc/test_mhc_ops_native_norm.py` | native norm, CUDA (TileLang) vs native | |

## Invariants

- A decoder layer called with `post is None` receives a completed stream
  `[T, hc_mult, H]`, except layer 0, which receives the embedding `[T, H]` and
  expands it. Only layer 0 expands.
- Only the global last layer contracts; every non-last stage ends with deferred
  state (mHC) that the stage completes before sending.
- `make_empty_intermediate_tensors` matches what a stage sends (same keys,
  trailing shape and dtype); the runner slices dim 0.
- The sent tensor covers all tokens of the step (gathered under SP).
- `forward_native`, `forward_cuda` and the ROCm fallback all return the
  RMSNorm'd (`norm_weight`, `norm_eps`) `layer_input` when a weight is given.
- `Glm5NextMTP` refuses `pipeline_parallel_size > 1`.
