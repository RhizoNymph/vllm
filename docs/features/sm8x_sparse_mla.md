# Sparse MLA on SM8x (TRITON_MLA_SPARSE)

DSA-style sparse MLA layers (GLM-5.3-Flash's 11 NoPE layers, DeepSeek-V3.2)
need a sparse MLA attention backend. FlashMLA, FlashAttention-3 and the
FlashInfer sparse MLA kernels all require SM90 or newer, so on Ampere/Ada
(compute capability 8.x, e.g. RTX 3090 = SM86) no backend validated.
`TRITON_MLA_SPARSE` runs the absorbed-MQA step on the plain Triton sparse
attention kernels the ROCm backend already uses.

## Scope

- CUDA compute capability 8.x, sparse MLA (`use_sparse`), bf16/fp16 KV cache
  (`auto`, `bfloat16`, `float16`).
- Row width 512 (NoPE latent, GLM-5.3-Flash) and 576 (latent 512 + rope 64,
  DeepSeek-V3.2 shape). 512 is the tuned path; 576 works but decodes single
  pass (see invariants).
- Decode (incl. MTP verification rows), sparse-MQA prefill rows, mixed batches.
- CUDA graphs (UNIFORM_BATCH), like the other sparse MLA backends.

## Non-scope

- fp8 KV caches (`fp8`, `fp8_e4m3`, `fp8_ds_mla`): Triton cannot use e4m3
  below SM89 and the SM86 target has no fp8 tensor cores.
- Attention sinks, decode context parallelism (DCP), ShardQ, HiSparse.
- Returning LSE (only needed by DCP).
- The indexer (top-k selection) — a separate workstream
  (`feat/glm5next-sm8x-indexer`); this backend only consumes its output.
- Dense prefill paths: prefills no longer than `index_topk` take
  `SparseMLAPrefillRoute.DENSE_MHA` through the MLA prefill backend
  (FlashAttention 2 on SM86), unchanged by this backend.

## Data and control flow

1. Selection: `vllm/platforms/cuda.py::_get_backend_priorities` has an
   explicit `major == 8` MLA branch (same dense order as before, plus
   `TRITON_MLA_SPARSE`). The selector takes the first candidate whose
   `validate_configuration` passes; on 8.x every other sparse backend is
   rejected by compute capability, so sparse MLA layers get
   `TRITON_MLA_SPARSE`.
2. Metadata: `TritonMLASparseMetadataBuilder` is the common
   `SparseMLACommonMetadataBuilder` (req ids, block table, prefill routing)
   with `reorder_batch_threshold = 1` and spec-as-decode (MTP rows are
   decodes). No backend-specific per-step state.
3. Indexer: before the attention call the layer's indexer fills the shared
   `topk_indices_buffer` (`int32 [max_num_batched_tokens, W]`,
   `W = round_up(index_topk + index_kpool - 1, 128)` = 2176 for GLM-5.3-Flash)
   with logical token positions, then `record_logical_topk_ready()`.
4. `SparseMLACommonImpl.forward_mqa` (shared code) converts logical positions
   to physical cache rows with `triton_convert_req_index_to_global_index`
   (directly, or through the layer's index group on its side stream):
   `row = block_table[req, pos // block_size] * block_stride_rows +
   pos % block_size`, compacted to a valid prefix with `-1` after it, plus
   per-row valid counts.
5. `TritonMLASparseImpl._forward_mqa_kernel`:
   - concatenates `(ql_nope, q_pe)` only when rope is present (NoPE uses
     `ql_nope` as is);
   - views the paged cache as flat rows (`flat_kv_row_view`);
   - treats each `W`-wide converted row as one ragged CSR segment:
     `indices = physical_topk.view(-1)`, `indptr[t] = t * W` from a buffer
     allocated at init (stable pointer for CUDA graphs); the kernels mask the
     `-1` entries, so no packing kernel or host sync is needed;
   - decode batches: `plan_decode` picks KV splits and tiles from the batch
     shape only, then `rocm_sparse_attn_decode_bf16` (split-K partials +
     reduce); other batches (or one split): `rocm_sparse_attn_prefill`
     (single pass, one program per query token and head tile);
   - output `[T, H, kv_lora_rank]` in the query dtype; LSE `None`.

## Files

| file | role | key exports |
|---|---|---|
| `vllm/v1/attention/backends/mla/triton_mla_sparse.py` | backend, builder, impl, SM86 launch configs | `TritonMLASparseBackend`, `TritonMLASparseMetadataBuilder`, `TritonMLASparseImpl`, `plan_decode`, `prefill_launch`, `DecodePlan`, `TritonMLASparseError` |
| `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py` | shared Triton kernels (`_sparse_attn_prefill_ragged_kernel`, `_sparse_attn_decode_ragged_bf16_partial_kernel`, `_sparse_attn_decode_reduce_kernel`); wrappers take an optional launch config | `SparseAttnLaunch`, `rocm_sparse_attn_prefill(..., launch=)`, `rocm_sparse_attn_decode_bf16(..., launch=)` |
| `vllm/v1/attention/backends/registry.py` | `AttentionBackendEnum.TRITON_MLA_SPARSE` | |
| `vllm/platforms/cuda.py` | SM8x MLA priority list | `_get_backend_priorities` |
| `vllm/model_executor/layers/attention/sparse_mla_attention.py` | shared sparse MLA impl/builder (unchanged) | `SparseMLACommonImpl.forward_mqa` |
| `tests/v1/attention/test_triton_mla_sparse.py` | selection, split plan, numerics vs a torch reference | |
| `benchmarks/kernels/benchmark_triton_mla_sparse.py` | CUDA-graph decode latency per layer | |

## Invariants and constraints

- Indexer contract (what the backend reads): `topk_indices_buffer[t]` for the
  t-th token of the batch (decode tokens first, scheduler order) holds int32
  token positions within that token's request, `-1` for empty slots, in any
  order, holes allowed; every non-negative entry must be causal
  (`< seq_len`), unique, and every column the indexer does not write must be
  `-1` (the buffer is shared and not cleared by the backend). For kpool
  models the row is the selected pools expanded to tokens (columns
  `[0, index_topk)`) plus the trailing incomplete pool (columns
  `[index_topk, index_topk + kpool - 1)`). The backend attends exactly the
  listed tokens — it adds no causal mask and does not re-derive the tail.
- The converted rows have the logical buffer's width `W`; the impl caches
  `indptr = arange * W` for `W = topk_indices_buffer.shape[1]` and falls back
  to building one per call for any other width.
- Launch plans depend only on (num_tokens, num_heads, head_dim, W, SMs), never
  on sequence lengths, so a captured graph stays valid. Cost per decode row is
  ~W rows regardless of context, since masked `-1` slots are walked too.
- Shared memory: SM86 allows 99 KB per block. Triton's default 3 pipeline
  stages overflow it for the 576 row (1024-column tiles); the SM8x configs
  use 2 stages (512: 32x32 tiles; 576: 16x16 tiles).
- 576 rows decode single pass: the split-K reduce kernel needs a
  power-of-two row width.
- fp32 softmax/accumulation; P is rounded to the KV dtype before the PV dot
  (same as the ROCm path).

## Test and benchmark results (RTX 3090, deployed image + overlay)

`tests/v1/attention/test_triton_mla_sparse.py`: 55 passed (selection 8.0/8.6/8.9
accepted, 9.0/10.0 rejected, fp8 rejected, SM86 selector picks
TRITON_MLA_SPARSE; numerics vs fp32 torch reference with 64 heads, 512 latent,
top-k 2048 = 512 pools of 4 + tail, W 2176, interleaved paged blocks):

| case | max abs err |
|---|---|
| decode, 7 requests, ctx 1..9000 | 7.2e-3 |
| decode batch 1, ctx 8192 / 32768 | 1.0e-3 / 2.0e-3 |
| MTP decode (2-3 tokens per request) | 7.6e-3 |
| prefill: chunks + whole short prefill + decodes in front | 8.7e-3 |
| rope 576 decode / prefill | 5.1e-3 / 4.0e-3 |

Decode latency per layer (CUDA graph, `forward_mqa` incl. index conversion):

| batch | ctx 8k | ctx 32k |
|---|---|---|
| 1 | 21.9 us | 22.2 us |
| 4 | 43.2 us | 43.5 us |
| 16 | 140 us | 141 us |
| 64 | 513 us | 484 us |

Latency is flat in context length: each row walks the 2176-slot top-k row.
Batch-1 decode is compute-bound (absorbed MQA, 64 heads: ~128 flop per KV
byte), ~11 TFLOPS; batch 64 reaches ~35 TFLOPS. Sparse-MQA prefill: 6.2 ms per
1024 query tokens per layer (vs 9.6 ms with the gfx9 default tiles).
