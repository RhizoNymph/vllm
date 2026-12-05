# GLM-5.3-Flash sparse indexer on SM8x

The glm5next kpool sparse-attention indexer (`SparseAttnIndexerKpool`) runs
on CUDA GPUs below SM90 (Ampere SM80/SM86, Ada SM89) without DeepGEMM, and
below SM89 without hardware fp8. Selection is automatic from the device
capability; the index-K cache format, the top-k index buffer and every
interface to the sparse MLA backend are unchanged.

## Scope

- Software fp8 e4m3 encode/decode for Triton kernels below SM89
  (`fp8_e4m3_sw.py`), bit-identical to torch's `.to(torch.float8_e4m3fn)`.
- The three Triton kernels that store fp8 (`_fwht_quant_kernel`,
  `_kpool_softmax_rotate_write_cache_kernel`,
  `_kpool_decode_update_batched_kernel`) store e4m3 bytes through the codec
  below SM89 and keep the hardware cast on SM89+.
- Triton replacements for DeepGEMM's `fp8_fp4_mqa_logits` (prefill) and
  `fp8_fp4_paged_mqa_logits` (decode) on the FP8 indexer cache, used below
  SM90 (`sm8x_mqa_logits.py`).
- `SparseAttnIndexerKpool` no longer requires DeepGEMM below SM90, the
  indexer does not pad its heads to 32 there, and the padded decode path packs
  the fp8 query as bytes.

## Non-scope

- The MXFP4 indexer cache (`use_fp4_cache`): still SM100/DeepGEMM only; the
  constructor raises `NotImplementedError` below SM90.
- Top-k: unchanged. `get_indexer_topk("auto")` picks `persistent_topk` for
  decode on SM8x (cooperative is SM90+); prefill uses
  `top_k_per_row_prefill`. Both read fp32 logits.
- DCP / PCP and the SM100 specialized decode stage (`SPECIALIZED_KPOOL`).
- The sparse MLA attention backend that consumes the indices.
- The indexer metadata builder: it already skips
  `get_paged_mqa_logits_metadata` without DeepGEMM; `schedule_metadata` is
  unused on this path.

## Data and control flow

Per sparse layer, `Indexer.forward` (common/attention.py):

1. `fwht128_quant_fp8(q)` -> `q_fp8` (float8_e4m3fn tensor; the kernel writes
   its bytes through a uint8 view below SM89) and a power-of-two scale folded
   into `weights` (`[T, H]` fp32).
2. Heads are zero-padded to 32 only when `n_head < 32` and the device uses
   DeepGEMM (not `use_sm8x_indexer()`). GLM-5.3-Flash has 32 heads.
3. `SparseAttnIndexerKpool.forward_cuda` -> `sparse_attn_indexer_kpool`
   (nvidia/sparse_indexer.py):
   - Prefill write: `_kpool_compress_insert` -> `kpool_compress_and_write_cache`
     pools 4 tokens (softmax(gate + ape) weights), rotates (Hadamard-128),
     quantizes and stores e4m3 bytes + fp32 scale at the pool slot.
     `kpool_seed_tail_cache` stashes each request's incomplete pool (bf16).
   - Prefill scoring, per chunk: `cp_gather_indexer_k_quant_cache` (byte copy)
     gathers the pools into the workspace; for each row slice bounded by
     `dense_logits_rows` (`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`, default 512 MB),
     `sm8x_mqa_logits` writes compressed `[rows, max_seqlen_k]` fp32 logits
     (row `m`, column `j` = key `cu_seqlen_ks[m] + j`), then
     `forward_prefill` (top_k_per_row_prefill) selects 512 pools per row, and
     `expand_pools_and_append_tail` writes token ids plus the incomplete tail
     into `topk_indices_buffer`.
   - Decode: `kpool_decode_update_and_maybe_write_cache_batched` stashes the
     new token in the tail ring and, on a pool boundary, compresses the pool
     into the cache. Then `sm8x_paged_mqa_logits` writes
     `[B * next_n, max_pool_len]` fp32 logits from the paged cache, the
     shared top-k dispatcher selects 512 pools, and the expansion appends the
     tail (as on SM90+).

The two logits kernels load e4m3 as bytes and decode them to fp16 holding
`x * 2^-8` (sign to bit 15, exponent/mantissa to bits 13..7; exact for every
finite code, subnormals included), run `tl.dot` on fp16 tensor cores with
fp32 accumulation, apply relu and the per-head weights, sum over heads, and
multiply by `k_scale * 2^16`.

- Prefill kernel: program = (block of `128 / H` query rows, split); the rows'
  heads form one `[128, D]` Q operand; the program walks every `n_splits`-th
  64-key tile of `[min ks, max ke)` of its rows and stores only `ks <= n < ke`.
- Decode kernel: program = (query row, split); 64/32/16-key tiles inside one
  page (`BLOCK_KV` divides the page); context lengths `[B]` (row `j` sees
  `ctx - next_n + j + 1`) or per row `[B, next_n]`.

## Files

| File | Role | Key exports |
|---|---|---|
| vllm/models/glm5next/nvidia/ops/fp8_e4m3_sw.py | software e4m3 codec | `needs_sw_fp8`, `fp8_kernel_view`, `e4m3_encode`, `e4m3_decode`, `e4m3_decode_fp16_scaled`, `store_e4m3`; host wrappers `encode_e4m3`, `decode_e4m3`, `decode_e4m3_fp16_scaled` (tests) |
| vllm/models/glm5next/nvidia/ops/sm8x_mqa_logits.py | Triton MQA logits below SM90 | `use_sm8x_indexer`, `sm8x_mqa_logits`, `sm8x_paged_mqa_logits` |
| vllm/models/glm5next/nvidia/ops/kpool_compress.py | kpool / FWHT kernels | `fwht128_quant_fp8`, `kpool_compress_and_write_cache`, `kpool_decode_update_and_maybe_write_cache_batched` (now `SW_FP8`-aware) |
| vllm/models/glm5next/nvidia/sparse_indexer.py | indexer op | `SparseAttnIndexerKpool`, `sparse_attn_indexer_kpool` (dispatch to the SM8x logits) |
| vllm/models/glm5next/common/attention.py | indexer module | `Indexer.forward` (no head padding on SM8x) |
| tests/models/glm5next/sm8x_indexer_ref.py | torch reference of the indexer math | `hadamard128`, `quant_rows`, `fwht_quant`, `pool_compress`, `pool_logits`, `selection_ok` |
| tests/models/glm5next/test_sm8x_fp8_codec.py | codec vs torch over all 2^32 fp32 patterns and all 256 bytes | |
| tests/models/glm5next/test_sm8x_kpool_kernels.py | FWHT / compress / decode-update kernels vs reference | |
| tests/models/glm5next/test_sm8x_mqa_logits.py | logits kernels vs fp64 reference | |
| tests/models/glm5next/test_sm8x_indexer_e2e.py | whole op, prefill + decode (next_n 1, 2), index sets vs reference | |

## Invariants and constraints

- Cache format is unchanged: uint8 `[num_blocks, page, head_dim + 4]`,
  block-flat (a page's `page * head_dim` e4m3 bytes, then `page` fp32
  scales). The tail ring stays bf16 `[blocks, 2, ring, head_dim]`.
- `e4m3_encode` equals torch's cast for every fp32 input: round to nearest
  even, finite overflow and +-inf saturate to +-448, NaN keeps its sign with
  the NaN code. This equals Triton's SM89+ `cvt.rn.satfinite` cast, so a
  cache written on SM8x is byte-identical to one written with the hardware
  cast given the same fp32 values.
- `needs_sw_fp8()` is CUDA and capability < 8.9; `use_sm8x_indexer()` is
  CUDA and capability < 9.0. Both are cached per process; ROCm takes neither.
- The SM8x logits kernels require a power-of-two head count (>= 16 for the
  decode dot), `head_dim + 4` cache rows, a page size that is a multiple of
  16 pools and int32 `cu_seqlen_ks/ke`, context lengths and block tables.
  They emit fp32 regardless of `logits_dtype`.
- Columns past a row's length are not written (as DeepGEMM: consumers bound
  reads by `row_ends` / `seq_lens`).
- Decoded fp16 operands are exact and fp16 x fp16 products are exact in fp32,
  so logits differ from an fp64 reference only by fp32 accumulation order.
- Prefill logits memory is bounded by the existing `dense_logits_rows` split
  (`VLLM_SPARSE_INDEXER_MAX_LOGITS_MB`).
- `index_topk` (2048) counts tokens: the indexer selects `2048 / kpool = 512`
  pools per query, plus the up-to-3-token incomplete tail.
