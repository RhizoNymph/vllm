# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Indexer MQA logits for GPUs without DeepGEMM (CUDA below SM90).

Replacements for DeepGEMM's `fp8_fp4_mqa_logits` (prefill) and
`fp8_fp4_paged_mqa_logits` (decode) on the FP8 indexer cache:

    logits[m, n] = sum_h weights[m, h] * relu(q[m, h] . k[n]) * k_scale[n]

Both kernels read the e4m3 operands as raw bytes and decode them in software
to fp16 holding ``x * 2^-8`` (exact; see `fp8_e4m3_sw`), so they also run
below SM89 where Triton has no fp8e4nv type. The dot runs on fp16 tensor
cores with fp32 accumulation (every product is exact in fp32) and the two
2^-8 factors are folded back into the key scale.
"""

from __future__ import annotations

import functools

import torch

from vllm.models.glm5next.nvidia.ops.fp8_e4m3_sw import e4m3_decode_fp16_scaled
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

# 2^8 * 2^8: undoes the scaled fp16 decode of q and k.
_UNSCALE = tl.constexpr(65536.0)


@functools.cache
def use_sm8x_indexer() -> bool:
    """Whether the glm5next indexer takes the Triton logits path: CUDA
    devices below SM90, where DeepGEMM's MQA logits kernels do not exist."""
    return current_platform.is_cuda() and not current_platform.has_device_capability(
        90
    )


@functools.cache
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _as_bytes(t: torch.Tensor) -> torch.Tensor:
    assert t.dtype in (torch.uint8, torch.float8_e4m3fn), t.dtype
    return t.view(torch.uint8)


@triton.jit
def _mqa_logits_kernel(
    q_ptr,  # uint8 e4m3 [M, H, D]
    k_ptr,  # uint8 e4m3 [N, D]
    k_scale_ptr,  # fp32 [N]
    w_ptr,  # fp32 [M, H]
    cu_ks_ptr,  # int32 [M]
    cu_ke_ptr,  # int32 [M]
    out_ptr,  # fp32 [M, out_cols]; row m col j <-> key cu_ks[m] + j
    num_rows,
    stride_qm,
    stride_qh,
    stride_km,
    stride_wm,
    stride_om,
    N_SPLITS,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Program (row block, split): BLOCK_M query rows (all H heads as one
    [BLOCK_M * H, D] dot operand) against every N_SPLITS-th key tile of the
    union of the rows' key ranges."""
    pid_m = tl.program_id(0)
    split = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rmask = rows < num_rows
    ks = tl.load(cu_ks_ptr + rows, mask=rmask, other=2147483647)
    ke = tl.load(cu_ke_ptr + rows, mask=rmask, other=0)
    lo = tl.min(ks, axis=0)
    hi = tl.max(ke, axis=0)

    qi = tl.arange(0, BLOCK_M * H)
    q_row = pid_m * BLOCK_M + qi // H
    q_head = qi % H
    q_mask = q_row < num_rows
    d = tl.arange(0, D)
    q = tl.load(
        q_ptr
        + q_row[:, None].to(tl.int64) * stride_qm
        + q_head[:, None] * stride_qh
        + d[None, :],
        mask=q_mask[:, None],
        other=0,
    )
    q = e4m3_decode_fp16_scaled(q)  # [BLOCK_M * H, D]
    w = tl.load(w_ptr + q_row.to(tl.int64) * stride_wm + q_head, mask=q_mask, other=0.0)

    n_off = tl.arange(0, BLOCK_N)
    for tile in tl.range(lo // BLOCK_N + split, tl.cdiv(hi, BLOCK_N), N_SPLITS):
        n = tile * BLOCK_N + n_off
        n_mask = n < hi
        k = tl.load(
            k_ptr + n[:, None].to(tl.int64) * stride_km + d[None, :],
            mask=n_mask[:, None],
            other=0,
        )
        k = e4m3_decode_fp16_scaled(k)  # [BLOCK_N, D]
        k_scale = tl.load(k_scale_ptr + n, mask=n_mask, other=0.0)
        s = tl.dot(q, tl.trans(k))  # [BLOCK_M * H, BLOCK_N] fp32
        s = tl.maximum(s, 0.0) * w[:, None]
        s = tl.sum(tl.reshape(s, (BLOCK_M, H, BLOCK_N)), axis=1)
        s = s * (k_scale * _UNSCALE)[None, :]
        col = n[None, :] - ks[:, None]
        store_mask = (
            rmask[:, None] & (n[None, :] >= ks[:, None]) & (n[None, :] < ke[:, None])
        )
        tl.store(
            out_ptr + rows[:, None].to(tl.int64) * stride_om + col,
            s,
            mask=store_mask,
        )


def sm8x_mqa_logits(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    max_seqlen_k: int,
) -> torch.Tensor:
    """Prefill MQA logits, DeepGEMM `fp8_fp4_mqa_logits` layout.

    Args:
        q: `[M, H, D]` e4m3 (float8_e4m3fn or its uint8 bytes).
        k: `[N, D]` e4m3 gathered keys.
        k_scale: `[N]` (or `[N, 1]`) fp32 key scales.
        weights: `[M, H]` fp32 head weights (Q scales folded in).
        cu_seqlen_ks: `[M]` int32, first key of each row (inclusive).
        cu_seqlen_ke: `[M]` int32, end key of each row (exclusive).
        max_seqlen_k: upper bound on `cu_seqlen_ke - cu_seqlen_ks`.

    Returns:
        `[M, max_seqlen_k]` fp32: row `m` holds keys
        `[cu_seqlen_ks[m], cu_seqlen_ke[m])` from column 0; the columns past
        a row's length are not written.
    """
    q = _as_bytes(q)
    k = _as_bytes(k)
    num_rows, num_heads, head_dim = q.shape
    assert k.ndim == 2 and k.shape[1] == head_dim and k.stride(1) == 1
    assert q.stride(2) == 1
    assert num_heads >= 1 and num_heads & (num_heads - 1) == 0, num_heads
    k_scale = k_scale.reshape(-1)
    assert k_scale.dtype == torch.float32 and k_scale.stride(0) == 1
    assert weights.dtype == torch.float32 and weights.stride(1) == 1
    assert cu_seqlen_ks.dtype == torch.int32 and cu_seqlen_ke.dtype == torch.int32
    out = torch.empty((num_rows, max_seqlen_k), dtype=torch.float32, device=q.device)
    if num_rows == 0 or max_seqlen_k == 0:
        return out
    cu_seqlen_ks = cu_seqlen_ks.contiguous()
    cu_seqlen_ke = cu_seqlen_ke.contiguous()
    # One [BLOCK_M * H = 128, D] fp16 Q tile per program.
    block_m = max(1, 128 // num_heads)
    block_n = 64
    m_blocks = triton.cdiv(num_rows, block_m)
    n_splits = max(
        1,
        min(
            triton.cdiv(max_seqlen_k, block_n),
            triton.cdiv(4 * _num_sms(q.device.index), m_blocks),
        ),
    )
    _mqa_logits_kernel[(m_blocks, n_splits)](
        q,
        k,
        k_scale,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        out,
        num_rows,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        weights.stride(0),
        out.stride(0),
        n_splits,
        H=num_heads,
        D=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=8,
        num_stages=2,
    )
    return out


@triton.jit
def _paged_mqa_logits_kernel(
    q_ptr,  # uint8 e4m3 [B, NEXT_N, H, D]
    kv_ptr,  # uint8, block-flat pages: PAGE * D value bytes, then PAGE fp32
    w_ptr,  # fp32 [B * NEXT_N, H]
    ctx_ptr,  # int32 [B * NEXT_N] if CTX_PER_ROW else [B]
    block_tables_ptr,  # int32 [B, max_blocks]
    out_ptr,  # fp32 [B * NEXT_N, max_model_len]
    stride_qb,
    stride_qn,
    stride_qh,
    stride_wr,
    stride_page,  # bytes between pages
    stride_bt,
    stride_or,
    max_blocks,
    max_model_len,
    N_SPLITS,
    H: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    NEXT_N: tl.constexpr,
    CTX_PER_ROW: tl.constexpr,
):
    """Program (query row, split): every N_SPLITS-th BLOCK_KV key tile of the
    row's context. BLOCK_KV divides PAGE, so a tile sits in one page."""
    row = tl.program_id(0)
    split = tl.program_id(1)
    b = row // NEXT_N
    n = row % NEXT_N
    if CTX_PER_ROW:
        seq_len = tl.load(ctx_ptr + row)
    else:
        seq_len = tl.load(ctx_ptr + b) - NEXT_N + n + 1
    seq_len = tl.minimum(tl.maximum(seq_len, 0), max_model_len)

    h = tl.arange(0, H)
    d = tl.arange(0, D)
    q = tl.load(
        q_ptr
        + b.to(tl.int64) * stride_qb
        + n * stride_qn
        + h[:, None] * stride_qh
        + d[None, :]
    )
    q = e4m3_decode_fp16_scaled(q)  # [H, D]
    w = tl.load(w_ptr + row.to(tl.int64) * stride_wr + h) * _UNSCALE  # [H]

    kv_col = tl.arange(0, BLOCK_KV)
    for kv_start in tl.range(split * BLOCK_KV, seq_len, N_SPLITS * BLOCK_KV):
        pos = kv_start + kv_col
        logical_blk = kv_start // PAGE
        blk_ok = logical_blk < max_blocks
        mask = (pos < seq_len) & blk_ok
        page = tl.load(
            block_tables_ptr + b.to(tl.int64) * stride_bt + logical_blk,
            mask=blk_ok,
            other=0,
        ).to(tl.int64)
        in_page = pos - logical_blk * PAGE
        page_base = kv_ptr + page * stride_page
        k = tl.load(
            page_base + in_page[:, None] * D + d[None, :], mask=mask[:, None], other=0
        )
        k = e4m3_decode_fp16_scaled(k)  # [BLOCK_KV, D]
        k_scale = tl.load(
            (page_base + PAGE * D).to(tl.pointer_type(tl.float32)) + in_page,
            mask=mask,
            other=0.0,
        )
        s = tl.dot(k, tl.trans(q))  # [BLOCK_KV, H]
        s = tl.sum(tl.maximum(s, 0.0) * w[None, :], axis=1) * k_scale
        tl.store(out_ptr + row.to(tl.int64) * stride_or + pos, s, mask=mask)


def sm8x_paged_mqa_logits(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
) -> torch.Tensor:
    """Paged decode MQA logits, DeepGEMM `fp8_fp4_paged_mqa_logits` layout.

    Args:
        q: `[B, next_n, H, D]` e4m3 (float8_e4m3fn or its uint8 bytes).
        kv_cache: uint8 `[num_blocks, page, D + 4]` or `[num_blocks, page, 1,
            D + 4]`; each page holds `page * D` value bytes, then `page`
            fp32 scales.
        weights: `[B * next_n, H]` fp32.
        context_lens: int32 `[B]` / `[B, 1]` (row `j` of batch `b` sees
            `ctx[b] - next_n + j + 1` keys) or `[B, next_n]` (per row).
        block_tables: int32 `[B, max_blocks]`.
        max_model_len: width of the logits (max pools per request).

    Returns:
        `[B * next_n, max_model_len]` fp32; columns past a row's context are
        not written.
    """
    q = _as_bytes(q)
    batch, next_n, num_heads, head_dim = q.shape
    assert q.stride(3) == 1
    assert num_heads >= 16 and num_heads & (num_heads - 1) == 0, num_heads
    assert kv_cache.dtype == torch.uint8
    page = kv_cache.shape[1]
    assert kv_cache.shape[-1] == head_dim + 4
    assert kv_cache.stride(0) % 4 == 0
    block_kv = next(bk for bk in (64, 32, 16, 8, 4, 2, 1) if page % bk == 0)
    assert block_kv >= 16, f"page size {page} must be a multiple of 16"
    assert weights.dtype == torch.float32 and weights.stride(1) == 1
    ctx = context_lens.reshape(-1)
    assert ctx.dtype == torch.int32
    ctx_per_row = ctx.numel() == batch * next_n
    assert ctx_per_row or ctx.numel() == batch
    ctx = ctx.contiguous()
    assert block_tables.dtype == torch.int32 and block_tables.stride(1) == 1

    rows = batch * next_n
    out = torch.empty((rows, max_model_len), dtype=torch.float32, device=q.device)
    if rows == 0 or max_model_len == 0:
        return out
    n_splits = max(
        1,
        min(
            triton.cdiv(max_model_len, block_kv),
            triton.cdiv(2 * _num_sms(q.device.index), rows),
        ),
    )
    _paged_mqa_logits_kernel[(rows, n_splits)](
        q,
        kv_cache,
        weights,
        ctx,
        block_tables,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        weights.stride(0),
        kv_cache.stride(0),
        block_tables.stride(0),
        out.stride(0),
        block_tables.shape[1],
        max_model_len,
        n_splits,
        H=num_heads,
        D=head_dim,
        PAGE=page,
        BLOCK_KV=block_kv,
        NEXT_N=next_n,
        CTX_PER_ROW=ctx_per_row,
        num_warps=4,
        num_stages=2,
    )
    return out
