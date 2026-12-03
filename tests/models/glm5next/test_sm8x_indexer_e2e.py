# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End to end: the glm5next kpool indexer op on SM8x (no DeepGEMM, software
e4m3) selects the reference top-k pools plus the incomplete tail.

Drives `sparse_attn_indexer_kpool` through a prefill of several requests and
then decode steps (contexts up to the 2048-token top-k, where every pool is
selected, past it, and past 512 * 4 * 4 = 8192 tokens),
with hand-built indexer metadata, and checks each query row's token indices
against a torch reference of the whole indexer math:

    logits[pool] = sum_h w[h] * relu(q_h . k_pool) * k_scale[pool]

over the pools completed before the query (pool p covers tokens 4p..4p+3),
top 512 pools, expanded to tokens, plus the trailing incomplete pool.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

from . import sm8x_indexer_ref as ref

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda() and not current_platform.has_device_capability(90)),
    reason="the SM8x indexer path runs on CUDA below SM90",
)

H, D, KPOOL, TOPK = 32, 128, 4, 2048
SELECT = TOPK // KPOOL
PAGE = 64  # pools per index-K cache block
WIDTH = 2176
SOFTMAX_SCALE = D**-0.5


class _Run:
    """One request set's raw indexer inputs and caches."""

    def __init__(self, lens: list[int], decode_tokens: int, ring: int, seed: int):
        g = torch.Generator(device="cuda").manual_seed(seed)
        self.lens = lens
        self.ring = ring
        self.total = [n + decode_tokens for n in lens]
        r = len(lens)
        max_pools = max(self.total) // KPOOL + 1
        self.blocks_per_req = -(-max_pools // PAGE)
        num_blocks = r * self.blocks_per_req + 1
        perm = torch.randperm(num_blocks - 1, device="cuda", generator=g) + 1
        self.block_table = perm[: r * self.blocks_per_req].view(r, -1).int()
        self.kv_cache = torch.zeros(
            num_blocks, PAGE, D + 4, dtype=torch.uint8, device="cuda"
        )
        self.tail_cache = torch.zeros(
            r + 1, 2, ring, D, dtype=torch.bfloat16, device="cuda"
        )
        # Raw per-token tensors, as the Indexer module produces them.
        n = max(self.total)
        self.k = (torch.randn(r, n, D, device="cuda", generator=g)).bfloat16()
        self.gate = (torch.randn(r, n, D, device="cuda", generator=g) * 2).bfloat16()
        self.q = (torch.randn(r, n, H, D, device="cuda", generator=g)).bfloat16()
        self.w = torch.randn(r, n, H, device="cuda", generator=g)
        self.ape = torch.randn(KPOOL, D, device="cuda", generator=g) * 0.5
        self.topk_buf = torch.empty(
            sum(lens) + 64, WIDTH, dtype=torch.int32, device="cuda"
        )

    def pool_slot(self, req: int, pos: torch.Tensor) -> torch.Tensor:
        pool = pos // KPOOL
        page = self.block_table[req].long()[pool // PAGE]
        slot = page * PAGE + pool % PAGE
        return torch.where(pos % KPOOL == KPOOL - 1, slot, -1)

    def tail_slot(self, req: int, pos: torch.Tensor) -> torch.Tensor:
        return (req + 1) * self.ring + pos % self.ring

    def cache_pools(self, req: int, num_pools: int):
        """The cache's (value bytes, scales) of the request's first pools."""
        flat = self.kv_cache.view(self.kv_cache.shape[0], -1)
        pools = torch.arange(num_pools, device="cuda")
        page = self.block_table[req].long()[pools // PAGE]
        off = pools % PAGE
        vals = flat[:, : PAGE * D].reshape(-1, PAGE, D)[page, off]
        scales = flat[:, PAGE * D :].contiguous().view(torch.float32)[page, off]
        return vals, scales

    def queries(self, req: int, pos: torch.Tensor):
        """(q e4m3 [n, H, D], weights fp32 [n, H]) as Indexer.forward builds
        them (fused FWHT + quant, Q scale folded into the weights)."""
        from vllm.models.glm5next.nvidia.ops.kpool_compress import fwht128_quant_fp8

        q = self.q[req, pos].reshape(-1, D).contiguous()
        q_fp8, q_scale = fwht128_quant_fp8(q)
        q_fp8 = q_fp8.view(-1, H, D)
        w = self.w[req, pos] * q_scale.view(-1, H) * (SOFTMAX_SCALE * H**-0.5)
        return q_fp8, w


def _call_indexer(run: _Run, meta: dict, hidden_rows: int, q, k, w, gate, pos):
    from vllm.models.glm5next.nvidia.sparse_indexer import sparse_attn_indexer_kpool

    return sparse_attn_indexer_kpool(
        torch.empty(hidden_rows, 1, device="cuda"),
        "idx",
        run.kv_cache,
        q,
        None,
        k,
        w,
        128,
        "ue8m0",
        TOPK,
        D,
        max(run.total) // KPOOL + PAGE,
        sum(n // KPOOL + 1 for n in run.total),
        run.topk_buf,
        False,
        False,
        gate,
        run.ape,
        KPOOL,
        pos,
        run.tail_cache,
        "tail",
        "auto",
    )


@pytest.fixture
def forward_meta(monkeypatch):
    from vllm.models.glm5next.nvidia import sparse_indexer
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        is_workspace_manager_initialized,
    )

    if not is_workspace_manager_initialized():
        init_workspace_manager(torch.device("cuda"))
    holder: dict = {}
    monkeypatch.setattr(
        sparse_indexer,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=holder["meta"]),
    )
    return holder


def _metadata(**kw):
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata

    base = dict(
        seq_lens=torch.empty(0, device="cuda"),
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=0,
        num_prefill_tokens=0,
    )
    base.update(kw)
    return DeepseekV32IndexerMetadata(**base)


def _check_row(
    run: _Run,
    req: int,
    pos: int,
    out_row: torch.Tensor,
    q: torch.Tensor,
    w: torch.Tensor,
    stats: dict,
) -> None:
    seq_len = pos + 1
    num_pools = seq_len // KPOOL
    toks = out_row[out_row >= 0].long()
    assert toks.unique().numel() == toks.numel(), "duplicate token ids"
    tail_start = num_pools * KPOOL
    pool_toks = toks[toks < tail_start]
    tail = set(toks[toks >= tail_start].tolist())
    assert tail == set(range(tail_start, seq_len)), (req, pos, sorted(tail))
    # Selected tokens come in whole pools.
    pools = pool_toks.div(KPOOL, rounding_mode="floor").unique()
    assert pools.numel() * KPOOL == pool_toks.numel(), "partial pool selected"
    # Indices form a prefix of the row (the attention reads up to -1).
    n_valid = int((out_row >= 0).sum())
    assert (out_row[:n_valid] >= 0).all()
    if num_pools == 0:
        assert pools.numel() == 0
        return
    vals, scales = run.cache_pools(req, num_pools)
    logits = ref.pool_logits(q[None], w[None], vals, scales)[0]
    ok, why = ref.selection_ok(logits, pools, num_pools, SELECT, tol=1e-4)
    assert ok, f"req {req} pos {pos}: {why}"
    # Same check against keys quantized by the pure torch reference.
    k_tok = run.k[req, : num_pools * KPOOL].view(num_pools, KPOOL, D)
    g_tok = run.gate[req, : num_pools * KPOOL].view(num_pools, KPOOL, D)
    ref_vals, ref_scales = ref.pool_compress(k_tok, g_tok, run.ape)
    stats["bytes"] += vals.numel()
    stats["byte_mismatch"] += int((vals != ref_vals).sum())
    ref_logits = ref.pool_logits(q[None], w[None], ref_vals, ref_scales)[0]
    ok, why = ref.selection_ok(ref_logits, pools, num_pools, SELECT, tol=1e-2)
    assert ok, f"req {req} pos {pos} (torch-quantized keys): {why}"
    if num_pools > SELECT:
        want = ref_logits.topk(SELECT).indices
        same = torch.isin(pools.to(want.device), want).sum().item()
        stats["sel"] += SELECT
        stats["sel_same"] += same
    stats["rows"] += 1


def _prefill(run: _Run, forward_meta, stats: dict, sample: int) -> None:
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerPrefillChunkMetadata,
        DeepseekV32IndexerPrefillMetadata,
    )

    r = len(run.lens)
    pos = [torch.arange(n, device="cuda") for n in run.lens]
    slot = torch.cat([run.pool_slot(i, p) for i, p in enumerate(pos)])
    tslot = torch.cat([run.tail_slot(i, p) for i, p in enumerate(pos)])
    pools = [n // KPOOL for n in run.lens]
    cu = torch.tensor([0] + pools, device="cuda").cumsum(0).int()
    ks = torch.cat([torch.full_like(p, int(cu[i])) for i, p in enumerate(pos)])
    ke = torch.cat([int(cu[i]) + (p + 1) // KPOOL for i, p in enumerate(pos)])
    t = sum(run.lens)
    chunk = DeepseekV32IndexerPrefillChunkMetadata(
        block_table=run.block_table,
        cu_seqlen_ks=ks.int(),
        cu_seqlen_ke=ke.int(),
        cu_seq_lens=cu,
        token_to_seq=torch.repeat_interleave(
            torch.arange(r, device="cuda"), torch.tensor(pools, device="cuda")
        ).int(),
        total_seq_lens=int(cu[-1]),
        max_seqlen_k=max(pools),
        token_start=0,
        token_end=t,
        num_reqs=r,
        local_cu_seq_lens=cu,
        local_total_seq_lens=int(cu[-1]),
        max_local_total_seq_lens=int(cu[-1]),
    )
    forward_meta["meta"] = {
        "idx": _metadata(
            max_seq_len=max(run.lens),
            slot_mapping=slot,
            num_prefills=r,
            num_prefill_tokens=t,
            prefill=DeepseekV32IndexerPrefillMetadata(
                chunks=[chunk], max_prefill_seq_len=max(run.lens)
            ),
        ),
        "tail": _metadata(max_seq_len=max(run.lens), slot_mapping=tslot),
    }
    qs, ws = zip(*(run.queries(i, p) for i, p in enumerate(pos)))
    q, w = torch.cat(qs), torch.cat(ws)
    k = torch.cat([run.k[i, : n] for i, n in enumerate(run.lens)])
    gate = torch.cat([run.gate[i, : n] for i, n in enumerate(run.lens)])
    out = _call_indexer(run, forward_meta["meta"], t, q, k, w, gate, torch.cat(pos))
    g = torch.Generator().manual_seed(0)
    row0 = 0
    for i, n in enumerate(run.lens):
        picks = {0, 1, 2, 3, 4, 7, n - 1, n - 2, n - 3, n - 4}
        picks |= set(torch.randint(0, n, (sample,), generator=g).tolist())
        for p in sorted(x for x in picks if 0 <= x < n):
            row = row0 + p
            _check_row(run, i, p, out[row], q[row], w[row], stats)
        row0 += n


def _decode_step(
    run: _Run, forward_meta, step: int, next_n: int, stats: dict
) -> None:
    """One uniform decode step: `next_n` tokens per request (MTP verify when
    > 1, native [B, next_n] rows with per-row context lengths)."""
    from vllm.v1.attention.backends.mla.indexer import (
        DeepSeekV32IndexerDecodeMetadata,
    )

    r = len(run.lens)
    offs = torch.arange(next_n, device="cuda")
    pos = torch.tensor(run.lens, device="cuda")[:, None] + step * next_n + offs
    flat_pos = pos.reshape(-1)
    slot = torch.cat([run.pool_slot(i, pos[i]) for i in range(r)])
    tslot = torch.cat([run.tail_slot(i, pos[i]) for i in range(r)])
    lens = torch.full((r,), next_n, dtype=torch.int32, device="cuda")
    decode = DeepSeekV32IndexerDecodeMetadata(
        block_table=run.block_table,
        seq_lens=((pos + 1) // KPOOL).int(),
        decode_lens=lens,
        requires_padding=False,
        schedule_metadata=torch.empty(0, dtype=torch.int32, device="cuda"),
        per_req_decode_lens=lens,
        decode_is_uniform=True,
        write_max_decode_len=next_n,
    )
    max_len = int(pos.max()) + 1
    n = r * next_n
    forward_meta["meta"] = {
        "idx": _metadata(
            max_seq_len=max_len,
            slot_mapping=slot,
            num_decodes=r,
            num_decode_tokens=n,
            decode=decode,
        ),
        "tail": _metadata(max_seq_len=max_len, slot_mapping=tslot),
    }
    qs, ws = zip(*(run.queries(i, pos[i]) for i in range(r)))
    q, w = torch.cat(qs), torch.cat(ws)
    k = torch.cat([run.k[i, pos[i]] for i in range(r)])
    gate = torch.cat([run.gate[i, pos[i]] for i in range(r)])
    out = _call_indexer(run, forward_meta["meta"], n, q, k, w, gate, flat_pos)
    for row in range(n):
        i = row // next_n
        _check_row(run, i, int(flat_pos[row]), out[row], q[row], w[row], stats)


@pytest.mark.parametrize("next_n", [1, 2])
@pytest.mark.parametrize(
    "lens,sample",
    [
        ([1000, 37, 2040], 16),  # <= 2048 tokens: the causal short paths
        ([2500, 37, 6000], 24),  # 37 selects all its pools, the rest 512
        ([100, 3000, 8709, 20001], 24),  # mixed, two contexts past 8192
        ([33000], 12),  # one long context
    ],
)
def test_sm8x_indexer_prefill_then_decode(
    forward_meta, lens, sample, next_n
) -> None:
    steps = 6
    # The tail ring holds a pool plus the drafts (Glm5NextTailCache).
    ring = KPOOL * (1 if next_n == 1 else 2)
    run = _Run(lens, steps * next_n, ring, seed=sum(lens))
    stats = dict(rows=0, bytes=0, byte_mismatch=0, sel=0, sel_same=0)
    _prefill(run, forward_meta, stats, sample)
    for step in range(steps):
        _decode_step(run, forward_meta, step, next_n, stats)
    assert stats["byte_mismatch"] <= 1e-3 * max(stats["bytes"], 1)
    if stats["sel"]:
        # Rare fp8 rounding flips may swap near-tied pools, nothing more.
        assert stats["sel_same"] >= 0.995 * stats["sel"], stats
    print(f"\n{lens} next_n={next_n}: {stats}")


def test_sm8x_indexer_constructs_without_deep_gemm() -> None:
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.models.glm5next.nvidia.sparse_indexer import SparseAttnIndexerKpool

    with set_current_vllm_config(VllmConfig()):
        op = SparseAttnIndexerKpool(
            k_cache=None,
            quant_block_size=128,
            scale_fmt="ue8m0",
            topk_tokens=TOPK,
            head_dim=D,
            max_pool_len=4096,
            max_total_seq_len=8192,
            topk_indices_buffer=torch.empty(
                8, WIDTH, dtype=torch.int32, device="cuda"
            ),
        )
    assert op.topk_backend == "auto"
