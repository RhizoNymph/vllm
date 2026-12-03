# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM8x (no DeepGEMM, no hardware fp8) indexer MQA logits kernels match the
fp64 torch reference on the e4m3 bytes, for prefill (compressed, ragged
rows) and paged decode."""

import pytest
import torch

from vllm.platforms import current_platform

from . import sm8x_indexer_ref as ref

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Triton logits kernels run on CUDA"
)

H, D = 32, 128


def _rand_bytes(shape, g) -> torch.Tensor:
    """Random finite e4m3 bytes with an indexer-like spread (|x| <= 448)."""
    x = torch.randn(*shape, device="cuda", generator=g) * 64
    return x.clamp(-448, 448).to(ref.FP8).view(torch.uint8)


def _assert_logits_close(got: torch.Tensor, want: torch.Tensor) -> None:
    assert got.shape == want.shape
    if want.numel() == 0:
        return
    scale = want.abs().max().clamp_min(1e-30)
    torch.testing.assert_close(got.double(), want, rtol=1e-5, atol=float(scale) * 1e-6)


@pytest.mark.parametrize(
    "ctx_lens",
    [
        [1],  # single pool
        [37, 5],
        [3000, 1, 777],
        [8193],
    ],
)
@pytest.mark.parametrize("rows_per_req", [1, 7, 130])
def test_prefill_logits_match_reference(ctx_lens, rows_per_req) -> None:
    """Each request contributes its last `rows_per_req` query rows; row r of
    request i sees pools [start_i, start_i + (pos_r + 1) // 4)."""
    from vllm.models.glm5next.nvidia.ops.sm8x_mqa_logits import sm8x_mqa_logits

    g = torch.Generator(device="cuda").manual_seed(sum(ctx_lens) + rows_per_req)
    kpool = 4
    pools = [max(1, c // kpool) for c in ctx_lens]
    starts = torch.tensor([0] + pools, device="cuda").cumsum(0)
    n = int(starts[-1])
    k = _rand_bytes((n, D), g)
    k_scale = torch.rand(n, device="cuda", generator=g) * 1e-2 + 1e-4
    ks, ke = [], []
    for i, p in enumerate(pools):
        tokens = p * kpool + kpool - 1
        pos = torch.arange(tokens - rows_per_req, tokens).clamp_min(0)
        ks += [int(starts[i])] * len(pos)
        ke += (int(starts[i]) + (pos + 1) // kpool).tolist()
    m = len(ks)
    ks_t = torch.tensor(ks, dtype=torch.int32, device="cuda")
    ke_t = torch.tensor(ke, dtype=torch.int32, device="cuda")
    q = _rand_bytes((m, H, D), g)
    w = torch.randn(m, H, device="cuda", generator=g)
    max_k = int((ke_t - ks_t).max())

    got = sm8x_mqa_logits(
        q.view(ref.FP8), k.view(ref.FP8), k_scale, w, ks_t, ke_t, max_k
    )
    assert got.shape == (m, max_k) and got.dtype == torch.float32
    full = ref.pool_logits(q, w, k, k_scale)
    for r in range(m):
        a, b = ks[r], ke[r]
        _assert_logits_close(got[r, : b - a], full[r, a:b])


@pytest.mark.parametrize("page", [32, 64])
@pytest.mark.parametrize("next_n,per_row_ctx", [(1, False), (2, False), (2, True)])
def test_paged_decode_logits_match_reference(page, next_n, per_row_ctx) -> None:
    from vllm.models.glm5next.nvidia.ops.sm8x_mqa_logits import (
        sm8x_paged_mqa_logits,
    )

    g = torch.Generator(device="cuda").manual_seed(page * 10 + next_n)
    ctx = [2, page, page + 1, 3 * page - 1, 2048, 8191]
    b = len(ctx)
    max_pools = 8192
    max_blocks = max_pools // page
    num_blocks = b * max_blocks + 3
    cache = torch.randint(
        0,
        256,
        (num_blocks, page, D + 4),
        dtype=torch.uint8,
        device="cuda",
        generator=g,
    )
    # Valid fp32 scales in each page's scale region; finite values elsewhere.
    flat = cache.view(num_blocks, -1)
    flat[:, : page * D] = _rand_bytes((num_blocks, page * D), g)
    scales = torch.rand(num_blocks, page, device="cuda", generator=g) + 0.5
    flat[:, page * D :] = scales.view(torch.uint8).view(num_blocks, -1)
    perm = torch.randperm(num_blocks, device="cuda", generator=g)[: b * max_blocks]
    block_tables = perm.view(b, max_blocks).int()
    q = _rand_bytes((b, next_n, H, D), g)
    w = torch.randn(b * next_n, H, device="cuda", generator=g)
    ctx_t = torch.tensor(ctx, dtype=torch.int32, device="cuda")
    if per_row_ctx:
        lens = ctx_t[:, None] - next_n + 1 + torch.arange(next_n, device="cuda")
        context_lens = lens.clamp_min(0).int()
    else:
        context_lens = ctx_t[:, None]

    got = sm8x_paged_mqa_logits(
        q.view(ref.FP8),
        cache[:, :, None, :],
        w,
        context_lens,
        block_tables,
        max_pools,
    )
    assert got.shape == (b * next_n, max_pools) and got.dtype == torch.float32
    vals = flat[:, : page * D].reshape(num_blocks, page, D)
    for i in range(b):
        n_pages = -(-ctx[i] // page)
        pages = block_tables[i, :n_pages].long()
        k = vals[pages].reshape(-1, D)
        k_scale = scales[pages].reshape(-1)
        full = ref.pool_logits(q[i], w[i * next_n : (i + 1) * next_n], k, k_scale)
        for j in range(next_n):
            row_ctx = ctx[i] - next_n + 1 + j
            _assert_logits_close(got[i * next_n + j, :row_ctx], full[j, :row_ctx])
