# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The kpool / FWHT fp8 kernels run below SM89 (software e4m3 stores) and
write the same index-K cache format as the torch reference."""

import pytest
import torch

from vllm.platforms import current_platform

from . import sm8x_indexer_ref as ref

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Triton kpool kernels run on CUDA"
)

DIM, POOL, PAGE = 128, 4, 64


def _close_bytes(got: torch.Tensor, want: torch.Tensor, max_mismatch: float) -> None:
    """e4m3 bytes agree except for rare one-code rounding flips (the kernels'
    fp32 softmax / log2 differ from torch's in the last ulp)."""
    assert got.shape == want.shape and got.dtype == torch.uint8
    diff = got.view(ref.FP8).float() - want.view(ref.FP8).float()
    mism = diff != 0
    frac = mism.float().mean().item()
    assert frac <= max_mismatch, f"{frac:.2e} of the bytes differ"
    if mism.any():
        # A flip is one e4m3 step: at most 2^-3 relative.
        w = want.view(ref.FP8).float()[mism].abs()
        assert (diff[mism].abs() <= w * 0.125 + 2.0**-9).all()


@pytest.mark.parametrize("rows", [1, 33, 4096])
def test_fwht_quant_matches_reference(rows: int) -> None:
    from vllm.models.glm5next.nvidia.ops.kpool_compress import fwht128_quant_fp8

    g = torch.Generator(device="cuda").manual_seed(rows)
    q = (torch.randn(rows, DIM, device="cuda", generator=g) * 3).bfloat16()
    q[0, :5] = torch.tensor([1e-3, -500.0, 0.0, 7.0, -0.0]).bfloat16()
    got, scale = fwht128_quant_fp8(q)
    assert got.dtype == ref.FP8 and scale.shape == (rows, 1)
    want, want_scale = ref.fwht_quant(q)
    torch.testing.assert_close(scale.squeeze(1), want_scale, rtol=0, atol=0)
    _close_bytes(got.view(torch.uint8), want, max_mismatch=1e-3)


def _pool_inputs(n_pools: int, seed: int):
    g = torch.Generator(device="cuda").manual_seed(seed)
    k = (torch.randn(n_pools, POOL, DIM, device="cuda", generator=g) * 2).bfloat16()
    gate = (torch.randn(n_pools, POOL, DIM, device="cuda", generator=g) * 2).bfloat16()
    ape = torch.randn(POOL, DIM, device="cuda", generator=g)
    return k, gate, ape


def _read_cache(cache: torch.Tensor, slots: torch.Tensor):
    """(value bytes [n, 128], scales fp32 [n]) at flat pool `slots` of a
    block-flat cache (a page holds PAGE value rows, then PAGE fp32 scales)."""
    flat = cache.reshape(cache.shape[0], -1)
    page, off = slots // PAGE, slots % PAGE
    vals = flat.view(cache.shape[0], -1)[:, : PAGE * DIM].reshape(-1, PAGE, DIM)[
        page, off
    ]
    scales = flat[:, PAGE * DIM :].contiguous().view(torch.float32)[page, off]
    return vals, scales


def test_kpool_compress_writes_reference_cache_entries() -> None:
    from vllm.models.glm5next.nvidia.ops.kpool_compress import (
        kpool_compress_and_write_cache,
    )

    n_pools = 300
    k, gate, ape = _pool_inputs(n_pools, 0)
    blocks = 16
    cache = torch.zeros(blocks, PAGE, DIM + 4, dtype=torch.uint8, device="cuda")
    slots = torch.randperm(blocks * PAGE, device="cuda")[:n_pools]
    write_mask = torch.ones(n_pools, dtype=torch.bool, device="cuda")
    write_mask[::7] = False
    kpool_compress_and_write_cache(
        cache, k, gate, ape, slots, POOL, DIM, write_mask=write_mask
    )
    vals, scales = _read_cache(cache, slots)
    want, want_scale = ref.pool_compress(k, gate, ape)
    m = write_mask
    torch.testing.assert_close(scales[m], want_scale[m], rtol=0, atol=0)
    _close_bytes(vals[m], want[m], max_mismatch=5e-3)
    # Masked pools leave their slots untouched.
    assert (vals[~m] == 0).all() and (scales[~m] == 0).all()

    got_k, got_scale = kpool_compress_and_write_cache(
        cache,
        k,
        gate,
        ape,
        slots,
        POOL,
        DIM,
        return_compressed=True,
        write_cache=False,
    )
    assert got_k.dtype == ref.FP8
    torch.testing.assert_close(got_scale, want_scale, rtol=0, atol=0)
    _close_bytes(got_k.view(torch.uint8), want, max_mismatch=5e-3)


@pytest.mark.parametrize("next_n", [1, 3])
def test_kpool_decode_update_matches_reference(next_n: int) -> None:
    """Stream tokens through the batched decode update: each completed pool
    lands in the cache equal to the reference compression of its 4 tokens."""
    from vllm.models.glm5next.nvidia.ops.kpool_compress import (
        kpool_decode_update_and_maybe_write_cache_batched,
    )

    requests, steps = 3, 8
    tokens = steps * next_n
    g = torch.Generator(device="cuda").manual_seed(next_n)
    k = (torch.randn(requests, tokens, DIM, device="cuda", generator=g) * 2).bfloat16()
    gate = (
        torch.randn(requests, tokens, DIM, device="cuda", generator=g) * 2
    ).bfloat16()
    ape = torch.randn(POOL, DIM, device="cuda", generator=g)
    blocks = 8
    ring = POOL * 2 if next_n > 1 else POOL
    cache = torch.zeros(blocks, PAGE, DIM + 4, dtype=torch.uint8, device="cuda")
    tail = torch.zeros(blocks, 2, ring, DIM, dtype=torch.bfloat16, device="cuda")
    pos = torch.arange(tokens, device="cuda", dtype=torch.int32)[None].expand(
        requests, -1
    )
    owner = torch.arange(1, requests + 1, device="cuda", dtype=torch.int32)[:, None]
    tail_slot = owner * ring + pos % ring
    # Request r's pool p lives in page r + 1, row p.
    slot = torch.where(pos % POOL == POOL - 1, (owner + 1) * PAGE + pos // POOL, -1)
    for s in range(steps):
        cols = slice(s * next_n, (s + 1) * next_n)
        kpool_decode_update_and_maybe_write_cache_batched(
            cache,
            tail,
            tail_slot[:, cols].contiguous(),
            k[:, cols],
            gate[:, cols],
            ape,
            slot[:, cols].contiguous(),
            pos[:, cols].contiguous(),
            POOL,
            DIM,
        )
    n_pools = tokens // POOL
    slots = ((owner + 1) * PAGE + torch.arange(n_pools, device="cuda")).reshape(-1)
    vals, scales = _read_cache(cache, slots.long())
    want, want_scale = ref.pool_compress(
        k[:, : n_pools * POOL].reshape(-1, POOL, DIM),
        gate[:, : n_pools * POOL].reshape(-1, POOL, DIM),
        ape,
    )
    torch.testing.assert_close(scales, want_scale, rtol=0, atol=0)
    _close_bytes(vals, want, max_mismatch=5e-3)
