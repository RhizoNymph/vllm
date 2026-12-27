# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the SM8x Triton sparse MLA backend (TRITON_MLA_SPARSE).

* Selection: on compute capability 8.x the CUDA platform offers
  TRITON_MLA_SPARSE and it is the first sparse MLA backend that validates for
  GLM-5.3-Flash's NoPE-512 bf16 cache; it is rejected elsewhere.
* Numerics (CUDA): `forward_mqa` (logical top-k -> physical rows -> Triton
  kernels) against a straightforward torch reference of sparse MLA: gather the
  selected latent rows, softmax(q . k * scale), . v, where v is the first
  kv_lora_rank columns of the row. Shapes follow GLM-5.3-Flash: 64 heads,
  512 latent, top-k 2048 tokens (512 pools of 4) plus the 3-token pool tail,
  a 2176-wide top-k buffer, paged and interleaved cache blocks.
"""

import math
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backends.mla.triton_mla_sparse import (
    TritonMLASparseBackend,
    TritonMLASparseImpl,
    plan_decode,
)

SM80 = DeviceCapability(major=8, minor=0)
SM86 = DeviceCapability(major=8, minor=6)
SM89 = DeviceCapability(major=8, minor=9)
SM90 = DeviceCapability(major=9, minor=0)
SM100 = DeviceCapability(major=10, minor=0)

NUM_HEADS = 64
KV_LORA_RANK = 512
TOPK = 2048
KPOOL = 4
WIDTH = 2176  # round_up(TOPK + KPOOL - 1, 128), get_sparse_topk_buffer_width
BLOCK_SIZE = 64
SCALE = 256**-0.5


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------


def _validate(
    capability: DeviceCapability,
    head_size: int = 512,
    kv_cache_dtype: str = "auto",
    use_sparse: bool = True,
    has_sink: bool = False,
) -> list[str]:
    return TritonMLASparseBackend.validate_configuration(
        head_size=head_size,
        dtype=torch.bfloat16,
        kv_cache_dtype=kv_cache_dtype,
        block_size=64,
        use_mla=True,
        has_sink=has_sink,
        use_sparse=use_sparse,
        use_mm_prefix=False,
        use_per_head_quant_scales=False,
        device_capability=capability,
        attn_type="decoder",
    )


def _mla_priorities(capability: DeviceCapability, head_size: int = 512):
    try:
        from vllm.platforms.cuda import _get_backend_priorities
    except ImportError as e:  # pragma: no cover - depends on host
        pytest.skip(f"CUDA platform unavailable on this host: {e}")
    return _get_backend_priorities(
        use_mla=True,
        device_capability=capability,
        num_heads=NUM_HEADS,
        kv_cache_dtype="auto",
        head_size=head_size,
    )


@pytest.mark.parametrize("capability", [SM80, SM86, SM89], ids=["sm80", "sm86", "sm89"])
@pytest.mark.parametrize("head_size", [512, 576])
@pytest.mark.parametrize("kv_cache_dtype", ["auto", "bfloat16", "float16"])
def test_accepts_sm8x_unquantized(capability, head_size, kv_cache_dtype):
    assert _validate(capability, head_size, kv_cache_dtype) == []


@pytest.mark.parametrize("capability", [SM90, SM100], ids=["sm90", "sm100"])
def test_rejects_other_capabilities(capability):
    assert "compute capability not supported" in _validate(capability)


@pytest.mark.parametrize("kv_cache_dtype", ["fp8", "fp8_e4m3", "fp8_ds_mla"])
def test_rejects_quantized_cache(kv_cache_dtype):
    assert "kv_cache_dtype not supported" in _validate(SM86, 512, kv_cache_dtype)


def test_rejects_dense_and_sinks():
    assert "non-sparse not supported" in _validate(SM86, use_sparse=False)
    assert _validate(SM86, has_sink=True)


def test_rejects_unsupported_head_size():
    assert "head_size not supported" in _validate(SM86, head_size=128)


@pytest.mark.parametrize("head_size", [512, 576])
def test_sm86_selects_triton_mla_sparse(head_size):
    """The selector takes the first candidate without rejection reasons; on
    SM86 every other sparse MLA backend is gated to SM90+."""
    from vllm.config import VllmConfig, set_current_vllm_config

    priorities = _mla_priorities(SM86, head_size)
    names = [b.name for b in priorities]
    assert "TRITON_MLA_SPARSE" in names, names

    def reasons(backend):
        backend_cls = backend.get_class()
        return backend_cls.validate_configuration(
            head_size=head_size,
            dtype=torch.bfloat16,
            kv_cache_dtype="auto",
            block_size=64,
            use_mla=True,
            has_sink=False,
            use_sparse=True,
            use_mm_prefix=False,
            use_per_head_quant_scales=False,
            device_capability=SM86,
            attn_type="decoder",
        )

    with set_current_vllm_config(VllmConfig()):
        selected = []
        for backend in priorities:
            try:
                ok = not reasons(backend)
            except ImportError:
                continue  # backend's kernel package missing on this host
            if ok:
                selected.append(backend.name)
    assert selected and selected[0] == "TRITON_MLA_SPARSE", selected


@pytest.mark.parametrize("capability", [SM90, SM100], ids=["sm90", "sm100"])
def test_other_capabilities_do_not_list_triton_mla_sparse(capability):
    names = [b.name for b in _mla_priorities(capability)]
    assert "TRITON_MLA_SPARSE" not in names, names


def test_registry_resolves_backend():
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    assert AttentionBackendEnum.TRITON_MLA_SPARSE.get_class() is TritonMLASparseBackend
    assert TritonMLASparseBackend.get_name() == "TRITON_MLA_SPARSE"


# --------------------------------------------------------------------------
# Split heuristic (shape-only, so CUDA graphs stay valid)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("head_dim", [512, 576])
@pytest.mark.parametrize("num_tokens", [1, 2, 4, 8, 16, 64, 256, 1024])
def test_decode_plan_bounds(num_tokens, head_dim):
    plan = plan_decode(num_tokens, NUM_HEADS, head_dim, WIDTH, num_sms=82)
    assert 1 <= plan.num_splits <= 32
    # Enough KV rows per split to amortize the reduce.
    assert math.ceil(WIDTH / plan.num_splits) >= 64
    # One launch about fills the GPU, never several waves of splits.
    programs = num_tokens * math.ceil(NUM_HEADS / plan.launch.block_h)
    assert plan.num_splits == 1 or programs * plan.num_splits <= 82
    if head_dim > 512:
        # 576 pads to 1024 columns: only the small tiles fit SM86 smem, and
        # the split-K reduce needs a power-of-two row, so it runs single pass.
        assert (plan.launch.block_h, plan.launch.block_k) == (16, 16)
        assert plan.num_splits == 1


def test_decode_plan_shrinks_with_batch():
    counts = [
        plan_decode(n, NUM_HEADS, 512, WIDTH, num_sms=82).num_splits
        for n in (1, 8, 64, 512)
    ]
    assert counts == sorted(counts, reverse=True)
    assert counts[0] > 1 and counts[-1] == 1


# --------------------------------------------------------------------------
# Numerics against a torch reference (CUDA)
# --------------------------------------------------------------------------

requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Triton sparse MLA kernels need CUDA"
)


@dataclass(frozen=True)
class Req:
    seq_len: int  # tokens in the cache after this step
    query_len: int  # tokens of this step (the last query_len positions)


def _indexer_row(
    position: int, gen: torch.Generator, *, shuffle: bool = True
) -> list[int]:
    """One logical top-k row as the kpool indexer writes it (2176 wide).

    Columns [0, TOPK): the selected complete pools expanded to tokens (-1 for
    unselected pool slots); columns [TOPK, TOPK + tail): the trailing incomplete
    pool; -1 after.
    """
    ctx = position + 1
    num_pools = ctx // KPOOL
    tail = ctx % KPOOL
    max_pools = TOPK // KPOOL
    if num_pools <= max_pools:
        pools = list(range(num_pools))
    else:
        pools = torch.randperm(num_pools, generator=gen)[:max_pools].tolist()
    if shuffle:
        order = torch.randperm(len(pools), generator=gen).tolist()
        pools = [pools[i] for i in order]
    row = [-1] * WIDTH
    for g, pool in enumerate(pools):
        for o in range(KPOOL):
            row[g * KPOOL + o] = pool * KPOOL + o
    for o in range(tail):
        row[TOPK + o] = num_pools * KPOOL + o
    return row


@dataclass
class Batch:
    q: torch.Tensor  # [T, H, D] bf16
    kv_cache: torch.Tensor  # [num_blocks, BLOCK_SIZE, D] bf16 view, strided blocks
    logical_topk: torch.Tensor  # [T, WIDTH] int32
    req_id_per_token: torch.Tensor  # [T] int32
    block_table: torch.Tensor  # [R, max_blocks] int32
    num_decode_tokens: int


def _make_batch(
    reqs: list[Req], head_dim: int, num_decode_tokens: int, seed: int
) -> Batch:
    gen = torch.Generator().manual_seed(seed)
    device = torch.device("cuda")
    max_blocks = max(math.ceil(r.seq_len / BLOCK_SIZE) for r in reqs)
    total_blocks = sum(math.ceil(r.seq_len / BLOCK_SIZE) for r in reqs) + 3
    # Interleave another layer's pages between blocks: stride is 2 blocks.
    backing = torch.randn(
        total_blocks, 2 * BLOCK_SIZE, head_dim, generator=gen, dtype=torch.float32
    ).to(device=device, dtype=torch.bfloat16)
    kv_cache = backing[:, :BLOCK_SIZE]
    perm = torch.randperm(total_blocks, generator=gen).tolist()
    block_table = torch.full((len(reqs), max_blocks), -1, dtype=torch.int32)
    next_block = 0
    rows, req_ids = [], []
    for r_idx, req in enumerate(reqs):
        n_blocks = math.ceil(req.seq_len / BLOCK_SIZE)
        block_table[r_idx, :n_blocks] = torch.tensor(
            perm[next_block : next_block + n_blocks], dtype=torch.int32
        )
        next_block += n_blocks
        for pos in range(req.seq_len - req.query_len, req.seq_len):
            rows.append(_indexer_row(pos, gen))
            req_ids.append(r_idx)
    num_tokens = len(rows)
    q = torch.randn(num_tokens, NUM_HEADS, head_dim, generator=gen).to(
        device=device, dtype=torch.bfloat16
    )
    return Batch(
        q=q,
        kv_cache=kv_cache,
        logical_topk=torch.tensor(rows, dtype=torch.int32, device=device),
        req_id_per_token=torch.tensor(req_ids, dtype=torch.int32, device=device),
        block_table=block_table.to(device),
        num_decode_tokens=num_decode_tokens,
    )


def _reference(batch: Batch, scale: float) -> torch.Tensor:
    """softmax(q . k * scale) . v over each token's selected rows, in fp32."""
    num_tokens, num_heads, head_dim = batch.q.shape
    block_stride_rows = batch.kv_cache.stride(0) // head_dim
    flat = batch.kv_cache.as_strided(
        ((batch.kv_cache.shape[0] - 1) * block_stride_rows + BLOCK_SIZE, head_dim),
        (head_dim, 1),
    )
    out = torch.empty(
        num_tokens, num_heads, KV_LORA_RANK, dtype=torch.float32, device=flat.device
    )
    for t in range(num_tokens):
        tok = batch.logical_topk[t]
        tok = tok[tok >= 0].long()
        blocks = batch.block_table[batch.req_id_per_token[t].long(), tok // BLOCK_SIZE]
        slots = blocks.long() * block_stride_rows + tok % BLOCK_SIZE
        k = flat[slots].float()  # [n, D]
        v = k[:, :KV_LORA_RANK]
        scores = batch.q[t].float() @ k.T * scale  # [H, n]
        out[t] = torch.softmax(scores, dim=-1) @ v
    return out


def _make_impl(head_dim: int, max_tokens: int) -> TritonMLASparseImpl:
    impl = object.__new__(TritonMLASparseImpl)
    impl.num_heads = NUM_HEADS
    impl.head_size = head_dim
    impl.scale = SCALE
    impl.kv_lora_rank = KV_LORA_RANK
    impl.qk_rope_head_dim = head_dim - KV_LORA_RANK
    impl.kv_cache_dtype = "auto"
    impl.dcp_world_size = 1
    impl.index_group = None
    # No index group: convert per layer, as for a token-sharded batch.
    impl.group_conversion_decode_only = True
    buffer = torch.full((max_tokens, WIDTH), -1, dtype=torch.int32, device="cuda")
    impl.init_topk_indices_buffer(None, buffer)
    impl.init_triton_state(max_tokens, WIDTH, buffer.device)
    return impl


def _run(impl: TritonMLASparseImpl, batch: Batch, split_q: bool) -> torch.Tensor:
    num_tokens = batch.q.shape[0]
    assert impl.topk_indices_buffer is not None
    impl.topk_indices_buffer[:num_tokens] = batch.logical_topk
    meta = SimpleNamespace(
        topk_start=0,
        num_decode_tokens=batch.num_decode_tokens,
        block_size=BLOCK_SIZE,
        req_id_per_token=batch.req_id_per_token,
        block_table=batch.block_table,
        cp_kv_cache_interleave_size=1,
        kv_gathered=False,
    )
    if split_q:
        q = (batch.q[..., :KV_LORA_RANK], batch.q[..., KV_LORA_RANK:])
    else:
        q = batch.q
    out, lse = impl.forward_mqa(q, batch.kv_cache, meta, layer=None)  # type: ignore[arg-type]
    assert lse is None
    return out


def _compare(name: str, out: torch.Tensor, ref: torch.Tensor) -> None:
    assert out.shape == ref.shape and out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    diff = (out.float() - ref).abs()
    max_abs = diff.max().item()
    max_rel = (diff / ref.abs().clamp_min(1e-2)).max().item()
    print(f"[{name}] max_abs={max_abs:.3e} max_rel={max_rel:.3e}")
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)


DECODE_REQS = [
    Req(1, 1),
    Req(37, 1),
    Req(2048, 1),
    Req(2049, 1),
    Req(2051, 1),
    Req(5003, 1),
    Req(9000, 1),
]


@requires_cuda
@pytest.mark.parametrize("split_q", [True, False], ids=["tuple_q", "fused_q"])
def test_decode_matches_reference(split_q):
    batch = _make_batch(DECODE_REQS, KV_LORA_RANK, len(DECODE_REQS), seed=0)
    impl = _make_impl(KV_LORA_RANK, 64)
    out = _run(impl, batch, split_q)
    _compare("decode", out, _reference(batch, SCALE))


@requires_cuda
@pytest.mark.parametrize("context", [8192, 32768])
def test_decode_batch1_long_context(context):
    batch = _make_batch([Req(context, 1)], KV_LORA_RANK, 1, seed=context)
    impl = _make_impl(KV_LORA_RANK, 64)
    assert plan_decode(1, NUM_HEADS, KV_LORA_RANK, WIDTH, impl.num_sms).num_splits > 1
    out = _run(impl, batch, split_q=True)
    _compare(f"decode-b1-{context}", out, _reference(batch, SCALE))


@requires_cuda
def test_mtp_decode_matches_reference():
    """Spec-decode verification rows: several query tokens per request."""
    reqs = [Req(3000, 2), Req(40, 3), Req(2050, 2)]
    batch = _make_batch(reqs, KV_LORA_RANK, 7, seed=1)
    out = _run(_make_impl(KV_LORA_RANK, 64), batch, split_q=True)
    _compare("mtp-decode", out, _reference(batch, SCALE))


@requires_cuda
def test_prefill_matches_reference():
    """Sparse-MQA prefill rows: chunked long prefills, a short full prefill and
    a mixed batch with decodes in front (is_decode False -> prefill kernel)."""
    reqs = [
        Req(2100, 1),  # decode
        Req(700, 1),  # decode
        Req(3000, 128),  # chunk with 2872 tokens of context
        Req(700, 700),  # whole prefill, shorter than top-k
        Req(4100, 33),
    ]
    batch = _make_batch(reqs, KV_LORA_RANK, 2, seed=2)
    out = _run(_make_impl(KV_LORA_RANK, 1024), batch, split_q=True)
    _compare("prefill", out, _reference(batch, SCALE))


@requires_cuda
@pytest.mark.parametrize("phase", ["decode", "prefill"])
def test_rope_576_matches_reference(phase):
    """DeepSeek-style rope MLA: rows are latent 512 + rope 64, v is the latent."""
    if phase == "decode":
        reqs = [Req(37, 1), Req(2051, 1), Req(6000, 1)]
        num_decode = 3
    else:
        reqs = [Req(2500, 40), Req(300, 20)]
        num_decode = 0
    batch = _make_batch(reqs, KV_LORA_RANK + 64, num_decode, seed=3)
    out = _run(_make_impl(KV_LORA_RANK + 64, 128), batch, split_q=True)
    _compare(f"rope576-{phase}", out, _reference(batch, SCALE))
