# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Torch reference of the glm5next kpool indexer math (SM8x tests).

Everything here is plain torch so it can check the Triton kernels:
Hadamard-128, block-128 ue8m0 fp8 quantization, softmax(gate + ape) key
pooling, the weighted relu(q . k) pool logits and the pool top-k with the
always-selected incomplete tail.
"""

import torch

FP8 = torch.float8_e4m3fn
HEAD_DIM = 128
INV_SQRT_128 = 0.08838834764831845


def hadamard128(x: torch.Tensor) -> torch.Tensor:
    """FWHT over the last dim (128), in the kernels' butterfly order, fp32,
    scaled by 1/sqrt(128)."""
    assert x.shape[-1] == HEAD_DIM and x.dtype == torch.float32
    lead = x.shape[:-1]
    for stride in (1, 2, 4, 8, 16, 32, 64):
        v = x.reshape(*lead, HEAD_DIM // (2 * stride), 2, stride)
        a, b = v[..., 0, :], v[..., 1, :]
        x = torch.stack([a + b, a - b], dim=-2).reshape(*lead, HEAD_DIM)
    return x * INV_SQRT_128


def quant_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row absmax fp8 quant with a power-of-two scale.

    Returns (e4m3 bytes uint8 [..., 128], scale fp32 [...]).
    """
    absmax = x.abs().amax(dim=-1).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(absmax * (1.0 / 448.0))))
    y = (x / scale[..., None]).clamp(-448.0, 448.0)
    return y.to(FP8).view(torch.uint8), scale


def fwht_quant(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`fwht128_quant_fp8` reference: bf16 [R, 128] -> (bytes, scale [R])."""
    x = hadamard128(q.float()).to(torch.bfloat16).float()
    return quant_rows(x)


def pool_compress(
    k: torch.Tensor, gate: torch.Tensor, ape: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """softmax(gate + ape) pooled key -> Hadamard -> fp8.

    k, gate: bf16 [P, kpool, 128]; ape fp32 [kpool, 128].
    Returns (bytes uint8 [P, 128], scale fp32 [P]).
    """
    score = gate.float() + ape[None]
    prob = torch.softmax(score, dim=1)
    x = (k.float() * prob).sum(dim=1).to(torch.bfloat16).float()
    x = hadamard128(x).to(torch.bfloat16).float()
    return quant_rows(x)


def decode_bytes(b: torch.Tensor) -> torch.Tensor:
    return b.view(FP8).to(torch.float64)


def pool_logits(
    q_bytes: torch.Tensor,
    weights: torch.Tensor,
    k_bytes: torch.Tensor,
    k_scale: torch.Tensor,
) -> torch.Tensor:
    """sum_h w[m, h] * relu(q[m, h] . k[n]) * k_scale[n], fp64 [M, N]."""
    q = decode_bytes(q_bytes)  # [M, H, D]
    k = decode_bytes(k_bytes)  # [N, D]
    s = torch.einsum("mhd,nd->mhn", q, k).relu()
    s = (s * weights.double()[:, :, None]).sum(dim=1)
    return s * k_scale.double()[None, :]


def selection_ok(
    logits: torch.Tensor,
    selected: torch.Tensor,
    num_pools: int,
    k: int,
    tol: float,
) -> tuple[bool, str]:
    """Whether `selected` (pool ids, -1 padded) is a valid top-k of
    `logits[:num_pools]` allowing ties within `tol` (relative to the k-th
    value)."""
    sel = selected[selected >= 0].long()
    want = min(k, num_pools)
    if sel.numel() != want:
        return False, f"selected {sel.numel()} pools, want {want}"
    if sel.unique().numel() != sel.numel():
        return False, "duplicate pool ids"
    if (sel >= num_pools).any():
        return False, "pool id past the context"
    if want == num_pools:
        return True, ""
    row = logits[:num_pools]
    mask = torch.zeros(num_pools, dtype=torch.bool, device=row.device)
    mask[sel] = True
    min_sel = row[mask].min()
    max_rest = row[~mask].max()
    slack = tol * max(abs(float(min_sel)), 1e-30)
    if float(max_rest) > float(min_sel) + slack:
        return False, f"unselected {float(max_rest)!r} > selected {float(min_sel)!r}"
    return True, ""


def expected_tokens(selected_pools: torch.Tensor, seq_len: int, kpool: int) -> set:
    """Token ids the indexer must emit: the selected pools' tokens plus the
    incomplete tail [num_pools * kpool, seq_len)."""
    pools = selected_pools[selected_pools >= 0].long().tolist()
    toks = {p * kpool + o for p in pools for o in range(kpool)}
    tail_start = (seq_len // kpool) * kpool
    toks.update(range(tail_start, seq_len))
    return toks
