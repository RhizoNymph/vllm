# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Software fp8 e4m3 (``float8_e4m3fn``) codec for Triton kernels below SM89.

Triton refuses the ``fp8e4nv`` type before SM89, so on SM8x the glm5next
indexer kernels keep fp8 data as ``uint8`` bytes and convert with integer
ops:

- `e4m3_encode`: fp32 -> byte, bit-identical to torch's
  ``.to(torch.float8_e4m3fn)``: round to nearest even, finite overflow and
  +-inf saturate to +-448, NaN gives the NaN code with the input's sign.
  This is also what Triton's hardware cast (``cvt.rn.satfinite``) does on
  SM89+.
- `e4m3_decode_fp16_scaled`: byte -> fp16 holding ``x * 2^-8`` exactly for
  every finite code (the NaN codes decode to +-480 * 2^-8). Feeds fp16
  tensor-core dots; callers fold the 2^8 back into a scale.
- `e4m3_decode`: byte -> exact fp32 (NaN codes -> NaN).

The host wrappers (`encode_e4m3`, `decode_e4m3`, ...) exist for tests.
"""

from __future__ import annotations

import functools

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

@functools.cache
def needs_sw_fp8() -> bool:
    """Whether Triton kernels must use the software e4m3 codec (CUDA < SM89)."""
    return current_platform.is_cuda() and not current_platform.has_device_capability(
        89
    )


def fp8_kernel_view(t: torch.Tensor) -> torch.Tensor:
    """View an fp8 (or raw uint8) buffer as the dtype the Triton kernels take:
    uint8 bytes with the software codec, float8_e4m3fn otherwise."""
    return t.view(torch.uint8 if needs_sw_fp8() else torch.float8_e4m3fn)


@triton.jit
def e4m3_encode(x):
    """fp32 -> e4m3 byte (uint8), bit-identical to torch's saturating cast."""
    # The sign comes from the input: the clamp may canonicalize a NaN's sign.
    negative = x.to(tl.int32, bitcast=True) < 0
    x = tl.clamp(x, -448.0, 448.0, propagate_nan=tl.PropagateNan.ALL)
    a = x.to(tl.int32, bitcast=True) & 0x7FFFFFFF
    # Below 2^-6: the fp32 add rounds to a multiple of 2^-9 (RNE), leaving
    # the subnormal mantissa (0..8; 8 is the smallest normal) in the low bits.
    denorm = (a.to(tl.float32, bitcast=True) + 16384.0).to(
        tl.int32, bitcast=True
    ) - 1182793728  # 141 << 23
    # Normal: rebias the exponent (127 -> 7) and round the 23-bit mantissa to
    # 3 bits, ties to even.
    mant_odd = (a >> 20) & 1
    normal = (a - 1006632960 + 0x7FFFF + mant_odd) >> 20  # (127 - 7) << 23
    # After the clamp only NaN is above 448 (0x43E00000).
    out = tl.where(
        a > 0x43E00000, 0x7F, tl.where(a < 1015021568, denorm, normal)
    )  # 2^-6
    out = out | tl.where(negative, 0x80, 0)
    return out.to(tl.uint8)


@triton.jit
def e4m3_decode_fp16_scaled(b):
    """e4m3 byte (uint8) -> fp16 equal to ``x * 2^-8``; exact for finite codes.

    Sign to bit 15, exponent and mantissa to bits 13..7: the e4m3 bias (7)
    is 8 below the fp16 bias (15), and e4m3 subnormals land on fp16
    subnormals.
    """
    v = b.to(tl.int32)
    h = ((v & 0x80) << 8) | ((v & 0x7F) << 7)
    return h.to(tl.uint16).to(tl.float16, bitcast=True)


@triton.jit
def e4m3_decode(b):
    """e4m3 byte (uint8) -> fp32, exact; the NaN codes give NaN."""
    v = e4m3_decode_fp16_scaled(b).to(tl.float32) * 256.0
    return tl.where((b.to(tl.int32) & 0x7F) == 0x7F, float("nan"), v)


@triton.jit
def store_e4m3(ptr, x, mask, SW_FP8: tl.constexpr):
    """Store fp32 `x` as e4m3 at `ptr`: a uint8 pointer with the software
    codec, a float8e4nv pointer otherwise."""
    if SW_FP8:
        tl.store(ptr, e4m3_encode(x), mask=mask)
    else:
        tl.store(ptr, x.to(ptr.dtype.element_ty), mask=mask)


# Host wrappers (tests).


@triton.jit
def _encode_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, e4m3_encode(x), mask=mask)


@triton.jit
def _decode_kernel(b_ptr, out_ptr, n, SCALED_FP16: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    b = tl.load(b_ptr + offs, mask=mask, other=0)
    if SCALED_FP16:
        y = e4m3_decode_fp16_scaled(b)
    else:
        y = e4m3_decode(b)
    tl.store(out_ptr + offs, y, mask=mask)


_BLOCK = 1024


def encode_e4m3(x: torch.Tensor) -> torch.Tensor:
    """fp32 tensor -> e4m3 bytes (uint8, same shape) with the software codec."""
    assert x.dtype == torch.float32 and x.is_cuda
    x = x.contiguous()
    out = torch.empty(x.shape, dtype=torch.uint8, device=x.device)
    n = x.numel()
    if n:
        _encode_kernel[(triton.cdiv(n, _BLOCK),)](
            x, out, n, BLOCK=_BLOCK
        )
    return out


def _decode(b: torch.Tensor, scaled_fp16: bool) -> torch.Tensor:
    assert b.dtype == torch.uint8 and b.is_cuda
    b = b.contiguous()
    dtype = torch.float16 if scaled_fp16 else torch.float32
    out = torch.empty(b.shape, dtype=dtype, device=b.device)
    n = b.numel()
    if n:
        _decode_kernel[(triton.cdiv(n, _BLOCK),)](
            b, out, n, SCALED_FP16=scaled_fp16, BLOCK=_BLOCK
        )
    return out


def decode_e4m3(b: torch.Tensor) -> torch.Tensor:
    """e4m3 bytes (uint8) -> exact fp32 with the software codec."""
    return _decode(b, scaled_fp16=False)


def decode_e4m3_fp16_scaled(b: torch.Tensor) -> torch.Tensor:
    """e4m3 bytes (uint8) -> fp16 holding ``x * 2^-8``."""
    return _decode(b, scaled_fp16=True)
