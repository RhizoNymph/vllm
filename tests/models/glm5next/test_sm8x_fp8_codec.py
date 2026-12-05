# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The software fp8 e4m3 codec (Triton, uint8 bytes) is bit-exact with torch.

Below SM89 Triton has no fp8e4nv type, so the glm5next indexer kernels encode
and decode e4m3 bytes with integer ops. These tests pin the encoder to torch's
saturating ``.to(torch.float8_e4m3fn)`` over every fp32 bit pattern, and the decoders to
torch's upcast over every byte.
"""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Triton codec runs on CUDA"
)

FP8 = torch.float8_e4m3fn


def _codec():
    from vllm.models.glm5next.nvidia.ops import fp8_e4m3_sw

    return fp8_e4m3_sw


def _bits_to_f32(start: int, count: int) -> torch.Tensor:
    """fp32 values whose bit patterns are start .. start + count - 1."""
    bits = torch.arange(start, start + count, dtype=torch.int64, device="cuda")
    # int64 -> wrap into int32 range, then reinterpret as fp32.
    bits = torch.where(bits >= 2**31, bits - 2**32, bits).to(torch.int32)
    return bits.view(torch.float32)


def _torch_bytes(x: torch.Tensor) -> torch.Tensor:
    return x.to(FP8).view(torch.uint8)


EDGE_VALUES = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    448.0,
    -448.0,
    449.0,
    463.99,
    464.0,  # saturates to 448
    464.01,
    479.99,
    480.0,
    1e30,
    float("inf"),
    float("-inf"),
    float("nan"),
    2.0**-6,  # smallest normal
    2.0**-7,
    2.0**-9,  # smallest subnormal
    2.0**-10,  # tie between 0 and the smallest subnormal: rounds to 0
    2.0**-10 * 1.0001,
    3 * 2.0**-10,  # tie between 1 and 2 subnormal units: rounds to 2
    5 * 2.0**-10,  # tie between 2 and 3 units: rounds to 2
    7 * 2.0**-10,
    15 * 2.0**-10,  # tie between 7 subnormal units and the smallest normal
    1.0625,  # tie between 1.0 and 1.125: rounds to 1.0
    1.1875,  # tie between 1.125 and 1.25: rounds to 1.25
    1e-30,
    1e-45,  # fp32 subnormal
    -1e-45,
    240.0,
    -3.5,
    0.3,
]


def test_encoder_edge_values() -> None:
    codec = _codec()
    x = torch.tensor(EDGE_VALUES, dtype=torch.float32, device="cuda")
    x = torch.cat([x, -x])
    got = codec.encode_e4m3(x)
    assert got.dtype == torch.uint8
    torch.testing.assert_close(got, _torch_bytes(x), rtol=0, atol=0)
    # Saturation (torch's cast and Triton's satfinite agree): overflow and
    # inf clamp to +-448 (0x7E / 0xFE), NaN keeps the NaN code.
    big = torch.tensor([464.01, 1e30, float("inf")], device="cuda")
    assert codec.encode_e4m3(big).tolist() == [0x7E] * 3
    assert codec.encode_e4m3(-big).tolist() == [0xFE] * 3
    assert (
        int(codec.encode_e4m3(torch.tensor([float("nan")], device="cuda"))) & 0x7F
        == 0x7F
    )


def test_torch_cuda_matches_cpu_reference() -> None:
    """The CUDA cast the exhaustive test compares against is torch's portable
    software conversion (same bytes as the CPU cast), not a hardware one."""
    x = _bits_to_f32(0x3A000000, 1 << 20)
    x = torch.cat([x, -x, _bits_to_f32(0x43D00000, 1 << 20)])
    assert torch.equal(_torch_bytes(x).cpu(), _torch_bytes(x.cpu()))


def test_encoder_exhaustive_fp32() -> None:
    """Every one of the 2^32 fp32 bit patterns encodes to torch's byte."""
    codec = _codec()
    chunk = 1 << 26
    for start in range(0, 1 << 32, chunk):
        x = _bits_to_f32(start, chunk)
        ref = _torch_bytes(x)
        got = codec.encode_e4m3(x)
        bad = (got != ref).nonzero()
        if bad.numel():
            i = int(bad[0, 0])
            raise AssertionError(
                f"{bad.numel()} mismatches in chunk 0x{start:08x}; first "
                f"bits=0x{start + i:08x} value={x[i].item()!r} "
                f"got=0x{int(got[i]):02x} want=0x{int(ref[i]):02x}"
            )


def test_decoder_all_bytes() -> None:
    codec = _codec()
    b = torch.arange(256, dtype=torch.uint8, device="cuda")
    ref = b.view(FP8).to(torch.float32)
    got = codec.decode_e4m3(b)
    assert got.dtype == torch.float32
    nan = ref.isnan()
    assert torch.equal(got.isnan(), nan)
    assert torch.equal(got[~nan], ref[~nan])
    # Signed zero survives.
    assert torch.equal(got[~nan].signbit(), ref[~nan].signbit())


def test_scaled_fp16_decoder_all_bytes() -> None:
    """The fp16 decoder (used for the tensor-core dot) returns x * 2^-8
    exactly for every finite code."""
    codec = _codec()
    b = torch.arange(256, dtype=torch.uint8, device="cuda")
    ref = b.view(FP8).to(torch.float32)
    got = codec.decode_e4m3_fp16_scaled(b)
    assert got.dtype == torch.float16
    finite = ~ref.isnan()
    assert torch.equal(got[finite].float() * 256.0, ref[finite])


def test_roundtrip_all_finite_bytes() -> None:
    codec = _codec()
    b = torch.arange(256, dtype=torch.uint8, device="cuda")
    finite = (b & 0x7F) != 0x7F
    b = b[finite]
    assert torch.equal(codec.encode_e4m3(codec.decode_e4m3(b)), b)


def test_selection_predicates() -> None:
    from vllm.models.glm5next.nvidia.ops.fp8_e4m3_sw import needs_sw_fp8

    major, minor = current_platform.get_device_capability()
    assert needs_sw_fp8() == ((major, minor) < (8, 9))
