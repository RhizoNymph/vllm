# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools


@functools.cache
def use_sm100_kernels() -> bool:
    """Whether to run the Blackwell kernels (tml_fa4, tcgen05 attention,
    TRT-LLM-gen expert GEMMs, e2m1 conversions). Hopper uses Humming experts;
    SM12x uses Triton experts and does not support tcgen05."""
    from vllm.platforms import current_platform

    return current_platform.is_device_capability_family(100)


@functools.cache
def is_sm8x() -> bool:
    """Ampere / Ada (SM80, SM86, SM87, SM89). Without a quantization config
    these run the BF16 reference on the quant-method experts (`backend.py`);
    the Triton kernels themselves key off
    `current_platform.is_arch_support_pdl()` and the shared-memory limit."""
    from vllm.platforms import current_platform

    return current_platform.is_device_capability_family(80)
