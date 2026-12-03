# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""UVA offload pins exactly the parameter's bytes.

torch's caching host allocator (``Tensor.pin_memory()``, ``pin_memory=True``)
rounds every block up to a power of two, so a 2.05 GiB expert tensor pinned
that way holds ~4 GiB of host RAM. ``get_cuda_view_from_cpu_tensor`` allocates
mapped pinned memory of exactly ``nbytes`` when handed an unpinned tensor, so
the UVA paths must hand it the pageable copy.
"""

import re
import time

import pytest
import torch
import torch.nn as nn

from vllm.model_executor.model_loader.utils import device_loading_context
from vllm.model_executor.offloader import uva as uva_mod
from vllm.model_executor.offloader.uva import UVAOffloader

pytestmark = [
    pytest.mark.skip_global_cleanup,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


def _mem_available_gib() -> float:
    with open("/proc/meminfo") as f:
        kib = int(re.search(r"MemAvailable:\s+(\d+)", f.read()).group(1))
    return kib / 2**20


class _Experts(nn.Module):
    def __init__(self, nbytes: int):
        super().__init__()
        self.w13_weight = nn.Parameter(
            torch.ones(nbytes, dtype=torch.uint8, device="cuda"), requires_grad=False
        )


def _offloader(max_bytes: int) -> UVAOffloader:
    off = UVAOffloader(max_bytes, {"experts"})
    if not off.uva_offloading:
        pytest.skip("UVA unavailable")
    return off


def test_offload_hands_unpinned_tensor_to_view(monkeypatch):
    seen: list[bool] = []
    real_view = uva_mod.get_accelerator_view_from_cpu_tensor

    def spy(t: torch.Tensor) -> torch.Tensor:
        seen.append(t.is_pinned())
        return real_view(t)

    monkeypatch.setattr(uva_mod, "get_accelerator_view_from_cpu_tensor", spy)
    module = nn.Module()
    module.experts = _Experts(1 << 20)
    _offloader(1 << 30)._maybe_offload_to_cpu(module)

    p = module.experts.w13_weight
    assert seen == [False]
    assert p._vllm_is_uva_offloaded
    assert p.device.type == "cuda"
    assert int(p.sum().item()) == 1 << 20


def test_offload_pins_exact_bytes():
    nbytes = int(1.1e9)  # just over 1 GiB: power-of-two rounding would pin 2 GiB
    module = nn.Module()
    module.experts = _Experts(nbytes)
    torch.cuda.synchronize()
    before = _mem_available_gib()
    _offloader(1 << 31)._maybe_offload_to_cpu(module)
    torch.cuda.synchronize()
    time.sleep(0.5)
    used = before - _mem_available_gib()
    assert used < 1.5 * nbytes / 2**30, f"pinned {used:.2f} GiB for {nbytes} bytes"
    assert int(module.experts.w13_weight[-16:].sum().item()) == 16


def test_reoffload_after_replacement_hands_unpinned_tensor(monkeypatch):
    import vllm.model_executor.model_loader.utils as loader_utils

    module = nn.Module()
    module.experts = _Experts(1 << 20)
    _offloader(1 << 30)._maybe_offload_to_cpu(module)

    seen: list[bool] = []
    real_view = loader_utils.get_accelerator_view_from_cpu_tensor

    def spy(t: torch.Tensor) -> torch.Tensor:
        seen.append(t.is_pinned())
        return real_view(t)

    monkeypatch.setattr(loader_utils, "get_accelerator_view_from_cpu_tensor", spy)
    with device_loading_context(module, torch.device("cuda")):
        # post-processing replaces the offloaded parameter with a new device one
        module.experts.w13_weight = nn.Parameter(
            torch.full((1 << 20,), 2, dtype=torch.uint8, device="cuda"),
            requires_grad=False,
        )

    p = module.experts.w13_weight
    assert seen == [False]
    assert p._vllm_is_uva_offloaded
    assert int(p.sum().item()) == 2 << 20
