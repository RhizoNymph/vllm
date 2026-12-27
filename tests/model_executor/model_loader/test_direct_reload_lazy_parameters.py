# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cold start of a model that still holds a lazy parameter.

An out-of-tree quant method can leave a parameter uninitialized until its
post-load processing builds it (the GGUF plugin's merged linears collect one
shard per sub-weight and concatenate them there). Such a parameter has no
checkpoint layout to record, so the model does not reload directly: it starts,
and its weight updates reload layerwise.
"""

from types import SimpleNamespace

import pytest
import torch
from torch.nn.parameter import UninitializedParameter

from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.model_loader.reload import direct
from vllm.model_executor.model_loader.reload.direct import (
    record_checkpoint_layout,
    reloads_directly,
)
from vllm.model_executor.model_loader.utils import process_weights_after_loading

pytestmark = pytest.mark.cpu_test

_MODEL_CONFIG = SimpleNamespace(
    word_embeddings_untied_by_checkpoint=False, quantization=None, dtype=torch.float32
)
_VLLM_CONFIG = SimpleNamespace(
    offload_config=SimpleNamespace(
        offload_backend="auto",
        prefetch=SimpleNamespace(offload_group_size=0),
        uva=SimpleNamespace(cpu_offload_gb=0),
    ),
    model_config=None,
    speculative_config=None,
)


class _BuildsWeightAfterLoading(QuantizeMethodBase):
    def create_weights(self, layer: torch.nn.Module, *args, **kwargs) -> None:
        layer.register_parameter("weight", UninitializedParameter())

    def apply(self, layer: torch.nn.Module, *args, **kwargs) -> torch.Tensor:
        return layer.weight

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.weight.materialize((2, 2))
        with torch.no_grad():
            layer.weight.fill_(3.0)


class _LazyLayer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.quant_method = _BuildsWeightAfterLoading()
        self.quant_method.create_weights(self)


def _model() -> torch.nn.ModuleDict:
    return torch.nn.ModuleDict({"lazy": _LazyLayer(), "plain": torch.nn.Linear(2, 2)})


def test_lazy_parameter_model_records_no_layout(monkeypatch):
    monkeypatch.setenv("VLLM_RELOAD_MODE", "auto")
    model = _model()

    record_checkpoint_layout(model)

    assert not reloads_directly(model)
    assert not hasattr(model["plain"].weight, "_ckpt")


def test_lazy_parameter_model_is_refused_in_direct_mode(monkeypatch):
    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")

    with pytest.raises(RuntimeError, match=r"lazy parameters \(lazy\.weight\)"):
        record_checkpoint_layout(_model())


def test_initialized_model_still_records_its_layout(monkeypatch):
    monkeypatch.setenv("VLLM_RELOAD_MODE", "auto")
    model = torch.nn.ModuleDict({"plain": torch.nn.Linear(2, 2)})

    record_checkpoint_layout(model)

    assert reloads_directly(model)
    assert hasattr(model["plain"].weight, "_ckpt")


def test_post_load_processing_builds_the_lazy_parameter(monkeypatch):
    monkeypatch.setenv("VLLM_RELOAD_MODE", "auto")
    monkeypatch.setattr(direct, "get_current_vllm_config_or_none", lambda: _VLLM_CONFIG)
    model = _model()

    process_weights_after_loading(model, _MODEL_CONFIG, torch.device("cpu"))

    assert (model["lazy"].weight == 3).all()
    assert not reloads_directly(model)
