# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Quant config the Qwen4Exp MTP draft is built with."""

from types import SimpleNamespace

import pytest

from vllm.models.qwen4_exp.nvidia import mtp


class _GGUF:
    pass


class _Fp8:
    pass


def _vllm_config(load_format, target_quant):
    return SimpleNamespace(
        load_config=SimpleNamespace(load_format=load_format),
        quant_config=target_quant,
    )


@pytest.mark.parametrize(
    ("load_format", "target", "fresh", "reuse"),
    [
        ("gguf", _GGUF(), _GGUF(), True),
        ("gguf", _GGUF(), None, False),
        ("gguf", _Fp8(), _GGUF(), False),
        ("auto", _GGUF(), _GGUF(), False),
    ],
)
def test_gguf_draft_reuses_the_loader_filled_quant_config(
    monkeypatch, load_format, target, fresh, reuse
):
    monkeypatch.setattr(mtp, "get_draft_quant_config", lambda _: fresh)
    got = mtp._draft_quant_config(_vllm_config(load_format, target))
    assert got is (target if reuse else fresh)
