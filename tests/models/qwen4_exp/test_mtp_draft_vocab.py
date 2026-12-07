# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_MTP_DRAFT_VOCAB_SIZE: the Qwen4Exp MTP draft scores a subset of the LM head."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.qwen4_exp.nvidia import mtp


def _config(vocab=1000, bos=990, eos=990, pad=None):
    return SimpleNamespace(vocab_size=vocab, bos_token_id=bos, eos_token_id=eos, pad_token_id=pad)


@pytest.mark.parametrize(
    ("subset", "tp", "config", "expected"),
    [
        (0, 1, _config(), None),
        (1000, 1, _config(), None),
        (2000, 1, _config(), None),
        (256, 2, _config(), None),
        (256, 1, _config(), ((0, 256), (990, 1000))),
        (256, 1, _config(eos=[995, 991]), ((0, 256), (990, 1000))),
        (256, 1, _config(bos=None, eos=[995, 991]), ((0, 256), (991, 1000))),
        (256, 1, _config(bos=None, eos=None), ((0, 256),)),
        # Special ids already inside the subset add no tail.
        (256, 1, _config(bos=1, eos=2), ((0, 256),)),
    ],
)
def test_draft_vocab_ranges(subset, tp, config, expected):
    assert mtp._draft_vocab_ranges(config, subset, tp) == expected


def test_subset_logits_match_the_full_head_on_the_subset():
    torch.manual_seed(0)
    head = torch.nn.Linear(16, 1000, bias=False)
    x = torch.randn(3, 16)
    full = head(x)
    ranges = ((0, 256), (990, 1000))
    out = mtp._subset_logits(head, x, ranges, 1000)
    assert out.shape == (3, 1000)
    for start, end in ranges:
        torch.testing.assert_close(out[:, start:end], full[:, start:end])
    assert torch.isneginf(out[:, 256:990]).all()


def test_an_unknown_quantized_head_falls_back_to_the_full_vocabulary():
    head = SimpleNamespace(
        weight=torch.zeros(1000, 8, dtype=torch.int8), quant_method=object()
    )
    assert mtp._subset_logits(head, torch.randn(2, 16), ((0, 256),), 1000) is None


def test_a_gguf_head_needs_the_gguf_op(monkeypatch):
    head = SimpleNamespace(
        weight=torch.zeros(1000, 210, dtype=torch.uint8),
        weight_type=SimpleNamespace(weight_type=14),
    )
    calls = []

    def fake_op(x, w, wtype):
        calls.append((w.shape[0], wtype))
        return torch.zeros(x.shape[0], w.shape[0])

    ops = SimpleNamespace(_fused_mul_mat_gguf=fake_op)
    monkeypatch.setattr(torch, "ops", SimpleNamespace(vllm=ops))
    out = mtp._subset_logits(head, torch.randn(2, 256), ((0, 256), (990, 1000)), 1000)
    assert calls == [(256, 14), (10, 14)]
    assert out.shape == (2, 1000) and torch.isneginf(out[:, 256:990]).all()
    monkeypatch.setattr(torch, "ops", SimpleNamespace(vllm=SimpleNamespace()))
    assert mtp._subset_logits(head, torch.randn(2, 256), ((0, 256),), 1000) is None
