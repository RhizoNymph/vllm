# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``CaptureManager`` under ``--interp-site``: specs outside are rejected."""

from unittest.mock import MagicMock

import pytest
import torch

from vllm.config.interp_sites import InterpSites
from vllm.v1.capture.manager import CaptureManager
from vllm.v1.capture.types import CaptureSpec

NUM_LAYERS = 4
HIDDEN = 8


def _sink() -> MagicMock:
    sink = MagicMock()
    sink.location = "worker"
    sink.submit_chunk_batch = None
    return sink


def _manager(
    sites: InterpSites | None, global_spec: CaptureSpec | None = None
) -> CaptureManager:
    return CaptureManager(
        consumers=(_sink(),),
        consumer_specs=(global_spec,),
        num_hidden_layers=NUM_LAYERS,
        hidden_size=HIDDEN,
        model_dtype=torch.float32,
        interp_sites=sites,
    )


def _spec(hook: str, *layers: int) -> CaptureSpec:
    return CaptureSpec(hooks={hook: list(layers)}, positions="last_prompt")


SITES = InterpSites(frozenset({(1, "post_block"), (2, "post_block")}))


class TestSiteAllowed:
    def test_no_allowlist(self):
        mgr = _manager(None)
        assert mgr.interp_site_keys is None
        assert mgr.site_allowed(3, "pre_attn")

    def test_with_allowlist(self):
        mgr = _manager(SITES)
        assert mgr.interp_site_keys == SITES.keys
        assert mgr.site_allowed(1, "post_block")
        assert not mgr.site_allowed(0, "post_block")
        assert not mgr.site_allowed(1, "pre_attn")


class TestRegisterRequest:
    def test_client_spec_inside_accepted(self):
        mgr = _manager(SITES)
        mgr.register_request("r1", {0: _spec("post_block", 1, 2)}, num_prompt_tokens=4)

    def test_client_spec_outside_rejected(self):
        mgr = _manager(SITES)
        with pytest.raises(ValueError, match="--interp-site"):
            mgr.register_request(
                "r1", {0: _spec("post_block", 1, 3)}, num_prompt_tokens=4
            )

    def test_client_spec_wrong_hook_rejected(self):
        mgr = _manager(SITES)
        with pytest.raises(ValueError, match="'mlp_out' layer 1"):
            mgr.register_request("r1", {0: _spec("mlp_out", 1)}, num_prompt_tokens=4)

    def test_out_of_range_still_reported_as_range(self):
        mgr = _manager(SITES)
        with pytest.raises(ValueError, match="out of range"):
            mgr.register_request(
                "r1", {0: _spec("post_block", NUM_LAYERS)}, num_prompt_tokens=4
            )

    def test_no_allowlist_accepts_any_site(self):
        mgr = _manager(None)
        mgr.register_request("r1", {0: _spec("pre_attn", 0, 3)}, num_prompt_tokens=4)
