# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block hashes of a streaming session across a continuation.

A continuation keeps the session's resident KV, so the hashes of the kept
blocks normally stay as they are: with lookahead hashing they can be keyed by
the sampled token the continuation discards, and re-keying them would detach
them from the KV they describe. Steering and patch keys follow the sampling
params and the prompt/decode boundary, both of which a continuation moves, so
a session carrying either rebuilds its whole chain instead.
"""

import pytest

from tests.v1.core.utils import create_scheduler
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.request import Request, StreamingUpdate

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 2
STEERING_A = {"post_block": {0: [1.0, 2.0]}}
STEERING_B = {"post_block": {0: [99.0, 100.0]}}
PATCH = [
    {
        "layer": 3,
        "hook": "post_block",
        "dest_position": 0,
        "source_run": "clean",
        "source_position": 0,
    }
]


@pytest.fixture(autouse=True)
def _init_hash():
    init_none_hash(sha256)


def _request(tokens: list[int], **sampling_kwargs) -> Request:
    return Request(
        request_id="session",
        prompt_token_ids=list(tokens),
        sampling_params=SamplingParams(max_tokens=16, **sampling_kwargs),
        pooling_params=None,
        # One lookahead token: each block is keyed by its successor too.
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256, 1),
        resumable=True,
    )


def _continue(before: dict, after: dict):
    """Run a turn ``[1, 2] -> 3, 4, 5`` and continue it with ``[6, 7, 8]``.

    The continuation discards the last sampled token (5), which is the
    lookahead token block ``[3, 4]`` was keyed with. Returns the session, its
    hashes before the continuation, and the hashes a new request with the
    continued tokens and sampling params would get.
    """
    session = _request([1, 2], **before)
    session.append_output_token_ids([3, 4, 5])
    session.num_computed_tokens = 4
    old_hashes = list(session.block_hashes)
    assert len(old_hashes) == 2

    update = StreamingUpdate(
        mm_features=None,
        prompt_token_ids=[6, 7, 8],
        max_tokens=16,
        arrival_time=1.0,
        sampling_params=SamplingParams(max_tokens=16, **after),
    )
    scheduler = create_scheduler(block_size=BLOCK_SIZE)
    assert scheduler._update_request_as_session(session, update)
    assert list(session.all_token_ids) == [1, 2, 3, 4, 6, 7, 8]

    fresh = _request([1, 2, 3, 4, 6, 7, 8], **after)
    return session, old_hashes, list(fresh.block_hashes)


def test_plain_session_keeps_the_hashes_of_its_resident_blocks():
    session, old_hashes, fresh_hashes = _continue({}, {})

    assert len(session.block_hashes) == 3
    assert session.block_hashes[:2] == old_hashes
    # Block [3, 4] stays keyed by the discarded token, not by its new successor.
    assert session.block_hashes[1] != fresh_hashes[1]


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ({"steering_vectors": STEERING_A}, {"steering_vectors": STEERING_B}),
        ({}, {"steering_vectors": STEERING_A}),
        ({"steering_vectors": STEERING_A}, {}),
        ({"patch": PATCH}, {}),
        ({}, {"patch": PATCH}),
    ],
    ids=[
        "steering-changed",
        "steering-added",
        "steering-removed",
        "patch-removed",
        "patch-added",
    ],
)
def test_intervened_session_rebuilds_its_chain(before, after):
    session, old_hashes, fresh_hashes = _continue(before, after)

    assert session.block_hashes == fresh_hashes
    assert session.block_hashes[1] != old_hashes[1]
