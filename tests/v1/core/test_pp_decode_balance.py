# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PP decode balancing: decodes spread evenly over the pipeline microbatches."""

import pytest

from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import _DecodeBalancer

from .test_async_scheduler import (
    PipelinedEngine,
    _assert_positions_consistent,
    _create_async_pp_scheduler,
)
from .utils import create_requests

pytestmark = pytest.mark.cpu_test


def test_balancer_admits_first_decode_always():
    balancer = _DecodeBalancer([5, 5])
    assert not balancer.defer()


def test_balancer_defers_past_lightest_upcoming_step():
    balancer = _DecodeBalancer([0, 0])
    assert not balancer.defer()  # admitted 1
    assert balancer.defer()  # 1 > min(0, 0): moves to the next step
    assert balancer.loads == [1, 0]
    assert balancer.defer()  # 1 > min(1, 0)
    assert balancer.loads == [2, 0]


def test_balancer_admits_while_not_heavier_than_upcoming_steps():
    balancer = _DecodeBalancer([1, 1])
    assert not balancer.defer()
    assert not balancer.defer()  # 1 > 1 is false: admitted
    assert balancer.defer()  # 2 > 1


def _run_decodes(
    num_requests: int, pp_size: int, balance: bool, num_spec: int, max_tokens: int
):
    scheduler = _create_async_pp_scheduler(num_spec, pp_size=pp_size, num_blocks=200)
    scheduler.decode_balance_window = pp_size if balance else 0
    requests = create_requests(num_requests=num_requests, max_tokens=max_tokens)
    for request in requests:
        scheduler.add_request(request)

    # Decode requests scheduled per step, in step order.
    decodes_per_step: list[int] = []
    last_step: dict[str, int] = {}
    min_gap = [10**9]
    schedule = scheduler.schedule

    def recording_schedule(*args, **kwargs) -> SchedulerOutput:
        step = scheduler.current_step
        output = schedule(*args, **kwargs)
        num_decodes = 0
        for req_id in output.num_scheduled_tokens:
            # Every step after a request's (single-chunk) prefill is a decode.
            if req_id in last_step:
                num_decodes += 1
                min_gap[0] = min(min_gap[0], step - last_step[req_id])
            last_step[req_id] = step
        decodes_per_step.append(num_decodes)
        return output

    scheduler.schedule = recording_schedule  # type: ignore[method-assign]
    engine = PipelinedEngine(scheduler, queue_size=pp_size + 1)
    engine.run()
    return requests, engine, decodes_per_step, min_gap[0]


@pytest.mark.parametrize("num_spec", [0, 3])
def test_decodes_that_start_together_stay_together_without_balancing(num_spec: int):
    _, _, decodes_per_step, _ = _run_decodes(4, 3, False, num_spec, 30)
    assert max(decodes_per_step) == 4


@pytest.mark.parametrize("num_spec", [0, 3])
@pytest.mark.parametrize(("num_requests", "max_per_step"), [(2, 1), (3, 1), (4, 2), (6, 2)])
def test_decodes_spread_over_microbatches(
    num_spec: int, num_requests: int, max_per_step: int
):
    requests, engine, decodes_per_step, min_gap = _run_decodes(
        num_requests, 3, True, num_spec, 40
    )
    # After the first few steps settle the phases, no step carries more than
    # its share of decodes while every request is still running.
    steady = decodes_per_step[8:20]
    assert steady and max(steady) <= max_per_step
    # The pipeline cadence is never violated.
    assert min_gap >= 3
    for request in requests:
        assert request.num_output_tokens == 40
        _assert_positions_consistent(request, engine)


def test_single_request_is_never_deferred():
    _, _, decodes_per_step, _ = _run_decodes(1, 3, True, 0, 20)
    nonzero = [i for i, n in enumerate(decodes_per_step) if n]
    # A lone request decodes every pp_size steps, as without balancing.
    assert all(b - a == 3 for a, b in zip(nonzero, nonzero[1:]))


def test_balancing_is_off_without_pipeline_parallelism():
    # Built with pipeline_parallel_size=1 (the helper only emulates PP).
    scheduler = _create_async_pp_scheduler(0, pp_size=3)
    assert scheduler.decode_balance_window == 0
