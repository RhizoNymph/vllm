# Pipeline-parallel decode balancing

## Scope
- Async scheduling with pipeline parallelism (`AsyncScheduler`, `pipeline_parallel_size > 1`): how decode
  requests are distributed over the in-flight microbatches (scheduler steps).
- Not in scope: prefill chunking, DP prefill balancing (`_should_throttle_prefills`), the worker-side
  sampled-token broadcast ring (unchanged), XPU with `VLLM_XPU_PP_MICROBATCH=0` (stagger 1, so off).

## Problem
Under PP + async scheduling, a request that decodes at step `s` may decode again only at `s + pp_size`
(`Request.next_decode_eligible_step`, set in `AsyncScheduler._update_after_schedule`), because the last
rank's sampled tokens for step `s` are consumed by the other ranks at step `s + pp_size`
(`PPHandler.get_prev_sampled_outputs`). Requests whose prefills land in the same step therefore share a
"phase" forever: four chat streams that start together on a 3-stage pipeline decode as one batch of four
every third step, and the two steps in between are empty. The pipeline then runs one microbatch at a time
(two thirds idle), and each step pays for the whole batch on every stage.

## Data / control flow
1. `Scheduler.schedule` builds a `_DecodeBalancer` once per step (`Scheduler._decode_balancer`) when
   `decode_balance_window > 1` and at least two decode requests are eligible now. It counts, for each of
   the next `window - 1` steps, the decode requests already due then (from `next_decode_eligible_step`).
2. In the RUNNING loop, after the cadence check, each eligible decode (non prefill-chunk) asks
   `_DecodeBalancer.defer()`. The first decode of a step is always admitted; later ones are admitted while
   the step's admitted count is not larger than the lightest upcoming step's load. A deferred request is
   skipped this step and counted into the next step's load.
3. A deferred request is eligible again next step and, once scheduled, keeps its new phase (its next
   eligible step is `pp_size` later). Phases settle within a few steps, e.g. 4 requests on 3 stages end
   up 2/1/1; 2 or 3 requests end up one per microbatch.
4. Nothing changes on the workers: deferring only lengthens the gap between a request's decodes beyond
   `pp_size` steps, and the broadcast ring has already applied that request's previous output at
   `s + pp_size` regardless of whether it is scheduled then.

## Files
- `vllm/v1/core/sched/scheduler.py`: `_DecodeBalancer` (per-step admission, `defer()`),
  `Scheduler.decode_balance_window` (0 = off), `Scheduler._decode_balancer()`, the RUNNING-loop hook.
- `vllm/v1/core/sched/async_scheduler.py`: sets `decode_balance_window = decode_stagger` (the pipeline
  depth) when the stagger is above 1 and `VLLM_PP_DECODE_BALANCE` is on.
- `vllm/envs.py`: `VLLM_PP_DECODE_BALANCE` (default 1).
- `tests/v1/core/test_pp_decode_balance.py`: balancer unit tests; emulated 3-stage pipelines
  (`PipelinedEngine`) showing lock-step decodes without balancing and at most the fair share per step
  with it, cadence never below `pp_size`, outputs complete and position-consistent.

## Invariants
- A request never decodes less than `pp_size` steps after its previous decode (deferral only adds delay).
- Single-request and PP=1 behaviour is unchanged (no balancer when fewer than two decodes are eligible or
  the window is at most 1).
- Prefill chunks are never deferred by the balancer.

## Measured (Qwen3.8-Flash-Next, PP=3 over 3x RTX 3090, MTP k=3)
4 concurrent greedy streams: 248.7 -> 368.1 tok/s aggregate; 4 nonce streams 200 -> 286; 1 and 2 streams
unchanged (two streams that start together already split: the second is admitted one step later).
