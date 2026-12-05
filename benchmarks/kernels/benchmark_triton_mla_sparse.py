# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode latency of the TRITON_MLA_SPARSE backend (SM8x sparse MLA).

Times one layer's `forward_mqa` (logical top-k -> physical rows -> Triton
attention) for GLM-5.3-Flash shapes: 64 heads, NoPE 512 latent, top-k 2048
tokens (512 pools of 4) in a 2176-wide buffer. Each step is captured in a CUDA
graph, as in serving, and replayed.

    python benchmarks/kernels/benchmark_triton_mla_sparse.py \
        --batch-sizes 1 4 16 --contexts 8192 32768 --splits auto 1 4 8 16 32
"""

import argparse
import dataclasses
import functools
import math
from types import SimpleNamespace

import torch

import vllm.v1.attention.backends.mla.triton_mla_sparse as backend_mod
from vllm.v1.attention.backends.mla.triton_mla_sparse import TritonMLASparseImpl

NUM_HEADS = 64
KV_LORA_RANK = 512
TOPK = 2048
KPOOL = 4
WIDTH = 2176
BLOCK_SIZE = 64


def make_impl(max_tokens: int, head_dim: int) -> TritonMLASparseImpl:
    impl = object.__new__(TritonMLASparseImpl)
    impl.num_heads = NUM_HEADS
    impl.head_size = head_dim
    impl.scale = 256**-0.5
    impl.kv_lora_rank = KV_LORA_RANK
    impl.qk_rope_head_dim = head_dim - KV_LORA_RANK
    impl.kv_cache_dtype = "auto"
    impl.dcp_world_size = 1
    impl.index_group = None
    impl.group_conversion_decode_only = True
    buffer = torch.full((max_tokens, WIDTH), -1, dtype=torch.int32, device="cuda")
    impl.init_topk_indices_buffer(None, buffer)
    impl.init_triton_state(max_tokens, WIDTH, buffer.device)
    return impl


def make_decode_batch(batch: int, context: int, head_dim: int):
    blocks_per_req = math.ceil(context / BLOCK_SIZE)
    kv_cache = torch.randn(
        batch * blocks_per_req, BLOCK_SIZE, head_dim, device="cuda"
    ).to(torch.bfloat16)
    block_table = torch.randperm(batch * blocks_per_req, device="cuda").view(
        batch, blocks_per_req
    )
    pos = context - 1
    num_pools = (pos + 1) // KPOOL
    tail = (pos + 1) % KPOOL
    topk = torch.full((batch, WIDTH), -1, dtype=torch.int32, device="cuda")
    for b in range(batch):
        pools = torch.randperm(num_pools, device="cuda")[: TOPK // KPOOL]
        tokens = (pools[:, None] * KPOOL + torch.arange(KPOOL, device="cuda")).view(-1)
        topk[b, : tokens.numel()] = tokens.to(torch.int32)
        topk[b, TOPK : TOPK + tail] = torch.arange(
            num_pools * KPOOL, num_pools * KPOOL + tail, device="cuda"
        ).to(torch.int32)
    meta = SimpleNamespace(
        topk_start=0,
        num_decode_tokens=batch,
        block_size=BLOCK_SIZE,
        req_id_per_token=torch.arange(batch, dtype=torch.int32, device="cuda"),
        block_table=block_table.to(torch.int32),
        cp_kv_cache_interleave_size=1,
    )
    q_nope = torch.randn(batch, NUM_HEADS, KV_LORA_RANK, device="cuda").to(
        torch.bfloat16
    )
    q_pe = torch.randn(batch, NUM_HEADS, head_dim - KV_LORA_RANK, device="cuda").to(
        torch.bfloat16
    )
    return (q_nope, q_pe), kv_cache, topk, meta


def time_graph(fn, iters: int) -> float:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    for _ in range(10):
        graph.replay()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters * 1000.0  # us


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1])
    parser.add_argument("--contexts", type=int, nargs="+", default=[8192, 32768])
    parser.add_argument("--splits", nargs="+", default=["auto"])
    parser.add_argument("--head-dim", type=int, default=KV_LORA_RANK)
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()

    props = torch.cuda.get_device_properties(0)
    print(
        f"device: {props.name} sm_{props.major}{props.minor} "
        f"SMs={props.multi_processor_count}"
    )
    auto_plan = backend_mod.plan_decode
    print("batch,context,splits,us_per_layer,GB/s_kv")
    for batch in args.batch_sizes:
        impl = make_impl(max(batch, 8), args.head_dim)
        for context in args.contexts:
            q, kv_cache, topk, meta = make_decode_batch(batch, context, args.head_dim)
            impl.topk_indices_buffer[:batch] = topk
            for split in args.splits:
                plan = auto_plan(batch, NUM_HEADS, args.head_dim, WIDTH, impl.num_sms)
                if split != "auto":
                    plan = dataclasses.replace(plan, num_splits=int(split))
                backend_mod.plan_decode = lambda *a, _p=plan: _p  # noqa: E731
                used = plan.num_splits

                step = functools.partial(
                    impl.forward_mqa, q, kv_cache, meta, layer=None
                )
                us = time_graph(step, args.iters)
                valid = min(context, TOPK + context % KPOOL)
                kv_bytes = batch * valid * args.head_dim * 2
                print(
                    f"{batch},{context},{split}({used}),{us:.1f},"
                    f"{kv_bytes / us / 1e3:.0f}"
                )
    backend_mod.plan_decode = auto_plan


if __name__ == "__main__":
    main()
