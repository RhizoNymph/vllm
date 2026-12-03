# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton sparse MLA backend for CUDA compute capability 8.x (Ampere/Ada).

No FlashMLA / FlashAttention-3 / FlashInfer sparse MLA kernel runs below SM90,
so DSA-style sparse MLA models (GLM-5.3-Flash, DeepSeek-V3.2) have no sparse
backend on SM8x. This backend runs the absorbed MQA step on the plain Triton
sparse attention kernels shared with the ROCm backend
(`vllm.v1.attention.ops.rocm_aiter_mla_sparse`):

* decode batches: the split-K kernel `rocm_sparse_attn_decode_bf16`;
* everything else (sparse-MQA prefill rows, mixed batches):
  `rocm_sparse_attn_prefill`, one program per (query token, head block).

Both kernels take the selected KV rows as a ragged CSR stream
(`indices`, `indptr`) and mask entries `< 0`. The common
`SparseMLACommonImpl.forward_mqa` converts the indexer's logical top-k into
physical cache rows compacted to a valid prefix with `-1` past it, so each
query row of that `[num_tokens, width]` tensor is used directly as one ragged
segment of fixed length `width` (`indptr[t] = t * width`): no extra packing
kernel, no host sync, and the launch depends only on the batch shape, so it is
CUDA-graph capturable.

Only an unquantized (bf16/fp16) cache is supported: Triton cannot use the
e4m3 fp8 type below SM89.
"""

from dataclasses import dataclass
from typing import Any, ClassVar

import torch

from vllm.config import VllmConfig
from vllm.config.cache import CacheDType
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonImpl,
    SparseMLACommonMetadata,
    SparseMLACommonMetadataBuilder,
)
from vllm.platforms.interface import DeviceCapability
from vllm.triton_utils import triton
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionLayer,
    MLAAttentionImpl,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    align_blocks_to_rows,
    flat_kv_row_view,
)
from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
    SparseAttnLaunch,
    rocm_sparse_attn_decode_bf16,
    rocm_sparse_attn_prefill,
)
from vllm.v1.kv_cache_interface import AttentionSpec

_UNQUANTIZED_KV_DTYPES: tuple[CacheDType, ...] = ("auto", "bfloat16", "float16")

# Launch configs tuned on an RTX 3090 (SM86, 82 SMs, 99 KB shared memory per
# block) for 64 heads and a 2176-wide top-k row. Triton's default 3 pipeline
# stages overflow shared memory with 512-wide rows at these tiles; 2 stages and
# 32-head tiles were 1.2-1.6x faster than the gfx9 defaults. A 576-wide row
# pads to 1024 columns, so it keeps the small 16x16 tiles.
_LATENT_TILE_WIDTH = 512
_PREFILL_LAUNCH = SparseAttnLaunch(block_h=32, block_k=32, num_warps=4, num_stages=2)
_DECODE_LAUNCH = SparseAttnLaunch(block_h=32, block_k=32, num_warps=4, num_stages=2)
# Few decode rows: smaller head tiles give more programs to spread splits over.
_DECODE_LAUNCH_FEW_ROWS = SparseAttnLaunch(
    block_h=16, block_k=64, num_warps=8, num_stages=2
)
_DECODE_FEW_ROWS = 2
_WIDE_ROW_LAUNCH = SparseAttnLaunch(block_h=16, block_k=16, num_warps=4, num_stages=2)
# Splits: at least this many KV rows per split, and at most this many splits
# (beyond that the fp32 partials and the reduce dominate).
_DECODE_MIN_ROWS_PER_SPLIT = 64
_DECODE_MAX_SPLITS = 32


class TritonMLASparseError(ValueError):
    """An unsupported configuration for the Triton sparse MLA backend."""


@dataclass(frozen=True)
class DecodePlan:
    """How one decode batch runs: KV splits per row and the partial kernel's
    launch config. `num_splits == 1` runs the single-pass kernel instead."""

    num_splits: int
    launch: SparseAttnLaunch


def prefill_launch(head_dim: int) -> SparseAttnLaunch:
    return _PREFILL_LAUNCH if head_dim <= _LATENT_TILE_WIDTH else _WIDE_ROW_LAUNCH


def plan_decode(
    num_tokens: int, num_heads: int, head_dim: int, row_width: int, num_sms: int
) -> DecodePlan:
    """Split each decode row's KV so one launch about fills the GPU once.

    Depends only on the batch shape (never on sequence lengths), so a captured
    CUDA graph keeps a valid plan for every replay.

    Args:
        num_tokens: Decode query rows in the batch.
        num_heads: Query heads per row.
        head_dim: Query/KV row width (512 NoPE, 576 with rope).
        row_width: Selected KV slots per row (top-k buffer width).
        num_sms: Streaming multiprocessors on the device.

    Returns:
        The split count (in `[1, _DECODE_MAX_SPLITS]`) and launch config; a
        rope row (wider than the 512 latent) always runs single pass.

    """
    if head_dim > _LATENT_TILE_WIDTH:
        # The split-K reduce needs a power-of-two row (576 is not): single pass.
        return DecodePlan(num_splits=1, launch=_WIDE_ROW_LAUNCH)
    if num_tokens <= _DECODE_FEW_ROWS:
        launch = _DECODE_LAUNCH_FEW_ROWS
    else:
        launch = _DECODE_LAUNCH
    programs = max(1, num_tokens * triton.cdiv(num_heads, launch.block_h))
    max_useful = max(1, triton.cdiv(row_width, _DECODE_MIN_ROWS_PER_SPLIT))
    splits = max(1, min(num_sms // programs, _DECODE_MAX_SPLITS, max_useful))
    return DecodePlan(num_splits=splits, launch=launch)


class TritonMLASparseBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = list(_UNQUANTIZED_KV_DTYPES)

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        # The kernels address flat cache rows, so any block size works.
        return [MultipleOf(16)]

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        return align_blocks_to_rows(spec)

    @staticmethod
    def get_name() -> str:
        return "TRITON_MLA_SPARSE"

    @staticmethod
    def get_metadata_cls() -> type["TritonMLASparseMetadata"]:
        return TritonMLASparseMetadata

    @staticmethod
    def get_builder_cls() -> type["TritonMLASparseMetadataBuilder"]:
        return TritonMLASparseMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type[MLAAttentionImpl[Any]]:
        return TritonMLASparseImpl

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        # 512 = NoPE latent (GLM-5.3-Flash); 576 = latent 512 + rope 64.
        return [512, 576]

    @classmethod
    def is_mla(cls) -> bool:
        return True

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major == 8

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: CacheDType | None,
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        device_capability: DeviceCapability,
    ) -> str | None:
        if has_sink:
            return "TRITON_MLA_SPARSE does not support attention sinks"
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None or vllm_config.model_config is None:
            return None
        if vllm_config.parallel_config.decode_context_parallel_size > 1:
            return "TRITON_MLA_SPARSE does not support decode context parallelism"
        hf_config = vllm_config.model_config.hf_text_config
        if getattr(hf_config, "index_topk", None) is None:
            return "TRITON_MLA_SPARSE requires a model with index_topk"
        if getattr(hf_config, "kv_lora_rank", None) != 512:
            return "TRITON_MLA_SPARSE requires kv_lora_rank=512"
        return None


@dataclass(kw_only=True)
class TritonMLASparseMetadata(SparseMLACommonMetadata):
    pass


class TritonMLASparseMetadataBuilder(
    SparseMLACommonMetadataBuilder[TritonMLASparseMetadata]
):
    metadata_cls = TritonMLASparseMetadata
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # One query token per decode row; MTP verification rows count as
        # decodes (the kernels are per token either way).
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)


class TritonMLASparseImpl(SparseMLACommonImpl[TritonMLASparseMetadata]):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        topk_indices_buffer: torch.Tensor | None = None,
        indexer: Any | None = None,
        **mla_args: Any,
    ) -> None:
        if any([alibi_slopes, sliding_window, logits_soft_cap]):
            raise TritonMLASparseError(
                "TritonMLASparseImpl does not support alibi, sliding window, "
                "or logits soft cap."
            )
        if kv_cache_dtype not in _UNQUANTIZED_KV_DTYPES:
            raise TritonMLASparseError(
                "TritonMLASparseImpl supports only a bf16/fp16 KV cache, got "
                f"{kv_cache_dtype!r}"
            )
        if mla_args.get("sinks") is not None:
            raise TritonMLASparseError("TritonMLASparseImpl does not support sinks")
        mla_args.pop("sinks", None)
        super().__init__(
            num_heads,
            head_size,
            scale,
            num_kv_heads,
            alibi_slopes,
            sliding_window,
            kv_cache_dtype,
            logits_soft_cap,
            attn_type,
            kv_sharing_target_layer_name,
            indexer=indexer,
            topk_indices_buffer=topk_indices_buffer,
            **mla_args,
        )
        assert self.topk_indices_buffer is not None, (
            "Indexer or topk_indices_buffer required for sparse MLA"
        )
        self.supports_quant_query_input = False
        self.init_triton_state(
            self.topk_indices_buffer.shape[0],
            self.topk_indices_buffer.shape[1],
            self.topk_indices_buffer.device,
        )

    def init_triton_state(
        self, max_tokens: int, row_width: int, device: torch.device
    ) -> None:
        """Allocate the per-layer constants the kernels read.

        `row_indptr[t] = t * row_width` makes each converted top-k row one
        ragged segment; allocated once so CUDA graphs bake a stable pointer.
        """
        self.row_width = row_width
        self.row_indptr = (
            torch.arange(max_tokens + 1, dtype=torch.int32, device=device) * row_width
        )
        self.num_sms = (
            torch.cuda.get_device_properties(device).multi_processor_count
            if device.type == "cuda"
            else 1
        )

    def _forward_mqa_kernel(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        valid_counts: torch.Tensor,
        *,
        layer: AttentionLayer,
        block_size: int,
        is_decode: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if isinstance(q, tuple):
            ql_nope, q_pe = q
            q = ql_nope if q_pe.shape[-1] == 0 else torch.cat((ql_nope, q_pe), dim=-1)
        num_tokens, num_heads, head_dim = q.shape
        rope_dim = head_dim - self.kv_lora_rank
        kv_rows, _ = flat_kv_row_view(kv_cache, block_size)
        kv = kv_rows.unsqueeze(1)

        width = topk_indices.shape[1]
        if width == self.row_width and num_tokens < self.row_indptr.shape[0]:
            indptr = self.row_indptr[: num_tokens + 1]
        else:
            indptr = (
                torch.arange(num_tokens + 1, dtype=torch.int32, device=q.device) * width
            )
        # Converted rows are contiguous with `width` entries each.
        indices = topk_indices.contiguous().view(-1)

        output = torch.empty(
            (num_tokens, num_heads, self.kv_lora_rank),
            dtype=q.dtype,
            device=q.device,
        )
        if num_tokens == 0:
            return output, None
        plan = (
            plan_decode(num_tokens, num_heads, head_dim, width, self.num_sms)
            if is_decode
            else None
        )
        if plan is not None and plan.num_splits > 1:
            rocm_sparse_attn_decode_bf16(
                q=q,
                kv=kv,
                scale=self.scale,
                head_dim=head_dim,
                nope_head_dim=self.kv_lora_rank,
                rope_head_dim=rope_dim,
                attn_sink=None,
                output=output,
                ragged_indices=indices,
                ragged_indptr=indptr,
                num_splits=plan.num_splits,
                launch=plan.launch,
            )
        else:
            rocm_sparse_attn_prefill(
                q=q,
                kv=kv,
                indices=None,
                topk_length=None,
                scale=self.scale,
                head_dim=head_dim,
                nope_head_dim=self.kv_lora_rank,
                rope_head_dim=rope_dim,
                attn_sink=None,
                output=output,
                ragged_indices=indices,
                ragged_indptr=indptr,
                launch=prefill_launch(head_dim),
            )
        return output, None
