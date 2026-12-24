# Qwen4 MoE (Qwen4-35B-A3B)

## Scope

Serving `Qwen/Qwen4-35B-A3B` checkpoints (HF `model_type: qwen4_moe`,
architecture `Qwen4MoeForConditionalGeneration`) on this fork's existing
`Qwen4Exp` model, which already serves Qwen3.8-Flash-Next. The two share one
architecture (llama.cpp maps both to ggml `qwen4exp`, and their configs have
the same keys with different sizes), so the work is plumbing:

* config parsing without transformers' `qwen4_moe` classes,
* architecture registration everywhere Qwen4Exp is listed,
* the checkpoint's native tokenizer/chat encoder (`tokenizer_mode=qwen4`),
* the `qwen4` reasoning and tool parsers.

This is a port of the functional parts of upstream vLLM 937ab3837e
("[Model] Add Qwen4 MoE (#71659)").

Not in scope (left upstream): the Rust renderer/parsers, AMD QSA changes,
NVFP4 QSA KV cache, the QSA block-index refactor and HiSparse split, SM100
HC kernel shape dispatch (2048/256), GDN prefill/decode fusions and PDL
flags, and server-owned chat-template kwarg validation. None change model
semantics; the SM100/SM90 fused HC kernels gate on Qwen3.8's exact shapes and
fall back to the generic path for 2048/256, which is the path SM8x always
takes.

## Data flow

1. `HFConfigParser.parse` (`vllm/transformers_utils/config.py`) sees
   `model_type == "qwen4_moe"`, renames the text/vision sub-configs to
   `qwen4_exp_text` / `qwen4_exp_vision` and the root to `qwen4_exp`, and
   builds `transformers.Qwen4ExpConfig`. `architectures` stays
   `["Qwen4MoeForConditionalGeneration"]`.
2. `ModelConfig` resolves the architecture through the registry
   (`vllm/model_executor/models/registry.py`), which maps
   `Qwen4MoeForConditionalGeneration` to
   `vllm.models.qwen4_exp.Qwen4ExpForConditionalGeneration` (NVIDIA or AMD
   implementation chosen in the package `__getattr__`).
   `MODELS_CONFIG_MAP` applies `Qwen4ExpForConditionalGenerationConfig`.
3. With `tokenizer_mode=auto` the architecture selects `qwen4`
   (`vllm/config/model.py`): the tokenizer registry loads it as an HF
   tokenizer (`CachedHfTokenizer`); the repo's `auto_map` gives
   `tokenization_qwen4.Qwen4Tokenizer` (tiktoken BPE), so
   `--trust-remote-code` is required.
4. Chat requests go to `Qwen4Renderer` (`vllm/renderers/qwen4.py`): tool
   results are reordered to match their calls, messages are parsed with
   `content_format="openai"` and `normalize_for_jinja=False` (tool-result
   parts stay separate), and the tokenizer's own `apply_chat_template`
   returns token IDs. `thinking` maps to `enable_thinking`,
   `reasoning_effort="none"` to `"off"`; Jinja templates and
   `continue_final_message` are rejected.
5. Output parsing uses `Qwen4Parser` (`vllm/parser/qwen4.py`), registered as
   reasoning parser `qwen4` and tool parser `qwen4`: Qwen3's grammar, thinking
   off for `enable_thinking=False`, `thinking=False` or
   `reasoning_effort in {"off","none"}`, tool calls only on the `<tool_call>`
   control token, and `spaces_between_special_tokens=False` by default.
6. Engram/PLE (`vllm/config/engram.py`), breakable CUDA graphs
   (`vllm/config/vllm.py`) and the PLE DP-shared group
   (`vllm/distributed/parallel_state.py`) list the new architecture beside
   Qwen4Exp's.

## Files

| File | Role |
|---|---|
| `vllm/transformers_utils/config.py` | `qwen4_moe` -> `Qwen4ExpConfig` adapter in `HFConfigParser.parse` |
| `vllm/model_executor/models/registry.py` | `Qwen4MoeForConditionalGeneration` -> Qwen4Exp implementation |
| `vllm/model_executor/models/config.py` | `MODELS_CONFIG_MAP` entry |
| `vllm/config/model.py` | `TokenizerMode` `"qwen4"`, auto selection |
| `vllm/config/engram.py`, `vllm/config/vllm.py`, `vllm/distributed/parallel_state.py` | architecture lists |
| `vllm/tokenizers/registry.py` | `qwen4` -> `CachedHfTokenizer` |
| `vllm/renderers/qwen4.py`, `vllm/renderers/registry.py` | `Qwen4Renderer` |
| `vllm/renderers/chat_utils/chat_message.py` | `normalize_for_jinja` flag on `parse_chat_messages[_async]` |
| `vllm/parser/qwen4.py`, `vllm/parser/engine/registered_adapters.py` | `Qwen4Parser`, its reasoning/tool adapters |
| `vllm/reasoning/qwen4_engine_reasoning_parser.py`, `vllm/tool_parsers/qwen4_engine_tool_parser.py` | registry modules (`qwen4`) |
| `tests/models/qwen4_exp/test_config.py` | `test_qwen4_moe_checkpoint_config_loads` |
| `tests/renderers/test_qwen4.py`, `tests/parser/engine/test_parser_engine.py` | renderer and parser behaviour |

## Serving

```
vllm serve <model> --trust-remote-code \
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4
```

With the GGUF plugin, `<model>` is the GGUF and `--tokenizer
Qwen/Qwen4-35B-A3B` supplies config and tokenizer; the plugin keeps the
`Qwen4MoeForConditionalGeneration` architecture so step 3 applies.

## Invariants and constraints

* A `qwen4_moe` config always becomes `model_type == "qwen4_exp"` with the
  original architecture name preserved; anything keyed on the architecture
  must list both `Qwen4ExpFor*` and `Qwen4MoeForConditionalGeneration`.
* The `qwen4` renderer never renders a Jinja template; it fails if the loaded
  tokenizer lacks a native `apply_chat_template` (i.e. without
  `--trust-remote-code`).
* Transformers is pinned below its first `qwen4_moe` release; remove the
  config adapter once the pinned version parses `qwen4_moe` itself.

## MTP speculative decoding from a GGUF

`--speculative-config '{"method":"mtp","num_speculative_tokens":2}'` drafts
with the checkpoint's MTP block (`Qwen4ExpMTP`, `vllm/models/qwen4_exp/nvidia/mtp.py`).
With the GGUF plugin the block is `blk.<num_hidden_layers>` of the same file
and the plugin's `Qwen4ExpMtpGGUFAdapter` maps it. Two things in `mtp.py`
make that work:

* `_draft_quant_config` returns the target's `vllm_config.quant_config` when
  the load format is `gguf` and the draft config would be the same type: the
  GGUF loader registers the draft's unquantized modules and expert specs on
  that object before the model is built, and a freshly built draft config
  would drop them (the indexer's bf16 `index_qk_proj` then gets a GGUF method).
* Under pipeline parallelism the draft runs on the last stage, which has no
  target input embedding. Upstream's loader now builds the target's embedding
  on that stage for the drafter (`build_target_embed_for_drafter`), so
  `Qwen4ExpMTP` no longer sets `has_own_embed_tokens` or loads its own; the
  LM head is still shared from the target.

Measured on 2x RTX 3090 (PP=2): k=2 accepts ~60% of drafts and lifts
single-stream decode by ~45%; k=3 is slower than k=2. Greedy outputs drift
within the batch-shape noise of the non-speculative path.

### Drafting over a vocabulary subset

The draft's LM head dominates a draft step (Qwen3.8-Flash-Next: Q6_K
[248320 x 2560], ~0.74 ms of ~1.3 ms per draft token on an RTX 3090).
`VLLM_MTP_DRAFT_VOCAB_SIZE=N` (envs.py, default 0 = off) makes
`Qwen4ExpMTP.compute_logits` score only LM head rows `[0, N)` plus the special
tokens from the first of bos/eos/pad to the end of the vocabulary
(`_draft_vocab_ranges`; end of turn, thinking and tool markers live there),
with -inf for every other id (`_subset_logits`). It works on an unquantized
head (`F.linear` on row slices) and a GGUF one (the plugin's
`_fused_mul_mat_gguf` op on packed row slices); any other head, or tensor
parallelism > 1, keeps the full vocabulary.

Only drafting changes: the target verifies against its full vocabulary, so the
output is unchanged; a token outside the subset is simply never drafted (that
position is rejected). BPE ids are roughly in merge order, so low ids are the
common ones: Qwen3.8's tokenizer keeps 90% of code tokens and 74% of an
English chat turn below 32768, 98% / 86% below 65536 (CJK text is mostly above
131072). Flash-Next, PP=3, k=2, N=32768: single stream 103 -> 109 tok/s with
acceptance unchanged on English prose.

Tests: `tests/models/qwen4_exp/test_mtp_draft_vocab.py`.
