# Overview

description: |
  Alternative Rust frontend to the vLLM engine. Serves OpenAI-compatible HTTP
  and a gRPC `Generate` service, lowers requests through a tokenize/chat-template
  pipeline, and talks to the Python engine-core southbound over ZMQ + msgpack.

subsystems: |
  - server (`src/server`)            HTTP + gRPC entry points, request/response DTOs.
  - chat (`src/chat`)                Chat-template rendering, tool/reasoning parsing → TextRequest.
  - text (`src/text`)                Tokenization + lowering: TextRequest → GenerateRequest.
  - llm (`src/llm`)                  GenerateRequest → EngineCoreRequest; the `Llm` trait the server serves.
  - remote-llm (`src/remote-llm`)    `Llm` over a remote worker's gRPC `Generate` service (`GrpcLlm`).
  - engine-core-client (`src/...`)   ZMQ msgpack transport + southbound DTOs (EngineCore{Request,SamplingParams,Output}).
  - tokenizer / tool-parser / reasoning-parser / metrics  supporting crates.

data_flow: |
  Inbound HTTP (CompletionRequest / ChatCompletionRequest) or gRPC
  (pb::GenerateRequest) → vllm_text::SamplingParams + Prompt → lower_sampling_params
  → EngineCoreSamplingParams → EngineCoreRequest → ZMQ (rmp_serde to_vec_named) →
  Python engine-core. Outputs return as EngineCoreOutputs over ZMQ and are decoded
  back up to the response DTOs.

  The server is configured by a `ServerConfig` (model files, listeners, API
  behavior) plus an `LlmSource`: `EngineCore(EngineCoreConfig)` when it connects
  engine-core itself, or `Provided(Box<dyn Llm>)` for a caller-built `Llm` such
  as `GrpcLlm`. Routes and startup steps that drive the engine-core client
  (admin, LoRA, steering-module registration) exist only in the first case.

  Backend file resolution: the frontend loads the tokenizer + config + chat
  template from `--model` by default. Upstream's `--tokenizer` /
  `--tokenizer-revision` (tokenizer files and chat template) and
  `--hf-config-path` (`config.json` / `generation_config.json`) override those
  sources (ModelArgs::file_sources → ModelFileSources → ResolvedModelFiles::from_sources)
  and are also forwarded to the managed Python engine. This supersedes the fork's
  earlier frontend-only `--tokenizer`, which resolved every backend file from the
  tokenizer path: for a GGUF model whose tokenizer the Rust `tokenizers` crate
  cannot extract, pass both `--tokenizer <dir>` and `--hf-config-path <dir>`.

# Features Index

features:
  steering_capture:
    description: Per-request activation steering and capture forwarded to engine-core.
    entry_points:
      - src/server/src/routes/openai/completions/convert.rs
      - src/server/src/routes/openai/chat_completions/convert.rs
      - src/server/src/grpc/convert.rs
    depends_on: [text lowering, engine-core-client southbound DTOs]
    doc: docs/features/steering_capture.md
