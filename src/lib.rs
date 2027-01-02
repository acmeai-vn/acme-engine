//! Engine suy luận GGUF viết bằng Rust — bản v5 (GPU subgroup/1-submit fast path, CPU repacked 4×8 GEMM/GEMV, Vectorized Parallel Flash-Attn & KV Q8_G, OpenAI HTTP/SSE, Grammar/Tools, Speculative Decoding).
//!
//! Xem `docs/B-v0-spec.md`, `docs/B-v1-spec.md`, `docs/B-v2-spec.md`, `docs/B-v3-spec.md`, `docs/B-v4-spec.md` và `docs/B-v5-spec.md`.

pub mod bench;
pub mod cuda_build_spec;
pub mod eagle3;
pub mod error;
pub mod gguf;
#[cfg(feature = "gpu-wgpu")]
pub mod gpu;
pub mod gpu_backend;
pub mod gpu_config;
#[cfg(feature = "gpu-cuda")]
pub mod gpu_cuda;
#[cfg(feature = "gpu-vulkan")]
pub mod gpu_vk;
pub mod grammar;
pub mod json;
pub mod kv_cache;
pub mod kv_paged;
pub mod kvbits;
pub mod model;
pub mod ops;
pub mod parity;
pub mod profile_kernels;
pub mod quantize;
pub mod sampler;
pub mod server;
pub mod speculative;
pub mod testkit;
pub mod thread_pool;
pub mod tokenizer;

pub use bench::{run_bench, BenchConfig, BenchResult};
pub use eagle3::{
    Eagle3Config, Eagle3Runner, Eagle3SessionState, Eagle3State, Eagle3Weights, EagleGpuFeatSource,
    EagleGpuQuant, EagleGpuStepOut, EagleMatrix, MMEG_DTYPE_F16, MMEG_HEADER_BYTES, MMEG_MAGIC,
    MMEG_VERSION,
};
pub use error::{AppError, Result};
pub use gguf::{GgmlType, GgufFile, TensorInfo, TensorView};
pub use gpu_config::{
    DeviceMode, GpuBackend, GpuOffload, DEFAULT_GPU_MIN_PROMPT, DEFAULT_GPU_PREFILL_CHUNK,
    MAX_GPU_PREFILL_CHUNK,
};
pub use grammar::{
    compile_json_object, compile_json_schema, compile_tool_call_grammar, parse_gbnf, Grammar,
    GrammarMatcher, GrammarSnapshot, ToolSchemaRef, VocabTrie,
};
pub use json::{parse_json, JsonValue, MAX_JSON_DEPTH};
pub use kv_cache::{
    kv_q8_group_size, kv_q8_groups_per_head, CpuPagedKvPool, KvCache, KvMode, KvType,
    DEFAULT_SINK_TOKENS,
};
pub use kv_paged::{
    compute_block_hashes, hash_kv_block, BlockHash, KvBlockAllocator, SlotBlockTable, KV_BLOCK_SIZE,
};
pub use kvbits::{KvBitsLayer, KvBitsWeights};
pub use model::{
    batched_decode_step, batched_decode_step_argmax, warm_batched_cuda_graphs, Model, ModelConfig,
    Session, SessionOptions,
};
pub use parity::{
    classify_stage, compare_traces, compute_logits_metrics, compute_stage_metrics,
    run_parity_check, DivergenceCategory, ForwardTrace, LayerTrace, LogitsMetrics, ParityConfig,
    ParityPhaseReport, ParityReport, StageDiff, StageMetrics,
};
pub use profile_kernels::{profile_kernels, KernelProfileReport, ProfileKernelsConfig};
pub use quantize::{
    load_quant_plan, parse_ggml_type_name, quantize_gguf, EmbedType, QuantType, QuantizeOptions,
    QuantizeStats,
};
pub use sampler::{Sampler, SamplerConfig};
pub use speculative::{
    check_vocab_compatibility, lookup_ngram_draft, PromptLookupConfig, PromptLookupRunner,
    PromptLookupSessionState, SpeculativeConfig, SpeculativeRunner, SpeculativeSessionState,
    SpeculativeStats, DEFAULT_DRAFT_TOKENS, DEFAULT_NGRAM_N, MAX_DRAFT_TOKENS, MAX_NGRAM_N,
    MIN_NGRAM_N,
};
pub use thread_pool::{default_threads, ThreadPool};

/// Phiên bản engine, lấy từ `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
