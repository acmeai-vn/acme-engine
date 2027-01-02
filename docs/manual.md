<p align="center">
  <a href="manual.md">English</a> | <a href="manual.vi.md">Tiếng Việt</a>
</p>

# Technical & Operations Manual — ACME Engine

| Field | Value |
|---|---|
| Product / Binary | **ACME Engine** (`acme-engine`, [`Cargo.toml`](../Cargo.toml)), **`AGPL-3.0-only`** |
| Minimum Toolchain | Rust **`1.89`** (`rust-version = "1.89"`, pinned in [`rust-toolchain.toml`](../rust-toolchain.toml)) |
| Component Specs (archive, VI) | [`B-v0`](specs/B-v0-spec.md) · [`B-v1`](specs/B-v1-spec.md) · [`B-v2`](specs/B-v2-spec.md) · [`B-v3`](specs/B-v3-spec.md) · [`B-v4`](specs/B-v4-spec.md) · [`B-v5`](specs/B-v5-spec.md) · [`B-v6`](specs/B-v6-spec.md) · [`B-v7`](specs/B-v7-spec.md) · [`B-ilp-quant`](specs/B-ilp-quant-spec.md) |
| Architecture & History | [`architecture.md`](architecture.md) · [`changelog.md`](changelog.md) · [`CODING_STANDARDS.md`](../CODING_STANDARDS.md) |

This manual summarizes **official support scope and out-of-scope limits**, **context & KV cache sizing rules**, **all source-level constants & exit codes**, **CLI/HTTP OpenAI API contracts**, **tuning guidance**, and **head-to-head benchmarks against `llama.cpp`**.

---

## Table of Contents

1. [Official Support Scope & Non-Goals](#1-official-support-scope--non-goals)
2. [Context Length, KV Cache & Memory Estimation](#2-context-length-kv-cache--memory-estimation)
3. [Reference Table of Constants, CLI Flags & Exit Codes](#3-reference-table-of-constants-cli-flags--exit-codes)
4. [End-to-End Pipeline & HTTP/OpenAI API Contract](#4-end-to-end-pipeline--httpopenai-api-contract)
5. [Tuning Guide, Quantization Quality & Roadmap](#5-tuning-guide-quantization-quality--roadmap)
6. [Detailed Comparison & Benchmarks vs. `llama.cpp`](#6-detailed-comparison--benchmarks-vs-llamacpp)

---

## 1. Official Support Scope & Non-Goals

| Area | Supported | Out of Scope / Known Limits | Source / Spec |
|---|---|---|---|
| **Model Architectures** | Decoder-only dense Transformer (Pre-RMSNorm, Half-Split & Interleaved RoPE, optional QK-norm, GQA/MQA/MHA, SwiGLU MLP, tied or separate embeddings). Verified on `Qwen3`, `MiniMind-3`, `Part A 78M`, `LLaMA`-style | **No MoE**, Encoder-Decoder, Vision/Multimodal, or `attention.value_length != attention.key_length` (returns `AppError::Unsupported`) | `v0 §2`, `v2 §2`; [`config.rs`](../src/model/config.rs#L50-L56) |
| **GGUF & Quantization** | Zero-copy `mmap` GGUF `v2`/`v3`; **`F32`, `F16`, `Q8_0`, `Q4_0`, `Q5_0`, `IQ4_NL`, `Q4_K`, `Q4_K_M`, `Q6_K`** + **two-constraint True-Fisher ILP (`--plan`, `profile-kernels`, `recalibrate_latency.py`, `acme-engine ppl`)** + offline `AquaPIC` compensation. Automatic fallback when `in_dim % 256 != 0`: `Q6_K → Q8_0`, `Q4_K → Q4_0` | **No `Q2_K`, `Q3_K`, `Q5_K`, `IQ1..IQ3`** (`AppError::UnsupportedTensorType`). `--llamacpp-layout` switches RoPE to interleaved `(2i, 2i+1)` only; it does **not** automatically un-permute `Wq`/`Wk` for every external `llama.cpp` GGUF | [`B-ilp-quant`](specs/B-ilp-quant-spec.md); [`quantize.rs`](../src/quantize.rs), [`gguf/types.rs`](../src/gguf/types.rs) |
| **Tokenizer & Chat Templates** | GPT-2 byte-level BPE (`tokenizer.ggml.model = "gpt2"`, 256 byte tokens) **and SentencePiece BPE (`"llama"`/`"spm"`) + Unigram Viterbi (`"t5"`/`"unigram"`)** (`<0xHH>` byte fallback, `add_space_prefix`, `<end_of_turn>`, XGrammar `VocabTrie`); `<= 10,000` cached pieces; built-in `auto` (GGUF auto-detection), `chatml`, `chatml-think`, `llama2`, `mistral`, `gemma`, `none`, and `<tool_call>` / `<tool_response>` for `Role::Tool` | **No BPE-dropout or full Jinja2 template engine** | [`bpe.rs`](../src/tokenizer/bpe.rs), [`spm.rs`](../src/tokenizer/spm.rs), [`template.rs`](../src/tokenizer/template.rs) |
| **KV Cache & Context** | `f32`, `f16`, **`q8` sub-group `Q8_G`** (`G=32` for `head_dim=128/96`, `G=16` for `head_dim=80`), and **`--kvbits <path.kvbits>`** (`MMKV` v1 **Absorbed Latent Attention** on `int4` group-32, CPU + Native Vulkan Split-K `dp4a`); `strict` or `shift` (`--sink-tokens`); GPU Split-K Flash-Decoding; `KvCache::truncate` (CPU + GPU) | **No vLLM-style 16-token PagedAttention**; `wgpu` backend does not yet support `KVBits`. In `serve`, any slot that triggers `shift` (`shift_count > 0`) clears its own Prefix Cache | [`kv_cache.rs`](../src/kv_cache.rs), [`kvbits.rs`](../src/kvbits.rs), [`scheduler.rs`](../src/server/scheduler.rs) |
| **GPU Backends** | Three optional GPU backends (`--gpu-backend <auto\|cuda\|vulkan\|wgpu>`): **`--features gpu-cuda`** (`0` extra crates, `sm_75+`, `6` `.cu` modules / **`71` kernels**: Split-K-16 Flash-Decoding `ACME_CUDA_SPLITK=0\|1`, Reg-WMMA FA2 & fused WMMA MMQ prefill `ACME_CUDA_PREFILL_MODE=auto\|mmq\|cublas`, PagedAttention (`KV_BLOCK_SIZE = 16`), `KVBits` Split-K `dp4a`, CUDA Graphs `ACME_CUDA_GRAPHS=0\|1`, `CudaEagleDraft`, [Colab 1-click](../notebooks/acme_engine_cuda_colab.ipynb)), **`--features gpu-vulkan`** (Native Vulkan 1.3 via dynamically loaded `ash =0.38.0`, **0 proc-macros, 0 C-SDK**, **56 GLSL→SPIR-V shaders**: `coopmat_128` `128×64` `BK=64`, 4 `mmq_small_{q4_k,q6_k,q4_0,q8_0}_dp4a` `B_TILE=9`, Wave32 `16`-row/WG `dp4a`, `Q6_K` `105×uvec4` zero-pad, `embed_tokens`, fused `qk_norm_rope + kv_append`, Split-K Flash-Decoding, 4 `KVBits` Split-K `dp4a` shaders, GPU masked `argmax_topk_pass1`, `VkVerifyBuffers` 1-submit, `VkEagleDraft`, `NumericBridge` trace), and **`--features gpu-wgpu`** (**35 `WGSL` shaders** for DX12 / Metal / WebGPU). Default **Hybrid**, optional Full-GPU (`--gpu-offload all`) | **No ROCm / Multi-GPU / Tensor Parallelism / distributed multi-node / SSD layer streaming**. CUDA `KVBits` requires `--kv-mode strict` | [`gpu/`](../src/gpu/), [`gpu_vk/`](../src/gpu_vk/), [`gpu_cuda/`](../src/gpu_cuda/) |
| **Weight Adapters** | Base weights inside GGUF | **No dynamic per-request LoRA adapter hot-swapping** | `v4 §2` |
| **HTTP Server & Networking** | Pure `std::net` HTTP/1.1 with **bounded worker pool** (`--max-connections`, `--http-workers`, `--read-timeout-ms`, `--write-timeout-ms`, `503` + `Retry-After`), **HTTP/1.1 Keep-Alive** (`--keep-alive-timeout-ms`, `--keep-alive-max-requests`), **per-request inference timeout** (`--request-timeout-ms` → `504`), **structured NDJSON logs** (`--log-json`), `Transfer-Encoding` (`501`) / smuggling (`400`) guards, `GET /health` (`connections_active`/`max`), `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, `GET /metrics` (lock-free **`acme_*`** histograms: `ttft_ms`, `tpot_ms`, `queue_wait_ms`, `http_keepalive_requests_total`, `requests_timed_out_total`), chunked SSE, constant-time Bearer auth, CORS | **No built-in HTTP/2, gRPC, or TLS/HTTPS** (terminate TLS & rate limit with Nginx / Caddy / Cloudflare). SSE stays `Connection: close` and chunked request bodies are rejected | [`http.rs`](../src/server/http.rs), [`log.rs`](../src/server/log.rs), [`metrics.rs`](../src/server/metrics.rs), [`routes.rs`](../src/server/routes.rs) |
| **Grammar & Speculative** | **XGrammar** adaptive mask cache + JSON Schema (`type`, `properties`, `required`, `additionalProperties`, `enum`, `const`, `items`, `minItems`/`maxItems`, `anyOf`/`oneOf`, `$defs`/`$ref`, `minLength`/`maxLength`, `minimum`), GBNF, `VocabTrie`, triggered `<tool_call>`; **Speculative v2 + GPU EAGLE-3** lossless (`--draft-model`, `--draft-ngram <2..=6>`, or `--eagle3 <path.eagle3>`, `1..=8`, adaptive `K`, Auto-Bypass `K=0`, Vulkan 1-submit batched verify + `mmq_small_dp4a`) | JSON Schema lacks `pattern` regex and `maximum` (`minimum` checks `< 0` / `<= 0` only); `minLength`/`maxLength` clamped at `32`, `minItems`/`maxItems` at `16`; GBNF `[^...]` does not exclude multi-byte Unicode `> 0x7F`; `--draft-model` requires matching `vocab_hash`; only one of `--draft-model`/`--draft-ngram`/`--eagle3` may be active; `serve` runs speculative per slot; `chat` CLI does not yet wire speculative flags; no tree-attention verify yet | [`schema.rs`](../src/grammar/schema.rs), [`gbnf.rs`](../src/grammar/gbnf.rs), [`main.rs`](../src/main.rs) |

---

## 2. Context Length, KV Cache & Memory Estimation

### 2.1 How `--ctx-size` Is Resolved

ACME Engine reads the model's maximum context length from GGUF metadata `{arch}.context_length` (falling back to `2048` if absent). Default resolution differs by subcommand ([`main.rs`](../src/main.rs), [`bench.rs`](../src/bench.rs)):

| Command | Constant | Default When `--ctx-size` Is Omitted | Validation Rule |
|---|---|---|---|
| `inspect` | `DEFAULT_CTX_CAP = 2048` | `min(model.n_ctx, 2048)` for RAM estimate | Does not accept `--ctx-size` |
| `generate` | `DEFAULT_CTX_CAP = 2048` | `min(model.n_ctx, 2048)`; verifies room for `prompt + max_new_tokens + 1` (`strict`) or `sink_tokens + 2` (`shift`) | `need <= ctx <= model.n_ctx` (else `ContextOverflow`, exit `6`) |
| `chat` | `DEFAULT_CHAT_RESERVE = 512`, `DEFAULT_CTX_CAP = 2048` | `min(model.n_ctx, 2048)`; reserves at least `min(512, model.n_ctx)` tokens for multi-turn chat | `1 <= ctx <= model.n_ctx` |
| `bench` | `DEFAULT_CTX_CAP = 2048` | `min(model.n_ctx, 2048)` | `need <= ctx <= model.n_ctx` |
| `serve` | `DEFAULT_SERVER_CTX = 8192` | Total pool defaults to **`8192`**, split evenly across `--parallel`: `slot_ctx = total_ctx / parallel` | `32 <= slot_ctx <= model.n_ctx` |

> **Important note for `acme-engine serve`:**
> On a model with `n_ctx = 2048` (e.g., `Part A 78M`), omitting `--ctx-size` with `--parallel 4` gives `slot_ctx = 2048` (`<= model.n_ctx`, valid). Lowering `--parallel 2` while keeping `--ctx-size 8192` yields `slot_ctx = 4096 > 2048` and exits with `ContextOverflow`. For multi-tool requests (~567 prompt tokens), ensure `slot_ctx >= 1024`.

### 2.2 Context Overflow Modes (`--kv-mode`)

- **`--kv-mode strict` (default):** Stops and returns `AppError::ContextOverflow { pos, ctx }` when position exceeds `ctx`.
- **`--kv-paged` / `--no-kv-paged` (default on in `serve`):** Enables **PagedAttention (`KV_BLOCK_SIZE = 16`)** with a shared physical block pool (`CpuPagedKvPool` on CPU, `CudaKvPool` on CUDA), 128-bit chained prefix hashing, cross-slot prefix sharing, LRU eviction, admission control, invisible preemption, and 4 Prometheus metrics (`acme_kv_blocks_total`, `acme_kv_blocks_used`, `acme_kv_blocks_cached_prefix`, `acme_kv_preemptions_total`). Automatically falls back for `kvbits`, `--kv-mode shift`, speculative modes, and Vulkan/`wgpu`.
- **`--kv-mode shift`:** Pins `--sink-tokens` (default `DEFAULT_SINK_TOKENS = 4`) at the start, slides the trailing KV entries in-place, and re-rotates RoPE keys using negative delta angles (`fill_rope_tables_signed`) with `0` heap allocations (supported on CPU and GPU).
- **Interactions:** In `serve`, a shifted slot clears its `cached_tokens` to avoid stale Prefix Cache matches. Prefer `strict` (with sufficient `ctx`) when using `--draft-model` so `truncate(keep_len)` never encounters `KvPosMismatch`.

### 2.3 KV Cache Size Formulas & Reference Table

Let $L$ be layer count, $H_{kv}$ KV heads, $D$ `head_dim`, and $\text{ctx}$ positions allocated for **one slot**:

$$\text{KV}_{\text{f32}} = 2 \cdot L \cdot \text{ctx} \cdot H_{kv} \cdot D \cdot 4 \text{ bytes}$$

$$\text{KV}_{\text{f16}} = 2 \cdot L \cdot \text{ctx} \cdot H_{kv} \cdot D \cdot 2 \text{ bytes}$$

$$\text{KV}_{\text{q8}} = 2 \cdot L \cdot \text{ctx} \cdot H_{kv} \cdot (D + 4) \text{ bytes} \quad (\text{1-byte } i8/\text{elem} + 4\text{-byte } f32\text{ scale/head})$$

| Model (from `acme-engine inspect`) | `--ctx-size` (1 slot) | `kv=f32` | `kv=f16` | `kv=q8` |
|---|---:|---:|---:|---:|
| **`MiniMind-3` (64M)** — `arch=qwen3, L=8, d=768, H=8, Hkv=4, D=96, I=2432, V=6400, n_ctx=32768, qk_norm=true, tied=true` | `2048` | `48.0 MB` | `24.0 MB` | **`12.5 MB`** |
| **`MiniMind-3` (64M)** (`serve --parallel 4 --ctx-size 4096` → `1024/slot`) | `1024` × 4 | `96.0 MB` total | `48.0 MB` total | **`25.0 MB` total** |
| **`Part A 78M` (synthetic)** — `arch=minimind, L=12, d=640, H=8, Hkv=4, D=80, I=2048, V=24000, n_ctx=2048, qk_norm=true, tied=true` | `2048` | `60.0 MB` | `30.0 MB` | **`15.8 MB`** |
| **`Part A 78M`** (`serve --parallel 4 --ctx-size 2048` → `512/slot`) | `512` × 4 | `60.0 MB` total | `30.0 MB` total | **`15.8 MB` total** |
| **`Qwen3-0.6B`** — `arch=qwen3, L=28, d=1024, H=16, Hkv=8, D=128, I=3072, V=151936, n_ctx=40960, qk_norm=true, tied=true` | `2048` | `448.0 MB` | `224.0 MB` | **`115.5 MB`** |
| **`Qwen3-0.6B`** (`serve --parallel 4 --ctx-size 4096` → `1024/slot`) | `1024` × 4 | `896.0 MB` total | `448.0 MB` total | **`231.0 MB` total** |

*(Sizes use MiB units (`1024²` bytes), matching `kv_mb` in `bench/results.csv`.)*

---

## 3. Reference Table of Constants, CLI Flags & Exit Codes

### 3.1 Configuration Constants & Hard Limits

| Subsystem | Constant / CLI Flag | Default | Valid Range / Limit | Source |
|---|---|---|---|---|
| **Sampling** | `--max-new-tokens` (`--max-tokens`, `-n`) | `256` (`DEFAULT_MAX_NEW_TOKENS`) | `>= 0` | [`main.rs`](../src/main.rs#L39) |
| | `--temperature` | `0.8` (`DEFAULT_TEMP`) | `0.0` = greedy argmax | [`main.rs`](../src/main.rs#L41) |
| | `--top-k` | `40` (`DEFAULT_TOP_K`) | `0` = disable top-k filter | [`main.rs`](../src/main.rs#L42) |
| | `--top-p` | `0.9` (`DEFAULT_TOP_P`) | `(0.0, 1.0]` | [`main.rs`](../src/main.rs#L43) |
| | `--repeat-penalty` / `repeat_last_n` | `1.05` / `64` | Applied once per unique token in window | [`main.rs`](../src/main.rs#L44-L45) |
| | `--seed` | `42` (`DEFAULT_SEED`) | Deterministic RFC 8439 `ChaCha20Rng` | [`main.rs`](../src/main.rs#L46) |
| **Prefill & CPU** | `--prefill-batch` (`DEFAULT_PREFILL_BATCH`) | `512` | `1..=512` (`MAX_PREFILL_BATCH`); prompts `<= 4` fall back to `step` (`PREFILL_BATCH_MIN_TOKENS = 5`) | [`ops/matmul.rs`](../src/ops/matmul.rs#L17-L21) |
| | CPU Flash-Attention `FLASH_BK` | `64` | `STACK_HEAD_CAP = 512` (heap fallback if `head_dim > 512`) | [`ops/flash_attn.rs`](../src/ops/flash_attn.rs#L16-L18) |
| | `ThreadPool` (`--threads`, `--pin-threads`) | `auto` (estimated physical cores) | `>= 1`; `MIN_CHUNK_ROWS = 16`, `PARALLEL_ROW_THRESHOLD = 64`, `50 µs` spin | [`thread_pool.rs`](../src/thread_pool.rs#L16-L26) |
| **GPU (`gpu-vulkan` / `gpu-wgpu`)** | `--device` / `--gpu-backend` / `--gpu-offload` | `auto` / `auto` / `prefill` | `device`: `auto\|cpu\|gpu`; `gpu-backend`: `auto\|vulkan\|wgpu`; `offload`: `prefill\|all\|layers:<n>` | [`gpu_config.rs`](../src/gpu_config.rs) |
| | `--kvbits <path.kvbits>` | off | Loads `MMKV` v1 sidecar (`KvType::KvBits`, CPU & Native Vulkan) | [`kvbits.rs`](../src/kvbits.rs) |
| | `--gpu-min-prompt` / `--gpu-prefill-chunk` | `64` / `512` | `--gpu-prefill-chunk`: `1..=512` (`MAX_GPU_PREFILL_CHUNK`, default `512` since `v7.1`); `GPU_ALIGN = 4` B | [`gpu_config.rs`](../src/gpu_config.rs#L9-L15) |
| **Server & Scheduler** | `--host` / `--port` | `127.0.0.1` / `8080` | `port: u16` (`0` = ephemeral port in tests) | [`server/http.rs`](../src/server/http.rs#L13-L14) |
| | `--parallel` | `4` (`DEFAULT_PARALLEL_SLOTS`) | `1..=16` (`MAX_PARALLEL_SLOTS`) | [`server/scheduler.rs`](../src/server/scheduler.rs#L22-L23) |
| | `--ctx-size` (`serve`) / `--prefill-chunk` / `--max-queue` | `8192` / `128` / `32` | `slot_ctx >= 32`; `prefill_chunk >= 1`; `max_queue >= 1` (`503` on overflow) | [`server/scheduler.rs`](../src/server/scheduler.rs#L24-L26) |
| | `MAX_HEADER_BYTES` / `--max-body-bytes` / `--read-timeout-ms` | `32 KiB` / `4 MiB` / `10,000 ms` | `32 KiB` header cap; `413` on oversized body; `401` on invalid Bearer token | [`server/http.rs`](../src/server/http.rs#L15-L17) |
| **JSON & Grammar** | `MAX_JSON_DEPTH` / `MAX_SCHEMA_DEPTH` | `64` / `24` | Deeper/malformed JSON rejected cleanly | [`json.rs`](../src/json.rs#L11), [`schema.rs`](../src/grammar/schema.rs#L91) |
| | `GrammarMatcher` (`MAX_ACTIVE_STACKS`, `POOL_INITIAL_CAP`) | `256` / `16,384` | `compute_mask`, `mask_logits`, `advance_token`: **0 heap alloc** | [`matcher.rs`](../src/grammar/matcher.rs#L9-L11) |
| **Speculative** | `--draft-tokens` / `--draft-adaptive` | `4` / off | `1..=8` (`MAX_DRAFT_TOKENS`); raises `K` when EMA accept `> 0.80`, lowers `< 0.45` | [`speculative.rs`](../src/speculative.rs#L12-L13) |
| **GGUF, Quant & BPE** | `MAX_STRING_BYTES` / `MAX_ARRAY_PREALLOC` / `MAX_ARRAY_DEPTH` | `64 MiB` / `65,536` / `8` | Protects against OOM on corrupt GGUFs; `GGUF_ALIGNMENT = 32` | [`gguf/reader.rs`](../src/gguf/reader.rs#L17-L23) |
| | `--verify` thresholds on `quantize` | `Q8_0>=0.98`, `Q6_K>=0.97`, `Q4_K>=0.90`, `Q4_0>=0.85` | Cosine similarity vs reference F32 vector | [`quantize.rs`](../src/quantize.rs#L22-L25) |
| | `Bpe` cache | `MAX_CACHE_ENTRIES = 10_000` | Requires `tokenizer.ggml.model = "gpt2"` + all 256 byte tokens | [`tokenizer/bpe.rs`](../src/tokenizer/bpe.rs#L24) |
| **Benchmark** | `--n-prompt` / `--tokens` (`--n-gen`) | `512` / `128` | Exports 14-column UTF-8 CSV (no BOM) | [`bench.rs`](../src/bench.rs#L18-L22) |

### 3.2 CLI Exit Codes (`AppError::exit_code()`)

Defined in [`src/error.rs`](../src/error.rs#L48-L61):

| Code | `AppError` Variants | Meaning |
|---:|---|---|
| `0` | — | Success |
| `1` | `UnsupportedTensorType`, `KvPosMismatch`, `Tokenizer`, `InvalidInput`, `Unsupported` | General runtime / input error |
| `2` | `Cli` | Invalid CLI argument |
| `3` | `Io`, `BadGguf`, `UnsupportedVersion` | File I/O error, bad magic, or unsupported GGUF version |
| `4` | `MissingMetadata`, `BadMetadataType` | Missing or wrongly typed GGUF metadata |
| `5` | `MissingTensor`, `ShapeMismatch` | Missing tensor or shape mismatch |
| `6` | `ContextOverflow` | `pos >= max_ctx` or `--ctx-size > model.n_ctx` |
| `7` | `Gpu` | GPU init/execution error or `--device gpu` without GPU feature |
| `8` | `Grammar` | Invalid JSON Schema / GBNF or dead grammar state |
| `9` | `Server` | HTTP bind failure or invalid server scheduler config |

---

## 4. End-to-End Pipeline & HTTP/OpenAI API Contract

### 4.1 Pipeline from HuggingFace to Serving

```bash
# 1. Convert HuggingFace (.safetensors) to normalized F16 GGUF (with parity check)
python tools/convert_hf_to_gguf_v0.py \
    --model ./checkpoints/parta-78m \
    --out ./models/parta-78m-f16.gguf --dtype f16 --verify

# 2. Quantize to Q4_K_M with Q6_K embeddings/head (+ cosine verification)
./target/release/acme-engine quantize \
    --in ./models/parta-78m-f16.gguf \
    --out ./models/parta-78m-q4_k_m.gguf \
    --type q4_k_m --embed-type q6_k --verify

# 3. Inspect model metadata, GPU adapter, and VRAM estimate
./target/release/acme-engine inspect --gpu --model ./models/parta-78m-q4_k_m.gguf

# 4a. Long interactive terminal chat (KV cache + sliding window)
./target/release/acme-engine chat \
    --model ./models/minimind-3-q4_k_m.gguf --kv-type q8 --kv-mode shift

# 4b. OpenAI-compatible HTTP/SSE server + Continuous Batching + Metrics
./target/release/acme-engine serve \
    --model ./models/minimind-3-q4_k_m.gguf \
    --host 127.0.0.1 --port 8080 --parallel 4 --ctx-size 4096 --metrics
```

### 4.2 Endpoints & HTTP Status Codes (`acme-engine serve`)

- **Endpoints:**
  - `GET /health` → `{"status":"ok","model":...,"device":...,"slots_total":...,"slots_busy":...,"queue_depth":...}`
  - `GET /v1/models` → list of loaded models (`id`, `object="model"`, `owned_by="minimind"`).
  - `POST /v1/chat/completions` → `messages` (`system`, `user`, `assistant`, `tool`, `tool_calls`), `stream` + `stream_options.include_usage`, `stop` (`<= 4`), `temperature`, `top_k`, `top_p`, `repetition_penalty`, `seed`, `max_tokens` / `max_completion_tokens`, `response_format` (`json_object` | `json_schema` `strict=true`), `tools` & `tool_choice` (`none` | `auto` | `required` | `{"type":"function","function":{"name":...}}`).
  - `POST /v1/completions` → raw prompt completion (`stream`, `response_format`, `stop`, guardrail).
  - `GET /metrics` (when `--metrics` is enabled) → Prometheus exposition (`minimind_requests_total`, `minimind_requests_active`, `minimind_queue_depth`, `minimind_slots_total`, `minimind_slots_busy`, `minimind_prefill_tokens_total`, `minimind_decode_tokens_total`, `minimind_ttft_ms_sum`, `minimind_ttft_ms_count`, `minimind_prefix_cache_hits_total`, `minimind_prefix_cached_tokens_total`, `minimind_speculative_drafted_total`, `minimind_speculative_accepted_total`, `minimind_process_rss_bytes`).
- **HTTP status codes:** `400` (`invalid_request_error`: bad/over-depth JSON, wrong model, `slot_ctx` overflow, invalid schema), `401` (invalid Bearer token when `--api-key` is set), `404` (unknown route or metrics disabled), `413` (`payload_too_large` > `--max-body-bytes`), `503` (`queue_full` > `--max-queue`).

### 4.3 `curl` & Guardrail Examples

**1) `response_format: json_schema` (`strict: true`):**

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "minimind-3-q4_k_m.gguf",
    "messages": [{"role": "user", "content": "Suggest a simple vegetarian dish"}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "recipe",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {
            "title": {"type": "string"},
            "minutes": {"type": "integer"}
          },
          "required": ["title", "minutes"],
          "additionalProperties": false
        }
      }
    },
    "temperature": 0,
    "max_tokens": 96
  }'
```

**2) `--guardrail guardrail.json` (array or `{"rules":[...]}`):**

```json
{
  "rules": [
    {"pattern": "guaranteed cure", "mode": "block", "message": "Content exceeds medical advice policy."},
    {"pattern": "dietary supplement", "mode": "append_disclaimer", "message": "Note: informational only."}
  ]
}
```

*(Modes: `block`, `append_disclaimer`, `warn`; applied to both non-streaming responses and SSE completion events on `/v1/chat/completions` and `/v1/completions`.)*

---

## 5. Tuning Guide, Quantization Quality & Roadmap

### 5.1 Configuration Matrix

| Scenario | Recommended Flags | Rationale |
|---|---|---|
| **Default desktop with iGPU / dGPU** | `--device auto --gpu-backend vulkan --gpu-offload prefill --gpu-prefill-chunk 512` | Hybrid default: fast GPU prefill + low-latency CPU decode |
| **Small–medium model (`~0.6B`) on GPU** | `--device gpu --gpu-backend vulkan --gpu-offload all --kv-type q8` | Native Vulkan `coopmat_128` + `dp4a`: `2448.9 / 79.1–80.7 tok/s` on Radeon 780M |
| **High-speed repetition / code editing** | Add `--draft-ngram 3 --draft-tokens 8 --draft-adaptive` | `0` extra VRAM; up to **`320.7 tok/s`** (`bench`) / **`266.1 tok/s`** (repeat) |
| **High-speed general generation (with EAGLE-3)** | Add `--eagle3 <model.eagle3> --draft-tokens 4 --draft-adaptive` | **`120.4–131.1 tok/s`** on `Q4_K_M`, **`50.2–77.4 tok/s`** on `F16`; Auto-Bypass protects hard prompts |
| **Long multi-turn chat exceeding `n_ctx`** | `--kv-mode shift --sink-tokens 4 --kv-type q8` | In-place sliding window + RoPE re-rotation (`0` heap alloc) |
| **Long context with minimal VRAM** | `--kvbits <model.kvbits> --gpu-backend vulkan --gpu-offload all` | **`57.3×` KV compression** (`4.4 MB` at `r=64`, `ctx=2304`), `62.0 tok/s` decode |
| **Prevent Windows TDR on long prompts** | `--gpu-prefill-chunk 128..256` (max `512`) | Splits compute submits within WDDM watchdog timeout |

### 5.2 Quantization Quality (`cargo test --release --test quant_quality`)

| Model | Variant | ΔPPL | Cosine (non-sink) | Top-1 Agreement | Recommendation |
|---|---|---:|---:|---:|---|
| `MiniMind-3` (`ppl_ref=57.1645`) | `Q8_0` | 0.44% | `0.999548` | `98.54%` | Near-lossless |
| `MiniMind-3` | `Q4_K_M` / `+ KV q8` | 6.34% / 6.66% | `0.9757` | `76.64%` | Speed + RAM sweet spot (`54 MB`) |
| `Qwen3-0.6B` (`ppl_ref=37.2622`) | `Q8_0` | 1.13% | `0.999325` | `98.28%` | Best when accuracy matters most |
| `Qwen3-0.6B` | `Q4_K_M` (`KV f32`) | 3.85% | `0.961956` | `74.14%` | Stable baseline |
| `Qwen3-0.6B` (`v5 Q8_G`, `G=32`) | `Q4_K_M + KV q8` | 6.26% | `0.969212` | **`77.78%`** | Matches `KV f32` Top-1 (`> 74%`) |
| `Qwen3-0.6B` (legacy `v2` per-head) | `Q4_K_M + KV q8` | 1.84% | `0.942437` | `66.09%` | Replaced by `Q8_G` in `v5` |

### 5.3 Roadmap

1. **Native CUDA `sm_75+` (active):** zero-dependency `gpu-cuda = []` modeled on [`jepa-rs`](https://github.com/acmeai-vn/jepa-rs) (`build.rs` multi-arch `.fatbin` + PTX, `ACME_CUDA_ARCHS`, `ACME_CUDA_CHECK_ONLY=1`, direct `libcuda` + `libcublasLt` FFI inside [`src/gpu_cuda/`](../src/gpu_cuda/), 6 `.cu` modules / `63` kernels under [`cuda/`](../cuda/), **`CUDA Graphs`**, `scripts/build_cuda.sh`, `6/6` `cuda_parity` PASS on Colab T4 at `v0.10.8` in `2.40s`). Includes LPT bank-free WMMA FA2 with direct FP16 `Q`/`O`, FP16 `QKV`/`Gate+Up` `cuBLASLt` intermediates, hardware `F2FP`, precomputed `rope_inv_freq`, fused `rmsnorm_f16`/`swiglu_f16`, and 4-row/warp `Q6_K` `lm_head` (**`kv=q8 pp512 14,686.0` `+46.2%`**, **`kv=f16 pp512 14,596.5` `+29.3%`**, **`pp2048 8,563.5` `95.8%`**, **`tg128 d=512 +4.4%`**, **`d=2048 +3.8%`**, **`ngram K=8 444.9` `1.75×`**, **`KVBits 1,757.0 / 131.0`**).
2. **PagedAttention (16-token KV blocks) & shared Prefix Cache:** lift fixed `slot_ctx = total_ctx / parallel` partitioning.
3. **Server & Speculative enhancements:** worker thread pool for HTTP accept, `Transfer-Encoding: chunked`, batched speculative verify inside Continuous Batching, `--draft-*`/`--eagle3` wired into `chat` CLI.
4. **Ecosystem expansion (as needed):** Multi-GPU, MoE architectures, SentencePiece, full Jinja2, expanded JSON Schema (`pattern`, `maximum`), and dynamic LoRA.

---

## 6. Detailed Comparison & Benchmarks vs. `llama.cpp`

Direct comparison of **ACME Engine** against **`llama.cpp b13141`** on **`AMD Ryzen 7 7840HS + AMD Radeon 780M Graphics`**.

### 6.1 Positioning, Size & Memory Safety

| Criterion | ACME Engine (`v0.4.0` baseline → `v0.9.3`) | `llama.cpp` (`b13141`) |
|---|---|---|
| **Language & Scale** | Pure Rust: `77` `.rs` files in `src/` + `56` Vulkan `.comp`/`.spv` + `35` `WGSL` shaders (`v0.9.3`) | C/C++ + multi-vendor kernels: hundreds of thousands of lines |
| **Build Dependencies** | Default & `gpu-vulkan`: **0 proc-macro crates** (`memmap2`, `half`, optional `ash` dynamic loader); `3.84 MB` Windows Vulkan binary | CMake + C++17; each GPU backend requires vendor SDK |
| **Memory Safety** | Checked by Rust borrow checker; `0 unsafe` in `gpu/`, `json.rs`, `grammar/`, `speculative.rs`, `eagle3.rs`, `kvbits.rs`, `parity.rs`, `server/` | Manual C/C++ memory & pointer management |
| **Target Sweet Spot** | Compact, auditable, embeddable Rust engine for **dense models (`<= 3B`)** on single workstation / VPS | Universal production engine from `50M` to `600B+` across multi-GPU clusters |

### 6.2 Model Architectures, GGUF & Quantization

| Criterion | ACME Engine | `llama.cpp` |
|---|---|---|
| **Architectures** | **Decoder-only dense** (`LLaMA`, `Qwen3`, `MiniMind`, `Part A 78M`; `key_length == value_length`) | **100+ architectures**: Dense, **MoE**, SSM/Hybrid, **Vision/Multimodal**, Embedding, Reranker |
| **GGUF Compatibility** | Zero-copy `mmap` GGUF `v2`/`v3`; distinguishes `model.vocab_size` (`151,936`) from `tokens.len()` (`151,669`) | Defines GGUF spec; requires `tokens.len() == 151,936` when loading padded `Qwen3` |
| **Quant Formats** | `F32`, `F16`, `Q8_0`, `Q4_0`, `Q5_0`, `IQ4_NL`, `Q4_K`, `Q4_K_M`, `Q6_K` + **True-Fisher ILP (`--plan`)** + `AquaPIC` | Full `F32`/`F16`/`BF16`/`Q8_0`/`Q4_0/1`/`Q5_0/1`/`Q2_K..Q6_K`/`IQ1..IQ4`/`TQ1/TQ2` + `imatrix` |
| **Dynamic LoRA** | Not yet supported | Multi-LoRA dynamic loading |

### 6.3 Backends, KV Cache & Serving

| Criterion | ACME Engine | `llama.cpp` |
|---|---|---|
| **CPU SIMD** | `AVX-512` (VNNI), `AVX2`, `ARM NEON`, `Scalar` oracle; `Repacked4x4`/`8x8` + bit-exact `ThreadPool` | `AVX-512` (VNNI/BF16), `AMX`, `AVX2`, `NEON`, `RVV`, `ggml-cpu-zen4` repacked GEMM |
| **GPU Backends** | **Native Vulkan 1.3** (`56` SPIR-V: `coopmat_128`, `mmq_small_dp4a`, `dp4a`, `VkEagleDraft`) + **`wgpu`** (`35` WGSL) | CUDA, Metal, **Vulkan (`KHR_coopmat`)**, ROCm, SYCL, OpenCL, RPC/Multi-GPU |
| **KV Cache** | `f32`, `f16`, **`Q8_G`**, **`KVBits` (`57.3×`)**, `strict`/`shift`, `truncate` | `f32`, `f16`, `bf16`, **`q8_0` block-32**, `q4_0/1`, `q5_0/1`, SWA + context shift |
| **Batching & Prefix Cache** | Fixed slot pool (`1..=16`), chunked prefill, `batched_decode_step`, Prefix Cache (`-76.2%` TTFT) | Continuous batching, GPU FA, Unified KV Cache, persistent Prompt Cache |

### 6.4 Tokenizer, Grammar, Speculative & HTTP Server

| Criterion | ACME Engine | `llama.cpp` |
|---|---|---|
| **Tokenizer & Template** | GPT-2 BPE + SentencePiece BPE/Unigram + built-in `auto`/`chatml`/`chatml-think`/`llama2`/`mistral`/`gemma`/`none` + `<tool_call>` | BPE, SentencePiece, Unigram, WordPiece + **Minja (Jinja2)** |
| **Grammar & Tool Calling** | **`XGrammar`** adaptive cache + server `GrammarCache` + **Vulkan GPU masked Top-K** (**`0.000 ms/tok`** 24k, **`0.014 ms/tok`** 151k, **`82.68` vs `82.29 tok/s`** free decode) + built-in `Guardrail` | Full JSON Schema→GBNF (`pattern`, numeric ranges, `llguidance`), model-specific tool parsers |
| **Speculative Decoding** | Draft model + **Prompt Lookup N-gram (`--draft-ngram`)** + **GPU EAGLE-3 (`VkEagleDraft` + Auto-Bypass)** + **Small-Batch `dp4a` verify** | Draft model + NGram / Prompt Lookup / Self-speculative / EAGLE |
| **HTTP Server & WebUI** | Pure `std::net` HTTP/1.1 (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/metrics`), Auth/CORS | `llama-server` with wider OpenAI API (`/v1/embeddings`, `/v1/rerank`, `/tokenize`, `/slots`), keep-alive, SSL, embedded WebUI |

### 6.5 When to Choose Which?

- **Choose ACME Engine when:** you want full ownership of a compact, zero-proc-macro pure-Rust inference stack (`~3.84 MB` Vulkan binary) embeddable directly into Rust products, with built-in `Guardrail`, `XGrammar` GPU masked Top-K, `KVBits` `57.3×` compression, `True-Fisher ILP`, `NumericBridge`, or fast Radeon/Vulkan GPU `EAGLE-3` / N-gram decoding on `64M–3B` dense models.
- **Choose `llama.cpp` when:** you need maximum compatibility across `100+` model architectures (`MoE`, `Vision`, `SentencePiece`, `Jinja2`, `IQ*`/`Q2_K..Q5_K`) or very large models (`1.5B–70B+`).

### 6.6 Head-to-Head Baseline: `v0.4.0` vs. `llama.cpp b13141` (`Qwen3-0.6B`)

Same-byte GGUF payloads (`qwen3-0.6b-q4_k_m.gguf` padded `tokens.len()` to `151,936`), `n_prompt = 512`, `n_gen = 128`, `threads = 8`:

| Variant & Mode | Engine / Backend | KV | `pp512` (tok/s) | `tg128` (tok/s) | `llama / ACME` |
|---|---|---|---:|---:|---|
| **`Q4_K_M` · CPU 8T** | **ACME `v0.4.0`** (`avx512`) | `f16` | `104.0` | `12.8` | Baseline |
| **`Q4_K_M` · CPU 8T** | **`llama.cpp`** (`ggml-cpu-zen4`, `-ngl 0`) | `f16` | **`1500.05 ± 111.43`** | **`94.94 ± 1.12`** | `14.4×` / `7.4×` |
| **`Q4_K_M` · CPU 8T** | **ACME `v0.4.0`** (`avx512`) | `q8` | `161.4` | `25.0` | Baseline |
| **`Q4_K_M` · CPU 8T** | **`llama.cpp`** (`ggml-cpu-zen4`, `-ngl 0`) | `q8_0` | **`1433.66 ± 51.03`** | **`35.80 ± 0.35`** | `8.9×` / `1.43×` |
| **`Q4_K_M` · Hybrid GPU** | **ACME `v0.4.0`** (`hybrid-vulkan+avx512`) | `q8` | `461.7` | `26.0` | — |
| **`Q4_K_M` · Full-GPU** | **ACME `v0.4.0`** (`wgpu-vulkan`) | `f16` | `446.0` | `43.7` | Baseline |
| **`Q4_K_M` · Full-GPU** | **`llama.cpp`** (`Vulkan ngl=99`) | `f16` | **`2484.41 ± 215.60`** | **`82.51 ± 0.17`** | `5.6×` / `1.89×` |
| **`Q4_K_M` · Full-GPU** | **ACME `v0.4.0`** (`wgpu-vulkan`) | `q8` | `468.4` | **`51.6`** | Baseline |
| **`Q4_K_M` · Full-GPU** | **`llama.cpp`** (`Vulkan ngl=99`) | `q8_0` | **`2391.41 ± 12.46`** | **`80.49 ± 0.44`** | `5.1×` / `1.56×` |
| **`Q8_0` · CPU 8T** | **ACME `v0.4.0`** (`avx512`) | `f16` | `100.9` | `12.7` | Baseline |
| **`Q8_0` · CPU 8T** | **`llama.cpp`** (`ggml-cpu-zen4`, `-ngl 0`) | `f16` | **`1559.98 ± 13.98`** | **`56.05 ± 1.55`** | `15.5×` / `4.4×` |
| **`Q8_0` · Full-GPU** | **ACME `v0.4.0`** (`wgpu-vulkan`) | `f16` | `534.3` | **`31.1`** | Baseline |
| **`Q8_0` · Full-GPU** | **`llama.cpp`** (`Vulkan ngl=99`) | `f16` | **`2445.65 ± 188.58`** | **`45.90 ± 0.07`** | `4.6×` / `1.48×` |

```powershell
# Reproduce on Windows (ACME Engine vs llama.cpp b13141)
.\target\release\acme-engine.exe bench --model <path-gguf-pad> --device gpu --gpu-backend vulkan --gpu-offload all --kv-type q8 --threads 8 --n-prompt 512 --tokens 128
.\target\release\acme-engine.exe bench --model <path-gguf-pad> --device cpu --kv-type q8 --threads 8 --n-prompt 512 --tokens 128
.\llama-bench.exe -m <path-gguf-pad> -ngl 99 -t 8 -p 512 -n 128 -r 3 -fa 1 -ctk q8_0 -ctv q8_0
.\llama-bench.exe -m <path-gguf-pad> -ngl 0  -t 8 -p 512 -n 128 -r 3 -fa 1 -ctk q8_0 -ctv q8_0
```

### 6.7 `v0.5.0` vs. `llama.cpp b13141` (`-pg 512,128`, `Qwen3-0.6B`)

| Config (`Qwen3-0.6B`, 8T) | `v0.4.0` (`pp512 / tg128`) | **`v0.5.0`** (`pp512 / tg128`) | `llama.cpp b13141` (`-pg 512,128`) | Notes |
|---|---:|---:|---:|---|
| **`Q4_K_M` · Full-GPU (`KV f16`)** | `446.0 / 43.7` | **`783.4 / 66.6`** | `2645.12 / 81.59` | `1.76×` prefill, `1.52×` decode vs `v0.4.0`; `82%` of `llama.cpp` GPU decode |
| **`Q4_K_M` · Full-GPU (`KV q8`)** | `468.4 / 51.6` | **`759.9 / 66.5`** | `2366.10 / 81.98` | `1.62×` prefill, `1.29×` decode; `81%` of `llama.cpp` decode (`Q8_G` Top-1 `77.78%`) |
| **`Q4_K_M` · Full-GPU (`KV f32`)** | — | **`592.2 / 61.4`** | — | Lossless KV on GPU |
| **`Q8_0` · Full-GPU (`KV f16`)** | `534.3 / 31.1` | **`653.3 / 39.8`** | `2489.29 / 45.56` | `87%` of `llama.cpp` GPU decode |
| **`Q4_K_M` · CPU 8T (`KV f16`)** | `104.0 / 12.8` | **`721.1 / 73.0`** | `1669.69 / 100.22` | `6.93×` prefill, `5.70×` decode vs `v0.4.0` |
| **`Q4_K_M` · CPU 8T (`KV q8`)** | `161.4 / 25.0` | **`558.6 / 63.5`** | `1537.65 / 36.98` | **`+71.7%` faster than `llama.cpp` CPU `q8_0` decode!** |
| **`Q4_K_M` · CPU 8T (`KV f32`)** | — | **`702.0 / 70.1`** | — | Matches `KV f16` CPU speed |
| **`Q8_0` · CPU 8T (`KV f16`)** | `100.9 / 12.7` | **`661.2 / 47.0`** | `1581.98 / 56.49` | `83%` of `llama.cpp` CPU decode |

*(Extra `MiniMind-3` `64M`, `Q4_K_M + KV q8`: CPU 4T **`3044.7 / 491.6`**, CPU 8T **`4685.7 / 544.8`**, Full-GPU **`3797.2 / 409.8 tok/s`**.)*

### 6.8 `v0.6.0` → `v0.6.1` (Packs A + B + C & CPU Straggler Fix)

| Config (`8T`, `pp512 / tg128`) | `v0.5.0` | `v0.6.0` *(Win Balanced)* | **`v0.6.1`** | `llama.cpp b13141` *(same window)* |
|---|---:|---:|---:|---:|
| **`Qwen3 Q4_K_M` · Full-GPU (`KV f16`)** | `783.4 / 66.6` | `751.0 / 60.0` | **`771.3 / 65.8`** *(load `157.1 ms`)* | `2654.06 / 81.94` |
| **`Qwen3 Q4_K_M` · Full-GPU (`KV q8`)** | `759.9 / 66.5` | `746.2 / 62.8` | **`792.9 / 71.6`** *(load `165.1 ms`)* | `2277.92 / 77.40` (`92.5%` decode) |
| **`Qwen3 Q8_0` · Full-GPU (`KV f16`)** | `653.3 / 39.8` | `641.6 / 38.5` | **`690.6 / 40.6`** *(load `173.6 ms`)* | `2454.69 / 45.29` (`89.6%` decode) |
| **`Qwen3 Q4_K_M` · CPU 8T (`KV f16`)** | `721.1 / 73.0` | `449.0 / 29.9` | **`522.5 / 70.4`** *(load `194.2 ms`)* | `1662.20 / 93.65` |
| **`Qwen3 Q4_K_M` · CPU 8T (`KV q8`)** | `558.6 / 63.5` | `350.1 / 24.9` | **`408.1 / 61.7`** *(load `198.5 ms`)* | `1416.47 / 33.65` (**`+83.4%`** decode) |
| **`Qwen3 Q8_0` · CPU 8T (`KV f16`)** | `661.2 / 47.0` | `375.4 / 19.9` | **`458.2 / 46.9`** *(load `197.6 ms`)* | `1569.87 / 55.11` (`85.1%` decode) |
| **`MiniMind-3` (`64M`) · CPU 8T (`q8`)** | `4685.7 / 544.8` | `2901.8 / 241.8` | **`3265.9 / 478.1`** *(load `13.3 ms`)* | — |

### 6.9 `v0.7.0` (Native Vulkan `coopmat` + `dp4a`) vs. `wgpu` vs. `llama.cpp b13141`

| Config (`pp512 / tg128`, 8T, Full-GPU) | `wgpu-vulkan` (`b5d3940`) | **`vulkan` (`b5d3940`)** | `llama.cpp b13141` (`-ngl 99`) | Comparison (`vulkan`) |
|---|---:|---:|---:|---|
| **`Qwen3-0.6B Q4_K_M` · `KV f16`** | `785.32 / 68.68` | **`1577.90 / 75.72`** *(load `122.5 ms`, RSS `1038.5 MB`)* | `2657.90 ± 23.26 / 81.54 ± 0.62` | **`2.01×`** `wgpu` prefill; `92.9%` `llama.cpp` decode |
| **`Qwen3-0.6B Q4_K_M` · `KV q8`** | `768.36 / 71.72` | **`1567.39 / 78.68`** *(load `117.2 ms`, RSS `1038.6 MB`)* | `2394.35 ± 21.61 / 81.02 ± 0.99` | **`2.04×`** `wgpu` prefill; `97.1%` `llama.cpp` decode |
| **`Qwen3-0.6B Q8_0` · `KV f16`** | `673.77 / 40.31` *(RSS `2336.5 MB`)* | **`1339.97 / 42.12`** *(RSS `1945.4 MB`)* | `2532.38 ± 7.62 / 45.66 ± 0.14` | **`1.99×`** `wgpu`, **`-391 MB`** RSS; `92.2%` decode |
| **`MiniMind-3` (`64M`) `Q4_K_M` · `KV q8`** | `3766.85 / 498.73` | **`6690.96 / 530.38`** *(load `5.8 ms`, RSS `166.0 MB`)* | — | **`1.78×`** `wgpu` prefill, **`+6.3%`** decode |

### 6.10 `v0.7.1` (`coopmat_128` + Wave32 `16`-row `dp4a` + Fused RoPE/KV) vs. `llama.cpp b13141`

| Config (`pp512 / tg128`, 8T, Full-GPU) | `v7.0` (`vulkan`) | `v7.1` (`wgpu-vulkan`) | **`v7.1` (`vulkan`)** | `llama.cpp b13141` (`-ngl 99`) | Comparison (`v7.1 vulkan`) |
|---|---:|---:|---:|---:|---|
| **`Qwen3-0.6B Q4_K_M` · `KV q8`** | `1567.39 / 78.68` | `807.63 / 68.39` | **`2428.20 / 76.25`** *(load `142.7 ms`, RSS `1039.0 MB`)* | `2379.73 ± 7.48 / 79.38 ± 0.91` | Prefill **`+2.0%` vs `llama.cpp`** (`1.55×` `v7.0`, `3.01×` `wgpu`) |
| **`Qwen3-0.6B Q4_K_M` · `KV f16`** | `1577.90 / 75.72` | `783.48 / 63.61` | **`2214.15 / 66.64`** *(load `178.0 ms`, RSS `1039.1 MB`)* | `2564.61 ± 55.27 / 77.72 ± 0.76` | `1.40×` `v7.0` (`2.83×` `wgpu`, `86.3%` `llama.cpp`) |
| **`Qwen3-0.6B Q8_0` · `KV f16`** | `1339.97 / 42.12` | `714.29 / 39.92` *(RSS `2336.3 MB`)* | **`2036.02 / 42.14`** *(RSS `1881.6 MB`)* | `2430.81 ± 39.23 / 44.32 ± 0.94` | `1.52×` `v7.0`, **`-454.7 MB`** RSS; `95.1%` decode |
| **`MiniMind-3` (`64M`) `Q4_K_M` · `KV q8`** | `6690.96 / 530.38` | `3782.82 / 457.76` | **`9907.93 / 565.76`** *(first `0.052 s`)* | — | `1.48×` `v7.0` (`2.62×` `wgpu`) |

### 6.11 ILP Phase 2 — `AquaPIC`, Stage 2 Kernel Opts & `KVBits` (`Qwen3-0.6B`)

| Config (`Qwen3-0.6B`, 8T, `pp512 / tg128`) | Disk / Peak RSS | **PPL (`vulkan`)** | `pp512` (`tok/s`) | **`tg128` (`tok/s`)** | vs. `llama.cpp b13141` |
|---|---:|---:|---:|---:|---|
| `llama.cpp b13141` (`q4_k_m-pad`, `kv=q8_0`) | `376.26 MiB` / — | — | `2393.88 ± 30.53` | `79.79 ± 0.51` | competitor baseline |
| `llama.cpp b13141` (`q4_k_m-pad`, `kv=f16`) | `376.26 MiB` / — | — | `2594.68 ± 48.97` | `79.94 ± 1.19` | competitor baseline |
| ACME `Q4_K_M` · Vulkan `kv=q8` (Stage 2) | `400.48 MB` / `1039 MB` | `97.3840` | **`2410.0`** | `75.7` | Prefill **`+0.7%`**, Decode `94.9%` |
| ACME `Q4_K_M` · Vulkan `kv=f16` (Stage 2) | `400.48 MB` / `1039 MB` | — | **`2410.0`** | `72.7` | Prefill `92.9%`, Decode `90.9%` |
| ACME `ilp-fast` RTN · Vulkan `kv=q8` | `369.61 MB` / `932 MB` | `102.8711` | `2368.7` | **`82.0`** | Decode **`+2.8%`** |
| **ACME `ilp-fast + AquaPIC`** (`damp=0.10`, `kv=q8`) | **`369.61 MB` / `931 MB`** | **`96.2087`** | `2358.0` | **`82.6`** | Decode **`+3.5%`**, `-30.9 MB` / `-108 MB` RSS |
| ACME `ilp-balanced` RTN · Vulkan `kv=q8` | `403.58 MB` / `1001 MB` | `96.6431` | `2290.7` | `74.5` | Decode `93.4%`, `-38 MB` RSS |
| ACME `ilp-balanced + AquaPIC` (`damp=0.10`) | `403.58 MB` / `1000 MB` | `98.5946` | `2302.8` | `74.7` | — |
| ACME `Q4_K_M` · CPU 8T `kv=f16 W4` (Stage 2) | `400.48 MB` / — | — | **`691.6`** *(+32.4%)* | **`75.4`** *(+7.1%)* | `W8`=`629.3 / 60.3` → keeps `Auto=W4` |

### 6.12 `v0.8.1` (Pack 1) & `v0.8.2` (Pack 2 — `KVBits` Split-K `dp4a`) vs. `llama.cpp b13141`

| Config (`Qwen3-0.6B`, Vulkan Full-GPU) | `KV` | `v0.8.0` | **`v0.8.2`** | `llama.cpp b13141` | Notes |
|---|---:|---:|---:|---:|---|
| `Q4_K_M` `kv=q8` (`pp512 / tg128`) | `126.0 MB` | `2410.0 / 75.7` | **`2432.9 / 80.7`** | `2374.29 / 80.76` | Prefill **`+2.5%`**, Decode **`99.9%`** |
| `Q4_K_M` `kv=f16` (`pp512 / tg128`) | `224.0 MB` | `2410.0 / 72.7` | **`2464.0 / 76.1`** | `2678.50 / 81.87` | Prefill `+54.0`, Decode `+3.4` (`92.9%`) |
| **`ilp-fast + AquaPIC` `kv=q8`** (`370 MB`, PPL `96.21`) | `126.0 MB` | `2358.0 / 82.6` | **`2346.7 / 84.8`** | `2374.29 / 80.76` | Decode **`+5.0%`**, `-30.9 MB`, `-108 MB` RSS |
| `KVBits r=64` (`pp512 / tg128`) | **`3.9 MB`** | `1573.7 / 30.3` | **`1753.6 / 69.5`** | — | **`2.29×`** faster decode |
| `KVBits r=64` (`pp2048 / tg128`, `ctx=2304`) | **`4.4 MB`** | `918.1 / 20.7` | **`1004.8 / 62.0`** | — | **`3.00×`** faster decode, **`94.4%`** of `q8` at **`1/32` KV** |
| `KVBits r=128` (`pp512 / tg128`) | **`7.9 MB`** | `1129.3 / 19.1` | **`1408.6 / 62.7`** | — | **`3.28×`** faster decode |
| `KVBits r=128` (`pp2048 / tg128`, `ctx=2304`) | **`8.9 MB`** | `562.3 / 12.5` | **`786.9 / 55.7`** | — | **`4.46×`** faster decode, PPL `4328.27` |

### 6.13 `v0.9.0` — Speculative Decoding v2 (Vulkan 1-Submit Batched Verify & `--draft-ngram`)

| Workload (`Qwen3-0.6B`, Vulkan Full-GPU `kv=q8`) | Standalone (`tok/s`) | `v0.9.0` Speculative (`tok/s`) | Accept / K | Speedup |
|---|---:|---:|---:|---:|
| `bench` `Q4_K_M` `512/128` (baseline, 3 runs) | **`79.4`** (`79.3–79.6`) | — | — | no regression |
| `bench` `--draft-ngram 3 -k 8 --draft-adaptive` | `79.4` | **`220.7`** (`pp 2399.0`) | **`89.0%` / `K=8`** | **`2.78×`** (`2.73×` vs `llama.cpp`) |
| W1 Verbatim Repeat (`128 tok`, `temp=0`, exact) | `84.68` | **`247.03`** | **`100.0%` / `K=8`** | **`2.92×`** (`3.06×` vs `llama.cpp`) |
| W2b Direct Code-Edit (`64 tok`, no `<think>`) | `80.48` | **`91.43`** | `35.6%` / `K=5` | **`1.14×`** (~`1.26×` pure decode) |
| W2 ChatML Code-Edit (`128 tok`, `<think>`) | `84.23` | **`86.91`** | `34.5%` / `K=7` | `+3.2%` |
| W3 JSON Schema (`27 tok`, valid JSON) | `84.82` | `68.42` | `0%` (`0` hit) | ~`81.8 tok/s` pure decode |
| W4 Open-ended Chat (`128 tok`, low overlap) | `84.39` | **`86.35`** | `87.5%` (`1` hit) | `+2.3%` (~0 overhead) |
| W5 `--draft-model`: `F16` target + `Q4_K_M` draft | `27.25` | **`40.76`** *(adaptive `K=8`)* / **`37.29`** *(`K=4`)* | **`77.2%`** / **`77.0%`** | **`1.50×`** / **`1.37×`** |

### 6.14 `v0.9.1`–`v0.9.2` — EAGLE-3 1-Layer Sidecar & Vulkan GPU Draft (`--eagle3`)

Matches `LlamaForCausalLMEagle3` (`MMEG` v1) directly. Taps 3 `post_ffn` layers (`[1, L//2-1, L-4]`) via lazy `VkEagleTapBuffers` (`0` shader edits). **`VkEagleDraft`** executes the full draft layer + `lm_head` + `argmax_topk` on Vulkan GPU (`Q8_0` default, or `MM_EAGLE3_GPU_QUANT=q4`), combined with **GPU Verify Batch Argmax** (`B × 8 B`) and **Auto-Bypass (`K=0`)**, cutting draft latency from **`~10.3 ms` (CPU) → `~1.63 ms` (GPU, `6.3×` faster)**:

| Model / Prompt (`kv=q8`, `128 tok`, `temp=0`) | Baseline (`tok/s`) | EAGLE-3 GPU (`tok/s`) | Accept / Config | Speedup / Notes |
|---|---:|---:|---|---|
| `Qwen3-0.6B Q4_K_M` — `"The capital of France is"` | `81.72` | **`103.42`** | `67.6%` / adaptive `K=8` | **`1.27×`** (`+28.1%` vs `llama.cpp 80.76`) |
| `Qwen3-0.6B Q4_K_M` — ChatML `<think>` BST | `81.17` | **`69.05`** | `15.6%` (bypass) | Up from `50.22` (`v0.9.1`) |
| `Qwen3-0.6B F16` — `"The capital of France is"` | `26.32` | **`77.40`** | `55.3%` / `K=8` | **`2.94×`** |
| `Qwen3-0.6B F16` — `"AI 1950s"` | `26.28` | **`50.19`** | `52.1%` / `K=4` | **`1.91×`** |
| `Qwen3-0.6B F16` — `"def fibonacci(n):"` | `26.39` | **`34.82`** | `26.3%` / `K=4` | **`1.32×`** |

```powershell
# Convert HuggingFace SpecForge checkpoint & run GPU EAGLE-3 on Vulkan
python tools\eagle3\convert_hf_eagle3.py --src GavinLucky/SGLang-EAGLE3-Qwen3-0.6B-SpecForge --out qwen3-0.6b-specforge.eagle3
.\target\release\acme-engine.exe generate --model models\qwen3-0.6b-q4_k_m.gguf `
  --eagle3 qwen3-0.6b-specforge.eagle3 --draft-tokens 4 --draft-adaptive `
  --device gpu --gpu-backend vulkan --gpu-offload all --kv-type q8 --temperature 0 --repeat-penalty 1.0 --max-new-tokens 128 --prompt "..."
```

### 6.15 `v0.9.3` — Small-Batch `dp4a` Verify (`mmq_small_*_dp4a`, `B = 2..=9`)

Adds 4 shaders (`mmq_small_{q4_k,q6_k,q4_0,q8_0}_dp4a`, `B_TILE=9`, Wave32 `2`-row/subgroup, `8` rows/WG, `0` shared memory, `18` flat scalar registers, `0` spill, `MUL_MAT_ADD`), bringing Native Vulkan to **`56` SPIR-V shaders** (`0` edits to existing `.spv`). Automatically routes `2 <= batch <= 9` across `QKV`, `attn_out`, `gate_up`, `ffn_down`, and `lm_head` (5-token prefill drops **`47.9 → 18.2 ms`**, `2.63×`):

| Workload (`Qwen3-0.6B Q4_K_M`, `kv=q8`, `128 tok`, `temp=0`) | Prior (`v0.9.0`/`v0.9.2`) | `v0.9.3` (`tok/s`) | Speedup / Notes |
|---|---:|---:|---|
| `bench` `512/128` baseline | `2448.9 / 79.4` | **`2448.9 / 79.1`** | No regression |
| `bench` `--draft-ngram 3 -k 8 --draft-adaptive` | `220.7` | **`320.7`** | `+45.3%`, **`4.05×` baseline**, **`4.02×` `llama.cpp`** |
| W1 Verbatim Repeat (`ngram=3`, `100%` accept) | `247.03` | **`266.05`** | **`3.12×` baseline** |
| EAGLE-3 GPU (`Q8_0`, `K=4`) — `"The capital of France is"` | `98.76` | **`131.10`** | **`1.53×` baseline**, **`+62.3%` vs `llama.cpp`** |
| EAGLE-3 GPU (`Q8_0`, `K=4`) — `"AI 1950s"` | `70.59` | **`120.37`** | **`1.40×` baseline** |
| EAGLE-3 GPU (`Q8_0`, `K=4`) — `"def fibonacci(n):"` | `57.43` | **`87.92`** | **`1.04×` baseline** |
| EAGLE-3 GPU (`Q8_0`, adaptive) — ChatML `<think>` | `69.05` | **`78.03`** | `+55.4%` vs `v0.9.1` |

### 6.16 Native CUDA (`v0.10.0`–`v0.11.4` vs. `llama.cpp`, Google Colab NVIDIA Tesla T4)

Model: `Qwen3-0.6B-Q4_K_M.gguf` (units: `tok/s`, `pp / tg`). Full per-release breakdowns live in [`changelog.md`](changelog.md).

| Version | `kv=q8 pp512/tg128` | `kv=f16 pp512/tg128` | `kv=q8 pp2048/tg128` | `ngram K=4 / K=8` | `KVBits r=64 pp2048` | `cuda_parity` |
|---|---:|---:|---:|---:|---:|---:|
| `v0.10.0` (`ac96d85`) | `721.0 / 50.8` | `1,271.6 / 63.3` | `340.4 / 27.0` | `44.9` / — | `893.0 / 58.3` | `5/5` (`1.56s`) |
| `v0.10.1` (`d2d1ce1`) | `3,149.7 / 225.1` *(No-Graphs)* | `3,166.5 / 227.7` | `2,058.8 / 171.8` | `244.4` / — | — | `5/5` (`1.65s`) |
| `v0.10.2` (`7cb0712`) | `8,805.9 / 219.7` *(No-Graphs)* | `8,841.6 / 222.5` | `3,370.9 / 186.1` | `396.7` / — | `1,607.3 / 121.1` | `5/5` (`1.51s`) |
| `v0.10.3` (`2e1b207`) | `11,737.5 / 234.4` *(`cuBLASLt`)* | `12,138.5 / 235.7` | `6,376.0 / 203.7` | `391.8` / `438.9` | `1,655.2 / 123.2` | `5/6` |
| `v0.10.4` (`76d72a0`) | `8,944.2 / 258.5` *(No-Graphs)* · `8,942.7 / 259.1` *(`cuBLASLt`)* | `9,220.7 / 260.7` | `6,658.8 / 227.8` | `409.3` / **`463.7`** | `1,691.6 / 129.3` | **`6/6` (`2.45s`)** |
| `v0.10.5` (`0c41bd0`) | `11,886.1 / 266.0` *(No-Graphs)* · `10,789.6 / 263.2` *(`cuBLASLt`)* | `12,613.8 / 264.3` | `8,019.2 / 232.8` | `403.2` / `460.9` | `1,757.8 / 130.8` | **`6/6` (`2.27s`)** |
| `v0.10.7` (`b0c94c5`) | `12,951.6 / 261.6` *(Auto)* · `12,785.6 / 263.0` *(`cuBLASLt`)* | `9,931.6 / 253.2` *(Colab throttle, `load=713ms`)* | `8,502.9 / 229.6` | `370.4` / `425.5` | `1,715.4 / 128.0` | **`6/6` (`2.33s`)** |
| `v0.10.8` (`1ea90bd`) | `14,686.0 / 263.7` *(No-Graphs)* · `14,676.0 / 265.3` *(`cuBLASLt`)* | `14,596.5 / 265.0` | `8,563.5 / 229.8` | `390.7` / `444.9` | **`1,757.0 / 131.0`** | **`6/6` (`2.40s`)** |
| `v0.10.9` (`8aa2a7c`) | `14,175.5 / 217.6` *(Auto)* · `14,130.9 / 257.0` *(`cuBLASLt`)* | `13,826.7 / 254.1` | `8,244.7 / 222.6` | `382.3` / `431.4` | `1,739.0 / 129.0` | **`6/6` (`2.49s`)** |
| **`v0.10.10`** (`ea538a6`) | **`18,458.4 / 259.2`** *(`cuBLASLt`)* · `17,743.1 / 259.9` *(No-Graphs)* | **`18,227.0 / 259.4`** | **`16,162.7 / 225.0`** | `379.0` / **`415.0`** | `1,753.2 / 128.6` | **`6/6` (`2.37s`)** |
| **`v0.11.2`** (`93c68e9`) | **`19,299.6`** *(Auto)* · **`18,487.8 / 264.7`** *(No-Graphs)* · **`18,381.8 / 264.2`** *(`cuBLASLt`)* | **`18,260.5 / 266.6`** | **`16,372.5 / 229.9`** | `385.3` / **`448.6`** | **`1,775.1 / 131.7`** | **`6/6` (`3.06s`)** |
| **`llama.cpp` CUDA** *(`v0.11.2` session)* | `9,845.0 / 273.5` *(`-d 0`)* · **`254.3`** *(`-d 512`)* | `11,398.5 / 289.2` *(`-d 0`)* · **`266.4`** *(`-d 512`)* | `8,944.2 / 281.6` *(`-d 0`)* · **`220.4`** *(`-d 2048`)* | — | — | — |

> Note: **`v0.11.2` (`93c68e9`, `6/6` `cuda_parity` PASS in `3.06s`)** confirmed **`0 bytes stack frame / 0 bytes spill`** in `ptxas -v` (`17,920 B` smem), captured `TTFT`/`TPOT` latency telemetry (`p99 = 3.93 ms` on `kv=f16`, `4.02 ms` on `kv=q8` No-Graphs, `4.70 ms` on `pp2048`), and achieved a **complete 7/7 fair-depth sweep** — including ACME Engine's first-ever **`kv=f16 -d 512` decode win (`266.6` vs `266.4`, `+0.1%`)**, **`pp512 q8` `19,299.6` (`+96.0%` / `1.96×`)**, **`pp512 f16` `18,260.5` (`+60.2%`)**, **`pp2048` `16,372.5 / 229.9` (`+83.1%` / `+4.3%`)**, **`ngram K=8` `448.6` (`1.76×`)**, and an all-time **`KVBits r=64` record (`1,775.1 / 131.7`)**. Default `llama-bench` measures `tg128` at an empty KV cache (`-d 0`), while `-d 512` / `-d 2048` match `acme-engine bench` depth (`pos=512..639` / `2048..2175`).

**Multi-run statistical (`--runs 5`, `kv=q8`) & concurrent serving (`serve --parallel 4`, `0` errors / `0` `503`):**
- `bench --runs 5 --warmup 1`: prefill **`17,856.3 ± 974.8 tok/s`** (`p50=18,275.9`), decode **`261.3 ± 3.5 tok/s`** (`p50=262.7`, `min=255.1 > 254.3` `-d 512` on all 5/5 runs), `TTFT 29.0 ± 1.7 ms` (`p95=31.3`), `TPOT 3.83 ± 0.14 ms` (`p95=4.31`, `p99=4.34`).

| Concurrency (`prompt=256`, `max=64`) | OK/Total | `503` | `Agg tok/s` | `TTFT (p50/p95/p99 ms)` | `TPOT (p50/p95/p99 ms)` | `E2E p95 ms` |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `8/8` | `0` | **`232.5`** | `12.3/16.3/16.4` | `4.17/4.19/4.19` | `278.7` |
| `4` | `8/8` | `0` | `208.5` | `18.5/310.5/345.1` | `17.16/19.79/20.03` | `1417.6` |
| `8` | `8/8` | `0` | **`231.3`** | `577.9/1150.0/1155.1` | `17.08/17.21/17.22` | `2209.1` |

*(Currently `batched_decode_step` in `src/model/forward.rs` falls back to sequential `sess.step(tok)` on full-GPU, explaining the flat `Agg tok/s` at `c=4/8`; true GPU Batched Decode is the next concurrency multiplier.)*

**Verified `Qwen3-4B-Q4_K_M` (`v0.11.3` `33ecda1`, `kv=q8`, `--runs 3`, `rss=5451 MB`, `kv=162.0 MB`):**

| Engine (`Qwen3-4B-Q4_K_M`, `kv=q8`, Colab T4) | `pp512` (`tok/s`) | `tg128` (`tok/s`) | `TTFT` / `TPOT (p50/p95/p99 ms)` | Comparison / Notes |
|---|---:|---:|---|---|
| ACME Engine `v0.11.2` (`93c68e9`) | `40.3 ± 3.0` | `47.2 ± 2.7` | `12765.1` / `21.23 (20.95/22.90/23.26)` | Pre-fix `32 MiB` `w_f16_scratch` |
| ACME Engine `v0.11.3` (`33ecda1`) | **`2,636.7 ± 29.9`** | `47.1 ± 0.5` | `194.5` / `21.24 (21.27/21.86/21.97)` | `65.4×` vs `v0.11.2`, `+28.7%` pp vs `llama.cpp` |
| **ACME Engine `v0.11.4` (`34b3866`)** | **`2,412.6 ± 48.0`** | **`60.0 ± 0.3`** | `212.5` / **`16.67 (16.65/17.00/17.73)`** | **`+24.4%` pp, `+22.8%` `-d 512`, `+14.9%` `-d 0`** (`+27.4%` vs `v0.11.3`) |
| `llama.cpp` CUDA *(`v0.11.4` session, `-ngl 99 -fa 1`)* | `1,939.74 ± 12.02` | `52.20 ± 0.81` *(`-d 0`)* · **`48.85 ± 0.43`** *(`-d 512`)* | — | Same `Qwen3-4B-Q4_K_M.gguf` file |

*(`v0.11.4` `Qwen3-0.6B` 5-run: `18,230.0 ± 386.0 / 265.4 ± 14.1 tok/s`, peak **`280.6`**, `tpot p50 = 3.53 ms`; `serve 1/4/8`: **`241.2 / 221.3 / 246.4 tok/s`**, `0` `503`; `6/6` `cuda_parity` PASS in `2.32s`.)*

**Verified PagedAttention CUDA (`--kv-paged` vs `--no-kv-paged`, Colab T4, `Qwen3-0.6B-Q4_K_M`, `kv=q8`, `10/10` `cuda_parity` PASS in `12.28s`):**

| Concurrency / Check (`--parallel 8 --ctx-size 16384`) | `--kv-paged` (ON) | `--no-kv-paged` (OFF) | Delta / Notes |
|---|---:|---:|---|
| **`c=1` (`Agg tok/s` / `TTFT p95` / `TPOT p95`)** | `234.2` / `48.8 ms` / `3.62 ms` | **`287.4`** / **`8.5 ms`** / **`3.41 ms`** | **`-18.5%`** |
| **`c=4` (`Agg tok/s` / `TTFT p95` / `TPOT p95`)** | `457.7` / `145.3 ms` / `8.07 ms` | **`611.0`** / **`68.9 ms`** / **`6.89 ms`** | **`-25.1%`** |
| **`c=8` (`Agg tok/s` / `TTFT p95` / `TPOT p95`)** | `562.3` / `343.1 ms` / `13.28 ms` | **`799.4`** / **`131.7 ms`** / **`10.27 ms`** | **`-29.7%`** (`ready in 2.02s` vs `1.51s`) |
| **Prefix cache hits (`74` total req)** | **`73/74` (`98.6%`, `22,192` tok, `315` blocks)** | `66/74` (`89.2%`, `20,724` tok) | Cross-slot sharing, `kv_blocks_used=0` |
| **Dynamic long context (`--parallel 4 --ctx-size 4096`)** | **HTTP `200`, `1,548` tok** | blocked (`1,024` slice) | `4`-slot prefix sharing: `3` hits / `1,536` tok |
| **Tight-pool preemption (`8` blocks, `A=54, B=57` tok)** | **HTTP `(200, 200)`, `preemptions=1`** | — | **`exact_match_A=True, exact_match_B=True`**, `0` leaked blocks |

> Trade-off note: `--kv-paged` currently disables the fused `QKV`/`Direct-F16` prefill path and runs 1-head paged Split-K decode (`acme_flash_attn_decode_splitk_part_paged_batched`), trading **`-18.5%..-29.7%` peak throughput** for cross-slot prefix sharing (`98.6%` hits), dynamic long contexts beyond `total_ctx / parallel`, and invisible preemption. Pass `--no-kv-paged` when fixed-slice peak throughput is the top priority.

```bash
# Build & verify on any NVIDIA sm_75+ host (or run notebooks/acme_engine_cuda_colab.ipynb on Colab)
./scripts/build_cuda.sh
./target/release/acme-engine bench --model Qwen3-0.6B-Q4_K_M.gguf --gpu-backend cuda --kv-type q8 --n-prompt 512 --tokens 128 --runs 5 --warmup 1 --json-out bench_qwen3.json

# Concurrent HTTP/SSE serving benchmark (1/4/8 clients, TTFT/TPOT P50/P95/P99) & comparison vs. llama-server
python3 tools/bench_serve.py --url http://127.0.0.1:8080 --name acme-engine \
  --model Qwen3-0.6B-Q4_K_M.gguf --concurrency 1,4,8 --requests-per-level 8 \
  --prompt-tokens 256 --max-tokens 64 --warmup 2 --json-out serve_acme.json
python3 tools/bench_serve.py --compare serve_acme.json serve_llama.json
```
