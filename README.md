<p align="center">
  <img src="assets/acme-engine-banner.webp" alt="ACME Engine — Zero Proc-Macro, Minimal-Dependency Rust + Native GPU GGUF LLM Inference Engine" width="100%" />
</p>

<h1 align="center">ACME Engine</h1>

<p align="center">
  <strong>Zero Proc-Macro, Minimal-Dependency Rust + Native GPU Kernels (CUDA / Vulkan 1.3)</strong>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/acmeai-vn/acme-engine/blob/main/notebooks/acme_engine_cuda_colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" /></a>
  <a href="https://github.com/acmeai-vn/acme-engine/actions/workflows/ci.yml"><img src="https://github.com/acmeai-vn/acme-engine/actions/workflows/ci.yml/badge.svg" alt="CI status" /></a>
  <img src="https://img.shields.io/badge/Rust-2021%20%7C%201.89%2B-orange?logo=rust" alt="Rust 1.89+" />
  <img src="https://img.shields.io/badge/Vulkan-1.3%20coopmat%20%7C%20dp4a-00D4FF?logo=vulkan" alt="Vulkan 1.3 coopmat and dp4a" />
  <img src="https://img.shields.io/badge/CUDA-sm__75%2B%20cuBLASLt%20%7C%20Graphs-76B900?logo=nvidia" alt="CUDA sm_75+ cuBLASLt and CUDA Graphs" />
  <img src="https://img.shields.io/badge/Dependencies-0%20proc--macros-blue" alt="Zero proc-macro dependencies" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-AGPL--3.0--only-green" alt="AGPL-3.0-only License" /></a>
</p>

<p align="center">
  <a href="README.md">English</a> |
  <a href="README.vi.md">Tiếng Việt</a> ·
  <a href="docs/changelog.md">Changelog</a> ·
  <a href="docs/manual.md">Technical Manual</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="llms.txt">llms.txt</a>
</p>

**`ACME Engine`** (`acme-engine`) is a standalone, **zero proc-macro, minimal-dependency** **GGUF LLM inference engine** written in Rust with native **NVIDIA CUDA `sm_75+`** C++/CUDA kernels (`libcuda` + **CUDA Graphs** + **Split-K Flash-Decoding** + **WMMA FlashAttention-2 & MMQ prefill** + **PagedAttention** + **`KVBits`** + `Auto`/`cuBLASLt`, `6` `.cu` modules / `71` kernels), native **Vulkan 1.3** compute shaders (`56` SPIR-V shaders with `coopmat` / `dp4a` + Small-Batch verify), cross-platform **`wgpu`** fallback (`35` WGSL shaders), and **AVX-512 VNNI / L1D-tiled CPU** kernels. Built with **0 proc-macro crates** (only `memmap2` and `half` by default, zero extra crates for `gpu-cuda`), it ships a hardened OpenAI-compatible HTTP/SSE server (bounded worker pool, PagedAttention 16-token KV blocks, `acme_*` Prometheus histograms), GPU **EAGLE-3** speculative decoding, **N-gram** prompt lookup, **XGrammar** JSON Schema decoding, **KVBits** extreme KV compression, and a True-Fisher **ILP** mixed-precision quantization pipeline in a single native binary.

---

## Benchmarks: ACME Engine vs. `llama.cpp`

### Vulkan 1.3 & CPU (AMD Ryzen 7 7840HS + Radeon 780M, `Qwen3-0.6B`)

| Workload | ACME Engine | `llama.cpp b13141` | Delta / Result |
|----------|-------------|--------------------|----------------|
| **Vulkan `Q4_K_M`, `kv=q8` (`pp512`)** | **`2448.9 tok/s`** | `2374–2394 tok/s` | **`+2.3% to +3.1%` faster** |
| **Vulkan `Q4_K_M`, `kv=q8` (`tg128`)** | `79.1–80.7 tok/s` | `79.8–80.8 tok/s` | `~100%` parity |
| **Vulkan `ilp-fast + AquaPIC`, `kv=q8`** (`370 MB`, PPL `96.21`) | **`84.8 tok/s`** | `80.8 tok/s` | **`+5.0%` faster**, `-31 MB` disk, `-108 MB` RSS |
| **Vulkan `Q4_K_M`, `kv=f16` (`pp512 / tg128`)** | `2464.0 / 76.1 tok/s` | `2678.5 / 81.9 tok/s` | Tracked for `f16` storage & bench parity |
| **Vulkan EAGLE-3 GPU (`Q8_0`, `K=4`, `temp=0`)** | **`120.4–131.1 tok/s`** | `80.76 tok/s` (baseline) | **`+49% to +62%` faster** |
| **Vulkan `F16` EAGLE-3 GPU (`K=4..8`)** | **`50.2–77.4 tok/s`** | `~26–27 tok/s` (baseline) | **`1.9×–2.9×` faster** |
| **Vulkan `--draft-ngram 3` (`bench`)** | **`320.7 tok/s`** | `79.1 tok/s` (no draft) | **`4.05×` speedup** |
| **Vulkan `--draft-ngram 3` (W1 verbatim repeat)** | **`266.1 tok/s`** | `85.2 tok/s` (no draft) | **`3.12×` speedup** |
| **JSON Schema (`XGrammar` + GPU Top-K)** | **`82.68 tok/s`** | — | `0.007 ms/tok` mask overhead |
| **CPU 8T `Q4_K_M`, `kv=q8` (`tg128`)** | **`61.7–63.5 tok/s`** | `33.7–37.0 tok/s` | **`+71% to +83%` faster** |
| **CPU 8T `Q4_K_M`, `kv=f16` (`pp512 / tg128`)** | `691.6 / 75.4 tok/s` | `1662 / 93.7–100.2 tok/s` | Tracked for fused `vcvtph2ps` & wide GEMM |
| **`KVBits r=64` (`ctx=2304`)** | **`4.4 MB` KV**, `1004.8 / 62.0 tok/s` (`pp2048/tg128`) | — | **`57.3×` KV compression** |

> CPU note: the `+71–83%` CPU decode lead above is specifically at **`kv=q8`**. Comparing each engine's fastest CPU configuration (`kv=f16`), `llama.cpp` is currently **~20–25% faster on decode** (`93.7–100.2` vs `75.4 tok/s`) and **~2.4× faster on prefill** (`1,662` vs `691.6 tok/s`).

### Native CUDA (Google Colab NVIDIA Tesla T4, `Qwen3-0.6B-Q4_K_M`)

| Workload | ACME Engine (CUDA) | `llama.cpp` (CUDA) | Delta / Result |
|----------|-------------------:|-------------------:|----------------|
| **`kv=q8` (`pp512 / tg128`)** | **`19,645.8 / 292.6 tok/s`** *(Auto; `MMQ`: `3,754.0 /` **`294.8`**; `cuBLASLt`: `19,688.4 / 291.5`; No-Graphs: `19,581.4 / 292.8`)* | `10,158.6 / 256.6 tok/s` *(`-d 512`; `-d 0`: `284.2`)* | **`+93.4%` pp / `+14.0%` `-d 512` / `+3.0%` `-d 0`** (`TPOT p50 = 3.39 ms`) |
| **`kv=f16` (`pp512 / tg128`)** | **`20,326.4 / 293.6 tok/s`** | `11,454.9 / 285.9 tok/s` *(`-d 0`; `-d 512`: `272.8`)* | **`+77.4%` pp / `+7.6%` `-d 512` / `+2.7%` `-d 0`** (`TPOT p50 = 3.38 ms`) |
| **`kv=q8` (`pp2048 / tg128`)** | **`16,647.8 / 253.5 tok/s`** | `9,027.7 / 222.8 tok/s` *(`-d 2048`; `-d 0`: `280.4`)* | **`+84.4%` pp / `+13.8%` `-d 2048`** (`TPOT p50 = 3.92 ms`) |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** | **`588.1 tok/s`** *(`19,229.7` pp, `89.7%` accept)* | `256.6 tok/s` *(`-d 512`)* | **`2.29×` faster** (`K=4` `96%`: `530.4`, `2.07×`) |
| **`KVBits r=64` (`ctx=2304`, `pp2048 / tg128`)** | **`4.4 MB` KV**, **`1,753.3 / 135.7 tok/s`** | — | **`56.9×` KV compression** (`TPOT p50 = 7.34 ms`) |
| **Concurrent serve `--parallel 8` (`c=1/4/8`, `kv=q8`, `--no-kv-paged`)** | **`287.4 / 611.0 / 799.4 tok/s`** *(`ready in 1.51s`, `66/74` prefix hits; `v0.12.4` peak `c=8`: `809.0`)* | — | **`+173.7%` (`2.74×`) at `c=4`, `+228.3%` (`3.28×`) at `c=8`** vs `v0.11.4` |
| **PagedAttention CUDA (`--kv-paged`, `--parallel 8`, `kv=q8`)** | **`234.2 / 457.7 / 562.3 tok/s`** *(`73/74` = `98.6%` cross-slot hits, `1,548`-tok dynamic ctx, `exact_match` preemption)* | — | `-18.5% / -25.1% / -29.7%` vs `--no-kv-paged`; **`10/10` `cuda_parity` (`12.28s`)**, `0` leaked blocks |
| **`Qwen3-4B-Q4_K_M` (`kv=q8`, `pp512 / tg128`, 3 runs)** | **`2,412.6 ± 48.0 / 60.0 ± 0.3 tok/s`** *(`v0.11.3` peak pp: `2,636.7`)* | `1,939.74 / 48.85 tok/s` *(`-d 512`; `-d 0`: `52.20`)* | **`+24.4%` pp / `+22.8%` fair-depth tg** (**`+14.9%` vs `-d 0`**) |
| **`Mistral-7B-Instruct-v0.3-Q4_K_M` (`kv=q8`, `--template auto --llamacpp-layout`, 3 runs)** | **`1,409.0 ± 2.7 / 40.9 ± 0.1 tok/s`** | — | `TTFT 363.4 ms`, `TPOT p50 24.43 ms`, SentencePiece BPE + `[INST]` auto-detect, HTTP `200` `/v1/chat/completions` |
| **60s CUDA Soak Test (`Qwen3-0.6B`, `--parallel 4 --log-json`)** | **`1,192` req (`0` err, `741` Keep-Alive, `RSS +0.11%`, `1,204/1,204` valid NDJSON)** | — | `P50/P95/P99 = 202.6/244.6/306.5 ms`, `slots_busy=0`, `ready in 1.57s` |

> Raw measurements & exact reproduction commands live in [`benchmarks/`](benchmarks/README.md) ([`v0.12.4_colab_t4_qwen3_0.6b.json`](benchmarks/v0.12.4_colab_t4_qwen3_0.6b.json)). Full release-by-release progression is in [`docs/changelog.md`](docs/changelog.md).

---

## Key Features

- **Zero-bloat pure Rust architecture**: Rust 2021 (`rust-version = 1.89`), strictly **0 proc-macro crates** across both default (`memmap2`, `half`) and `--features gpu-vulkan` (`ash` loaded dynamically at runtime). Built-in `std`-only HTTP/1.1 + SSE server, JSON parser, CLI parser, GGUF reader/writer, GPT-2 BPE + SentencePiece BPE/Unigram tokenizers, and built-in chat templates (`auto`, `chatml`, `chatml-think`, `llama2`, `mistral`, `gemma`, `none`).
- **PagedAttention (`KV_BLOCK_SIZE = 16`) & Cross-Slot Prefix Sharing**: Default-on `--kv-paged` (toggle `--no-kv-paged`) in `serve` replaces rigid `total_ctx / parallel` slices with a shared physical KV pool (`CpuPagedKvPool` on CPU, `CudaKvPool` on CUDA with 4 new paged kernels bringing total to `71/71`), ref-counted 128-bit chained prefix hashing, LRU eviction, admission control, invisible preemption (no duplicate SSE tokens on resume), and 4 Prometheus metrics (`acme_kv_blocks_total`, `acme_kv_blocks_used`, `acme_kv_blocks_cached_prefix`, `acme_kv_preemptions_total`). Auto-falls back for `kvbits`, `--kv-mode shift`, speculative modes, and Vulkan/`wgpu`.
- **Shared-weight multi-slot CUDA & true GPU batched decode (`B=2..16`)**: `Arc<CudaShared>` shares model weights, `CUcontext`, `CUstream`, `CUmodule`s, `cuBLASLt`, and scratch buffers across `--parallel N` slots via `CudaSession::clone_slot` / `clone_paged_slot` (zero weight VRAM duplication). `batched_decode_step` / `batched_decode_step_argmax` batch `B=2..16` active decode tokens into one weight read with per-slot `CudaKvCache` or shared `CudaKvPool` attention, `uint4`/`SWAR` small-batch `dp4a` kernels (`Q4_K`/`Q6_K`), and greedy `B×4 B` GPU argmax (`float4` `acme_batch_argmax`) in `scheduler.rs` (`71/71` CUDA kernels, including batched QK-norm/RoPE/KV-append, batched Split-K Flash-Decoding, paged variants, and fused `mmq_small_q4_k_multi_dp4a` cutting `B=4/8` launches `620/956 → 284` replayed via **batched CUDA Graphs `B=2..9`** (`1 cuGraphLaunch/step`) with **`2-row/warp` `mmq_small`** and thread-local capture).
- **Native Vulkan 1.3 backend (`56` SPIR-V shaders)**:
  - `coopmat` prefill GEMMs and `dp4a` quantized matvec decode (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, `Q5_0`, `IQ4_NL`, `F16`).
  - **Small-Batch `dp4a` Verify (`B_TILE=9`)**: `mmq_small_{q4_k,q6_k,q4_0,q8_0}_dp4a.spv` with `0` shared memory and `0` register spill—cuts 5-token prefill latency from `47.9 → 18.2 ms` (`2.6×`).
  - **GPU EAGLE-3 Draft (`VkEagleDraft`)**: 1-layer `MMEG` v1 sidecar runs completely on Vulkan (`Q8_0` default, `Q4_0` via `MM_EAGLE3_GPU_QUANT=q4`), reducing draft latency from `10.3 → 1.63 ms/tok` (`6.3×`), plus GPU verify batch argmax (`B × 8 B`) and auto-bypass (`K=0`).
  - Cross-platform `wgpu` fallback (`35` WGSL shaders) for DX12 / Metal.
- **Fast CPU backend**: Repacked `W4`/`W8` `Q4_0`/`Q4_K`/`Q6_K`/`Q8_0` kernels with AVX-512 VNNI & L1D-tiled micro-kernels, fused QKV / Gate+Up dispatch, and persistent thread pool.
- **Quantization & KV Compression**:
  - Offline **True-Fisher Two-Constraint ILP** solver ([`tools/ilp_quant/`](tools/ilp_quant/)) + `acme-engine profile-kernels` + `acme-engine quantize --plan plan.json`.
  - **`KVBits`** low-rank KV cache compression (`57.3×` smaller at `r=64`), **`Q8_0` KV cache**, and **`AquaPIC`** awareness.
- **Production Serving & Structured Output**:
  - OpenAI-compatible HTTP/1.1 + SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/metrics` Prometheus) with HTTP/1.1 Keep-Alive, per-request inference timeout (`504`), structured NDJSON logs (`--log-json`), and [`tools/soak_serve.py`](tools/soak_serve.py).
  - Continuous batching scheduler, prefix cache, **XGrammar** JSON Schema & GBNF constrained decoding with GPU Top-K fast path.
  - Built-in `parity` (`NumericBridge`-style per-layer cross-backend debugger), `bench`, `ppl`, and `selftest` commands.

---

## Quick Download (Prebuilt Releases)

Download standalone prebuilt binaries for your OS and backend from the [**Latest GitHub Release**](https://github.com/acmeai-vn/acme-engine/releases/latest) (verified via `SHA256SUMS.txt`):

| Backend | Hardware / Requirements | Platforms |
|---------|-------------------------|-----------|
| **CPU** | Any x86-64 (AVX-512 VNNI / AVX2 / scalar), Linux ARM64 (NEON), or Apple Silicon | Linux (`x86_64`, `aarch64`) · Windows · macOS (`arm64`) |
| **Native Vulkan 1.3** | AMD / Intel / NVIDIA GPUs with Vulkan 1.3 driver (`coopmat` + `dp4a`) | Linux · Windows |
| **Native NVIDIA CUDA** | NVIDIA Turing (`sm_75`) → Blackwell (`sm_120`); CUDA driver + `cuBLASLt` | Linux · Windows |
| **`wgpu`** | Cross-platform DX12 / Metal / WebGPU fallback | Linux · Windows · macOS (`arm64`) |

---

## Building

### CPU-Only (Default)

```bash
cargo build --release
./target/release/acme-engine selftest
```

### Native NVIDIA CUDA (`sm_75+`, 0 extra crates)

Requires `nvcc`, CUDA Driver (`libcuda`), and `cuBLASLt` (`libcublasLt`). Targets Turing (`sm_75`, e.g., T4) through Blackwell (`sm_120`, RTX 50xx) with forward-compatible PTX.

```bash
# Auto-detect supported sm_75+ architectures, build release, run selftest & CUDA parity
./scripts/build_cuda.sh

# Or build directly for a specific GPU (e.g., T4 sm_75 or RTX 4090 sm_89)
ACME_CUDA_ARCHS=89 cargo build --release --features gpu-cuda

# Typecheck CUDA bindings on a GPU-less host without nvcc
ACME_CUDA_CHECK_ONLY=1 cargo clippy --features gpu-cuda --all-targets -- -D warnings
```

### Native Vulkan 1.3 (Recommended for AMD / Intel / cross-vendor GPUs)

```bash
cargo build --release --features gpu-vulkan
./target/release/acme-engine version
```

### Cross-Platform `wgpu` Fallback (DX12 / Metal)

```bash
cargo build --release --features gpu-wgpu
```

### Docker

```bash
docker build -t acme-engine .
docker run --rm acme-engine version
```

---

## Quickstart CLI

```bash
# Inspect GGUF metadata, tensor layout, and RAM estimate
acme-engine inspect --model Qwen3-0.6B-Q4_K_M.gguf

# Benchmark prefill / decode on Vulkan with Q8 KV cache (repeatable multi-run JSON stats)
acme-engine bench --model Qwen3-0.6B-Q4_K_M.gguf --gpu-backend vulkan --kv-type q8 \
  --runs 5 --warmup 1 --json-out bench_qwen3.json

# Concurrent serving benchmark (1/4/8 clients, TTFT/TPOT P95/P99) vs. llama-server
python tools/bench_serve.py --url http://127.0.0.1:8080 --name acme-engine \
  --concurrency 1,4,8 --requests-per-level 8 --max-tokens 64 --json-out serve_acme.json
python tools/bench_serve.py --compare serve_acme.json serve_llama.json

# Benchmark with N-gram prompt lookup speculative decoding
acme-engine bench --model Qwen3-0.6B-Q4_K_M.gguf --gpu-backend vulkan --kv-type q8 --draft-ngram 3

# Run interactive chat with EAGLE-3 GPU speculative decoding
acme-engine chat --model Qwen3-0.6B-Q4_K_M.gguf --gpu-backend vulkan --kv-type q8 \
  --eagle3-model qwen3-0.6b.eagle3 --draft-tokens 4

# Start OpenAI-compatible HTTP/SSE server (bounded worker pool + Prometheus histograms)
acme-engine serve --model Qwen3-0.6B-Q4_K_M.gguf --gpu-backend vulkan --kv-type q8 \
  --host 127.0.0.1 --port 8080 --max-connections 64 --write-timeout-ms 30000 \
  --api-key "$ACME_API_KEY" --metrics

# Cross-backend numerical parity audit (CPU FP32 ref vs Vulkan)
acme-engine parity --model Qwen3-0.6B-Q4_K_M.gguf --ref cpu --cand vulkan

# Profile decode kernels for offline True-Fisher ILP quantization
acme-engine profile-kernels --model Qwen3-0.6B-F16.gguf --gpu-backend vulkan --out kernel_profile.json
acme-engine quantize --in Qwen3-0.6B-F16.gguf --out Qwen3-0.6B-ILP.gguf --plan plan.json
```

---

## Production Deployment

`acme-engine serve` uses a bounded HTTP/1.1 worker pool (`--max-connections`, `--http-workers`, `--read-timeout-ms`, `--write-timeout-ms`), rejects `Transfer-Encoding` request bodies (`501`) and ambiguous smuggling headers (`400`), returns `503` + `Retry-After: 1` when saturated, and exports lock-free `acme_*` Prometheus histograms (`acme_ttft_ms`, `acme_tpot_ms`, `acme_queue_wait_ms`). **Do not expose it directly to the public Internet** — place it behind **Nginx, Caddy, or Cloudflare** for TLS termination, HTTP/2, IP filtering, and external rate limiting:

```text
Internet → Cloudflare / Nginx / Caddy (TLS + Rate Limit) → acme-engine serve (127.0.0.1:8080)
```

---

## Native CUDA Backend (`sm_75+`)

Following the zero-dependency CUDA pattern proven in [`jepa-rs`](https://github.com/acmeai-vn/jepa-rs):

- Optional **`gpu-cuda = []`** Cargo feature (**0 extra crates, 0 proc-macros**).
- [`build.rs`](build.rs) + [`src/cuda_build_spec.rs`](src/cuda_build_spec.rs): multi-arch `.fatbin` + forward-compatible PTX (`ACME_CUDA_ARCHS`, `ACME_CUDA_CHECK_ONLY=1` for GPU-less CI).
- Direct `libcuda` + `libcublasLt` FFI isolated in [`src/gpu_cuda/`](src/gpu_cuda/) targeting **`sm_75+`** (Turing/T4 through Blackwell/RTX 50xx).
- Six focused `.cu` modules ([`cuda/`](cuda/)): `mmq_dp4a.cu` (`__dp4a()` decode, mixed `QKV` multi-GEMV & small-batch verify `B=2..9`), `prefill_gemm.cu` (fused `nvcuda::wmma` `16×16×16` Tensor Core MMQ prefill with 0 intermediate VRAM writes, plus `ACME_CUDA_PREFILL_MODE=auto|mmq|cublas`), `flash_attn.cu` (**Register-Resident WMMA FlashAttention-2 prefill**, **Split-K-16 Flash-Decoding**, and **PagedAttention** variants with `ACME_CUDA_SPLITK=0|1` & `pos_dev` for CUDA Graphs), `kvbits_cuda.cu` (**`KVBits` `MMKV` v1** Split-K `dp4a` Absorbed Latent Attention + `f16x2` `E/D`), `ops.cu` (RMSNorm, IEEE RoPE/QK-norm, paged append, SwiGLU, XGrammar masked Top-K, BatchArgmax), and `eagle_cuda.cu` (**`71` kernels**).
- **`CUDA Graphs` (`cuGraphLaunch`)** enabled by default for `B=1` token decode (`ACME_CUDA_GRAPHS=0` to disable) and **Batched CUDA Graphs `B=2..9`** (including paged mode), auto-priority `--gpu-backend auto|cuda|vulkan|wgpu`.
- **1-Click Google Colab (T4 / L4 / A100):** open [`notebooks/acme_engine_cuda_colab.ipynb`](notebooks/acme_engine_cuda_colab.ipynb) to auto-build, verify `MM_REQUIRE_CUDA=1` parity (MMQ vs cuBLASLt, Split-K, KVBits, PagedAttention), and benchmark `Qwen3-0.6B` against `llama.cpp` CUDA.
- *Verification status:* **`10/10` `cuda_parity` hardware tests PASS (`12.28s`)** on Google Colab NVIDIA Tesla T4 (`1-cos = 3.38e-10`, incl. `head_dim=8` & `head_dim=128` odd-batch PagedAttention WMMA), **Cell 12 PagedAttention PASS** (`73/74` cross-slot prefix hits, `1,548`-tok dynamic ctx, `exact_match` 8-block CUDA preemption, `0` leaked blocks), 60s soak `0%` err / `+0.11%` RSS, **`Mistral-7B-Instruct-v0.3-Q4_K_M` `1,409.0 / 40.9 tok/s`**, plus `ACME_CUDA_CHECK_ONLY=1` `clippy`, zero-proc-macro checks, and static `71/71` kernel ABI audits (`scripts/check_cuda_abi.py`).

---

## Documentation

- [README (Tiếng Việt)](README.vi.md)
- [Architecture Overview](docs/architecture.md) · [Tiếng Việt](docs/architecture.vi.md)
- [Changelog & Technology History](docs/changelog.md) · [Tiếng Việt](docs/changelog.vi.md)
- [Technical Manual & llama.cpp Comparison](docs/manual.md) · [Tiếng Việt](docs/manual.vi.md)
- [Version & ILP Quantization Specs (VI)](docs/specs/)
- [Coding Standards](CODING_STANDARDS.md)
- [LLM-friendly Summary (`llms.txt`)](llms.txt)

---

## License

Licensed under **`AGPL-3.0-only`**. See [LICENSE](LICENSE) for full terms.
