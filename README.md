<p align="center">
  <img src="assets/acme-engine-banner.webp" alt="ACME Engine — Zero-Dependency Pure Rust and Native Vulkan 1.3 GGUF LLM Inference Engine" width="100%" />
</p>

<h1 align="center">ACME Engine</h1>

<p align="center">
  <strong>Zero-Dependency Pure Rust + Native Vulkan 1.3 GGUF LLM Inference Engine</strong>
</p>

<p align="center">
  <a href="https://github.com/acmeai-vn/acme-engine/actions/workflows/ci.yml"><img src="https://github.com/acmeai-vn/acme-engine/actions/workflows/ci.yml/badge.svg" alt="CI status" /></a>
  <img src="https://img.shields.io/badge/Rust-2021%20%7C%201.89%2B-orange?logo=rust" alt="Rust 1.89+" />
  <img src="https://img.shields.io/badge/Vulkan-1.3%20coopmat%20%7C%20dp4a-00D4FF?logo=vulkan" alt="Vulkan 1.3 coopmat and dp4a" />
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

**`ACME Engine`** (`acme-engine` `v0.9.3`) is a standalone, zero-bloat **GGUF LLM inference engine** written in pure Rust with native **Vulkan 1.3** compute shaders (`56` SPIR-V shaders with `coopmat` / `dp4a` + Small-Batch verify), cross-platform **`wgpu`** fallback (`35` WGSL shaders), and **AVX-512 VNNI / L1D-tiled CPU** kernels. Built with **0 proc-macro crates** (only `memmap2` and `half` by default), it ships an OpenAI-compatible HTTP/SSE server, GPU **EAGLE-3** speculative decoding, **N-gram** prompt lookup, **XGrammar** JSON Schema decoding, **KVBits** extreme KV compression, and a True-Fisher **ILP** mixed-precision quantization pipeline in a single native binary.

---

## Benchmarks: ACME Engine `v0.9.3` vs. `llama.cpp b13141`

Measured on **AMD Ryzen 7 7840HS + Radeon 780M (Vulkan 1.3)** running **`Qwen3-0.6B`**:

| Workload | ACME Engine `v0.9.3` | `llama.cpp b13141` | Delta / Result |
|----------|----------------------|--------------------|----------------|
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

---

## Key Features

- **Zero-bloat pure Rust architecture**: Rust 2021 (`rust-version = 1.89`), strictly **0 proc-macro crates** across both default (`memmap2`, `half`) and `--features gpu-vulkan` (`ash` loaded dynamically at runtime). Built-in `std`-only HTTP/1.1 + SSE server, JSON parser, CLI parser, GGUF reader/writer, and BPE tokenizer.
- **Native Vulkan 1.3 backend (`56` SPIR-V shaders)**:
  - `coopmat` prefill GEMMs and `dp4a` quantized matvec decode (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, `Q5_0`, `IQ4_NL`, `F16`).
  - **`v0.9.3` Small-Batch `dp4a` Verify (`B_TILE=9`)**: `mmq_small_{q4_k,q6_k,q4_0,q8_0}_dp4a.spv` with `0` shared memory and `0` register spill—cuts 5-token prefill latency from `47.9 → 18.2 ms` (`2.6×`).
  - **`v0.9.2` GPU EAGLE-3 Draft (`VkEagleDraft`)**: 1-layer `MMEG` v1 sidecar runs completely on Vulkan (`Q8_0` default, `Q4_0` via `MM_EAGLE3_GPU_QUANT=q4`), reducing draft latency from `10.3 → 1.63 ms/tok` (`6.3×`), plus GPU verify batch argmax (`B × 8 B`) and auto-bypass (`K=0`).
  - Cross-platform `wgpu` fallback (`35` WGSL shaders) for DX12 / Metal.
- **Fast CPU backend**: Repacked `W4`/`W8` `Q4_0`/`Q4_K`/`Q6_K`/`Q8_0` kernels with AVX-512 VNNI & L1D-tiled micro-kernels, fused QKV / Gate+Up dispatch, and persistent thread pool.
- **Quantization & KV Compression**:
  - Offline **True-Fisher Two-Constraint ILP** solver ([`tools/ilp_quant/`](tools/ilp_quant/)) + `acme-engine profile-kernels` + `acme-engine quantize --plan plan.json`.
  - **`KVBits`** low-rank KV cache compression (`57.3×` smaller at `r=64`), **`Q8_0` KV cache**, and **`AquaPIC`** awareness.
- **Production Serving & Structured Output**:
  - OpenAI-compatible HTTP/1.1 + SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/metrics` Prometheus).
  - Continuous batching scheduler, prefix cache, **XGrammar** JSON Schema & GBNF constrained decoding with GPU Top-K fast path.
  - Built-in `parity` (`NumericBridge`-style per-layer cross-backend debugger), `bench`, `ppl`, and `selftest` commands.

---

## Building

### CPU-Only (Default)

```bash
cargo build --release
./target/release/acme-engine selftest
```

### Native Vulkan 1.3 (Recommended for AMD / NVIDIA / Intel GPUs)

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

# Benchmark prefill / decode on Vulkan with Q8 KV cache
acme-engine bench --model Qwen3-0.6B-Q4_K_M.gguf --gpu-backend vulkan --kv-type q8

# Benchmark with N-gram prompt lookup speculative decoding
acme-engine bench --model Qwen3-0.6B-Q4_K_M.gguf --gpu-backend vulkan --kv-type q8 --draft-ngram 3

# Run interactive chat with EAGLE-3 GPU speculative decoding
acme-engine chat --model Qwen3-0.6B-Q4_K_M.gguf --gpu-backend vulkan --kv-type q8 \
  --eagle3-model qwen3-0.6b.eagle3 --draft-tokens 4

# Start OpenAI-compatible HTTP/SSE server
acme-engine serve --model Qwen3-0.6B-Q4_K_M.gguf --gpu-backend vulkan --kv-type q8 \
  --host 127.0.0.1 --port 8080

# Cross-backend numerical parity audit (CPU FP32 ref vs Vulkan)
acme-engine parity --model Qwen3-0.6B-Q4_K_M.gguf --ref cpu --cand vulkan

# Profile decode kernels for offline True-Fisher ILP quantization
acme-engine profile-kernels --model Qwen3-0.6B-F16.gguf --gpu-backend vulkan --out kernel_profile.json
acme-engine quantize --in Qwen3-0.6B-F16.gguf --out Qwen3-0.6B-ILP.gguf --plan plan.json
```

---

## Roadmap: `v0.10.0` Native CUDA Backend (`sm_75+`)

Following the zero-dependency CUDA pattern proven in [`jepa-rs`](https://github.com/acmeai-vn/jepa-rs):

- Optional `gpu-cuda = []` Cargo feature (0 extra crates, 0 proc-macros).
- `build.rs` multi-arch `.fatbin` + forward-compatible PTX (`ACME_CUDA_ARCHS`, `ACME_CUDA_CHECK_ONLY=1` for GPU-less CI).
- Direct `libcuda` + `libcublasLt` FFI isolated in `src/gpu_cuda/` targeting **`sm_75+`** (Turing/T4 through Blackwell/RTX 50xx).
- Focused `.cu` kernels: `mmq_dp4a.cu` (`__dp4a()` decode & small-batch verify `B=2..9`), `prefill_gemm.cu` (`cuBLASLt` Tensor Cores), `flash_attn.cu`, `ops.cu`, and `eagle_cuda.cu`.
- **`CUDA Graphs` (`cuGraphLaunch`)** for `~5 µs` decode launch overhead, selectable via `--gpu-backend auto|cuda|vulkan|wgpu`.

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
