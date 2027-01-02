<p align="center">
  <a href="architecture.md">English</a> | <a href="architecture.vi.md">Tiếng Việt</a>
</p>

# Architecture Overview — ACME Engine

| Field | Value |
|---|---|
| Product | **ACME Engine** (`acme-engine`) |
| License | **`AGPL-3.0-only`** ([`LICENSE`](../LICENSE)) |
| Minimum Toolchain | Rust **`1.89+`** ([`rust-toolchain.toml`](../rust-toolchain.toml), Edition 2021) |
| Dependencies (default, CUDA & Vulkan) | **0 proc-macro crates** (`memmap2`, `half`; **`gpu-cuda = []` 0 extra crates**; dynamically loaded `ash` for `gpu-vulkan`) |
| Goal | Self-contained, lightweight GGUF LLM inference engine on CPU (`AVX-512 VNNI`), **Native CUDA `sm_75+`** (`6` `.cu` / `71` kernels, PagedAttention), **Native Vulkan 1.3** (`56` SPIR-V), and **`wgpu`** fallback (`35` WGSL) |
| Related Docs | [Technical Manual](manual.md) · [Changelog](changelog.md) · [Coding Standards](../CODING_STANDARDS.md) · [README](../README.md) |
| Version Specs (archive, VI) | [`B-v0`](specs/B-v0-spec.md) · [`B-v1`](specs/B-v1-spec.md) · [`B-v2`](specs/B-v2-spec.md) · [`B-v3`](specs/B-v3-spec.md) · [`B-v4`](specs/B-v4-spec.md) · [`B-v5`](specs/B-v5-spec.md) · [`B-v6`](specs/B-v6-spec.md) · [`B-v7`](specs/B-v7-spec.md) · [`B-ilp-quant`](specs/B-ilp-quant-spec.md) |

---

## 0. Design Principles

1. **Measure before optimizing.** Every performance change is tracked with before/after measurements (`bench/results.csv`, `acme-engine profile-kernels`).
2. **Correctness before speed.** The `scalar` / CPU path is the oracle; every SIMD kernel, Vulkan/`wgpu` shader, quantization scheme, and speculative decoder must pass per-layer numerical checks (`acme-engine parity`).
3. **Decode is memory-bandwidth bound**, not FLOP bound; **Prefill is compute bound**.
4. **Simplicity beats complexity.** For small-to-medium dense models (`64M–3B`), flat data-oriented design stays faster and easier to audit than heavy abstractions.
5. **Minimal dependencies & 0 proc-macros.** The default build depends only on `memmap2 = "=0.9.5"` and `half = "=2.4.1"`. Enabling `--features gpu-vulkan` adds only `ash = "=0.38.0"` (dynamically loading `vulkan-1.dll` / `libvulkan.so.1`, zero Vulkan C-SDK required), and `--features gpu-cuda` adds zero crates (`0` proc-macros). `ThreadPool`, `Bpe`, `ChaCha20Rng`, `AppError`, CLI parsing, RFC 8259 JSON, bounded HTTP/1.1 + SSE worker pool, `XGrammar`, `KVBits`, `EAGLE-3`, and `NumericBridge` are written in Rust. All `unsafe` code is strictly confined to `src/gpu_vk/`, `src/gpu_cuda/`, `src/ops/simd/`, `mmap` prefetch, `ThreadPool`, and process RSS inspection.

---

## 1. Performance Physics — Prefill vs. Decode

### 1.1 The Memory-Bandwidth Ceiling of Decode

Generating one token (`B = 1`) requires **reading the entire model weights once**:

```text
78M model at Q4       ≈ 43 MB weights
Laptop RAM bandwidth  ≈ 20 GB/s sustained
Theoretical ceiling   ≈ 20 GB/s ÷ 43 MB ≈ 460 tokens/sec
```

No single-token decoder can beat this physical ceiling on the same hardware. Three consequences follow directly:

| Consequence | Practical Impact |
|---|---|
| **Quantization is lever #1** | `Q4` cuts bytes read by ~4× → ~4× faster decode |
| **Memory layout beats algorithms** | `W4`/`W8` CPU repacking and GPU 8-block `uvec4` packing enable contiguous loads with zero `gather` |
| **Speculative decoding breaks the ceiling** | GPU `EAGLE-3` and `--draft-ngram` verify multiple tokens in one weight read, pushing effective speed `1.5×–4×` past single-token decode |

### 1.2 Prefill, Decode, and Small-Batch Verify

| Stage | Batch Size (`B`) | Bottleneck | Native Vulkan 1.3 Kernel Family |
|---|---:|---|---|
| **Prefill** | `B >= 10` (default chunk `512`) | **Matrix compute (FLOPs)** | `matmul_*_coopmat_128` (`BM=128, BN=64`, `f16x2` LDS) |
| **Small-Batch Verify** | `2 <= B <= 9` | **Balanced bandwidth & latency** | `mmq_small_{q4_k,q6_k,q4_0,q8_0}_dp4a` (`B_TILE=9`, `0` shared mem, `0` spill) |
| **Decode** | `B = 1` | **Memory bandwidth** | `matvec_*_dp4a` (Wave32 `16`-row/WG, `Q8_1` activations, `MUL_MAT_ADD`) |

---

## 2. Model Format & Quantization

ACME Engine reads **GGUF v2/v3** files zero-copy via `mmap`, paired with two compact binary sidecar formats (`MMKV` v1 for `KVBits` and `MMEG` v1 for `EAGLE-3`):

```text
GGUF header
├── metadata: architecture (qwen3/llama/minimind), n_layers, d_model, n_heads, n_kv_heads, rope_theta, vocab...
├── tokenizer: token vocabulary + BPE merges (GPT-2 byte-level BPE)
└── tensors: weights mapped directly from read-only mmap
```

### 2.1 Supported Quantization Formats

| Format | Bits / Weight | Role & Hardware-Specific Layout |
|---|---:|---|
| **`F32`** | `32.0` | Reference oracle; always preserved for `*_norm.weight` and 1D tensors |
| **`F16`** | `16.0` | Half-precision baseline, high-fidelity embeddings/head |
| **`Q8_0`** | `8.5` | Near-lossless; 8-block `uvec4` (`272 B / 256 elems`) on Vulkan |
| **`Q5_0`** | `5.5` | Pareto midpoint between `Q4` and `Q6_K` for ILP plans |
| **`Q4_0`** | `4.5` | Fast dequantization; 8-block `uvec4` (`144 B / 256 elems`) on Vulkan |
| **`IQ4_NL`** | `4.5` | 16-centroid non-linear LUT for error-sensitive layers at 4.5 bpe |
| **`Q4_K` / `Q4_K_M`** | `~4.5` | Super-block `QK_K=256`; default speed/quality sweet spot |
| **`Q6_K`** | `~6.6` | Near-lossless; zero-pad 8-block `105×uvec4` packing (`-6.25%` VRAM on Vulkan) |

Beyond fixed-format quantization (`acme-engine quantize --type ...`), the offline pipeline in [`tools/ilp_quant/`](../tools/ilp_quant/) pairs `acme-engine profile-kernels` with `--plan plan.json` to solve a **two-constraint True-Fisher ILP** (`storage` × `measured latency`) and optional **`AquaPIC`** GPTQ compensation (`compensate_aquapic.py`) with `0` runtime overhead.

---

## 3. Evolution Roadmap

| Version | Highlights | Milestone (`Qwen3-0.6B` / `MiniMind-3`) | Status |
|---|---|---|---|
| **`v0.0.0` (`v0`)** ([spec](specs/B-v0-spec.md)) | Zero-copy GGUF, `F32`/`F16`, PyTorch-parity forward pass, KV cache, sampling, CLI | Logits match PyTorch (`< 1e-4`); `1.5 / 1.4 tok/s` (`1T scalar`) | Done |
| **`v0.1.0` (`v1`)** ([spec](specs/B-v1-spec.md)) | `Q8_0`/`Q4_0`, `AVX2`/`NEON`, deterministic `ThreadPool`, `quantize` | `45.6 / 33.3 tok/s` (`8T avx2`), `MiniMind-3` `268.8 tok/s` | Done |
| **`v0.2.0` (`v2`)** ([spec](specs/B-v2-spec.md)) | `Q4_K_M`/`Q6_K`, `AVX-512 VNNI`, CPU Flash-Attention, KV `f16`/`q8` + `shift`, `0`-alloc decode | `167.4 / 26.4 tok/s` (`474 MB` RSS) | Done |
| **`v0.3.0` (`v3`)** ([spec](specs/B-v3-spec.md)) | `wgpu` backend (`Vulkan`/`DX12`/`Metal`), `WGSL` shaders, Hybrid & Full-GPU | `474.0 / 51.5 tok/s` (`2.83×` CPU prefill) | Done |
| **`v0.4.0` (`v4`)** ([spec](specs/B-v4-spec.md)) | HTTP/1.1 + SSE OpenAI server, Grammar/GBNF/`VocabTrie`, Tool Calling, Speculative, Continuous Batching | Prefix Cache `-76.2%` TTFT; 4-slot `1.49×` | Done |
| **`v0.5.0` (`v5`)** ([spec](specs/B-v5-spec.md)) | `Repacked4x4` fused `QKV`/`GateUp`, `KV Q8_G`, 1-submit `wgpu` | CPU `q8` **`63.5 tok/s`** (**`+71.7%` vs `llama.cpp`**) | Done |
| **`v0.6.0`–`v0.6.1` (`v6`)** ([spec](specs/B-v6-spec.md)) | 512-bit VNNI, `Repacked8x8`, Split-K `wgpu`, dynamic stealing, GQA KV-sharing, L1D `MT=8` | CPU `q8` `61.7` (`+83.4%` vs `llama.cpp`), `wgpu` `792.9 / 71.6`, `2.6×` faster load | Done |
| **`v0.7.0`–`v0.7.1` (`v7`)** ([spec](specs/B-v7-spec.md)) | **Native Vulkan 1.3** (`ash`, `coopmat_128` `128×64`, 8-block `uvec4`, `dp4a`, fused RoPE/KV) | **`2428.2 / 76.3 tok/s`** (prefill **`+2.0%` vs `llama.cpp`**, `3.01×` `wgpu`) | Done |
| **`v0.7.2`–`v0.8.0`** ([spec](specs/B-ilp-quant-spec.md)) | True-Fisher ILP (`Q5_0`, `IQ4_NL`, `profile-kernels`, `--plan`, `ppl`), **`AquaPIC`**, Stage 2 kernels, **`KVBits`** (`MMKV` v1) | `ilp-fast+AquaPIC` **`82.6 tok/s`** (PPL `96.21`); `KVBits r=64` **`57.3×`** compression (`4.4 MB`) | Done |
| **`v0.8.1`–`v0.8.2`** | `Q6_K` `105×uvec4` zero-pad, `kv=f16` zero-conv FA, **`KVBits` Split-K `dp4a` `f16x2` coalesced** | `Q4_K_M q8` **`2432.9 / 80.7`**, `ilp-fast+AquaPIC` **`84.8`**, `KVBits` decode **`2.29×–4.46×`** faster | Done |
| **`v0.8.3`** | **`XGrammar`** adaptive token mask cache, server `GrammarCache`, Vulkan GPU Masked Top-K | `compute_mask` `6.083 →` **`0.014 ms/tok`** (`435×`); JSON Schema **`82.68 tok/s`** | Done |
| **`v0.8.4`** | **`NumericBridge`** (`acme-engine parity`) per-layer tracing & auto-bisect | Pinpoints `Q8_G` `L0` noise on `Qwen3` (`0` hot-path overhead) | Done |
| **`v0.9.0`** | Speculative v2: Vulkan 1-submit `VkVerifyBuffers`, **Prompt Lookup N-gram** (`--draft-ngram`), RDNA3 `flash_attn_prefill_coopmat` fix | `--draft-ngram 3` `220.7 tok/s` (`bench`), `247.0 tok/s` (`100%` repeat) | Done |
| **`v0.9.1`** | 1-layer **EAGLE-3** sidecar (`LlamaForCausalLMEagle3` / `MMEG` v1), 3-layer Vulkan feature tap, HF converter & Colab trainer | `F16` **`35.8 tok/s`** (`+30%`); `Q4_K_M` `61.3%` accept (`K=8`) | Done |
| **`v0.9.2`** | **`VkEagleDraft`** fully on Vulkan (`Q8_0`/`Q4_0`), **GPU Verify Batch Argmax** (`B × 8 B`), **Auto-Bypass** (`K=0`) | Draft `10.3 →` **`1.63 ms/tok`** (`6.3×`); `Q4_K_M` `103.4`, `F16` **`77.4 tok/s`** (`2.94×`) | Done |
| **`v0.9.3`** | **Small-Batch `dp4a` Verify** (`mmq_small_{q4_k,q6_k,q4_0,q8_0}_dp4a`, `B_TILE=9`, **`56` SPIR-V**) | `bench ngram` **`320.7 tok/s`** (`4.05×`), `EAGLE-3 Q4_K_M` **`131.1 tok/s`** (`1.53×`) | Done |
| **`v0.10.0`–`v0.10.10`** | Zero-dep **Native CUDA (`sm_75+`)** (`gpu-cuda = []`, `6` `.cu` / `63` kernels: zero-stack-frame LPT bank-free WMMA FA2 w/ direct FP16 `Q`/`O`, FP16 `QKV`/`Gate+Up` `cuBLASLt`, hardware `F2FP`, precomputed `f64` RoPE, 4-row/warp `Q6_K` `lm_head`, Split-K-16 Flash-Decoding, WMMA MMQ, `KVBits` Split-K `dp4a`, **`CUDA Graphs`**, [Colab 1-click](../notebooks/acme_engine_cuda_colab.ipynb)) | Colab T4 (`v0.10.10`): **`0 B` stack frame / `0 B` spill**, **`6/6` parity PASS (`2.37s`)**, 6/6 fair-depth sweep (`pp512 q8: 18,458.4`, `pp2048: 16,162.7`) | Done |
| **`v0.11.0`–`v0.11.4`** | **Bounded HTTP worker pool**, RFC 7230 §6.6 half-close, **`acme_*`** histograms, `bench --runs N --json-out`, [`tools/bench_serve.py`](../tools/bench_serve.py), **strided `cuBLASLt` `ld_d`**, **dynamic `w_f16_scratch`**, generalized **`Q6_K r4`**, **`uint4` (`LDG.E.128`) `2`-row/warp `Q4_K`** | Colab T4 (**`6/6` parity `2.32s`**): `0.6B` **7/7 fair-depth** (peak **`280.6`**, `tpot p50 3.53 ms`); **`Qwen3-4B` (`v0.11.4`)**: **`2,412.6 / 60.0`** (**`+24.4%` pp, `+22.8%` `-d 512`, `+14.9%` `-d 0`** vs `llama.cpp`) | Done |
| **`v0.12.0`** | **Shared-Weight Multi-Slot CUDA** (`Arc<CudaShared>`, `CudaSession::clone_slot`, `Session::with_shared_slot`) + **True GPU Batched Decode `B=2..16`** (`CudaSession::batch_step_tokens_gpu`, `63/63` kernels) | Colab T4 (**`8/8` parity `5.22s`**): `kv=f16` **`20,061.4 / 292.7`**, `kv=q8` **`19,644.4 / 291.9`**, `serve c=8` **`306.5 tok/s`** (**`+24.4%`** vs `v0.11.4`) | Done |
| **`v0.12.1`** | **GPU Batched Argmax `B×4 B`** (`scheduler.rs` + `float4` `acme_batch_argmax`) + **vectorized `uint4` `mmq_small_q4_k_dp4a` & SWAR `mmq_small_q6_k_dp4a`** (`63/63` kernels) | Colab T4 (**`8/8` parity `6.51s`**): **`ngram K=8 467.6`**, **`serve c=1/4/8: 282.5 / 349.9 / 426.0 tok/s`** (**`+72.9%` vs `v0.11.4`**, `TPOT p50 9.20 ms`) | Done |
| **`v0.12.2`** | **`AcmeSlotKvDesc` (`48 B`) + Batched QK-norm/RoPE/KV-append + Batched Split-K Flash-Decoding + Fused `mmq_small_q4_k_multi_dp4a`** (`67/67` kernels) | Colab T4 (**`0 B` spill**, launches `B=4/8`: **`620/956 → 284`**): **`kv=f16 pp512 20,228.0`**, **`MMQ tg 292.9`**, **`ngram K=8 474.3`**, **`serve c=1/4/8: 286.8 / 409.7 / 508.7 tok/s`** (**`+106.5%` / `2.06×` vs `v0.11.4`**) | Done |
| **`v0.12.3`** | **`CU_STREAM_CAPTURE_MODE_THREAD_LOCAL` + Batched CUDA Graphs (`B=2..9`) + `2 rows/warp` `mmq_small_{q4_k,q6_k,q4_k_multi}`** (`67/67` kernels) | Colab T4 (**`8/8` parity `6.51s`**, **`0 B` spill**): **`kv=q8 pp512 20,117.8`**, **`kv=f16 tg 293.7`**, **`pp2048 16,945.4 / 254.3`**, **`ngram K=8 583.0`** (`2.26×`), **`serve --parallel 8 c=1/4/8: 287.6 / 560.6 / 679.7 tok/s`** (`10.62 req/s`, **`2.76×` vs `v0.11.4`**), 5-run **`287.9 ± 9.2 tok/s`** | Verified |
| **`v0.12.4`** | **Startup Batched CUDA Graph pre-warm (`B=2..=parallel.min(9)`) + `DEFAULT_PREFILL_CHUNK = 512` + `4 rows/warp` (`16 rows/block`) `acme_mmq_small_q6_k_dp4a` + CI `scripts/check_cuda_abi.py`** (`67/67` kernels) | Colab T4 (**`8/8` parity `6.08s`**, `ready in 1.51s`): **`kv=f16 pp512 20,326.4`**, **`MMQ tg 294.8`**, **`ngram K=8 588.1`** (`2.29×`), **`serve --parallel 8 c=1/4/8: 278.5 / 605.8 / 809.0 tok/s`** (`12.64 req/s`, **`3.28×` vs `v0.11.4`**, `TTFT p99 -62.4%`), 5-run **`287.2 ± 0.9`** | Verified |
| **`v0.12.5`** | **GGUF metadata ceilings & tensor cross-check + Slowloris total-request `deadline` (`408`) + `slot_ctx` auto-clamp + CI `.spv`/Lavapipe & Release tests + `benchmarks/`** | Hardening & reproducibility release (raw T4 JSON committed in [`benchmarks/`](../benchmarks/README.md)) | Verified |
| **`v0.12.6`** | **Non-blocking per-round speculative streaming (`start_session` + `step_round` for `--draft-model`/`--draft-ngram`/`--eagle3`, early cancel & multi-slot interleaving) + Vulkan `STORE_TILE` & `ThreadPool` panic propagation** | CPU/CI verified (`tests/server_hardening.rs` 10/10) | Verified |
| **`v0.13.0`** | **HTTP/1.1 Keep-Alive + per-request inference timeout (`504`) + structured NDJSON logs (`--log-json`) + `keepalive`/`timed_out` metrics + [`tools/soak_serve.py`](../tools/soak_serve.py)** | CPU/local verified (`tests/server_hardening.rs` 13/13) | Verified |
| **`v0.14.0`** | **SentencePiece BPE (`llama`/`spm`) & Unigram Viterbi (`t5`/`unigram`) (`<0xHH>` fallback, XGrammar `VocabTrie`) + pure NDJSON `slot_ctx_clamped` warning** | `d9861df` | Verified |
| **`v0.15.0`** | **`llama2` / `mistral` / `gemma` chat templates + `--template auto` GGUF auto-detection + modular `src/gpu_cuda/session/` (6 modules) & `src/cli/` (6 modules)** | Colab T4 verified (**`8/8` parity**, 60s soak **`0%` err / `+0.11%` RSS**, **`Mistral-7B` `1,409.0 / 40.9 tok/s`**) | Done |
| **`v0.16.0`** | **PagedAttention (`KV_BLOCK_SIZE = 16`)**: shared `CpuPagedKvPool` / `CudaKvPool`, 4 new CUDA paged kernels (**`71/71`**), 128-bit chained prefix hashing, cross-slot sharing, LRU eviction, invisible preemption, `--kv-paged` / `--no-kv-paged` (default on), 4 `acme_kv_*` Prometheus metrics | CPU/server verified (`tests/paged_kv.rs` **`4/4`** PASS incl. tight 4-block preemption recovery & bit-exact parity) | Done |
| **`v0.16.1`** | **Patch**: `cuda/ops.cu` `kv_pos` fix inside `qk_norm_rope_kv_append_impl`, `OPS_KV_POS_CHECK` static guard, Colab T4 Section 12 | `62596db` (`ptxas -v`: `0 B` spill on all 4 paged kernels) | Done |
| **`v0.16.2`** | **Patch**: `acme_flash_attn_prefill_paged` generic `t_base = blockIdx.y * blockDim.y`, `batch == 1` paged descriptor upload, `PAGED_PREFILL_TBASE_CHECK` | `91bff33` (CI & Release green) | Done |
| **`v0.16.3`** | **Patch**: eliminate odd-batch `__shfl_sync` warp deadlock + `sS`/`sP` union race in `flash_attn_prefill_wmma_paged`, `PAGED_WMMA_SYNC_CHECK`, `head_dim=128` odd-batch test (#10) | `fafc6e4` (Colab T4: `10/10` `cuda_parity` `12.28s`, Cell 12 PASS) | Done |
| **`v0.16.4`** | **Perf**: **`74/74` CUDA kernels** — fused `QKV`/`Direct-F16` paged prefill, `Auto` `cuBLASLt` `batch >= 10` (`m=16` pre-warm), 2-head GQA `p`/`p+4` paged Split-K with `block_table` caching | Pending Colab T4 re-bench (`v0.16.4` Release triggered) | **Current** |

---

## 4. Core Technical Building Blocks

- **CPU SIMD & Weight Repacking:** Weights are repacked into `16`/`32 B`-aligned `W4`/`W8` tiles (`src/model/repack.rs`) with fused `QKV` and `Gate+Up` dispatch to cut thread-pool barrier stalls. Hot loops dispatch dynamically to `AVX-512 VNNI`, `AVX2 + FMA + F16C`, or `ARM NEON / sdot`, using register-only `expf`/`roundf`.
- **Native Vulkan 1.3 (`src/gpu_vk/`):** Dynamically loaded via `ash`, routing cleanly across three kernel tiers: `matmul_*_coopmat_128` (`B >= 10`), `mmq_small_*_dp4a` (`2 <= B <= 9`, `0` shared memory, `18` flat scalar registers `a0..a8`/`b0..b8` to prevent VGPR spilling), and `matvec_*_dp4a` (`B = 1`). Single-submit `vkQueueSubmit2` + `64 B` Push Constants + `VkArenaAllocator` with `HOST_CACHED` staging keep host overhead minimal.
- **KV Cache & Extreme Compression:** Supports `f32`, `f16`, `Q8_G` (`G=32` for `head_dim=128/96`, `G=16` for `head_dim=80`), in-place `shift` mode preserving `--sink-tokens`, and **`KVBits`** (`MMKV` v1) executing **Absorbed Latent Attention** directly on group-32 `int4` codes (**`57.3×`** compression at `r=64`, Split-K `dp4a` + transposed `f16x2` `E/D`).
- **XGrammar & Lossless Speculative Decoding:**
  - `CompiledGrammar` (`src/grammar/cache.rs`) precomputes byte-level CFG states + local DFAs + `AdaptiveMask` (`Empty` / `Sparse` / `Bitset`), paired with **GPU-side Masked Top-K** (`argmax_topk_pass1.comp`) directly inside Vulkan (`0.014 ms/tok` at `vocab=151,669`).
  - Speculative v2 supports three mutually exclusive drafters: `--draft-model`, `--draft-ngram <2..=6>` (`0` extra VRAM), and `--eagle3 <path.eagle3>` (`VkEagleDraft` fully on GPU with **Auto-Bypass `K=0`**).

---

## 5. Numerical Verification & Testing

1. **Oracle-first & Golden Logits:** Every SIMD kernel (`avx2`, `avx512`, `neon`), `wgpu` shader, Native Vulkan kernel, and `KVBits` path is verified against the `scalar`/CPU oracle and PyTorch golden logits (`tests/golden_qwen3.rs`, `tests/v1_kernels.rs`, `tests/vk_parity.rs`).
2. **Per-Layer Diagnostics (`NumericBridge`):** `acme-engine parity --ref <scalar|cpu> --cand <cpu|vulkan|wgpu>` captures `embed`, `L{i}.post_attn`, `L{i}.post_ffn`, and `logits`, computes `max_abs_err`, `rmse`, `rel_l2_err`, `cosine_sim`, `top1`, `top5_overlap`, and `kl_div`, pinpoints **`first_divergent_stage`**, and classifies the root cause (`nan_or_inf`, `layout_or_indexing`, `norm_or_scale_mismatch`, `quant_or_rounding_drift`) with **`0` overhead** when disabled.
3. **21 Integration Test Suites (`tests/`):** Enforce `0` heap allocs during decode & grammar (`#[global_allocator]`), `0` GPU buffer allocs during decode, `0` proc-macro crates (`default` & `gpu-vulkan`), bit-exact multithreaded determinism, and full OpenAI HTTP/SSE API compliance.

---

## 6. Crate Layout

Repository layout: Rust source under `src/`, **`6` `.cu` modules (`63` kernels)** for Native CUDA, **`56` `.comp` + `56` `.spv`** Native Vulkan 1.3 shaders, **`35` `.wgsl`** `wgpu` shaders, and integration test suites in `tests/`.

```text
acme-engine/
├── Cargo.toml             # acme-engine, rust-version 1.89, AGPL-3.0-only, 0 proc-macros (default, gpu-cuda, gpu-vulkan)
├── build.rs               # Compiles .cu -> multi-arch .fatbin + PTX when gpu-cuda is enabled
├── Dockerfile             # multi-stage rust:1.89-slim -> debian:bookworm-slim (non-root)
├── .github/workflows/     # Linux & Windows CI (fmt, clippy, 0 proc-macro check, test, selftest)
├── cuda/                  # 6 .cu modules / 63 kernels: mmq_dp4a, prefill_gemm, flash_attn, kvbits_cuda, ops, eagle_cuda
├── notebooks/             # acme_engine_cuda_colab.ipynb (1-click Colab T4/L4/A100)
├── scripts/               # build_cuda.sh
├── docs/                  # architecture(.vi).md, changelog(.vi).md, manual(.vi).md, specs/
├── tools/
│   ├── ilp_quant/         # calibrate_fisher.py, solve_ilp.py, compensate_aquapic.py, recalibrate_latency.py, quant_sim.py
│   ├── kvbits/            # train_kvbits.py, test_kvbits_py.py
│   ├── eagle3/            # convert_hf_eagle3.py, train_eagle3.py
│   ├── compile_vk_shaders.{ps1,sh}, bench.{ps1,sh}, convert_hf_to_gguf_v0.py, make_golden.py
├── src/
│   ├── main.rs            # Thin CLI dispatcher (51 lines) delegating to src/cli/
│   ├── cli/               # mod, options, generate (generate/chat/serve), bench, inspect, tools (selftest/ppl/parity/profile-kernels/quantize)
│   ├── lib.rs             # Public Rust API
│   ├── error.rs           # AppError + exit codes 1..=9
│   ├── json.rs            # Pure-std RFC 8259 parser/serializer (0 unsafe)
│   ├── cuda_build_spec.rs # CUDA sm_75+ build specification shared with build.rs
│   ├── gpu_config.rs      # DeviceMode, GpuBackend (Auto/Cuda/Vulkan/Wgpu), GpuOffload
│   ├── gpu_backend.rs     # Unified Cpu / Cuda / Vulkan / Wgpu abstraction
│   ├── gguf/              # reader (+ mmap prefetch), tensor, types (F32/F16/Q8_0/Q4_0/Q5_0/IQ4_NL/Q4_K/Q6_K), value
│   ├── gpu_cuda/          # (#[cfg(feature = "gpu-cuda")], 0 extra crates): ffi, device, kv_cache, eagle, session/{mod,kernels,layer,single,eagle,batched}
│   ├── gpu_vk/            # (#[cfg(feature = "gpu-vulkan")]): device, memory, buffer, pipelines, kv_cache, eagle (VkEagleDraft), session
│   │   └── shaders/       # 56 *.comp -> 56 *.spv (coopmat_128, dp4a, mmq_small_dp4a, kvbits Split-K, masked argmax)
│   ├── gpu/               # (#[cfg(feature = "gpu-wgpu")], 0 unsafe): device, buffer, pipelines, kv_cache, session
│   │   └── shaders/       # 35 *.wgsl (Vulkan/DX12/Metal fallback)
│   ├── grammar/           # (0 unsafe): gbnf, schema, trie, cache (XGrammar CompiledGrammar), matcher (0-alloc)
│   ├── speculative.rs     # (0 unsafe): SpeculativeRunner & PromptLookupRunner (--draft-ngram)
│   ├── eagle3.rs          # (0 unsafe): MMEG v1 loader, Eagle3Runner, Auto-Bypass (K=0)
│   ├── kvbits.rs          # (0 unsafe): MMKV v1 loader & Absorbed Latent Attention
│   ├── parity.rs          # (0 unsafe): NumericBridge per-layer trace & auto-bisect
│   ├── profile_kernels.rs # Decode kernel micro-benchmark emitting JSON for ILP
│   ├── server/            # (0 unsafe): http, routes, sse, scheduler (+ GrammarCache, Prefix Cache), tools, guardrail, metrics
│   ├── ops/               # matvec, matmul, flash_attn, kquants, norm, quant, rope, silu, softmax, simd/{mod,scalar,avx2,avx512,neon}
│   ├── model/             # config, weights, repack (W4/W8), layer (+ traced hooks), forward, scratch
│   ├── tokenizer/         # bpe, spm (SentencePiece BPE/Unigram), bytes, pretok, template (auto/chatml/chatml-think/llama2/mistral/gemma + Role::Tool)
│   ├── quantize.rs        # F32/F16 -> Q8_0/Q4_0/Q5_0/IQ4_NL/Q4_K/Q4_K_M/Q6_K + --plan + --verify
│   ├── thread_pool.rs     # Fixed ThreadPool + dynamic work-stealing + spin-then-park + --pin-threads
│   ├── kv_cache.rs        # KvCache f32/f16/Q8_G, KvMode strict/shift, truncate, --large-pages
│   ├── sampler.rs         # Temp -> RepeatPenalty -> TopK -> TopP -> Mask -> ChaCha20Rng / sample_residual
│   ├── bench.rs           # Prefill/decode/speculative benchmark + peak RSS + CSV
│   └── testkit.rs         # Synthetic GGUF generator for selftest & integration tests
└── tests/                 # integration test suites (cuda_parity, vk_parity, eagle3, kvbits, ilp_quant, parity_bridge, grammar, speculative, zero_alloc, ...)
```

### 6.1 Dependency Policy

| Crate | Status | Purpose |
|---|---|---|
| `memmap2 = "=0.9.5"` | Default | Zero-copy `mmap` for GGUF files |
| `half = "=2.4.1"` | Default | `f16` ↔ `f32` conversion (`cfg-if` transitive) |
| `gpu-cuda = []` | Optional (`--features gpu-cuda`) | Direct `libcuda` + `libcublasLt` FFI (**0 extra crates, 0 proc-macros**) |
| `ash = "=0.38.0"` | Optional (`--features gpu-vulkan`) | Dynamic Vulkan 1.3 loader (**0 proc-macros, 0 C-SDK**) |
| `wgpu = "=24.0.5"`, `pollster = "=0.4.0"` | Optional (`--features gpu-wgpu`) | Cross-platform DX12 / Metal / WebGPU fallback (`WGSL`) |
| `serde`, `tokio`, `hyper`, `axum`, `clap`, `anyhow`, `thiserror`, `rayon`, `regex` | **Forbidden** | Preserves minimal binary size (`3.84 MB` Windows Vulkan) and **0 proc-macros** |

---

## 6.5 Runtime Architecture

### 6.5.1 Layered Overview

```mermaid
flowchart TD
    subgraph L1["1. CLI & OpenAI HTTP/SSE Server"]
        CLI["CLI (src/main.rs + src/cli/): serve | chat | generate | inspect | bench | ppl | parity | profile-kernels | quantize | selftest"]
        HTTP["HTTP/1.1 + SSE (src/server/: http, routes, sse, metrics, tools, guardrail)"]
    end

    subgraph L2["2. Scheduling, Grammar, Speculative & Diagnostics"]
        SCHED["Scheduler (scheduler.rs): Slot Pool + Prefix Cache + GrammarCache"]
        GRAM["XGrammar (src/grammar/): CompiledGrammar + VocabTrie + 0-alloc Matcher"]
        SPEC["Speculative v2 (speculative.rs, eagle3.rs): Draft Model | N-gram | EAGLE-3 + Auto-Bypass"]
        PAR["NumericBridge (parity.rs): Per-layer trace & auto-bisect"]
        TOK["Tokenizer (src/tokenizer/): GPT-2 BPE + SPM/Unigram + auto/ChatML/Llama2/Mistral/Gemma + Role::Tool"]
        SAMP["Sampler (sampler.rs): Temp/Repeat/TopK/TopP + ChaCha20Rng"]
    end

    subgraph L3["3. Model & KV Cache Layer"]
        FWD["Session (src/model/ + gpu_backend.rs): CPU | Hybrid | Full-GPU"]
        REPACK["RepackedWeights (repack.rs): W4/W8 Tiles + Fused QKV/GateUp"]
        KVC["KvCache (kv_cache.rs): f32 | f16 | Q8_G + Strict/Shift + Truncate"]
        KVB["KVBits (kvbits.rs): MMKV v1 Absorbed Latent Attention"]
    end

    subgraph L4["4. Compute Backends"]
        CPU["CPU SIMD (src/ops/): AVX-512 VNNI | AVX2 | NEON | Scalar + ThreadPool"]
        VK["Native Vulkan 1.3 (src/gpu_vk/): 56 SPIR-V (coopmat_128, mmq_small_dp4a, dp4a, VkEagleDraft)"]
        WGPU["wgpu Fallback (src/gpu/): 35 WGSL (DX12 / Metal / WebGPU)"]
    end

    subgraph L5["5. Zero-Copy Storage"]
        GF["GgufFile (src/gguf/): Mmap + OS Prefetch"]
        TV["TensorView: F32/F16/Q8_0/Q4_0/Q5_0/IQ4_NL/Q4_K/Q6_K"]
    end

    CLI --> HTTP
    CLI --> TOK
    CLI --> SAMP
    CLI --> FWD
    CLI --> PAR
    HTTP --> SCHED
    HTTP --> TOK
    SCHED --> GRAM
    SCHED --> SPEC
    SCHED --> SAMP
    SCHED --> FWD
    SPEC --> FWD
    GRAM --> SAMP
    PAR --> FWD
    FWD --> REPACK
    FWD --> KVC
    FWD --> KVB
    FWD --> CPU
    FWD --> VK
    FWD --> WGPU
    REPACK --> TV
    VK --> TV
    WGPU --> TV
    GF --> TV
```

### 6.5.2 Memory Ownership & Zero-Alloc Hot Path

```mermaid
flowchart LR
    DISK["Files: .gguf / .eagle3 / .kvbits"] -->|"Mmap::map + OS prefetch"| MMAP["Read-only mmap region"]
    MMAP -->|"zero-copy slice"| TV["TensorView (source weights)"]

    subgraph ONCE["Allocated once at init"]
        RP["RepackedWeights (CPU W4/W8)"]
        KVM["KvCache / KVBits (CPU & VRAM)"]
        GR["GrammarMatcher & grammar_mask_buf (~19 KB)"]
        VKA["VkArenaAllocator + HOST_CACHED staging"]
        VKV["VkVerifyBuffers (lazy, max B=16, BatchArgmax B×8 B)"]
        VKE["VkEagleDraft + VkEagleTapBuffers (lazy, VRAM feature tap)"]
    end

    TV -.->|"direct read, no full-matrix dequant"| HOT["Decode / Verify / XGrammar hot path: 0 heap alloc & 0 GPU buffer alloc"]
    RP --> HOT
    KVM --> HOT
    GR --> HOT
    VKA --> HOT
    VKV --> HOT
    VKE --> HOT
```

### 6.5.3 Single-Step Decode & Verify Dispatch on Native Vulkan 1.3

```mermaid
flowchart TD
    IN["Input tokens (batch B, start_pos)"] --> EMB["embed_tokens.comp on VRAM"]
    EMB --> ROUTE{"Select kernel by batch size B"}
    ROUTE -->|"B == 1 (Decode)"| MV["matvec_*_dp4a (Wave32 16-row/WG, Q8_1, MUL_MAT_ADD)"]
    ROUTE -->|"2 <= B <= 9 (Verify / Short Prefill)"| SM["mmq_small_*_dp4a (B_TILE=9, 0 smem, 18 flat regs)"]
    ROUTE -->|"B >= 10 (Prefill chunk)"| CM["matmul_*_coopmat_128 (128×64, f16x2 LDS)"]

    MV --> FA{"KV Cache Type"}
    SM --> FA
    CM --> FA
    FA -->|"F32 / F16 / Q8_G"| FA_STD["qk_norm_rope + kv_append + flash_attn (Split-K / coopmat)"]
    FA -->|"KVBits (MMKV v1)"| FA_KVB["kvbits_encode (f16x2) + Split-K dp4a + reduce -> Q8_1"]

    FA_STD --> TAP{"EAGLE-3 enabled?"}
    FA_KVB --> TAP
    TAP -->|"Yes (3 post_ffn layers)"| EAG["VkEagleTapBuffers -> VkEagleDraft (Q8_0/Q4_0, ~1.63 ms/tok)"]
    TAP -->|"No"| HEAD
    EAG --> HEAD["rmsnorm_q8_1 + lm_head"]
    HEAD --> OUT["argmax_topk_pass1/2 (1-submit, XGrammar MaskBuf or BatchArgmax B×8 B)"]
```

### 6.5.4 Design Invariants Mapped to Source & Tests

| Design Invariant | Implementation | Enforcing Test Suite |
|---|---|---|
| **Zero-copy GGUF weights** | `GgufFile` owns `Mmap`; `TensorView<'a>` borrows `&'a [u8]` | `tests/gguf_parse.rs` |
| **0 heap alloc on CPU decode & grammar** | `Scratch`, `KvCache`, `Sampler`, `GrammarMatcher` allocated once | `tests/zero_alloc.rs`, `tests/grammar.rs` |
| **0 GPU buffer alloc on Full-GPU decode** | `VkArenaAllocator`, `grammar_mask_buf`, `VkVerifyBuffers`, `VkEagleDraft` | `tests/vk_parity.rs` (`test_vk_full_decode_zero_alloc`) |
| **0 proc-macro crates (`default` & `gpu-vulkan`)** | Only `memmap2`, `half` (+ dynamically loaded `ash`) | `ci.yml`, `tests/vk_parity.rs` (`test_vulkan_build_keeps_zero_proc_macros`) |
| **Numerical parity with `scalar`/CPU** | `NumericBridge` (`src/parity.rs`), `mmq_small`, `KVBits`, `EAGLE-3` tests | `tests/parity_bridge.rs`, `tests/vk_parity.rs`, `tests/eagle3.rs`, `tests/kvbits.rs` |
| **Lossless speculative decoding** | `Draft-Verify-Truncate`, Dirac N-gram residual, `d2t` residual & Auto-Bypass | `tests/speculative.rs`, `tests/eagle3.rs` |
| **Bit-exact multithreaded CPU** | Independent row chunks, fixed `ThreadPool` | `tests/v1_kernels.rs`, `tests/continuous_batching.rs` |

---

## 7. Verified Benchmarks vs. `llama.cpp`

### 7.1 Vulkan 1.3 & CPU (AMD Ryzen 7 7840HS + Radeon 780M, `Qwen3-0.6B`)

| Workload | ACME Engine | `llama.cpp b13141` | Notes |
|---|---:|---:|---|
| **Vulkan `Q4_K_M`, `kv=q8` (`pp512`)** | **`2448.9 tok/s`** | `2374–2394 tok/s` | **`+2.3% to +3.1%` faster** |
| **Vulkan `Q4_K_M`, `kv=q8` (`tg128`)** | `79.1–80.7 tok/s` | `79.8–80.8 tok/s` | `~100%` parity |
| **Vulkan `ilp-fast + AquaPIC`, `kv=q8`** (`370 MB`, PPL `96.21`) | **`84.8 tok/s`** | `80.8 tok/s` | **`+5.0%` faster**, `-31 MB` disk, `-108 MB` RSS |
| **Vulkan `Q4_K_M`, `kv=f16` (`pp512 / tg128`)** | `2464.0 / 76.1 tok/s` | `2678.5 / 81.9 tok/s` | Engine `bench` scans KV at `pos=512..639`; packed `uint[]` vs `float16_t` |
| **Vulkan EAGLE-3 GPU (`Q8_0`, `K=4`, `temp=0`)** | **`120.4–131.1 tok/s`** | `80.76 tok/s` *(baseline)* | **`+49% to +62%` faster** |
| **Vulkan `F16` EAGLE-3 GPU (`K=4..8`)** | **`50.2–77.4 tok/s`** | `~26–27 tok/s` *(baseline)* | **`1.9×–2.9×` faster** |
| **Vulkan `--draft-ngram 3` (`bench`)** | **`320.7 tok/s`** | `79.1 tok/s` *(no draft)* | **`4.05×` speedup** |
| **Vulkan `--draft-ngram 3` (W1 verbatim repeat)** | **`266.1 tok/s`** | `85.2 tok/s` *(no draft)* | **`3.12×` speedup** |
| **JSON Schema (`XGrammar` + GPU Top-K)** | **`82.68 tok/s`** | — | **`0.007 ms/tok`** mask overhead |
| **CPU 8T `Q4_K_M`, `kv=q8` (`tg128`)** | **`61.7–63.5 tok/s`** | `33.7–37.0 tok/s` | **`+71% to +83%` faster** |
| **CPU 8T `Q4_K_M`, `kv=f16` (`pp512 / tg128`)** | `691.6 / 75.4 tok/s` | `1662 / 93.7–100.2 tok/s` | No fused `vcvtph2ps` / wide GEMM yet |
| **`KVBits r=64` (`ctx=2304`)** | **`4.4 MB` KV**, `1004.8 / 62.0 tok/s` | — | **`57.3×` KV compression** (`pp2048 / tg128`) |

### 7.2 Native CUDA (Google Colab NVIDIA Tesla T4, `Qwen3-0.6B-Q4_K_M`)

| Workload | ACME Engine (CUDA) | `llama.cpp` (CUDA) | Notes |
|---|---:|---:|---|
| **`kv=q8` (`pp512 / tg128`)** | **`19,645.8 / 292.6 tok/s`** *(Auto; `MMQ`: `3,754.0 / 294.8`; `cuBLASLt`: `19,688.4 / 291.5`)* | `10,158.6 / 256.6 tok/s` *(`-d 512`; `-d 0`: `284.2`)* | **`+93.4%` pp / `+14.0%` `-d 512` / `+3.0%` `-d 0`** |
| **`kv=f16` (`pp512 / tg128`)** | **`20,326.4 / 293.6 tok/s`** | `11,454.9 / 285.9 tok/s` *(`-d 0`; `-d 512`: `272.8`)* | **`+77.4%` pp / `+7.6%` `-d 512` / `+2.7%` `-d 0`** |
| **`kv=q8` (`pp2048 / tg128`)** | **`16,647.8 / 253.5 tok/s`** | `9,027.7 / 222.8 tok/s` *(`-d 2048`; `-d 0`: `280.4`)* | **`+84.4%` pp / `+13.8%` `-d 2048`** |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** | **`588.1 tok/s`** *(`89.7%` accept)* | `256.6 tok/s` *(`-d 512`)* | **`2.29×` faster** (`K=4` `96%`: `530.4`) |
| **`KVBits r=64` (`ctx=2304`, `pp2048 / tg128`)** | **`4.4 MB` KV**, **`1,753.3 / 135.7 tok/s`** | — | **`56.9×` KV compression** |
| **Serve `--parallel 8` (`--no-kv-paged`, `c=1/4/8`)** | **`287.4 / 611.0 / 799.4 tok/s`** *(`v0.12.4` peak `c=8`: `809.0`)* | — | `66/74` (`89.2%`) prefix hits, `ready in 1.51s` |
| **PagedAttention (`--kv-paged`, `--parallel 8`, `c=1/4/8`)** | **`234.2 / 457.7 / 562.3 tok/s`** | — | **`73/74` (`98.6%`) cross-slot hits**, `1,548`-tok ctx, `exact_match` preemption (`-18.5%..-29.7%` vs `OFF`) |
| **`Mistral-7B-Instruct-v0.3-Q4_K_M` (`kv=q8`, 3 runs)** | **`1,409.0 ± 2.7 / 40.9 ± 0.1 tok/s`** | — | SentencePiece BPE + `[INST]` auto-detect |

*(See [`changelog.md`](changelog.md) and [`manual.md §6`](manual.md) for full historical comparisons; verified **`10/10` `cuda_parity` PASS (`12.28s`)**, `0 B stack frame / 0 B spill` across all paged & FA2 kernels, and 60s soak **`0%` err / `+0.11%` RSS**.)*

---

## 8. Mitigated Risks & Out-of-Scope Items

### 8.1 Mitigated Risks

| Risk | Mitigation in Code |
|---|---|
| Silent numerical drift across optimizations | Golden logit tests + `NumericBridge` (`acme-engine parity`) pinpointing `first_divergent_stage` |
| Hidden heap / VRAM allocations causing stutter | `#[global_allocator]` (`tests/zero_alloc.rs`, `tests/grammar.rs`) & GPU alloc checks (`tests/vk_parity.rs`, `tests/cuda_parity.rs`) |
| Windows TDR driver timeouts (`LiveKernelEvent 141`) | Chunked prefill `--gpu-prefill-chunk` (`<= 512`) and slab splitting |
| VGPR spilling in small-batch shaders (`B = 2..9`) | 18 flat scalar registers (`a0..a8`, `b0..b8`), `0` shared mem, validated via `spirv-val` |
| Broken UTF-8 (`U+FFFD`) during SSE streaming | `StopStreamBuffer` and `<tool_call>` holdback always snap to valid UTF-8 boundaries |

### 8.2 Remaining Out-of-Scope Items

| Area | Not Supported Yet | Future Direction |
|---|---|---|
| **Model Architectures** | **MoE**, Encoder-Decoder, Vision/Multimodal, `value_length != key_length` | Extend `ModelConfig` & router |
| **GGUF & Quantization** | **`Q2_K`, `Q3_K`, `Q5_K`, `IQ1..IQ3`**; automatic `Wq`/`Wk` permutation for all external `llama.cpp` GGUFs | Additional block decoders & converter map |
| **Tokenizer & Templates** | **BPE-dropout**, **Full Jinja2 engine** | Pluggable template engine |
| **GPU & Scaling** | ROCm, **Multi-GPU / Tensor Parallel**, SSD streaming, CUDA `KVBits` `shift` mode, Vulkan/`wgpu` PagedAttention | Multi-GPU backend & Vulkan paged KV |
| **KV Cache & Serving** | Built-in **HTTP/2 / gRPC / TLS**, **Dynamic LoRA**, **Tree-attention verify**, CUDA fused paged prefill / 2-head GQA paged Split-K | Reverse-proxy TLS; optimize paged CUDA throughput |
| **Grammar & EAGLE-3** | Full JSON Schema `pattern` regex / `maximum`; speculative flags not yet wired into `chat` CLI | Expand schema compiler & CLI wiring |

---

Next reads: browse the version-by-version history in [`changelog.md`](changelog.md) and the full operational manual & `llama.cpp` comparison in [`manual.md`](manual.md).
