<p align="center">
  <a href="changelog.md">English</a> | <a href="changelog.vi.md">Tiếng Việt</a>
</p>

# Version & Technology History — ACME Engine (`acme-engine`)

This document tracks every release of **ACME Engine (`acme-engine`)**. Each milestone documents:
1. **Technologies & techniques applied** (with upstream paper/documentation links and internal specs/code).
2. **Bottlenecks or problems solved**.
3. **Measured results** (on reference hardware `AMD Ryzen 7 7840HS + AMD Radeon 780M Graphics` for CPU/`wgpu`/Vulkan and `Google Colab NVIDIA Tesla T4` for Native CUDA `v0.10.x`, models `Qwen3-0.6B` and `MiniMind-3`).

> Competitor baseline: **`llama.cpp b13141`** (Vulkan `-ngl 99 -fa 1` on `qwen3-0.6b-q4_k_m-pad.gguf`): `pp512 / tg128` = **`2393.88 / 79.79 tok/s`** (`kv=q8_0`), **`2594.68 / 79.94 tok/s`** (`kv=f16`).

---

## Evolution Overview

| Version | Commit / Status | `Qwen3-0.6B` `pp512 / tg128` | Key Milestone |
|---|---|---:|---|
| **`v0.0.0` (`v0`)** | foundation | `1.5 / 1.4` *(1T `scalar` `F16`, 16/16)* | First pure-Rust GGUF inference run, `0` proc-macros |
| **`v0.1.0` (`v1`)** | threads + SIMD | `45.6 / 33.3` *(8T `avx2` `Q4_0`)* | `Q8_0`/`Q4_0`, `ThreadPool`, `AVX2`/`NEON`, chat CLI |
| **`v0.2.0` (`v2`)** | K-quants + CPU FA | `167.4 / 26.4` *(8T `avx512` `Q4_K_M + q8`)* | `Q4_K_M`/`Q6_K`, `AVX-512`, `KV q8`/`shift`, CPU Flash-Attention |
| **`v0.3.0` (`v3`)** | first `wgpu` GPU | `474.0 / 51.5` *(Full-GPU `wgpu`)* | Hybrid/Full-GPU via WebGPU (`WGSL`), `2.83×` CPU prefill |
| **`v0.4.0` (`v4`)** | Serving & Speculative | `468.4 / 51.6` *(Full-GPU `wgpu`)* | OpenAI HTTP/SSE, Grammar/`VocabTrie`, Tool Calling, Speculative, Continuous Batching |
| **`v0.5.0` (`v5`)** | Major CPU/GPU jump | `759.9 / 66.5` *(GPU)* · `558.6 / 63.5` *(CPU)* | `Repacked4x4`, 1-submit `wgpu`, `KV Q8_G`, **CPU `q8` decode `+71.7%` vs `llama.cpp`** |
| **`v0.6.0` (`v6`)** | VNNI & Split-K | `746.2 / 62.8` *(Win Balanced)* | Fused norm/swiglu+quant, `Repacked8x8`, Split-K `wgpu`, `vec4` GEMV |
| **`v0.6.1` (`v6.1`)** | CPU bottleneck fix | `792.9 / 71.6` *(GPU)* · `522.5 / 70.4` *(CPU)* | Dynamic stealing grain `[1..16]`, GQA KV-sharing, L1D `MT=8`, `2.6×` faster load |
| **`v0.7.0` (`v7`)** | `b5d3940` | `1567.4 / 78.7` *(Native Vulkan)* | Native Vulkan 1.3 (`ash`, `coopmat` + `dp4a`), **`2.04×` `wgpu` prefill** |
| **`v0.7.1` (`v7.1`)** | `620eb78` | `2428.2 / 76.3` *(Vulkan `Q4_K_M q8`)* | `coopmat_128` `128×64`, group-8 `uvec4`, fused RoPE/KV — **prefill `+2.0%` vs `llama.cpp`** |
| **`v0.7.2`** *(ILP P1)* | `5931436` | — *(quantization pipeline)* | Two-constraint True-Fisher ILP Phase 1 (`profile-kernels`, `--plan`) |
| **`v0.8.0`** *(ILP P2 + 3 proposals)* | `6d6a80b` | `2410.0 / 75.7` *(`Q4_K_M`)* · **`2358.0 / 82.6`** *(`ilp-fast+AquaPIC`)* | `Q5_0`/`IQ4_NL`, `AquaPIC` GPTQ, Stage 2 kernels, `KVBits` `MMKV` v1 (**`57.3×` KV compression**) |
| **`v0.8.1`** *(Pack 1)* | verified | `2432.9 / 80.7` *(`Q4_K_M q8`)* · **`2346.7 / 84.8`** *(`ilp-fast+AquaPIC`)* | `Q6_K` 8-block `105×uvec4` zero-pad, 4-row pair-interleaved `matvec`, `kv=f16` zero-conv FA, `coopmat_128` `XBuf uvec4` |
| **`v0.8.2`** *(Pack 2)* | `3a8050b` | **`KVBits r=64`**: `1753.6 / 69.5` *(`pp512`)* · `1004.8 / 62.0` *(`pp2048`)* | Transposed `f16x2` `E/D`, Split-K + GQA + `uvec4` + `dp4a` + fused `Q8_1` (**`2.29×–4.46×` faster decode**) |
| **`v0.8.3`** *(XGrammar)* | `b805a41` | **`Qwen3-0.6B` JSON Schema**: **`82.68` vs `82.29 tok/s`** *(~100% free decode)* | XGrammar adaptive mask cache (`6.083 →` **`0.014 ms/tok`**), server `GrammarCache`, Vulkan GPU masked Top-K |
| **`v0.8.4`** *(NumericBridge)* | `6d9a1c4` | — *(diagnostic harness, `0` hot-path overhead)* | Per-layer cross-backend trace + auto-bisect (`acme-engine parity`, `tests/parity_bridge.rs`), pinpoints `Q8_G` `L0` noise on `Qwen3` |
| **`v0.9.0`** *(Speculative v2)* | `ec6d85a` | **`247.0 tok/s`** *(repeat `100%`)* · **`220.7 tok/s`** *(`bench`)* · **`40.8 tok/s`** *(`F16+Q4_K_M`)* | Vulkan 1-submit Batched Verify (`VkVerifyBuffers`), Prompt Lookup N-gram (`--draft-ngram`, 0 draft model), RDNA3 `flash_attn_prefill_coopmat` fix |
| **`v0.9.1`** *(EAGLE-3 sidecar)* | `a02691b` | **`F16` + SpecForge**: **`35.8 tok/s`** *(`+30%` vs `27.5`)* · **`Q4_K_M`**: `61.3%` accept (`K=8`) | **`LlamaForCausalLMEagle3`** sidecar (`MMEG` v1), HF converter (`convert_hf_eagle3.py`), Colab GPU trainer (`train_eagle3.py`), 3-layer Vulkan feature tap (`0` shader edits) |
| **`v0.9.2`** *(EAGLE-3 GPU Draft)* | `7ab805e` | **`Q4_K_M`**: **`103.4 tok/s`** *(`+26.6%` vs `81.7`)* · **`F16`**: **`77.4 tok/s`** *(`2.94×` vs `26.3`)* | `VkEagleDraft` 1-layer GPU Vulkan (`0` `.spv` edits, `Q8_0` default, `Q4_0` via `MM_EAGLE3_GPU_QUANT=q4`), GPU Verify Batch Argmax (`B × 8 B`), Auto-Bypass `K=0` (draft `10.3 → 1.63 ms/tok`, **`6.3×`**) |
| **`v0.9.3`** *(Small-Batch `dp4a`)* | `b2e8eac` | **`bench ngram`**: **`320.7 tok/s`** *(`4.05×`)* · **`E3 Q4_K_M`**: **`131.1 tok/s`** *(`1.53×`)* | 4 shaders `mmq_small_{q4_k,q6_k,q4_0,q8_0}_dp4a` (`B_TILE=9`, `0` shared mem, `0` spill), **`56` SPIR-V shaders**, verify `~25 → ~15.5 ms`, 5-tok prefill `47.9 → 18.2 ms` |
| **`v0.10.0`** *(Native CUDA `sm_75+`)* | `ac96d85` | `kv=q8 pp512`: `721.0 / 50.8` · `KVBits pp2048`: **`893.0 / 58.3`** | Zero-dep `gpu-cuda = []`, `6` `.cu` (`54` kernels): **Split-K Flash-Decoding**, **WMMA MMQ**, **`KVBits` `dp4a`**, **CUDA Graphs**, [Colab 1-click](../notebooks/acme_engine_cuda_colab.ipynb) |
| **`v0.10.1`** *(CUDA 4-Point Pack)* | `d2d1ce1` | **`kv=f16`**: `3166.5 / 227.7` · **`kv=q8`**: `3171.2 / 225.1` · **`ngram`**: **`244.4`** | `32/32`-lane `dp4a`, 4-warp GQA Split-K + tiled GQA FA2, `BK=64` WMMA, last-token `lm_head` (**`+3.60×` decode, `+6.36×` `pp2048`**) |
| **`v0.10.2`** *(CUDA Opt Pack)* | `7cb0712` | **`kv=f16`**: **`8841.6 / 222.5`** · **`ngram`**: **`396.7`** *(+40.5% vs `llama.cpp`)* · **`KVBits pp2048`**: **`1607.3 / 121.1`** | Decode fusion (`attn_out` residual + `Q8_1` in Split-K-16), `Auto` pre-warmed `cuBLASLt`, vectorized `dequant_f16`, greedy GPU `batch_argmax` |
| **`v0.10.3`** *(WMMA FA2 + SWAR)* | `2e1b207` | **`kv=f16`**: **`12,138.5 / 235.7`** · **`kv=q8`**: **`11,737.5 / 235.5`** · **`ngram K=8`**: **`438.9`** | **Beats `llama.cpp` on 4/6 metrics** (`pp512 q8/f16`, `tg128 q8`, `ngram 1.94×`); `pp2048`: `6,376.0 / 203.7` (`+89%`), `KVBits`: `1,655.2 / 123.2` |
| **`v0.10.4`** *(Reg-WMMA + Unroll-4)* | `76d72a0` | **`kv=f16`**: **`9,220.7 / 260.7`** · **`kv=q8`**: **`8,944.2 / 259.1`** · **`ngram K=8`**: **`463.7`** | `6/6` `cuda_parity` PASS; decode `+10.6–11.8%` (`pp2048`: `6,658.8 / 227.8`, `KVBits`: `1,691.6 / 129.3`); identified `double log/exp` RoPE bottleneck |
| **`v0.10.5`** *(RoPE table + FP16 Prefill + `Q6_K r4`)* | `0c41bd0` | **`kv=f16`**: **`12,613.8 / 264.3`** · **`kv=q8`**: **`11,886.1 / 266.0`** · **`ngram K=8`**: **`460.9`** | **`58` CUDA kernels**, **`6/6` `cuda_parity` PASS (`2.27s`)**; **beats `llama.cpp` on 5/6 fair-depth metrics** (`pp512 q8 +17.4%`, `pp512 f16 +17.3%`, `tg128 d=512 +3.8%`, `tg128 d=2048 +5.7%`, `ngram 1.80×`); `pp2048`: **`8,019.2 / 232.8`** (`+20.4%`), `KVBits`: **`1,757.8 / 130.8`** |
| **`v0.10.6`** *(Bank-Free FA2 + Fused QKV/GateUp)* | `cfd24b0` | **`kv=f16`**: **`14,537.7 / 272.1`** · **`kv=q8`**: **`13,734.5 / 270.7`** · **`pp2048`**: **`9,432.6 / 242.6`** | Huge throughput jump, but T4 run caught **2 bugs** (`sWork` cross-warp SMEM race dropping N-gram accept `100% → 63.9%`, and `CudaCublasLt` layout-cache `SIGSEGV` in `cuda_parity`) — fixed in **`v0.10.7`** |
| **`v0.10.7`** *(Hotfix FA2 union + cuBLASLt)* | `b0c94c5` | **`kv=q8`**: **`12,951.6 / 263.0`** · **`pp2048`**: **`8,502.9 / 229.6`** · **`ngram K=8`**: **`425.5`** | **`60` CUDA kernels**, **`6/6` `cuda_parity` PASS (`2.33s`)**: per-warp `sWork[4]` union + warp-uniform `all_causal` (`__all_sync`), safe per-call `cuBLASLt` layout lifecycle + `cuCtxSetCurrent` in `CudaGraphExec::drop` — **`kv=q8 pp512 +28.8%`**, **`tg128 d=512 +4.9%`**, **`tg128 d=2048 +5.4%`**, **`pp2048 96.1%` (`+6.0%` vs `v0.10.5`)**, N-gram accept restored to `96.0%/90.8%` |
| **`v0.10.8`** *(LPT FA2 + FP16 intermediates)* | `1ea90bd` | **`kv=q8`**: **`14,686.0 / 265.3`** · **`kv=f16`**: **`14,596.5 / 265.0`** · **`pp2048`**: **`8,563.5 / 229.8`** · **`ngram K=8`**: **`444.9`** | **`63` CUDA kernels**, **`6/6` `cuda_parity` PASS (`2.40s`)**, **5/6 fair-depth wins**: `F2FP`, LPT causal, FP16 `QKV`/`Gate+Up` + Direct-F16 FA2 `Q`/`O` drove **`pp512 q8 +46.2%`**, **`pp512 f16 +29.3%`**, **`KVBits 1,757.0 / 131.0`**; `pp2048` at `95.8%` (suspected reg spill from `__launch_bounds__(128, 3)` + 2×4 `sKV`) |
| **`v0.10.9`** *(Zero-spill FA2)* | `8aa2a7c` | `kv=q8`: `14,175.5 / 257.0` · `kv=f16`: `13,826.7 / 254.1` · `pp2048`: `8,244.7 / 222.6` · `ngram K=8`: `431.4` | **`63` CUDA kernels**, **`6/6` `cuda_parity` PASS (`2.49s`)**, **5/6 fair-depth wins** (`pp512 q8 +43.2%`, `pp512 f16 +30.8%`, `tg128 d=2048 +5.7%`, `pp2048 95.8%`); **`ptxas -v` exposed `512 B` local-memory stack frame (`fragQ[8]+accO[8]`)** from `__noinline__` + runtime `n_d_tiles` → target for `v0.10.10` |
| **`v0.10.10`** *(Zero-stack-frame FA2)* | `ea538a6` | **`kv=q8`**: **`18,458.4 / 259.2`** · **`kv=f16`**: **`18,227.0 / 259.4`** · **`pp2048`**: **`16,162.7 / 225.0`** · **`ngram K=8`**: **`415.0`** | **`63` CUDA kernels**, **`6/6` `cuda_parity` PASS (`2.37s`)**, **`0 B stack frame / 0 B spill`** (`ptxas -v`), halved `acme_flash_attn_prefill` SMEM `34,304 → 17,920 B`, **6/6 fair-depth sweep** (`pp512 q8 +84.2%`, `pp512 f16 +63.8%`, `pp2048 +84.5%` / **`+96.0%` vs `v0.10.9`**, `tg128 +2.5%–4.4%`, `ngram 1.64×`) |
| **`v0.11.0`** *(Production Hardening)* | `db280f9` | — *(serving hardening & observability)* | **Bounded HTTP worker pool** (`--max-connections`, `--http-workers`, `--write-timeout-ms`, `503` + `Retry-After`), `Transfer-Encoding` (`501`) / smuggling (`400`) guards, lock-free **`acme_*`** Prometheus histograms (`ttft_ms`, `tpot_ms`, `queue_wait_ms`), `tests/server_hardening.rs`, CI `--release` tests, refined *Zero Proc-Macro, Minimal-Dependency* positioning |
| **`v0.11.1`** *(Patch: RFC 7230 HTTP + CI)* | `5565845` | — *(serving patch & green CI)* | Single-syscall coalesced `HttpResponse::write_to` + `finish_error_response` (`Shutdown::Write` + `64 KiB`/`50 ms` drain preventing Linux `TCP RST` on early errors, `c678457`), Linux CI `aarch64-unknown-linux-gnu` target install (`660be15`) — Linux (`Run release tests`) & Windows CI 100% green (`52958825292`) |
| **`v0.11.2`** *(Reproducible & Concurrent Bench)* | `93c68e9` | **`kv=q8`**: **`19,299.6 / 264.7`** · **`kv=f16`**: **`18,260.5 / 266.6`** · **`pp2048`**: **`16,372.5 / 229.9`** · **`ngram K=8`**: **`448.6`** | **7/7 fair-depth sweep on Colab T4** (`kv=f16 -d 512`: `266.6` vs `266.4`, **`KVBits 1,775.1 / 131.7`**, 5-run `Qwen3-0.6B`: **`18,241.8 ± 758.1 / 266.5 ± 2.7`**); exposed `49×` `Qwen3-4B` prefill bottleneck (`40.3 / 47.2` vs `1,983.5 / 54.98`) |
| **`v0.11.3`** *(4B+ CUDA Prefill & `Q6_K r4`)* | `33ecda1` | **`Qwen3-4B`**: **`2,636.7 ± 29.9 / 47.1 ± 0.5`** *(`kv=q8`, 3 runs)* | **Strided `cuBLASLt` `ld_d`**, **dynamic `w_f16_scratch` (`32..=128 MiB`, `4B = 95 MiB`)**, generalized **`Q6_K r4`** — **`Qwen3-4B` prefill `65.4×` (`40.3 → 2,636.7`, `+28.7%` vs `llama.cpp` `2,048.15`)**, `TTFT 12,765 → 194.5 ms` |
| **`v0.11.4`** *(Vectorized `uint4` 2-row `Q4_K`)* | `34b3866` | **`Qwen3-4B`**: **`2,412.6 / 60.0`** · **`0.6B` peak**: **`280.6`** | **`8`-lane `uint4` (`LDG.E.128`) + `2`-row/warp `Q4_K`** — **full `Qwen3-4B` sweep** (`+24.4%` pp, **`+22.8%` `-d 512` / `+14.9%` `-d 0` tg** vs `llama.cpp`, `+27.4%` vs `v0.11.3`), **`0.6B` `tpot p50 = 3.53 ms`**, `6/6` `cuda_parity` (`2.32s`) |
| **`v0.12.0`** *(Shared-Weight CUDA + Batched Decode)* | `863a6e2` | **`kv=f16`**: **`20,061.4 / 292.7`** · **`serve c=8`**: **`306.5`** | **`Arc<CudaShared>` + `clone_slot` + GPU batched decode `B=2..16`** — **`8/8` `cuda_parity` (`5.22s`)**, **`pp512 q8 +102.0%` (`2.02×`)**, **`f16 >20k / 292.7`**, **beats `llama.cpp` at both `-d 0` & `-d 512`**, **`serve c=8 +24.4%`** vs `v0.11.4` |
| **`v0.12.1`** *(GPU Batched Argmax + `uint4` `mmq_small`)* | `76520ff` | **`ngram K=8`**: **`467.6`** · **`serve c=8`**: **`426.0`** | **GPU batched Argmax `B×4 B`**, **`float4` `acme_batch_argmax`**, **`uint4` `mmq_small_q4_k`**, **SWAR `mmq_small_q6_k`** — **`8/8` `cuda_parity` (`6.51s`, incl. `Q4_K_M` 4-slot)**, **`serve c=1/4/8: 282.5 / 349.9 / 426.0`** (**`+72.9%` vs `v0.11.4`**), **`ngram K=8 +4.8%` (`1.83×`)** |
| **`v0.12.2`** *(Batched Attention/RoPE/KV + Fused `mmq_small`)* | `53751de` | **`kv=f16 pp512`**: **`20,228.0`** · **`MMQ tg`**: **`292.9`** · **`ngram K=8`**: **`474.3`** · **`serve c=8`**: **`508.7`** | **`67/67` CUDA kernels**: `AcmeSlotKvDesc` (`48 B`, 1 upload/step), **batched QK-norm/RoPE/KV-append**, **batched Split-K Flash-Decoding**, **fused `mmq_small_q4_k_multi_dp4a`** — launches `B=4/8`: **`620/956 → 284`**, **broke `500 tok/s` (`serve c=1/4/8: 286.8 / 409.7 / 508.7`, `+106.5%` / `2.06×` vs `v0.11.4`)**, `ngram K=8` record **`474.3` (`1.85×`)** |
| **`v0.12.3`** *(Thread-Local Capture + Batched CUDA Graphs + 2-Row/Warp `mmq_small`)* | `1654148` | **`kv=q8 pp512`**: **`20,117.8`** · **`kv=f16 tg`**: **`293.7`** · **`ngram K=8`**: **`583.0`** · **`serve c=8`**: **`679.7`** *(`--parallel 8`)* | **`8/8` `cuda_parity` (`6.51s`)**, `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`, **Batched CUDA Graphs `B=2..9`** (**`284 launches → 1 cuGraphLaunch`**), **`2 rows/warp` `mmq_small`** — **`serve --parallel 8 c=1/4/8: 287.6 / 560.6 / 679.7` (`10.62 req/s`, `2.76×` vs `v0.11.4`)**, **`ngram K=8 +22.9%` (`583.0`, `2.26×`)**, **`pp2048 16,945.4 / 254.3`** |
| **`v0.12.4`** *(Graph Pre-Warm + Chunk 512 + `Q6_K r4` + CI ABI Gate)* | `b7623ed` | **`kv=f16 pp512`**: **`20,326.4`** · **`MMQ tg`**: **`294.8`** · **`ngram K=8`**: **`588.1`** · **`serve c=8`**: **`809.0`** *(`--parallel 8`)* | **`8/8` `cuda_parity` (`6.08s`)**, **Pre-warm Batched CUDA Graphs `B=2..=parallel`** (`ready in 1.51s`), **`DEFAULT_PREFILL_CHUNK=512`**, **`4 rows/warp` `Q6_K r4`**, CI `scripts/check_cuda_abi.py` — **broke `800 tok/s` (`serve c=1/4/8: 278.5 / 605.8 / 809.0`, `12.64 req/s`, `3.28×` vs `v0.11.4`, `TTFT p99 -62.4%`)**, **`5-run`: `287.2 ± 0.9`** |
| **`v0.12.5`** *(Security Hardening + CI Shader/Lavapipe)* | `0c2bb1d` | — *(hardening & reproducibility)* | GGUF metadata ceilings (`MAX_MODEL_*`), Slowloris total-deadline `408`, `slot_ctx` auto-clamp, CI `.comp → .spv` + `spirv-val` + Mesa Lavapipe, `benchmarks/` |
| **`v0.12.6`** *(Non-blocking Speculative Streaming)* | `932c5d9` | — *(serving scheduler & reliability)* | Per-round `start_session` + `step_round` across all 3 speculative modes (`--draft-model`, `--draft-ngram`, `--eagle3`), incremental streaming, early cancellation & multi-slot interleaving + Vulkan `STORE_TILE` (`7f630ca`) & `ThreadPool` panic propagation (`948d5a2`) |
| **`v0.13.0`** *(Production Serving Ops Pack)* | `f6ef851` | — *(HTTP/SSE ops & soak)* | **HTTP/1.1 Keep-Alive** (`--keep-alive-timeout-ms`, `--keep-alive-max-requests`), **per-request inference timeout** (`--request-timeout-ms` → `504`), **structured NDJSON logs** (`--log-json`), 2 new `acme_*` metrics & [`tools/soak_serve.py`](../tools/soak_serve.py) soak harness |
| **`v0.14.0`** *(SentencePiece / Unigram + Pure NDJSON)* | `d9861df` | — *(tokenizer & logging)* | **SentencePiece BPE (`llama`/`spm`) & Unigram Viterbi (`t5`/`unigram`)** (`0` new crates, `<0xHH>` byte-fallback, XGrammar `VocabTrie`, `<end_of_turn>`) + pure NDJSON `slot_ctx_clamped` warning |
| **`v0.15.0`** *(Chat Templates + Modular Core)* | `7d7440a` | **`Mistral-7B`**: **`1,409.0 / 40.9`** · soak **`0%` err / `+0.11%` RSS** | **`llama2` / `mistral` / `gemma` chat templates + `--template auto` GGUF detection** + modular `src/gpu_cuda/session/` & `src/cli/` — **`8/8` `cuda_parity` (`6.40s`)**, **`1,204/1,204` pure NDJSON**, first real 7.1B SentencePiece GGUF on T4 |
| **`v0.16.0`** *(PagedAttention)* | `bc77787` | — *(serving KV pool & prefix sharing)* | **PagedAttention (`KV_BLOCK_SIZE = 16`)**: shared `CpuPagedKvPool` / `CudaKvPool`, **4 new CUDA paged kernels (`71/71`)**, 128-bit chained prefix hashing, cross-slot sharing, LRU eviction, invisible preemption, `--kv-paged` / `--no-kv-paged` (default on), 4 `acme_kv_*` Prometheus metrics |
| **`v0.16.1`** *(Patch: CUDA `ops.cu` + Colab)* | `62596db` | — *(hotfix Release CUDA build + T4 suite)* | Hotfix `cuda/ops.cu` (`pos → kv_pos` lines `541, 560`), `OPS_KV_POS_CHECK`, Colab Section 12; T4 `ptxas -v`: **`0 B` stack frame / `0 B` spill** across all 4 paged kernels, `parity` `3/3` PASS |
| **`v0.16.2`** *(Patch: Paged CUDA prefill & `batch=1`)* | `91bff33` | — *(PagedAttention CUDA parity fix)* | Fix `acme_flash_attn_prefill_paged` generic fallback (`t_base = blockIdx.y * blockDim.y`), upload `paged_slot_desc_dev` in `run_forward_internal` for non-graph `batch == 1`, add `PAGED_PREFILL_TBASE_CHECK` & 1-tok paged prefill parity checks |
| **`v0.16.3`** *(Patch: Paged WMMA FA2 deadlock fix)* | `fafc6e4` | **`paged c=8`**: **`562.3`** vs `799.4` *(`OFF`)* · **`73/74` hits** | **`10/10` `cuda_parity` (`12.28s`)**, **Cell 12 PASS**: eliminated odd-batch `__shfl_sync` warp deadlock + `sS`/`sP` union race; `1,548`-tok dynamic context, `exact_match` 8-block CUDA preemption |
| **`v0.16.4`** *(Perf: Paged CUDA speed pack)* | current | — *(pending Colab T4 re-bench)* | **`74/74` CUDA kernels**: fused `QKV`/`Direct-F16` paged prefill (`packed_paged`, `packed_f16_paged`, `prefill_paged_f16`), **`Auto` `cuBLASLt` `batch >= 10`** (pre-warmed `m=16`), and **2-head GQA `p`/`p+4` unrolled paged Split-K** with intra-block `block_table` reuse |

### Native CUDA Benchmark Progression vs. `llama.cpp`

Model: `Qwen3-0.6B-Q4_K_M.gguf` on **Google Colab NVIDIA Tesla T4** (units: `tok/s`, `pp / tg`).

| Version | `kv=q8 pp512/tg128` | `kv=f16 pp512/tg128` | `kv=q8 pp2048/tg128` | `ngram K=4 / K=8` | `KVBits r=64 pp2048` | `cuda_parity` |
|---|---:|---:|---:|---:|---:|---:|
| **`v0.10.0`** (`ac96d85`) | `721.0 / 50.8` | `1,271.6 / 63.3` | `340.4 / 27.0` | `44.9` / — | `893.0 / 58.3` | `5/5` (`1.56s`) |
| **`v0.10.1`** (`d2d1ce1`) | `3,149.7 / 225.1` *(No-Graphs)* | `3,166.5 / 227.7` | `2,058.8 / 171.8` | `244.4` / — | — | `5/5` (`1.65s`) |
| **`v0.10.2`** (`7cb0712`) | `8,805.9 / 219.7` *(No-Graphs)* | `8,841.6 / 222.5` | `3,370.9 / 186.1` | `396.7` / — | `1,607.3 / 121.1` | `5/5` (`1.51s`) |
| **`v0.10.3`** (`2e1b207`) | **`11,737.5 / 234.4`** *(`cuBLASLt`)* | **`12,138.5 / 235.7`** | `6,376.0 / 203.7` | `391.8` / `438.9` | `1,655.2 / 123.2` | `5/6` |
| **`v0.10.4`** (`76d72a0`) | `8,944.2 / 258.5` *(No-Graphs)* · `8,942.7 /` **`259.1`** *(`cuBLASLt`)* | `9,220.7 /` **`260.7`** | `6,658.8 / 227.8` | `409.3` / **`463.7`** | `1,691.6 / 129.3` | **`6/6` (`2.45s`)** |
| **`v0.10.5`** (`0c41bd0`) | **`11,886.1 / 266.0`** *(No-Graphs)* · `10,789.6 / 263.2` *(`cuBLASLt`)* | **`12,613.8 / 264.3`** | **`8,019.2 / 232.8`** | `403.2` / **`460.9`** | **`1,757.8 / 130.8`** | **`6/6` (`2.27s`)** |
| **`v0.10.7`** (`b0c94c5`) | `12,951.6 / 261.6` *(Auto)* · `12,785.6 / 263.0` *(`cuBLASLt`)* | `9,931.6 / 253.2` *(Colab throttle, `load=713ms`)* | `8,502.9 / 229.6` | `370.4` / `425.5` | `1,715.4 / 128.0` | **`6/6` (`2.33s`)** |
| **`v0.10.8`** (`1ea90bd`) | **`14,686.0 / 263.7`** *(No-Graphs)* · `14,676.0 /` **`265.3`** *(`cuBLASLt`)* | **`14,596.5 / 265.0`** | **`8,563.5 / 229.8`** | `390.7` / **`444.9`** | **`1,757.0 / 131.0`** | **`6/6` (`2.40s`)** |
| **`v0.10.9`** (`8aa2a7c`) | `14,175.5 / 217.6` *(Auto)* · `14,130.9 /` **`257.0`** *(`cuBLASLt`)* | **`13,826.7 / 254.1`** | **`8,244.7 / 222.6`** | `382.3` / **`431.4`** | `1,739.0 / 129.0` | **`6/6` (`2.49s`)** |
| **`v0.10.10`** (`ea538a6`) | **`18,458.4 / 259.2`** *(`cuBLASLt`)* · `17,743.1 / 259.9` *(No-Graphs)* | **`18,227.0 / 259.4`** | **`16,162.7 / 225.0`** | `379.0` / **`415.0`** | **`1,753.2 / 128.6`** | **`6/6` (`2.37s`)** |
| **`v0.11.2`** (`93c68e9`) | **`19,299.6`** *(Auto)* · **`18,487.8 / 264.7`** *(No-Graphs)* · **`18,381.8 / 264.2`** *(`cuBLASLt`)* | **`18,260.5 / 266.6`** | **`16,372.5 / 229.9`** | `385.3` / **`448.6`** | **`1,775.1 / 131.7`** | **`6/6` (`3.06s`)** |
| **`v0.12.0`** (`863a6e2`) | **`19,644.4 / 291.9`** *(No-Graphs)* · **`19,583.4 / 291.3`** *(`cuBLASLt`)* · `3,247.6 /` **`292.3`** *(MMQ)* | **`20,061.4 / 292.7`** | **`16,830.8 / 252.2`** | **`396.9`** / **`446.3`** | **`1,753.3 / 135.7`** | **`8/8` (`5.22s`)** |
| **`v0.12.1`** (`76520ff`) | **`19,869.0 / 277.2`** *(Auto)* · `19,344.8 /` **`288.9`** *(No-Graphs)* · `19,497.5 / 288.2` *(`cuBLASLt`)* | **`19,320.3 / 292.0`** | **`16,431.3 / 252.3`** | **`435.3`** / **`467.6`** | — | **`8/8` (`6.51s`)** |
| **`v0.12.2`** (`53751de`) | **`19,639.9 / 288.6`** *(`cuBLASLt`)* · `19,573.4 / 286.6` *(No-Graphs)* · `3,432.4 /` **`292.9`** *(MMQ)* | **`20,228.0 / 291.3`** | **`16,705.2 / 251.1`** | **`446.3`** / **`474.3`** | — | `6/8` *(`CAPTURE_MODE_GLOBAL` race)* |
| **`v0.12.3`** (`1654148`) | **`20,117.8 / 274.6`** *(Auto)* · `19,694.5 / 291.4` *(`cuBLASLt`)* · `19,576.2 /` **`291.7`** *(No-Graphs)* | **`19,760.5 / 293.7`** | **`16,945.4 / 254.3`** | **`525.9`** / **`583.0`** | — | **`8/8` (`6.51s`)** |
| **`v0.12.4`** (`b7623ed`) | **`19,645.8 / 292.6`** *(Auto)* · `19,688.4 / 291.5` *(`cuBLASLt`)* · `3,754.0 /` **`294.8`** *(MMQ)* | **`20,326.4 / 293.6`** | **`16,647.8 / 253.5`** | **`530.4`** / **`588.1`** | — | **`8/8` (`6.08s`)** |
| **`llama.cpp` CUDA** *(`v0.12.4` session)* | `10,158.6 / 284.2` *(`-d 0`)* · **`256.6`** *(`-d 512`)* | `11,454.9 / 285.9` *(`-d 0`)* · **`272.8`** *(`-d 512`)* | `9,027.7 / 280.4` *(`-d 0`)* · **`222.8`** *(`-d 2048`)* | — | — | — |

> Measurement note: `llama-bench` measures `tg128` at an empty KV cache (`-d 0`), whereas `acme-engine bench` decodes `tg128` at full prompt KV depth (`pos=512..639` for `pp512`, `pos=2048..2175` for `pp2048`). Sessions on shared Colab GPUs also exhibit minor run-to-run clock variance (`llama.cpp` `kv=q8_0 pp512/tg128`: `8,990.3/247.8` in `v0.10.0`, `9,762.3/281.4` in `v0.10.1`, `10,164.9/282.4` in `v0.10.2`, `9,268.7/226.1` in `v0.10.3`, `10,274.7/285.4` in `v0.10.4`; `v0.10.5` session: `10,123.8 / 256.3` `-d 512`, `kv=f16` `10,751.3`, `pp2048` `8,945.3 / 220.2` `-d 2048`; `v0.10.7` session: `10,056.9 / 250.8` `-d 512`, `kv=f16` `11,217.4 / 269.2` `-d 512`, `pp2048` `8,847.9 / 217.8` `-d 2048`; `v0.10.8` session: `10,041.8 / 254.2` `-d 512`, `kv=f16` `11,286.3 / 271.9` `-d 512`, `pp2048` `8,934.9 / 221.3` `-d 2048`; `v0.10.9` session: `9,898.0 / 249.5` `-d 512`, `kv=f16` `10,573.3 / 264.0` `-d 512`, `pp2048` `8,608.1 / 210.6` `-d 2048`; `v0.10.10` session: `10,020.9 / 252.8` `-d 512`, `kv=f16` `11,130.0 / 267.6` `-d 512`, `pp2048` `8,759.9 / 215.6` `-d 2048`). In **`v0.11.2`**, ACME Engine **set new all-time records across the board and achieved a complete 7/7 fair-depth sweep** — including its **first-ever `kv=f16 -d 512` decode win (`266.6` vs `266.4`, `+0.1%`, `tpot p99 = 3.93 ms`)**, **`pp512 q8` `19,299.6` (`+96.0%` / `1.96×`)**, **`pp2048` `16,372.5` (`+83.1%` / `1.83×`)**, **`ngram K=8` `448.6` (`1.76×`)**, and **`KVBits r=64` `1,775.1 / 131.7`**.

---

## Detailed Release Notes

### `v0.0.0` (`v0`) — Minimal Pure-Rust Foundation
- **Spec:** [`B-v0-spec.md`](specs/B-v0-spec.md)
- **Technologies / techniques applied:**
  - Zero-copy [GGUF v2/v3](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) reader via [`memmap2`](https://docs.rs/memmap2/0.9.5/memmap2/).
  - Decoder-only Transformer blocks: [RMSNorm (`arXiv:1910.07467`)](https://arxiv.org/abs/1910.07467), [RoPE (`arXiv:2104.09864`)](https://arxiv.org/abs/2104.09864), [SwiGLU (`arXiv:2002.05202`)](https://arxiv.org/abs/2002.05202), [GQA (`arXiv:2305.13245`)](https://arxiv.org/abs/2305.13245).
  - GPT-2 byte-level BPE ([Radford et al., 2019](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)) and deterministic [ChaCha20 (RFC 8439)](https://datatracker.ietf.org/doc/html/rfc8439) RNG.
  - **0 proc-macro crates**, hand-written `AppError`, CLI parser, and zero-heap-alloc decode hot path (static `Scratch`).
- **Problem solved:** Establish a fully self-contained Rust inference engine that builds/checks even without a C/MSVC linker and runs `F32`/`F16` checkpoints as an exact numerical baseline.
- **Result:** `Qwen3-0.6B F16` (1T `scalar`, 16/16): **`1.5 / 1.4 tok/s`**, `1,200 MB` RSS — a clean numerical oracle for all later versions.

---

### `v0.1.0` (`v1`) — Multithreaded CPU, SIMD & `Q8_0`/`Q4_0`
- **Spec:** [`B-v1-spec.md`](specs/B-v1-spec.md)
- **Technologies / techniques applied:**
  - 32-element block quantization [`Q8_0` / `Q4_0`](https://github.com/ggml-org/ggml/blob/master/ggml/src/ggml-quants.c) with dynamic `Q8_0` activations.
  - Runtime SIMD dispatch: [Intel AVX2 + FMA + F16C](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html) and [ARM NEON / `sdot` (`dotprod`)](https://developer.arm.com/architectures/instruction-sets/intrinsics/).
  - Hand-rolled fixed `ThreadPool` (`spin-then-park` avoiding OS mutex overhead) + `mmap` prefetch (`PrefetchVirtualMemory` / `posix_fadvise`).
- **Problem solved:** Overcome `v0`'s slow `1.4 tok/s` single-threaded scalar speed and high RAM footprint.
- **Result:**

| Model / Config (8T `avx2`) | Prefill (`tok/s`) | Decode (`tok/s`) | RSS / Notes |
|---|---:|---:|---|
| `Qwen3-0.6B F16` | `31.3` | `25.1` | `~20×` vs `v0` |
| `Qwen3-0.6B Q8_0` | `40.8` | `30.8` | — |
| **`Qwen3-0.6B Q4_0`** | **`45.6`** | **`33.3`** | `730 MB` RSS |
| **`MiniMind-3 Q4_0`** (`64M`) | **`370.2`** | **`268.8`** | `63 MB` RSS |

---

### `v0.2.0` (`v2`) — `Q4_K_M`/`Q6_K`, AVX-512, CPU Flash-Attention & `KV shift`
- **Spec:** [`B-v2-spec.md`](specs/B-v2-spec.md)
- **Technologies / techniques applied:**
  - K-quants [`Q4_K` / `Q4_K_M` / `Q6_K`](https://github.com/ggml-org/llama.cpp/pull/1684) (`QK_K = 256`, super-block scales/mins).
  - [Intel AVX-512 F/BW/VL + VNNI](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html) for `i8×u8` dot products.
  - [FlashAttention-2 (`arXiv:2307.08691`)](https://arxiv.org/abs/2307.08691) online-softmax tiling (`Bk = 64`) on CPU (never allocates `T×T` matrix).
  - [StreamingLLM Attention Sinks (`arXiv:2309.17453`)](https://arxiv.org/abs/2309.17453) for `--kv-mode shift` + `KV f16`/`q8` with in-place RoPE re-rotation.
- **Problem solved:** Higher compression with better quality than `Q4_0`, batched GEMM prefill, long conversations beyond `ctx` without `ContextOverflow` crashes, and smaller KV RAM.
- **Result:**

| Model / Config (8T `avx512`) | Prefill (`tok/s`) | Decode (`tok/s`) | RSS / Notes |
|---|---:|---:|---|
| **`Qwen3-0.6B Q4_K_M + KV q8`** | **`167.4`** | **`26.4`** | `3.67×` `v1` prefill, **`474 MB`** RSS |
| **`MiniMind-3 Q4_K_M + KV q8`** | **`1253.2`** | **`301.7`** | `54 MB` RSS |
| Quantization quality | — | — | `Q8_0` ΔPPL `0.44%–1.13%`; `Q4_K_M` Top-1 `76.64%–80.74%` |

---

### `v0.3.0` (`v3`) — Cross-Platform GPU Compute via `wgpu` (`WGSL`)
- **Spec:** [`B-v3-spec.md`](specs/B-v3-spec.md)
- **Technologies / techniques applied:**
  - [WebGPU / WGSL](https://www.w3.org/TR/webgpu/) via [`wgpu =24.0.5`](https://docs.rs/wgpu/24.0.5/wgpu/) (`Vulkan`/`DX12`/`Metal`, **0 `unsafe`** inside `src/gpu/`).
  - Hybrid (`prefill` GPU + `decode` CPU) and Full-GPU (`--gpu-offload all`) modes, chunked via `--gpu-prefill-chunk` to avoid Windows TDR (`WATCHDOG 141`).
  - GPU-side `argmax` to avoid transferring full logits back to CPU.
- **Problem solved:** Harness parallel iGPU/GPU compute (especially for long prompt prefill) without requiring a CUDA SDK.
- **Result:**

| Model / Mode (`wgpu`, Radeon 780M) | Prefill (`tok/s`) | Decode (`tok/s`) | vs CPU `v2` |
|---|---:|---:|---|
| `Qwen3-0.6B Q4_K_M + KV q8` (Hybrid) | **`460.4`** | `24.5` | `2.75×` prefill |
| **`Qwen3-0.6B Q4_K_M + KV q8` (Full-GPU)** | **`474.0`** | **`51.5`** | **`2.83×` prefill, `1.95×` decode** |
| **`MiniMind-3` (Full-GPU)** | **`2811.0`** | **`250.5`** | — |

---

### `v0.4.0` (`v4`) — OpenAI HTTP Server, Grammar, Speculative & Continuous Batching
- **Spec:** [`B-v4-spec.md`](specs/B-v4-spec.md)
- **Technologies / techniques applied:**
  - Pure-`std` JSON parser ([RFC 8259](https://datatracker.ietf.org/doc/html/rfc8259)) and HTTP/1.1 + SSE ([WHATWG SSE](https://html.spec.whatwg.org/multipage/server-sent-events.html)) (`0` `serde`, `0` `tokio`, `0` `unsafe`).
  - Pushdown Grammar / JSON Schema / [GBNF](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md) + `VocabTrie` (`0` heap alloc during mask computation) and Tool Calling.
  - Lossless [Speculative Decoding (`arXiv:2211.17192`)](https://arxiv.org/abs/2211.17192) (Leviathan et al., adaptive `K` + `KvCache::truncate`).
  - [Orca Continuous Batching (OSDI'22)](https://www.usenix.org/conference/osdi22/presentation/yu) and Prefix Caching for shared KV prefixes.
- **Problem solved:** Move from CLI experiments to an OpenAI-compatible serving engine supporting strict JSON schemas, draft-model acceleration, and multi-user concurrency.
- **Result:**

| Metric | Measurement | Comparison / Notes |
|---|---:|---|
| `VocabTrie compute_mask` (`Part A 78M` / `Qwen3-0.6B`) | `0.012` / `6.134 ms/tok` | `vocab=151,643` |
| 4-slot Continuous Batching | **`250.1 tok/s`** | **`1.49×`** vs 1 slot (`167.5 tok/s`) |
| Prefix Caching | `291.1 → 69.2 ms` TTFT | **`-76.2%`** |
| Speculative (`Qwen3 F16` + `Q4_K_M`) | `accept = 97.4%` | `1.06×` decode (higher with smaller drafts) |

---

### `v0.5.0` (`v5`) — Major CPU & `wgpu` Breakthrough (`Repacked4x4`, 1-Submit, `Q8_G`)
- **Spec:** [`B-v5-spec.md`](specs/B-v5-spec.md)
- **Technologies / techniques applied:**
  - CPU: compact offset-0 4-row `RepackedWeights` (`align(16)`) + fused `QKV`/`GateUp`, L2-blocked 16-token SIMD GEMM panels, SIMD `axpy_f16`/`f32`, dynamic `AtomicUsize` work-stealing `ThreadPool`.
  - KV Cache: sub-group quantization **`Q8_G`** (`G=32` for `head_dim=128/96`, `G=16` for `head_dim=80`) reducing K-outlier error.
  - GPU `wgpu`: single **`CommandEncoder` + single `ComputePass` + single `queue.submit`**, `argmax_topk.wgsl` readback capped at `1,024 B`, `vec4<f32>` tiled GEMM (`16 KB` LDS).
- **Problem solved:** Eliminate per-layer `queue.submit` overhead on GPU, eliminate strided weight reads & repeated dequantization on CPU, and dramatically boost `KV q8` accuracy.
- **Result:**

| Model / Backend | Prefill (`tok/s`) | Decode (`tok/s`) | Comparison / Notes |
|---|---:|---:|---|
| **`Qwen3-0.6B Q4_K_M` CPU 8T `kv=q8`** | `558.6` | **`63.5`** | **`+71.7%` vs `llama.cpp` (`36.98`)**; Top-1 `66.09% →` **`77.78%`** |
| **`Qwen3-0.6B Q4_K_M` CPU 8T `kv=f16`** | **`721.1`** | **`73.0`** | **`6.93× / 5.70×`** vs `v0.4.0` |
| `Qwen3-0.6B Q4_K_M` `wgpu` `kv=f16` / `q8` | `783.4` / `759.9` | `66.6` / `66.5` | `81–87%` of `llama.cpp` Vulkan decode |
| **`MiniMind-3`** CPU 8T / `wgpu` | **`4685.7`** / `3797.2` | **`544.8`** / `409.8` | — |

---

### `v0.6.0` (`v6`) — 512-bit VNNI, `Repacked8x8` & Split-K `wgpu`
- **Spec:** [`B-v6-spec.md`](specs/B-v6-spec.md)
- **Technologies / techniques applied:**
  - CPU: fused `rmsnorm_quantize_*` / `swiglu_quantize_*`, `gemv_4rows_{q6k,q8_0}_vnni512`, `dot_i8_i8_vnni512` (64 elems/iter), `--repack-width <4|8|auto>` (`Repacked8x8` `align(32)`), guarded `_mm_prefetch`.
  - GPU `wgpu`: `matvec_*_subgroup.wgsl` (`vec4<f32>`), Split-K Flash-Decoding (`flash_attn_decode_splitk.wgsl` with `subgroupShuffleXor` for `n_kv >= 128`), fused `qk_norm_rope.wgsl`, `8×4` `matmul_*.wgsl`.
- **Problem solved:** Cut intermediate memory round-trips between RMSNorm/SwiGLU and quantization, and improve long-context GPU Flash-Attention decode bandwidth.
- **Result:** Reduced GPU per-token dispatch count; exposed static GEMV straggler + `ucrtbase!roundf/expf` overhead on CPU (fixed completely in `v0.6.1`).

---

### `v0.6.1` (`v6.1`) — CPU Bottleneck Fix, GQA KV-Sharing & L1D `MT=8`
- **Spec:** [`B-v6-spec.md`](specs/B-v6-spec.md)
- **Technologies / techniques applied:**
  - Restored dynamic work-stealing GEMV with `grain` clamped to `[1, 16]` + GQA KV-sharing (`flash_kv_group_online`).
  - Replaced `ucrtbase!roundf/expf` in `quantize_block_q8_{k,0}`, `rmsnorm_scale_slice`, and `swiglu_slice` with register-only AVX-512/AVX2 SIMD (`f64→f32` degree-9 `exp(-g)`).
  - L1D-blocked `gemm_mtile4_*` (`MT=8`), `DEFAULT_PREFILL_BATCH=512`, parallelized `RepackedWeights` via `std::thread::scope`.
- **Problem solved:** Eliminated 8-thread `Condvar` stragglers, CRT math overhead, and slow model load times.
- **Result:**

| Model / Config | Prefill (`tok/s`) | Decode (`tok/s`) | Comparison / Notes |
|---|---:|---:|---|
| `Qwen3-0.6B Q4_K_M` CPU 8T `kv=f16` | **`522.5`** | **`70.4`** | `+135%` decode vs `v0.6.0`; load `555 → 194 ms` |
| **`Qwen3-0.6B Q4_K_M` CPU 8T `kv=q8`** | `408.1` | **`61.7`** | **`+83.4%` vs `llama.cpp` (`33.65`)** |
| **`Qwen3-0.6B Q4_K_M` `wgpu` `kv=q8`** | **`792.9`** | **`71.6`** | `92.5%` of `llama.cpp` decode |
| `MiniMind-3` `load_ms` | — | — | **`39.4 → 13.3 ms`** |

---

### `v0.7.0` (`v7`, `b5d3940`) — Native Vulkan 1.3 Compute Backend (`coopmat` + `dp4a`)
- **Spec:** [`B-v7-spec.md`](specs/B-v7-spec.md)
- **Technologies / techniques applied:**
  - [Vulkan 1.3](https://registry.khronos.org/vulkan/specs/1.3-extensions/html/vkspec.html) dynamically loaded via [`ash =0.38.0`](https://docs.rs/ash/0.38.0/ash/) (`loaded`, **0 C-SDK, 0 proc-macros**).
  - [`VK_KHR_cooperative_matrix`](https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_cooperative_matrix.html) (`16×16×16` `f16×f16 + f32 → f32`) for RDNA3 matrix-core prefill.
  - [`SPV_KHR_integer_dot_product`](https://github.khronos.org/SPIRV-Registry/extensions/KHR/SPV_KHR_integer_dot_product.html) / `GL_EXT_integer_dot_product` (`dotPacked4x8EXT`) + `Q8_1` activations for decode.
  - [`VK_KHR_synchronization2`](https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_synchronization2.html) (`vkQueueSubmit2`, `vkCmdPipelineBarrier2`), `64 B` Push Constants, `VkArenaAllocator` + `HOST_CACHED` staging.
- **Problem solved:** Break past `wgpu`/`WGSL` limits (`naga 24.0.0` lacks `f16`, `dot4I8Packed`, and `coopmat`), doubling GPU prefill throughput and cutting `wgpu` memory overhead.
- **Result:**

| Model / Config (Native Vulkan 1.3) | Prefill (`tok/s`) | Decode (`tok/s`) | Comparison / Notes |
|---|---:|---:|---|
| **`Qwen3-0.6B Q4_K_M kv=q8`** | **`1567.4`** | **`78.7`** | **`2.04×` `wgpu`**, `97.1%` of `llama.cpp` decode |
| **`Qwen3-0.6B Q4_K_M kv=f16`** | **`1577.9`** | **`75.7`** | **`2.01×` `wgpu`** |
| `Qwen3-0.6B Q8_0 kv=f16` | `1340.0` | `42.1` | `-391 MB` peak RSS vs `wgpu` |
| **`MiniMind-3 Q4_K_M kv=q8`** | **`6691.0`** | **`530.4`** | `5.8 ms` load |

---

### `v0.7.1` (`v7.1`, `620eb78`) — RDNA3 Tuning (`coopmat_128`, `uvec4`, Fused RoPE/KV)
- **Spec:** [`B-v7-spec.md`](specs/B-v7-spec.md)
- **Technologies / techniques applied:**
  - 5 `coopmat_128` shaders (`BM=128, BN=64`, `19.0 KB` `uint`-LDS, direct `coopMatStore`, `f16x2` activation flow), `DEFAULT_GPU_PREFILL_CHUNK = 512`.
  - `uvec4` (`16 B`)-aligned 8-block packing for `Q8_0` (`272 B / 256 elems`) and `Q4_0` (`144 B / 256 elems`).
  - GPU Token Embedding (`embed_tokens.comp`), Wave32 `16`-row/WG `dp4a` + `MUL_MAT_ADD`, fused `qk_norm_rope + kv_append`, GQA register Split-K Flash-Decoding emitting `Q8_1` directly.
- **Problem solved:** Close the remaining prefill gap vs `llama.cpp` caused by smaller `BM=64` tiles and separate `f32`/embed/barrier passes.
- **Result:**

| Model / Config (Native Vulkan 1.3) | Prefill (`tok/s`) | Decode (`tok/s`) | Comparison / Notes |
|---|---:|---:|---|
| **`Qwen3-0.6B Q4_K_M kv=q8`** | **`2428.2`** | **`76.3`** | **`+2.0%` prefill vs `llama.cpp`**, `1.55×` `v7.0`, `3.01×` `wgpu` |
| `Qwen3-0.6B Q4_K_M kv=f16` | `2214.1` | `66.6` | `1.40×` `v7.0` |
| `Qwen3-0.6B Q8_0 kv=f16` | `2036.0` | `42.1` | `1.52×` `v7.0`, `-454.7 MB` RSS |
| **`MiniMind-3 Q4_K_M kv=q8`** | **`9907.9`** | **`565.8`** | `1.48×` `v7.0`, `52 ms` first token |

---

### `v0.7.2` (`5931436`) — Two-Constraint True-Fisher ILP Quantization (Phase 1)
- **Spec:** [`B-ilp-quant-spec.md`](specs/B-ilp-quant-spec.md)
- **Technologies / techniques applied:**
  - Mixed-precision quantization via **True-Fisher** storage–latency Integer Linear Programming ([`arXiv:2612.31117`](https://arxiv.org/abs/2612.31117)), solved by [HiGHS / `scipy.optimize.milp`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html) (with pure-NumPy fallback).
  - Engine-specific structural constraints: preserve `QKV`/`Gate+Up` fusion, avoid double activation quantization, sum Fisher scores across tied embeddings, exclude `F16` by default on Vulkan.
  - Added `acme-engine profile-kernels`, `--plan <plan.json>` in `quantize`, and bit-accurate `quant_sim.py`.
- **Problem solved:** Replace hard-coded `Q4_K_M` heuristics with backend-specific measured storage/latency optimal assignments.
- **Result:** End-to-end 4-step pipeline verified on `MiniMind-3` and `Qwen3-0.6B` (`quant_sim.py` matches Rust within `<= 1e-5`), keeping **0 new Rust crates** and **0 proc-macros**.

---

### `v0.8.0` (`6d6a80b`) — ILP Phase 2 (`Q5_0`/`IQ4_NL`) + `AquaPIC` + Stage 2 Kernels + `KVBits` (`MMKV` v1)
- **Spec:** [`B-ilp-quant-spec.md §7–8`](specs/B-ilp-quant-spec.md), [`manual.md §6.11`](manual.md)
- **Technologies / techniques applied:**
  - **ILP Phase 2:** full **`Q5_0`** (`5.50 bpe`) and **`IQ4_NL`** (`4.50 bpe`, 16-centroid non-linear LUT) support across CPU/SIMD/`wgpu`/Vulkan, `acme-engine ppl`, `recalibrate_latency.py` (max error `11.4% → 0.2%`), `--target-tok-s`.
  - **Proposal 1 — [`AquaPIC` (`arXiv:2612.36316`)](https://arxiv.org/abs/2612.36316) / [GPTQ (`arXiv:2210.17323`)](https://arxiv.org/abs/2210.17323):** offline per-layer block-Cholesky error compensation (`compensate_aquapic.py`), `0` runtime cost.
  - **Proposal 2 — Stage 2 Kernel Opts:** CPU AVX-512 `gemm_mtile4_{q4k,q6k}_vnni512` (`<= 19` live ZMM, dequantized once across panels) + GQA-fused `cvt_f16_to_f32`; Vulkan `Q6_K` `14×uvec4 = 224 B`, `uvec2 q8_v2[]`, `coopmat_128` `BK=64` (`31.0 KB` LDS), Wave32 `qk_norm_rope`.
  - **Proposal 3 — [`KVBits` *"The 2KB Token"* (`arXiv:2612.40502`)](https://arxiv.org/abs/2612.40502):** binary sidecar `MMKV` v1 (SVD + KL self-distillation), runtime `kvbits.rs` (`0 unsafe`, `0` decode alloc) executing **Absorbed Latent Attention** directly on group-32 `int4` codes (CPU + Native Vulkan, 3 new shaders → `51` SPIR-V total).
- **Problem solved:** Fill the `4.5–6.5 bpe` Pareto gap, recover deep-quant quality at zero runtime cost, push `Q4_K_M` / `ilp-fast` past `llama.cpp`, and shrink long-context KV VRAM dramatically.
- **Result:**

| Model / Config | Prefill / Decode (`tok/s`) | PPL / KV VRAM | Comparison / Notes |
|---|---:|---:|---|
| **`Qwen3-0.6B ilp-fast + AquaPIC`** (`369.6 MB`, Vulkan `kv=q8`) | **`2358.0 / 82.6`** | PPL **`96.21`** | **`+3.5%` decode vs `llama.cpp`**, beats `Q4_K_M` (`97.38`) |
| `MiniMind-3 ilp-p2 + AquaPIC` | — | `719.24 → 714.06 →` **`670.16`** | `0` runtime cost |
| `Qwen3-0.6B Q4_K_M` Vulkan `kv=q8` (Stage 2) | **`2410.0 / 75.7`** | — | From `2381.4 / 72.4`; **`+0.7%` prefill vs `llama.cpp`** |
| `Qwen3-0.6B Q4_K_M` CPU 8T `kv=f16` (Stage 2) | **`691.6 / 75.4`** | — | `+32.4%` prefill / `+7.1%` decode vs `522.5 / 70.4` |
| `KVBits r=64 / r=128` (`Qwen3-0.6B`, `ctx=2304`) | `1573.7 / 30.3` (`pp512`) · `918.1 / 20.7` (`pp2048`) | **`4.4 MB` (`57.3×`)** / **`8.9 MB` (`28.3×`)** | 100-step CPU KL healing: `599,342 → 4,338` (`138×`↓) |

---

### `v0.8.1` *(Pack 1 — verified)* — Pushing `Q4_K_M` Past `llama.cpp`
- **Technologies / techniques applied:**
  - **1A — Zero-pad 8-block `uvec4` packing for `Q6_K` (`105 × uvec4 = 1,680 B / 8 blocks`, tail `1 + rem × 13`):** eliminates `14 B` padding per block (`-6.25%` VRAM on `Qwen3-0.6B` `133 MB` `lm_head`) across [`src/gpu_vk/buffer.rs`](../src/gpu_vk/buffer.rs), [`src/profile_kernels.rs`](../src/profile_kernels.rs), and all 5 `Q6_K` shaders.
  - **1B — `matvec_{q4_k,q6_k}_dp4a` 4-row/subgroup (`local_size = 32×4`) + branchless `scale/min` + pair-interleaved loads:** tested 8-row/subgroup (`32×2`) which reduced RDNA3 occupancy on medium matrices (`qkv_fused 72.5 → 86.1 µs`), so kept **4-row/subgroup** with branchless & pair-interleaved loads.
  - **1C — Fast `kv=f16` Flash-Attention + `split_count = div_ceil(128)`:** [`flash_attn_prefill_coopmat.comp`](../src/gpu_vk/shaders/flash_attn_prefill_coopmat.comp) uses `uint[16 * 68]` (`f16x2`) with zero-convert `kv=f16` copy; [`flash_attn_decode_splitk_part.comp`](../src/gpu_vk/shaders/flash_attn_decode_splitk_part.comp) hoists `kv_type` branching outside the `t` loop.
  - **1D — `matmul_{q4_k,q6_k}_coopmat_128` 128-bit `uvec4` `XBuf` loads:** cuts A-matrix load instructions by `4×` (kept `smem_c[4 * 256]` after RDNA3 driver miscompiled looped `coopMatStore`).
- **Problem solved:** Remove `6.25%` wasted `Q6_K` bandwidth, hide DRAM latency in `matvec`, eliminate unnecessary `f16→f32→f16` conversions for `kv=f16`, and cut prefill A-matrix loads `4×`.
- **Result (same-session `v0.8.2` vs `llama.cpp b13141` `2374.29 / 80.76` `kv=q8_0`, `2678.50 / 81.87` `kv=f16`):**

| Config / Micro-profile | Before | After (`v0.8.1`) | Comparison / Notes |
|---|---:|---:|---|
| `lm_head q6_k` / `q4_k` | `3328.9` / `2302.7 µs` | **`3225.1`** / **`2255.4 µs`** | `-103.8 µs` for `Q6_K` |
| `ffn_gate_up_fused` / `ffn_down` `q6_k` | `144.9` / `70.9 µs` | **`136.8`** / **`68.2 µs`** | Zero-pad `105×uvec4` |
| **`Q4_K_M kv=q8`** | `2410.0 / 75.7` | **`2432.9 / 80.7 tok/s`** | Prefill **`+2.5%` vs `llama.cpp`**, decode **`99.9%`** |
| `Q4_K_M kv=f16` | `2410.0 / 72.7` | **`2464.0 / 76.1 tok/s`** | `+54.0` prefill, `+3.4` decode |
| **`ilp-fast + AquaPIC kv=q8`** (`370 MB`, PPL `96.21`) | `2358.0 / 82.6` | **`2346.7 / 84.8 tok/s`** | Decode **`+5.0%` vs `llama.cpp`** |
| **`MiniMind-3 Q4_K_M kv=q8`** | — | **`> 10,364 tok/s`** prefill | `6.1 ms` load |

---

### `v0.8.2` *(Pack 2 — verified)* — `2.29×–4.46×` Faster Vulkan `KVBits`
- **Technologies / techniques applied:**
  - **2B — Coalesced transposed `f16x2` `E/D` matrices + parallel [`kvbits_encode.comp`](../src/gpu_vk/shaders/kvbits_encode.comp):** `2×` less VRAM & read bandwidth for `E_kv`, `D_k_t`, `D_v_t`; 100% coalesced Wave32 reads; grid expanded to `(n_tok, 2, s_words)` × `8` Wave32/WG.
  - **2A + 2C — Split-K + GQA-grouped + `uvec4` + `dp4a` Decode + fused `Q8_1` out:** [`flash_attn_kvbits_decode.comp`](../src/gpu_vk/shaders/flash_attn_kvbits_decode.comp) (`16.5 KB` LDS) quantizes `q_lat` to `int8` using `dotPacked4x8EXT` and reads `uvec4` codes; new **`flash_attn_kvbits_decode_reduce.comp`** (`52` SPIR-V total) reduces Split-K, projects coalesced `f16x2` `d_v_t`, and writes `Q8_1` directly (drops 28 extra dispatches/token, `0` GPU alloc).
  - **2D — Tiled GQA `uvec4` + `dp4a` Prefill ([`flash_attn_kvbits_prefill.comp`](../src/gpu_vk/shaders/flash_attn_kvbits_prefill.comp)):** 4 query tokens/WG (`12.25 KB` LDS), optional `f16x2` output for `coopmat_128` `Wo`.
- **Problem solved:** Fix slow initial `KVBits` decode (`20–30 tok/s`) caused by low WG parallelism, strided `FP32` `E/D` reads, and scalar `int4` decoding.
- **Result (`Qwen3-0.6B Q4_K_M`, Vulkan Full-GPU, keeping `57.3×` compression at `ctx=2304`):**

| `KVBits` Config | KV VRAM | `v0.8.0` (`pp / tg`) | `v0.8.2` (`pp / tg`) | Comparison / Quality |
|---|---:|---:|---:|---|
| **`r=64` (`pp512 / tg128`)** | **`3.9 MB`** | `1573.7 / 30.3` | **`1753.6 / 69.5`** | **`2.29×`** decode |
| **`r=64` (`pp2048 / tg128`)** | **`4.4 MB`** | `918.1 / 20.7` | **`1004.8 / 62.0`** | **`3.00×`** decode (`94.4%` `q8` at `1/32` VRAM) |
| **`r=128` (`pp512 / tg128`)** | **`7.9 MB`** | `1129.3 / 19.1` | **`1408.6 / 62.7`** | **`3.28×`** decode |
| **`r=128` (`pp2048 / tg128`)** | **`8.9 MB`** | `562.3 / 12.5` | **`786.9 / 55.7`** | **`4.46×`** decode, PPL `4338.33 → 4328.27` (`-0.23%`) |
| `MiniMind-3 r=64` PPL | — | `3358.17` | `3440.08` | `+2.4%` (`f16x2` `E/D` + `int8` `q_lat`) |
  - **Gates:** `fmt`, **5/5 `clippy`**, `ilp_quant 5/5`, `kvbits 3/3`, `vk_parity 9/9`, **`0` `proc-macros`** (`default` & `gpu-vulkan`).

---

### `v0.8.3` — XGrammar Adaptive Token Mask Cache & Vulkan GPU Masked Top-K
- **Technologies / techniques applied:**
  - [**XGrammar (`arXiv:2411.15100`)**](https://arxiv.org/abs/2411.15100) — splits *context-independent* vs *context-dependent* tokens in [`src/grammar/cache.rs`](../src/grammar/cache.rs) (`CompiledGrammar`): byte-level CFG `nullable`/`FIRST`/`FOLLOW` fixpoint, local DFA (cap `256` states + stack DFS fallback), O(1) self-loop subtree shortcut, `AdaptiveMask` (`Empty` / `Sparse <= 512` / `Bitset`), `UncertainTable` bucketed by leading byte (cap `8192` + `fallback_dynamic`).
  - **O(1) token-byte lookup & 0-alloc:** [`src/grammar/trie.rs`](../src/grammar/trie.rs) adds `token_bytes_blob` + `token_byte_ranges`; [`src/grammar/matcher.rs`](../src/grammar/matcher.rs) uses `Arc<CompiledGrammar>` with **0 heap alloc** `compute_mask`.
  - **Shared server/CLI cache:** [`src/server/scheduler.rs`](../src/server/scheduler.rs) adds `GrammarCache` (cap `64`) shared across `json_object`, JSON Schema, GBNF, and `tools` requests.
  - **Vulkan GPU-side Masked Top-K / Argmax (1-submit, `0` GPU alloc):** [`argmax_topk_pass1.comp`](../src/gpu_vk/shaders/argmax_topk_pass1.comp) adds binding 3 `MaskBuf` + push constant `use_mask` for both Wave32 fast path (`top_k == 1`) and general `top_k <= 128`, statically pre-allocating `grammar_mask_buf` (`~19 KB` for `Qwen3`) so `Session::step_sample` runs **1 `vkQueueSubmit2`** without downloading `606 KB` logits.
- **Problem solved:** Prior `VocabTrie::compute_mask` spent `6.083 ms/tok` (peak `14.974 ms`) on `Qwen3-0.6B` (`vocab=151,669`) plus `606 KB` logits readback, throttling JSON Schema GPU decode.
- **Result (`AMD Radeon 780M`, `Qwen3-0.6B Q4_K_M`):**

| Workload | Before (`v0.8.2`) | After (`v0.8.3`) | Notes |
|---|---:|---:|---|
| `compute_mask` `Part A 78M` (`vocab=24,000`) | `0.012 ms/tok` | **`0.000 ms/tok`** | `compile = 0.43 ms` |
| **`compute_mask` `Qwen3-0.6B` (`vocab=151,669`)** | `6.083 ms/tok` *(max `14.974`)* | **`0.014 ms/tok`** *(max `0.033`)* | **`435×` mean / `454×` peak** |
| Vulkan free decode (`128 tok`, `kv=q8`) | — | **`82.29 tok/s`** | Baseline |
| **Vulkan `--json-schema` decode (`kv=q8`)** | — | **`82.68 tok/s`** | **`~100%`** free decode speed |
  - **Gates:** `fmt`, **5/5 `clippy`**, `grammar 5/5`, `vk_parity 10/10` (incl. `test_vk_masked_topk_parity`), `continuous_batching 3/3`, `server_api 1/1`, `speculative 5/5`, `0` proc-macros.

---

### `v0.8.4` — NumericBridge Per-Layer Cross-Backend Parity & Auto-Bisect Harness
- **Technologies / techniques applied:**
  - [**NumericBridge (`arXiv:2612.41334`)**](https://arxiv.org/abs/2612.41334) — per-layer cross-backend checker in [`src/parity.rs`](../src/parity.rs) (`0 unsafe`): captures `embed`, `(L{i}.post_attn, L{i}.post_ffn)`, and `logits`; computes `max_abs_err`, `mean_abs_err`, `rmse`, `rel_l2_err`, `cosine_sim`, `nan_inf_count`, `top1`, `top5_overlap`, `kl_div` (`f64` softmax); pinpoints `first_divergent_stage` and classifies root cause (`nan_or_inf`, `layout_or_indexing`, `norm_or_scale_mismatch`, `quant_or_rounding_drift`).
  - **Zero-cost hot-path hooks:** `forward_layer_traced` / `forward_layer_batch_traced` on CPU and `record_trace_copy` on Vulkan (no allocation or dispatch change when `trace_staging` is `None`).
  - **CLI `acme-engine parity`:** supports `--ref <scalar|cpu>`, `--cand <cpu|vulkan|wgpu>`, `--kv-type`, `--ref-kv-type`, `--n-prompt`, `--tokens`, `--cos-tol`, `--abs-tol`, `--json-out` (no BOM).
- **Problem solved:** Replace final-logits-only checks with pinpoint per-layer root-cause diagnosis.
- **Result (`AMD Radeon 780M`):**

| Comparison Pair | Worst Stage | `1-cos` | Status / Notes |
|---|---|---:|---|
| Same-KV `CPU` vs `Vulkan` (`MiniMind-3` & `Qwen3-0.6B`, `f16`/`q8`) | `logits` / `L7.post_ffn` | `3.41e-3..9.28e-3` | **All PASS** (`top1 = OK`) |
| `Qwen3-0.6B` `CPU f32` vs `CPU f16` KV | `L0.post_attn` | `2.04e-6` | Reference |
| **`Qwen3-0.6B` `CPU f32` vs `CPU Q8_G` KV** | `L0.post_attn` | **`9.79e-3` / `1.53e-2`** | `4,800×` vs `f16` (`CPU↔Vulkan` only `1.38e-3..2.05e-3`) |
  - **Gates:** `fmt`, **5/5 `clippy`**, `parity_bridge 3/3`, `vk_parity 10/10`, `grammar 5/5` (`Qwen3` `0.007 ms/tok` mean), `kvbits 3/3`, `0` proc-macros.

---

### `v0.9.0` — Speculative Decoding v2: Vulkan 1-Submit Batched Verify & Prompt Lookup N-gram
- **Technologies / techniques applied:**
  - [**Speculative Decoding (`arXiv:2211.17192`)**](https://arxiv.org/abs/2211.17192) — added lazy **`VkVerifyBuffers`** (`VK_MAX_VERIFY_BATCH = 16`, `0` VRAM & `0` alloc for normal decode) in [`src/gpu_vk/session.rs`](../src/gpu_vk/session.rs) so `forward_all_batched` executes in **1 `vkQueueSubmit2`** (`0` shader edits, `SPV_DIFF=0`).
  - [**Prompt Lookup Decoding (PLD)**](https://github.com/apoorvumang/prompt-lookup-decoding) — added `PromptLookupConfig`, `PromptLookupRunner`, and `lookup_ngram_draft` (`0 unsafe`) in [`src/speculative.rs`](../src/speculative.rs): longest most-recent n-gram match in `prompt + generated`, grammar-safe `snapshot`/`restore`, `0` draft model / `0` extra VRAM, exact greedy & Dirac-delta residual stochastic parity.
  - **CLI / `bench` / `serve` flag:** `--draft-ngram <2..=6>`.
  - **RDNA3 hardware bug fix found via `NumericBridge`:** `flash_attn_prefill_coopmat` corrupted outputs when `kv_type != F32`, `start_pos + batch > 16`, and `last_wg_toks <= 16` (`L0.post_attn 1-cos = 0.58–0.75`). Fixed via `prefer_coop_fa = kv_type != F32 && batch >= 17 && last_wg_toks > 16` (`0` `.spv` edits), dropping error to `9.92e-5..6.61e-4` and raising self-draft accept from `5.8%` → **`100.0%`**.
- **Result (`AMD Radeon 780M`, `Qwen3-0.6B`, Vulkan Full-GPU `kv=q8` vs `llama.cpp b13141` `79.79–80.76 tok/s`):**

| Workload | Standalone (`tok/s`) | `v0.9.0` Speculative (`tok/s`) | Accept / K | Speedup (vs standalone / vs `llama.cpp`) |
|---|---:|---:|---:|---:|
| **`bench` `Q4_K_M` `512/128` (baseline, 3 runs)** | **`79.4`** (`79.3–79.6`) | — | — | no regression |
| **`bench` `--draft-ngram 3 -k 8 --draft-adaptive`** | `79.4` | **`220.7`** (`pp 2399.0`) | **`89.0%` / `K=8`** | **`2.78×`** / **`2.73×`** |
| **W1 Verbatim Repeat (`128 tok`, `temp=0`, exact)** | `84.68` | **`247.03`** *(incl. prefill)* | **`100.0%` / `K=8`** | **`2.92×`** / **`3.06×`** |
| **W2b Direct Code-Edit (`64 tok`, no `<think>`)** | `80.48` | **`91.43`** | `35.6%` / `K=5` | **`1.14×`** (~`1.26×` pure decode) |
| **W2 ChatML Code-Edit (`128 tok`, `<think>`)** | `84.23` | **`86.91`** | `34.5%` / `K=7` | `+3.2%` |
| **W3 JSON Schema (`27 tok`, valid JSON)** | `84.82` | `68.42` *(incl. 0.06s prefill)* | `0%` (`0` hit) | ~`81.8 tok/s` pure decode |
| **W4 Open-ended Chat (`128 tok`, low overlap)** | `84.39` | **`86.35`** | `87.5%` (`1` hit) | `+2.3%` (~0 overhead) |
| **W5 `--draft-model`: `F16` target + `Q4_K_M` draft** | `27.25` | **`40.76`** *(adaptive `K=8`)* / **`37.29`** *(`K=4`)* | **`77.2%`** / **`77.0%`** | **`1.50×`** / **`1.37×`** |

- **Gates:** `fmt`, **5/5 `clippy`**, `vk_parity 11/11`, `speculative 9/9`, `parity_bridge 3/3`, `grammar 5/5`, `server_api 1/1`, `PROC_MACRO_DEFAULT=0`, `PROC_MACRO_VULKAN=0`, `SPV_DIFF=0`.

---

### `v0.9.1` — 1-Layer EAGLE-3 Sidecar (`LlamaForCausalLMEagle3` / `MMEG` v1)
- **Technologies / techniques applied:**
  - [**EAGLE-3 (`arXiv:2503.01840`)**](https://arxiv.org/abs/2503.01840) matching SGLang/SpecForge's official **`LlamaForCausalLMEagle3`**: taps 3 `post_ffn` hidden layers (`[1, L//2-1, L-4]`, `[1, 13, 24]` on `Qwen3-0.6B`), keeps `prev_feat` residual, concatenates `[input_layernorm(emb) || hidden_norm(prev_feat)]` (`2*d`), reduced `draft_vocab` with `d2t` mapping table.
  - Binary **`MMEG` v1** sidecar (`56 B` header, `0 unsafe`) in [`src/eagle3.rs`](../src/eagle3.rs), lazy `VkEagleTapBuffers` (`0` shader edits, `SPV_DIFF=0`), lossless `d2t` residual sampling & grammar fallback, CLI flag `--eagle3 <path.eagle3>`.
  - Python tools: [`tools/eagle3/convert_hf_eagle3.py`](../tools/eagle3/convert_hf_eagle3.py) (pure Python + NumPy converter for checkpoints like [`GavinLucky/SGLang-EAGLE3-Qwen3-0.6B-SpecForge`](https://huggingface.co/GavinLucky/SGLang-EAGLE3-Qwen3-0.6B-SpecForge), `106.64 MB`, MIT) and [`tools/eagle3/train_eagle3.py`](../tools/eagle3/train_eagle3.py) (`--device cuda`, `--bf16`, `--hf-dataset`).
- **Result (`AMD Radeon 780M`, Vulkan Full-GPU `kv=q8`, `128 tok`, `temp=0`):**

| Model / Workload | Baseline (`tok/s`) | `--eagle3` (`tok/s`) | Accept / Notes |
|---|---:|---:|---|
| **`Qwen3-0.6B F16`** — Plain completion | `27.52` | **`35.75`** | **`+29.9%`** (`44.7%` accept) |
| **`Qwen3-0.6B F16`** — Python code | `27.39` | **`33.31`** | `+21.6%` |
| **`Qwen3-0.6B F16`** — ChatML Coding | `26.57` | **`32.01`** | `+20.5%` |
| `Qwen3-0.6B Q4_K_M` | — | — | `61.3%` accept (`K=8`); CPU `lm_head` `~10.3 ms`/tok motivated `v0.9.2` |
- **Gates:** `fmt`, **5/5 `clippy`**, `eagle3 4/4`, `vk_parity 12/12`, `speculative 9/9`, `parity_bridge 3/3`, `grammar 5/5`, `server_api 1/1`, `0` proc-macros, `SPV_DIFF=0`.

---

### `v0.9.2` — Vulkan GPU EAGLE-3 Draft (`VkEagleDraft`), Batch Argmax & Auto-Bypass (`K=0`)
- **Technologies / techniques applied:**
  - **Full GPU EAGLE-3 draft ([`src/gpu_vk/eagle.rs`](../src/gpu_vk/eagle.rs), `0` `.spv` edits):** reuses existing SPIR-V shaders (`embed_tokens` directly on target VRAM, `rmsnorm_q8_1`, `matvec_*_dp4a` with `MUL_MAT_ADD`, `rope`, `kv_append`, `flash_attn_decode`, `swiglu_q8_1`, `argmax_topk_pass1/2`). Passes 3-layer `TapSlot` directly on VRAM into `fc_fuse`, reading back only **8 bytes** at `temp=0`.
  - **Default GPU `Q8_0` + optional `Q4_0`:** `EagleGpuQuant` defaults to `Q8_0` (`+2.9%` accept); override via `MM_EAGLE3_GPU_QUANT=q4` / `q4_0` to halve draft VRAM.
  - **GPU Verify Batch Argmax (`B × 8 B`):** runs `argmax_topk_pass1/2` per row `r in 0..B` on GPU, slashing verify readback from `~5.5 MB` to **`72 B`**.
  - **Auto-Bypass fuse (`K = 0`)** in [`src/eagle3.rs`](../src/eagle3.rs): when `--draft-adaptive` sees 2 consecutive low-accept rounds (`(accepted == 0 || alpha < 0.25) && ema_alpha < 0.28`), bypasses directly to GPU `step_sample` for `32 → 64 → 128` tokens before re-probing EAGLE-3.
- **Problem solved:** Eliminated the `10.3 ms`/tok CPU draft bottleneck — draft latency dropped to **`~1.63 ms/tok` (`6.3×` faster)**!
- **Result (`AMD Radeon 780M`, Vulkan Full-GPU `kv=q8`, `128 tok`, `temp=0`, `repeat-penalty=1.0`, `llama.cpp b13141` `79.79–80.76 tok/s`):**

| Model / Prompt | Baseline (`tok/s`) | `v0.9.2` EAGLE-3 GPU (`tok/s`) | Accept / K | Speedup (vs baseline) |
|---|---:|---:|---:|---:|
| **`Q4_K_M`** — `"The capital of France is"` (`Q8_0`, adaptive) | `81.72` | **`103.42`** | **`67.6%` / `K=8`** | **`1.27×`** (`+28.1%` vs `llama.cpp`) |
| **`Q4_K_M`** — `"The capital of France is"` (`Q8_0`, `K=4` / `K=8`) | `81.72` | **`98.76`** / **`94.05`** | `60.4%` / `37.6%` | **`1.21×`** / `1.15×` |
| **`Q4_K_M`** — `"The capital of France is"` (`Q4_0`, `K=4`) | `81.72` | **`98.22`** | `62.3%` / `K=4` | **`1.20×`** |
| **`Q4_K_M`** — `"AI 1950s"` (`Q8_0`, `K=4` / adaptive) | `80.40` | `70.59` / `69.96` | `34.3%` / `7.4%` (bypass) | Auto-Bypass holds near baseline |
| **`Q4_K_M`** — `"def fibonacci(n):"` (`Q8_0`, `K=4` / adaptive) | `77.55` | `57.43` / **`70.18`** | `22.7%` / `10.3%` (bypass) | `+12.8 tok/s` via Auto-Bypass |
| **`Q4_K_M`** — ChatML `<think>` BST (`Q8_0`, adaptive) | `81.17` | **`69.05`** *(v0.9.1: `50.22`)* | `15.6%` (bypass) | **`+37.5%` vs `v0.9.1`** |
| **`F16`** — `"The capital of France is"` (`Q8_0`, `K=8` / `K=4`) | `26.32` | **`77.40`** / **`67.41`** | **`55.3%`** / **`78.9%`** | **`2.94×`** / **`2.56×`** |
| **`F16`** — `"AI 1950s"` (`Q8_0`, `K=4` / `K=8`) | `26.28` | **`50.19`** / **`49.72`** | **`52.1%`** / **`29.9%`** | **`1.91×`** / **`1.89×`** |
| **`F16`** — `"def fibonacci(n):"` (`Q8_0`, `K=4`) | `26.39` | **`34.82`** | `26.3%` / `K=4` | **`1.32×`** |

- **Gates:** `fmt`, **5/5 `clippy`**, `eagle3 5/5`, `vk_parity 14/14`, `speculative 9/9`, `parity_bridge 3/3`, `grammar 5/5`, `server_api 1/1`, `0` proc-macros, `SPV_DIFF=0`.

---

### `v0.9.3` — Small-Batch `dp4a` Verify (`mmq_small_*_dp4a`, `B = 2..=9`)
- **Technologies / techniques applied:**
  - **4 new compute shaders for small batches (`2 <= batch <= 9`, `52 → 56` SPIR-V, `0` edits to existing `.spv`):**
    - `mmq_small_q4_k_dp4a.comp` (`Q4_K`, `9 uvec4 / 256`)
    - `mmq_small_q6_k_dp4a.comp` (`Q6_K`, `105 uvec4 / 8 blocks`)
    - `mmq_small_q4_0_dp4a.comp` (`Q4_0`, `9 uvec4 / 256`)
    - `mmq_small_q8_0_dp4a.comp` (`Q8_0`, `17 uvec4 / 256`)
  - **Zero-spill design:** Wave32 `2`-row/subgroup × `4` subgroups (`8` rows/WG, `B_TILE = 9`, `0` shared memory), **18 flat scalar registers (`a0..a8`, `b0..b8`)** instead of dynamic arrays, loads/dequantizes `(row0, row1)` once and reuses across all `b_cnt` tokens, supports `accum_y` (`MUL_MAT_ADD`), validated with `glslc --target-env=vulkan1.3 -O` and `spirv-val --target-env vulkan1.3`.
  - **Full `2 <= batch <= 9` wiring** in [`src/gpu_vk/pipelines.rs`](../src/gpu_vk/pipelines.rs) & [`src/gpu_vk/session.rs`](../src/gpu_vk/session.rs): `QKV`, `attn_out`, `gate_up`, `swiglu_q8_1`, `ffn_down` (`MUL_MAT_ADD`), and `lm_head` (`rmsnorm_q8_1` skip `f32`). Leaves `batch == 1` and `batch >= 10` (`coopmat`/`coopmat_128`) untouched.
- **Problem solved:** Eliminate the `85–95%` zero-padding waste of `64×64` `coopmat` tiles during speculative verify (`B = 2..9`): `B=5` verify drops from **`~25 ms` → `~15.5 ms`**, short 5-token prefill drops **`47.9 → 18.2 ms` (`2.63×`)**.
- **Result (`AMD Radeon 780M`, `Qwen3-0.6B Q4_K_M`, Vulkan Full-GPU `kv=q8`, `128 tok`, `temp=0`, `repeat-penalty=1.0`, `llama.cpp b13141` `79.79–80.76 tok/s`):**

| Workload | Baseline (`tok/s`) | Prior (`v0.9.0`/`v0.9.2`) | **`v0.9.3` (`tok/s`)** | Accept / K | vs Baseline / `llama.cpp` |
|---|---:|---:|---:|---:|---:|
| **`bench` `512/128` baseline** *(no regression)* | `79.1` (`pp 2448.9`) | `79.4` | **`79.1`** (`pp 2448.9`) | — | ~`llama.cpp` (`pp` faster) |
| **`bench` `--draft-ngram 3 -k 8 --draft-adaptive`** | `79.1` | `220.7` *(`v0.9.0`)* | **`320.7`** (`+45.3%`) | **`96%` / `K=8`** | **`4.05×`** / **`4.02×`** |
| **W1 Verbatim Repeat (`--draft-ngram 3 -k 8 --draft-adaptive`)** | `85.24` | `247.03` *(`v0.9.0`)* | **`266.05`** (`0.48s`) | **`100%` / `K=8`** | **`3.12×`** / **`3.29×`** |
| **EAGLE-3 GPU** — `"The capital of France is"` (`Q8_0`, `K=4`) | `85.56` | `98.76` *(`v0.9.2`)* | **`131.10`** (`0.98s`) | **`48.6%` / `K=4`** | **`1.53×`** / **`+62.3%`** |
| **EAGLE-3 GPU** — `"The capital of France is"` (`Q8_0`, `K=8`) | `85.56` | `94.05` | **`95.50`** | `25.1%` / `K=8` | `1.12×` |
| **EAGLE-3 GPU** — `"AI 1950s"` (`Q8_0`, `K=4`) | `85.96` | `70.59` *(`v0.9.2`)* | **`120.37`** (`+70.5%`) | **`45.1%` / `K=4`** | **`1.40×`** / **`+49.0%`** |
| **EAGLE-3 GPU** — `"def fibonacci(n):"` (`Q8_0`, `K=4`) | `84.58` | `57.43` *(`v0.9.2`)* | **`87.92`** (`+53.1%`) | `23.7%` / `K=4` | **`1.04×`** *(beats baseline even at `23.7%`!)* |
| **EAGLE-3 GPU** — ChatML `<think>` BST (`Q8_0`, adaptive) | `85.36` | `69.05` *(`v0.9.2`)* | **`78.03`** (`+55.4%` vs `v0.9.1`) | `15.6%` *(bypass)* | holds near baseline |

- **Numerical note:** One minor tie difference (`"So, the"` vs `"The"`) occurs on `kv=q8` after the first sentence of `"The capital of France is"` between `flash_attn_prefill` and `flash_attn_decode`.
- **Gates:** `fmt --check`, **5/5 `clippy --all-targets -- -D warnings`**, `vk_parity 15/15` (incl. `test_vk_mmq_small_dp4a_matches_cpu` testing `Q4_K`/`Q6_K`/`Q4_0`/`Q8_0`, `out_dim=135`, `batch = 2, 5, 9, 12`, `accum_y = false/true`, `cos > 0.999` & `max_err < 0.15`), `eagle3 5/5`, `speculative 9/9`, `parity_bridge 3/3`, `grammar 5/5`, `server_api 1/1`, **`PROC_MACRO_DEFAULT=0`**, **`PROC_MACRO_VULKAN=0`**, exactly **4 new `.spv` files**.

---

### `v0.10.0` — Native NVIDIA CUDA `sm_75+` Backend (`gpu-cuda`, `cuBLASLt` & CUDA Graphs)
- **Technologies / techniques applied (mirroring [`jepa-rs`](https://github.com/acmeai-vn/jepa-rs)):**
  - Zero-dependency Cargo feature **`gpu-cuda = []`** (**0 extra crates, 0 proc-macros**).
  - [`src/cuda_build_spec.rs`](../src/cuda_build_spec.rs) + [`build.rs`](../build.rs): multi-arch `.fatbin` + forward-compatible PTX (`sm_75` Turing through `sm_120` Blackwell), controlled by `ACME_CUDA_ARCHS` and `ACME_CUDA_CHECK_ONLY=1` (for GPU-less CI/typechecking).
  - Direct Rust 2021 `extern "C"` FFI to `libcuda` and `libcublasLt` isolated in [`src/gpu_cuda/`](../src/gpu_cuda/) (`ffi.rs`, `device.rs`, `kv_cache.rs`, `eagle.rs`, `session.rs`), including RAII `CudaGraphExec`.
  - **6 CUDA kernel modules / `54` kernels** ([`cuda/`](../cuda/)):
    - `mmq_dp4a.cu`: decode `B=1` & small-batch verify `B=2..9` using `__dp4a()` across all 8 tensor formats.
    - `prefill_gemm.cu`: **fused `nvcuda::wmma` (`16×16×16` FP16×FP16→FP32) Tensor Core MMQ prefill** (`BM=64, BN=64, BK=32`, 0 intermediate VRAM scratch writes, default; `ACME_CUDA_PREFILL_MODE=cublas` retains FP16 row-slice dequant + `cuBLASLt` Tensor Cores for comparison/fallback).
    - `flash_attn.cu`: **Split-K Flash-Decoding** (`FA_MAX_SPLITS=8`, `ACME_CUDA_SPLITK=0|1`, reads `pos_dev` for CUDA Graph replay across all context lengths) + single-warp fallback & causal prefill.
    - `kvbits_cuda.cu`: **`KVBits` (`MMKV` v1)** on CUDA — `acme_kvbits_encode`, Split-K `dp4a` `acme_kvbits_attn_decode_part`, `acme_kvbits_attn_decode_reduce` (direct `Q8_1` emission), and causal GQA `acme_kvbits_attn_prefill` (strict mode, bidirectional `f16x2` ↔ `u16` CPU/GPU sync).
    - `ops.cu` & `eagle_cuda.cu`: embed, RMSNorm/`Q8_1`, QK-norm/RoPE/KV append, KV shift, SwiGLU, XGrammar masked Top-K, BatchArgmax, tap copy, and 1-layer `CudaEagleDraft`.
  - **CUDA Graphs (`cuGraphLaunch`)** enabled by default for `B=1` token decode (`ACME_CUDA_GRAPHS=0` to disable), updating `[token_id, pos]` via one 8-byte HtoD copy per step.
  - Auto backend priority: **`cuda` → `vulkan` → `wgpu` → `cpu`** (`--gpu-backend auto|cuda|vulkan|wgpu`).
  - Added **1-click Google Colab notebook** [`notebooks/acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb), [`scripts/build_cuda.sh`](../scripts/build_cuda.sh), and [`tests/cuda_parity.rs`](../tests/cuda_parity.rs) (`MM_REQUIRE_CUDA=1`, including `KVBits` parity).
- **Measured on real NVIDIA Colab GPU (`Qwen3-0.6B Q4_K_M`, `ac96d85`, `5/5` `cuda_parity` PASS in `1.56s`, `1-cos = 2.65e-8`):**

| Configuration (`Qwen3-0.6B Q4_K_M`) | Prefill (`tok/s`) | Decode (`tok/s`) | Comparison / Notes |
|---|---:|---:|---|
| `MMQ + Split-K + Graphs` (`kv=q8`, `pp512/tg128`) | `721.0` | `50.8` | `3.26×` decode vs `No-SplitK` |
| `cuBLASLt + Split-K + Graphs` (`kv=q8`, `pp512/tg128`) | `422.5` | `50.3` | — |
| `MMQ + No-SplitK` (`kv=q8`, `pp512/tg128`) | `824.0` | `15.6` | Split-K disabled |
| `MMQ + No-Graphs` (`kv=q8`, `pp512/tg128`) | `820.0` | `50.2` | — |
| `MMQ + Split-K + Graphs` (`kv=f16`, `pp512/tg128`) | `1,271.6` | `63.3` | — |
| `MMQ + Split-K + Graphs` (`kv=q8`, `pp2048/tg128`) | `340.4` | `27.0` | — |
| `--draft-ngram 3` (`K=4`, `100%` accept, `kv=q8`) | `800.2` | `44.9` | — |
| **`KVBits r=64`** (`ctx=2304`, `4.4 MB` KV, `56.9×`) | **`893.0`** | **`58.3`** | `2.6×` / `2.16×` vs `kv=q8` `pp2048` |
| *`llama.cpp` CUDA (`kv=q8_0` / `f16` `pp512`, `q8_0` `pp2048`)* | `8,990.3` / `10,456.7` / `8,000.1` | `247.8` / `272.1` / `261.6` | Same-session reference |
- **Verification note:** Because the local development host is AMD without `nvcc`/`nvidia-smi`, local verification runs `ACME_CUDA_CHECK_ONLY=1` 7-target `clippy`, `PROC_MACRO_CUDA=0`, static **54/54** kernel symbol audit, notebook JSON/flag check, unit tests, and full Vulkan regression tests. Run the Colab notebook (T4/L4/A100) or `./scripts/build_cuda.sh` on an NVIDIA GPU host for full `.fatbin` compilation and hardware parity benchmarks.
- **Known `v0.10.0` scope limit:** `KVBits` on CUDA currently requires `--kv-mode strict` (no `shift`); `profile-kernels` reports a clear message if `--gpu-backend cuda` is explicitly requested.

---

### `v0.10.1` — CUDA 4-Point Performance Pack (32/32-Lane `dp4a`, Vectorized Split-K & Tiled GQA FA, `BK=64` WMMA, Last-Token `lm_head`)
- **First real NVIDIA Colab measurements (`v0.10.0`, `Qwen3-0.6B Q4_K_M`):** Split-K lifted `kv=q8` decode `3.26×` (`15.6 → 50.8 tok/s`), Fused WMMA MMQ beat `cuBLASLt` `1.7×` (`721.0 vs 422.5 tok/s`), and **`KVBits r=64` (`4.4 MB` KV, `56.9×`)** hit **`893.0 / 58.3 tok/s`** at `pp2048` (`2.6× / 2.16×` faster than `kv=q8` `340.4 / 27.0 tok/s`). All 5/5 `cuda_parity` hardware tests passed.
- **4 bottlenecks fixed:**
  1. **`mmq_dp4a.cu`:** Rewrote `Q4_K`/`Q6_K` decode & `mmq_small` kernels to use **32/32 active lanes per super-block** with coalesced `uint32_t` loads (eliminating the `4/32` lane stall); added aligned `__funnelshift_r` reads for `Q4_0`/`Q8_0`/`Q5_0`/`IQ4_NL` and `half2` loads for `F16`.
  2. **`flash_attn.cu`:** Upgraded Split-K decode to **`4` warps/block + GQA-grouped KV reuse** with vectorized `int32` + `__dp4a` for `Q8_G` (`head_dim=128`, 8-lane sub-warp Q quant, zero scale division) and `uint2` for `F16`; upgraded prefill to **tiled GQA FlashAttention-2** (`sK/sV[32][128]` = `16 KB` LDS, 8 query tokens × 2 GQA heads = up to `16×` DRAM reuse).
  3. **Last-token `lm_head` & cached `cuBLASLt`:** Prefill now computes `lm_head` (`151,936 × 1,024`) only for the final token (`LmHeadMode::LastToken`) instead of all `512` tokens, cutting `99.8%` of wasted prefill `lm_head` work; `CudaCublasLt` caches `desc`, `pref`, and per-shape heuristic algorithms.
  4. **`prefill_gemm.cu`:** Upgraded fused WMMA MMQ to **`BK=64` (`22.5 KB` LDS)** with `float4` `sA` loads, single-read paired `Q4_K`/`Q6_K` `sB` dequant, zero-roundtrip `F16`, and faster aligned `acme_dequant_f16_{q4_k,q6_k}` for `cuBLASLt` comparison.
- **Measured on real NVIDIA Colab GPU (`Qwen3-0.6B Q4_K_M`, `d2d1ce1`, `5/5` `cuda_parity` PASS in `1.65s`, `1-cos = 3.38e-10`):**

| Configuration (`Qwen3-0.6B Q4_K_M`) | Prefill (`tok/s`) | Decode (`tok/s`) | Comparison / Notes |
|---|---:|---:|---|
| **`MMQ + Split-K + Graphs` (`kv=f16`, `pp512/tg128`)** | **`3,166.5`** | **`227.7`** | **`+3.60×`** decode vs `v0.10.0` (`63.3`) |
| `MMQ + No-Graphs` (`kv=q8`, `pp512/tg128`, warm) | `3,149.7` | `225.1` | — |
| `MMQ + No-SplitK` (`kv=q8`, `pp512/tg128`, warm) | `3,171.2` | `18.0` | Split-K disabled |
| `MMQ + Split-K + Graphs` (`kv=q8`, `pp2048/tg128`) | `2,058.8` | `171.8` | **`+6.05×` / `+6.36×`** vs `v0.10.0` |
| `--draft-ngram 3` (`K=4`, `96%` accept, `kv=q8`) | `3,130.7` | **`244.4`** | **`+5.44×`** vs `v0.10.0` |
| *`llama.cpp` CUDA (`kv=q8_0` / `f16` `pp512`, `q8_0` `pp2048`)* | `9,762.3` / `10,793.5` / `8,946.6` | `281.4` / `286.6` / `281.4` | Same-session reference |

---

### `v0.10.2` — CUDA Optimization Pack (Decode Fusion, 2-Row/Warp `dp4a`, Pre-Warmed `Auto` `cuBLASLt`, Fast Verify & Greedy `batch_argmax`)
- **Changes applied:**
  1. **Decode fusion & `FA_MAX_SPLITS = 16`:** Fused `attn_out` residual add directly into `x_buf` (`accum_y = true`, removing `28` `acme_add_inplace` launches and `proj_buf`); fused `Q8_1` activation quantization into the tail of `acme_flash_attn_decode_splitk_reduce` (8 params, removing `28` `acme_quantize_q8_1` launches per token); bumped `ACME_FA_MAX_SPLITS`, `ACME_KVBITS_MAX_SPLITS`, and `FA_MAX_SPLITS` from `8` → `16` (`128` blocks at `pp2048`).
  2. **2-row/warp `Q4_K`/`Q6_K` GEMV:** Upgraded `acme_matvec_q4_k_dp4a` and `acme_matvec_q6_k_dp4a` to compute `2` rows per warp (`8` rows/block) reusing each `x_q8` load in registers; added `CudaModules::matvec_rows_per_block(ty)` shared by `session.rs` and `eagle.rs`.
  3. **Pre-warmed `cuBLASLt` & `CudaPrefillMode::Auto`:** New default `Auto` mode routes `batch >= 64` to **pre-warmed `cuBLASLt` Tensor Cores** and `10 <= batch < 64` to fused WMMA MMQ (`mmq` / `cublas` env overrides retained); pre-warms heuristic cache & cubin loading for layer 0's unique shapes at init (before `baseline_allocs`); vectorized `acme_dequant_f16_{q4_k,q6_k}` with `uint2` (`4×FP16`) stores.
  4. **Fast small-batch verify (`2 <= batch <= 9`) & greedy GPU `batch_argmax`:** Replaced the under-utilized 8-block `acme_flash_attn_prefill` launch for `batch <= 9` with Split-K-16 decode per token; added `Session::supports_gpu_batch_argmax()` and wired GPU `batch_argmax` (`20 B` DtoH instead of `3.04 MB` logits) into greedy `PromptLookupRunner` and `SpeculativeRunner`.
  5. **Fair GPU warm-up:** Added a brief 16-token prefill + 2-step decode warm-up before timing in `bench.rs` and `--draft-ngram` bench in `main.rs` (matching `llama-bench`), and updated [`notebooks/acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb) Cell 7 to benchmark `Auto`, `MMQ`, `cuBLASLt`, `No-Graphs`, `kv=f16`, `pp2048`, and `--draft-ngram 3`.
- **Measured on real NVIDIA Colab GPU (`Qwen3-0.6B Q4_K_M`, `7cb0712`, `5/5` `cuda_parity` PASS in `1.51s`, `1-cos = 3.38e-10`):**

| Configuration (`Qwen3-0.6B Q4_K_M`) | Prefill (`tok/s`) | Decode (`tok/s`) | Comparison / Notes |
|---|---:|---:|---|
| **`Auto + Split-K-16 + Graphs` (`kv=f16`, `pp512/tg128`)** | **`8,841.6`** | `222.5` | **`+2.79×`** prefill vs `v0.10.1` |
| `Auto + No-Graphs` (`kv=q8`, `pp512/tg128`, warm) | `8,805.9` | `219.7` | **`+2.78×`** prefill vs `v0.10.1` |
| `cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `8,648.6` | `220.6` | — |
| `Auto + Split-K-16 + Graphs` (`kv=q8`, `pp2048/tg128`) | `3,370.9` | `186.1` | `+64%` / `+8.3%` vs `v0.10.1` |
| **`--draft-ngram 3` (`K=4`, `100%` accept, `kv=q8`)** | `8,623.4` | **`396.7`** | **`+40.5%` faster than `llama.cpp` (`282.4`)** |
| **`KVBits r=64`** (`ctx=2304`, `4.4 MB` KV, `56.9×`) | `1,607.3` | `121.1` | `+80%` prefill / `2.08×` decode vs `v0.10.0` |
| *`llama.cpp` CUDA (`kv=q8_0` / `f16` `pp512`, `q8_0` `pp2048`)* | `10,164.9` / `11,312.5` / `8,959.1` | `282.4` / `289.3` / `279.4` | Same-session reference |

---

### `v0.10.3` — WMMA Tensor Core FlashAttention-2 Prefill, SWAR `Q6_K`/`Q4_K`, Multi-GEMV Fusion & `reuse_x_f16`
- **Changes applied:**
  1. **WMMA Tensor Core FlashAttention-2 prefill (`cuda/flash_attn.cu`):** Added `flash_attn_prefill_wmma` (`16×16×16` FP16×FP16→FP32, `BR=32, BC=32`, `20.5 KB` SMEM, 2 GQA heads/pass, NaN-safe causal online softmax, `float4` output stores) for `head_dim == 64 || 128`, keeping exact 16-param signature and scalar fallback for other dimensions.
  2. **Adaptive Split-K & K/V `__ldg` prefetch (`cuda/flash_attn.cu`):** Skip idle splits (`min_per_split = 64`) and issue K+V `__ldg()` loads simultaneously before `acme_warp_sum` in both `Q8_G` and `F16` fast paths.
  3. **High-occupancy `1`-row/warp `s_x` + SWAR `Q6_K`/`Q4_K` + fused multi-GEMV (`cuda/common.cuh`, `cuda/mmq_dp4a.cu`):** Restored `4` rows/block across `acme_matvec_*` with shared-memory `s_x[1280]` cache; added 32-bit `acme_q4k_scale_min_words` + `__ldg()`; switched `Q6_K` to SWAR unsigned 6-bit `__dp4a` with `32 * bsum` bias correction and aligned `int8` scale word loads; added fused `acme_matvec_q4_k_multi_dp4a` (`Q+K+V` or `Gate+Up` in 1 launch, **55** kernels total).
  4. **Vectorized `ops.cu` & `reuse_x_f16` (`cuda/ops.cu`, `src/gpu_cuda/session.rs`):** Switched RoPE to `expf`/`sincosf`, vectorized `head_dim=128` KV writes (`uint2` `F16`, `int32` + 8-lane sub-warp `Q8_G`), vectorized `acme_f32_to_f16` (`float4 → uint2`), and skipped redundant `f32→f16` conversions on `attn_k`, `attn_v`, and `ffn_up`.
  5. **Full P0 clock warm-up, `hd=128 Q4_K_M` parity test & Colab Cell 7:** Extended warm-up (`w_len <= 256` + `16` decode steps), added `test_cuda_hd128_q4km_wmma_fa2_and_swar_parity` covering both `Auto` `cuBLASLt` (`pp=68`) and `WMMA MMQ` (`pp=20`) + SWAR `Q6_K`/`Q4_K` decode, and added `--draft-tokens 8 --draft-adaptive` to Cell 7.
- **Measured on real NVIDIA Colab GPU (`Qwen3-0.6B Q4_K_M`, `2e1b207`, beating `llama.cpp` on 4/6 metrics):**

| Configuration (`Qwen3-0.6B Q4_K_M`) | Prefill (`tok/s`) | Decode (`tok/s`) | Comparison / Notes |
|---|---:|---:|---|
| **`Auto + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`)** | **`10,199.0`** | **`235.5`** | Beats `llama.cpp` (`+10.0%` pp / `+4.2%` tg) |
| **`cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`)** | **`11,737.5`** | `234.4` | **`+26.6%` prefill vs `llama.cpp`** |
| **`Auto + Split-K-16 + Graphs` (`kv=f16`, `pp512/tg128`)** | **`12,138.5`** | **`235.7`** | **`+24.7%` prefill vs `llama.cpp` (`9,735.9`)** |
| `Auto + No-Graphs` (`kv=q8`, `pp512/tg128`) | `11,434.9` | `235.2` | — |
| `MMQ + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `3,344.9` | `234.8` | — |
| `Auto + Split-K-16 + Graphs` (`kv=q8`, `pp2048/tg128`) | `6,376.0` | `203.7` | `+89.1%` prefill vs `v0.10.2` (`3,370.9`) |
| `--draft-ngram 3` (`K=4`, `98%` accept, `kv=q8`) | `11,356.1` | `391.8` | — |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** (`K=8`, `90%`) | `11,380.4` | **`438.9`** | **`1.94×` `llama.cpp` (`226.1`)** |
| `KVBits r=64` (`ctx=2304`, `4.4 MB` KV, `56.9×`) | `1,655.2` | `123.2` | — |
| *`llama.cpp` CUDA (`kv=q8_0` / `f16` `pp512`, `q8_0` `pp2048`)* | `9,268.7` / `9,735.9` / `8,880.7` | `226.1` / — / `280.7` | Same-session reference |

- *Cell 4 `[D]` note:* `5/6` passed; the new `test_cuda_hd128_q4km_wmma_fa2_and_swar_parity` failed on `decode_step_1` (`L0.post_ffn max_abs=0.785 > 0.5`, while `logits` still passed with `max_abs=0.215`, `top1=124`) due to rank-2 1D synthetic weights, mismatched `kv_type` (`F32` vs `F16`), and RoPE angle drift under `--use_fast_math` — fixed in `v0.10.4`.

---

### `v0.10.4` — Register-Resident WMMA FA2, Unroll-4 `Q4_K`/`Q6_K`, Mixed `QKV`, IEEE RoPE & 1-Pass `pp2048`
- **Changes applied:**
  1. **IEEE-exact RoPE & 4-warp `acme_qk_norm_rope_kv_append` (`cuda/ops.cu`):** Added `acme_rope_sincos` using `double` + `rint` modulo-$2\pi$ range reduction to match CPU `f64` RoPE under `--use_fast_math` (up to `40,960` ctx); upgraded `acme_qk_norm_rope_kv_append` to 4 warps/block with `s_h[4][256]` shared-memory staging, skipping dead `k_buf` writeback for `F32`/`F16`/`Q8` (saves `235 MB` DRAM writes at `pp2048` and removes cross-lane global ordering hazards).
  2. **Zero-barrier `__ldg` + `uint4`/Unroll-4 `Q4_K` + Paired-Quadrant SWAR Unroll-4 `Q6_K` + mixed `QKV` (`cuda/mmq_dp4a.cu`):** Dropped `s_x`/`__syncthreads()` in all `acme_matvec_*` kernels with `__launch_bounds__(128, 8)` and `__ldg`; added 128-bit `uint4` header loads for `Q4_K` (incl. `mmq_small_q4_k`) and 4× super-block unrolling (`4×` MLP for `nb = 4/8/12`); switched `Q6_K` to coalesced paired-quadrant SWAR (strictly 4-byte aligned `uint32_t` loads) with 4× unrolling; extended `acme_matvec_q4_k_multi_dp4a` to **12 params** (`ty2`) to fuse `Q(Q4_K)+K(Q4_K)+V(Q6_K)`.
  3. **Register-resident WMMA FA2 & 2×-unrolled Split-K (`cuda/flash_attn.cu`):** Kept `accO[8]` directly inside `wmma::accumulator` registers across `k0` tiles, staging through `sTile` only when `__all_sync` detects actual `alpha` rescaling (~90% less SMEM traffic), with warp-uniform `if (warp_active)` output stores safe for `batch % 16 != 0`; 2×-unrolled K/V prefetch in `splitk_part` (`Q8_G` and `F16` fast paths); upgraded `splitk_reduce` to 4 warps/block.
  4. **1-pass `pp2048` prefill & VRAM cap (`src/gpu_cuda/session.rs`, `src/gpu_backend.rs`, `src/model/forward.rs`):** Auto-scaled CUDA `eff_prefill_batch` up to `2048` via `BackendSession::effective_prefill_chunk` (preserving `512` cap for `Vulkan`/`wgpu` TDR), capped `logits_rows = MAX_VERIFY_BATCH (16)` (~300 MB VRAM saved), pre-warmed `cuBLASLt` at both `512` and `batch_cap`, and used `LastToken` for `run_forward_*` when `batch > 16`.
  5. **Fixed `test_cuda_hd128_q4km_wmma_fa2_and_swar_parity` (`tests/cuda_parity.rs`):** Replaced rank-2 1D weights with 2D prime-mixed full-rank `mat_fn(cols, seed)`, matched `kv_type` on CPU ref, fixed `cos_tol: 1e-2` (`1 - cos <= 0.01`), `abs_tol: 0.5`, and added `top5_overlap >= 4` / `kl_div < 1e-2` checks.
- **Measured on real NVIDIA Colab GPU (`Qwen3-0.6B Q4_K_M`, `76d72a0`, `6/6` `cuda_parity` PASS in `2.45s`, `1-cos = 3.38e-10`):**

| Configuration (`Qwen3-0.6B Q4_K_M`) | Prefill (`tok/s`) | Decode (`tok/s`) | Comparison / Notes |
|---|---:|---:|---|
| **`Auto + Split-K-16 + Graphs` (`kv=f16`, `pp512/tg128`)** | **`9,220.7`** | **`260.7`** | **`+10.6%` decode vs `v0.10.3` (`235.7`)** |
| `Auto + No-Graphs` (`kv=q8`, `pp512/tg128`) | `8,944.2` | `258.5` | — |
| `cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `8,942.7` | **`259.1`** | **`+10.5%` decode vs `v0.10.3` (`234.4`)** |
| `Auto + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `7,734.3` | `254.6` | — |
| `MMQ + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `2,948.6` | `237.9` | — |
| **`Auto 1-Pass pp2048 + Reg-WMMA FA2` (`kv=q8`, `pp2048`)** | **`6,658.8`** | **`227.8`** | **`+4.4%` pp / `+11.8%` tg vs `v0.10.3`** |
| `--draft-ngram 3` (`K=4`, `100%` accept, `kv=q8`) | `8,803.4` | `409.3` | — |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** (`K=8`, `94.1%`) | `8,803.0` | **`463.7`** | **`+62.5%` faster than `llama.cpp` (`285.4`)** |
| **`KVBits r=64`** (`ctx=2304`, `4.4 MB` KV, `56.9×`) | **`1,691.6`** | **`129.3`** | — |
| *`llama.cpp` CUDA (`kv=q8_0` / `f16` `pp512`, `q8_0` `pp2048`)* | `10,274.7` / `10,942.8` / `9,085.1` | `285.4` / `287.9` / `284.7` | `llama-bench` decodes `tg` at `-d 0` |

- *Diagnosis for `v0.10.5`:* `double log()/exp()` in `acme_rope_sincos` slowed prefill on Tesla T4 (`1:32` FP64 rate, ~`13 ms` at `pp512`, ~`53 ms` at `pp2048`); precomputing a `512 B` `rope_inv_freq` table plus fused `rmsnorm_f16`/`swiglu_f16` and 4-row/warp `Q6_K` is expected to push both prefill and decode past `v0.10.3`/`llama.cpp`.

---

### `v0.10.5` — Precomputed `f64` RoPE Table, Fused FP16 Prefill, Register-Pinned `Q6_K r4` & Vectorized Micro-Ops
- **Changes implemented (`6` `.cu` modules, `58` CUDA kernels):**
  1. **Precomputed `f64` `rope_inv_freq` table on GPU (`cuda/ops.cu`, `src/gpu_cuda/session.rs`, `src/gpu_cuda/eagle.rs`):** Upgraded `acme_qk_norm_rope_kv_append` from `25` → **`26` parameters** (keeping `acme_kv_shift_rope` at `17` params with `nullptr` fallback), eliminating tens of millions of `double log()/exp()` calls on Tesla T4 (`1:32` FP64 rate) while keeping exact IEEE `f64` RoPE parity.
  2. **Zero-waste fused FP16 prefill (`cuda/ops.cu`, `src/gpu_cuda/session.rs`):** Added `acme_rmsnorm_f16` (`6` params, `float4` + `uint2` `4×FP16` stores) and `acme_swiglu_f16` (`4` params, `float4` + `uint2`), and vectorized `acme_rmsnorm_f32` (`float4` + `__ldg`). In `launch_layer`, `cuBLASLt` prefill (`will_use_cublas`) calls `rmsnorm_f16` / `swiglu_f16` directly with `reuse_x_f16 = true` (eliminating redundant `rmsnorm_q8_1` + `f32_to_f16` round-trips); `WMMA MMQ` prefill (`batch >= 10`) calls `rmsnorm_f32` instead of `rmsnorm_q8_1`.
  3. **Register-pinned 4-row/warp `acme_matvec_q6_k_r4_dp4a` (`cuda/mmq_dp4a.cu`, `src/gpu_cuda/device.rs`, `src/gpu_cuda/session.rs`):** `6` params, `__launch_bounds__(128, 8)`, 4 rows/warp (`16` rows/block), strictly 4-byte aligned `uint32_t*` loads only (safe for `212 B` `Q6_K` blocks), register-pinned `x_q8` for `in_dim == 1024`, dispatched for `batch == 1 && Q6_K && in_dim == 1024 && out_dim >= 8192` (`128.8 MB` `lm_head`).
  4. **Vectorized micro-optimizations (`cuda/flash_attn.cu`, `cuda/ops.cu`):** Replaced 4 scalar `sKV` K/V writes in `flash_attn_prefill_wmma` (`fast_q8_128`) with 1 aligned `uint2` store (`acme_pack_f16x2`); vectorized `sum_sq` in `acme_rmsnorm_q8_1` (`float4` + `__ldg`) and unmasked `top_k <= 1` in `acme_argmax_topk_pass1` (`float4` + `__ldg`, preserving exact `idx < best_i` tie-break).
  5. **Fair KV-depth Colab benchmark ([`acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb)):** Updated Cell 4 `[A]` banner to `v0.10.5`, fixed `run_llama` formatting when `pp is None`, and added two apples-to-apples `llama-bench` depth rows (`-p 0 -n 128 -d 512` and `-p 0 -n 128 -d 2048`).
- **Measured on Google Colab NVIDIA Tesla T4 (`Qwen3-0.6B Q4_K_M`, `0c41bd0`, `6/6` `cuda_parity` PASS in `2.27s`, `1-cos = 3.38e-10` on `kv=f16` / `1.47e-8` on `kv=q8`):**

| Configuration (`Qwen3-0.6B Q4_K_M`) | Prefill (`tok/s`) | Decode (`tok/s`) | Comparison / Notes |
|---|---:|---:|---|
| **`Auto + Split-K-16 + Graphs` (`kv=f16`, `pp512/tg128`)** | **`12,613.8`** | **`264.3`** | **`+17.3%` prefill vs `llama.cpp` (`10,751.3`)**, **`+36.8%` vs `v0.10.4`** |
| **`Auto + No-Graphs` (`kv=q8`, `pp512/tg128`)** | **`11,886.1`** | **`266.0`** | **`+17.4%` prefill** & **`+3.8%` fair-depth decode vs `llama.cpp -d 512` (`256.3`)** |
| **`cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`)** | **`10,789.6`** | `263.2` | **`+6.6%` prefill vs `llama.cpp` (`10,123.8`)** |
| `Auto + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`, first run) | `9,386.2` | `265.6` | First/cold run clock variance on shared Colab GPU |
| `MMQ + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `3,291.6` | `254.6` | **`+11.6%` pp / `+7.0%` tg vs `v0.10.4`** |
| **`Auto 1-Pass pp2048 + Reg-WMMA FA2` (`kv=q8`, `pp2048`)** | **`8,019.2`** | **`232.8`** | **`+20.4%` pp vs `v0.10.4` (`89.6%` of `llama.cpp`)**, **`+5.7%` fair-depth decode vs `-d 2048` (`220.2`)** |
| `--draft-ngram 3` (`K=4`, `100%` accept, `kv=q8`) | `11,669.6` | `403.2` | — |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** (`K=8`, `94.1%`) | `11,724.8` | **`460.9`** | **`1.80×` `llama.cpp -d 512` (`256.3`)** / **`1.64×` `-d 0` (`280.9`)** |
| **`KVBits r=64`** (`ctx=2304`, `4.4 MB` KV, `56.9×`) | **`1,757.8`** | **`130.8`** | **`+3.9%` pp vs `v0.10.4`** |
| *`llama.cpp` CUDA (`kv=q8_0` / `f16` `pp512`, `q8_0` `pp2048`, `-d 0`)* | `10,123.8` / `10,751.3` / `8,945.3` | `280.9` / `288.5` / `281.3` | Default `llama-bench` (empty KV) |
| *`llama.cpp` CUDA fair-depth (`kv=q8_0`, `-d 512` / `-d 2048`)* | — | **`256.3`** / **`220.2`** | **ACME wins both fair-depth decode points** |

- **Fair-depth head-to-head summary vs. `llama.cpp` CUDA:** **ACME Engine `v0.10.5` wins 5/6 metrics** (`pp512 q8`, `pp512 f16`, `tg128 q8 d=512`, `tg128 q8 d=2048`, and `ngram K=8`); only `pp2048 q8` trails at `89.6%` (`8,019.2` vs `8,945.3 tok/s`).

---

### `v0.10.6` — Bank-Conflict-Free WMMA FA2, Fused `QKV` / `Gate+Up` `cuBLASLt` Prefill & Layout Caching
- **Changes implemented (`6` `.cu` modules, `60` CUDA kernels) targeting the remaining `~10.4%` `pp2048 q8` gap vs. `llama.cpp`:**
  1. **Bank-conflict-free WMMA FlashAttention-2 (`cuda/flash_attn.cu`):** Aliased `sS` (`ldm=36`) and `sP` (`ldm=40`) in a single shared-memory union (`20.5 → 17.5 KB`, keeping 3 blocks/SM on T4), vectorized `4× float4` `sS` reads and `4× uint2` (`acme_pack_f16x2`) `sP` writes with explicit `__syncwarp()` guards; moved softmax to `log2`/`exp2f` with an unmasked fast-path for strictly-causal full tiles (~97% of `pp2048` tiles); vectorized `Stage Q` (`float4`/`uint2` for `head_dim == 128`) and `sTile` rescale (`ldm=20`, `float4`).
  2. **Fused `QKV` & `Gate+Up` `cuBLASLt` prefill kernels (`cuda/ops.cu`, `src/gpu_cuda/device.rs`, `src/gpu_cuda/session.rs`):** Added `acme_qk_norm_rope_kv_append_packed` (`23` params, reads packed `[batch, q_width + 2*kv_width]` and writes contiguous Q + KV cache) and `acme_swiglu_packed_f16` (`4` params, `float4`/`uint2` reading `[batch, 2*ffn_len]`), reducing per-layer prefill GEMMs and redundant `x_f16` reads (`5 → 2` GEMMs + pre-warmed fused shapes).
  3. **Cached `cuBLASLt` layouts & faster `dequant_f16` (`src/gpu_cuda/device.rs`, `cuda/prefill_gemm.cu`, `src/gpu_cuda/session.rs`):** Cached `(a_desc, b_desc, c_desc)` per `(m, n, k)` inside `CudaCublasLt` (destroyed cleanly in `Drop`, saving 672 layout FFI calls per prefill); upgraded `acme_dequant_f16_q4_k` to 128-bit `uint4` `__ldg` headers + `acme_q4k_scale_min_words`, `acme_dequant_f16_q6_k` to 4-byte aligned `uint32_t` `__ldg` (no `uint2`/`uint4` on `Q6_K`), and smart `block_x=128` for `in_dim == 1024`.
  4. **Colab notebook ([`acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb)):** Updated Cell 4 `[A]` banner to `v0.10.6`, added a 1-shot warmup run before Cell 7 timing, and added `llama-bench` fair-depth `kv=f16 -d 512`.
- **Colab T4 run (`cfd24b0`) & 2 bugs diagnosed:**
  - *Raw throughput (beat `llama.cpp` even on `pp2048 q8`!):* `kv=f16 pp512/tg128` **`14,537.7 / 272.1`** (`+27.1%` pp vs `llama.cpp` `11,436.7`, fair-depth `-d 512`: `272.2`), `kv=q8 pp512/tg128` **`13,734.5 / 270.7`** (`+39.9%` pp / `+5.6%` `-d 512`), `kv=q8 pp2048/tg128` **`9,432.6 / 242.6`** (**`+4.7%` pp vs `llama.cpp` `9,006.2`**, **`+8.6%` `-d 2048` `223.4`**), `KVBits r=64` `1,796.5 / 131.2`.
  - *2 bugs caught on hardware (fixed in `v0.10.7`):*
    1. `union { float sS[4][16][36]; half sP[4][16][40]; } sWork` placed `[4]` **inside** the union so warps 1/2/3 overwrote warps 0/1's `sS`; plus per-lane `full_causal_tile` diverged before `__shfl_xor_sync` → dropped N-gram accept rate from `100%` → `63.9%` (`K=4`) and `94.1%` → `45.9%` (`K=8`).
    2. `CudaCublasLt` cached layouts (`a_desc/b_desc/c_desc`) caused `SIGSEGV` in `tests/cuda_parity.rs` (`[D]`).

---

### `v0.10.7` — Hotfix: Per-Warp `sWork[4]` FA2 Union, Warp-Uniform Causal Path & Safe `cuBLASLt` Layout Lifecycle
- **Fixes implemented (`6` `.cu` modules, keeping `60` CUDA kernels & all `v0.10.6` speedups):**
  1. **Per-warp SMEM union isolation (`cuda/flash_attn.cu`):** Changed `union { float sS[4][16][36]; half sP[4][16][40]; } sWork` → `union { float sS[16][36]; half sP[16][40]; } sWork[4]` (`sWork[sg].sS` / `sWork[sg].sP`), keeping `17.5 KB` SMEM and zero bank conflicts while eliminating 100% of cross-warp races.
  2. **Warp-uniform `all_causal` (`cuda/flash_attn.cu`):** Replaced per-lane `full_causal_tile` with `const bool all_causal = __all_sync(ACME_FULL_WARP_MASK, row_valid && (tile_len == 32u) && (k0 + 31u <= my_pos));` so all 32 lanes execute `__shfl_xor_sync` uniformly on diagonal/tail tiles.
  3. **Safe `cuBLASLt` layout lifecycle & `CudaGraphExec::drop` context bind (`src/gpu_cuda/device.rs`):** Restored per-call `a_desc`/`b_desc`/`c_desc` create/destroy (keeping `algo_cache` heuristic caching as in `v0.10.5`'s `6/6` PASS run) and added `cuCtxSetCurrent(self._ctx.ctx)` before `cuGraphExecDestroy` in `Drop for CudaGraphExec`.
  4. **Colab notebook ([`acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb)):** Updated Cell 4 `[A]` banner to `v0.10.7` and bumped Cell 7 warmup to `--tokens 32`.
- **Measured on Google Colab NVIDIA Tesla T4 (`Qwen3-0.6B Q4_K_M`, `b0c94c5`, `6/6` `cuda_parity` PASS in `2.33s`, `1-cos = 3.38e-10` on `kv=f16` / `1.47e-8` on `kv=q8`, zero `SIGSEGV`):**

| Configuration (`Qwen3-0.6B Q4_K_M`) | Prefill (`tok/s`) | Decode (`tok/s`) | Comparison / Notes |
|---|---:|---:|---|
| **`Auto cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`)** | **`12,951.6`** | **`261.6`** | **`+28.8%` pp vs `llama.cpp` (`10,056.9`)**, **`+4.3%` fair-depth tg vs `-d 512` (`250.8`)** (`load=342.0 ms`) |
| **`cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`)** | **`12,785.6`** | **`263.0`** | **`+27.1%` pp**, **`+4.9%` fair-depth tg vs `-d 512` (`250.8`)** (`load=347.4 ms`) |
| `Auto + No-Graphs` (`kv=q8`, `pp512/tg128`) | `12,668.7` | `258.7` | `load=367.4 ms` |
| `MMQ + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `3,364.7` | `263.0` | `load=533.0 ms` |
| `Auto + Split-K-16 + Graphs` (`kv=f16`, `pp512/tg128`) | `9,931.6` | `253.2` | Transient Colab GPU throttle (`load=713.1 ms` vs `342 ms`); non-throttled `kv=f16` peak remains `12,613.8 / 264.3` from `v0.10.5` |
| **`Auto 1-Pass pp2048 + Reg-WMMA FA2` (`kv=q8`, `pp2048`)** | **`8,502.9`** | **`229.6`** | **`+6.0%` pp vs `v0.10.5` (`8,019.2`)**, **`96.1%` of `llama.cpp` (`8,847.9`, ~`9.4 ms` delta)**, **`+5.4%` fair-depth tg vs `-d 2048` (`217.8`)** |
| `--draft-ngram 3` (`K=4`, `96.0%` accept, `hits=26 misses=6 drafted=101 accepted=97`) | `12,452.5` | `370.4` | — |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** (`K=8`, `90.8%` accept, `hits=15 misses=6 drafted=119 accepted=108`) | `12,403.9` | **`425.5`** | **`1.70×` `llama.cpp -d 512` (`250.8`)** / **`1.52×` `-d 0` (`279.1`)** |
| **`KVBits r=64`** (`ctx=2304`, `4.4 MB` KV, `56.9×`, calibrated `75.8s`, `load=807.6 ms`, `rss=1225 MB`) | **`1,715.4`** | **`128.0`** | Cuts KV `157.5 → 4.4 MB` (`v0.10.5` peak: `1,757.8 / 130.8`) |
| *`llama.cpp` CUDA (`kv=q8_0` / `f16` `pp512`, `q8_0` `pp2048`, `-d 0`)* | `10,056.9` / `11,217.4` / `8,847.9` | `279.1` / `284.0` / `276.7` | Default `llama-bench` (empty KV) |
| *`llama.cpp` CUDA fair-depth (`kv=q8_0 -d 512`, `kv=f16 -d 512`, `kv=q8_0 -d 2048`)* | — | **`250.8`** / **`269.2`** / **`217.8`** | **ACME wins both `kv=q8` fair-depth decode points** |

- **`v0.10.7` Summary:** Both **`v0.10.6` regressions are 100% resolved** (`6/6` `cuda_parity` PASS in `2.33s`, zero `SIGSEGV`; N-gram accept rate restored `63.9%/45.9% → 96.0%/90.8%`). `kv=q8 pp512` set a new verified record at **`12,951.6 tok/s` (`+28.8%`)**, `pp2048` narrowed the gap vs. `llama.cpp` from `10.4%` down to **`3.9%` (~`9.4 ms`)**, and **`KVBits r=64`** verified cleanly at **`1,715.4 / 128.0 tok/s`** (`4.4 MB` KV, `56.9×`). *(The `kv=f16` row hit a transient Colab clock throttle at `load=713.1 ms`; non-throttled `v0.10.5` `kv=f16` peak remains `12,613.8 / 264.3`.)*

---

### `v0.10.8` — LPT WMMA FA2, FP16 Intermediates (`QKV`/`Gate+Up`), Direct-F16 Attention & 4× Unrolled `sKV`
- **Changes implemented (`6` `.cu` modules, `60 → 63` CUDA kernels) targeting the final `~9.4 ms` (`3.9%`) `pp2048` gap vs. `llama.cpp` CUDA:**
  1. **Hardware `F2FP` FP16×2 pack/unpack (`cuda/common.cuh`):** Switched `acme_unpack_f16x2` / `acme_pack_f16x2` to `__half22float2` / `__floats2half2_rn` via strict-aliasing-safe union (no C++17 `if constexpr`).
  2. **LPT WMMA FlashAttention-2 + Direct FP16 `Q`/`O` + 2×4 unrolled `sKV` lookahead (`cuda/flash_attn.cu`):** Added `acme_flash_attn_prefill_f16` (`17` params, `__launch_bounds__(128, 3)`, keeping `acme_flash_attn_prefill` at `16` params and preserving `v0.10.7` `sWork[4]` + warp-uniform `all_causal`). Added **LPT (Longest Processing Time First)** block scheduling (`t_tile = (gridDim.y - 1u) - blockIdx.y`) to launch heaviest causal tiles first and shrink tail-wave SM idle time; direct `uint2` `Q` staging when `q_is_f16 != 0`; 2×4 unrolled `__ldg` lookahead for full `tile_len == 32` `Q8_G` and `F16` K/V tiles; direct `uint2` FP16 output writes (`OUT_F16=true`).
  3. **FP16-input fused `QKV` & `Gate+Up` kernels (`cuda/ops.cu`):** Added `acme_qk_norm_rope_kv_append_packed_f16` (`24` params, QK-norm/IEEE `f64` RoPE in FP32, FP16 or FP32 `Q` output, zero-conversion `uint2` `V` copy for `kv=f16`) and `acme_swiglu_packed_f16_in` (`4` params, `uint2` `__ldg` → `acme_silu(g)*u` → `uint2` FP16).
  4. **`cuBLASLt` FP16 output & `dequant_f16` occupancy (`src/gpu_cuda/device.rs`, `src/gpu_cuda/session.rs`, `cuda/prefill_gemm.cu`):** Added `gemm_f16_nt_to_f16` (`CUDA_R_16F`) alongside `gemm_f16_nt_to_f32` (`CUDA_R_32F`) keyed by `CublasAlgoKey = (m, n, k, out_dtype)` (keeping safe per-call layout create/destroy); pre-warmed fused shapes with `to_f16`; wired `launch_linear_with_f16(..., attn_emitted_f16)` (`ACME_CUDA_FP16_INTER=0` disables FP16 intermediates for debugging). Added `__launch_bounds__(256, 4)` on `acme_dequant_f16_{q4_k,q6_k}` (keeping `Q6_K` strictly 4-byte aligned `uint32_t` loads) and switched `block_x=128` whenever `n_work` is a multiple of `128` (fixing wasted threads on `ffn_down` `in_dim=3072`).
  5. **Colab notebook ([`acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb)):** Updated Cell 4 `[A]` banner to `v0.10.8`.
- **Measured on Google Colab NVIDIA Tesla T4 (`Qwen3-0.6B Q4_K_M`, `1ea90bd`, `6/6` `cuda_parity` PASS in `2.40s`, `1-cos = 3.38e-10` on `kv=f16` / `2.56e-11` on `kv=q8` `cuBLASLt` / `1.47e-8` on `No-SplitK`):**

| Configuration (`Qwen3-0.6B Q4_K_M`) | Prefill (`tok/s`) | Decode (`tok/s`) | Comparison / Notes |
|---|---:|---:|---|
| **`Auto + No-Graphs` (`kv=q8`, `pp512/tg128`)** | **`14,686.0`** | `263.7` | **`+46.2%` pp vs `llama.cpp` (`10,041.8`)**, **`+3.7%` fair-depth tg vs `-d 512` (`254.2`)** |
| **`cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`)** | **`14,676.0`** | **`265.3`** | **`+46.1%` pp**, **`+4.4%` fair-depth tg vs `-d 512` (`254.2`)** (`load=374.4 ms`) |
| `Auto cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `14,667.1` | `244.5` | First timed row (`load=387.9 ms`) |
| `MMQ + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `3,102.6` | `258.3` | `load=1275.1 ms` |
| **`Auto + Split-K-16 + Graphs` (`kv=f16`, `pp512/tg128`)** | **`14,596.5`** | **`265.0`** | **New record `+29.3%` pp vs `llama.cpp` (`11,286.3`)**, `+15.7%` vs `v0.10.5` (`97.5%` `-d 512`) |
| **`Auto 1-Pass pp2048 + Reg-WMMA FA2` (`kv=q8`, `pp2048`)** | **`8,563.5`** | **`229.8`** | **`+0.7%` vs `v0.10.7`**, **`95.8%` of `llama.cpp` (`8,934.9`, ~`9.9 ms` delta)**, **`+3.8%` fair-depth tg vs `-d 2048` (`221.3`)** |
| `--draft-ngram 3` (`K=4`, **`100.0%`** accept) | `14,358.8` | `390.7` | `+5.5%` decode vs `v0.10.7` (`370.4`) |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** (`K=8`, **`94.1%`** accept) | `14,227.0` | **`444.9`** | **`1.75×` `llama.cpp -d 512` (`254.2`)** / **`1.58×` `-d 0` (`282.1`)** |
| **`KVBits r=64`** (`ctx=2304`, `4.4 MB` KV, `56.9×`, calibrated `77.9s`, `load=524.5 ms`, `rss=1226 MB`) | **`1,757.0`** | **`131.0`** | **New `KVBits` decode peak** (cuts KV `157.5 → 4.4 MB`) |
| *`llama.cpp` CUDA (`kv=q8_0` / `f16` `pp512`, `q8_0` `pp2048`, `-d 0`)* | `10,041.8` / `11,286.3` / `8,934.9` | `282.1` / `287.0` / `279.6` | Default `llama-bench` (empty KV) |
| *`llama.cpp` CUDA fair-depth (`kv=q8_0 -d 512`, `kv=f16 -d 512`, `kv=q8_0 -d 2048`)* | — | **`254.2`** / **`271.9`** / **`221.3`** | **ACME wins both `kv=q8` fair-depth decode points** |

- **`v0.10.8` Summary & `v0.10.9` Diagnosis:** **`pp512` surged to all-time records** (`kv=q8`: **`14,686.0 tok/s`, `+46.2%`**; `kv=f16`: **`14,596.5 tok/s`, `+29.3%`**), `6/6` `cuda_parity` PASS in `2.40s`, N-gram restored to **`100%/94.1%` (`444.9 tok/s`, `1.75×`)**, and `KVBits` hit a new decode peak **`131.0 tok/s`**. Yet `pp2048` only moved `+0.7%` (`8,502.9 → 8,563.5 tok/s`, ~`9.9 ms` behind `llama.cpp`) despite `+13%` faster linear layers at `pp512` — **primary suspect is register spilling inside `acme_flash_attn_prefill_f16` from `__launch_bounds__(128, 3)` combined with ~24 extra live registers in the 2×4 unrolled `sKV` lookahead**, which dominates `pp2048`. Next (`v0.10.9`): inspect `ptxas --verbose` register/spill stats and revert the 2×4 lookahead to a lean `sKV` load to eliminate local-memory spills and lock in **6/6 fair-depth wins**.

---

### `v0.10.9` — Zero-Spill LPT WMMA FA2 & `ptxas -v` Colab Diagnostics
- **Changes implemented (`cuda/flash_attn.cu`, keeping all `63` CUDA kernels & `v0.10.8` FP16 intermediates):**
  1. **Register slimming in `flash_attn_prefill_wmma` (`cuda/flash_attn.cu`):**
     - Relaxed `acme_flash_attn_prefill_f16` from `__launch_bounds__(128, 3)` → **`__launch_bounds__(128, 2)`** (intentionally leaving `acme_flash_attn_prefill` uncapped because its fallback for `head_dim > 128` launches 256 threads).
     - **In-place online softmax (`-32` regs/thread):** Merged `raw[16]`/`sc_v[16]`/`p_v[16]` into a single `float v[16]` array (preserving warp-uniform `all_causal` and per-warp `sWork[4]`).
     - **Single `fragK` / `fragV` reuse (`-8` regs/thread):** Sequentially load and issue MMA for `0` and `16` halves instead of keeping `fragK0`/`fragK1` and `fragV0`/`fragV1` live together.
     - **2-tile batched `accO` rescale before `P×V` (`-8..16` regs, `-50%` warp barriers):** Moved `accO` rescaling outside the `P×V` loop, reusing `sWork[sg].sS` (`ldm=36`, side-by-side tiles `0..15` and `16..31`).
     - **Lean pointer-strided `sKV` load (`-18` regs/thread):** Replaced the 2×4 unrolled lookahead (`4×int + 4×float + 4×float4` live) with an 8-iteration strided loop `for (jt = sg; jt < 32; jt += 4)` for both `fast_q8_128` and `fast_f16_128` on full `tile_len == 32` tiles.
  2. **`ptxas -v` diagnostics in Colab ([`acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb)):** Cell 3 prints exact register, shared memory, and local-memory spill counts for `acme_flash_attn_prefill*` after building; updated Cell 4 `[A]` banner to `v0.10.9`.
- **Measured `ptxas -v` report (`sm_75`, Colab Cell 3):**
  - `acme_flash_attn_prefill`: `94` regs, `1` barrier, `34,304 B` smem, **`512 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**
  - `acme_flash_attn_prefill_f16`: `125` regs, `1` barrier, `17,920 B` smem, **`512 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**
  - `_Z23flash_attn_prefill_wmmaILb0/1EE...`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**
- **Measured on Google Colab NVIDIA Tesla T4 (`Qwen3-0.6B Q4_K_M`, `8aa2a7c`, `6/6` `cuda_parity` PASS in `2.49s`, `1-cos = 3.38e-10` on `kv=f16` / `2.56e-11` on `kv=q8` `cuBLASLt` / `1.47e-8` on `No-SplitK`):**

| Configuration (`Qwen3-0.6B Q4_K_M`) | Prefill (`tok/s`) | Decode (`tok/s`) | Comparison / Notes |
|---|---:|---:|---|
| `Auto cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | **`14,175.5`** | `217.6` | **`+43.2%` pp vs `llama.cpp` (`9,898.0`)** (first timed row, `load=448.1 ms`) |
| **`cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`)** | **`14,130.9`** | **`257.0`** | **`+42.8%` pp**, **`+3.0%` fair-depth tg vs `-d 512` (`249.5`)** (`load=393.1 ms`) |
| `Auto + No-Graphs` (`kv=q8`, `pp512/tg128`) | `14,033.2` | `254.0` | `+41.8%` pp, `+1.8%` fair-depth tg (`load=369.0 ms`) |
| `MMQ + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `3,378.5` | `250.3` | `load=786.2 ms` |
| **`Auto + Split-K-16 + Graphs` (`kv=f16`, `pp512/tg128`)** | **`13,826.7`** | **`254.1`** | **`+30.8%` pp vs `llama.cpp` (`10,573.3`)**, `96.3%` `-d 512` (`264.0`, `load=569.0 ms`) |
| **`Auto 1-Pass pp2048 + Reg-WMMA FA2` (`kv=q8`, `pp2048/tg128`)** | **`8,244.7`** | **`222.6`** | **`95.8%` of `llama.cpp` (`8,608.1`, ~`10.5 ms` delta)**, **`+5.7%` fair-depth tg vs `-d 2048` (`210.6`)** |
| `--draft-ngram 3` (`K=4`, **`100.0%`** accept, `hits=25 misses=3 drafted=100 accepted=100`) | `13,276.1` | `382.3` | — |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** (`K=8`, **`94.1%`** accept, `hits=15 misses=3 drafted=118 accepted=111`) | `13,411.8` | **`431.4`** | **`1.73×` `llama.cpp -d 512` (`249.5`)** / **`1.56×` `-d 0` (`277.3`)** |
| **`KVBits r=64`** (`ctx=2304`, `4.4 MB` KV, `56.9×`, calibrated `82.1s`, `load=703.9 ms`, `rss=1226 MB`) | **`1,739.0`** | **`129.0`** | Cuts KV `157.5 → 4.4 MB` (`v0.10.8` peak: `1,757.0 / 131.0`) |
| *`llama.cpp` CUDA (`kv=q8_0` / `f16` `pp512`, `q8_0` `pp2048`, `-d 0`)* | `9,898.0` / `10,573.3` / `8,608.1` | `277.3` / `281.2` / `274.5` | Default `llama-bench` (empty KV; shared T4 clock `-1.4% to -6.3%` vs `v0.10.8`) |
| *`llama.cpp` CUDA fair-depth (`kv=q8_0 -d 512`, `kv=f16 -d 512`, `kv=q8_0 -d 2048`)* | — | **`249.5`** / **`264.0`** / **`210.6`** | **ACME wins both `kv=q8` fair-depth decode points** |

- **`v0.10.9` Summary & Smoking-Gun Root Cause for `v0.10.10`:** Cell 3 `ptxas -v` **proved exactly why `pp2048` remained at `95.8%`** — not register spill stores/loads (`0 bytes`), but a **`512 bytes stack frame` (`256 + 256 = 512 B` exact match)** in both `acme_flash_attn_prefill` and `acme_flash_attn_prefill_f16`: `fragQ[8]` (`256 B`) and `accO[8]` (`256 B`) were placed on the **local-memory stack** because `n_d_tiles = head_dim >> 4u` is a runtime variable (preventing `#pragma unroll` and register promotion) combined with `__noinline__` on `flash_attn_prefill_wmma`. Exact **`v0.10.10`** fix: template `template <bool OUT_F16, uint32_t HEAD_DIM>` (`constexpr uint32_t N_D_TILES = HEAD_DIM >> 4u;`, `#pragma unroll` on every `td` loop) and change `__noinline__` → **`__forceinline__`** to hit **`0 bytes stack frame`** and push `pp2048` past **`llama.cpp` (6/6 fair-depth wins)**. *(Non-throttled absolute peaks remain `v0.10.8`: `14,686.0 / 265.3`, `14,596.5 / 265.0`, `8,563.5 / 229.8`, `KVBits 1,757.0 / 131.0`.)*

---

### `v0.10.10` — Zero-Stack-Frame WMMA FA2 (`template <bool OUT_F16, uint32_t HEAD_DIM>` + `__forceinline__` + Union SMEM)
- **Changes implemented (`cuda/flash_attn.cu`, keeping all `63` CUDA kernels & exact 16/17-param `extern "C"` ABIs):**
  1. **Compile-time `HEAD_DIM` template & `#pragma unroll` across all 9 `td` loops:** Changed `flash_attn_prefill_wmma<OUT_F16>` → `flash_attn_prefill_wmma<OUT_F16, HEAD_DIM>` (`128u` / `64u`) with `static constexpr uint32_t N_D_TILES = HEAD_DIM >> 4u;`, `D_SHIFT`, `D_MASK`, statically sized `fragQ[N_D_TILES]` / `accO[N_D_TILES]`, and `#pragma unroll` on every `td` loop (plain `if` rather than `if constexpr` to remain C++14/17 compatible under `nvcc`).
  2. **`__noinline__` → `__forceinline__`:** Eliminates the call-frame boundary inside `acme_flash_attn_prefill_f16` and `acme_flash_attn_prefill` so `fragQ`/`accO` promote cleanly into registers instead of occupying `512 B` of local-memory stack.
  3. **Shared SMEM via `AcmeFa2WmmaSmem` & `AcmeFa2PrefillSmem` union:** Declares `__shared__` once at each kernel entry and passes it by reference — preventing SMEM duplication between `128u`/`64u` instantiations and halving `acme_flash_attn_prefill` SMEM (`34,304 → 17,920 B`) by aliasing with the fallback `sK`/`sV`.
  4. **Colab notebook ([`acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb)):** Updated Cell 4 `[A]` banner to `v0.10.10 Zero-Stack-Frame LPT-FA2` (keeping the Cell 3 `ptxas -v` report to confirm **`0 bytes stack frame`**).
- **Measured `ptxas -v` report (`sm_75`, Colab Cell 3):**
  - `acme_flash_attn_prefill`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**, `218` regs, `1` barrier, **`17,920 bytes smem`** *(down from `34,304 B`)*
  - `acme_flash_attn_prefill_f16`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**, `217` regs, `1` barrier, **`17,920 bytes smem`**
- **Measured on Google Colab NVIDIA Tesla T4 (`Qwen3-0.6B Q4_K_M`, `ea538a6`, `6/6` `cuda_parity` PASS in `2.37s`, `1-cos = 3.38e-10` on `kv=f16` / `2.56e-11` on `kv=q8` `cuBLASLt` / `1.47e-8` on `No-SplitK`):**

| Configuration (`Qwen3-0.6B Q4_K_M`) | Prefill (`tok/s`) | Decode (`tok/s`) | Comparison / Notes |
|---|---:|---:|---|
| **`cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`)** | **`18,458.4`** | **`259.2`** | **New record `+84.2%` (`1.84×`) pp**, **`+2.5%` fair-depth tg vs `-d 512` (`252.8`)** (`load=366.4 ms`) |
| `Auto + No-Graphs` (`kv=q8`, `pp512/tg128`) | **`17,743.1`** | `259.9` | `+77.1%` pp, **`+2.8%` fair-depth tg** (`load=471.1 ms`) |
| `Auto cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `16,722.0` | `244.0` | `+66.9%` pp (first timed row, `load=578.1 ms`) |
| `MMQ + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `3,035.5` | **`263.5`** | **`+4.2%` fair-depth tg** (`load=746.1 ms`) |
| **`Auto + Split-K-16 + Graphs` (`kv=f16`, `pp512/tg128`)** | **`18,227.0`** | **`259.4`** | **New record `+63.8%` (`1.64×`) pp vs `llama.cpp` (`11,130.0`)**, `96.9%` `-d 512` (`267.6`, `load=569.8 ms`) |
| **`Auto 1-Pass pp2048 + Zero-Stack-Frame WMMA FA2` (`kv=q8`, `pp2048/tg128`)** | **`16,162.7`** | **`225.0`** | **`+96.0%` vs `v0.10.9` / `+84.5%` (`1.85×`) vs `llama.cpp` (`8,759.9`)**, **`+4.4%` fair-depth tg vs `-d 2048` (`215.6`)** (`0.13 s` prefill) |
| `--draft-ngram 3` (`K=4`, **`100.0%`** accept, `hits=25 misses=3 drafted=100 accepted=100`) | `16,094.7` | `379.0` | — |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** (`K=8`, **`94.1%`** accept, `hits=15 misses=3 drafted=118 accepted=111`) | `17,506.8` | **`415.0`** | **`1.64×` `llama.cpp -d 512` (`252.8`)** / **`1.49×` `-d 0` (`278.8`)** |
| **`KVBits r=64`** (`ctx=2304`, `4.4 MB` KV, `56.9×`, calibrated `78.3s`, `load=535.5 ms`, `rss=1226 MB`) | **`1,753.2`** | **`128.6`** | Cuts KV `157.5 → 4.4 MB` (`v0.10.8` decode peak: `131.0`) |
| *`llama.cpp` CUDA (`kv=q8_0` / `f16` `pp512`, `q8_0` `pp2048`, `-d 0`)* | `10,020.9` / `11,130.0` / `8,759.9` | `278.8` / `282.6` / `277.2` | Default `llama-bench` (empty KV) |
| *`llama.cpp` CUDA fair-depth (`kv=q8_0 -d 512`, `kv=f16 -d 512`, `kv=q8_0 -d 2048`)* | — | **`252.8`** / **`267.6`** / **`215.6`** | **ACME sweeps 6/6 fair-depth targets (all 3 prefills + 2 `q8` decodes + N-gram)** |

- **`v0.10.10` Summary:** The `v0.10.9` `ptxas -v` **`512 bytes stack frame`** hypothesis was dead-on — templating `HEAD_DIM` + `#pragma unroll` + `__forceinline__` brought **`acme_flash_attn_prefill*` straight to `0 bytes stack frame, 0 bytes spill`**, nearly doubling **`pp2048` (`8,244.7 → 16,162.7 tok/s`, `+84.5%` / `1.85×` vs `llama.cpp`)**, pushing **`pp512 q8` to `18,458.4 tok/s` (`+84.2%`)** and **`pp512 f16` to `18,227.0 tok/s` (`+63.8%`)**, and achieving a **clean 6/6 fair-depth sweep** with **`6/6` `cuda_parity` PASS (`2.37s`)**.

---

### `v0.11.0` — Production Hardening: Bounded HTTP Worker Pool, Protocol Guards & Prometheus `acme_*` Histograms
- **Changes implemented (preserving `0` proc-macro crates and `0` new dependencies):**
  1. **Bounded HTTP/1.1 worker pool & admission control (`src/server/http.rs`, `src/server/routes.rs`, `src/main.rs`):** Replaced unbounded per-connection `thread::spawn` with a bounded `sync_channel` + fixed `acme-http-worker-*` pool and CLI flags `--max-connections` (default `64`), `--http-workers` (`0` = auto `4..=64`), `--write-timeout-ms` (`30000 ms` for slow SSE clients). Saturation immediately returns `503 Service Unavailable` + `Retry-After: 1` (`server_overloaded` / `queue_full`) without spawning a thread.
  2. **HTTP protocol hardening (`src/server/http.rs`):** Strict `HTTP/1.x` request-line validation (`400`), `501 unsupported_transfer_encoding` for `Transfer-Encoding` request bodies, and `400 ambiguous_body_length` rejecting simultaneous `Transfer-Encoding` + `Content-Length` (request smuggling). Exposed `connections_active` / `connections_max` on `GET /health`.
  3. **Lock-free Prometheus histograms & `acme_*` prefix (`src/server/metrics.rs`, `src/server/scheduler.rs`):** Renamed all `minimind_*` metrics to **`acme_*`** (`owned_by: "acme-engine"`, thread `"acme-scheduler"`), added zero-lock/zero-alloc `AtomicHistogram` for **`acme_ttft_ms`**, **`acme_tpot_ms`**, and **`acme_queue_wait_ms`**, plus `acme_http_connections_{active,max,rejected_total}` and `acme_queue_rejected_total`.
  4. **Hardening test suite & CI `--release` gate (`tests/server_hardening.rs`, `tests/server_api.rs`, `.github/workflows/ci.yml`):** Added 5 integration tests (connection limit `503` + recovery, slow-client read timeout, chunked/smuggling/malformed HTTP, TTFT/TPOT/queue_wait histograms, deterministic JSON & GGUF fuzz) plus a Linux **`Run release tests`** CI step.
  5. **Accurate positioning & deployment guidance (`README.md`, `README.vi.md`, `llms.txt`, `Cargo.toml`):** Updated description to *"Zero Proc-Macro, Minimal-Dependency Rust + Native GPU Kernels"* and added reverse-proxy TLS/rate-limit guidance (Nginx / Caddy / Cloudflare).

---

### `v0.11.1` — Patch: RFC 7230 §6.6 HTTP Error Half-Close & Green ARM64/Release CI
- **Changes packaged (`c678457`, `660be15`):**
  1. **Coalesced HTTP response writes & graceful half-close (`src/server/http.rs`, `tests/server_hardening.rs`):** Assembled headers + body into a single buffer written in one `write_all` syscall inside `HttpResponse::write_to`, and added `finish_error_response` (`Shutdown::Write` + bounded `64 KiB` / `50 ms` drain) after early error responses to prevent Linux `TCP RST` from dropping `header_too_large` bodies (caught by the new `Run release tests` CI gate).
  2. **Linux CI ARM64 target fix (`.github/workflows/ci.yml`):** Added `rustup target add aarch64-unknown-linux-gnu` before `Clippy (aarch64-unknown-linux-gnu)` for the pinned `1.97.0` minimal toolchain, bringing Linux & Windows CI 100% green (run `52958825292`: `linux 2m31s`, `windows 2m38s`).

---

### `v0.11.2` — Reproducible Multi-Run Benchmarks (`--runs N`, `TTFT/TPOT/P95/P99` JSON) & Concurrent `1/4/8` Client Serving Harness
- **Changes implemented (preserving `0` proc-macro crates and `0` new dependencies):**
  1. **Multi-run statistical benchmarks & JSON export (`src/bench.rs`, `src/main.rs`):** Added `StatSummary` (`mean`, `std`, `min`, `p50`, `p95`, `p99`, `max`), `BenchSummary`, `run_bench_multi`, `write_bench_json`, and CLI flags **`--runs <n>`**, **`--warmup <n>`**, **`--json-out <path>`** to `acme-engine bench` (capturing per-token `TPOT`, `TTFT`, `prefill`/`decode` `mean ± std`, and UTF-8 no-BOM JSON with `raw_runs`).
  2. **Pure-stdlib concurrent serving harness ([`tools/bench_serve.py`](../tools/bench_serve.py)):** Benchmarks streaming SSE at **`1/4/8` concurrent clients** (configurable `--concurrency`), prints Markdown tables with `Agg tok/s`, `Req/s`, `503`, `TTFT/TPOT mean±std (p50/p95/p99 ms)`, `E2E p95`, captures Prometheus `/metrics` deltas, and provides **`--compare bench_acme.json bench_llama.json`** against `llama-server`.
  3. **Integration tests & Colab extension ([`tests/bench_repro.rs`](../tests/bench_repro.rs), [`acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb)):** Added `bench_multi_run_computes_stats_and_writes_valid_json`, end-to-end verified `tools/bench_serve.py` against live `acme-engine serve`, and appended optional **Cell 10** for `bench --runs 5`, `serve 1/4/8` client load, and `Qwen3-4B-Q4_K_M` on Colab T4.
- **Measured `ptxas -v` report (`sm_75`, Colab Cell 3):**
  - `acme_flash_attn_prefill`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**, `218` regs, `1` barrier, **`17,920 bytes smem`**
  - `acme_flash_attn_prefill_f16`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**, `217` regs, `1` barrier, **`17,920 bytes smem`**
- **Measured on Google Colab NVIDIA Tesla T4 (`Qwen3-0.6B Q4_K_M`, `93c68e9`, `6/6` `cuda_parity` PASS in `3.06s`, `1-cos = 3.38e-10` on `kv=f16` / `2.56e-11` on `kv=q8` `cuBLASLt` / `1.47e-8` on `No-SplitK`):**

| Configuration (`Qwen3-0.6B Q4_K_M`) | Prefill (`tok/s`) | Decode (`tok/s`) | Latency `TTFT` / `TPOT (p50/p95/p99 ms)` | Comparison / Notes |
|---|---:|---:|---|---|
| **`Auto cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`)** | **`19,299.6`** | `241.6` | `26.9` / `4.14 (3.72/6.46/10.01)` | **Record `+96.0%` (`1.96×`) pp** vs `9,845.0` (`load=493.5 ms`) |
| **`Auto + No-Graphs` (`kv=q8`, `pp512/tg128`)** | **`18,487.8`** | **`264.7`** | `28.0` / `3.78 (3.76/3.94/4.02)` | `+87.8%` pp, **`+4.1%` fair-depth tg vs `-d 512` (`254.3`)** (`load=384.1 ms`) |
| **`cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`)** | **`18,381.8`** | **`264.2`** | `28.2` / `3.78 (3.76/3.97/4.14)` | `+86.7%` pp, **`+3.9%` fair-depth tg vs `-d 512` (`254.3`)** (`load=587.7 ms`) |
| `MMQ + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `3,527.5` | `147.4` | `145.5` / `6.78 (5.57/12.01/14.17)` | Transient T4 throttle on this row (`load=680.8 ms`) |
| **`Auto + Split-K-16 + Graphs` (`kv=f16`, `pp512/tg128`)** | **`18,260.5`** | **`266.6`** | `28.3` / `3.75 (3.75/3.92/3.93)` | **Record `+60.2%` (`1.60×`) pp** & **FIRST-EVER `kv=f16 -d 512` win (`+0.1%` vs `266.4`)** |
| **`Auto 1-Pass pp2048 + Zero-Stack-Frame WMMA FA2` (`kv=q8`, `pp2048/tg128`)** | **`16,372.5`** | **`229.9`** | `125.4` / `4.35 (4.33/4.46/4.70)` | **Record `+83.1%` (`1.83×`) pp** vs `8,944.2`, **`+4.3%` fair-depth tg vs `-d 2048` (`220.4`)** |
| `--draft-ngram 3` (`K=4`, **`100.0%`** accept, `hits=25 misses=3 drafted=100 accepted=100`) | `17,631.3` | `385.3` | — | — |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** (`K=8`, **`94.1%`** accept, `hits=15 misses=3 drafted=118 accepted=111`) | `13,563.8` | **`448.6`** | — | **`1.76×` `llama.cpp -d 512` (`254.3`)** / **`1.64×` `-d 0` (`273.5`)** |
| **`KVBits r=64`** (`ctx=2304`, `4.4 MB` KV, `56.9×`, calibrated `81.3s`, `load=562.9 ms`, `rss=1226 MB`) | **`1,775.1`** | **`131.7`** | `1154.0` / `7.59 (7.57/7.74/8.26)` | **All-time `KVBits` prefill & decode record** (`157.5 → 4.4 MB`) |
| *`llama.cpp` CUDA (`kv=q8_0` / `f16` `pp512`, `q8_0` `pp2048`, `-d 0`)* | `9,845.0` / `11,398.5` / `8,944.2` | `273.5` / `289.2` / `281.6` | — | Default `llama-bench` (empty KV) |
| *`llama.cpp` CUDA fair-depth (`kv=q8_0 -d 512`, `kv=f16 -d 512`, `kv=q8_0 -d 2048`)* | — | **`254.3`** / **`266.4`** / **`220.4`** | — | **ACME sweeps 7/7 fair-depth targets** |

- **`v0.11.2` Summary:** Beyond adding reproducible multi-run statistics and `TTFT`/`TPOT` `p50/p95/p99` telemetry, the live Colab T4 run confirmed ultra-tight tail latency (**`tpot p99 = 3.93 ms`** on `kv=f16`, **`4.02 ms`** on `kv=q8`, **`4.70 ms`** on `pp2048`) and delivered a **complete 7/7 fair-depth sweep** (including ACME Engine's first-ever `kv=f16 -d 512` decode win: `266.6` vs `266.4 tok/s`, **`19,299.6`** `pp512 q8`, **`16,372.5`** `pp2048`, and **`1,775.1 / 131.7`** `KVBits r=64`).

- **Multi-run statistical & concurrent serving verification (`Cell 10`, `Qwen3-0.6B-Q4_K_M`, `kv=q8`):**
  - **`bench --runs 5 --warmup 1`** (`pp512/tg128`, `load=1695.3 ms`, `rss=1198 MB`, `kv=126.0 MB`):
    - Prefill: **`17,856.3 ± 974.8 tok/s`** (`p50=18,275.9`, `min=16,123.9`, `max=18,439.9` — **`+81.4%` / `1.81×`** vs `llama.cpp` `9,845.0`)
    - Decode: **`261.3 ± 3.5 tok/s`** (`p50=262.7`, `min=255.1`, `max=263.0` — **`+2.8%`** vs `llama.cpp -d 512` `254.3`; even `min=255.1` beats `254.3` on 5/5 runs)
    - `TTFT`: **`29.0 ± 1.7 ms`** (`p50=28.3`, `p95=31.3`, `p99=31.9`) · `TPOT`: **`3.83 ± 0.14 ms`** (`p50=3.78`, `p95=4.31`, `p99=4.34`)
  - **`acme-engine serve --parallel 4 --ctx-size 8192`** (`prompt=256`, `max_tokens=64`, `8 req/level`, `0` errors / `0` HTTP `503`):

| Concurrency | OK/Total | `503` | `Agg tok/s` | `Req/s` | `TTFT mean±std (p50/p95/p99 ms)` | `TPOT mean±std (p50/p95/p99 ms)` | `E2E p95 ms` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `8/8` | `0` | **`232.5`** | `3.63` | `12.4±3.3 (12.3/16.3/16.4)` | `4.16±0.03 (4.17/4.19/4.19)` | `278.7` |
| `4` | `8/8` | `0` | `208.5` | `3.26` | `98.7±128.6 (18.5/310.5/345.1)` | `17.65±1.44 (17.16/19.79/20.03)` | `1417.6` |
| `8` | `8/8` | `0` | **`231.3`** | `3.61` | `581.5±585.1 (577.9/1150.0/1155.1)` | `17.05±0.17 (17.08/17.21/17.22)` | `2209.1` |

  - *Root-cause note for `c=4/8`:* In [`src/model/forward.rs`](../src/model/forward.rs), `batched_decode_step` currently falls back to sequential `sess.step(tok)` per slot when `s.is_full_gpu()`, so `c=4` reads weights `4×` per step (`TPOT` `4.16 → 17.65 ms`, flat `Agg tok/s ~208–232`), and `c=8` queues requests 5–8 behind the 4 slots (`TTFT p50 = 577.9 ms`, `0` errors). True **GPU Batched Decode** is the top `3×–5×` multi-client target for `v0.12.0`.
  - **Cell 10 rerun with prebuilt `Qwen/Qwen3-4B-GGUF` (`Q4_K_M`, `2.50 GB`, zero OOM):**
    - `Qwen3-0.6B` (`--runs 5`, `kv=q8`): prefill **`18,241.8 ± 758.1 tok/s`** (`p50=18,496.9`, `max=18,815.9`), decode **`266.5 ± 2.7 tok/s`** (`p50=267.4`, **`min=261.9`** > `llama.cpp -d 512` `254.3` by `+3.0%` on 5/5 runs), `TTFT 28.4 ± 1.2 ms`, `TPOT 3.75 ± 0.11 ms` (`p99=4.13 ms`); `serve 1/4/8`: `238.7 / 211.1 / 234.1 tok/s` (`0` `503`).
    - **`Qwen3-4B` diagnostic baseline (`--runs 3`, `kv=q8`, `rss=5451 MB`, `kv=162.0 MB`):**

| Engine (`Qwen3-4B-Q4_K_M`, `kv=q8`, Colab T4) | `pp512` (`tok/s`) | `tg128` (`tok/s`) | Notes |
|---|---:|---:|---|
| ACME Engine `v0.11.2` (`93c68e9`) | `40.3 ± 3.0` | `47.2 ± 2.7` | Exposed `W_F16_SCRATCH_BYTES = 32 MiB` falling into `m=1` loop (`110,592` `cuBLASLt` calls) & `q6_k_r4` locked to `in_dim == 1024` |
| `llama.cpp` CUDA (`-ngl 99 -fa 1`) | **`1,983.51 ± 5.38`** | **`58.08 ± 1.09`** *(`-d 0`)* · **`54.98 ± 0.58`** *(`-d 512`)* | Same `Qwen3-4B-Q4_K_M.gguf` file |

---

### `v0.11.3` — Fix `49×` CUDA Prefill Bottleneck on 4B+ Models (Strided `cuBLASLt` + Dynamic Scratch) & General `Q6_K r4` Decode
- **Changes implemented (preserving `0` proc-macro crates, `0` new dependencies, `63` CUDA kernels):**
  1. **Strided `cuBLASLt` GEMM `ld_d` ([`src/gpu_backend.rs`](../src/gpu_backend.rs), [`src/gpu_cuda/device.rs`](../src/gpu_cuda/device.rs)):** Added `row_major_gemm_to_col_major_strided` and `CudaCublasLt::gemm_f16_nt_to_f32_strided`, widening `algo_cache` key to `(m, n, k, ld_d, out_dtype)`. Eliminated the `for b in 0..batch` `m=1` loop in the tiled path ([`src/gpu_cuda/session.rs`](../src/gpu_cuda/session.rs)) — every tile now runs as a **single `cuBLASLt` Tensor Core GEMM** even on 14B+ models.
  2. **Dynamic `w_f16_scratch` sizing (`32 MiB ..= 128 MiB`):** `cuda_w_f16_scratch_bytes(d, q_w, kv_w, ffn)` keeps **`32 MiB`** on `Qwen3-0.6B`, allocates **`95 MiB`** on `Qwen3-4B` (full fused `Gate+Up` 1-GEMM + FP16 intermediates with zero tiling), and caps at `128 MiB` for 14B+ with 16-row tile alignment. Pre-warm also covers strided `n_tile < n` shapes.
  3. **Generalized `acme_matvec_q6_k_r4_dp4a` ([`cuda/mmq_dp4a.cu`](../cuda/mmq_dp4a.cu), [`src/gpu_cuda/session.rs`](../src/gpu_cuda/session.rs)):** Preserved the `in_dim == 1024u` fast path bit-for-bit (`Qwen3-0.6B`) and broadened dispatch to `in_dim >= 1024 && in_dim % 256 == 0 && out_dim >= 2048` (covering `Qwen3-4B`'s `151,936 × 2,560` `lm_head`), loading `x_q8` **once per super-block** and reusing it across all 4 rows in registers (strictly 4-byte aligned `uint32_t` loads).
  4. **Contract unit tests ([`tests/cuda_parity.rs`](../tests/cuda_parity.rs)):** Verified `row_major_gemm_to_col_major_strided` and `cuda_w_f16_scratch_bytes` for `0.6B` (`32 MiB`), `4B` (`95 MiB`), and `14B` (`128 MiB`).
- **Measured on Google Colab NVIDIA Tesla T4 (`Qwen/Qwen3-4B-GGUF` `Q4_K_M`, `2.32 GiB`, `4.02 B`, `33ecda1`, `kv=q8`, `--runs 3 --warmup 1`, `load=1749.4 ms`, `rss=5451 MB`, `kv=162.0 MB`):**

| Engine (`Qwen3-4B-Q4_K_M`, `kv=q8`, Colab T4) | `pp512` (`tok/s`) | `tg128` (`tok/s`) | `TTFT` / `TPOT (p50/p95/p99 ms)` | Comparison / Notes |
|---|---:|---:|---|---|
| ACME Engine `v0.11.2` (`93c68e9`) | `40.3 ± 3.0` | `47.2 ± 2.7` | `12765.1` / `21.23 (20.95/22.90/23.26)` | Baseline `W_F16_SCRATCH_BYTES = 32 MiB` bug |
| **ACME Engine `v0.11.3` (`33ecda1`)** | **`2,636.7 ± 29.9`** | **`47.1 ± 0.5`** | **`194.5`** / `21.24 (21.27/21.86/21.97)` | **`65.4×` vs `v0.11.2`**, **`+28.7%` (`1.29×`) pp vs `llama.cpp`**, decode `80.5%` `-d 512` (`118.3` vs `146.9 GB/s`) |
| `llama.cpp` CUDA (`-ngl 99 -fa 1`) | `2,048.15 ± 7.06` | `62.42 ± 1.11` *(`-d 0`)* · **`58.49 ± 0.63`** *(`-d 512`)* | — | Same `Qwen3-4B-Q4_K_M.gguf` file |

- **`Qwen3-4B` Analysis:** Prefill jumped **`65.4×`** (`TTFT` dropped **`-98.5%`**: `12,765.1 → 194.5 ms`) and **beat `llama.cpp` by `+28.7%`** (`p50=2,631.2`, `min=2,610.0`, `max=2,669.0`). Decode hit `47.1 ± 0.5 tok/s` (`p50=47.0`, `~118.3 GB/s` effective DRAM bandwidth vs `146.9 GB/s` for `llama.cpp -d 512`): because most `4B` weights are **`Q4_K` running `1` row/warp with `32×4B` loads**, the **`v0.11.4`** target to push `4B` past `58.5 tok/s` is `uint4` 128-bit vectorized + `2`-row/warp `acme_matvec_q4_k_dp4a`.

---

### `v0.11.4` — Vectorized `uint4` (`LDG.E.128`) & `2`-Row/Warp `Q4_K` CUDA Decode (`8` rows/block)
- **Changes implemented (preserving `0` proc-macro crates, `0` new dependencies, `63` CUDA kernels, unchanged ABIs):**
  1. **`8`-lane `uint4` (`LDG.E.128`) + `2`-row/warp `Q4_K` ([`cuda/mmq_dp4a.cu`](../cuda/mmq_dp4a.cu)):** Added `q4k_sb_vec4_dot`, `q4k_row1_dot_vec4`, and `q4k_row2_dot_vec4` — each 8-lane group streams 1 full `144 B` super-block (`4` super-blocks in parallel per warp iteration), loads `x_q8` **once** via `uint2` (`LDG.E.64`), and reuses it across both rows in registers.
  2. **Upgraded `acme_matvec_q4_k_multi_dp4a` & `q6k_row2_dot`:** Both `Q+K+V` (including `Q6_K` `V`, strictly `uint32_t` 4-byte loads) and `Gate+Up` run `2` rows/warp (`8` rows/block), with safe per-row fallback for odd segment boundaries.
  3. **Updated grid sizing to `8` rows/block ([`src/gpu_cuda/device.rs`](../src/gpu_cuda/device.rs), [`src/gpu_cuda/session.rs`](../src/gpu_cuda/session.rs)):** `CudaModules::matvec_rows_per_block(GgmlType::Q4_K)` returns `8` (others stay `4`), and `launch_matvec_q4_k_multi` uses `total_out.div_ceil(8)`.
- **Measured on Google Colab NVIDIA Tesla T4 (`34b3866`, `ptxas -v`: `0 B stack frame / 0 B spill`, `17,920 B` smem, `6/6` `cuda_parity` PASS in `2.32s`):**
  - **`Qwen3-4B-Q4_K_M`** (`2.32 GiB`, `4.02 B`, `kv=q8`, `--runs 3 --warmup 1`, `load=2168.0 ms`, `rss=5451 MB`, `kv=162.0 MB`):

| Engine (`Qwen3-4B-Q4_K_M`, `kv=q8`, Colab T4) | `pp512` (`tok/s`) | `tg128` (`tok/s`) | `TTFT` / `TPOT (p50/p95/p99 ms)` | Comparison / Notes |
|---|---:|---:|---|---|
| ACME Engine `v0.11.2` (`93c68e9`) | `40.3 ± 3.0` | `47.2 ± 2.7` | `12765.1` / `21.23 (20.95/22.90/23.26)` | Pre-fix `32 MiB` `w_f16_scratch` |
| ACME Engine `v0.11.3` (`33ecda1`) | **`2,636.7 ± 29.9`** | `47.1 ± 0.5` | `194.5` / `21.24 (21.27/21.86/21.97)` | `65.4×` pp vs `v0.11.2` (`1`-row/warp `Q4_K`) |
| **ACME Engine `v0.11.4` (`34b3866`)** | **`2,412.6 ± 48.0`** | **`60.0 ± 0.3`** | `212.5` / **`16.67 (16.65/17.00/17.73)`** | **`+24.4%` (`1.24×`) pp**, **`+22.8%` (`1.23×`) `-d 512`**, **`+14.9%` `-d 0`** (`+27.4%` vs `v0.11.3`, `~150.7 GB/s`) |
| `llama.cpp` CUDA *(`v0.11.4` session, `-ngl 99 -fa 1`)* | `1,939.74 ± 12.02` | `52.20 ± 0.81` *(`-d 0`)* · **`48.85 ± 0.43`** *(`-d 512`)* | — | Same `Qwen3-4B-Q4_K_M.gguf` file |

  - **`Qwen3-0.6B-Q4_K_M` (`kv=q8`, `pp512/tg128`, `--runs 5 --warmup 1`, `load=417.9 ms`):** prefill **`18,230.0 ± 386.0 tok/s`** (`p50=18,273.0`, `max=18,558.7`), decode **`265.4 ± 14.1 tok/s`** (`p50=262.0`, **`max=280.6`** — new all-time peak), `TTFT 28.7 ± 0.9 ms` (`p99=29.8`), `TPOT 3.78 ± 0.71 ms` (**`p50=3.53 ms`**).
  - **`acme-engine serve --parallel 4` (`Qwen3-0.6B`, `kv=q8`, `0` errors / `0` `503`):** `c=1`: **`241.2 tok/s`** (`3.77 req/s`, `TTFT p50 15.2 ms`, `TPOT p50 3.93 ms`); `c=4`: **`221.3 tok/s`** (`TPOT p50 16.08 ms`); `c=8`: **`246.4 tok/s`** (`TTFT p50 541.7 ms`, `TPOT p50 16.05 ms`).

---

### `v0.12.0` — Shared-Weight Multi-Slot CUDA & True GPU Batched Decode (`B=2..16`)
- **Changes implemented (preserving `0` proc-macro crates, `0` new dependencies, `63/63` CUDA kernels — zero `.cu` edits):**
  1. **`Arc<CudaShared>` & `Mutex`-guarded sharing ([`src/gpu_cuda/device.rs`](../src/gpu_cuda/device.rs), [`src/gpu_cuda/session.rs`](../src/gpu_cuda/session.rs)):** Moved immutable model weights (`token_embd`, `layers`, `kvbits_layers`, `output_norm`, `output`, `rope_inv_freq`), `CUcontext`, `CUstream`, `CUmodule`s, `cuBLASLt` (switching `algo_cache` to `Mutex`), and shared activation scratch buffers into `Arc<CudaShared>` guarded by `exec_mu: Mutex<()>`. Added `unsafe impl Sync` for `CudaStream`, `CudaBuffer`, `CudaModules`, and `CudaCublasLt`.
  2. **`CudaSession::clone_slot` & `Session::with_shared_slot` ([`src/gpu_cuda/session.rs`](../src/gpu_cuda/session.rs), [`src/gpu_backend.rs`](../src/gpu_backend.rs), [`src/model/forward.rs`](../src/model/forward.rs), [`src/server/scheduler.rs`](../src/server/scheduler.rs)):** Additional `--parallel 1..N` slots allocate only their own `CudaKvCache` and 8-byte `graph_meta_dev` buffer — **eliminating `(N-1)×` weight VRAM duplication** (e.g., `-7.5 GB` VRAM on `Qwen3-4B --parallel 4`). CPU / Vulkan / `wgpu` fall back cleanly to `Session::with_options`.
  3. **True GPU Batched Decode `B=2..16` (`CudaSession::batch_step_tokens_gpu`):** Removed the sequential CUDA fallback in `batched_decode_step`. Batches `B` active decode tokens through `acme_embed_tokens(B)`, `acme_rmsnorm_*`, `acme_mmq_small_*_dp4a` (`B=2..9`) / `acme_mmq_prefill_*` (`B=10..16`), `attn_out`, `gate`/`up`/`swiglu`/`down`, and `lm_head(B, AllTokens)` (**1 weight read for all `B` slots** + **1 DtoH logits copy**), while `QK-norm + RoPE + KV-append` and Split-K Flash-Decoding (or `KVBits`) target each slot's independent `CudaKvCache` and `positions[slot_i]`.
  4. **Tests ([`tests/cuda_parity.rs`](../tests/cuda_parity.rs)):** Added `shared_slot_cpu_fallback_and_batched_decode` (runs anywhere without a GPU) and `test_cuda_batched_decode_multi_slot_parity` (CUDA hardware test verifying 4 cloned slots with mismatched prompt lengths `3, 7, 5, 4`, `clone_allocs <= 24`, parity `cos >= 0.999` / `max_abs <= 5e-2` / `top-1`, and `0` GPU allocations during batched decode).
- **Measured on Google Colab NVIDIA Tesla T4 (`863a6e2`, `ptxas -v`: `0 B stack frame / 0 B spill`, `17,920 B` smem, `8/8` `cuda_parity` PASS in `5.22s`, `1-cos = 3.38e-10` `kv=f16` / `2.56e-11` `kv=q8`):**
  - **Single-stream `Qwen3-0.6B-Q4_K_M` (`Cell 7` & `Cell 8`):**

| Workload (`Qwen3-0.6B-Q4_K_M`, Colab T4) | ACME `v0.12.0` (`pp / tg tok/s`) | `llama.cpp` CUDA (`pp / tg tok/s`) | Delta / Notes |
|---|---:|---:|---|
| **`kv=q8` `pp512 / tg128`** *(No-Graphs)* | **`19,644.4 / 291.9`** | `9,725.4 / 253.1` *(`-d 512`; `-d 0`: `280.7`)* | **`+102.0%` (`2.02×`) pp**, **`+15.3%` `-d 512`**, **`+4.0%` `-d 0`** (`TPOT p50=3.40 ms`) |
| **`kv=q8` `pp512 / tg128`** *(`cuBLASLt` / MMQ / Auto)* | `19,583.4 / 291.3` · `3,247.6 /` **`292.3`** · `16,676.2 / 255.6` | `9,725.4 / 253.1` *(`-d 512`)* | MMQ `TPOT p99=3.48 ms`; Auto single cold run |
| **`kv=f16` `pp512 / tg128`** *(Auto)* | **`20,061.4 / 292.7`** | `11,312.5 / 271.4` *(`-d 512`; `-d 0`: `287.3`)* | **First-ever `>20k` pp & `>292` tg**: **`+77.3%` pp**, **`+7.8%` `-d 512`**, **`+1.9%` `-d 0`** |
| **`kv=q8` `pp2048 / tg128`** *(Auto)* | **`16,830.8 / 252.2`** | `8,988.3 / 220.4` *(`-d 2048`; `-d 0`: `281.5`)* | **`+87.3%` (`1.87×`) pp**, **`+14.4%` `-d 2048`** (`TTFT 122.0 ms`, `TPOT p50=3.93 ms`) |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** | **`18,792.3 / 446.3`** | `253.1` *(`-d 512`)* | **`1.76×` faster** (`94.1%` accept; `K=4` `100%`: `396.9`) |
| **`KVBits r=64` `pp2048 / tg128`** *(`4.4 MB`, `56.9×`)* | **`1,753.3 / 135.7`** | — | New `KVBits` decode peak (`TPOT p50=7.34 ms`) |
| **5-run `--runs 5` (`kv=q8`)** | **`19,455.6 ± 452.7 / 270.9 ± 14.8`** | — | `p50=19,290.0 / 268.3`, `max=20,038.0 / 286.4`, `TTFT 26.6 ± 0.6 ms` (`p99=27.2`) |

  - **Concurrent Serving `acme-engine serve --parallel 4` (`Qwen3-0.6B-Q4_K_M`, `kv=q8`, `0` errors / `0` `503`):**

| Concurrency | `v0.11.4` (`Agg tok/s` / `E2E p95`) | **`v0.12.0`** (`Agg tok/s` / `Req/s`) | **`v0.12.0`** `TTFT p50` / `TPOT p50` / `E2E p95` | Delta vs `v0.11.4` |
|---:|---:|---:|---:|---|
| **`c=1`** | `241.2` / `273 ms` | **`247.9` / `3.87`** | `12.5 ms` / `3.88 ms` / `265.2 ms` | `+2.8%` |
| **`c=4`** | `221.3` / `1,399 ms` | **`261.8` / `4.09`** | `18.3 ms` / `13.15 ms` / **`1,146.4 ms`** | **`+18.3%`** (`E2E p95 -18%`) |
| **`c=8`** | `246.4` / `2,183 ms` | **`306.5` / `4.79`** | `443.9 ms` / `12.80 ms` / **`1,660.0 ms`** | **`+24.4%`** (`E2E p95 -24%`) |

  - **Next bottleneck exposed at `c=4/8` (`TPOT 12.8–13.2 ms`, `v0.12.1` target):** Although weights are now shared in GPU batched decode, `Agg tok/s` reached `306.5 tok/s` instead of `600–900+ tok/s` for two clear reasons: (1) each decode step downloads the full `B × 151,936` FP32 logits (`~2.4 MB/step` at `B=4`) to CPU for sampling instead of running GPU batched Argmax/Top-K, and (2) `mmq_small_q4_k/q6_k_dp4a` for `B=2..9` is not yet `uint4` 128-bit vectorized like `v0.11.4` `matvec`.

---

### `v0.12.1` — GPU Batched Argmax in Scheduler & Vectorized `mmq_small_q4_k/q6_k_dp4a`
- **Changes implemented (preserving `0` proc-macro crates, `0` new dependencies, `63/63` CUDA kernels, unchanged ABIs):**
  1. **Vectorized `8`-lane `uint4` (`LDG.E.128`) `acme_mmq_small_q4_k_dp4a` ([`cuda/mmq_dp4a.cu`](../cuda/mmq_dp4a.cu)):** Added `q4k_vec4_dot_tok`, partitioning warps into 4 groups of `8` lanes streaming `4` super-blocks/iter with `__launch_bounds__(128, 8)`, reusing `uint4` weights and `uint2` (`LDG.E.64`) `x_q8` across `B=2..9` tokens.
  2. **Paired-Quadrant SWAR `acme_mmq_small_q6_k_dp4a` ([`cuda/mmq_dp4a.cu`](../cuda/mmq_dp4a.cu)):** Replaced strided loads with `q6k_swar_lane_dot_tok` (`__launch_bounds__(128, 8)`, strictly 4-byte aligned `uint32_t` loads for `Q6_K`), unpacking `ql`/`qh`/`sc`/`d` **once per super-block** and reusing across `B=2..9` tokens.
  3. **Vectorized `float4` (`LDG.E.128`) `acme_batch_argmax` ([`cuda/ops.cu`](../cuda/ops.cu)):** Uses `float4` loads when `vocab % 4 == 0` and row pointer is 16-byte aligned, preserving exact lowest-index tie-breaking.
  4. **End-to-end GPU Batched Argmax in `scheduler.rs` ([`src/gpu_cuda/session.rs`](../src/gpu_cuda/session.rs), [`src/gpu_backend.rs`](../src/gpu_backend.rs), [`src/model/forward.rs`](../src/model/forward.rs), [`src/server/scheduler.rs`](../src/server/scheduler.rs)):** Extracted `run_batched_decode_core`, added `batch_step_tokens_gpu_argmax` + `batched_decode_step_argmax` and `ActiveTask::last_argmax_tok`. When active slots are greedy & unmasked: `B=1` runs `step_sample` (CUDA Graphs + GPU Top-K `8 B`), and `B=2..16` downloads only **`B × 4` bytes** of token IDs instead of **`B × 151,936 × 4` bytes** of logits (~`2.4 MB/step` at `B=4`).
  5. **Expanded hardware tests ([`tests/cuda_parity.rs`](../tests/cuda_parity.rs)):** Added `batched_decode_step` + `batched_decode_step_argmax` (`B=4` mismatched prompts `3, 7, 5, 4`, `0` decode allocs) on both `F16` and real **`Q4_K_M` `head_dim=128`** weights (directly exercising `mmq_small_q4_k_dp4a` and `mmq_small_q6_k_dp4a`).
- **Measured on Google Colab NVIDIA Tesla T4 (`76520ff`, `ptxas -v`: `0 B stack frame / 0 B spill`, `17,920 B` smem, `8/8` `cuda_parity` PASS in `6.51s`, including real `Q4_K_M` `head_dim=128` 4-slot `batched_decode_step` + `batched_decode_step_argmax` with `0` decode allocs):**
  - **Concurrent Serving `acme-engine serve --parallel 4` (`Qwen3-0.6B-Q4_K_M`, `kv=q8`, `0` errors / `0` `503`):**

| Concurrency | `v0.11.4` (`Agg tok/s` / `E2E p95`) | `v0.12.0` (`Agg tok/s` / `E2E p95`) | **`v0.12.1`** (`Agg tok/s` / `Req/s`) | **`v0.12.1`** `TTFT p50` / `TPOT p50` / `E2E p95` | Gain vs `v0.12.0` / `v0.11.4` |
|---:|---:|---:|---:|---:|---|
| **`c=1`** | `241.2` / `273 ms` | `247.9` / `265.2 ms` | **`282.5` / `4.41`** | `8.8 ms` / **`3.41 ms`** (`p99 3.47`) / **`232.7 ms`** | **`+14.0%`** / **`+17.1%`** |
| **`c=4`** | `221.3` / `1,399 ms` | `261.8` / `1,146.4 ms` | **`349.9` / `5.47`** | `21.0 ms` / **`9.25 ms`** / **`892.3 ms`** | **`+33.7%`** / **`+58.1%`** (`E2E p95 -36.2%`) |
| **`c=8`** | `246.4` / `2,183 ms` | `306.5` / `1,660.0 ms` | **`426.0` / `6.66`** | `321.9 ms` / **`9.20 ms`** / **`1,191.8 ms`** | **`+39.0%`** / **`+72.9%` (`1.73×`)** (`E2E p95 -45.4%`) |

  - **Single-stream & N-gram `Qwen3-0.6B-Q4_K_M` (`Cell 7` & `Cell 10A`):**

| Workload (`Qwen3-0.6B-Q4_K_M`, Colab T4) | ACME `v0.12.1` (`pp / tg tok/s`) | `llama.cpp` CUDA (`pp / tg tok/s`) | Delta / Notes |
|---|---:|---:|---|
| **`kv=q8` `pp512 / tg128`** *(Auto / No-Graphs / `cuBLASLt`)* | **`19,869.0 / 277.2`** · `19,344.8 /` **`288.9`** · `19,497.5 / 288.2` | `10,148.4 / 256.0` *(`-d 512`; `-d 0`: `281.9`)* | **`+95.8%` pp**, **`+12.9%` `-d 512`**, **`+2.5%` `-d 0`** |
| **`kv=f16` `pp512 / tg128`** *(Auto)* | **`19,320.3 / 292.0`** | `10,836.9 / 271.6` *(`-d 512`; `-d 0`: `285.6`)* | **`+78.3%` pp**, **`+7.5%` `-d 512`**, **`+2.2%` `-d 0`** (`TPOT p50=3.40 ms`) |
| **`kv=q8` `pp2048 / tg128`** *(Auto)* | **`16,431.3 / 252.3`** | `8,913.8 / 219.9` *(`-d 2048`; `-d 0`: `281.2`)* | **`+84.3%` pp**, **`+14.7%` `-d 2048`** (`TPOT p50=3.93 ms`) |
| **`--draft-ngram 3 K=4`** | **`18,973.4 / 435.3`** | `256.0` *(`-d 512`)* | **`+9.7%` vs `v0.12.0` (`396.9`)**, `96.0%` accept |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** | **`19,383.8 / 467.6`** | `256.0` *(`-d 512`)* | **All-time record (`1.83×`)**, **`+4.8%` vs `v0.12.0` (`446.3`)**, `89.7%` accept |
| **5-run `--runs 5` (`kv=q8`)** | **`19,284.6 ± 497.8 / 268.1 ± 11.7`** | — | `max=19,871.7 / 287.3`, `TTFT 26.9 ± 0.7 ms`, `TPOT p50=3.46 ms` |

  - **Next bottleneck (`v0.12.2`):** Even though `TPOT p50` at `c=4/8` dropped sharply from **`13.15 → 9.25 ms`**, each `B=4` decode step still issues **`620` kernel launches** (`956` at `B=8`), consisting of per-slot `for slot_i in 0..B` loops for `qk_norm_rope_kv_append`, `splitk_part`, `splitk_reduce`, plus separate `Q/K/V` and `gate/up` projections, causing `~3–4.8 ms` of CPU launch overhead. Fusing **Batched Split-K Attention** + **Fused `mmq_small` `QKV`/`Gate+Up`** is the clearest path to push `c=4/8` past **`600–800+ tok/s`**.

---

### `v0.12.2` — Batched Attention/RoPE/KV-Append & Fused `mmq_small_q4_k_multi_dp4a`
- **Changes implemented (`0` proc-macro crates, `0` new dependencies, `67/67` CUDA kernels, `0` decode allocs):**
  1. **Shared per-slot KV descriptor `AcmeSlotKvDesc` (`48 B`, [`cuda/common.cuh`](../cuda/common.cuh), [`src/gpu_cuda/session.rs`](../src/gpu_cuda/session.rs)):** Packs `(k_buf, v_buf, k_scales, v_scales, pos, n_ctx, q8_group_size)` into `batch_slot_meta` (`MAX_VERIFY_BATCH × 48 = 768 B`) uploaded **once per decode step** before the layer loop (zero per-layer HtoD transfers); scales `fa_split_meta` & `fa_split_out` by `MAX_VERIFY_BATCH`.
  2. **Batched QK-norm/RoPE/KV-append (`acme_qk_norm_rope_kv_append_batched`, 18 params, [`cuda/ops.cu`](../cuda/ops.cu)):** Factored `qk_norm_rope_kv_append_impl`, replacing `B` per-slot launches per layer with **`1` launch** (`grid = (ceil((n_heads + n_kv_heads) / 4), B, 1)`).
  3. **Batched Split-K Flash-Decoding (`acme_flash_attn_decode_splitk_part_batched` 12 params & `acme_flash_attn_decode_splitk_reduce_batched` 9 params, [`cuda/flash_attn.cu`](../cuda/flash_attn.cu)):** Factored `flash_attn_decode_splitk_part_impl` & `flash_attn_decode_splitk_reduce_impl`, replacing `2 × B` launches per layer with **`2` launches** covering all `B` slots (`grid.z = B` for `part`, `grid.y = B` for `reduce`). Preserves `is_kvbits` and `ACME_CUDA_SPLITK=0` fallback paths.
  4. **Fused Multi-Projection Small-Batch MMQ (`acme_mmq_small_q4_k_multi_dp4a`, 13 params, [`cuda/mmq_dp4a.cu`](../cuda/mmq_dp4a.cu)):** Factored `q4k_small_row_dot` (`8`-lane `uint4`) and `q6k_small_row_dot` (Paired-Quadrant SWAR, strictly 4-byte aligned `uint32_t` loads for `Q6_K`). Fuses `Q+K+V` (with optional `Q6_K` `V`) and `Gate+Up` into **`1` launch** in both **`run_batched_decode_core`** (`serve c=2..9`) and **`launch_layer`** (`B=2..9`, also accelerating **N-gram / EAGLE-3 verification**!).
  5. **Audit & Parity ([`src/gpu_cuda/device.rs`](../src/gpu_cuda/device.rs), [`tests/cuda_parity.rs`](../tests/cuda_parity.rs)):** Loads `67/67` CUDA kernels (`audit_v0106.py`: `AUDIT_OVERALL=PASS`, `ABI_FAIL=0`, `Q6_K_ALIGN_CHECK=OK`, `BOM_FAIL=0`), and adds a single-slot `B=4` `Q4_K_M` `prefill` parity check exercising `launch_layer` `mmq_small_q4_k_multi_dp4a`.
- **Kernel launch reduction per decode step (`Qwen3-0.6B`, 28 layers):**

| Batch (`B`) | `v0.12.1` (launches/step) | **`v0.12.2`** (launches/step) | Reduction |
|---:|---:|---:|---:|
| **`B=4`** | `620` (`1 + 28×22 + 3`) | **`284`** (`1 + 28×10 + 3`) | **`-54.2%` (`-336` launches/step)** |
| **`B=8`** | `956` (`1 + 28×34 + 3`) | **`284`** (`1 + 28×10 + 3`) | **`-70.3%` (`-672` launches/step)** |

- **Measured on Google Colab NVIDIA Tesla T4 (`53751de`, `ptxas -v`: `0 B stack frame / 0 B spill`, `17,920 B` smem, `218`/`217` regs):**
  - **Parity (`Cell 4`):** `[A]` `kv=f16` PASS (`kl=1.693e-9`), `[B]` `cuBLASLt kv=q8` PASS (`kl=1.274e-9`), `[C]` `ACME_CUDA_SPLITK=0 kv=q8` PASS (`kl=7.450e-8`). `[D]` `cuda_parity`: **`6/8` PASS** (including **`test_cuda_hd128_q4km_wmma_fa2_and_swar_parity`** and **`test_cuda_kvbits_parity_and_zero_alloc`**); 2 parallel test threads hit `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED (900)` / `INVALIDATED (901)` due to pre-existing `CU_STREAM_CAPTURE_MODE_GLOBAL` at `src/gpu_cuda/device.rs:292` (1-line fix `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL` tracked for `v0.12.3`).
  - **Concurrent Serving `acme-engine serve --parallel 4` (`Qwen3-0.6B-Q4_K_M`, `kv=q8`, `0` errors / `0` `503`):**

| Concurrency | `v0.11.4` (`Agg tok/s` / `E2E p95`) | `v0.12.1` (`Agg tok/s` / `E2E p95`) | **`v0.12.2`** (`Agg tok/s` / `Req/s`) | **`v0.12.2`** `TTFT p50` / `TPOT p50` / `E2E p95` | Gain vs `v0.12.1` / `v0.11.4` |
|---:|---:|---:|---:|---:|---|
| **`c=1`** | `241.2` / `273 ms` | `282.5` / `232.7 ms` | **`286.8` / `4.48`** | `8.0 ms` / **`3.40 ms`** (`p99 3.41`) / **`226.1 ms`** | **`+1.5%`** / **`+18.9%`** |
| **`c=4`** | `221.3` / `1,399 ms` | `349.9` / `892.3 ms` | **`409.7` / `6.40`** | `15.3 ms` / **`7.62 ms`** / **`774.2 ms`** | **`+17.1%`** / **`+85.1%`** (`E2E p95 -44.7%`) |
| **`c=8`** | `246.4` / `2,183 ms` | `426.0` / `1,191.8 ms` | **`508.7` / `7.95`** | `272.7 ms` / **`7.59 ms`** (`p99 7.72`) / **`1,002.4 ms`** | **`+19.4%`** / **`+106.5%` (`2.06×`)** (`E2E p95 -54.1%`) |

  - **Single-stream & N-gram `Qwen3-0.6B-Q4_K_M` (`Cell 7` & `Cell 10A`):**

| Workload (`Qwen3-0.6B-Q4_K_M`, Colab T4) | ACME `v0.12.2` (`pp / tg tok/s`) | `llama.cpp` CUDA (`pp / tg tok/s`) | Delta / Notes |
|---|---:|---:|---|
| **`kv=q8` `pp512 / tg128`** *(`cuBLASLt` / No-Graphs / MMQ / Auto)* | **`19,639.9 / 288.6`** · `19,573.4 / 286.6` · `3,432.4 /` **`292.9`** · `13,353.8 / 245.1` | `10,050.2 / 255.9` *(`-d 512`; `-d 0`: `281.1`)* | **New `MMQ` decode peak `292.9`** (`TPOT p50=3.42 ms`); cold `Auto` run |
| **`kv=f16` `pp512 / tg128`** *(Auto)* | **`20,228.0 / 291.3`** | `10,958.4 / 271.9` *(`-d 512`; `-d 0`: `285.9`)* | **New `pp512` record (`+84.6%`)**, **`+7.1%` `-d 512`**, **`+1.9%` `-d 0`** |
| **`kv=q8` `pp2048 / tg128`** *(Auto)* | **`16,705.2 / 251.1`** | `8,934.3 / 219.7` *(`-d 2048`; `-d 0`: `280.3`)* | **`+87.0%` pp**, **`+14.3%` `-d 2048`** (`TPOT p50=3.94 ms`) |
| **`--draft-ngram 3 K=4`** | **`18,762.3 / 446.3`** | `255.9` *(`-d 512`)* | **`+2.5%` vs `v0.12.1` (`435.3`)**, `96.0%` accept |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** | **`19,063.8 / 474.3`** | `255.9` *(`-d 512`)* | **New N-gram record (`1.85×`)**, **`+1.4%` vs `v0.12.1` (`467.6`)**, `89.7%` accept |
| **5-run `--runs 5` (`kv=q8`)** | `17,339.9 ± 2,737.7 / 234.6 ± 35.3` | — | `p50=18,881.4 / 243.1`, `max=19,537.5 / 279.5`, `TPOT p50=3.51 ms` *(Colab shared-GPU clock dip at `min=13,191.7 / 192.7`)* |

---

### `v0.12.3` — Thread-Local Graph Capture, Batched CUDA Graphs (`B=2..9`) & `2-Row/Warp` `mmq_small`
- **Changes implemented (`0` proc-macro crates, `0` new dependencies, `67/67` CUDA kernels, unchanged ABIs, `0` decode allocs):**
  1. **Fixed multi-threaded CUDA Graph capture race ([`src/gpu_cuda/ffi.rs`](../src/gpu_cuda/ffi.rs), [`src/gpu_cuda/device.rs`](../src/gpu_cuda/device.rs)):** Switched `cuStreamBeginCapture_v2` from `CU_STREAM_CAPTURE_MODE_GLOBAL` to **`CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`** and added `CudaStream::abort_capture()` for safe error cleanup — eliminating the `900/901` cross-thread capture errors in parallel `cuda_parity`.
  2. **Batched CUDA Graphs for `B=2..9` ([`src/gpu_cuda/session.rs`](../src/gpu_cuda/session.rs)):** Added `batched_graphs: Mutex<HashMap<(usize, u32, bool), CudaGraphExec>>` in `CudaShared` (keyed by `(batch, kv_ty, with_argmax)`). Uploads `tokens_dev` and `batch_slot_meta` (`AcmeSlotKvDesc`) **outside** the graph once per step, then replaces all **`284` kernel launches** with **`1` `cuGraphLaunch`** (for both full-logits and greedy `batch_argmax`).
  3. **Upgraded `mmq_small` to `2 rows/warp` (`8 rows/block`, [`cuda/mmq_dp4a.cu`](../cuda/mmq_dp4a.cu)):** Added `q4k_vec4_dot_row2_tok` / `q4k_small_row2_dot` (`uint4` 128-bit) and `q6k_swar_lane_dot_row2_tok` / `q6k_small_row2_dot` (`uint32_t`-only safe for `Q6_K` 4-byte alignment), loading `x_q8` **once** per super-block and sharing across 2 output rows in registers (`__launch_bounds__(128, 4)`). Applied to `acme_mmq_small_q4_k_dp4a`, `acme_mmq_small_q6_k_dp4a`, and `acme_mmq_small_q4_k_multi_dp4a` — boosting both **`serve c=4/8`** and **`--draft-ngram` / `EAGLE-3` verification**.
  4. **Grid dispatch sync ([`src/gpu_cuda/device.rs`](../src/gpu_cuda/device.rs), [`src/gpu_cuda/session.rs`](../src/gpu_cuda/session.rs)):** Added `CudaModules::mmq_small_rows_per_block(ty)` returning `8` for `Q4_K`/`Q6_K` and `4` otherwise; updated `launch_mmq_small_q4_k_multi` to `div_ceil(8)`.
- **Measured on Google Colab NVIDIA Tesla T4 (`1654148`, `ptxas -v`: `0 B stack frame / 0 B spill`, `17,920 B` smem, `218`/`217` regs):**
  - **Parity (`Cell 4`):** `[A]` `kv=f16` PASS (`kl=1.693e-9`), `[B]` `cuBLASLt kv=q8` PASS (`kl=1.274e-9`), `[C]` `ACME_CUDA_SPLITK=0 kv=q8` PASS (`kl=7.450e-8`), `[D]` **`8/8` `cuda_parity` PASS in `6.51s`** (confirmed `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL` fixes parallel capture race, incl. **`test_cuda_hd128_q4km_wmma_fa2_and_swar_parity`** exercising 4-slot Batched CUDA Graphs + `2-row/warp` `mmq_small` with **`0` decode allocs**).
  - **Concurrent Serving `acme-engine serve --parallel 4` (`Qwen3-0.6B-Q4_K_M`, `kv=q8`, `0` errors / `0` `503`):**

| Concurrency | `v0.11.4` (`Agg tok/s` / `E2E p95`) | `v0.12.2` (`Agg tok/s` / `E2E p95`) | **`v0.12.3`** (`Agg tok/s` / `Req/s`) | **`v0.12.3`** `TTFT p50` / `TPOT p50` / `E2E p95` | Gain vs `v0.12.2` / `v0.11.4` |
|---:|---:|---:|---:|---:|---|
| **`c=1`** | `241.2` / `273 ms` | `286.8` / `226.1 ms` | **`286.8` / `4.48`** | `8.2 ms` / **`3.39 ms`** (`p99 3.40`) / **`226.3 ms`** | `0.0%` / **`+18.9%`** |
| **`c=4`** | `221.3` / `1,399 ms` | `409.7` / `774.2 ms` | **`466.3` / `7.29`** | `17.4 ms` / **`6.37 ms`** / **`700.9 ms`** | **`+13.8%`** / **`+110.7%` (`2.11×`)** (`E2E p95 -49.9%`) |
| **`c=8`** | `246.4` / `2,183 ms` | `508.7` / `1,002.4 ms` | **`607.6` / `9.49`** | `236.0 ms` / **`6.31 ms`** (`p99 6.37`) / **`838.2 ms`** | **`+19.4%`** / **`+146.6%` (`2.47×`)** (`E2E p95 -61.6%`) |

  - **Single-stream & N-gram `Qwen3-0.6B-Q4_K_M` (`Cell 7` & `Cell 10A`):**

| Workload (`Qwen3-0.6B-Q4_K_M`, Colab T4) | ACME `v0.12.3` (`pp / tg tok/s`) | `llama.cpp` CUDA (`pp / tg tok/s`) | Delta / Notes |
|---|---:|---:|---|
| **`kv=q8` `pp512 / tg128`** *(Auto / `cuBLASLt` / No-Graphs)* | **`20,117.8 / 274.6`** · `19,694.5 / 291.4` · `19,576.2 /` **`291.7`** | `10,296.6 / 258.3` *(`-d 512`; `-d 0`: `285.4`)* | **First `kv=q8 >20k` pp (`+95.4%`)**, **`+12.9%` `-d 512`**, **`+2.2%` `-d 0`** |
| **`kv=f16` `pp512 / tg128`** *(Auto)* | **`19,760.5 / 293.7`** | `11,507.5 / 288.1` *(`-d 0`; `-d 512`: `272.7`)* | **New decode peak (`TPOT p50=3.39 / p99=3.61 ms`)**: **`+7.7%` `-d 512`**, **`+1.9%` `-d 0`** |
| **`kv=q8` `pp2048 / tg128`** *(Auto)* | **`16,945.4 / 254.3`** | `9,079.0 / 222.7` *(`-d 2048`; `-d 0`: `283.9`)* | **New `pp2048` peak**: **`+86.6%` pp**, **`+14.2%` `-d 2048`** (`TPOT p50=3.90 ms`) |
| **`--draft-ngram 3 K=4`** | **`19,134.5 / 525.9`** | `258.3` *(`-d 512`)* | **`+17.8%` vs `v0.12.2` (`446.3`)**, **`2.04×`**, `96.0%` accept |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** | **`19,229.4 / 583.0`** | `258.3` *(`-d 512`)* | **New N-gram record (`2.26×`)**, **`+22.9%` vs `v0.12.2` (`474.3`)**, `89.7%` accept |
| **5-run `--runs 5` (`kv=q8`)** | **`287.9 ± 9.2 tok/s`** (`18,247.1 ± 2,849.2` pp) | — | `p50=19,455.7 / 291.1`, `max=19,927.4 / 294.2`, `TTFT 29.1 ± 5.7 ms`, `TPOT p50=3.40 ms` |

  - **Concurrent Serving `acme-engine serve --parallel 8` (`Qwen3-0.6B-Q4_K_M`, `kv=q8`, `24` req/lvl, `0` errors / `0` `503`):**

| Concurrency | `Agg tok/s` / `Req/s` | `TTFT mean±std` (`p50 / p95 / p99 ms`) | `TPOT mean±std` (`p50 / p95 / p99 ms`) | `E2E p95 ms` | Gain vs `v0.11.4` |
|---:|---:|---:|---:|---:|---|
| **`c=1`** | **`287.6` / `4.49`** | `10.0±1.0` (`9.7 / 11.7 / 13.6`) | `3.37±0.01` (`3.37 / 3.38 / 3.38`) | **`224.0`** | **`+19.2%`** |
| **`c=4`** | **`560.6` / `8.76`** | `40.3±69.7` (`17.8 / 188.1 / 280.0`) | `6.56±0.91` (`6.27 / 8.56 / 9.63`) | **`675.4`** | **`+153.3%` (`2.53×`)** |
| **`c=8`** | **`679.7` / `10.62`** | `72.6±122.1` (`21.2 / 349.3 / 451.5`) | `10.49±1.99` (`9.62 / 14.27 / 14.31`) | **`1,040.3`** | **`+175.9%` (`2.76×`)** |

---

### `v0.12.4` — Startup Batched Graph Pre-Warm, `DEFAULT_PREFILL_CHUNK = 512`, `Q6_K r4` (`16 rows/block`) & CI ABI Gate
- **Changes implemented (`0` proc-macro crates, `0` new dependencies, `67/67` CUDA kernels, unchanged ABIs, `0` decode allocs):**
  1. **Pre-warm Batched CUDA Graphs (`B=2..=parallel.min(9)`) at `serve` startup ([`src/gpu_cuda/session.rs`](../src/gpu_cuda/session.rs), [`src/gpu_backend.rs`](../src/gpu_backend.rs), [`src/model/forward.rs`](../src/model/forward.rs), [`src/server/scheduler.rs`](../src/server/scheduler.rs)):** Added `CudaSession::warm_batched_graphs` (re-exported as `warm_batched_cuda_graphs`) to capture & instantiate `(b, kv_ty, with_argmax=true/false)` **without executing any kernel on GPU** (keeping every slot's KV cache and `kv_len == 0` untouched) before `init_tx.send(Ok(summary))`, eliminating the `~260 ms` Wave-1 cold-instantiation spike (`TTFT p99 = 280–451 ms`).
  2. **Raised `DEFAULT_PREFILL_CHUNK` from `128 → 512` ([`src/server/scheduler.rs`](../src/server/scheduler.rs)):** Matches `llama-server`'s `-ub 512` so `256–512` token prompts prefill in a single chunk instead of interleaving multiple small chunks with active decode slots.
  3. **Upgraded `acme_mmq_small_q6_k_dp4a` to `4 rows/warp` (`16 rows/block`, `Q6_K r4`, [`cuda/mmq_dp4a.cu`](../cuda/mmq_dp4a.cu), [`src/gpu_cuda/device.rs`](../src/gpu_cuda/device.rs)):** Added `q6k_swar_lane_dot_row4_tok` and `q6k_small_row4_dot` (strictly 4-byte aligned `uint32_t` loads for `212 % 8 == 4`, `36` flat scalar accumulators `a0..a8`, `b0..b8`, `c0..c8`, `d0..d8` avoiding local-memory stack frames), and updated `mmq_small_rows_per_block(Q6_K) = 16`. Targets the `151,936 × 1,024` `Q6_K` `lm_head` across `serve c=4/8` and `--draft-ngram` / `EAGLE-3`.
  4. **CI CUDA ABI & docs-hygiene gate ([`scripts/check_cuda_abi.py`](../scripts/check_cuda_abi.py), [`.github/workflows/ci.yml`](../.github/workflows/ci.yml)):** Automatically verifies `BOM_FAIL=0`, `DUP_KERNELS=0`, `KERNELS_LOADED=67 KERNELS_DEFINED=67`, `ABI_FAIL=0`, `Q6_K_ALIGN_CHECK=OK` (including `q6k_*_row4*`), `LEGACY_HITS=0`, `VERSION_IN_NON_HISTORY_HEADERS=0`, and Colab notebook JSON validity on every push/PR.
- **Measured on Google Colab NVIDIA Tesla T4 (`b7623ed`, `ptxas -v`: `flash_attn.cu` `0 B stack frame / 0 B spill`, `17,920 B` smem, `218`/`217` regs):**
  - **Parity (`Cell 4`):** `[A]` `kv=f16` PASS (`kl=1.693e-9`), `[B]` `cuBLASLt kv=q8` PASS (`kl=1.274e-9`), `[C]` `ACME_CUDA_SPLITK=0 kv=q8` PASS (`kl=7.450e-8`), `[D]` **`8/8` `cuda_parity` PASS in `6.08s`** (confirming `Q6_K r4` `16 rows/block` and startup Batched CUDA Graph pre-warming with `0` decode allocs).
  - **Concurrent Serving `acme-engine serve --parallel 8 --ctx-size 16384` (`Qwen3-0.6B-Q4_K_M`, `kv=q8`, `24` req/lvl, `0` errors / `0` `503`, `ready in 1.51s` incl. graph pre-warm):**

| Concurrency | `v0.11.4` (`Agg tok/s` / `E2E p95`) | `v0.12.3` (`Agg tok/s` / `TTFT p99` / `E2E p95`) | **`v0.12.4`** (`Agg tok/s` / `Req/s`) | **`v0.12.4`** `TTFT (p50/p95/p99)` / `TPOT (p50/p95/p99)` / `E2E p95` | Gain vs `v0.12.3` / `v0.11.4` |
|---:|---:|---:|---:|---:|---|
| **`c=1`** | `241.2` / `273 ms` | `287.6` / `13.6 ms` / `224.0 ms` | **`278.5` / `4.35`** | `10.0 / 18.5 / 19.3 ms` · `3.43 / 3.56 / 3.57 ms` · `241.2 ms` | `-3.2%` / **`+15.5%`** |
| **`c=4`** | `221.3` / `1,399 ms` | `560.6` / `280.0 ms` / `675.4 ms` | **`605.8` / `9.47`** | `14.1 / 69.3 /` **`97.5 ms`** · **`6.26 / 6.94 / 7.20 ms`** · **`495.3 ms`** | **`+8.1%`** (`TTFT p99 -65.2%`) / **`+173.7%` (`2.74×`)** |
| **`c=8`** | `246.4` / `2,183 ms` | `679.7` / `451.5 ms` / `1,040.3 ms` | **`809.0` / `12.64`** | `25.2 / 138.7 /` **`169.7 ms`** · **`9.02 / 10.34 / 10.35 ms`** · **`740.5 ms`** | **`+19.0%`** (`TTFT p99 -62.4%`) / **`+228.3%` (`3.28×`)** (`E2E p95 -66.1%`) |

  - **Single-stream, N-gram & 5-run `Qwen3-0.6B-Q4_K_M` (`Cell 7` & `Cell 10A`):**

| Workload (`Qwen3-0.6B-Q4_K_M`, Colab T4) | ACME `v0.12.4` (`pp / tg tok/s`) | `llama.cpp` CUDA (`pp / tg tok/s`) | Delta / Notes |
|---|---:|---:|---|
| **`kv=q8` `pp512 / tg128`** *(Auto / `cuBLASLt` / No-Graphs / MMQ)* | **`19,645.8 / 292.6`** · `19,688.4 / 291.5` · `19,581.4 / 292.8` · `3,754.0 /` **`294.8`** | `10,158.6 / 284.2` *(`-d 0`)* · **`256.6`** *(`-d 512`)* | **`+93.4%` pp**, **`+14.0%` `-d 512`**, **`+3.0%` `-d 0`** (`MMQ TPOT p50=3.39 / p99=3.46 ms`) |
| **`kv=f16` `pp512 / tg128`** *(Auto)* | **`20,326.4 / 293.6`** | `11,454.9 / 285.9` *(`-d 0`)* · **`272.8`** *(`-d 512`)* | **New `pp512` record (`+77.4%`)**, **`+7.6%` `-d 512`**, **`+2.7%` `-d 0`** (`TPOT p50=3.38 ms`) |
| **`kv=q8` `pp2048 / tg128`** *(Auto)* | **`16,647.8 / 253.5`** | `9,027.7 / 280.4` *(`-d 0`)* · **`222.8`** *(`-d 2048`)* | **`+84.4%` pp**, **`+13.8%` `-d 2048`** (`TPOT p50=3.92 ms`) |
| **`--draft-ngram 3 K=4`** | **`19,010.9 / 530.4`** | `256.6` *(`-d 512`)* | **`2.07×`**, `96.0%` accept (`+0.9%` vs `v0.12.3`) |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** | **`19,229.7 / 588.1`** | `256.6` *(`-d 512`)* | **New N-gram record (`2.29×`)**, `89.7%` accept (`+0.9%` vs `v0.12.3`) |
| **5-run `--runs 5` (`kv=q8`)** | **`18,510.9 ± 1,512.0 / 287.2 ± 0.9`** | — | `p50=19,162.7 / 287.5`, `min=285.8`, `max=288.0`, `TTFT 28.1 ± 2.5 ms`, `TPOT 3.48 ± 0.11 ms` (`p50=3.45 ms`) |

---

### `v0.12.5` — GGUF/HTTP Security Hardening, `slot_ctx` Auto-Clamp, CI Shader/Lavapipe & `benchmarks/`
- **Addresses code-review security, correctness, and reproducibility findings:**
  1. **GGUF metadata DoS protection ([`src/model/config.rs`](../src/model/config.rs), [`src/model/weights.rs`](../src/model/weights.rs)):** Added safe upper ceilings (`MAX_MODEL_LAYERS=512`, `MAX_MODEL_DIM=131_072`, `MAX_MODEL_FFN_LEN=1_048_576`, `MAX_MODEL_HEADS=4_096`, `MAX_MODEL_HEAD_DIM=4_096`, `MAX_MODEL_VOCAB=4_194_304`, `MAX_MODEL_CTX=16_777_216`), `head_count * head_dim` overflow guard, and `g.tensors().len() >= n_layers * 9 + 2` check before `Vec::with_capacity`. Eliminates the ~1 TB allocation abort on `block_count = 2147483647`.
  2. **Slowloris total-request deadline ([`src/server/http.rs`](../src/server/http.rs)):** Replaced per-read idle timeout with a single `deadline = Instant::now() + read_timeout_ms`, refreshing `set_read_timeout(remaining)` before every header read and body chunk, returning **`408 Request Timeout`** (`request_timeout`).
  3. **Auto-clamped `slot_ctx` for small-context models ([`src/server/scheduler.rs`](../src/server/scheduler.rs)):** Clamps `total_ctx / parallel` down to `model.cfg.n_ctx` with a stderr warning so default `acme-engine serve` starts cleanly on `ctx=512` models.
  4. **Regression tests ([`tests/server_hardening.rs`](../tests/server_hardening.rs)):** Added `slowloris_trickle_bytes_hits_total_deadline_and_recovers`, `malicious_block_count_gguf_returns_error_without_abort`, and `serve_defaults_start_cleanly_on_small_ctx_model`; updated `slow_client_hits_read_timeout_and_releases_worker` to assert `408`.
  5. **CI/Release hardening & toolchain alignment ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml), [`.github/workflows/release.yml`](../.github/workflows/release.yml), [`Dockerfile`](../Dockerfile)):** Aligned `Dockerfile` to `rust:1.97-slim-bookworm` matching `rust-toolchain.toml`; added `.comp → .spv` compilation + `spirv-val` verification and Mesa Lavapipe Vulkan smoke test in Linux CI; added `cargo test --release --locked --lib --test server_hardening --test gguf_parse --test json` before packaging in `release.yml`.
  6. **Reproducible `benchmarks/` & README clarity ([`benchmarks/README.md`](../benchmarks/README.md), [`benchmarks/v0.12.4_colab_t4_qwen3_0.6b.json`](../benchmarks/v0.12.4_colab_t4_qwen3_0.6b.json), [`README.md`](../README.md), [`README.vi.md`](../README.vi.md)):** Committed raw `v0.12.4` Colab T4 JSON results with exact reproduction commands, added an explicit best-vs-best CPU (`kv=f16`) comparison note, and simplified the CUDA table footer.

---

### `v0.12.6` — Non-Blocking Per-Round Speculative Streaming & CI Fixes
- **Resolves code-review Finding #2 (speculative decoding blocking the scheduler):**
  1. **Split `start_session` + `step_round` APIs ([`src/speculative.rs`](../src/speculative.rs), [`src/eagle3.rs`](../src/eagle3.rs), [`src/lib.rs`](../src/lib.rs)):** Added `SpeculativeSessionState`, `PromptLookupSessionState`, and `Eagle3SessionState` (moving `bypass_remaining`, `low_accept_streak`, and `bypass_window` into per-slot state so concurrent EAGLE-3 slots never collide). Rewrote `generate()` across all 3 runners as thin loops over `start_session` + `step_round`.
  2. **Non-blocking scheduler interleaving, streaming & early cancellation ([`src/server/scheduler.rs`](../src/server/scheduler.rs)):** Replaced the 3 blocking `runner.generate(...)` loops with a single unified per-tick loop running one draft-verify round per active `Decoding` slot. Allocated per-slot shared-weight `draft_session` instances via `Session::with_shared_slot`, added `emit_speculative_tokens` for per-round TTFT/TPOT tracking, and honored `cancel_flag` and dropped `event_tx` receivers immediately to abort and return slots to `Idle`.
  3. **Regression tests ([`tests/server_hardening.rs`](../tests/server_hardening.rs)):** Added `speculative_ngram_streams_incrementally_and_honors_cancel` and `speculative_ngram_interleaves_concurrent_slots_without_blocking`.
- **Includes bundled CI fixes already merged on `main`:**
  - `7f630ca`: replaced `coopmat<...> tiles[4] = {...}` with the `STORE_TILE` macro in all 7 `src/gpu_vk/shaders/matmul_*_coopmat.comp` shaders for `glslang 16.2.0` + `spirv-val 2026.1`.
  - `948d5a2`: added `catch_unwind` + `has_panic: AtomicBool` + `worker_panic` forwarding in [`src/thread_pool.rs`](../src/thread_pool.rs) to prevent silent worker death / deadlock under Linux `--release`.

---

### `v0.13.0` — Production Serving Operations Pack (Keep-Alive, `504` Timeout, NDJSON Logs & Soak Harness)
- **Delivers Phase 1 of production serving improvements (`0` new crates, `0` proc-macros):**
  1. **RFC 7230 HTTP/1.1 Keep-Alive ([`src/server/http.rs`](../src/server/http.rs)):** Reuses persistent TCP connections with `--keep-alive-timeout-ms` (default `5000 ms`; `0` disables) and `--keep-alive-max-requests` (default `100`). Uses sliced `100 ms` idle reads for fast shutdown while enforcing the Slowloris total-request deadline as soon as the first byte of the next request arrives. Emits `Connection: keep-alive` + `Keep-Alive: timeout=..., max=...` on non-streaming `Content-Length` responses; SSE stays `Connection: close`.
  2. **Per-request inference timeout ([`src/server/scheduler.rs`](../src/server/scheduler.rs), [`src/server/routes.rs`](../src/server/routes.rs)):** Added `--request-timeout-ms` (default `0` = unlimited), `GenerationRequest::deadline`, and `StreamEvent::Timeout`. Expired queued or active requests release their slot immediately, return HTTP **`504 Gateway Timeout`** (`inference_timeout`) or an SSE error + `[DONE]`, and increment `acme_requests_timed_out_total`.
  3. **Structured JSON logging ([`src/server/log.rs`](../src/server/log.rs), [`src/main.rs`](../src/main.rs)):** Added zero-dependency `ServerLogger` emitting single-line NDJSON records under `--log-json` (`server_start` and `http_request` with `request_id`, `method`, `path`, `status`, `stream`, `keep_alive`, `duration_ms`, `prompt_tokens`, `completion_tokens`, `finish_reason`, `error_code`).
  4. **New Prometheus metrics ([`src/server/metrics.rs`](../src/server/metrics.rs)):** Added lock-free `acme_http_keepalive_requests_total` and `acme_requests_timed_out_total` counters to `GET /metrics`.
  5. **Long-running soak & leak-detection harness ([`tools/soak_serve.py`](../tools/soak_serve.py)):** Pure Python stdlib harness driving mixed Keep-Alive + SSE + intentional mid-stream disconnects while tracking `slots_busy`, `connections_active`, error rate, and RSS growth against a post-warmup baseline.
  6. **Regression tests ([`tests/server_hardening.rs`](../tests/server_hardening.rs)):** Added `http_keep_alive_reuses_connection_and_respects_max_requests`, `inference_request_timeout_returns_504_and_frees_slot`, and `structured_json_logging_emits_valid_ndjson_records` (`13/13` PASS).

---

### `v0.14.0` — SentencePiece BPE / Unigram Tokenizer & Pure NDJSON `--log-json`
- **Expands GGUF tokenizer coverage (`0` new crates, `0` proc-macros):**
  1. **New [`src/tokenizer/spm.rs`](../src/tokenizer/spm.rs):** Implements **O(N log N) SentencePiece BPE** (`llama` / `spm`, score-prioritized `BinaryHeap`) and **exact Viterbi SentencePiece Unigram** (`t5` / `unigram`), `' ' → '▁'` normalization (`add_space_prefix`), `<0x00>..<0xFF>` byte fallback for Vietnamese/emoji, and multi-byte safe streaming `decode_one`.
  2. **Seamless [`Bpe`](../src/tokenizer/bpe.rs) & XGrammar [`VocabTrie`](../src/grammar/trie.rs) integration:** Supports `tokenizer.ggml.model` ∈ `{gpt2, llama, spm, t5, unigram}`, reads `tokenizer.ggml.scores`, `tokenizer.ggml.unknown_token_id`, and `tokenizer.ggml.add_space_prefix`; adds `<end_of_turn>` to `stop_ids`/`is_stop`; excludes `<unk>`/`unused`/`control` from `VocabTrie`.
  3. **100% pure NDJSON `--log-json` ([`src/server/scheduler.rs`](../src/server/scheduler.rs), [`src/server/log.rs`](../src/server/log.rs), [`src/server/routes.rs`](../src/server/routes.rs)):** Routes the `slot_ctx` clamp warning through `ServerLogger::log_slot_ctx_clamped` (`{"event":"slot_ctx_clamped","level":"warn",...}`) when `--log-json` is enabled.
  4. **Tests ([`src/tokenizer/spm.rs`](../src/tokenizer/spm.rs), [`tests/gguf_parse.rs`](../tests/gguf_parse.rs), [`tests/error_cases.rs`](../tests/error_cases.rs), [`tests/server_hardening.rs`](../tests/server_hardening.rs)):** Added 4 SPM/Unigram + Grammar unit tests, full GGUF `llama`/`t5` round-trip test (`Val::ArrF32`), updated `case_16` to `"unsupported_tok"`, and verified `slot_ctx_clamped` NDJSON output.

---

### `v0.15.0` — SentencePiece Chat Templates (`auto` / `llama2` / `mistral` / `gemma`) & Modular Core Refactor
- **Completes SentencePiece model UX and breaks up the two largest non-SIMD files (`0` new crates, `0` proc-macros, `0` behavior regression):**
  1. **New built-in chat templates & GGUF auto-detection ([`src/tokenizer/template.rs`](../src/tokenizer/template.rs), [`src/tokenizer/bpe.rs`](../src/tokenizer/bpe.rs)):** Added `Template::Auto`, `Template::Llama2` (`<s>[INST] <<SYS>>...<</SYS>> ... [/INST] ... </s>`), `Template::Mistral` (`<s>[INST] ... [/INST]...</s>`), and `Template::Gemma` (`<bos><start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n`). `Template::detect_from_gguf` inspects `tokenizer.chat_template`, `general.architecture`, `tokenizer.ggml.model`, `general.name`, and vocab markers (`<|im_start|>`, `<start_of_turn>`) without cloning the full vocabulary array. Wired `--template auto` as default across `generate`, `chat`, `serve`, and `inspect` (including per-template `closing_suffix()` and leading BOS handling).
  2. **Modular CUDA session split (`src/gpu_cuda/session.rs` → `src/gpu_cuda/session/`):** Split the 4,490-line file into 6 cohesive submodules (`mod.rs`, `kernels.rs`, `layer.rs`, `single.rs`, `eagle.rs`, `batched.rs`) keeping public exports identical, and updated [`scripts/check_cuda_abi.py`](../scripts/check_cuda_abi.py) to audit all submodule files (`67/67` kernels, `ABI_FAIL=0`).
  3. **Modular CLI split (`src/main.rs` → `src/main.rs` + `src/cli/`):** Reduced `src/main.rs` from 2,908 lines to a 51-line dispatcher backed by `src/cli/{mod,options,generate,bench,inspect,tools}.rs`.
  4. **Tests ([`src/tokenizer/template.rs`](../src/tokenizer/template.rs), [`src/cli/options.rs`](../src/cli/options.rs), [`tests/gguf_parse.rs`](../tests/gguf_parse.rs), [`tests/server_hardening.rs`](../tests/server_hardening.rs)):** Added unit tests for `llama2`/`mistral`/`gemma`/`auto` rendering & detection, CLI flag parsing, synthetic GGUF template auto-detection, and end-to-end `/v1/chat/completions` auto-detect on a synthetic Mistral GGUF.
- **Verified Colab Tesla T4 Hardware Results (`acme-engine 0.15.0`, `5.0 MB` binary, `0 B` stack frame / `0 B` spill in `flash_attn.cu` & `mmq_dp4a.cu`):**

| Check / Workload | Result | Notes |
|---|---:|---|
| **`parity` (`MMQ kv=f16`, `cuBLASLt kv=q8`, `Split-K=0 kv=q8`)** | **3/3 PASS** | `MMQ kv=f16 logits 1-cos = 3.38e-10`, `top5 = 5/5` |
| **`cuda_parity` hardware suite (`--release`)** | **`8/8` PASS (`6.40s`)** | Confirms zero regression after `src/gpu_cuda/session/` 6-module split |
| **60s CUDA Soak (`Qwen3-0.6B-Q4_K_M`, `--parallel 4 --log-json`)** | **`1,192` req (`0` err, `0.00%`)** | `1,154` OK / `38` cancel / `741` Keep-Alive / `0` timeout · `P50/P95/P99 = 202.61/244.58/306.45 ms` · `slots_busy=0` · **`RSS +0.11%`** · **`1,204/1,204` valid NDJSON** (`ready in 1.57s`) |
| **`Mistral-7B-Instruct-v0.3-Q4_K_M` (`pp512/tg128`, 3 runs, `kv=q8`)** | **`1,409.0 ± 2.7 / 40.9 ± 0.1 tok/s`** | `TTFT 363.4 ± 0.7 ms`, `TPOT 24.45 ± 0.12 ms` (`p99 24.98 ms`), `kv=72.0 MB`, `rss=8,802 MB`; `inspect` detected `chat_template: mistral`, `0` unsupported tensors; `generate` & `serve` `/v1/chat/completions` (`--template auto --llamacpp-layout`) returned HTTP `200` coherent replies |

---

### `v0.16.0` — PagedAttention (`KV_BLOCK_SIZE = 16`), Cross-Slot Prefix Sharing & Invisible Preemption
- **Replaces rigid `slot_ctx = total_ctx / parallel` partitioning with a shared block-based KV pool (`0` new crates, `0` proc-macros):**
  1. **Block allocator & chained prefix hashing ([`src/kv_paged.rs`](../src/kv_paged.rs)):** `KV_BLOCK_SIZE = 16` physical blocks, deterministic 128-bit chained `BlockHash`, `SlotBlockTable` with O(1) incremental `last_sealed_hash`, and `KvBlockAllocator` supporting `match_prefix`, `can_admit`, `pin_blocks`, `alloc_one`/`alloc_blocks`, `seal_block`, `release_blocks`, LRU eviction, and `truncate_blocks`.
  2. **CPU paged pool & Flash-Attention ([`src/kv_cache.rs`](../src/kv_cache.rs), [`src/ops/flash_attn.rs`](../src/ops/flash_attn.rs), [`src/model/layer.rs`](../src/model/layer.rs), [`src/model/forward.rs`](../src/model/forward.rs)):** Added `CpuPagedKvPool` (`Arc<RwLock<KvCache>>`), `flash_attention_decode_paged` / `flash_attention_prefill_paged` (`F32`/`F16`/`Q8`, bit-exact with contiguous KV), `forward_layer*_paged`, and `Session` APIs (`with_paged_cpu_pool`, `with_paged_pool`, `with_shared_paged_slot`, `is_paged_kv`, `paged_pool_blocks`, `set_paged_block_table`, `set_paged_pos`).
  3. **Native CUDA paged kernels (`67 → 71`) & Batched CUDA Graphs ([`cuda/common.cuh`](../cuda/common.cuh), [`cuda/ops.cu`](../cuda/ops.cu), [`cuda/flash_attn.cu`](../cuda/flash_attn.cu), [`src/gpu_cuda/`](../src/gpu_cuda/)):** Added `AcmePagedSlotDesc` (32 B), `CudaKvPool`, `acme_qk_norm_rope_kv_append_paged` (27 args), `acme_qk_norm_rope_kv_append_paged_batched` (23 args), `acme_flash_attn_prefill_paged` (17 args), and `acme_flash_attn_decode_splitk_part_paged_batched` (17 args). Fixed-address per-slot block tables keep Batched CUDA Graphs (`B=2..9`, keyed by `(b, kv_ty, with_argmax, is_paged)`) compatible with paged mode. Updated [`scripts/check_cuda_abi.py`](../scripts/check_cuda_abi.py) (`71/71`, `ABI_FAIL=0`).
  4. **Scheduler, CLI & Prometheus observability ([`src/server/scheduler.rs`](../src/server/scheduler.rs), [`src/server/metrics.rs`](../src/server/metrics.rs), [`src/server/routes.rs`](../src/server/routes.rs), [`src/cli/options.rs`](../src/cli/options.rs), [`src/cli/generate.rs`](../src/cli/generate.rs)):** Added default-on `--kv-paged` (toggle `--no-kv-paged`, auto-fallback for `kvbits`/`shift`/speculative/non-CUDA-or-CPU backends), cross-slot active+LRU prefix matching, admission control, invisible preemption under tight block pools (preserving already-streamed SSE tokens without duplication), and 4 Prometheus metrics: `acme_kv_blocks_total`, `acme_kv_blocks_used`, `acme_kv_blocks_cached_prefix`, `acme_kv_preemptions_total`.
  5. **Tests ([`tests/paged_kv.rs`](../tests/paged_kv.rs), [`tests/cuda_parity.rs`](../tests/cuda_parity.rs)):** Added 4 CPU/server integration tests covering shuffled-block bit-exact parity (`F32`/`F16`/`Q8`), cross-slot prefix sharing metrics, dynamic long context exceeding `total_ctx / parallel`, and tight 4-block pool preemption recovery matching deterministic single-request baselines; plus CUDA test #9 `test_cuda_paged_attention_parity_and_batched_graphs` (`#[cfg(feature = "gpu-cuda")]`, pending Colab T4 run).

---

### `v0.16.1` — Patch: CUDA `ops.cu` `kv_pos` Hotfix & Colab PagedAttention T4 Suite
- **Fixes the `nvcc` build error caught by Release `v0.16.0` (`53258362409`) on Windows/Linux CUDA runners and prepares full T4 verification:**
  1. **CUDA hotfix ([`cuda/ops.cu`](../cuda/ops.cu)):** Restored `pos → kv_pos` at lines `541` and `560` inside `qk_norm_rope_kv_append_impl` (leaving packed kernels at lines `956, 975, 1208, 1227` on `pos`).
  2. **Static ABI regression guard ([`scripts/check_cuda_abi.py`](../scripts/check_cuda_abi.py)):** Added `OPS_KV_POS_CHECK` verifying `qk_norm_rope_kv_append_impl` never uses `n_ctx + pos` and packed kernels never reference `kv_pos` (`71/71`, `ABI_FAIL=0`, `AUDIT_OVERALL=PASS`).
  3. **Colab T4 PagedAttention verification ([`notebooks/acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb)):** Extended Cell 3 `ptxas -v` to report register/spill stats for the new paged kernels (`flash_attn.cu` & `ops.cu`) and added **Section 12** comparing `--kv-paged` vs `--no-kv-paged` (`--parallel 8`), testing dynamic long context (`> 1024` tokens) + cross-slot prefix sharing, and verifying tight 8-block CUDA preemption recovery (`exact_match`, `0` leaked blocks).
- **Verified Colab Tesla T4 `v0.16.1` Hardware Results (`5.3 MB` binary, CI `53261025817` & Release `53261031845` green):**

| Kernel / Check (`sm_75`) | Result | Regs / SMEM / Spill |
|---|---:|---:|
| `acme_flash_attn_decode_splitk_part_paged_batched` | PASS | `56` regs · `4,128 B` smem · **`0 B` stack / `0 B` spill** |
| `acme_flash_attn_prefill_paged` | PASS | `179` regs · `17,920 B` smem · **`0 B` stack / `0 B` spill** |
| `acme_qk_norm_rope_kv_append_paged_batched` | PASS | `55` regs · `4,096 B` smem · **`0 B` stack / `0 B` spill** |
| `acme_qk_norm_rope_kv_append_paged` | PASS | `54` regs · `4,096 B` smem · **`0 B` stack / `0 B` spill** |
| `parity` (`[A]/[B]/[C]`) | **3/3 PASS** | `MMQ kv=f16`, `cuBLASLt kv=q8`, `Split-K=0 kv=q8` |
| `cuda_parity` (`--release`) | `8/9` PASS | Test #9 caught generic fallback `t_base = blockIdx.y * 4u` mismatch (fixed in `v0.16.2`) |

---

### `v0.16.2` — Patch: PagedAttention CUDA Prefill Row Indexing & `batch=1` Slot Descriptor Upload
- **Fixes both PagedAttention CUDA edge cases identified during `v0.16.1` Colab T4 testing:**
  1. **Generic paged prefill indexing ([`cuda/flash_attn.cu`](../cuda/flash_attn.cu)):** Changed `const uint32_t t_base = blockIdx.y * 4u;` to `const uint32_t t_base = blockIdx.y * blockDim.y;` inside `acme_flash_attn_prefill_paged` to match the `(32, 8, 1)` launch in `src/gpu_cuda/session/layer.rs` for non-64/128 `head_dim` (fixing `test_cuda_paged_attention_parity_and_batched_graphs` failure `cos=0.999609, max_abs=0.1214` on `selftest` `head_dim = 8` where rows `24..35` were skipped).
  2. **Non-graph `batch == 1` paged descriptor upload ([`src/gpu_cuda/session/single.rs`](../src/gpu_cuda/session/single.rs)):** Uploaded `paged_slot_desc_dev` inside `CudaSession::run_forward_internal` whenever `batch == 1 && !use_dev_meta && self.is_paged()` so 1-token prefill, chunked prefill tails, and 1-token prefix-cache suffixes always pass a valid `block_table_ptr` and `pos` to `acme_flash_attn_decode_splitk_part_paged_batched` (removing duplicate uploads in `step_gpu`, `step_gpu_topk`, `trace_step_gpu`, and `trace_step_token_gpu`; CUDA Graph paths remain on `update_graph_meta`).
  3. **Static guard & expanded parity test ([`scripts/check_cuda_abi.py`](../scripts/check_cuda_abi.py), [`tests/cuda_parity.rs`](../tests/cuda_parity.rs)):** Added `PAGED_PREFILL_TBASE_CHECK` (`blockIdx.y * blockDim.y` required, `blockIdx.y * 4u` forbidden inside `acme_flash_attn_prefill_paged`) and expanded `test_cuda_paged_attention_parity_and_batched_graphs` with a fresh 1-token paged prefill check (`p2`, before any `step()`) and a 1-token multi-block continuation prefill check (`p0` at `pos = 36`).

---

### `v0.16.3` — Patch: PagedAttention WMMA FA2 Warp Deadlock & Union SMEM Fix
- **Fixes the 21-minute Colab T4 Cell 12 hang on `Qwen3-0.6B` (`head_dim = 128`) and hardens WMMA paged prefill:**
  1. **Odd-batch GPU warp deadlock ([`cuda/flash_attn.cu`](../cuda/flash_attn.cu)):** Replaced the conditional `if (gt < batch) { __shfl_sync(ACME_FULL_WARP_MASK, inv_l, rr * 2u); ... }` epilogue in `flash_attn_prefill_wmma_paged` (which permanently deadlocked lanes `0..15` on `SHFL.SYNC` against lanes `16..31` on `__syncwarp()` whenever `batch` was odd) with the proven bank-free `float4` epilogue (`stride = 20u`, per-lane `inv_l`, zero `__shfl_sync`).
  2. **Union SMEM aliasing & rescale barrier ([`cuda/flash_attn.cu`](../cuda/flash_attn.cu)):** Mirrored non-paged `flash_attn_prefill_wmma` inside `flash_attn_prefill_wmma_paged`: unconditional `accS0`/`accS1` store + `__syncwarp()`, `float4` load of `sWork[sg].sS` into `v[16]` + `__syncwarp()` before writing `sWork[sg].sP` (`all_causal` log2/exp2 online softmax), and `__syncwarp()` barriers around every `sP`/`sS` reuse during 2-tile (`td += 2u`) `accO` rescaling.
  3. **Static guard & `head_dim = 128` odd-batch hardware test ([`scripts/check_cuda_abi.py`](../scripts/check_cuda_abi.py), [`tests/cuda_parity.rs`](../tests/cuda_parity.rs)):** Added `PAGED_WMMA_SYNC_CHECK` (forbids `__shfl_sync` and `if (gt < batch)` inside `flash_attn_prefill_wmma_paged`, requires `const float4* s_row4`) and added test #10 `test_cuda_paged_attention_wmma_hd128_odd_batch_parity` (`head_dim = 128`, odd `35`-token prefill, `24`-token prefill, fresh `1`-token prefill, `1`-token continuation at `pos = 35`, single decode, and `B=2` Batched CUDA Graphs across `F32`/`F16`/`Q8`).
- **Verified Colab Tesla T4 `v0.16.3` Hardware Results (`fafc6e4`, CI [`53268119297`](https://github.com/acmeai-vn/acme-engine/actions/runs/53268119297) & Release [`53268124878`](https://github.com/acmeai-vn/acme-engine/actions/runs/53268124878) green):**

| Check / Workload (`Qwen3-0.6B-Q4_K_M`, `kv=q8`) | `kv-paged=ON` | `kv-paged=OFF` | Notes |
|---|---:|---:|---|
| **`parity` (`[A]/[B]/[C]`)** | **3/3 PASS** | — | `MMQ kv=f16 logits 1-cos = 3.38e-10`, `top5=5/5` |
| **`cuda_parity` (`--release`)** | **`10/10` PASS (`12.28s`)** | — | Includes `head_dim=8` (#9) & `head_dim=128` odd-35 (#10) |
| **`[A]` Serve `c=1` (`--parallel 8`, `ctx=16384`)** | **`234.2 tok/s`** (`TTFT p95 48.8 ms`, `TPOT p95 3.62 ms`) | `287.4 tok/s` (`8.5 ms`, `3.41 ms`) | `-18.5%` (non-fused paged prefill + 1-head paged Split-K) |
| **`[A]` Serve `c=4`** | **`457.7 tok/s`** (`TTFT p95 145.3 ms`, `TPOT p95 8.07 ms`) | `611.0 tok/s` (`68.9 ms`, `6.89 ms`) | `-25.1%` |
| **`[A]` Serve `c=8`** | **`562.3 tok/s`** (`TTFT p95 343.1 ms`, `TPOT p95 13.28 ms`) | `799.4 tok/s` (`131.7 ms`, `10.27 ms`) | `-29.7%`, `ready in 2.02s` vs `1.51s` |
| **`[A]` Prefix cache hits (`74` total req)** | **`73/74` (`98.6%`, `22,192` tok, `315` blocks)** | `66/74` (`89.2%`, `20,724` tok) | Cross-slot sharing, `kv_blocks_used=0`, `preemptions=0` |
| **`[B]` Dynamic long context (`--parallel 4`, `ctx=4096`)** | **HTTP `200`, `1,548` tok** | blocked (`1,024` slice) | Exceeds legacy fixed slice `4096 / 4 = 1024` |
| **`[B]` Concurrent 4-slot prefix sharing** | **HTTP `200×4`, `3` hits / `1,536` tok** | — | `kv_blocks_used=0` |
| **`[C]` Tight-pool CUDA preemption (`8` blocks, `A=54, B=57`)** | **HTTP `(200, 200)`, `preemptions=1`** | — | **`exact_match_A=True, exact_match_B=True`**, `kv_blocks_used=0` |

---

### `v0.16.4` — Perf: Fused QKV/Direct-F16 Paged Prefill, `Auto >= 10` `cuBLASLt` & 2-Head GQA Paged Split-K
- **Closes the `-18.5%..-29.7%` `--kv-paged` vs `--no-kv-paged` CUDA serving gap identified on T4 `v0.16.3` (`71 → 74` kernels, `0` ABI breaks):**
  1. **Fused QKV & Direct-F16 paged prefill ([`cuda/ops.cu`](../cuda/ops.cu), [`cuda/flash_attn.cu`](../cuda/flash_attn.cu), [`src/gpu_cuda/session/layer.rs`](../src/gpu_cuda/session/layer.rs)):** Extracted shared `qk_norm_rope_kv_append_packed_impl` and `qk_norm_rope_kv_append_packed_f16_impl` (`rope_pos`/`kv_pos` split), added **`acme_qk_norm_rope_kv_append_packed_paged`** (`24` params) and **`acme_qk_norm_rope_kv_append_packed_f16_paged`** (`25` params), templated `flash_attn_prefill_wmma_paged<OUT_F16, HEAD_DIM>`, and added **`acme_flash_attn_prefill_paged_f16`** (`18` params). Enabled both `fused_qkv_ok` and `use_fa_f16` under `is_paged`.
  2. **`Auto` `cuBLASLt` threshold `batch >= 10` ([`src/gpu_cuda/session/kernels.rs`](../src/gpu_cuda/session/kernels.rs), [`src/gpu_cuda/session/mod.rs`](../src/gpu_cuda/session/mod.rs)):** Switched `CudaPrefillMode::Auto` from `batch >= 64` to `batch >= 10` (`2..=9` stays on `mmq_small`) and pre-warmed `cuBLASLt` heuristics at `m = 16` (`[16, 512, batch_cap]`), eliminating the `BM=64` WMMA penalty on `10..16`-token block-aligned paged prefix-hit suffixes (`c=1 TTFT p95 = 48.8 ms` in `v0.16.3`).
  3. **2-head GQA-fused paged Split-K decode ([`cuda/flash_attn.cu`](../cuda/flash_attn.cu)):** Upgraded `acme_flash_attn_decode_splitk_part_paged_batched` (`Q8` `dp4a` and `F16` `uint2` `head_dim = 128`) to a 2-head GQA-fused `g += 2u` loop with `2×` unrolled `p`/`p+4` reads and intra-block `block_table` caching (`b0`/`b1` reused when `(p & 15) < 12`), halving paged KV bandwidth traffic for `group_sz >= 2`.
  4. **Static ABI audit & Colab Cell 3 ([`scripts/check_cuda_abi.py`](../scripts/check_cuda_abi.py), [`notebooks/acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb)):** Updated audit to `74/74` kernels (`ABI_FAIL=0`), extended `OPS_KV_POS_CHECK` across all three `*_impl` helpers, scoped `PAGED_WMMA_SYNC_CHECK` strictly to the epilogue, and added the 2 new packed paged kernels to Cell 3 `ptxas -v`.
