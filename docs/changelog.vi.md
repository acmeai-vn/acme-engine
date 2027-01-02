<p align="center">
  <a href="changelog.md">English</a> | <a href="changelog.vi.md">Tiếng Việt</a>
</p>

# Lịch sử phiên bản & Công nghệ — ACME Engine

Tài liệu này theo dõi đầy đủ từng phiên bản của **ACME Engine (`acme-engine`)**. Mỗi mốc ghi rõ:
1. **Công nghệ / kỹ thuật áp dụng** (kèm link tài liệu gốc & spec/code nội bộ).
2. **Vấn đề / điểm nghẽn được khắc phục**.
3. **Kết quả đo thực tế** (trên máy chuẩn `AMD Ryzen 7 7840HS + AMD Radeon 780M Graphics` cho CPU/`wgpu`/Vulkan và `Google Colab NVIDIA Tesla T4` cho Native CUDA `v0.10.x`, model `Qwen3-0.6B` & `MiniMind-3`).

> Mốc so sánh đối thủ: **`llama.cpp b13141`** (Vulkan `-ngl 99 -fa 1` trên `qwen3-0.6b-q4_k_m-pad.gguf`): `pp512 / tg128` = **`2393.88 / 79.79 tok/s`** (`kv=q8_0`), **`2594.68 / 79.94 tok/s`** (`kv=f16`).

---

## Bảng tổng quan tiến hóa

| Phiên bản | Commit / Trạng thái | `Qwen3-0.6B` `pp512 / tg128` | Cột mốc chính |
|---|---|---:|---|
| **`v0.0.0` (`v0`)** | nền tảng | `1.5 / 1.4` *(1T `scalar` `F16`, 16/16)* | Chạy được model GGUF đầu tiên bằng Rust thuần, `0` proc-macro |
| **`v0.1.0` (`v1`)** | đa luồng + SIMD | `45.6 / 33.3` *(8T `avx2` `Q4_0`)* | `Q8_0`/`Q4_0`, `ThreadPool`, `AVX2`/`NEON`, chat CLI |
| **`v0.2.0` (`v2`)** | K-quant + Flash-Attn CPU | `167.4 / 26.4` *(8T `avx512` `Q4_K_M + q8`)* | `Q4_K_M`/`Q6_K`, `AVX-512`, `KV q8`/`shift`, Flash-Attention CPU |
| **`v0.3.0` (`v3`)** | GPU `wgpu` đầu tiên | `474.0 / 51.5` *(Full-GPU `wgpu`)* | Hybrid/Full-GPU qua WebGPU (`WGSL`), vượt CPU `2.83×` prefill |
| **`v0.4.0` (`v4`)** | Serving & Speculative | `468.4 / 51.6` *(Full-GPU `wgpu`)* | OpenAI HTTP/SSE, Grammar/`VocabTrie`, Tool Calling, Speculative, Continuous Batching |
| **`v0.5.0` (`v5`)** | Tối ưu CPU/GPU lớn | `759.9 / 66.5` *(GPU)* · `558.6 / 63.5` *(CPU)* | `Repacked4x4`, 1-submit `wgpu`, `KV Q8_G`, **CPU `q8` decode vượt `llama.cpp` +71.7%** |
| **`v0.6.0` (`v6`)** | Kernel VNNI & Split-K | `746.2 / 62.8` *(Win Balanced)* | Fused norm/swiglu+quant, `Repacked8x8`, Split-K `wgpu`, `vec4` GEMV |
| **`v0.6.1` (`v6.1`)** | Vá nút thắt CPU | `792.9 / 71.6` *(GPU)* · `522.5 / 70.4` *(CPU)* | Dynamic stealing grain `[1..16]`, GQA KV-sharing, L1D `MT=8`, load nhanh `2.6×` |
| **`v0.7.0` (`v7`)** | `b5d3940` | `1567.4 / 78.7` *(Native Vulkan)* | Native Vulkan 1.3 (`ash`, `coopmat` + `dp4a`), **Prefill tăng `2.04×` `wgpu`** |
| **`v0.7.1` (`v7.1`)** | `620eb78` | `2428.2 / 76.3` *(Vulkan `Q4_K_M q8`)* | `coopmat_128` `128×64`, `uvec4` group-8, fused RoPE/KV — **Prefill vượt `llama.cpp` +2.0%** |
| **`v0.7.2`** *(ILP P1)* | `5931436` | — *(pipeline lượng tử hoá)* | Lượng tử hoá ILP hai ràng buộc True Fisher Pha 1 (`profile-kernels`, `--plan`) |
| **`v0.8.0`** *(ILP P2 + 3 đề xuất)* | `6d6a80b` | `2410.0 / 75.7` *(`Q4_K_M`)* · **`2358.0 / 82.6`** *(`ilp-fast+AquaPIC`)* | `Q5_0`/`IQ4_NL`, `AquaPIC` GPTQ, Stage 2 kernels, `KVBits` `MMKV` v1 (**nén KV `57.3×`**) |
| **`v0.8.1`** *(Gói 1)* | đã đo & kiểm chứng | `2432.9 / 80.7` *(`Q4_K_M q8`)* · **`2346.7 / 84.8`** *(`ilp-fast+AquaPIC`)* | `Q6_K` 8-block `105×uvec4` zero-pad, `matvec` 4-row pair-interleaved, `kv=f16` zero-conv FA, `coopmat_128` `XBuf uvec4` |
| **`v0.8.2`** *(Gói 2)* | `3a8050b` | **`KVBits r=64`**: `1753.6 / 69.5` *(`pp512`)* · `1004.8 / 62.0` *(`pp2048`)* | `KVBits` `f16x2` transposed `E/D`, Split-K + GQA + `uvec4` + `dp4a` + fused `Q8_1` (**decode nhanh `2.29×–4.46×`**) |
| **`v0.8.3`** *(XGrammar)* | `b805a41` | **`Qwen3-0.6B` JSON Schema**: **`82.68` vs `82.29 tok/s`** *(~100% free decode)* | XGrammar adaptive mask cache (`6.083 →` **`0.014 ms/tok`**), server `GrammarCache`, Vulkan GPU masked Top-K |
| **`v0.8.4`** *(NumericBridge)* | `6d9a1c4` | — *(khung chẩn đoán `0` overhead đường nóng)* | Trace từng tầng chéo backend + auto-bisect (`acme-engine parity`, `tests/parity_bridge.rs`), khoanh vùng nhiễu `Q8_G` `L0` trên `Qwen3` |
| **`v0.9.0`** *(Speculative v2)* | `ec6d85a` | **`247.0 tok/s`** *(repeat `100%`)* · **`220.7 tok/s`** *(`bench`)* · **`40.8 tok/s`** *(`F16+Q4_K_M`)* | Vulkan 1-submit Batched Verify (`VkVerifyBuffers`), Prompt Lookup N-gram (`--draft-ngram`, 0 draft model), vá lỗi `flash_attn_prefill_coopmat` RDNA3 |
| **`v0.9.1`** *(EAGLE-3 sidecar)* | `a02691b` | **`F16` + SpecForge**: **`35.8 tok/s`** *(`+30%` vs `27.5`)* · **`Q4_K_M`**: `61.3%` accept (`K=8`) | Sidecar chuẩn **`LlamaForCausalLMEagle3`** (`MMEG` v1), converter HF (`convert_hf_eagle3.py`), Colab GPU trainer (`train_eagle3.py`), 3-layer Vulkan feature tap (`0` sửa shader) |
| **`v0.9.2`** *(EAGLE-3 GPU Draft)* | `7ab805e` | **`Q4_K_M`**: **`103.4 tok/s`** *(`+26.6%` vs `81.7`)* · **`F16`**: **`77.4 tok/s`** *(`2.94×` vs `26.3`)* | `VkEagleDraft` 1-layer GPU Vulkan (`0` sửa `.spv`, `Q8_0` mặc định, `Q4_0` qua `MM_EAGLE3_GPU_QUANT=q4`), GPU Verify Batch Argmax (`B × 8 B`), Auto-Bypass `K=0` (`draft` `10.3 → 1.63 ms/tok`, **`6.3×`**) |
| **`v0.9.3`** *(Small-Batch `dp4a`)* | `b2e8eac` | **`bench ngram`**: **`320.7 tok/s`** *(`4.05×`)* · **`E3 Q4_K_M`**: **`131.1 tok/s`** *(`1.53×`)* | 4 shader `mmq_small_{q4_k,q6_k,q4_0,q8_0}_dp4a` (`B_TILE=9`, `0` shared mem, `0` spill), **`56` shader SPIR-V**, `verify` `~25 → ~15.5 ms`, prefill `5 tok` `47.9 → 18.2 ms` |
| **`v0.10.0`** *(Native CUDA `sm_75+`)* | `ac96d85` | `kv=q8 pp512`: `721.0 / 50.8` · `KVBits pp2048`: **`893.0 / 58.3`** | `gpu-cuda = []` (0 crate mới), `6` `.cu` (`54` kernel): **Split-K Flash-Decoding**, **WMMA MMQ**, **`KVBits` `dp4a`**, **CUDA Graphs**, [Colab 1-click](../notebooks/acme_engine_cuda_colab.ipynb) |
| **`v0.10.1`** *(Gói 4 tối ưu CUDA)* | `d2d1ce1` | **`kv=f16`**: `3166.5 / 227.7` · **`kv=q8`**: `3171.2 / 225.1` · **`ngram`**: **`244.4`** | `32/32`-lane `dp4a`, 4-warp GQA Split-K + tiled GQA FA2, `BK=64` WMMA, `lm_head` token cuối (**`+3.60×` decode, `+6.36×` `pp2048`**) |
| **`v0.10.2`** *(Gói tối ưu CUDA v2)* | `7cb0712` | **`kv=f16`**: **`8841.6 / 222.5`** · **`ngram`**: **`396.7`** *(+40.5% vs `llama.cpp`)* · **`KVBits pp2048`**: **`1607.3 / 121.1`** | Gộp residual `attn_out` + `Q8_1` trong Split-K-16, `Auto` pre-warmed `cuBLASLt`, `dequant_f16` `uint2`, greedy GPU `batch_argmax` |
| **`v0.10.3`** *(WMMA FA2 + SWAR)* | `2e1b207` | **`kv=f16`**: **`12138.5 / 235.7`** · **`kv=q8`**: **`11737.5 / 235.5`** · **`ngram K=8`**: **`438.9`** | **Thắng `llama.cpp` 4/6 hạng mục** (`pp512 q8/f16`, `tg128 q8`, `ngram 1.94×`); `pp2048`: `6376.0 / 203.7` (`+89%`), `KVBits`: `1655.2 / 123.2` |
| **`v0.10.4`** *(Reg-WMMA + Unroll-4)* | `76d72a0` | **`kv=f16`**: **`9220.7 / 260.7`** · **`kv=q8`**: **`8944.2 / 259.1`** · **`ngram K=8`**: **`463.7`** | `6/6` `cuda_parity` PASS; decode `+10.6–11.8%` (`pp2048`: `6658.8 / 227.8`, `KVBits`: `1691.6 / 129.3`); phát hiện nút thắt `double log/exp` RoPE |
| **`v0.10.5`** *(RoPE table + FP16 Prefill + `Q6_K r4`)* | `0c41bd0` | **`kv=f16`**: **`12,613.8 / 264.3`** · **`kv=q8`**: **`11,886.1 / 266.0`** · **`ngram K=8`**: **`460.9`** | **`58` kernel CUDA**, **`6/6` `cuda_parity` PASS (`2.27s`)**; **thắng `llama.cpp` 5/6 hạng mục fair-depth** (`pp512 q8 +17.4%`, `pp512 f16 +17.3%`, `tg128 d=512 +3.8%`, `tg128 d=2048 +5.7%`, `ngram 1.80×`); `pp2048`: **`8,019.2 / 232.8`** (`+20.4%`), `KVBits`: **`1,757.8 / 130.8`** |
| **`v0.10.6`** *(Bank-Free FA2 + Fused QKV/GateUp)* | `cfd24b0` | **`kv=f16`**: **`14,537.7 / 272.1`** · **`kv=q8`**: **`13,734.5 / 270.7`** · **`pp2048`**: **`9,432.6 / 242.6`** | Tăng vọt thông lượng nhưng phát hiện **2 lỗi** khi đo T4 (`sWork` cross-warp SMEM race làm rớt N-gram accept `100% → 63.9%`, và `CudaCublasLt` layout cache gây `SIGSEGV` ở `cuda_parity`) — vá ở **`v0.10.7`** |
| **`v0.10.7`** *(Hotfix FA2 union + cuBLASLt)* | `b0c94c5` | **`kv=q8`**: **`12,951.6 / 263.0`** · **`pp2048`**: **`8,502.9 / 229.6`** · **`ngram K=8`**: **`425.5`** | **`60` kernel CUDA**, **`6/6` `cuda_parity` PASS (`2.33s`)**: sửa `sWork[4]` tách union theo từng warp + `all_causal` warp-uniform (`__all_sync`), khôi phục lifecycle layout `cuBLASLt` an toàn + `cuCtxSetCurrent` trong `CudaGraphExec::drop` — **`kv=q8 pp512 +28.8%`**, **`tg128 d=512 +4.9%`**, **`tg128 d=2048 +5.4%`**, **`pp2048 96.1%` (`+6.0%` vs `v0.10.5`)**, N-gram accept khôi phục `96.0%/90.8%` |
| **`v0.10.8`** *(LPT FA2 + FP16 intermediates)* | `1ea90bd` | **`kv=q8`**: **`14,686.0 / 265.3`** · **`kv=f16`**: **`14,596.5 / 265.0`** · **`pp2048`**: **`8,563.5 / 229.8`** · **`ngram K=8`**: **`444.9`** | **`63` kernel CUDA**, **`6/6` `cuda_parity` PASS (`2.40s`)**, **thắng 5/6 fair-depth**: `F2FP`, LPT causal, FP16 `QKV`/`Gate+Up` + Direct-F16 FA2 `Q`/`O` đẩy **`pp512 q8 +46.2%`**, **`pp512 f16 +29.3%`**, **`KVBits 1,757.0 / 131.0`**; `pp2048` còn `95.8%` (nghi register spill từ `__launch_bounds__(128, 3)` + 2×4 `sKV`) |
| **`v0.10.9`** *(Zero-spill FA2)* | `8aa2a7c` | `kv=q8`: `14,175.5 / 257.0` · `kv=f16`: `13,826.7 / 254.1` · `pp2048`: `8,244.7 / 222.6` · `ngram K=8`: `431.4` | **`63` kernel CUDA**, **`6/6` `cuda_parity` PASS (`2.49s`)**, **5/6 thắng fair-depth** (`pp512 q8 +43.2%`, `pp512 f16 +30.8%`, `tg128 d=2048 +5.7%`, `pp2048 95.8%`); **`ptxas -v` lộ `512 B` local-memory stack frame (`fragQ[8]+accO[8]`)** do `__noinline__` + `n_d_tiles` động → mục tiêu `v0.10.10` |
| **`v0.10.10`** *(Zero-stack-frame FA2)* | `ea538a6` | **`kv=q8`**: **`18,458.4 / 259.2`** · **`kv=f16`**: **`18,227.0 / 259.4`** · **`pp2048`**: **`16,162.7 / 225.0`** · **`ngram K=8`**: **`415.0`** | **`63` kernel CUDA**, **`6/6` `cuda_parity` PASS (`2.37s`)**, **`0 B stack frame / 0 B spill`** (`ptxas -v`), giảm SMEM `acme_flash_attn_prefill` `34,304 → 17,920 B`, **thắng trọn 6/6 fair-depth** (`pp512 q8 +84.2%`, `pp512 f16 +63.8%`, `pp2048 +84.5%` / **`+96.0%` vs `v0.10.9`**, `tg128 +2.5%–4.4%`, `ngram 1.64×`) |
| **`v0.11.0`** *(Production Hardening)* | `db280f9` | — *(hardening tầng serving & observability)* | **Bounded HTTP worker pool** (`--max-connections`, `--http-workers`, `--write-timeout-ms`, `503` + `Retry-After`), chống `Transfer-Encoding` (`501`) / smuggling (`400`), histogram Prometheus lock-free **`acme_*`** (`ttft_ms`, `tpot_ms`, `queue_wait_ms`), `tests/server_hardening.rs`, CI `--release` tests, chuẩn hóa định vị *Zero Proc-Macro, Minimal-Dependency* |
| **`v0.11.1`** *(Patch: RFC 7230 HTTP + CI)* | `5565845` | — *(bản vá serving & CI xanh 100%)* | Gộp header + body `write_all` 1 syscall & `finish_error_response` (`Shutdown::Write` + drain `64 KiB`/`50 ms`, chống Linux `TCP RST` trên lỗi sớm `c678457`), cài `aarch64-unknown-linux-gnu` trên toolchain CI (`660be15`) — CI Linux (`Run release tests`) & Windows xanh 100% (`52958825292`) |
| **`v0.11.2`** *(Reproducible & Concurrent Bench)* | `93c68e9` | **`kv=q8`**: **`19,299.6 / 264.7`** · **`kv=f16`**: **`18,260.5 / 266.6`** · **`pp2048`**: **`16,372.5 / 229.9`** · **`ngram K=8`**: **`448.6`** | **Thắng trọn 7/7 mốc fair-depth trên Colab T4** (`kv=f16 -d 512`: `266.6` vs `266.4`, **`KVBits 1,775.1 / 131.7`**, 5-run `Qwen3-0.6B`: **`18,241.8 ± 758.1 / 266.5 ± 2.7`**); phát hiện nút thắt `49×` prefill `Qwen3-4B` (`40.3 / 47.2` vs `1,983.5 / 54.98`) |
| **`v0.11.3`** *(4B+ CUDA Prefill & `Q6_K r4`)* | `33ecda1` | **`Qwen3-4B`**: **`2,636.7 ± 29.9 / 47.1 ± 0.5`** *(`kv=q8`, 3 runs)* | **Strided `cuBLASLt` `ld_d`**, **dynamic `w_f16_scratch` (`32..=128 MiB`, `4B = 95 MiB`)**, tổng quát **`Q6_K r4`** — **`Qwen3-4B` prefill tăng `65.4×` (`40.3 → 2,636.7`, `+28.7%` vs `llama.cpp` `2,048.15`)**, `TTFT 12,765 → 194.5 ms` |
| **`v0.11.4`** *(Vectorized `uint4` 2-row `Q4_K`)* | `34b3866` | **`Qwen3-4B`**: **`2,412.6 / 60.0`** · **`0.6B` peak**: **`280.6`** | **`8`-lane `uint4` (`LDG.E.128`) + `2`-row/warp `Q4_K`** — **thắng trọn `Qwen3-4B`** (`+24.4%` pp, **`+22.8%` `-d 512` / `+14.9%` `-d 0` tg** vs `llama.cpp`, `+27.4%` vs `v0.11.3`), **`0.6B` `tpot p50 = 3.53 ms`**, `6/6` `cuda_parity` (`2.32s`) |
| **`v0.12.0`** *(Shared-Weight CUDA + Batched Decode)* | `863a6e2` | **`kv=f16`**: **`20,061.4 / 292.7`** · **`serve c=8`**: **`306.5`** | **`Arc<CudaShared>` + `clone_slot` + GPU batched decode `B=2..16`** — **`8/8` `cuda_parity` (`5.22s`)**, **`pp512 q8 +102.0%` (`2.02×`)**, **`f16 >20k / 292.7`**, **thắng `llama.cpp` cả `-d 0` lẫn `-d 512`**, **`serve c=8 +24.4%`** vs `v0.11.4` |
| **`v0.12.1`** *(GPU Batched Argmax + `uint4` `mmq_small`)* | `76520ff` | **`ngram K=8`**: **`467.6`** · **`serve c=8`**: **`426.0`** | **GPU batched Argmax `B×4 B`**, **`float4` `acme_batch_argmax`**, **`uint4` `mmq_small_q4_k`**, **SWAR `mmq_small_q6_k`** — **`8/8` `cuda_parity` (`6.51s`, gồm `Q4_K_M` 4-slot)**, **`serve c=1/4/8: 282.5 / 349.9 / 426.0`** (**`+72.9%` vs `v0.11.4`**), **`ngram K=8 +4.8%` (`1.83×`)** |
| **`v0.12.2`** *(Batched Attention/RoPE/KV + Fused `mmq_small`)* | `53751de` | **`kv=f16 pp512`**: **`20,228.0`** · **`MMQ tg`**: **`292.9`** · **`ngram K=8`**: **`474.3`** · **`serve c=8`**: **`508.7`** | **`67/67` kernel CUDA**: `AcmeSlotKvDesc` (`48 B`, upload 1 lần/bước), **batched QK-norm/RoPE/KV-append**, **batched Split-K Flash-Decoding**, **fused `mmq_small_q4_k_multi_dp4a`** — cắt launch `B=4/8`: **`620/956 → 284`**, **vượt mốc `500 tok/s` (`serve c=1/4/8: 286.8 / 409.7 / 508.7`, `+106.5%` / `2.06×` vs `v0.11.4`)**, `ngram K=8` kỷ lục **`474.3` (`1.85×`)** |
| **`v0.12.3`** *(Thread-Local Capture + Batched CUDA Graphs + 2-Row/Warp `mmq_small`)* | `1654148` | **`kv=q8 pp512`**: **`20,117.8`** · **`kv=f16 tg`**: **`293.7`** · **`ngram K=8`**: **`583.0`** · **`serve c=8`**: **`679.7`** *(`--parallel 8`)* | **`8/8` `cuda_parity` (`6.51s`)**, `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`, **Batched CUDA Graphs `B=2..9`** (**`284 launch → 1 cuGraphLaunch`**), **`2 rows/warp` `mmq_small`** — **`serve --parallel 8 c=1/4/8: 287.6 / 560.6 / 679.7` (`10.62 req/s`, `2.76×` vs `v0.11.4`)**, **`ngram K=8 +22.9%` (`583.0`, `2.26×`)**, **`pp2048 16,945.4 / 254.3`** |
| **`v0.12.4`** *(Graph Pre-Warm + Chunk 512 + `Q6_K r4` + CI ABI Gate)* | `b7623ed` | **`kv=f16 pp512`**: **`20,326.4`** · **`MMQ tg`**: **`294.8`** · **`ngram K=8`**: **`588.1`** · **`serve c=8`**: **`809.0`** *(`--parallel 8`)* | **`8/8` `cuda_parity` (`6.08s`)**, **Pre-warm Batched CUDA Graphs `B=2..=parallel`** (`ready in 1.51s`), **`DEFAULT_PREFILL_CHUNK=512`**, **`4 rows/warp` `Q6_K r4`**, CI `scripts/check_cuda_abi.py` — **vượt `800 tok/s` (`serve c=1/4/8: 278.5 / 605.8 / 809.0`, `12.64 req/s`, `3.28×` vs `v0.11.4`, `TTFT p99 -62.4%`)**, **`5-run`: `287.2 ± 0.9`** |
| **`v0.12.5`** *(Security Hardening + CI Shader/Lavapipe)* | `0c2bb1d` | — *(hardening & tái lập)* | Trần metadata GGUF (`MAX_MODEL_*`), Slowloris total-deadline `408`, tự hạ `slot_ctx`, CI `.comp → .spv` + `spirv-val` + Mesa Lavapipe, `benchmarks/` |
| **`v0.12.6`** *(Non-blocking Speculative Streaming)* | `932c5d9` | — *(serving scheduler & ổn định)* | Tách `start_session` + `step_round` cho cả 3 chế độ (`--draft-model`, `--draft-ngram`, `--eagle3`), stream token từng vòng, huỷ sớm & xen kẽ slot không chặn + vá `STORE_TILE` Vulkan (`7f630ca`) & `ThreadPool` panic propagation (`948d5a2`) |
| **`v0.13.0`** *(Production Serving Ops Pack)* | `f6ef851` | — *(vận hành HTTP/SSE & soak)* | **HTTP/1.1 Keep-Alive** (`--keep-alive-timeout-ms`, `--keep-alive-max-requests`), **per-request inference timeout** (`--request-timeout-ms` → `504`), **structured NDJSON logs** (`--log-json`), 2 metric `acme_*` mới & script soak [`tools/soak_serve.py`](../tools/soak_serve.py) |
| **`v0.14.0`** *(SentencePiece / Unigram + Pure NDJSON)* | `d9861df` | — *(mở rộng tokenizer & logging)* | **SentencePiece BPE (`llama`/`spm`) & Unigram Viterbi (`t5`/`unigram`)** (`0` crate mới, byte-fallback `<0xHH>`, XGrammar `VocabTrie`, `<end_of_turn>`) + chuyển cảnh báo `slot_ctx_clamped` sang NDJSON 100% |
| **`v0.15.0`** *(Chat Templates + Modular Core)* | `7d7440a` | **`Mistral-7B`**: **`1,409.0 / 40.9`** · soak **`0%` lỗi / `+0.11%` RSS** | **Chat template `llama2` / `mistral` / `gemma` + `--template auto` tự nhận diện từ GGUF** + tách `src/gpu_cuda/session/` & `src/cli/` — **`8/8` `cuda_parity` (`6.40s`)**, **`1,204/1,204` NDJSON thuần**, chạy model SentencePiece 7.1B thật đầu tiên trên T4 |
| **`v0.16.0`** *(PagedAttention)* | `bc77787` | — *(serving KV pool & prefix sharing)* | **PagedAttention (`KV_BLOCK_SIZE = 16`)**: pool dùng chung `CpuPagedKvPool` / `CudaKvPool`, **4 kernel CUDA paged mới (`71/71`)**, băm chuỗi prefix 128-bit, chia sẻ xuyên slot, thu hồi LRU, preemption ẩn, `--kv-paged` / `--no-kv-paged` (mặc định bật), 4 metric Prometheus `acme_kv_*` |
| **`v0.16.1`** *(Patch: CUDA `ops.cu` + Colab)* | `62596db` | — *(hotfix build CUDA Release + suite T4)* | Vá `cuda/ops.cu` (`pos → kv_pos` dòng `541, 560`), `OPS_KV_POS_CHECK`, Colab Section 12; T4 `ptxas -v`: **`0 B` stack frame / `0 B` spill** cả 4 kernel paged, `parity` `3/3` PASS |
| **`v0.16.2`** *(Patch: Paged CUDA prefill & `batch=1`)* | `91bff33` | — *(vá parity PagedAttention CUDA)* | Sửa nhánh generic `acme_flash_attn_prefill_paged` (`t_base = blockIdx.y * blockDim.y`), upload `paged_slot_desc_dev` trong `run_forward_internal` cho `batch == 1` non-graph, thêm `PAGED_PREFILL_TBASE_CHECK` & kiểm chứng prefill paged 1 token |
| **`v0.16.3`** *(Patch: Vá deadlock WMMA FA2 paged)* | `fafc6e4` | **`paged c=8`**: **`562.3`** vs `799.4` *(`OFF`)* · **`73/74` hits** | **`10/10` `cuda_parity` (`12.28s`)**, **Cell 12 PASS**: xóa deadlock `__shfl_sync` khi `batch` lẻ + xung đột union `sS`/`sP`; long context `1.548` tok, preemption 8 block `exact_match` |
| **`v0.16.4`** *(Perf: Tăng tốc PagedAttention CUDA)* | hiện tại | — *(chờ đo lại Colab T4)* | **`74/74` kernel CUDA**: mở `fused QKV`/`Direct-F16` cho prefill paged (`packed_paged`, `packed_f16_paged`, `prefill_paged_f16`), **`Auto` `cuBLASLt` `batch >= 10`** (pre-warm `m=16`), và **Split-K paged 2-head GQA unroll `p`/`p+4`** tái dùng `block_table` trong block 16 token |

### Tiến trình benchmark Native CUDA vs. `llama.cpp`

Model: `Qwen3-0.6B-Q4_K_M.gguf` trên **Google Colab NVIDIA Tesla T4** (đơn vị: `tok/s`, `pp / tg`).

| Phiên bản | `kv=q8 pp512/tg128` | `kv=f16 pp512/tg128` | `kv=q8 pp2048/tg128` | `ngram K=4 / K=8` | `KVBits r=64 pp2048` | `cuda_parity` |
|---|---:|---:|---:|---:|---:|---:|
| **`v0.10.0`** (`ac96d85`) | `721.0 / 50.8` | `1271.6 / 63.3` | `340.4 / 27.0` | `44.9` / — | `893.0 / 58.3` | `5/5` (`1.56s`) |
| **`v0.10.1`** (`d2d1ce1`) | `3149.7 / 225.1` *(No-Graphs)* | `3166.5 / 227.7` | `2058.8 / 171.8` | `244.4` / — | — | `5/5` (`1.65s`) |
| **`v0.10.2`** (`7cb0712`) | `8805.9 / 219.7` *(No-Graphs)* | `8841.6 / 222.5` | `3370.9 / 186.1` | `396.7` / — | `1607.3 / 121.1` | `5/5` (`1.51s`) |
| **`v0.10.3`** (`2e1b207`) | **`11737.5 / 234.4`** *(`cuBLASLt`)* | **`12138.5 / 235.7`** | `6376.0 / 203.7` | `391.8` / `438.9` | `1655.2 / 123.2` | `5/6` |
| **`v0.10.4`** (`76d72a0`) | `8,944.2 / 258.5` *(No-Graphs)* · `8,942.7 /` **`259.1`** *(`cuBLASLt`)* | `9,220.7 /` **`260.7`** | `6,658.8 / 227.8` | `409.3` / **`463.7`** | `1,691.6 / 129.3` | **`6/6` (`2.45s`)** |
| **`v0.10.5`** (`0c41bd0`) | **`11,886.1 / 266.0`** *(No-Graphs)* · `10,789.6 / 263.2` *(`cuBLASLt`)* | **`12,613.8 / 264.3`** | **`8,019.2 / 232.8`** | `403.2` / **`460.9`** | **`1,757.8 / 130.8`** | **`6/6` (`2.27s`)** |
| **`v0.10.7`** (`b0c94c5`) | `12,951.6 / 261.6` *(Auto)* · `12,785.6 / 263.0` *(`cuBLASLt`)* | `9,931.6 / 253.2` *(Colab throttle, `load=713ms`)* | `8,502.9 / 229.6` | `370.4` / `425.5` | `1,715.4 / 128.0` | **`6/6` (`2.33s`)** |
| **`v0.10.8`** (`1ea90bd`) | **`14,686.0 / 263.7`** *(No-Graphs)* · `14,676.0 /` **`265.3`** *(`cuBLASLt`)* | **`14,596.5 / 265.0`** | **`8,563.5 / 229.8`** | `390.7` / **`444.9`** | **`1,757.0 / 131.0`** | **`6/6` (`2.40s`)** |
| **`v0.10.9`** (`8aa2a7c`) | `14,175.5 / 217.6` *(Auto)* · `14,130.9 /` **`257.0`** *(`cuBLASLt`)* | **`13,826.7 / 254.1`** | **`8,244.7 / 222.6`** | `382.3` / **`431.4`** | `1,739.0 / 129.0` | **`6/6` (`2.49s`)** |
| **`v0.10.10`** (`ea538a6`) | **`18,458.4 / 259.2`** *(`cuBLASLt`)* · `17,743.1 / 259.9` *(No-Graphs)* | **`18,227.0 / 259.4`** | **`16,162.7 / 225.0`** | `379.0` / **`415.0`** | **`1,753.2 / 128.6`** | **`6/6` (`2.37s`)** |
| **`v0.11.2`** (`93c68e9`) | **`19,299.6`** *(Auto)* · **`18,487.8 / 264.7`** *(No-Graphs)* · **`18,381.8 / 264.2`** *(`cuBLASLt`)* | **`18,260.5 / 266.6`** | **`16,372.5 / 229.9`** | `385.3` / **`448.6`** | **`1,775.1 / 131.7`** | **`6/6` (`3.06s`)** |
| **`v0.12.0`** (`863a6e2`) | **`19,644.4 / 291.9`** *(No-Graphs)* · **`19,583.4 / 291.3`** *(`cuBLASLt`)* · `3,247.6 /` **`292.3`** *(MMQ)* | **`20,061.4 / 292.7`** | **`16,830.8 / 252.2`** | **`396.9`** / **`446.3`** | **`1,753.3 / 135.7`** | **`8/8` (`5.22s`)** |
| **`v0.12.1`** (`76520ff`) | **`19,869.0 / 277.2`** *(Auto)* · `19,344.8 /` **`288.9`** *(No-Graphs)* · `19,497.5 / 288.2` *(`cuBLASLt`)* | **`19,320.3 / 292.0`** | **`16,431.3 / 252.3`** | **`435.3`** / **`467.6`** | — | **`8/8` (`6.51s`)** |
| **`v0.12.2`** (`53751de`) | **`19,639.9 / 288.6`** *(`cuBLASLt`)* · `19,573.4 / 286.6` *(No-Graphs)* · `3,432.4 /` **`292.9`** *(MMQ)* | **`20,228.0 / 291.3`** | **`16,705.2 / 251.1`** | **`446.3`** / **`474.3`** | — | `6/8` *(race `CAPTURE_MODE_GLOBAL`)* |
| **`v0.12.3`** (`1654148`) | **`20,117.8 / 274.6`** *(Auto)* · `19,694.5 / 291.4` *(`cuBLASLt`)* · `19,576.2 /` **`291.7`** *(No-Graphs)* | **`19,760.5 / 293.7`** | **`16,945.4 / 254.3`** | **`525.9`** / **`583.0`** | — | **`8/8` (`6.51s`)** |
| **`v0.12.4`** (`b7623ed`) | **`19,645.8 / 292.6`** *(Auto)* · `19,688.4 / 291.5` *(`cuBLASLt`)* · `3,754.0 /` **`294.8`** *(MMQ)* | **`20,326.4 / 293.6`** | **`16,647.8 / 253.5`** | **`530.4`** / **`588.1`** | — | **`8/8` (`6.08s`)** |
| **`llama.cpp` CUDA** *(phiên `v0.12.4`)* | `10,158.6 / 284.2` *(`-d 0`)* · **`256.6`** *(`-d 512`)* | `11,454.9 / 285.9` *(`-d 0`)* · **`272.8`** *(`-d 512`)* | `9,027.7 / 280.4` *(`-d 0`)* · **`222.8`** *(`-d 2048`)* | — | — | — |

> Lưu ý phương pháp đo: `llama-bench` đo `tg128` tại KV cache rỗng (`-d 0`), trong khi `acme-engine bench` giải mã `tg128` ở đúng độ sâu KV sau prompt (`pos=512..639` cho `pp512` và `pos=2048..2175` cho `pp2048`). Các bản `v0.10.0`–`v0.11.2` cũng ghi nhận dao động nhẹ từ GPU Colab dùng chung theo từng phiên (`llama.cpp` `kv=q8_0 pp512/tg128`: `8990.3/247.8` ở `v0.10.0`, `9762.3/281.4` ở `v0.10.1`, `10164.9/282.4` ở `v0.10.2`, `9268.7/226.1` ở `v0.10.3`, `10274.7/285.4` ở `v0.10.4`; phiên `v0.10.5`: `10,123.8 / 256.3` `-d 512`, `kv=f16` `10,751.3`, `pp2048` `8,945.3 / 220.2` `-d 2048`; phiên `v0.10.7`: `10,056.9 / 250.8` `-d 512`, `kv=f16` `11,217.4 / 269.2` `-d 512`, `pp2048` `8,847.9 / 217.8` `-d 2048`; phiên `v0.10.8`: `10,041.8 / 254.2` `-d 512`, `kv=f16` `11,286.3 / 271.9` `-d 512`, `pp2048` `8,934.9 / 221.3` `-d 2048`; phiên `v0.10.9`: `9,898.0 / 249.5` `-d 512`, `kv=f16` `10,573.3 / 264.0` `-d 512`, `pp2048` `8,608.1 / 210.6` `-d 2048`; phiên `v0.10.10`: `10,020.9 / 252.8` `-d 512`, `kv=f16` `11,130.0 / 267.6` `-d 512`, `pp2048` `8,759.9 / 215.6` `-d 2048`). Ở **`v0.11.2`**, ACME Engine **lập kỷ lục mới ở mọi hạng mục và lần đầu thắng trọn 7/7 mốc fair-depth** — gồm cả **`kv=f16 -d 512` (`266.6` vs `266.4`, `+0.1%`, `tpot p99 = 3.93 ms`)**, **`pp512 q8` `19,299.6` (`+96.0%` / `1.96×`)**, **`pp2048` `16,372.5` (`+83.1%` / `1.83×`)**, **`ngram K=8` `448.6` (`1.76×`)**, và **`KVBits r=64` `1,775.1 / 131.7`**.

---

## Chi tiết từng phiên bản

### `v0.0.0` (`v0`) — Khởi tạo engine thuần Rust tối giản
- **Spec & tài liệu:** [`B-v0-spec.md`](specs/B-v0-spec.md)
- **Công nghệ / kỹ thuật áp dụng:**
  - [GGUF v2/v3](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) đọc zero-copy qua [`memmap2`](https://docs.rs/memmap2/0.9.5/memmap2/).
  - Kiến trúc Decoder-only Transformer: [RMSNorm (`arXiv:1910.07467`)](https://arxiv.org/abs/1910.07467), [RoPE (`arXiv:2104.09864`)](https://arxiv.org/abs/2104.09864), [SwiGLU (`arXiv:2002.05202`)](https://arxiv.org/abs/2002.05202), [GQA (`arXiv:2305.13245`)](https://arxiv.org/abs/2305.13245).
  - Byte-level BPE chuẩn GPT-2 ([Radford et al., 2019](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)) & RNG tất định [ChaCha20 (RFC 8439)](https://datatracker.ietf.org/doc/html/rfc8439).
  - Thiết kế **0 crate proc-macro**, tự viết `AppError`, CLI parser và đường nóng decode `0` cấp phát heap (`Scratch` tĩnh).
- **Khắc phục vấn đề gì:** Có một engine suy luận tự chủ hoàn toàn bằng Rust, build/kiểm tra được ngay cả khi thiếu linker C/MSVC, chạy được checkpoint `F32`/`F16` đúng tuyệt đối làm chuẩn đối chiếu.
- **Kết quả đạt được:** `Qwen3-0.6B F16` (1T `scalar`, 16/16): **`1.5 / 1.4 tok/s`**, RSS `1.200 MB`; nền tảng kiểm chứng số học sạch cho toàn bộ các phiên bản sau.

---

### `v0.1.0` (`v1`) — Đa luồng CPU, SIMD & lượng tử hoá `Q8_0`/`Q4_0`
- **Spec:** [`B-v1-spec.md`](specs/B-v1-spec.md)
- **Công nghệ / kỹ thuật áp dụng:**
  - Lượng tử hoá khối 32 phần tử [`Q8_0` / `Q4_0`](https://github.com/ggml-org/ggml/blob/master/ggml/src/ggml-quants.c) + kích hoạt động `Q8_0`.
  - Dispatch tập lệnh SIMD lúc chạy: [Intel AVX2 + FMA + F16C](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html) & [ARM NEON / `sdot` (`dotprod`)](https://developer.arm.com/architectures/instruction-sets/intrinsics/).
  - `ThreadPool` cố định tự viết (`spin-then-park` tránh tốn overhead OS mutex) + `mmap` prefetch (`PrefetchVirtualMemory` / `posix_fadvise`).
- **Khắc phục vấn đề gì:** Giải quyết tốc độ `1.4 tok/s` quá chậm và RAM lớn của bản `v0` (`F16` 1 luồng `scalar`).
- **Kết quả đạt được:**

| Model / Cấu hình (8T `avx2`) | Prefill (`tok/s`) | Decode (`tok/s`) | RSS / Ghi chú |
|---|---:|---:|---|
| `Qwen3-0.6B F16` | `31.3` | `25.1` | `~20×` so với `v0` |
| `Qwen3-0.6B Q8_0` | `40.8` | `30.8` | — |
| **`Qwen3-0.6B Q4_0`** | **`45.6`** | **`33.3`** | RSS giảm còn `730 MB` |
| **`MiniMind-3 Q4_0`** (`64M`) | **`370.2`** | **`268.8`** | RSS `63 MB` |

---

### `v0.2.0` (`v2`) — `Q4_K_M`/`Q6_K`, AVX-512, Flash-Attention CPU & `KV shift`
- **Spec:** [`B-v2-spec.md`](specs/B-v2-spec.md)
- **Công nghệ / kỹ thuật áp dụng:**
  - K-quants [`Q4_K` / `Q4_K_M` / `Q6_K`](https://github.com/ggml-org/llama.cpp/pull/1684) (`QK_K = 256`, super-block scales/mins).
  - [Intel AVX-512 F/BW/VL + VNNI](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html) cho dot-product `i8×u8`.
  - [FlashAttention-2 (`arXiv:2307.08691`)](https://arxiv.org/abs/2307.08691) dạng online softmax tiling (`Bk = 64`) trên CPU (không cấp phát ma trận `T×T`).
  - [StreamingLLM Attention Sinks (`arXiv:2309.17453`)](https://arxiv.org/abs/2309.17453) cho `--kv-mode shift` + `KV f16`/`q8` xoay lại RoPE tại chỗ.
- **Khắc phục vấn đề gì:** Nén nhỏ model hơn mà giữ chất lượng cao hơn `Q4_0`; chạy prefill nhanh theo lô (GEMM); trò chuyện dài vượt `ctx` không bị crash `ContextOverflow`; tối ưu RAM KV cache.
- **Kết quả đạt được:**

| Model / Cấu hình (8T `avx512`) | Prefill (`tok/s`) | Decode (`tok/s`) | RSS / Ghi chú |
|---|---:|---:|---|
| **`Qwen3-0.6B Q4_K_M + KV q8`** | **`167.4`** | **`26.4`** | `3.67×` prefill `v1`, RSS **`474 MB`** |
| **`MiniMind-3 Q4_K_M + KV q8`** | **`1253.2`** | **`301.7`** | RSS `54 MB` |
| Chất lượng lượng tử hóa | — | — | `Q8_0` ΔPPL `0.44%–1.13%`; `Q4_K_M` Top-1 `76.64%–80.74%` |

---

### `v0.3.0` (`v3`) — GPU Compute đa nền tảng qua `wgpu` (`WGSL`)
- **Spec:** [`B-v3-spec.md`](specs/B-v3-spec.md)
- **Công nghệ / kỹ thuật áp dụng:**
  - [WebGPU / WGSL](https://www.w3.org/TR/webgpu/) qua crate [`wgpu =24.0.5`](https://docs.rs/wgpu/24.0.5/wgpu/) (`Vulkan`/`DX12`/`Metal`, **0 `unsafe`** trong `src/gpu/`).
  - Kiến trúc Hybrid (`prefill` GPU + `decode` CPU) & Full-GPU (`--gpu-offload all`), chia chunk `--gpu-prefill-chunk` tránh Windows TDR (`WATCHDOG 141`).
  - `argmax` trên GPU giảm truyền `logits` lớn từ GPU về CPU.
- **Khắc phục vấn đề gì:** Khai thác sức mạnh tính toán song song của iGPU/GPU (đặc biệt ở pha Prefill đọc prompt dài) mà vẫn giữ tương thích đa nền tảng không cần cài CUDA SDK.
- **Kết quả đạt được:**

| Model / Chế độ (`wgpu`, Radeon 780M) | Prefill (`tok/s`) | Decode (`tok/s`) | So với CPU `v2` |
|---|---:|---:|---|
| `Qwen3-0.6B Q4_K_M + KV q8` (Hybrid) | **`460.4`** | `24.5` | `2.75×` prefill |
| **`Qwen3-0.6B Q4_K_M + KV q8` (Full-GPU)** | **`474.0`** | **`51.5`** | **`2.83×` prefill, `1.95×` decode** |
| **`MiniMind-3` (Full-GPU)** | **`2811.0`** | **`250.5`** | — |

---

### `v0.4.0` (`v4`) — OpenAI HTTP Server, Grammar, Speculative & Continuous Batching
- **Spec:** [`B-v4-spec.md`](specs/B-v4-spec.md)
- **Công nghệ / kỹ thuật áp dụng:**
  - JSON parser ([RFC 8259](https://datatracker.ietf.org/doc/html/rfc8259)) & HTTP/1.1 + Server-Sent Events ([WHATWG SSE](https://html.spec.whatwg.org/multipage/server-sent-events.html)) viết thuần `std` (`0` `serde`, `0` `tokio`, `0` `unsafe`).
  - Pushdown Grammar / JSON Schema / [GBNF](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md) + `VocabTrie` (`0` heap alloc khi tính mask) & Tool Calling.
  - [Speculative Decoding (`arXiv:2211.17192`)](https://arxiv.org/abs/2211.17192) không mất chất lượng (Leviathan et al., adaptive `K` + `KvCache::truncate`).
  - [Orca Continuous Batching (OSDI'22)](https://www.usenix.org/conference/osdi22/presentation/yu) & Prefix Caching tái dùng KV cache chung.
- **Khắc phục vấn đề gì:** Đưa engine từ CLI thử nghiệm lên server phục vụ ứng dụng thật (tương thích API OpenAI), ép đầu ra JSON đúng schema, tăng tốc độ giải mã bằng draft model và phục vụ nhiều người dùng cùng lúc.
- **Kết quả đạt được:**

| Hạng mục | Số đo | So sánh / Ghi chú |
|---|---:|---|
| `VocabTrie compute_mask` (`Part A 78M` / `Qwen3-0.6B`) | `0.012` / `6.134 ms/tok` | `vocab=151,643` |
| Continuous Batching 4 slot | **`250.1 tok/s`** | **`1.49×`** vs 1 slot (`167.5 tok/s`) |
| Prefix Caching | `291.1 → 69.2 ms` TTFT | Giảm **`76.2%`** |
| Speculative (`Qwen3 F16` + `Q4_K_M`) | `accept = 97.4%` | Decode `1.06×` (sẽ cao hơn khi draft nhỏ hơn) |

---

### `v0.5.0` (`v5`) — Bứt phá CPU & GPU `wgpu` (`Repacked4x4`, 1-submit, `Q8_G`)
- **Spec:** [`B-v5-spec.md`](specs/B-v5-spec.md)
- **Công nghệ / kỹ thuật áp dụng:**
  - CPU: `RepackedWeights` compact offset-0 4-hàng (`align(16)`) + fused `QKV`/`GateUp`, L2-blocked 16-token SIMD GEMM panels, `axpy_f16`/`f32` SIMD, dynamic `AtomicUsize` work-stealing `ThreadPool`.
  - KV Cache: lượng tử hoá sub-group **`Q8_G`** (`G=32` cho `head_dim=128/96`, `G=16` cho `head_dim=80`) giảm ảnh hưởng K-outlier.
  - GPU `wgpu`: gộp **1 `CommandEncoder` + 1 `ComputePass` + 1 `queue.submit`**, `argmax_topk.wgsl` đọc về tối đa `1.024 B`, `vec4<f32>` tiled GEMM `16 KB` LDS.
- **Khắc phục vấn đề gì:** Loại bỏ overhead gọi `queue.submit` nhiều lần mỗi token trên GPU, bỏ việc đọc nhảy cóc và giải nén lặp lại trọng số trên CPU, nâng mạnh độ chính xác `KV q8`.
- **Kết quả đạt được:**

| Model / Backend | Prefill (`tok/s`) | Decode (`tok/s`) | So sánh / Ghi chú |
|---|---:|---:|---|
| **`Qwen3-0.6B Q4_K_M` CPU 8T `kv=q8`** | `558.6` | **`63.5`** | **`+71.7%` vượt `llama.cpp` (`36.98`)**; Top-1 `66.09% →` **`77.78%`** |
| **`Qwen3-0.6B Q4_K_M` CPU 8T `kv=f16`** | **`721.1`** | **`73.0`** | **`6.93× / 5.70×`** so với `v0.4.0` |
| `Qwen3-0.6B Q4_K_M` `wgpu` `kv=f16` / `q8` | `783.4` / `759.9` | `66.6` / `66.5` | Đạt `81–87%` decode `llama.cpp` Vulkan |
| **`MiniMind-3`** CPU 8T / `wgpu` | **`4685.7`** / `3797.2` | **`544.8`** / `409.8` | — |

---

### `v0.6.0` (`v6`) — Tối ưu sâu VNNI 512-bit, `Repacked8x8` & Split-K `wgpu`
- **Spec:** [`B-v6-spec.md`](specs/B-v6-spec.md)
- **Công nghệ / kỹ thuật áp dụng:**
  - CPU: fused `rmsnorm_quantize_*` / `swiglu_quantize_*`, `gemv_4rows_{q6k,q8_0}_vnni512`, `dot_i8_i8_vnni512` (64 pt/lượt), `--repack-width <4|8|auto>` (`Repacked8x8` `align(32)`), `_mm_prefetch`.
  - GPU `wgpu`: `matvec_*_subgroup.wgsl` (`vec4<f32>`), Split-K Flash-Decoding (`flash_attn_decode_splitk.wgsl` dùng `subgroupShuffleXor` khi `n_kv >= 128`), fused `qk_norm_rope.wgsl`, `8×4` `matmul_*.wgsl`.
- **Khắc phục vấn đề gì:** Giảm lượt đọc/ghi RAM trung gian giữa RMSNorm/SwiGLU và bước lượng tử hoá, giảm phân kỳ/băng thông Flash-Attention decode ở context dài trên GPU.
- **Kết quả đạt được:**
  - GPU `wgpu` tiếp tục cải thiện độ trễ mỗi token (`dispatch` giảm nhờ fused `qk_norm_rope`).
  - Lộ ra nút thắt static GEMV split + `ucrtbase!roundf/expf` trên CPU (`v0.6.0` đo ở Win Balanced: `449.0 / 29.9` CPU) — được sửa triệt để ở `v0.6.1`.

---

### `v0.6.1` (`v6.1`) — Vá nút thắt CPU, GQA KV-sharing & L1D `MT=8`
- **Spec:** [`B-v6-spec.md`](specs/B-v6-spec.md)
- **Công nghệ / kỹ thuật áp dụng:**
  - Quay về dynamic work-stealing GEMV với `grain` giới hạn `clamp(1, 16)` + GQA KV-sharing (`flash_kv_group_online`).
  - Thay `ucrtbase!roundf/expf` trong `quantize_block_q8_{k,0}`, `rmsnorm_scale_slice`, `swiglu_slice` bằng SIMD AVX-512/AVX2 thuần thanh ghi (`exp(-g)` bậc 9 `f64→f32`).
  - `gemm_mtile4_*` L1D-blocked (`MT=8`), `DEFAULT_PREFILL_BATCH=512`, song song hoá `RepackedWeights` bằng `std::thread::scope`.
- **Khắc phục vấn đề gì:** Chấm dứt nghẽn `Condvar` straggler ở 8 luồng CPU, cắt overhead gọi hàm toán học CRT và giảm thời gian nạp model.
- **Kết quả đạt được:**

| Model / Cấu hình | Prefill (`tok/s`) | Decode (`tok/s`) | So sánh / Ghi chú |
|---|---:|---:|---|
| `Qwen3-0.6B Q4_K_M` CPU 8T `kv=f16` | **`522.5`** | **`70.4`** | `+135%` decode vs `v0.6.0`; load `555 → 194 ms` |
| **`Qwen3-0.6B Q4_K_M` CPU 8T `kv=q8`** | `408.1` | **`61.7`** | **`+83.4%` vượt `llama.cpp` (`33.65`)** |
| **`Qwen3-0.6B Q4_K_M` `wgpu` `kv=q8`** | **`792.9`** | **`71.6`** | `92.5%` decode `llama.cpp` |
| `MiniMind-3` `load_ms` | — | — | **`39.4 → 13.3 ms`** |

---

### `v0.7.0` (`v7`, `b5d3940`) — Backend Native Vulkan 1.3 Compute (`coopmat` + `dp4a`)
- **Spec:** [`B-v7-spec.md`](specs/B-v7-spec.md)
- **Công nghệ / kỹ thuật áp dụng:**
  - [Vulkan 1.3](https://registry.khronos.org/vulkan/specs/1.3-extensions/html/vkspec.html) nạp động qua [`ash =0.38.0`](https://docs.rs/ash/0.38.0/ash/) (`loaded`, **0 C-SDK, 0 crate proc-macro**).
  - [`VK_KHR_cooperative_matrix`](https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_cooperative_matrix.html) (`16×16×16` `f16×f16 + f32 → f32`) cho Prefill trên nhân ma trận RDNA3.
  - [`SPV_KHR_integer_dot_product`](https://github.khronos.org/SPIRV-Registry/extensions/KHR/SPV_KHR_integer_dot_product.html) / `GL_EXT_integer_dot_product` (`dotPacked4x8EXT`) + kích hoạt `Q8_1` cho Decode.
  - [`VK_KHR_synchronization2`](https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VK_KHR_synchronization2.html) (`vkQueueSubmit2`, `vkCmdPipelineBarrier2`), Push Constants `64 B`, `VkArenaAllocator` + `HOST_CACHED` staging.
- **Khắc phục vấn đề gì:** Phá vỡ trần hiệu năng của `wgpu`/`WGSL` (`naga 24.0.0` thiếu `f16`, `dot4I8Packed`, `coopmat`), đưa Prefill GPU tăng gấp đôi và cắt RAM thừa của `wgpu`.
- **Kết quả đạt được:**

| Model / Cấu hình (Native Vulkan 1.3) | Prefill (`tok/s`) | Decode (`tok/s`) | So sánh / Ghi chú |
|---|---:|---:|---|
| **`Qwen3-0.6B Q4_K_M kv=q8`** | **`1567.4`** | **`78.7`** | **`2.04×` `wgpu`**, `97.1%` decode `llama.cpp` |
| **`Qwen3-0.6B Q4_K_M kv=f16`** | **`1577.9`** | **`75.7`** | **`2.01×` `wgpu`** |
| `Qwen3-0.6B Q8_0 kv=f16` | `1340.0` | `42.1` | Giảm Peak RSS **`391 MB`** vs `wgpu` |
| **`MiniMind-3 Q4_K_M kv=q8`** | **`6691.0`** | **`530.4`** | `load 5.8 ms` |

---

### `v0.7.1` (`v7.1`, `620eb78`) — Tối ưu vi kiến trúc RDNA3 (`coopmat_128`, `uvec4`, fused RoPE/KV)
- **Spec:** [`B-v7-spec.md`](specs/B-v7-spec.md)
- **Công nghệ / kỹ thuật áp dụng:**
  - 5 shader `coopmat_128` (`BM=128, BN=64`, `uint`-LDS `19.0 KB`, `direct coopMatStore`, `f16x2` activation flow), nâng `DEFAULT_GPU_PREFILL_CHUNK = 512`.
  - Đóng gói 8-block căn lề `uvec4` (`16 B`) cho `Q8_0` (`272 B / 256 pt`) & `Q4_0` (`144 B / 256 pt`).
  - GPU Token Embedding (`embed_tokens.comp`), Wave32 `16`-row/WG `dp4a` + `MUL_MAT_ADD`, hợp nhất `qk_norm_rope + kv_append`, GQA register Split-K Flash-Decoding xuất thẳng `Q8_1`.
- **Khắc phục vấn đề gì:** Thu hẹp nốt khoảng cách Prefill với `llama.cpp` do tile cũ `BM=64` nhỏ hơn `BM=128` và overhead copy `f32`/`embed`/barrier riêng lẻ.
- **Kết quả đạt được:**

| Model / Cấu hình (Native Vulkan 1.3) | Prefill (`tok/s`) | Decode (`tok/s`) | So sánh / Ghi chú |
|---|---:|---:|---|
| **`Qwen3-0.6B Q4_K_M kv=q8`** | **`2428.2`** | **`76.3`** | **`+2.0%` prefill vs `llama.cpp`**, `1.55×` `v7.0`, `3.01×` `wgpu` |
| `Qwen3-0.6B Q4_K_M kv=f16` | `2214.1` | `66.6` | `1.40×` `v7.0` |
| `Qwen3-0.6B Q8_0 kv=f16` | `2036.0` | `42.1` | `1.52×` `v7.0`, `-454.7 MB` RSS |
| **`MiniMind-3 Q4_K_M kv=q8`** | **`9907.9`** | **`565.8`** | `1.48×` `v7.0`, `first tok 52 ms` |

---

### `v0.7.2` (`5931436`) — Lượng tử hoá ILP hai ràng buộc Pha 1
- **Spec:** [`B-ilp-quant-spec.md`](specs/B-ilp-quant-spec.md)
- **Công nghệ / kỹ thuật áp dụng:**
  - Lượng tử hoá hỗn hợp tối ưu bằng quy hoạch nguyên tuyến tính hai ràng buộc dung lượng–độ trễ theo **True Fisher** ([`arXiv:2612.31117`](https://arxiv.org/abs/2612.31117)), giải bằng [HiGHS / `scipy.optimize.milp`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html) (có bộ giải thuần NumPy fallback).
  - Ràng buộc cấu trúc đặc thù engine: giữ fusion `QKV`/`Gate+Up`, tránh lượng tử hoá activation kép, tied embeddings cộng 2 nguồn Fisher, loại `F16` mặc định trên Vulkan.
  - Thêm lệnh `acme-engine profile-kernels` và `--plan <plan.json>` trong `acme-engine quantize`, bộ giả lập đối chiếu bit-exact `quant_sim.py`.
- **Khắc phục vấn đề gì:** Thay heuristic gán cứng kiểu `Q4_K_M` bằng kế hoạch lượng tử hoá đo đúng tốc độ/dung lượng thực tế trên từng backend (CPU/Vulkan).
- **Kết quả đạt được:** Pipeline 4 bước end-to-end hoạt động đầy đủ trên `MiniMind-3` và `Qwen3-0.6B` (`quant_sim.py` khớp `<= 1e-5` với Rust), giữ **0 crate Rust mới** và **0 proc-macro**.

---

### `v0.8.0` (`6d6a80b`) — ILP Pha 2 (`Q5_0`/`IQ4_NL`) + `AquaPIC` + Stage 2 Kernels + `KVBits` (`MMKV` v1)
- **Spec:** [`B-ilp-quant-spec.md §7–8`](specs/B-ilp-quant-spec.md), [`manual.vi.md §6.11`](manual.vi.md)
- **Công nghệ / kỹ thuật áp dụng:**
  - **ILP Pha 2:** bổ sung đầy đủ **`Q5_0`** (`5.50 bpe`) và **`IQ4_NL`** (`4.50 bpe`, bảng tra phi tuyến 16 tâm) trên CPU/SIMD/`wgpu`/Vulkan, lệnh `acme-engine ppl`, hiệu chỉnh độ trễ `recalibrate_latency.py` (sai số max `11.4% → 0.2%`), `--target-tok-s`.
  - **Đề xuất 1 — [`AquaPIC` (`arXiv:2612.36316`)](https://arxiv.org/abs/2612.36316) / [GPTQ (`arXiv:2210.17323`)](https://arxiv.org/abs/2210.17323):** bù lỗi block-Cholesky từng layer offline (`compensate_aquapic.py`) với `0` chi phí runtime.
  - **Đề xuất 2 — Stage 2 Kernel Opts:** CPU AVX-512 `gemm_mtile4_{q4k,q6k}_vnni512` (`<= 19` live ZMM, giải nén 1 lần cho mọi panel) + GQA-fused `cvt_f16_to_f32`; Vulkan `Q6_K` `14×uvec4 = 224 B`, `uvec2 q8_v2[]`, `coopmat_128` `BK=64` (`31.0 KB` LDS), Wave32 `qk_norm_rope`.
  - **Đề xuất 3 — [`KVBits` *"The 2KB Token"* (`arXiv:2612.40502`)](https://arxiv.org/abs/2612.40502):** sidecar nhị phân `MMKV` v1 (SVD + KL self-distillation), runtime `kvbits.rs` (`0 unsafe`, `0` alloc decode) thực thi **Absorbed Latent Attention** trực tiếp trên mã `int4` group-32 (CPU + Native Vulkan, 3 shader mới → tổng **51 SPIR-V**).
- **Khắc phục vấn đề gì:** Lấp khoảng trống Pareto giữa `4.5–6.5 bpe`, khôi phục chất lượng model nén sâu miễn phí lúc chạy, đẩy tốc độ `Q4_K_M` và `ilp-fast` tiến sát/vượt `llama.cpp`, và nén mạnh VRAM lịch sử chat dài.
- **Kết quả đạt được:**

| Model / Cấu hình | Prefill / Decode (`tok/s`) | PPL / KV VRAM | So sánh / Ghi chú |
|---|---:|---:|---|
| **`Qwen3-0.6B ilp-fast + AquaPIC`** (`369.6 MB`, Vulkan `kv=q8`) | **`2358.0 / 82.6`** | PPL **`96.21`** | **`+3.5%` decode vs `llama.cpp`**, khôn hơn `Q4_K_M` (`97.38`) |
| `MiniMind-3 ilp-p2 + AquaPIC` | — | `719.24 → 714.06 →` **`670.16`** | `0` chi phí runtime |
| `Qwen3-0.6B Q4_K_M` Vulkan `kv=q8` (Stage 2) | **`2410.0 / 75.7`** | — | Từ `2381.4 / 72.4`; **`+0.7%` prefill vs `llama.cpp`** |
| `Qwen3-0.6B Q4_K_M` CPU 8T `kv=f16` (Stage 2) | **`691.6 / 75.4`** | — | `+32.4%` prefill / `+7.1%` decode vs `522.5 / 70.4` |
| `KVBits r=64 / r=128` (`Qwen3-0.6B`, `ctx=2304`) | `1573.7 / 30.3` (`pp512`) · `918.1 / 20.7` (`pp2048`) | **`4.4 MB` (`57.3×`)** / **`8.9 MB` (`28.3×`)** | KL healing 100 bước CPU: `599,342 → 4,338` (`138×`↓) |

---

### `v0.8.1` *(Gói 1 — đã đo & kiểm chứng)* — Kéo `Q4_K_M` bắt kịp & vượt `llama.cpp`
- **Công nghệ / kỹ thuật đã áp dụng:**
  - **1A — Đóng gói 8-block `uvec4` không byte rác cho `Q6_K` (`105 × uvec4 = 1680 B / 8 blocks`, tail `1 + rem × 13`):** bỏ hẳn `14 B` rác/khối (`-6.25%` VRAM trên `lm_head` `133 MB` của `Qwen3-0.6B`) trong [`gpu_vk/buffer.rs`](../src/gpu_vk/buffer.rs), [`profile_kernels.rs`](../src/profile_kernels.rs) và cả 5 shader `Q6_K`.
  - **1B — `matvec_{q4_k,q6_k}_dp4a` 4-row/subgroup (`local_size = 32×4`) + bỏ nhánh `scale/min` + xen kẽ nạp cặp hàng:** đã thử 8-row/subgroup (`32×2`) nhưng profile cho thấy giảm occupancy trên RDNA3 với ma trận `Q4_K` vừa/nhỏ (`qkv_fused 72.5 → 86.1 µs`), nên giữ **4-row/subgroup** kết hợp branchless & pair-interleaved loads (`matvec_q4_k_dp4a.spv 14.356 B`, `matvec_q6_k_dp4a.spv 20.016 B`).
  - **1C — Fast `kv=f16` Flash-Attention + `split_count = div_ceil(128)`:** [`flash_attn_prefill_coopmat.comp`](../src/gpu_vk/shaders/flash_attn_prefill_coopmat.comp) chuyển `smem_kv` sang `uint[16 * 68]` (`f16x2`) với đường copy `kv=f16` trực tiếp (0 convert thừa); [`flash_attn_decode_splitk_part.comp`](../src/gpu_vk/shaders/flash_attn_decode_splitk_part.comp) tách nhánh `kv_type` ra ngoài vòng `t`; đổi `split_count` sang `div_ceil(128)` giảm overhead partial-buffer.
  - **1D — `matmul_{q4_k,q6_k}_coopmat_128` nạp `XBuf` bằng `uvec4` 128-bit:** cắt 4× số lệnh nạp A-matrix. *(Đã thử thu `smem_c` về `[256]` nhưng vòng `for (s=0..4) if (sg_id==s)` gây lỗi hạ mã `coopMatStore` trên driver RDNA3, nên giữ `smem_c[4 * 256]` — `vk_parity 9/9` pass.)*
- **Khắc phục vấn đề gì:** Loại bỏ ~6,25% băng thông thừa của `Q6_K`, che độ trễ RAM ở `matvec`, bỏ convert `f16→f32→f16` thừa khi chạy `kv=f16` và giảm 4× lệnh load A-matrix ở Prefill.
- **Kết quả đạt được (cùng phiên đo `v0.8.2` vs `llama.cpp b13141` `2374.29 / 80.76` `kv=q8_0`, `2678.50 / 81.87` `kv=f16`):**

| Cấu hình / Micro-profile | Trước | Sau (`v0.8.1`) | So sánh / Ghi chú |
|---|---:|---:|---|
| `lm_head q6_k` / `q4_k` | `3328.9` / `2302.7 µs` | **`3225.1`** / **`2255.4 µs`** | `-103.8 µs` cho `Q6_K` |
| `ffn_gate_up_fused` / `ffn_down` `q6_k` | `144.9` / `70.9 µs` | **`136.8`** / **`68.2 µs`** | Zero-pad `105×uvec4` |
| **`Q4_K_M kv=q8`** | `2410.0 / 75.7` | **`2432.9 / 80.7 tok/s`** | Prefill **`+2.5%` vs `llama.cpp`**, Decode **`99.9%`** |
| `Q4_K_M kv=f16` | `2410.0 / 72.7` | **`2464.0 / 76.1 tok/s`** | `+54.0` prefill, `+3.4` decode |
| **`ilp-fast + AquaPIC kv=q8`** (`370 MB`, PPL `96.21`) | `2358.0 / 82.6` | **`2346.7 / 84.8 tok/s`** | Decode **`+5.0%` vs `llama.cpp`** |
| **`MiniMind-3 Q4_K_M kv=q8`** | — | **`> 10,364 tok/s`** prefill | `load 6.1 ms` |

---

### `v0.8.2` *(Gói 2 — đã đo & kiểm chứng)* — Tăng tốc `KVBits` Vulkan `2.29×–4.46×`
- **Công nghệ / kỹ thuật đã áp dụng:**
  - **2B — Ma trận chiếu `E/D` dạng `f16x2` đã transpose (coalesced) + song song hoá [`kvbits_encode.comp`](../src/gpu_vk/shaders/kvbits_encode.comp):** giảm `2×` VRAM & băng thông đọc `E_kv`, `D_k_t`, `D_v_t`; 32 lane trong Wave32 đọc liền kề 100%; lưới `kvbits_encode` nâng lên `(n_tok, 2, s_words)` × `8` Wave32/WG (0 tranh chấp scale word).
  - **2A + 2C — Split-K + GQA-grouped + `uvec4` + `dp4a` Decode + fused `Q8_1` out:** [`flash_attn_kvbits_decode.comp`](../src/gpu_vk/shaders/flash_attn_kvbits_decode.comp) (Pass 1, `16.5 KB` LDS) lượng tử hoá `q_lat` sang `int8` dùng [`dotPacked4x8EXT`](https://github.khronos.org/SPIRV-Registry/extensions/KHR/SPV_KHR_integer_dot_product.html) và đọc `uvec4` `kv_k_q4`/`kv_v_q4`; shader mới **`flash_attn_kvbits_decode_reduce.comp`** (Pass 2, tổng **52 shader SPIR-V**) gộp Split-K, chiếu `d_v_t` `f16x2` coalesced và ghi thẳng `Q8_1` (bỏ 28 dispatch thừa/token, tái dùng `fa_split_out_buf` `0` cấp phát GPU).
  - **2D — Tiled GQA `uvec4` + `dp4a` Prefill ([`flash_attn_kvbits_prefill.comp`](../src/gpu_vk/shaders/flash_attn_kvbits_prefill.comp)):** 4 query token/WG (`12.25 KB` LDS) chia sẻ `kvh` trong L1/L2, hỗ trợ xuất `f16x2` cho `Wo` `coopmat_128`.
- **Khắc phục vấn đề gì:** Khắc phục tốc độ `KVBits` bản đầu (`20–30 tok/s`) do ít WG chạy song song, đọc `E/D` `FP32` nhảy cóc và giải mã `int4` scalar từng phần tử.
- **Kết quả đạt được (`Qwen3-0.6B Q4_K_M`, Vulkan Full-GPU, giữ nén `57.3×` ở `ctx=2304`):**

| Cấu hình `KVBits` | KV VRAM | `v0.8.0` (`pp / tg`) | `v0.8.2` (`pp / tg`) | So sánh / Chất lượng |
|---|---:|---:|---:|---|
| **`r=64` (`pp512 / tg128`)** | **`3.9 MB`** | `1573.7 / 30.3` | **`1753.6 / 69.5`** | Decode **`2.29×`** |
| **`r=64` (`pp2048 / tg128`)** | **`4.4 MB`** | `918.1 / 20.7` | **`1004.8 / 62.0`** | Decode **`3.00×`** (`94.4%` `q8` ở `1/32` VRAM) |
| **`r=128` (`pp512 / tg128`)** | **`7.9 MB`** | `1129.3 / 19.1` | **`1408.6 / 62.7`** | Decode **`3.28×`** |
| **`r=128` (`pp2048 / tg128`)** | **`8.9 MB`** | `562.3 / 12.5` | **`786.9 / 55.7`** | Decode **`4.46×`**, PPL `4338.33 → 4328.27` (`-0.23%`) |
| `MiniMind-3 r=64` PPL | — | `3358.17` | `3440.08` | `+2.4%` do `f16x2` `E/D` + `int8` `q_lat` |
  - **Cổng chất lượng:** `fmt` PASS, **5/5 `clippy`** PASS, `ilp_quant 5/5`, `kvbits 3/3` (`CPU==Vulkan`), `vk_parity 9/9` (`0` decode GPU alloc), **`0` `proc-macro`** (`default` & `gpu-vulkan`).

---

### `v0.8.3` — XGrammar Adaptive Token Mask Cache & Vulkan GPU Masked Top-K
- **Công nghệ / kỹ thuật áp dụng:**
  - [**XGrammar (`arXiv:2411.15100`)**](https://arxiv.org/abs/2411.15100) — tách token *độc lập ngữ cảnh* và *phụ thuộc ngữ cảnh* theo từng vị trí luật trong [`grammar/cache.rs`](../src/grammar/cache.rs) (`CompiledGrammar`): tính điểm bất động `nullable`/`FIRST`/`FOLLOW` trên CFG mức byte, local DFA (giới hạn `256` trạng thái kèm stack DFS fallback), đường tắt O(1) cho subtree tự lặp không chạm `SENTINEL`, mặt nạ thích nghi `AdaptiveMask` (`Empty` / `Sparse <= 512` / `Bitset`), bảng `UncertainTable` gom nhóm theo byte đầu `FOLLOW ∩ FIRST(parent)` (giới hạn `8192` + `fallback_dynamic`).
  - **Tra cứu byte token O(1) & 0-alloc:** [`grammar/trie.rs`](../src/grammar/trie.rs) thêm `token_bytes_blob` + `token_byte_ranges` (`token_bytes()`); [`grammar/gbnf.rs`](../src/grammar/gbnf.rs) dẫn xuất `Hash`/`PartialEq`/`Eq` cho `Grammar` và `ByteSet::intersect`; [`grammar/matcher.rs`](../src/grammar/matcher.rs) dùng `Arc<CompiledGrammar>` với đường nóng `compute_mask` **0 cấp phát heap** (đường tắt 1-byte suffix không cần stack verify).
  - **Cache ngữ pháp ở Server & CLI:** [`server/tools.rs`](../src/server/tools.rs) tách `compile_tool_grammar_spec`; [`server/scheduler.rs`](../src/server/scheduler.rs) thêm `GrammarCache` (cap `64`) dùng chung giữa các request `json_object`, JSON Schema, GBNF và `tools`; [`main.rs`](../src/main.rs) biên dịch `CompiledGrammar` 1 lần cho `generate` và mọi lượt `chat`.
  - **Native Vulkan GPU-side Masked Top-K / Argmax (1-submit, `0` GPU alloc):** [`argmax_topk_pass1.comp`](../src/gpu_vk/shaders/argmax_topk_pass1.comp) thêm binding 3 `MaskBuf` và push constant `use_mask` cho cả nhánh nhanh Wave32 (`top_k == 1`) lẫn nhánh tổng quát (`top_k <= 128`); [`gpu_vk/session.rs`](../src/gpu_vk/session.rs), [`gpu_backend.rs`](../src/gpu_backend.rs) và [`model/forward.rs`](../src/model/forward.rs) cấp phát tĩnh `grammar_mask_buf` (~`19 KB` cho `Qwen3`) + `mask_upload_bytes` trước `baseline_allocs`, cho phép `Session::step_sample` chạy **1 `vkQueueSubmit2`** duy nhất khi có `allowed_mask` (không kéo `606 KB` logits về CPU).
- **Khắc phục vấn đề gì:** Trước `v0.8.3`, `VocabTrie::compute_mask` duyệt DFS từ vựng mất `6.083 ms/tok` (đỉnh `14.974 ms`) trên `Qwen3-0.6B` (`vocab=151.669`) cộng chi phí kéo `606 KB` logits về CPU, kéo tụt tốc độ decode GPU khi ép JSON Schema / Tool Calling.
- **Kết quả đạt được (`AMD Radeon 780M`, `Qwen3-0.6B Q4_K_M`):**

| Kịch bản đo | Trước (`v0.8.2`) | Sau (`v0.8.3`) | Ghi chú |
|---|---:|---:|---|
| `compute_mask` `Part A 78M` (`vocab=24,000`) | `0.012 ms/tok` | **`0.000 ms/tok`** | `compile = 0.43 ms` |
| **`compute_mask` `Qwen3-0.6B` (`vocab=151,669`)** | `6.083 ms/tok` *(max `14.974`)* | **`0.014 ms/tok`** *(max `0.033`)* | **`435×` TB / `454×` đỉnh** |
| Vulkan decode tự do (`128 tok`, `kv=q8`) | — | **`82.29 tok/s`** | `1.56 s` |
| **Vulkan decode `--json-schema` (`91 tok`)** | — | **`82.68 tok/s`** | **`~100%`** tốc độ tự do |
| `acme-engine bench` (`pp512 / tg128`, `kv=q8`) | — | `2356.6 / 75.9 tok/s` | `load 126.3 ms` |
  - **Cổng chất lượng:** `fmt` PASS, **5/5 `clippy`** PASS (`default`, `gpu-vulkan`, `gpu-wgpu`, `gpu-wgpu,gpu-vulkan`, `aarch64-unknown-linux-gnu`), `grammar 5/5` (gồm parity vét cạn đa bước cho JSON Schema, GBNF nullable/ambiguous, triggered `<tool_call>` và `0` heap alloc), `vk_parity 10/10` (gồm `test_vk_masked_topk_parity` greedy + `top_k=16` với `0` GPU alloc), `continuous_batching 3/3`, `server_api 1/1`, `speculative 5/5`, **`0` `proc-macro`** (`default` & `gpu-vulkan`); chỉ `argmax_topk_pass1.spv` được biên dịch lại qua `glslang.exe` (Vulkan 1.3; `spirv-val` chưa có sẵn trong `scratch\vk-tools\bin`).

---

### `v0.8.4` — NumericBridge Per-Layer Cross-Backend Parity & Auto-Bisect Harness
- **Công nghệ / kỹ thuật áp dụng:**
  - [**NumericBridge (`arXiv:2612.41334`)**](https://arxiv.org/abs/2612.41334) — khung đối chiếu số học từng tầng chéo backend trong [`parity.rs`](../src/parity.rs) (`0 unsafe`): thu thập `embed`, `(L{i}.post_attn, L{i}.post_ffn)` và `logits`; tính `max_abs_err`, `mean_abs_err`, `rmse`, `rel_l2_err`, `cosine_sim`, `nan_inf_count`, `top1`, `top5_overlap`, `kl_div` (softmax `f64` ổn định); tự chỉ đích danh `first_divergent_stage` và phân loại nguyên nhân gốc (`nan_or_inf`, `layout_or_indexing`, `norm_or_scale_mismatch`, `quant_or_rounding_drift`).
  - **Hook trace `0` chi phí đường nóng:** [`model/layer.rs`](../src/model/layer.rs) thêm `forward_layer_traced` / `forward_layer_batch_traced`; [`gpu_vk/session.rs`](../src/gpu_vk/session.rs) thêm `record_trace_copy` (`trace_staging: Option<&VkAllocatedBuffer>`, không đổi `baseline_allocs` hay dispatch khi `None`); [`gpu_backend.rs`](../src/gpu_backend.rs) & [`model/forward.rs`](../src/model/forward.rs) xuất `Session::trace_prefill` / `trace_step` (đầy đủ per-layer trên CPU & Vulkan, `embed`+`logits` trên `wgpu`).
  - **Lệnh CLI `acme-engine parity` ([`main.rs`](../src/main.rs)):** hỗ trợ `--ref <scalar|cpu>`, `--cand <cpu|vulkan|wgpu>`, `--kv-type`, `--ref-kv-type` (mặc định khớp `--kv-type` khi `--ref cpu`), `--n-prompt`, `--tokens`, `--cos-tol`, `--abs-tol`, `--json-out` (không BOM), đồng thời sửa banner `--help` động theo `engine v{VERSION}`.
- **Khắc phục vấn đề gì:** Trước `v0.8.4`, các test parity chỉ so sánh logits cuối nên khó khoanh vùng tầng/shader đầu tiên bị lệch số (như lỗi `coopMatStore` `cos=0.0414` hay trôi số `KVBits f16x2` ở `v0.8.1–v0.8.2`).
- **Kết quả chẩn đoán thực tế đầu tiên (`AMD Radeon 780M`, `acme-engine parity` & `tests/parity_bridge.rs`):**

| Cặp đối chiếu | Tầng lệch nhất | `1-cos` | `max_abs` | `top5` / `kl` | Kết quả |
|---|---|---:|---:|---|---|
| `MiniMind-3 Q4_K_M kv=f16` (`CPU` vs `Vulkan`) | `decode_step_0/L7.post_ffn` | `4.34e-3` | `0.287` | `5/5` / `1.102e-2` | **PASS** |
| `MiniMind-3 Q4_K_M kv=q8` (`CPU` vs `Vulkan`) | `decode_step_1/logits` | `3.42e-3` | `1.187` | `5/5` / `1.478e-2` | **PASS** |
| `Qwen3-0.6B Q4_K_M kv=f16` (`CPU` vs `Vulkan`) | `prefill/logits` | `3.41e-3` | `0.927` | `5/5` / `4.878e-3` | **PASS** |
| `Qwen3-0.6B Q4_K_M kv=q8` (`CPU` vs `Vulkan`) | `prefill/logits` | `9.28e-3` | `1.534` | `4/5` / `3.450e-2` | **PASS** |
| `Qwen3-0.6B` `CPU f32` vs `CPU f16` KV | `L0.post_attn` | `2.04e-6` / `1.02e-5` | — | — | Tham chiếu |
| **`Qwen3-0.6B` `CPU f32` vs `CPU Q8_G` KV** | `L0.post_attn` | **`9.79e-3` / `1.53e-2`** | — | — | Cao hơn `4,800×` vs `f16` (`CPU↔Vulkan` chỉ `1.38e-3..2.05e-3`) |
  - **Cổng chất lượng:** `fmt` PASS, **5/5 `clippy`** PASS (`default`, `gpu-vulkan`, `gpu-wgpu`, `gpu-wgpu,gpu-vulkan`, `aarch64-unknown-linux-gnu`), `parity_bridge 3/3` (gồm auto-bisect 4 loại lỗi nhân tạo + JSON roundtrip + `CPU Scalar` vs `SIMD` + `Vulkan selftest` & real models), `vk_parity 10/10`, `grammar 5/5` (`Qwen3` `0.007 ms/tok` mean), `kvbits 3/3`, **`0` `proc-macro`** (`default` & `gpu-vulkan`).

---

### `v0.9.0` — Speculative Decoding v2: Native Vulkan 1-Submit Batched Verify & Prompt Lookup N-gram
- **Công nghệ / kỹ thuật áp dụng:**
  - [**Speculative Decoding (Leviathan et al., `arXiv:2211.17192`)**](https://arxiv.org/abs/2211.17192) — sửa nút thắt `Session::forward_all_batched` trước đây bị rơi về `self.forward_all` tuần tự (`K+1` lần đọc trọng số & `K+1` submit) trên Full-GPU Vulkan: bổ sung **`VkVerifyBuffers` lazy** (`VK_MAX_VERIFY_BATCH = 16`, `0` VRAM & `0` alloc cho decode thường) trong [`gpu_vk/session.rs`](../src/gpu_vk/session.rs), [`gpu_backend.rs`](../src/gpu_backend.rs) và [`model/forward.rs`](../src/model/forward.rs), chạy `rmsnorm` + `matmul_*_coopmat` đa hàng cho `lm_head` trong **1 `vkQueueSubmit2`** duy nhất (0 chỉnh sửa shader, `SPV_DIFF=0`).
  - [**Prompt Lookup Decoding (PLD)**](https://github.com/apoorvumang/prompt-lookup-decoding) — thêm `PromptLookupConfig`, `PromptLookupRunner` và `lookup_ngram_draft` (`0 unsafe`) trong [`speculative.rs`](../src/speculative.rs): khớp hậu tố n-gram dài nhất & gần nhất trong `prompt + generated`, lọc tiền tố hợp lệ theo `GrammarMatcher` (`snapshot`/`restore`), **0 model nháp / 0 VRAM phụ**, bảo toàn chính xác greedy lẫn phân phối stochastic (Dirac-delta `q(t)=1` → chấp nhận `p(t)` / lấy mẫu lại trên `p` đã đặt `p(t)=0`), và tự rơi về `step_sample` (GPU Top-K / Masked Top-K) khi miss để giữ overhead ~0%.
  - **Nối đồng bộ CLI / `bench` / `serve`:** cờ `--draft-ngram <2..=6>` (`min_ngram = n.min(3)`, loại trừ lẫn nhau với `--draft-model`) trong [`main.rs`](../src/main.rs), [`server/routes.rs`](../src/server/routes.rs) và [`server/scheduler.rs`](../src/server/scheduler.rs).
  - **Phát hiện & vá lỗi phần cứng AMD RDNA3 bằng `v0.8.4` NumericBridge:** `acme-engine parity` khoanh vùng lỗi có sẵn trên `flash_attn_prefill_coopmat` khi `kv_type != F32`, `start_pos + batch > 16` và workgroup cuối có subgroup 1 rỗng (`last_wg_toks <= 16` — xảy ra ở mọi batched verify `batch <= 16` và prefill `n_tok % 32 in 1..=16`, gây `L0.post_attn 1-cos = 0.58–0.75`). Vá gọn trong [`gpu_vk/session.rs`](../src/gpu_vk/session.rs) bằng điều kiện `prefer_coop_fa = kv_type != F32 && batch >= 17 && last_wg_toks > 16` (`0` sửa `.spv`): `L0.post_attn` giảm từ `0.628 → 6.61e-4` (`n=24, chunk=8`), `0.586 → 4.53e-4` (`n=48 kv=q8`), `0.639 → 9.92e-5` (`n=48 kv=f16`); self-draft `Qwen3 Q4_K_M` nhảy từ `5.8%` → **`100.0%` accept**.
- **Khắc phục vấn đề gì:** Mở khoá tăng tốc thực tế của cả `--draft-model` lẫn `--draft-ngram` trên Vulkan Full-GPU (`Qwen3-0.6B`) vượt xa ngưỡng băng thông decode 1-token (~`80 tok/s`).
- **Kết quả đo thực tế (`AMD Radeon 780M`, `Qwen3-0.6B`, Vulkan Full-GPU `kv=q8` vs `llama.cpp b13141` `79.79–80.76 tok/s`):**

| Kịch bản đo | Standalone (`tok/s`) | `v0.9.0` Speculative (`tok/s`) | Accept / K | Tăng tốc (vs standalone / vs `llama.cpp`) |
|---|---:|---:|---:|---:|
| **`bench` `Q4_K_M` `512/128` (baseline 3 lần)** | **`79.4`** (`79.3–79.6`) | — | — | không hồi quy |
| **`bench` `Q4_K_M` `--draft-ngram 3 -k 8 --draft-adaptive`** *(synthetic-repeat)* | `79.4` | **`220.7`** (`pp 2399.0`) | **`89.0%` / `K=8`** | **`2.78×`** / **`2.73×`** |
| **W1 Verbatim Repeat (`generate` 128 tok, `temp=0`, exact match)** | `84.68` | **`247.03`** *(0.52s gộp prefill)* | **`100.0%` / `K=8`** | **`2.92×`** / **`3.06×`** |
| **W2b Direct Code-Edit (`generate` 64 tok, `temp=0`, no `<think>`)** | `80.48` | **`91.43`** *(gộp 0.07s prefill)* | `35.6%` / `K=5` | **`1.14×`** (~`1.26×` thuần decode) |
| **W2 ChatML Code-Edit (`generate` 128 tok, có `<think>`)** | `84.23` | **`86.91`** | `34.5%` / `K=7` | `+3.2%` *(lệch tie `coopmat` vs `dp4a` trong `<think>`)* |
| **W3 JSON Schema (`generate` 27 tok, cả hai JSON hợp lệ)** | `84.82` | `68.42` *(0.39s gộp 0.06s prefill)* | `0%` (`0` hit, `28` miss) | ~`81.8 tok/s` thuần decode |
| **W4 Open-ended Chat (`generate` 128 tok, low-overlap)** | `84.39` | **`86.35`** | `87.5%` (`1` hit / `120` miss) | `+2.3%` *(~0 overhead)* |
| **W5 `--draft-model`: `F16` target + `Q4_K_M` draft (`128 tok`)** | `27.25` | **`40.76`** *(adaptive `K=8`)* / **`37.29`** *(fixed `K=4`)* | **`77.2%`** / **`77.0%`** | **`1.50×`** / **`1.37×`** |
| **Sanity Self-Draft: `Q4_K_M` + `Q4_K_M` (`64 tok`)** | `85.18` | `53.16` | **`100.0%` / `K=4`** | kiểm chứng pipeline 1-submit đúng 100% |

- **Cổng chất lượng:** `fmt` PASS, **5/5 `clippy`** PASS (`default`, `gpu-vulkan`, `gpu-wgpu`, `gpu-wgpu,gpu-vulkan`, `aarch64-unknown-linux-gnu`), `vk_parity 11/11` (thêm `test_vk_batched_verify_matches_sequential` kiểm cả `F32`/`F16`/`Q8`, `truncate` và hồi quy `MiniMind-3 n=48 kv=q8`), `speculative 9/9` (thêm 4 test `PromptLookup`: longest-recent match, greedy exact, Dirac residual 60.000 mẫu, JSON Schema), `parity_bridge 3/3`, `grammar 5/5`, `server_api 1/1`, **`PROC_MACRO_DEFAULT=0`**, **`PROC_MACRO_VULKAN=0`**, **`SPV_DIFF=0`**.
- **Lộ trình kế tiếp (`v0.9.1`):** EAGLE-3 1-layer sidecar ([`arXiv:2503.01840`](https://arxiv.org/abs/2503.01840)) + tree attention verify khi có checkpoint trọng số draft 1-layer GGUF tương thích.

---

### `v0.9.1` — EAGLE-3 1-Layer Sidecar Speculative Decoding (`LlamaForCausalLMEagle3` / `MMEG` v1)
- **Công nghệ / kỹ thuật áp dụng:**
  - [**EAGLE-3 (`arXiv:2503.01840`)**](https://arxiv.org/abs/2503.01840) — căn chỉnh **khớp 100% kiến trúc chính thức `LlamaForCausalLMEagle3` của SGLang / SpecForge**: trích **3 tầng hidden states `post_ffn`** `[l0, l1, l2]` (`[1, L//2-1, L-4]`, tức `[1, 13, 24]` cho `Qwen3-0.6B`), giữ `prev_feat` làm attention residual, nối `[input_layernorm(emb) || hidden_norm(prev_feat)]` (`2*d`) đưa thẳng vào `q/k/v_proj`, từ vựng nháp thu gọn `draft_vocab <= target_vocab` kèm bảng ánh xạ `d2t`.
  - **Định dạng sidecar nhị phân `MMEG` v1 (`56` byte header, `0 unsafe`)** trong [`eagle3.rs`](../src/eagle3.rs): tự lượng tử hoá ma trận `F16` → `Q8_0` khi `in_dim % 32 == 0` để tăng tốc `matvec_with` CPU SIMD (tất cả luồng vật lý); kiểm chứng đầy đủ magic/version/shape/`d2t`.
  - **Trích 3 tầng hidden state trên CPU & Native Vulkan (`0` sửa shader, `SPV_DIFF=0`):** thêm `VkEagleTapBuffers` lazy (`HostStaging`, `0` VRAM / `0` alloc cho decode thường) và `record_eagle_tap_copy` trong [`gpu_vk/session.rs`](../src/gpu_vk/session.rs), [`gpu_backend.rs`](../src/gpu_backend.rs), [`model/forward.rs`](../src/model/forward.rs) (`prefill_with_features`, `forward_all_batched_with_features`).
  - **Tích hợp đồng bộ & lossless:** `Eagle3Runner` hỗ trợ greedy exact, residual sampling trên tập con `d2t` (bảo toàn 100% cả token nằm ngoài `d2t`), adaptive `K`, lọc `GrammarMatcher` kèm fallback target khi grammar chặn sạch `d2t`; nối cờ `--eagle3 <path.eagle3>` vào `generate`, `bench`, `serve` (loại trừ lẫn nhau với `--draft-model` và `--draft-ngram`).
  - **Công cụ chuyển đổi HuggingFace & Trainer Colab GPU:**
    - [`tools/eagle3/convert_hf_eagle3.py`](../tools/eagle3/convert_hf_eagle3.py) (thuần Python + NumPy, không cần cài `safetensors`/`transformers`): tải và convert trực tiếp checkpoint chính thức **`LlamaForCausalLMEagle3`** từ HuggingFace (ví dụ [`GavinLucky/SGLang-EAGLE3-Qwen3-0.6B-SpecForge`](https://huggingface.co/GavinLucky/SGLang-EAGLE3-Qwen3-0.6B-SpecForge), 68K ShareGPT × 10 epochs, MIT) sang `.eagle3` (`MMEG` v1) trong `10` giây.
    - [`tools/eagle3/train_eagle3.py`](../tools/eagle3/train_eagle3.py): hỗ trợ `--device cuda`, `--bf16`, `--hf-dataset`, `--batch-size`, `--save-every` để train trên Google Colab GPU hoặc thử nghiệm nhanh CPU.
- **Kết quả đo thực tế (`AMD Radeon 780M`, Vulkan Full-GPU `kv=q8`, sidecar thật `GavinLucky/SGLang-EAGLE3-Qwen3-0.6B-SpecForge` `106.64 MB`, `V_d=32000/151936`, `tap=[1, 13, 24]`):**

| Model / Kịch bản (`128 tok`, `temp=0`) | Standalone (`tok/s`) | `--eagle3` (`tok/s`) | Accept / K | So sánh |
|---|---:|---:|---:|---|
| **`Qwen3-0.6B F16`** — Plain completion | `27.52` | **`35.75`** *(adaptive)* | **`44.7%` / `K=2`** | **`+29.9%` nhanh hơn `F16`** |
| **`Qwen3-0.6B F16`** — Python code (`def fibonacci`) | `27.39` | **`33.31`** *(adaptive)* | **`43.5%` / `K=5`** | **`+21.6%` nhanh hơn `F16`** |
| **`Qwen3-0.6B F16`** — ChatML Coding | `26.57` | **`32.01`** *(adaptive)* | **`39.1%` / `K=1`** | **`+20.5%` nhanh hơn `F16`** |
| **`Qwen3-0.6B F16`** — ChatML Q&A (`<think>`) | `27.00` | `26.57` *(adaptive)* / `26.71` (`K=4`) | `33.9%` / `15.9%` | ngang bằng |
| **`Qwen3-0.6B Q4_K_M`** — Plain completion | `84.19` | `63.74` *(adaptive)* | **`61.3%` / `K=8`** | bị giới hạn bởi `lm_head` `32K` chạy CPU |
| **`Qwen3-0.6B Q4_K_M`** — ChatML Q&A | `79.28` | `50.22` *(adaptive)* / `43.15` (`K=4`) | `40.2%` / `25.4%` | `K=4→8` tốn `~10.3 ms/tok` draft CPU |
| **`Qwen3-0.6B Q4_K_M`** — ChatML Coding | `84.82` | `49.36` *(adaptive)* | `36.0%` / `K=1` | `lm_head` CPU chưa lên GPU |

> **Phát hiện nút thắt chính cho `v0.9.2`:** So với bản prototype 22 giây (`accept=4.3%`), checkpoint thật SpecForge đẩy tỷ lệ chấp nhận trên `Q4_K_M` lên **`61.3%` (`K=8`)** và giúp **`F16` nhanh hơn `+20–30%` ngay lập tức**. Tuy nhiên trên **`Q4_K_M`**, bước nháp `1`-tầng kèm `lm_head 32K × 1024` đang chạy trên **CPU** (`~10.3 ms`/từ nháp — gần bằng cả model 28 tầng trên Vulkan GPU `11.6 ms`!). Đưa **bộ nháp EAGLE-3 lên Vulkan GPU** + thêm `Auto-Bypass` (`K=0`) + small-batch `dp4a` verify là chìa khoá để `Q4_K_M` vượt mốc `120–160+ tok/s`.

- **Cổng chất lượng:** `fmt` PASS, **5/5 `clippy`** PASS (`default`, `gpu-vulkan`, `gpu-wgpu`, `gpu-wgpu,gpu-vulkan`, `aarch64-unknown-linux-gnu`), `eagle3 4/4`, `vk_parity 12/12` (gồm `test_vk_eagle_feature_tap_matches_cpu` trên selftest & `MiniMind-3 Q4_K_M` cho `F32`/`Q8` và `test_vk_full_decode_zero_alloc`), `speculative 9/9`, `parity_bridge 3/3`, `grammar 5/5`, `server_api 1/1`, **`PROC_MACRO_DEFAULT=0`**, **`PROC_MACRO_VULKAN=0`**, **`SPV_DIFF=0`**.

---

### `v0.9.2` — Vulkan GPU EAGLE-3 Draft (`VkEagleDraft`), GPU Verify Batch Argmax & Auto-Bypass (`K=0`)
- **Công nghệ / kỹ thuật áp dụng:**
  - **Đưa toàn bộ bộ nháp EAGLE-3 1 tầng lên GPU Native Vulkan ([`gpu_vk/eagle.rs`](../src/gpu_vk/eagle.rs), `0` sửa `.spv`):** tái sử dụng 100% compute shader SPIR-V có sẵn (`embed_tokens` đọc trực tiếp bảng embedding tied trên VRAM với `target_vocab`, `rmsnorm_q8_1` song song `row_offset=0/1`, `matvec_*_dp4a` với `MUL_MAT_ADD`, `rope`, `kv_append` `v_fused`, `flash_attn_decode` `fa_fused_q8`, `swiglu_q8_1`, `argmax_topk_pass1/2`). Truyền trực tiếp 3 tầng feature `TapSlot(slot)` trên VRAM từ `eagle_tap_bufs` (thêm `TRANSFER_SRC` + `last_batch`) vào `fc_fuse`, bỏ hẳn copy feature/hidden/logits về CPU khi `temp=0` (chỉ đọc về **8 byte**).
  - **Mặc định `Q8_0` trên GPU + tuỳ chọn `Q4_0`:** thêm `EagleGpuQuant` (`Q8_0` mặc định — tỷ lệ chấp nhận cao hơn `+2.9%` và không tốn bước lượng tử hoá lại lúc nạp; có thể đặt `MM_EAGLE3_GPU_QUANT=q4` hoặc `q4_0` để giảm nửa VRAM bộ nháp).
  - **GPU Verify Batch Argmax ([`gpu_vk/pipelines.rs`](../src/gpu_vk/pipelines.rs), [`gpu_vk/session.rs`](../src/gpu_vk/session.rs)):** thêm `write_descriptor_set_ranges`, mở rộng `VkVerifyBuffers` (`argmax_out_buf`, `argmax_staging`, `sets_argmax`) và `VkForwardCopy::BatchArgmax` — chạy `argmax_topk_pass1/2` cho từng hàng `r in 0..B` ngay trên GPU, giảm đọc ngược mỗi vòng verify từ `B × 151.936 × 4 B` (`~5.5 MB`) xuống **`B × 8 B` (`72 B`)**.
  - **Cầu chì Auto-Bypass (`K = 0`) trong [`eagle3.rs`](../src/eagle3.rs):** khi `--draft-adaptive` bật, không hạ `K` xuống `1` nếu `k_draft >= 2`; khi `steps >= 4` và có 2 vòng liên tiếp `(accepted == 0 || alpha < 0.25) && ema_alpha < 0.28`, tạm chuyển sang `target.step_sample` (GPU Top-K) trong cửa sổ `32 → 64 → 128` token rồi reset draft & thăm dò lại EAGLE-3.
- **Khắc phục vấn đề gì:** Giải quyết triệt để nút thắt `lm_head 32K×1024` chạy CPU của `v0.9.1`: thời gian mỗi từ nháp tụt từ **`~10.3 ms` → `~1.63 ms/từ` (nhanh hơn `6.3×`)**, kéo `Qwen3-0.6B Q4_K_M` vượt mốc `100 tok/s`, kéo `F16` gần gấp `3×` baseline, và giảm mạnh thiệt hại ở các prompt `<think>` / khó nhờ Auto-Bypass.
- **Kết quả đo thực tế (`AMD Radeon 780M`, Vulkan Full-GPU `kv=q8`, `128 tok`, `temp=0`, `repeat-penalty=1.0`, `qwen3-0.6b-specforge.eagle3` `106.64 MB`, so với `llama.cpp b13141` `79.79–80.76 tok/s`):**

| Model / Kịch bản | Baseline (`tok/s`) | `v0.9.2` EAGLE-3 GPU (`tok/s`) | Accept / K | Tăng tốc (vs baseline) |
|---|---:|---:|---:|---:|
| **`Q4_K_M`** — `"The capital of France is"` (`Q8_0`, adaptive) | `81.72` | **`103.42`** | **`67.6%` / `K=8`** | **`1.27×`** (`+28.1%` vs `llama.cpp`) |
| **`Q4_K_M`** — `"The capital of France is"` (`Q8_0`, `K=4` / `K=8`) | `81.72` | **`98.76`** / **`94.05`** | `60.4%` / `37.6%` | **`1.21×`** / `1.15×` |
| **`Q4_K_M`** — `"The capital of France is"` (`Q4_0`, `K=4`) | `81.72` | **`98.22`** | `62.3%` / `K=4` | **`1.20×`** |
| **`Q4_K_M`** — `"AI 1950s"` (`Q8_0`, `K=4` / adaptive) | `80.40` | `70.59` / `69.96` | `34.3%` / `7.4%` (bypass) | Auto-Bypass giữ sát baseline |
| **`Q4_K_M`** — `"def fibonacci(n):"` (`Q8_0`, `K=4` / adaptive) | `77.55` | `57.43` / **`70.18`** | `22.7%` / `10.3%` (bypass) | `+12.8 tok/s` nhờ Auto-Bypass |
| **`Q4_K_M`** — ChatML `<think>` BST (`Q8_0`, adaptive) | `81.17` | **`69.05`** *(v0.9.1: `50.22`)* | `15.6%` (bypass) | **`+37.5%` vs `v0.9.1`** |
| **`F16`** — `"The capital of France is"` (`Q8_0`, `K=8` / `K=4`) | `26.32` | **`77.40`** / **`67.41`** | **`55.3%`** / **`78.9%`** | **`2.94×`** / **`2.56×`** |
| **`F16`** — `"AI 1950s"` (`Q8_0`, `K=4` / `K=8`) | `26.28` | **`50.19`** / **`49.72`** | **`52.1%`** / `29.9%` | **`1.91×`** / `1.89×` |
| **`F16`** — `"def fibonacci(n):"` (`Q8_0`, `K=4`) | `26.39` | **`34.82`** | `26.3%` / `K=4` | **`1.32×`** |

> **Điểm nghẽn tiếp theo cho `v0.9.3`:** Nháp GPU giờ chỉ còn `~1.63 ms/từ`, nhưng mỗi vòng **verify `B = 2..16` trên `Q4_K_M`** đang mất **`~25 ms`** (gấp `2.1×` decode `1` token `12 ms`) vì `matmul_q4_k_coopmat` dùng tile cố định **`64×64`** phải đệm `0` tới `85–95%` khi `B = 2..9`. Bổ sung kernel **small-batch `dp4a` verify (`B = 2..8`)** sẽ kéo vòng verify về `~13–15 ms`, mở đường đưa `Q4_K_M` lên **`150–185+ tok/s`**.

- **Cổng chất lượng:** `fmt --check` PASS, **5/5 `clippy --all-targets -- -D warnings`** PASS (`default`, `gpu-vulkan`, `gpu-wgpu`, `gpu-wgpu,gpu-vulkan`, `aarch64-unknown-linux-gnu`), `eagle3 5/5` (thêm `eagle3_adaptive_auto_bypass_stays_lossless`), `vk_parity 14/14` (thêm `test_vk_verify_batch_argmax_matches_full_logits` trên selftest & `MiniMind-3 Q4_K_M`, `test_vk_eagle3_gpu_draft_matches_cpu_and_lossless` xác minh `Q8_0` GPU vs CPU `cos > 0.999` + `Argmax` khớp 100% + end-to-end greedy tie-safe), `speculative 9/9`, `parity_bridge 3/3`, `grammar 5/5`, `server_api 1/1`, **`PROC_MACRO_DEFAULT=0`**, **`PROC_MACRO_VULKAN=0`**, **`SPV_DIFF=0`**.

---

### `v0.9.3` — Small-Batch `dp4a` Verify (`mmq_small_*_dp4a`, `B = 2..=9`)
- **Công nghệ / kỹ thuật áp dụng:**
  - **4 compute shader mới cho lô nhỏ (`2 <= batch <= 9`, `52 → 56` shader GLSL→SPIR-V, `0` sửa `.spv` cũ):**
    - `mmq_small_q4_k_dp4a.comp` (`Q4_K`, `9 uvec4 / 256`)
    - `mmq_small_q6_k_dp4a.comp` (`Q6_K`, `105 uvec4 / 8 blocks`)
    - `mmq_small_q4_0_dp4a.comp` (`Q4_0`, `9 uvec4 / 256`)
    - `mmq_small_q8_0_dp4a.comp` (`Q8_0`, `17 uvec4 / 256`)
  - **Thiết kế chống VGPR spill & tối ưu băng thông:** Wave32 `2`-row/subgroup × `4` subgroups (`8` rows/WG, `B_TILE = 9`, `0` shared memory), dùng **18 thanh ghi vô hướng phẳng (`a0..a8`, `b0..b8`)** thay cho mảng động, nạp & giải nén trọng số `(row0, row1)` **1 lần duy nhất** tái sử dụng cho cả `b_cnt` token, hỗ trợ `accum_y` (`MUL_MAT_ADD`), gọi `subgroupAdd` đầy đủ toàn wave (biên dịch bằng `glslc.exe --target-env=vulkan1.3 -O` & xác thực `spirv-val.exe --target-env vulkan1.3`).
  - **Tích hợp toàn tuyến `2 <= batch <= 9` trong [`gpu_vk/pipelines.rs`](../src/gpu_vk/pipelines.rs) & [`gpu_vk/session.rs`](../src/gpu_vk/session.rs):** nối `mmq_small_pipeline` vào `QKV`, `attn_out` (`fa_fused_q8` vẫn chỉ bật khi `is_decode`, `quantize_q8_1` nhân đủ `batch * qw / 32`), `gate_up`, `swiglu_q8_1`, `ffn_down` (`MUL_MAT_ADD`) và `lm_head` (`rmsnorm_q8_1` skip `f32`). Không đụng nhánh `batch == 1` hay `batch >= 10` (`coopmat`/`coopmat_128`).
- **Khắc phục vấn đề gì:** Loại bỏ hoàn toàn lãng phí đệm `0` tới `85–95%` của `matmul_*_coopmat` tile `64×64` trong pha kiểm chứng Speculative / prefill ngắn (`B = 2..9`): kéo thời gian verify `B=5` từ **`~25 ms` → `~15.5 ms`**, prefill ngắn `5` token giảm **`47.9 → 18.2 ms` (`2.63×`)**, giúp cả `--draft-ngram` lẫn `--eagle3` tăng tốc mạnh trên **`Qwen3-0.6B Q4_K_M`**.
- **Kết quả đo thực tế (`AMD Radeon 780M`, `Qwen3-0.6B Q4_K_M`, Vulkan Full-GPU `kv=q8`, `128 tok`, `temp=0`, `repeat-penalty=1.0`, so với `llama.cpp b13141` `79.79–80.76 tok/s`):**

| Kịch bản đo | Baseline (`tok/s`) | Trước (`v0.9.0`/`v0.9.2`) | **`v0.9.3` (`tok/s`)** | Accept / K | So với baseline / `llama.cpp` |
|---|---:|---:|---:|---:|---:|
| **`bench` `512/128` baseline** *(không hồi quy)* | `79.1` (`pp 2448.9`) | `79.4` | **`79.1`** (`pp 2448.9`) | — | ~`llama.cpp` (`pp` vượt) |
| **`bench` `--draft-ngram 3 -k 8 --draft-adaptive`** | `79.1` | `220.7` *(`v0.9.0`)* | **`320.7`** (`+45.3%`) | **`96%` / `K=8`** | **`4.05×`** / **`4.02×`** |
| **W1 Verbatim Repeat (`--draft-ngram 3 -k 8 --draft-adaptive`)** | `85.24` | `247.03` *(`v0.9.0`)* | **`266.05`** (`0.48s`) | **`100%` / `K=8`** | **`3.12×`** / **`3.29×`** |
| **EAGLE-3 GPU** — `"The capital of France is"` (`Q8_0`, `K=4`) | `85.56` | `98.76` *(`v0.9.2`)* | **`131.10`** (`0.98s`) | **`48.6%` / `K=4`** | **`1.53×`** / **`+62.3%`** |
| **EAGLE-3 GPU** — `"The capital of France is"` (`Q8_0`, `K=8`) | `85.56` | `94.05` | **`95.50`** | `25.1%` / `K=8` | `1.12×` |
| **EAGLE-3 GPU** — `"AI 1950s"` (`Q8_0`, `K=4`) | `85.96` | `70.59` *(`v0.9.2`)* | **`120.37`** (`+70.5%`) | **`45.1%` / `K=4`** | **`1.40×`** / **`+49.0%`** |
| **EAGLE-3 GPU** — `"def fibonacci(n):"` (`Q8_0`, `K=4`) | `84.58` | `57.43` *(`v0.9.2`)* | **`87.92`** (`+53.1%`) | `23.7%` / `K=4` | **`1.04×`** *(vượt baseline dù `23.7%`!)* |
| **EAGLE-3 GPU** — ChatML `<think>` BST (`Q8_0`, adaptive) | `85.36` | `69.05` *(`v0.9.2`)* | **`78.03`** (`+55.4%` vs `v0.9.1`) | `15.6%` *(bypass)* | giữ sát baseline |

- **Ghi chú số học:** `FRANCE_EXACT_MATCH=False` sau câu đầu `"Paris, and the capital of the United States is Washington, and the capital of the United Kingdom is London."` do 1 tie nhỏ (`"So, the"` vs `"The"`) giữa `flash_attn_prefill` và `flash_attn_decode` trên `kv=q8`.
- **Cổng chất lượng:** `fmt --check` PASS, **5/5 `clippy --all-targets -- -D warnings`** PASS (`default`, `gpu-vulkan`, `gpu-wgpu`, `gpu-wgpu,gpu-vulkan`, `aarch64-unknown-linux-gnu`), `vk_parity 15/15` (thêm `test_vk_mmq_small_dp4a_matches_cpu` kiểm đủ 4 kiểu `Q4_K`/`Q6_K`/`Q4_0`/`Q8_0`, `out_dim=135`, `batch = 2, 5, 9, 12`, `accum_y = false/true`, `cos > 0.999` & `max_err < 0.15`), `eagle3 5/5`, `speculative 9/9`, `parity_bridge 3/3`, `grammar 5/5`, `server_api 1/1`, **`PROC_MACRO_DEFAULT=0`**, **`PROC_MACRO_VULKAN=0`**, chỉ thêm đúng **4 file `.spv` mới** (0 file `.spv` cũ bị sửa).

---

### `v0.10.0` — Backend NVIDIA CUDA `sm_75+` gốc (`gpu-cuda`, `cuBLASLt` & CUDA Graphs)
- **Công nghệ / kỹ thuật áp dụng (học từ [`jepa-rs`](https://github.com/acmeai-vn/jepa-rs)):**
  - Feature **`gpu-cuda = []`** trong `Cargo.toml` (**0 crate mới, 0 proc-macro**).
  - [`src/cuda_build_spec.rs`](../src/cuda_build_spec.rs) + [`build.rs`](../build.rs): biên dịch `.fatbin` + PTX đa kiến trúc (`sm_75` Turing tới `sm_120` Blackwell), điều khiển qua `ACME_CUDA_ARCHS` và `ACME_CUDA_CHECK_ONLY=1` cho CI không có GPU.
  - FFI `extern "C"` trực tiếp (chuẩn Rust 2021) tới `libcuda` và `libcublasLt` cô lập trong [`src/gpu_cuda/`](../src/gpu_cuda/) (`ffi.rs`, `device.rs`, `kv_cache.rs`, `eagle.rs`, `session.rs`), kèm RAII `CudaGraphExec`.
  - **6 module kernel `.cu` / `54` kernel** ([`cuda/`](../cuda/)):
    - `mmq_dp4a.cu`: decode `B=1` & small-batch verify `B=2..9` dùng `__dp4a()` cho cả 8 kiểu tensor.
    - `prefill_gemm.cu`: **fused `nvcuda::wmma` (`16×16×16` FP16×FP16→FP32) Tensor Core MMQ prefill** (`BM=64, BN=64, BK=32`, 0 ghi VRAM trung gian, mặc định; `ACME_CUDA_PREFILL_MODE=cublas` giữ fallback `cuBLASLt` để đối chiếu).
    - `flash_attn.cu`: **Split-K Flash-Decoding** (`FA_MAX_SPLITS=8`, `ACME_CUDA_SPLITK=0|1`, đọc `pos_dev` hỗ trợ CUDA Graphs mọi độ dài ngữ cảnh) + fallback 1 warp & causal prefill.
    - `kvbits_cuda.cu`: **`KVBits` (`MMKV` v1)** trên CUDA — `acme_kvbits_encode`, Split-K `dp4a` `acme_kvbits_attn_decode_part`, `acme_kvbits_attn_decode_reduce` (xuất thẳng `Q8_1`), và causal GQA `acme_kvbits_attn_prefill` (chế độ `strict`, đồng bộ `f16x2` ↔ `u16` 2 chiều).
    - `ops.cu` & `eagle_cuda.cu`: embed, RMSNorm/`Q8_1`, QK-norm/RoPE/KV append, KV shift, SwiGLU, XGrammar masked Top-K, BatchArgmax, tap copy và `CudaEagleDraft` 1 tầng.
  - **`CUDA Graphs` (`cuGraphLaunch`)** bật mặc định cho decode `B=1` (`ACME_CUDA_GRAPHS=0` để tắt), chỉ cập nhật `[token_id, pos]` (8 byte) trước mỗi lượt launch.
  - Ưu tiên backend tự động: **`cuda` → `vulkan` → `wgpu` → `cpu`** (`--gpu-backend auto|cuda|vulkan|wgpu`).
  - Bổ sung **notebook Colab 1-click** [`notebooks/acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb), [`scripts/build_cuda.sh`](../scripts/build_cuda.sh) và [`tests/cuda_parity.rs`](../tests/cuda_parity.rs) (`MM_REQUIRE_CUDA=1`, kèm test `KVBits`).
- **Kết quả đo thật trên Colab NVIDIA GPU (`Qwen3-0.6B Q4_K_M`, `ac96d85`, `5/5` `cuda_parity` PASS trong `1.56s`, `1-cos = 2.65e-8`):**

| Cấu hình (`Qwen3-0.6B Q4_K_M`) | Prefill (`tok/s`) | Decode (`tok/s`) | So sánh / Ghi chú |
|---|---:|---:|---|
| `MMQ + Split-K + Graphs` (`kv=q8`, `pp512/tg128`) | `721.0` | `50.8` | `3.26×` decode vs `No-SplitK` |
| `cuBLASLt + Split-K + Graphs` (`kv=q8`, `pp512/tg128`) | `422.5` | `50.3` | — |
| `MMQ + No-SplitK` (`kv=q8`, `pp512/tg128`) | `824.0` | `15.6` | Không Split-K |
| `MMQ + No-Graphs` (`kv=q8`, `pp512/tg128`) | `820.0` | `50.2` | — |
| `MMQ + Split-K + Graphs` (`kv=f16`, `pp512/tg128`) | `1,271.6` | `63.3` | — |
| `MMQ + Split-K + Graphs` (`kv=q8`, `pp2048/tg128`) | `340.4` | `27.0` | — |
| `--draft-ngram 3` (`K=4`, `100%` accept, `kv=q8`) | `800.2` | `44.9` | — |
| **`KVBits r=64`** (`ctx=2304`, `4.4 MB` KV, `56.9×`) | **`893.0`** | **`58.3`** | `2.6×` / `2.16×` vs `kv=q8` `pp2048` |
| *`llama.cpp` CUDA (`kv=q8_0` / `f16` `pp512`, `q8_0` `pp2048`)* | `8,990.3` / `10,456.7` / `8,000.1` | `247.8` / `272.1` / `261.6` | Tham chiếu cùng phiên |
- **Lưu ý kiểm chứng:** Máy phát triển cục bộ dùng GPU AMD (không có `nvcc`/`nvidia-smi`), nên đã xác minh bằng `ACME_CUDA_CHECK_ONLY=1` trên **7 target `clippy`**, `PROC_MACRO_CUDA=0`, kiểm đếm tĩnh **54/54 ký hiệu kernel**, kiểm tra JSON/flag notebook, unit test và toàn bộ test hồi quy Vulkan. Mở notebook Colab (T4/L4/A100) hoặc chạy `./scripts/build_cuda.sh` trên máy NVIDIA GPU để biên dịch `.fatbin` và đo benchmark phần cứng thật.
- **Giới hạn đã biết ở `v0.10.0`:** `KVBits` trên CUDA hiện chỉ hỗ trợ `--kv-mode strict` (chưa hỗ trợ `shift`); `profile-kernels` báo lỗi rõ ràng nếu truyền `--gpu-backend cuda`.

---

### `v0.10.1` — Gói 4 tối ưu hiệu năng CUDA (`32/32` lane `dp4a`, Split-K & FA prefill tiled GQA, WMMA `BK=64`, `lm_head` token cuối)
- **Số đo thật đầu tiên trên Colab NVIDIA (`v0.10.0`, `Qwen3-0.6B Q4_K_M`):** Split-K tăng decode `kv=q8` `3.26×` (`15.6 → 50.8 tok/s`), WMMA MMQ vượt `cuBLASLt` `1.7×` (`721.0 vs 422.5 tok/s`), và **`KVBits r=64` (`4.4 MB` KV, nén `56.9×`)** đạt **`893.0 / 58.3 tok/s`** ở `pp2048` (`2.6× / 2.16×` nhanh hơn `kv=q8` `340.4 / 27.0 tok/s`). Toàn bộ `5/5` test phần cứng `cuda_parity` PASS.
- **4 nút thắt đã xử lý:**
  1. **`mmq_dp4a.cu`:** Viết lại decode & `mmq_small` cho `Q4_K`/`Q6_K` dùng đủ **`32/32` lane/super-block** với load `uint32_t` coalesced (xóa nghẽn `4/32` lane); thêm `__funnelshift_r` căn lề cho `Q4_0`/`Q8_0`/`Q5_0`/`IQ4_NL` và `half2` cho `F16`.
  2. **`flash_attn.cu`:** Nâng cấp Split-K decode lên **`4` warp/block + GQA-grouped** dùng `int32` + `__dp4a` trực tiếp cho `Q8_G` (`head_dim=128`, lượng tử `q` 8-lane, không chia `scales[]`) và `uint2` cho `F16`; nâng cấp prefill lên **FlashAttention-2 tiled GQA** (`sK/sV[32][128]` = `16 KB` LDS, 8 token × 2 head GQA tái sử dụng tới `16×`).
  3. **`lm_head` chỉ tính token cuối & cache `cuBLASLt`:** Prefill chỉ chạy `lm_head` (`151.936 × 1.024`) cho đúng token cuối (`LmHeadMode::LastToken`) thay vì cả `512` token (cắt `99.8%` việc thừa); `CudaCublasLt` cache `desc`, `pref` và thuật toán heuristic theo kích thước ma trận.
  4. **`prefill_gemm.cu`:** Nâng cấp WMMA MMQ lên **`BK=64` (`22.5 KB` LDS)** với load `float4` cho `sA`, giải nén cặp `Q4_K`/`Q6_K` đọc `1` lần ra `64` cột `sB`, copy thẳng `F16`, và tối ưu `acme_dequant_f16_{q4_k,q6_k}` cho nhánh đối chiếu `cuBLASLt`.
- **Kết quả đo thật trên Colab NVIDIA GPU (`Qwen3-0.6B Q4_K_M`, `d2d1ce1`, `5/5` `cuda_parity` PASS trong `1.65s`, `1-cos = 3.38e-10`):**

| Cấu hình (`Qwen3-0.6B Q4_K_M`) | Prefill (`tok/s`) | Decode (`tok/s`) | So sánh / Ghi chú |
|---|---:|---:|---|
| **`MMQ + Split-K + Graphs` (`kv=f16`, `pp512/tg128`)** | **`3,166.5`** | **`227.7`** | **`+3.60×`** decode vs `v0.10.0` (`63.3`) |
| `MMQ + No-Graphs` (`kv=q8`, `pp512/tg128`, warm) | `3,149.7` | `225.1` | — |
| `MMQ + No-SplitK` (`kv=q8`, `pp512/tg128`, warm) | `3,171.2` | `18.0` | Không Split-K |
| `MMQ + Split-K + Graphs` (`kv=q8`, `pp2048/tg128`) | `2,058.8` | `171.8` | **`+6.05×` / `+6.36×`** vs `v0.10.0` |
| `--draft-ngram 3` (`K=4`, `96%` accept, `kv=q8`) | `3,130.7` | **`244.4`** | **`+5.44×`** vs `v0.10.0` |
| *`llama.cpp` CUDA (`kv=q8_0` / `f16` `pp512`, `q8_0` `pp2048`)* | `9,762.3` / `10,793.5` / `8,946.6` | `281.4` / `286.6` / `281.4` | Tham chiếu cùng phiên |

---

### `v0.10.2` — Gói tối ưu CUDA v2 (Gộp kernel decode, `2` dòng/warp `dp4a`, `Auto` pre-warmed `cuBLASLt`, verify lô nhỏ & greedy `batch_argmax`)
- **Các thay đổi đã triển khai:**
  1. **Gộp kernel decode & nâng `FA_MAX_SPLITS = 16`:** Gộp cộng residual của `attn_out` thẳng vào `x_buf` (`accum_y = true`, bỏ `28` lệnh `acme_add_inplace` và xóa `proj_buf`); gộp lượng tử hóa `Q8_1` vào cuối `acme_flash_attn_decode_splitk_reduce` (8 tham số, bỏ `28` lệnh `acme_quantize_q8_1`/token); nâng `ACME_FA_MAX_SPLITS`, `ACME_KVBITS_MAX_SPLITS` và `FA_MAX_SPLITS` từ `8` → `16` (`128` block ở `pp2048`).
  2. **`2` dòng/warp cho `Q4_K`/`Q6_K` GEMV:** Nâng cấp `acme_matvec_q4_k_dp4a` và `acme_matvec_q6_k_dp4a` tính `2` dòng/warp (`8` dòng/block) tái sử dụng thanh ghi `x_q8` đọc 1 lần; thêm helper `CudaModules::matvec_rows_per_block(ty)` dùng chung cho `session.rs` và `eagle.rs`.
  3. **`cuBLASLt` pre-warm & chế độ mặc định `CudaPrefillMode::Auto`:** `Auto` tự định tuyến `batch >= 64` sang **`cuBLASLt` Tensor Core đã warm sẵn** và `10 <= batch < 64` sang WMMA MMQ (vẫn giữ biến môi trường `mmq`/`cublas`); pre-warm cache heuristic & cubin cho các shape của layer 0 ngay lúc load (trước `baseline_allocs`); vector hóa `acme_dequant_f16_{q4_k,q6_k}` ghi `uint2` (`4×FP16`).
  4. **Verify lô nhỏ (`2 <= batch <= 9`) & greedy GPU `batch_argmax`:** Thay thế `acme_flash_attn_prefill` (chỉ `8` block ở `B=5`) bằng vòng lặp Split-K-16 theo token cho `batch <= 9`; thêm `Session::supports_gpu_batch_argmax()` và nối nhánh GPU `batch_argmax` (`20 B` DtoH thay vì `3,04 MB` logits) vào `PromptLookupRunner` và `SpeculativeRunner` khi greedy không kèm grammar.
  5. **Warm-up GPU công bằng khi đo `bench`:** Chạy nháp `16` token prefill + `2` bước decode trước khi bấm giờ trong `bench.rs` và benchmark `--draft-ngram` trong `main.rs` (khớp phương pháp `llama-bench`), đồng thời cập nhật Cell 7 trong [`notebooks/acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb) để đo `Auto`, `MMQ`, `cuBLASLt`, `No-Graphs`, `kv=f16`, `pp2048` và `--draft-ngram 3`.
- **Kết quả đo thật trên Colab NVIDIA GPU (`Qwen3-0.6B Q4_K_M`, `7cb0712`, `5/5` `cuda_parity` PASS trong `1.51s`, `1-cos = 3.38e-10`):**

| Cấu hình (`Qwen3-0.6B Q4_K_M`) | Prefill (`tok/s`) | Decode (`tok/s`) | So sánh / Ghi chú |
|---|---:|---:|---|
| **`Auto + Split-K-16 + Graphs` (`kv=f16`, `pp512/tg128`)** | **`8,841.6`** | `222.5` | **`+2.79×`** prefill vs `v0.10.1` |
| `Auto + No-Graphs` (`kv=q8`, `pp512/tg128`, warm) | `8,805.9` | `219.7` | **`+2.78×`** prefill vs `v0.10.1` |
| `cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `8,648.6` | `220.6` | — |
| `Auto + Split-K-16 + Graphs` (`kv=q8`, `pp2048/tg128`) | `3,370.9` | `186.1` | `+64%` / `+8.3%` vs `v0.10.1` |
| **`--draft-ngram 3` (`K=4`, `100%` accept, `kv=q8`)** | `8,623.4` | **`396.7`** | **`+40.5%` vượt `llama.cpp` (`282.4`)** |
| **`KVBits r=64`** (`ctx=2304`, `4.4 MB` KV, `56.9×`) | `1,607.3` | `121.1` | `+80%` prefill / `2.08×` decode vs `v0.10.0` |
| *`llama.cpp` CUDA (`kv=q8_0` / `f16` `pp512`, `q8_0` `pp2048`)* | `10,164.9` / `11,312.5` / `8,959.1` | `282.4` / `289.3` / `279.4` | Tham chiếu cùng phiên |

---

### `v0.10.3` — WMMA Tensor Core FlashAttention-2 Prefill, SWAR `Q6_K`/`Q4_K`, Gộp Multi-GEMV & `reuse_x_f16`
- **Các thay đổi đã triển khai:**
  1. **WMMA Tensor Core FlashAttention-2 prefill (`cuda/flash_attn.cu`):** Thêm `flash_attn_prefill_wmma` (`16×16×16` FP16×FP16→FP32, `BR=32, BC=32`, `20.5 KB` SMEM, 2 GQA head/lượt, causal online softmax an toàn NaN, ghi `float4`) cho `head_dim == 64 || 128`, giữ nguyên 16 tham số ABI và nhánh dự phòng cho các kích thước khác.
  2. **Adaptive Split-K & K/V `__ldg` prefetch (`cuda/flash_attn.cu`):** Bỏ qua các split rảnh (`min_per_split = 64`) và phát lệnh nạp K+V `__ldg()` đồng thời trước `acme_warp_sum` trên cả hai nhánh nhanh `Q8_G` và `F16`.
  3. **Khôi phục occupancy `1` dòng/warp với `s_x` + SWAR `Q6_K`/`Q4_K` + gộp multi-GEMV (`cuda/common.cuh`, `cuda/mmq_dp4a.cu`):** Khôi phục `4` dòng/block cho `acme_matvec_*` kèm cache shared-memory `s_x[1280]`; thêm `acme_q4k_scale_min_words` đọc word 32-bit `__ldg()`; chuyển `Q6_K` sang SWAR unsigned 6-bit `__dp4a` kèm bù `32 * bsum` và đọc scale căn lề 32-bit; thêm kernel gộp `acme_matvec_q4_k_multi_dp4a` (`Q+K+V` hoặc `Gate+Up` trong 1 launch, tổng **55** kernel).
  4. **Vector hóa `ops.cu` & `reuse_x_f16` (`cuda/ops.cu`, `src/gpu_cuda/session.rs`):** Chuyển RoPE sang `expf`/`sincosf`, vector hóa ghi KV `head_dim=128` (`uint2` `F16`, `int32` + sub-warp 8-lane `Q8_G`), vector hóa `acme_f32_to_f16` (`float4 → uint2`), bỏ qua convert `f32→f16` thừa ở `attn_k`, `attn_v` và `ffn_up`.
  5. **Warm-up P0 clock, test parity `hd=128 Q4_K_M` & Cell 7:** Kéo dài warm-up (`w_len <= 256` + `16` bước decode), thêm `test_cuda_hd128_q4km_wmma_fa2_and_swar_parity` kiểm chứng cả `Auto` `cuBLASLt` (`pp=68`), `WMMA MMQ` (`pp=20`) và SWAR `Q6_K`/`Q4_K` decode, và thêm cấu hình `--draft-tokens 8 --draft-adaptive` vào Cell 7.
- **Kết quả đo thật trên Colab NVIDIA GPU (`Qwen3-0.6B Q4_K_M`, `2e1b207`, thắng `llama.cpp` 4/6 hạng mục):**

| Cấu hình (`Qwen3-0.6B Q4_K_M`) | Prefill (`tok/s`) | Decode (`tok/s`) | So sánh / Ghi chú |
|---|---:|---:|---|
| **`Auto + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`)** | **`10,199.0`** | **`235.5`** | Vượt `llama.cpp` (`+10.0%` pp / `+4.2%` tg) |
| **`cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`)** | **`11,737.5`** | `234.4` | **`+26.6%` prefill vs `llama.cpp`** |
| **`Auto + Split-K-16 + Graphs` (`kv=f16`, `pp512/tg128`)** | **`12,138.5`** | **`235.7`** | **`+24.7%` prefill vs `llama.cpp` (`9,735.9`)** |
| `Auto + No-Graphs` (`kv=q8`, `pp512/tg128`) | `11,434.9` | `235.2` | — |
| `MMQ + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `3,344.9` | `234.8` | — |
| `Auto + Split-K-16 + Graphs` (`kv=q8`, `pp2048/tg128`) | `6,376.0` | `203.7` | `+89.1%` prefill vs `v0.10.2` (`3,370.9`) |
| `--draft-ngram 3` (`K=4`, `98%` accept, `kv=q8`) | `11,356.1` | `391.8` | — |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** (`K=8`, `90%`) | `11,380.4` | **`438.9`** | **`1.94×` `llama.cpp` (`226.1`)** |
| `KVBits r=64` (`ctx=2304`, `4.4 MB` KV, `56.9×`) | `1,655.2` | `123.2` | — |
| *`llama.cpp` CUDA (`kv=q8_0` / `f16` `pp512`, `q8_0` `pp2048`)* | `9,268.7` / `9,735.9` / `8,880.7` | `226.1` / — / `280.7` | Tham chiếu cùng phiên |

- *Lưu ý Cell 4 `[D]`:* `5/6` PASS; test mới `test_cuda_hd128_q4km_wmma_fa2_and_swar_parity` fail ở `decode_step_1` (`L0.post_ffn max_abs=0.785 > 0.5`, trong khi `logits` vẫn PASS `max_abs=0.215`, `top1=124`) do trọng số giả lập 1D rank-2 + `kv_type` lệch `F32` vs `F16` và rút gọn góc RoPE dưới `--use_fast_math` — đã khắc phục ở `v0.10.4`.

---

### `v0.10.4` — Register-Resident WMMA FA2, Unroll-4 `Q4_K`/`Q6_K`, Mixed `QKV`, IEEE RoPE & 1-Pass `pp2048`
- **Các thay đổi đã triển khai:**
  1. **IEEE-exact RoPE & 4-warp `acme_qk_norm_rope_kv_append` (`cuda/ops.cu`):** Thêm `acme_rope_sincos` dùng `double` + rút gọn góc `rint` modulo $2\pi$ tránh trôi góc dưới `--use_fast_math` (khớp CPU `f64` RoPE tới ngữ cảnh `40.960`); nâng cấp `acme_qk_norm_rope_kv_append` chạy 4 warp/block với shared-memory `s_h[4][256]`, bỏ ghi ngược `k_buf` thừa cho `F32`/`F16`/`Q8` (tiết kiệm `235 MB` ghi DRAM ở `pp2048` và loại hazard toàn cục giữa lane).
  2. **Zero-barrier `__ldg` + `uint4`/Unroll-4 `Q4_K` + Paired-Quadrant SWAR Unroll-4 `Q6_K` + mixed `QKV` (`cuda/mmq_dp4a.cu`):** Bỏ `s_x`/`__syncthreads()` ở mọi `acme_matvec_*` với `__launch_bounds__(128, 8)` và `__ldg`; đọc header `uint4` (128-bit) cho `Q4_K` (kể cả `mmq_small_q4_k`) và unroll 4× super-block (`4×` MLP cho `nb = 4/8/12`); viết lại `Q6_K` paired-quadrant SWAR chỉ dùng `uint32_t` căn 4 byte + unroll 4×; mở rộng `acme_matvec_q4_k_multi_dp4a` lên **12 tham số** (`ty2`) để gộp cả `Q(Q4_K)+K(Q4_K)+V(Q6_K)`.
  3. **Register-resident WMMA FA2 & 2×-unrolled Split-K (`cuda/flash_attn.cu`):** Giữ `accO[8]` nằm nguyên trong thanh ghi `wmma::accumulator` xuyên suốt `k0`, chỉ đưa qua `sTile` khi `__all_sync` phát hiện thực sự có rescale `alpha` (cắt ~90% lượt ghi/đọc SMEM), và ghi output trong `if (warp_active)` an toàn khi `batch % 16 != 0`; unroll 2× prefetch K/V cho `Fast Path A (Q8_G)` & `Fast Path B (F16)` trong `splitk_part`; nâng `splitk_reduce` lên 4 warp/block.
  4. **1-pass `pp2048` prefill & giữ VRAM gọn (`src/gpu_cuda/session.rs`, `src/gpu_backend.rs`, `src/model/forward.rs`):** Tự scale `eff_prefill_batch` lên tới `2048` cho CUDA (qua `BackendSession::effective_prefill_chunk`, giữ nguyên giới hạn `512` của `Vulkan`/`wgpu` TDR), giới hạn `logits_rows = MAX_VERIFY_BATCH (16)` để tiết kiệm ~300 MB VRAM, pre-warm `cuBLASLt` cả `512` lẫn `batch_cap`, và dùng `LastToken` cho `run_forward_*` khi `batch > 16`.
  5. **Sửa `test_cuda_hd128_q4km_wmma_fa2_and_swar_parity` (`tests/cuda_parity.rs`):** Đổi trọng số 1D rank-2 sang ma trận full-rank trộn số nguyên tố 2D `mat_fn(cols, seed)`, so cùng `kv_type`, sửa `cos_tol: 1e-2` (`1 - cos <= 0.01`), `abs_tol: 0.5` và bổ sung assertion `top5_overlap >= 4`, `kl_div < 1e-2`.
- **Kết quả đo thật trên Colab NVIDIA GPU (`Qwen3-0.6B Q4_K_M`, `76d72a0`, `6/6` `cuda_parity` PASS trong `2.45s`, `1-cos = 3.38e-10`):**

| Cấu hình (`Qwen3-0.6B Q4_K_M`) | Prefill (`tok/s`) | Decode (`tok/s`) | So sánh / Ghi chú |
|---|---:|---:|---|
| **`Auto + Split-K-16 + Graphs` (`kv=f16`, `pp512/tg128`)** | **`9,220.7`** | **`260.7`** | **`+10.6%` decode vs `v0.10.3` (`235.7`)** |
| `Auto + No-Graphs` (`kv=q8`, `pp512/tg128`) | `8,944.2` | `258.5` | — |
| `cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `8,942.7` | **`259.1`** | **`+10.5%` decode vs `v0.10.3` (`234.4`)** |
| `Auto + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `7,734.3` | `254.6` | — |
| `MMQ + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `2,948.6` | `237.9` | — |
| **`Auto 1-Pass pp2048 + Reg-WMMA FA2` (`kv=q8`, `pp2048`)** | **`6,658.8`** | **`227.8`** | **`+4.4%` pp / `+11.8%` tg vs `v0.10.3`** |
| `--draft-ngram 3` (`K=4`, `100%` accept, `kv=q8`) | `8,803.4` | `409.3` | — |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** (`K=8`, `94.1%`) | `8,803.0` | **`463.7`** | **`+62.5%` vượt `llama.cpp` (`285.4`)** |
| **`KVBits r=64`** (`ctx=2304`, `4.4 MB` KV, `56.9×`) | **`1,691.6`** | **`129.3`** | — |
| *`llama.cpp` CUDA (`kv=q8_0` / `f16` `pp512`, `q8_0` `pp2048`)* | `10,274.7` / `10,942.8` / `9,085.1` | `285.4` / `287.9` / `284.7` | `llama-bench` đo `tg` ở `-d 0` |

- *Chẩn đoán cho `v0.10.5`:* `double log()/exp()` trong `acme_rope_sincos` làm chậm prefill trên Tesla T4 (`1:32` FP64 rate, ~`13 ms` ở `pp512`, ~`53 ms` ở `pp2048`); precompute bảng `512 B` `rope_inv_freq` + gộp `rmsnorm_f16`/`swiglu_f16` và `Q6_K` 4-row/warp dự kiến kéo cả prefill lẫn decode vượt mốc `v0.10.3`/`llama.cpp`.

---

### `v0.10.5` — Precomputed `f64` RoPE Table, Fused FP16 Prefill, Register-Pinned `Q6_K r4` & Vectorized Micro-Ops
- **Các thay đổi đã triển khai (`6` module `.cu`, `58` kernel CUDA):**
  1. **Bảng `f64` `rope_inv_freq` tính sẵn trên GPU (`cuda/ops.cu`, `src/gpu_cuda/session.rs`, `src/gpu_cuda/eagle.rs`):** Nâng cấp `acme_qk_norm_rope_kv_append` từ `25` → **`26` tham số** (giữ nguyên `acme_kv_shift_rope` ở `17` tham số với fallback `nullptr`), loại bỏ hàng chục triệu lệnh `double log()/exp()` trên Tesla T4 (`1:32` FP64 rate) trong khi giữ nguyên độ chính xác IEEE `f64` RoPE.
  2. **Zero-waste fused FP16 prefill (`cuda/ops.cu`, `src/gpu_cuda/session.rs`):** Thêm `acme_rmsnorm_f16` (`6` tham số, `float4` + `uint2` `4×FP16` store) và `acme_swiglu_f16` (`4` tham số, `float4` + `uint2`), đồng thời vector hóa `acme_rmsnorm_f32` (`float4` + `__ldg`). Trong `launch_layer`, nhánh `cuBLASLt` prefill (`will_use_cublas`) gọi thẳng `rmsnorm_f16` / `swiglu_f16` kèm `reuse_x_f16 = true` (bỏ hẳn vòng tròn `rmsnorm_q8_1` + `f32_to_f16` thừa); nhánh `WMMA MMQ` (`batch >= 10`) gọi `rmsnorm_f32` thay vì `rmsnorm_q8_1`.
  3. **Register-pinned 4-row/warp `acme_matvec_q6_k_r4_dp4a` (`cuda/mmq_dp4a.cu`, `src/gpu_cuda/device.rs`, `src/gpu_cuda/session.rs`):** `6` tham số, `__launch_bounds__(128, 8)`, 4 dòng/warp (`16` dòng/block), chỉ đọc `uint32_t*` căn lề 4 byte (an toàn với khối `Q6_K` `212 B`), ghim sẵn `x_q8` vào thanh ghi cho `in_dim == 1024` và dispatch khi `batch == 1 && Q6_K && in_dim == 1024 && out_dim >= 8192` (tối ưu `lm_head` `128.8 MB`).
  4. **Vi tối ưu vector hóa (`cuda/flash_attn.cu`, `cuda/ops.cu`):** Ghi `sKV` K/V trong `flash_attn_prefill_wmma` (`fast_q8_128`) bằng 1 lệnh `uint2` (`acme_pack_f16x2`) thay vì 4 scalar; vector hóa `sum_sq` của `acme_rmsnorm_q8_1` (`float4` + `__ldg`) và đường `top_k <= 1` không mask của `acme_argmax_topk_pass1` (`float4` + `__ldg`, giữ nguyên tie-break `idx < best_i`).
  5. **Notebook Colab so sánh công bằng độ sâu KV ([`acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb)):** Cập nhật banner Cell 4 `[A]` sang `v0.10.5`, sửa định dạng `run_llama` khi `pp is None`, và bổ sung 2 dòng `llama-bench` tại đúng độ sâu KV (`-p 0 -n 128 -d 512` và `-p 0 -n 128 -d 2048`).
- **Kết quả đo thật trên Google Colab NVIDIA Tesla T4 (`Qwen3-0.6B Q4_K_M`, `0c41bd0`, `6/6` `cuda_parity` PASS trong `2.27s`, `1-cos = 3.38e-10` ở `kv=f16` / `1.47e-8` ở `kv=q8`):**

| Cấu hình (`Qwen3-0.6B Q4_K_M`) | Prefill (`tok/s`) | Decode (`tok/s`) | So sánh / Ghi chú |
|---|---:|---:|---|
| **`Auto + Split-K-16 + Graphs` (`kv=f16`, `pp512/tg128`)** | **`12,613.8`** | **`264.3`** | **`+17.3%` prefill vs `llama.cpp` (`10,751.3`)**, **`+36.8%` vs `v0.10.4`** |
| **`Auto + No-Graphs` (`kv=q8`, `pp512/tg128`)** | **`11,886.1`** | **`266.0`** | **`+17.4%` prefill** & **`+3.8%` fair-depth decode vs `llama.cpp -d 512` (`256.3`)** |
| **`cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`)** | **`10,789.6`** | `263.2` | **`+6.6%` prefill vs `llama.cpp` (`10,123.8`)** |
| `Auto + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`, lần chạy đầu) | `9,386.2` | `265.6` | Dao động clock/cold-run đầu phiên Colab |
| `MMQ + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `3,291.6` | `254.6` | **`+11.6%` pp / `+7.0%` tg vs `v0.10.4`** |
| **`Auto 1-Pass pp2048 + Reg-WMMA FA2` (`kv=q8`, `pp2048`)** | **`8,019.2`** | **`232.8`** | **`+20.4%` pp vs `v0.10.4` (`89.6%` `llama.cpp`)**, **`+5.7%` fair-depth decode vs `-d 2048` (`220.2`)** |
| `--draft-ngram 3` (`K=4`, `100%` accept, `kv=q8`) | `11,669.6` | `403.2` | — |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** (`K=8`, `94.1%`) | `11,724.8` | **`460.9`** | **`1.80×` `llama.cpp -d 512` (`256.3`)** / **`1.64×` `-d 0` (`280.9`)** |
| **`KVBits r=64`** (`ctx=2304`, `4.4 MB` KV, `56.9×`) | **`1,757.8`** | **`130.8`** | **`+3.9%` pp vs `v0.10.4`** |
| *`llama.cpp` CUDA (`kv=q8_0` / `f16` `pp512`, `q8_0` `pp2048`, `-d 0`)* | `10,123.8` / `10,751.3` / `8,945.3` | `280.9` / `288.5` / `281.3` | `llama-bench` mặc định (`KV` rỗng) |
| *`llama.cpp` CUDA fair-depth (`kv=q8_0`, `-d 512` / `-d 2048`)* | — | **`256.3`** / **`220.2`** | **ACME thắng cả 2 mốc decode đúng độ sâu KV** |

- **Tổng kết đối đầu fair-depth với `llama.cpp` CUDA cùng phiên:** **ACME Engine `v0.10.5` thắng 5/6 hạng mục** (`pp512 q8`, `pp512 f16`, `tg128 q8 d=512`, `tg128 q8 d=2048`, và `ngram K=8`); chỉ còn `pp2048 q8` đạt `89.6%` (`8,019.2` vs `8,945.3 tok/s`).

---

### `v0.10.6` — Bank-Conflict-Free WMMA FA2, Fused `QKV` / `Gate+Up` `cuBLASLt` Prefill & Layout Caching
- **Các thay đổi đã triển khai (`6` module `.cu`, `60` kernel CUDA) nhằm bắt kịp & vượt nốt `pp2048 q8` (`~10.4%`) so với `llama.cpp`:**
  1. **Bank-conflict-free WMMA FlashAttention-2 (`cuda/flash_attn.cu`):** Gộp `sS` (`ldm=36`) và `sP` (`ldm=40`) vào chung 1 union (giảm SMEM `20.5 → 17.5 KB`, vẫn giữ 3 block/SM trên T4), đọc `sS` bằng `4× float4` và ghi `sP` bằng `4× uint2` (`acme_pack_f16x2`) kèm `__syncwarp()` tách biệt; chuyển softmax sang miền `log2`/`exp2f` với fast-path không mask/không `isfinite` cho các tile nhân quả đầy đủ (~97% tile của `pp2048`); vector hóa `Stage Q` (`float4`/`uint2` cho `head_dim == 128`) và `sTile` rescale (`ldm=20`, `float4`).
  2. **Kernel gộp `QKV` & `Gate+Up` cho prefill `cuBLASLt` (`cuda/ops.cu`, `src/gpu_cuda/device.rs`, `src/gpu_cuda/session.rs`):** Thêm `acme_qk_norm_rope_kv_append_packed` (`23` tham số, đọc thẳng buffer packed `[batch, q_width + 2*kv_width]` và ghi Q liên tục + K/V cache) và `acme_swiglu_packed_f16` (`4` tham số, `float4`/`uint2` đọc `[batch, 2*ffn_len]`), giảm số lần launch GEMM và đọc lại `x_f16` ở mỗi tầng (`5 → 2` GEMM + pre-warm hình học gộp).
  3. **Cache `cuBLASLt` matrix layouts & tăng tốc `dequant_f16` (`src/gpu_cuda/device.rs`, `cuda/prefill_gemm.cu`, `src/gpu_cuda/session.rs`):** Cache `(a_desc, b_desc, c_desc)` theo `(m, n, k)` trong `CudaCublasLt` (hủy sạch trong `Drop`, bỏ 672 lời gọi FFI tạo/hủy layout mỗi lượt prefill); nâng `acme_dequant_f16_q4_k` lên header `uint4` `__ldg` + `acme_q4k_scale_min_words`, `acme_dequant_f16_q6_k` lên `uint32_t` `__ldg` căn lề 4 byte (không dùng `uint2`/`uint4` trên `Q6_K`), và dùng `block_x=128` khi `in_dim == 1024` (100% luồng hoạt động).
  4. **Notebook Colab ([`acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb)):** Cập nhật banner Cell 4 `[A]` sang `v0.10.6`, thêm 1 lượt warmup trước Cell 7 để loại dao động cold-GPU, và bổ sung dòng fair-depth `llama-bench` `kv=f16 -d 512`.
- **Kết quả đo Colab T4 (`cfd24b0`) & 2 lỗi đã khoanh vùng:**
  - *Thông lượng thô (đã vượt `llama.cpp` cả `pp2048 q8`!):* `kv=f16 pp512/tg128` **`14,537.7 / 272.1`** (`+27.1%` pp vs `llama.cpp` `11,436.7`, fair-depth `-d 512`: `272.2`), `kv=q8 pp512/tg128` **`13,734.5 / 270.7`** (`+39.9%` pp / `+5.6%` `-d 512`), `kv=q8 pp2048/tg128` **`9,432.6 / 242.6`** (**`+4.7%` pp vs `llama.cpp` `9,006.2`**, **`+8.6%` `-d 2048` `223.4`**), `KVBits r=64` `1,796.5 / 131.2`.
  - *2 lỗi phát hiện khi chạy thật (đã vá ở `v0.10.7`):*
    1. `union { float sS[4][16][36]; half sP[4][16][40]; } sWork` đặt `[4]` **bên trong** union khiến warp 1/2/3 ghi đè `sS` của warp 0/1; đồng thời `full_causal_tile` phân kỳ giữa các lane trước `__shfl_xor_sync` → làm tỷ lệ accept N-gram rớt từ `100%` → `63.9%` (`K=4`) và `94.1%` → `45.9%` (`K=8`).
    2. `CudaCublasLt` cache layout (`a_desc/b_desc/c_desc`) gây `SIGSEGV` khi chạy `tests/cuda_parity.rs` (`[D]`).

---

### `v0.10.7` — Hotfix: Per-Warp `sWork[4]` FA2 Union, Warp-Uniform Causal Path & Safe `cuBLASLt` Layout Lifecycle
- **Các bản vá (`6` module `.cu`, giữ nguyên `60` kernel CUDA & toàn bộ tăng tốc `v0.10.6`):**
  1. **Cô lập SMEM theo từng warp (`cuda/flash_attn.cu`):** Đổi `union { float sS[4][16][36]; half sP[4][16][40]; } sWork` → `union { float sS[16][36]; half sP[16][40]; } sWork[4]` (`sWork[sg].sS` / `sWork[sg].sP`), giữ nguyên `17.5 KB` SMEM, không bank conflict và triệt tiêu 100% race giữa các warp.
  2. **Warp-uniform `all_causal` (`cuda/flash_attn.cu`):** Dùng `const bool all_causal = __all_sync(ACME_FULL_WARP_MASK, row_valid && (tile_len == 32u) && (k0 + 31u <= my_pos));` trước nhánh `exp2f` fast-path để đảm bảo cả 32 lane gọi `__shfl_xor_sync` đồng nhất trên các tile chéo/đuôi.
  3. **Khôi phục lifecycle layout `cuBLASLt` an toàn & bind context trong `Drop` (`src/gpu_cuda/device.rs`):** Quay lại tạo/hủy `a_desc`/`b_desc`/`c_desc` theo từng lượt gọi (giữ nguyên cache heuristic `algo_cache` như `v0.10.5` đã pass `6/6`) và gọi `cuCtxSetCurrent(self._ctx.ctx)` trước `cuGraphExecDestroy` trong `Drop for CudaGraphExec`.
  4. **Notebook Colab ([`acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb)):** Cập nhật banner Cell 4 `[A]` sang `v0.10.7` và nâng warmup Cell 7 lên `--tokens 32`.
- **Kết quả đo thật trên Google Colab NVIDIA Tesla T4 (`Qwen3-0.6B Q4_K_M`, `b0c94c5`, `6/6` `cuda_parity` PASS trong `2.33s`, `1-cos = 3.38e-10` ở `kv=f16` / `1.47e-8` ở `kv=q8`, không còn `SIGSEGV`):**

| Cấu hình (`Qwen3-0.6B Q4_K_M`) | Prefill (`tok/s`) | Decode (`tok/s`) | So sánh / Ghi chú |
|---|---:|---:|---|
| **`Auto cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`)** | **`12,951.6`** | **`261.6`** | **`+28.8%` pp vs `llama.cpp` (`10,056.9`)**, **`+4.3%` fair-depth tg vs `-d 512` (`250.8`)** (`load=342.0 ms`) |
| **`cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`)** | **`12,785.6`** | **`263.0`** | **`+27.1%` pp**, **`+4.9%` fair-depth tg vs `-d 512` (`250.8`)** (`load=347.4 ms`) |
| `Auto + No-Graphs` (`kv=q8`, `pp512/tg128`) | `12,668.7` | `258.7` | `load=367.4 ms` |
| `MMQ + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `3,364.7` | `263.0` | `load=533.0 ms` |
| `Auto + Split-K-16 + Graphs` (`kv=f16`, `pp512/tg128`) | `9,931.6` | `253.2` | Bị throttle thoáng qua trên Colab (`load=713.1 ms` vs `342 ms`); đỉnh `kv=f16` không throttle là `12,613.8 / 264.3` ở `v0.10.5` |
| **`Auto 1-Pass pp2048 + Reg-WMMA FA2` (`kv=q8`, `pp2048`)** | **`8,502.9`** | **`229.6`** | **`+6.0%` pp vs `v0.10.5` (`8,019.2`)**, **`96.1%` `llama.cpp` (`8,847.9`, chênh ~`9.4 ms`)**, **`+5.4%` fair-depth tg vs `-d 2048` (`217.8`)** |
| `--draft-ngram 3` (`K=4`, `96.0%` accept, `hits=26 misses=6 drafted=101 accepted=97`) | `12,452.5` | `370.4` | — |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** (`K=8`, `90.8%` accept, `hits=15 misses=6 drafted=119 accepted=108`) | `12,403.9` | **`425.5`** | **`1.70×` `llama.cpp -d 512` (`250.8`)** / **`1.52×` `-d 0` (`279.1`)** |
| **`KVBits r=64`** (`ctx=2304`, `4.4 MB` KV, `56.9×`, calibrate `75.8s`, `load=807.6 ms`, `rss=1225 MB`) | **`1,715.4`** | **`128.0`** | Giảm `157.5 → 4.4 MB` KV (đỉnh `v0.10.5`: `1,757.8 / 130.8`) |
| *`llama.cpp` CUDA (`kv=q8_0` / `f16` `pp512`, `q8_0` `pp2048`, `-d 0`)* | `10,056.9` / `11,217.4` / `8,847.9` | `279.1` / `284.0` / `276.7` | `llama-bench` mặc định (`KV` rỗng) |
| *`llama.cpp` CUDA fair-depth (`kv=q8_0 -d 512`, `kv=f16 -d 512`, `kv=q8_0 -d 2048`)* | — | **`250.8`** / **`269.2`** / **`217.8`** | **ACME thắng cả 2 mốc decode `kv=q8` đúng độ sâu KV** |

- **Tổng kết `v0.10.7`:** Cả **2 lỗi của `v0.10.6` đã được xử lý triệt để 100%** (`6/6` `cuda_parity` PASS trong `2.33s` không còn `SIGSEGV`; tỷ lệ accept N-gram khôi phục `63.9%/45.9% → 96.0%/90.8%`). `kv=q8 pp512` lập kỷ lục đã xác minh mới **`12,951.6 tok/s` (`+28.8%`)**, `pp2048` rút ngắn khoảng cách với `llama.cpp` từ `10.4%` xuống chỉ còn **`3.9%` (~`9.4 ms`)**, và **`KVBits r=64`** xác nhận ổn định **`1,715.4 / 128.0 tok/s`** (`4.4 MB` KV, `56.9×`). *(Dòng `kv=f16` bị throttle thoáng qua trên GPU Colab dùng chung ở `load=713.1 ms`; đỉnh `kv=f16` không throttle là `12,613.8 / 264.3` ở `v0.10.5`.)*

---

### `v0.10.8` — LPT WMMA FA2, FP16 Intermediates (`QKV`/`Gate+Up`), Direct-F16 Attention & 4× Unrolled `sKV`
- **Các thay đổi đã triển khai (`6` module `.cu`, `60 → 63` kernel CUDA) nhằm lấp nốt khoảng cách `~9.4 ms` (`3.9%`) ở `pp2048` so với `llama.cpp` CUDA:**
  1. **Phần cứng `F2FP` FP16×2 (`cuda/common.cuh`):** Chuyển `acme_unpack_f16x2` / `acme_pack_f16x2` sang `__half22float2` / `__floats2half2_rn` qua union an toàn strict-aliasing (không dùng `if constexpr`, tương thích C++14/17).
  2. **WMMA FlashAttention-2 LPT + FP16 `Q`/`O` trực tiếp + 2×4 `sKV` lookahead (`cuda/flash_attn.cu`):** Thêm `acme_flash_attn_prefill_f16` (`17` tham số, `__launch_bounds__(128, 3)`, giữ nguyên `acme_flash_attn_prefill` `16` tham số và cô lập `sWork[4]` + `all_causal` warp-uniform của `v0.10.7`). Lập lịch block **LPT (Longest Processing Time First)** `t_tile = (gridDim.y - 1u) - blockIdx.y` để chạy các tile nặng nhất trước (giảm rảnh SM ở wave đuôi); nạp `uint2` trực tiếp khi `q_is_f16 != 0`; unroll 2×4 lookahead `__ldg` khi `tile_len == 32` cho cả `Q8_G` lẫn `F16` K/V; ghi thẳng `uint2` FP16 ra `x_f16_buf` (`OUT_F16=true`).
  3. **Kernel gộp `QKV` & `Gate+Up` đầu vào FP16 (`cuda/ops.cu`):** Thêm `acme_qk_norm_rope_kv_append_packed_f16` (`24` tham số, giữ QK-norm/RoPE `f64` ở FP32, ghi `Q` ra FP16 hoặc FP32, copy thẳng `uint2` cho `V` khi `kv=f16`) và `acme_swiglu_packed_f16_in` (`4` tham số, `uint2` `__ldg` → `acme_silu(g)*u` → `uint2` FP16).
  4. **Đầu ra `cuBLASLt` FP16 & occupancy `dequant_f16` (`src/gpu_cuda/device.rs`, `src/gpu_cuda/session.rs`, `cuda/prefill_gemm.cu`):** Tách `gemm_f16_nt_to_f16` (`CUDA_R_16F`) & `gemm_f16_nt_to_f32` (`CUDA_R_32F`) với `CublasAlgoKey = (m, n, k, out_dtype)` (giữ tạo/hủy layout per-call an toàn); pre-warm các shape gộp bằng `to_f16`; nối `launch_linear_with_f16(..., attn_emitted_f16)` (hỗ trợ `ACME_CUDA_FP16_INTER=0` để tắt debug). Thêm `__launch_bounds__(256, 4)` cho `acme_dequant_f16_{q4_k,q6_k}` (giữ đọc `Q6_K` căn 4 byte `uint32_t`) và dùng `block_x=128` khi `n_work` chia hết cho `128` (hết lãng phí luồng ở `ffn_down` `in_dim=3072`).
  5. **Notebook Colab ([`acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb)):** Cập nhật banner Cell 4 `[A]` sang `v0.10.8`.
- **Kết quả đo thật trên Google Colab NVIDIA Tesla T4 (`Qwen3-0.6B Q4_K_M`, `1ea90bd`, `6/6` `cuda_parity` PASS trong `2.40s`, `1-cos = 3.38e-10` ở `kv=f16` / `2.56e-11` ở `kv=q8` `cuBLASLt` / `1.47e-8` ở `No-SplitK`):**

| Cấu hình (`Qwen3-0.6B Q4_K_M`) | Prefill (`tok/s`) | Decode (`tok/s`) | So sánh / Ghi chú |
|---|---:|---:|---|
| **`Auto + No-Graphs` (`kv=q8`, `pp512/tg128`)** | **`14,686.0`** | `263.7` | **`+46.2%` pp vs `llama.cpp` (`10,041.8`)**, **`+3.7%` fair-depth tg vs `-d 512` (`254.2`)** |
| **`cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`)** | **`14,676.0`** | **`265.3`** | **`+46.1%` pp**, **`+4.4%` fair-depth tg vs `-d 512` (`254.2`)** (`load=374.4 ms`) |
| `Auto cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `14,667.1` | `244.5` | Lượt đo đầu (`load=387.9 ms`) |
| `MMQ + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `3,102.6` | `258.3` | `load=1275.1 ms` |
| **`Auto + Split-K-16 + Graphs` (`kv=f16`, `pp512/tg128`)** | **`14,596.5`** | **`265.0`** | **Kỷ lục mới `+29.3%` pp vs `llama.cpp` (`11,286.3`)**, `+15.7%` vs `v0.10.5` (`97.5%` `-d 512`) |
| **`Auto 1-Pass pp2048 + Reg-WMMA FA2` (`kv=q8`, `pp2048`)** | **`8,563.5`** | **`229.8`** | **`+0.7%` vs `v0.10.7`**, **`95.8%` `llama.cpp` (`8,934.9`, chênh ~`9.9 ms`)**, **`+3.8%` fair-depth tg vs `-d 2048` (`221.3`)** |
| `--draft-ngram 3` (`K=4`, **`100.0%`** accept) | `14,358.8` | `390.7` | `+5.5%` decode vs `v0.10.7` (`370.4`) |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** (`K=8`, **`94.1%`** accept) | `14,227.0` | **`444.9`** | **`1.75×` `llama.cpp -d 512` (`254.2`)** / **`1.58×` `-d 0` (`282.1`)** |
| **`KVBits r=64`** (`ctx=2304`, `4.4 MB` KV, `56.9×`, calibrate `77.9s`, `load=524.5 ms`, `rss=1226 MB`) | **`1,757.0`** | **`131.0`** | **Kỷ lục decode `KVBits` mới** (giảm `157.5 → 4.4 MB` KV) |
| *`llama.cpp` CUDA (`kv=q8_0` / `f16` `pp512`, `q8_0` `pp2048`, `-d 0`)* | `10,041.8` / `11,286.3` / `8,934.9` | `282.1` / `287.0` / `279.6` | `llama-bench` mặc định (`KV` rỗng) |
| *`llama.cpp` CUDA fair-depth (`kv=q8_0 -d 512`, `kv=f16 -d 512`, `kv=q8_0 -d 2048`)* | — | **`254.2`** / **`271.9`** / **`221.3`** | **ACME thắng cả 2 mốc decode `kv=q8` đúng độ sâu KV** |

- **Tổng kết `v0.10.8` & chẩn đoán cho `v0.10.9`:** **`pp512` bùng nổ kỷ lục** (`kv=q8`: **`14,686.0 tok/s`, `+46.2%`**; `kv=f16`: **`14,596.5 tok/s`, `+29.3%`**), `6/6` `cuda_parity` PASS trong `2.40s`, N-gram `100%/94.1%` (**`444.9 tok/s`, `1.75×`**), và `KVBits` lập đỉnh decode mới **`131.0 tok/s`**. Riêng `pp2048` chỉ nhích `+0.7%` (`8,502.9 → 8,563.5 tok/s`, ~`9.9 ms` sau `llama.cpp`) dù đường tuyến tính tăng `+13%` ở `pp512` — **nguyên nhân nghi vấn hàng đầu là `__launch_bounds__(128, 3)` ép trần thanh ghi trong `acme_flash_attn_prefill_f16` kết hợp ~24 thanh ghi live tăng thêm từ 2×4 `sKV` lookahead gây spill local memory ở `pp2048`** (nơi attention chiếm tỷ trọng lớn). Hướng `v0.10.9`: đo `ptxas --verbose` (register/spill count), bỏ spill trong `flash_attn_prefill_f16` (đưa về vòng nạp `sKV` gọn) để chốt **6/6 thắng fair-depth**.

---

### `v0.10.9` — Zero-Spill LPT WMMA FA2 & `ptxas -v` Colab Diagnostics
- **Các thay đổi đã triển khai (`cuda/flash_attn.cu`, giữ nguyên `63` kernel CUDA & toàn bộ đường FP16 intermediates của `v0.10.8`):**
  1. **Giảm áp lực thanh ghi trong `flash_attn_prefill_wmma` (`cuda/flash_attn.cu`):**
     - Nới trần occupancy riêng cho `acme_flash_attn_prefill_f16` từ `__launch_bounds__(128, 3)` → **`__launch_bounds__(128, 2)`** (không gắn trần `128` lên `acme_flash_attn_prefill` do fallback `head_dim > 128` dùng 256 luồng).
     - **Online softmax tại chỗ (`-32` thanh ghi/luồng):** Gộp 3 mảng `raw[16]`/`sc_v[16]`/`p_v[16]` thành 1 mảng duy nhất `float v[16]` (giữ nguyên `all_causal` warp-uniform và `sWork[4]`).
     - **Tái dùng 1 thanh ghi fragment `fragK` / `fragV` (`-8` thanh ghi/luồng):** Đọc-tính lần lượt nửa `0` và nửa `16` thay vì giữ song song `fragK0`/`fragK1` và `fragV0`/`fragV1`.
     - **Gộp rescale `accO` theo lô 2 tile trước vòng `P×V` (`-8..16` thanh ghi, giảm 50% `__syncwarp()`):** Đưa rescale ra ngoài vòng `P×V`, dùng trực tiếp `sWork[sg].sS` (`ldm=36`, 2 tile cạnh nhau `0..15` & `16..31`) cho cả trường hợp `alpha != 0, 1`.
     - **Vòng nạp `sKV` gọn theo con trỏ (`-18` thanh ghi/luồng):** Thay vòng 2×4 lookahead (`4×int + 4×float + 4×float4` live cùng lúc) bằng vòng strided 8 lượt `for (jt = sg; jt < 32; jt += 4)` cho cả `fast_q8_128` lẫn `fast_f16_128` khi `tile_len == 32`.
  2. **Chẩn đoán `ptxas -v` trong Colab ([`acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb)):** Cell 3 tự động in số thanh ghi, shared memory và byte `lmem`/spill cho `acme_flash_attn_prefill*` ngay sau khi build; cập nhật banner Cell 4 `[A]` sang `v0.10.9`.
- **Báo cáo `ptxas -v` thực đo (`sm_75`, Cell 3 Colab):**
  - `acme_flash_attn_prefill`: `94` regs, `1` barrier, `34,304 B` smem, **`512 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**
  - `acme_flash_attn_prefill_f16`: `125` regs, `1` barrier, `17,920 B` smem, **`512 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**
  - `_Z23flash_attn_prefill_wmmaILb0/1EE...`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**
- **Kết quả đo thật trên Google Colab NVIDIA Tesla T4 (`Qwen3-0.6B Q4_K_M`, `8aa2a7c`, `6/6` `cuda_parity` PASS trong `2.49s`, `1-cos = 3.38e-10` ở `kv=f16` / `2.56e-11` ở `kv=q8` `cuBLASLt` / `1.47e-8` ở `No-SplitK`):**

| Cấu hình (`Qwen3-0.6B Q4_K_M`) | Prefill (`tok/s`) | Decode (`tok/s`) | So sánh / Ghi chú |
|---|---:|---:|---|
| `Auto cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | **`14,175.5`** | `217.6` | **`+43.2%` pp vs `llama.cpp` (`9,898.0`)** (lượt đo đầu, `load=448.1 ms`) |
| **`cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`)** | **`14,130.9`** | **`257.0`** | **`+42.8%` pp**, **`+3.0%` fair-depth tg vs `-d 512` (`249.5`)** (`load=393.1 ms`) |
| `Auto + No-Graphs` (`kv=q8`, `pp512/tg128`) | `14,033.2` | `254.0` | `+41.8%` pp, `+1.8%` fair-depth tg (`load=369.0 ms`) |
| `MMQ + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `3,378.5` | `250.3` | `load=786.2 ms` |
| **`Auto + Split-K-16 + Graphs` (`kv=f16`, `pp512/tg128`)** | **`13,826.7`** | **`254.1`** | **`+30.8%` pp vs `llama.cpp` (`10,573.3`)**, `96.3%` `-d 512` (`264.0`, `load=569.0 ms`) |
| **`Auto 1-Pass pp2048 + Reg-WMMA FA2` (`kv=q8`, `pp2048/tg128`)** | **`8,244.7`** | **`222.6`** | **`95.8%` `llama.cpp` (`8,608.1`, chênh ~`10.5 ms`)**, **`+5.7%` fair-depth tg vs `-d 2048` (`210.6`)** |
| `--draft-ngram 3` (`K=4`, **`100.0%`** accept, `hits=25 misses=3 drafted=100 accepted=100`) | `13,276.1` | `382.3` | — |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** (`K=8`, **`94.1%`** accept, `hits=15 misses=3 drafted=118 accepted=111`) | `13,411.8` | **`431.4`** | **`1.73×` `llama.cpp -d 512` (`249.5`)** / **`1.56×` `-d 0` (`277.3`)** |
| **`KVBits r=64`** (`ctx=2304`, `4.4 MB` KV, `56.9×`, calibrate `82.1s`, `load=703.9 ms`, `rss=1226 MB`) | **`1,739.0`** | **`129.0`** | Nén KV `157.5 → 4.4 MB` (đỉnh `v0.10.8`: `1,757.0 / 131.0`) |
| *`llama.cpp` CUDA (`kv=q8_0` / `f16` `pp512`, `q8_0` `pp2048`, `-d 0`)* | `9,898.0` / `10,573.3` / `8,608.1` | `277.3` / `281.2` / `274.5` | `llama-bench` mặc định (`KV` rỗng; xung T4 thấp hơn `v0.10.8` ~`1.4%–6.3%`) |
| *`llama.cpp` CUDA fair-depth (`kv=q8_0 -d 512`, `kv=f16 -d 512`, `kv=q8_0 -d 2048`)* | — | **`249.5`** / **`264.0`** / **`210.6`** | **ACME thắng cả 2 mốc decode `kv=q8` đúng độ sâu KV** |

- **Tổng kết `v0.10.9` & "smoking gun" cho `v0.10.10`:** Báo cáo `ptxas -v` trong Cell 3 đã **chứng minh chính xác vì sao `pp2048` bị giữ ở `95.8%`** — không phải do `spill stores/loads` thanh ghi (`0 bytes`), mà do **`512 bytes stack frame` (`256 + 256 = 512 B` khớp tuyệt đối)** trong cả `acme_flash_attn_prefill` lẫn `acme_flash_attn_prefill_f16`: hai mảng `fragQ[8]` (`256 B`) và `accO[8]` (`256 B`) bị compiler đẩy xuống **local-memory stack** vì biến `n_d_tiles = head_dim >> 4u` được đọc động lúc chạy (ngăn `#pragma unroll` và promote lên thanh ghi) cộng với đánh dấu `__noinline__` trên `flash_attn_prefill_wmma`. Hướng sửa triệt để cho **`v0.10.10`**: template hóa `template <bool OUT_F16, uint32_t HEAD_DIM>` (`constexpr uint32_t N_D_TILES = HEAD_DIM >> 4u;`, `#pragma unroll` mọi vòng `td`) + đổi `__noinline__` → **`__forceinline__`** để đạt **`0 bytes stack frame`** và đưa `pp2048` vượt **`llama.cpp` (6/6 thắng fair-depth)**. *(Đỉnh tuyệt đối không throttle vẫn là `v0.10.8`: `14,686.0 / 265.3`, `14,596.5 / 265.0`, `8,563.5 / 229.8`, `KVBits 1,757.0 / 131.0`.)*

---

### `v0.10.10` — Zero-Stack-Frame WMMA FA2 (`template <bool OUT_F16, uint32_t HEAD_DIM>` + `__forceinline__` + Union SMEM)
- **Các thay đổi đã triển khai (`cuda/flash_attn.cu`, giữ nguyên `63` kernel CUDA & toàn bộ ABI `extern "C"` 16/17 tham số):**
  1. **Template hóa `HEAD_DIM` lúc biên dịch & `#pragma unroll` toàn bộ 9 vòng `td`:** Đổi `flash_attn_prefill_wmma<OUT_F16>` → `flash_attn_prefill_wmma<OUT_F16, HEAD_DIM>` (`HEAD_DIM` = `128u` / `64u`), khai báo `static constexpr uint32_t N_D_TILES = HEAD_DIM >> 4u;`, `D_SHIFT`, `D_MASK`, đặt kích thước mảng tĩnh `fragQ[N_D_TILES]` / `accO[N_D_TILES]` và gắn `#pragma unroll` lên mọi vòng `td` (không dùng `if constexpr` để giữ tương thích C++14/17 của `nvcc`).
  2. **Đổi `__noinline__` → `__forceinline__`:** Xóa ranh giới call-frame trong `acme_flash_attn_prefill_f16` và `acme_flash_attn_prefill`, giúp compiler đưa toàn bộ `fragQ`/`accO` vào thanh ghi thay vì đẩy `512 B` xuống local-memory stack.
  3. **Dùng chung SMEM qua struct/union (`AcmeFa2WmmaSmem` & `AcmeFa2PrefillSmem`):** Khai báo `__shared__` một lần ở entry function và truyền tham chiếu vào `flash_attn_prefill_wmma` — vừa ngăn nhân đôi SMEM giữa nhánh `128u`/`64u`, vừa giảm một nửa SMEM của `acme_flash_attn_prefill` (`34,304 → 17,920 B`) khi chia sẻ với fallback `sK`/`sV`.
  4. **Notebook Colab ([`acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb)):** Cập nhật banner Cell 4 `[A]` sang `v0.10.10 Zero-Stack-Frame LPT-FA2` (giữ nguyên báo cáo `ptxas -v` ở Cell 3 để xác nhận trực tiếp **`0 bytes stack frame`**).
- **Báo cáo `ptxas -v` thực đo (`sm_75`, Cell 3 Colab):**
  - `acme_flash_attn_prefill`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**, `218` regs, `1` barrier, **`17,920 bytes smem`** *(giảm từ `34,304 B`)*
  - `acme_flash_attn_prefill_f16`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**, `217` regs, `1` barrier, **`17,920 bytes smem`**
- **Kết quả đo thật trên Google Colab NVIDIA Tesla T4 (`Qwen3-0.6B Q4_K_M`, `ea538a6`, `6/6` `cuda_parity` PASS trong `2.37s`, `1-cos = 3.38e-10` ở `kv=f16` / `2.56e-11` ở `kv=q8` `cuBLASLt` / `1.47e-8` ở `No-SplitK`):**

| Cấu hình (`Qwen3-0.6B Q4_K_M`) | Prefill (`tok/s`) | Decode (`tok/s`) | So sánh / Ghi chú |
|---|---:|---:|---|
| **`cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`)** | **`18,458.4`** | **`259.2`** | **Kỷ lục mới `+84.2%` (`1.84×`) pp**, **`+2.5%` fair-depth tg vs `-d 512` (`252.8`)** (`load=366.4 ms`) |
| `Auto + No-Graphs` (`kv=q8`, `pp512/tg128`) | **`17,743.1`** | `259.9` | `+77.1%` pp, **`+2.8%` fair-depth tg** (`load=471.1 ms`) |
| `Auto cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `16,722.0` | `244.0` | `+66.9%` pp (lượt đo đầu, `load=578.1 ms`) |
| `MMQ + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `3,035.5` | **`263.5`** | **`+4.2%` fair-depth tg** (`load=746.1 ms`) |
| **`Auto + Split-K-16 + Graphs` (`kv=f16`, `pp512/tg128`)** | **`18,227.0`** | **`259.4`** | **Kỷ lục mới `+63.8%` (`1.64×`) pp vs `llama.cpp` (`11,130.0`)**, `96.9%` `-d 512` (`267.6`, `load=569.8 ms`) |
| **`Auto 1-Pass pp2048 + Zero-Stack-Frame WMMA FA2` (`kv=q8`, `pp2048/tg128`)** | **`16,162.7`** | **`225.0`** | **Bứt phá `+96.0%` vs `v0.10.9` / `+84.5%` (`1.85×`) vs `llama.cpp` (`8,759.9`)**, **`+4.4%` fair-depth tg vs `-d 2048` (`215.6`)** (`0.13 s` prefill) |
| `--draft-ngram 3` (`K=4`, **`100.0%`** accept, `hits=25 misses=3 drafted=100 accepted=100`) | `16,094.7` | `379.0` | — |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** (`K=8`, **`94.1%`** accept, `hits=15 misses=3 drafted=118 accepted=111`) | `17,506.8` | **`415.0`** | **`1.64×` `llama.cpp -d 512` (`252.8`)** / **`1.49×` `-d 0` (`278.8`)** |
| **`KVBits r=64`** (`ctx=2304`, `4.4 MB` KV, `56.9×`, calibrate `78.3s`, `load=535.5 ms`, `rss=1226 MB`) | **`1,753.2`** | **`128.6`** | Nén KV `157.5 → 4.4 MB` (đỉnh decode `KVBits` `v0.10.8`: `131.0`) |
| *`llama.cpp` CUDA (`kv=q8_0` / `f16` `pp512`, `q8_0` `pp2048`, `-d 0`)* | `10,020.9` / `11,130.0` / `8,759.9` | `278.8` / `282.6` / `277.2` | `llama-bench` mặc định (`KV` rỗng) |
| *`llama.cpp` CUDA fair-depth (`kv=q8_0 -d 512`, `kv=f16 -d 512`, `kv=q8_0 -d 2048`)* | — | **`252.8`** / **`267.6`** / **`215.6`** | **ACME thắng trọn 6/6 mốc fair-depth (Prefill cả 3 + Decode `q8` 2 + N-gram)** |

- **Tổng kết `v0.10.10`:** Giả thuyết **`512 bytes stack frame`** từ `ptxas -v` của `v0.10.9` hoàn toàn chính xác — chỉ bằng việc template hóa `HEAD_DIM` + `#pragma unroll` + `__forceinline__`, **`acme_flash_attn_prefill*` về thẳng `0 bytes stack frame, 0 bytes spill`**, kéo **`pp2048` tăng gần gấp đôi (`8,244.7 → 16,162.7 tok/s`, `+84.5%` / `1.85×` vs `llama.cpp`)**, **`pp512 q8` đạt `18,458.4 tok/s` (`+84.2%`)**, **`pp512 f16` đạt `18,227.0 tok/s` (`+63.8%`)**, và chính thức **thắng trọn 6/6 mốc fair-depth** cùng **`6/6` `cuda_parity` PASS (`2.37s`)**.

---

### `v0.11.0` — Production Hardening: Bounded HTTP Worker Pool, Protocol Guards & Prometheus `acme_*` Histograms
- **Các thay đổi đã triển khai (giữ nguyên `0` crate proc-macro, `0` dependency mới):**
  1. **Bounded HTTP/1.1 worker pool & admission control (`src/server/http.rs`, `src/server/routes.rs`, `src/main.rs`):** Thay thế mô hình `thread::spawn` vô hạn trên mỗi kết nối bằng `sync_channel` + pool cố định `acme-http-worker-*` và cờ CLI mới `--max-connections` (mặc định `64`), `--http-workers` (`0` = auto `4..=64`), `--write-timeout-ms` (`30000 ms` cho SSE/socket chậm). Khi quá tải trả ngay `503 Service Unavailable` + `Retry-After: 1` (kèm `server_overloaded` / `queue_full`) mà không sinh thêm thread.
  2. **Tăng cường bảo mật giao thức HTTP (`src/server/http.rs`):** Kiểm tra nghiêm ngặt request line `HTTP/1.x` (`400`), từ chối `Transfer-Encoding` request body (`501 unsupported_transfer_encoding`) và tổ hợp `Transfer-Encoding` + `Content-Length` chống request smuggling (`400 ambiguous_body_length`). Bổ sung `connections_active` / `connections_max` vào `GET /health`.
  3. **Histogram Prometheus lock-free & chuẩn hóa tiền tố `acme_*` (`src/server/metrics.rs`, `src/server/scheduler.rs`):** Đổi toàn bộ metric `minimind_*` → **`acme_*`** (`owned_by: "acme-engine"`, thread `"acme-scheduler"`), thêm `AtomicHistogram` không lock/không cấp phát heap cho **`acme_ttft_ms`**, **`acme_tpot_ms`**, **`acme_queue_wait_ms`**, cùng `acme_http_connections_{active,max,rejected_total}` và `acme_queue_rejected_total`.
  4. **Kiểm thử tăng cường & CI `--release` (`tests/server_hardening.rs`, `tests/server_api.rs`, `.github/workflows/ci.yml`):** Thêm 5 integration test (`503` giới hạn kết nối + phục hồi, slow-client read timeout, smuggling/chunked/malformed HTTP, histogram TTFT/TPOT/queue_wait, deterministic JSON & GGUF fuzz) và bước **`Run release tests`** trong CI Linux.
  5. **Chuẩn hóa định vị & hướng dẫn triển khai (`README.md`, `README.vi.md`, `llms.txt`, `Cargo.toml`):** Chuyển mô tả sang *"Zero Proc-Macro, Minimal-Dependency Rust + Native GPU Kernels"* và bổ sung khuyến nghị reverse proxy TLS/rate-limit (Nginx / Caddy / Cloudflare).

---

### `v0.11.1` — Patch: RFC 7230 §6.6 HTTP Error Half-Close & Green ARM64/Release CI
- **Các thay đổi đóng gói (`c678457`, `660be15`):**
  1. **Gộp ghi HTTP response & đóng `FIN` êm chống Linux `TCP RST` (`src/server/http.rs`, `tests/server_hardening.rs`):** Ghép header + body vào 1 buffer duy nhất và gửi bằng 1 syscall `write_all` trong `HttpResponse::write_to`; thêm `finish_error_response` (`Shutdown::Write` + drain tối đa `64 KiB` / `50 ms`) sau các phản hồi lỗi sớm để triệt tiêu lỗi mất body JSON `header_too_large` trên Linux loopback (bắt được bởi cổng `Run release tests`).
  2. **Sửa target ARM64 trên CI Linux (`.github/workflows/ci.yml`):** Thêm `rustup target add aarch64-unknown-linux-gnu` trước bước `Clippy (aarch64-unknown-linux-gnu)` cho toolchain `1.97.0` (`profile = "minimal"`), đưa CI Linux + Windows xanh 100% (run `52958825292`: `linux 2m31s`, `windows 2m38s`).

---

### `v0.11.2` — Reproducible Multi-Run Benchmarks (`--runs N`, `TTFT/TPOT/P95/P99` JSON) & Concurrent `1/4/8` Client Serving Harness
- **Các thay đổi đã triển khai (giữ nguyên `0` crate proc-macro, `0` dependency mới):**
  1. **Benchmark lặp nhiều lượt & xuất JSON thống kê (`src/bench.rs`, `src/main.rs`):** Thêm `StatSummary` (`mean`, `std`, `min`, `p50`, `p95`, `p99`, `max`), `BenchSummary`, `run_bench_multi`, `write_bench_json`, và cờ CLI **`--runs <n>`**, **`--warmup <n>`**, **`--json-out <path>`** cho lệnh `acme-engine bench` (đo đầy đủ độ trễ từng token `TPOT`, `TTFT`, `prefill`/`decode` `mean ± std`, JSON UTF-8 không BOM kèm `raw_runs`).
  2. **Harness tải đồng thời thuần Python stdlib ([`tools/bench_serve.py`](../tools/bench_serve.py)):** Đo streaming SSE ở các mức đồng thời **`1/4/8` client** (hoặc tùy chỉnh `--concurrency`), xuất bảng Markdown `Agg tok/s`, `Req/s`, `503`, `TTFT/TPOT mean±std (p50/p95/p99 ms)`, `E2E p95`, đọc delta `/metrics` Prometheus, và hỗ trợ **`--compare bench_acme.json bench_llama.json`** đối đầu trực tiếp `llama-server`.
  3. **Test tích hợp & mở rộng Colab ([`tests/bench_repro.rs`](../tests/bench_repro.rs), [`acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb)):** Thêm `bench_multi_run_computes_stats_and_writes_valid_json`, kiểm chứng end-to-end `tools/bench_serve.py` trực tiếp với `acme-engine serve`, và thêm **Cell 10** tùy chọn chạy `bench --runs 5`, `serve 1/4/8` client và `Qwen3-4B-Q4_K_M` trên Colab T4.
- **Báo cáo `ptxas -v` thực đo (`sm_75`, Cell 3 Colab):**
  - `acme_flash_attn_prefill`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**, `218` regs, `1` barrier, **`17,920 bytes smem`**
  - `acme_flash_attn_prefill_f16`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**, `217` regs, `1` barrier, **`17,920 bytes smem`**
- **Kết quả đo thật trên Google Colab NVIDIA Tesla T4 (`Qwen3-0.6B Q4_K_M`, `93c68e9`, `6/6` `cuda_parity` PASS trong `3.06s`, `1-cos = 3.38e-10` ở `kv=f16` / `2.56e-11` ở `kv=q8` `cuBLASLt` / `1.47e-8` ở `No-SplitK`):**

| Cấu hình (`Qwen3-0.6B Q4_K_M`) | Prefill (`tok/s`) | Decode (`tok/s`) | Độ trễ `TTFT` / `TPOT (p50/p95/p99 ms)` | So sánh / Ghi chú |
|---|---:|---:|---|---|
| **`Auto cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`)** | **`19,299.6`** | `241.6` | `26.9` / `4.14 (3.72/6.46/10.01)` | **Kỷ lục `+96.0%` (`1.96×`) pp** vs `9,845.0` (`load=493.5 ms`) |
| **`Auto + No-Graphs` (`kv=q8`, `pp512/tg128`)** | **`18,487.8`** | **`264.7`** | `28.0` / `3.78 (3.76/3.94/4.02)` | `+87.8%` pp, **`+4.1%` fair-depth tg vs `-d 512` (`254.3`)** (`load=384.1 ms`) |
| **`cuBLASLt + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`)** | **`18,381.8`** | **`264.2`** | `28.2` / `3.78 (3.76/3.97/4.14)` | `+86.7%` pp, **`+3.9%` fair-depth tg vs `-d 512` (`254.3`)** (`load=587.7 ms`) |
| `MMQ + Split-K-16 + Graphs` (`kv=q8`, `pp512/tg128`) | `3,527.5` | `147.4` | `145.5` / `6.78 (5.57/12.01/14.17)` | Throttle T4 tạm thời ở lượt này (`load=680.8 ms`) |
| **`Auto + Split-K-16 + Graphs` (`kv=f16`, `pp512/tg128`)** | **`18,260.5`** | **`266.6`** | `28.3` / `3.75 (3.75/3.92/3.93)` | **Kỷ lục `+60.2%` (`1.60×`) pp** & **LẦN ĐẦU thắng `kv=f16 -d 512` (`+0.1%` vs `266.4`)** |
| **`Auto 1-Pass pp2048 + Zero-Stack-Frame WMMA FA2` (`kv=q8`, `pp2048/tg128`)** | **`16,372.5`** | **`229.9`** | `125.4` / `4.35 (4.33/4.46/4.70)` | **Kỷ lục `+83.1%` (`1.83×`) pp** vs `8,944.2`, **`+4.3%` fair-depth tg vs `-d 2048` (`220.4`)** |
| `--draft-ngram 3` (`K=4`, **`100.0%`** accept, `hits=25 misses=3 drafted=100 accepted=100`) | `17,631.3` | `385.3` | — | — |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** (`K=8`, **`94.1%`** accept, `hits=15 misses=3 drafted=118 accepted=111`) | `13,563.8` | **`448.6`** | — | **`1.76×` `llama.cpp -d 512` (`254.3`)** / **`1.64×` `-d 0` (`273.5`)** |
| **`KVBits r=64`** (`ctx=2304`, `4.4 MB` KV, `56.9×`, calibrate `81.3s`, `load=562.9 ms`, `rss=1226 MB`) | **`1,775.1`** | **`131.7`** | `1154.0` / `7.59 (7.57/7.74/8.26)` | **Kỷ lục mới cả prefill & decode `KVBits`** (`157.5 → 4.4 MB`) |
| *`llama.cpp` CUDA (`kv=q8_0` / `f16` `pp512`, `q8_0` `pp2048`, `-d 0`)* | `9,845.0` / `11,398.5` / `8,944.2` | `273.5` / `289.2` / `281.6` | — | `llama-bench` mặc định (`KV` rỗng) |
| *`llama.cpp` CUDA fair-depth (`kv=q8_0 -d 512`, `kv=f16 -d 512`, `kv=q8_0 -d 2048`)* | — | **`254.3`** / **`266.4`** / **`220.4`** | — | **ACME thắng trọn 7/7 mốc fair-depth** |

- **Tổng kết `v0.11.2`:** Ngoài việc hoàn thiện hạ tầng đo lặp lại đa lượt và telemetry độ trễ (`TTFT`/`TPOT` `p50/p95/p99`), phiên đo thật trên Colab T4 xác nhận độ trễ đuôi rất chặt (**`tpot p99 = 3.93 ms`** trên `kv=f16`, **`4.02 ms`** trên `kv=q8`, **`4.70 ms`** trên `pp2048`), đồng thời thiết lập **kỷ lục toàn diện 7/7 mốc fair-depth** (lần đầu vượt `llama.cpp` cả ở `kv=f16 -d 512`: `266.6` vs `266.4 tok/s`, **`19,299.6`** `pp512 q8`, **`16,372.5`** `pp2048`, và **`1,775.1 / 131.7`** `KVBits r=64`).

- **Kiểm chứng thống kê đa lượt & tải đồng thời (`Cell 10`, `Qwen3-0.6B-Q4_K_M`, `kv=q8`):**
  - **`bench --runs 5 --warmup 1`** (`pp512/tg128`, `load=1695.3 ms`, `rss=1198 MB`, `kv=126.0 MB`):
    - Prefill: **`17,856.3 ± 974.8 tok/s`** (`p50=18,275.9`, `min=16,123.9`, `max=18,439.9` — **`+81.4%` / `1.81×`** vs `llama.cpp` `9,845.0`)
    - Decode: **`261.3 ± 3.5 tok/s`** (`p50=262.7`, `min=255.1`, `max=263.0` — **`+2.8%`** vs `llama.cpp -d 512` `254.3`; ngay cả lượt chậm nhất `255.1` vẫn thắng `5/5` lượt)
    - `TTFT`: **`29.0 ± 1.7 ms`** (`p50=28.3`, `p95=31.3`, `p99=31.9`) · `TPOT`: **`3.83 ± 0.14 ms`** (`p50=3.78`, `p95=4.31`, `p99=4.34`)
  - **`acme-engine serve --parallel 4 --ctx-size 8192`** (`prompt=256`, `max_tokens=64`, `8 req/mức`, `0` lỗi / `0` HTTP `503`):

| Concurrency | OK/Total | `503` | `Agg tok/s` | `Req/s` | `TTFT mean±std (p50/p95/p99 ms)` | `TPOT mean±std (p50/p95/p99 ms)` | `E2E p95 ms` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `8/8` | `0` | **`232.5`** | `3.63` | `12.4±3.3 (12.3/16.3/16.4)` | `4.16±0.03 (4.17/4.19/4.19)` | `278.7` |
| `4` | `8/8` | `0` | `208.5` | `3.26` | `98.7±128.6 (18.5/310.5/345.1)` | `17.65±1.44 (17.16/19.79/20.03)` | `1417.6` |
| `8` | `8/8` | `0` | **`231.3`** | `3.61` | `581.5±585.1 (577.9/1150.0/1155.1)` | `17.05±0.17 (17.08/17.21/17.22)` | `2209.1` |

  - *Chẩn đoán `c=4/8`:* Trong [`src/model/forward.rs`](../src/model/forward.rs), `batched_decode_step` đang fallback chạy tuần tự từng `sess.step(tok)` khi `s.is_full_gpu()`, khiến `c=4` đọc lại trọng số `4×` mỗi bước (`TPOT` `4.16 → 17.65 ms`, `Agg tok/s` giữ quanh `208–232`), và `c=8` xếp hàng request 5–8 sau 4 slot (`TTFT p50 = 577.9 ms`, `0` lỗi). Hỗ trợ **GPU Batched Decode thật** sẽ là đòn bẩy nhân `3×–5×` thông lượng đa client ở `v0.12.0`.
  - **Lượt chạy lặp lại Cell 10 với `Qwen/Qwen3-4B-GGUF` (`Q4_K_M`, `2.50 GB`, tải sẵn không OOM):**
    - `Qwen3-0.6B` (`--runs 5`, `kv=q8`): prefill **`18,241.8 ± 758.1 tok/s`** (`p50=18,496.9`, `max=18,815.9`), decode **`266.5 ± 2.7 tok/s`** (`p50=267.4`, **`min=261.9`** > `llama.cpp -d 512` `254.3` tới `+3.0%` ở cả 5/5 lượt), `TTFT 28.4 ± 1.2 ms`, `TPOT 3.75 ± 0.11 ms` (`p99=4.13 ms`); `serve 1/4/8`: `238.7 / 211.1 / 234.1 tok/s` (`0` `503`).
    - **`Qwen3-4B` baseline chẩn đoán (`--runs 3`, `kv=q8`, `rss=5451 MB`, `kv=162.0 MB`):**

| Engine (`Qwen3-4B-Q4_K_M`, `kv=q8`, Colab T4) | `pp512` (`tok/s`) | `tg128` (`tok/s`) | Ghi chú |
|---|---:|---:|---|
| ACME Engine `v0.11.2` (`93c68e9`) | `40.3 ± 3.0` | `47.2 ± 2.7` | Lộ lỗi `W_F16_SCRATCH_BYTES = 32 MiB` rơi vào vòng `m=1` (`110,592` lời gọi `cuBLASLt`) & `q6_k_r4` khóa `in_dim == 1024` |
| `llama.cpp` CUDA (`-ngl 99 -fa 1`) | **`1,983.51 ± 5.38`** | **`58.08 ± 1.09`** *(`-d 0`)* · **`54.98 ± 0.58`** *(`-d 512`)* | Cùng file `Qwen3-4B-Q4_K_M.gguf` |

---

### `v0.11.3` — Sửa nút thắt `49×` Prefill CUDA trên model `4B+` (`cuBLASLt` Strided + Dynamic Scratch) & Tổng quát `Q6_K r4` Decode
- **Các thay đổi đã triển khai (giữ nguyên `0` crate proc-macro, `0` dependency mới, `63` kernel CUDA):**
  1. **GEMM `cuBLASLt` có stride `ld_d` ([`src/gpu_backend.rs`](../src/gpu_backend.rs), [`src/gpu_cuda/device.rs`](../src/gpu_cuda/device.rs)):** Thêm `row_major_gemm_to_col_major_strided` và `CudaCublasLt::gemm_f16_nt_to_f32_strided`, mở rộng khóa `algo_cache` sang `(m, n, k, ld_d, out_dtype)`. Xóa hoàn toàn vòng lặp `for b in 0..batch` `m=1` trong đường chia tile ([`src/gpu_cuda/session.rs`](../src/gpu_cuda/session.rs)) — mỗi tile chỉ cần **1 lệnh `cuBLASLt` Tensor Core duy nhất** ngay cả trên model `14B+`.
  2. **Cấp phát động `w_f16_scratch` (`32 MiB ..= 128 MiB`):** Hàm `cuda_w_f16_scratch_bytes(d, q_w, kv_w, ffn)` giữ nguyên **`32 MiB`** cho `Qwen3-0.6B`, tự cấp **`95 MiB`** cho `Qwen3-4B` (chạy trọn `Gate+Up` gộp 1 GEMM + trung gian FP16 không cần chia tile), và chặn trần `128 MiB` cho model `14B+` kèm căn bội `16` hàng tile. Cập nhật pre-warm `cuBLASLt` cho cả nhánh `n_tile < n` (strided).
  3. **Tổng quát hóa `acme_matvec_q6_k_r4_dp4a` ([`cuda/mmq_dp4a.cu`](../cuda/mmq_dp4a.cu), [`src/gpu_cuda/session.rs`](../src/gpu_cuda/session.rs)):** Giữ nguyên bit-for-bit nhánh nhanh `in_dim == 1024u` (`Qwen3-0.6B`), mở rộng nhánh chung cho mọi `in_dim >= 1024 && in_dim % 256 == 0 && out_dim >= 2048` (gồm `lm_head` `151,936 × 2,560` của `Qwen3-4B`) nạp `x_q8` **1 lần / super-block** và tái dùng trên cả 4 hàng trong thanh ghi (chỉ đọc `uint32_t` căn lề 4 byte).
  4. **Unit test hợp đồng ([`tests/cuda_parity.rs`](../tests/cuda_parity.rs)):** Kiểm chứng `row_major_gemm_to_col_major_strided` và `cuda_w_f16_scratch_bytes` cho `0.6B` (`32 MiB`), `4B` (`95 MiB`), và `14B` (`128 MiB`).
- **Kết quả đo thật trên Google Colab NVIDIA Tesla T4 (`Qwen/Qwen3-4B-GGUF` `Q4_K_M`, `2.32 GiB`, `4.02 B`, `33ecda1`, `kv=q8`, `--runs 3 --warmup 1`, `load=1749.4 ms`, `rss=5451 MB`, `kv=162.0 MB`):**

| Engine (`Qwen3-4B-Q4_K_M`, `kv=q8`, Colab T4) | `pp512` (`tok/s`) | `tg128` (`tok/s`) | `TTFT` / `TPOT (p50/p95/p99 ms)` | So sánh / Ghi chú |
|---|---:|---:|---|---|
| ACME Engine `v0.11.2` (`93c68e9`) | `40.3 ± 3.0` | `47.2 ± 2.7` | `12765.1` / `21.23 (20.95/22.90/23.26)` | Baseline lỗi `W_F16_SCRATCH_BYTES = 32 MiB` |
| **ACME Engine `v0.11.3` (`33ecda1`)** | **`2,636.7 ± 29.9`** | **`47.1 ± 0.5`** | **`194.5`** / `21.24 (21.27/21.86/21.97)` | **`65.4×` vs `v0.11.2`**, **`+28.7%` (`1.29×`) pp vs `llama.cpp`**, decode `80.5%` `-d 512` (`118.3` vs `146.9 GB/s`) |
| `llama.cpp` CUDA (`-ngl 99 -fa 1`) | `2,048.15 ± 7.06` | `62.42 ± 1.11` *(`-d 0`)* · **`58.49 ± 0.63`** *(`-d 512`)* | — | Cùng file `Qwen3-4B-Q4_K_M.gguf` |

- **Phân tích `Qwen3-4B`:** Prefill tăng **`65.4×`** (`TTFT` giảm **`-98.5%`**: `12,765.1 → 194.5 ms`) và **vượt `llama.cpp` `+28.7%`** (`p50=2,631.2`, `min=2,610.0`, `max=2,669.0`). Decode đạt `47.1 ± 0.5 tok/s` (`p50=47.0`, `~118.3 GB/s` băng thông hiệu dụng vs `146.9 GB/s` của `llama.cpp -d 512`): do phần lớn trọng số `4B` là **`Q4_K` chạy `1` hàng/warp với lệnh nạp `32×4B`**, để kéo `4B` vượt `58.5 tok/s` mục tiêu **`v0.11.4`** là vector hóa `uint4` 128-bit + `2` hàng/warp cho `acme_matvec_q4_k_dp4a`.

---

### `v0.11.4` — Vector hóa `uint4` (`LDG.E.128`) & `2`-row/warp `Q4_K` Decode CUDA (`8` rows/block)
- **Các thay đổi đã triển khai (giữ nguyên `0` crate proc-macro, `0` dependency mới, `63` kernel CUDA, ABI không đổi):**
  1. **`8`-lane `uint4` (`LDG.E.128`) + `2`-row/warp `Q4_K` ([`cuda/mmq_dp4a.cu`](../cuda/mmq_dp4a.cu)):** Thêm `q4k_sb_vec4_dot`, `q4k_row1_dot_vec4`, `q4k_row2_dot_vec4` — mỗi nhóm `8` lane xử lý trọn 1 super-block `144 B` (`4` super-block song song/warp/lượt), nạp `x_q8` **1 lần** bằng `uint2` (`LDG.E.64`) và tái dùng trong thanh ghi trên cả 2 hàng.
  2. **Nâng cấp `acme_matvec_q4_k_multi_dp4a` & `q6k_row2_dot`:** Cả `Q+K+V` (kể cả `V` `Q6_K`, chỉ dùng `uint32_t` căn lề 4 byte) và `Gate+Up` đều chạy `2` hàng/warp (`8` rows/block), giữ nhánh fallback an toàn khi độ dài phân đoạn lẻ.
  3. **Cập nhật kích thước grid `8` rows/block ([`src/gpu_cuda/device.rs`](../src/gpu_cuda/device.rs), [`src/gpu_cuda/session.rs`](../src/gpu_cuda/session.rs)):** `CudaModules::matvec_rows_per_block(GgmlType::Q4_K)` trả `8` (các kiểu khác giữ `4`), `launch_matvec_q4_k_multi` dùng `total_out.div_ceil(8)`.
- **Kết quả đo thật trên Google Colab NVIDIA Tesla T4 (`34b3866`, `ptxas -v`: `0 B stack frame / 0 B spill`, `17,920 B` smem, `6/6` `cuda_parity` PASS trong `2.32s`):**
  - **`Qwen3-4B-Q4_K_M`** (`2.32 GiB`, `4.02 B`, `kv=q8`, `--runs 3 --warmup 1`, `load=2168.0 ms`, `rss=5451 MB`, `kv=162.0 MB`):

| Engine (`Qwen3-4B-Q4_K_M`, `kv=q8`, Colab T4) | `pp512` (`tok/s`) | `tg128` (`tok/s`) | `TTFT` / `TPOT (p50/p95/p99 ms)` | So sánh / Ghi chú |
|---|---:|---:|---|---|
| ACME Engine `v0.11.2` (`93c68e9`) | `40.3 ± 3.0` | `47.2 ± 2.7` | `12765.1` / `21.23 (20.95/22.90/23.26)` | Trước bản vá `w_f16_scratch` `32 MiB` |
| ACME Engine `v0.11.3` (`33ecda1`) | **`2,636.7 ± 29.9`** | `47.1 ± 0.5` | `194.5` / `21.24 (21.27/21.86/21.97)` | `65.4×` pp vs `v0.11.2` (`Q4_K` `1`-row/warp) |
| **ACME Engine `v0.11.4` (`34b3866`)** | **`2,412.6 ± 48.0`** | **`60.0 ± 0.3`** | `212.5` / **`16.67 (16.65/17.00/17.73)`** | **`+24.4%` (`1.24×`) pp**, **`+22.8%` (`1.23×`) `-d 512`**, **`+14.9%` `-d 0`** (`+27.4%` vs `v0.11.3`, `~150.7 GB/s`) |
| `llama.cpp` CUDA *(phiên `v0.11.4`, `-ngl 99 -fa 1`)* | `1,939.74 ± 12.02` | `52.20 ± 0.81` *(`-d 0`)* · **`48.85 ± 0.43`** *(`-d 512`)* | — | Cùng file `Qwen3-4B-Q4_K_M.gguf` |

  - **`Qwen3-0.6B-Q4_K_M` (`kv=q8`, `pp512/tg128`, `--runs 5 --warmup 1`, `load=417.9 ms`):** prefill **`18,230.0 ± 386.0 tok/s`** (`p50=18,273.0`, `max=18,558.7`), decode **`265.4 ± 14.1 tok/s`** (`p50=262.0`, **`max=280.6`** — kỷ lục đỉnh mới), `TTFT 28.7 ± 0.9 ms` (`p99=29.8`), `TPOT 3.78 ± 0.71 ms` (**`p50=3.53 ms`**).
  - **`acme-engine serve --parallel 4` (`Qwen3-0.6B`, `kv=q8`, `0` lỗi / `0` `503`):** `c=1`: **`241.2 tok/s`** (`3.77 req/s`, `TTFT p50 15.2 ms`, `TPOT p50 3.93 ms`); `c=4`: **`221.3 tok/s`** (`TPOT p50 16.08 ms`); `c=8`: **`246.4 tok/s`** (`TTFT p50 541.7 ms`, `TPOT p50 16.05 ms`).

---

### `v0.12.0` — Shared-Weight Multi-Slot CUDA & True GPU Batched Decode (`B=2..16`)
- **Các thay đổi đã triển khai (giữ nguyên `0` crate proc-macro, `0` dependency mới, `63/63` kernel CUDA — không sửa `.cu`):**
  1. **Tách `Arc<CudaShared>` + `Mutex` bảo vệ ([`src/gpu_cuda/device.rs`](../src/gpu_cuda/device.rs), [`src/gpu_cuda/session.rs`](../src/gpu_cuda/session.rs)):** Đưa trọng số bất biến (`token_embd`, `layers`, `kvbits_layers`, `output_norm`, `output`, `rope_inv_freq`), `CUcontext`, `CUstream`, `CUmodule`s, `cuBLASLt` (chuyển `algo_cache` sang `Mutex`) và vùng đệm scratch kích hoạt vào `Arc<CudaShared>` kèm `exec_mu: Mutex<()>`. Thêm `unsafe impl Sync` cho `CudaStream`, `CudaBuffer`, `CudaModules`, `CudaCublasLt`.
  2. **`CudaSession::clone_slot` & `Session::with_shared_slot` ([`src/gpu_cuda/session.rs`](../src/gpu_cuda/session.rs), [`src/gpu_backend.rs`](../src/gpu_backend.rs), [`src/model/forward.rs`](../src/model/forward.rs), [`src/server/scheduler.rs`](../src/server/scheduler.rs)):** Mỗi slot phụ `--parallel 1..N` chỉ cấp phát `CudaKvCache` riêng và buffer `graph_meta_dev` `8 B` — **không nhân bản VRAM trọng số** (tiết kiệm `(N-1)×` VRAM model, ví dụ `-7.5 GB` trên `Qwen3-4B --parallel 4`). Các backend CPU / Vulkan / `wgpu` tự fallback an toàn về `Session::with_options`.
  3. **True GPU Batched Decode `B=2..16` (`CudaSession::batch_step_tokens_gpu`):** Gỡ bỏ nhánh fallback tuần tự trên CUDA trong `batched_decode_step`. Gộp `B` token đang decode qua `acme_embed_tokens(B)`, `acme_rmsnorm_*`, `acme_mmq_small_*_dp4a` (`B=2..9`) / `acme_mmq_prefill_*` (`B=10..16`), `attn_out`, `gate`/`up`/`swiglu`/`down`, và `lm_head(B, AllTokens)` (**1 lượt đọc trọng số cho cả `B` slot** + **1 lượt DtoH logits**), trong khi `QK-norm + RoPE + KV-append` và Split-K Flash-Decoding (hoặc `KVBits`) nhắm riêng vào `CudaKvCache` và `positions[slot_i]` độc lập của từng slot.
  4. **Kiểm chứng ([`tests/cuda_parity.rs`](../tests/cuda_parity.rs)):** Thêm `shared_slot_cpu_fallback_and_batched_decode` (chạy trên mọi máy không có GPU) và `test_cuda_batched_decode_multi_slot_parity` (chạy trên GPU CUDA kiểm chứng 4 slot độ dài prompt khác nhau `3, 7, 5, 4`, kiểm tra `clone_allocs <= 24`, parity `cos >= 0.999` / `max_abs <= 5e-2` / `top-1`, và `0` cấp phát GPU trong pha decode).
- **Kết quả đo thật trên Google Colab NVIDIA Tesla T4 (`863a6e2`, `ptxas -v`: `0 B stack frame / 0 B spill`, `17,920 B` smem, `8/8` `cuda_parity` PASS trong `5.22s`, `1-cos = 3.38e-10` `kv=f16` / `2.56e-11` `kv=q8`):**
  - **Single-stream `Qwen3-0.6B-Q4_K_M` (`Cell 7` & `Cell 8`):**

| Kịch bản (`Qwen3-0.6B-Q4_K_M`, Colab T4) | ACME `v0.12.0` (`pp / tg tok/s`) | `llama.cpp` CUDA (`pp / tg tok/s`) | Chênh lệch / Ghi chú |
|---|---:|---:|---|
| **`kv=q8` `pp512 / tg128`** *(No-Graphs)* | **`19,644.4 / 291.9`** | `9,725.4 / 253.1` *(`-d 512`; `-d 0`: `280.7`)* | **`+102.0%` (`2.02×`) pp**, **`+15.3%` `-d 512`**, **`+4.0%` `-d 0`** (`TPOT p50=3.40 ms`) |
| **`kv=q8` `pp512 / tg128`** *(`cuBLASLt` / MMQ / Auto)* | `19,583.4 / 291.3` · `3,247.6 /` **`292.3`** · `16,676.2 / 255.6` | `9,725.4 / 253.1` *(`-d 512`)* | MMQ `TPOT p99=3.48 ms`; Auto lượt đơn lạnh |
| **`kv=f16` `pp512 / tg128`** *(Auto)* | **`20,061.4 / 292.7`** | `11,312.5 / 271.4` *(`-d 512`; `-d 0`: `287.3`)* | **Lần đầu `>20k` pp & `>292` tg**: **`+77.3%` pp**, **`+7.8%` `-d 512`**, **`+1.9%` `-d 0`** |
| **`kv=q8` `pp2048 / tg128`** *(Auto)* | **`16,830.8 / 252.2`** | `8,988.3 / 220.4` *(`-d 2048`; `-d 0`: `281.5`)* | **`+87.3%` (`1.87×`) pp**, **`+14.4%` `-d 2048`** (`TTFT 122.0 ms`, `TPOT p50=3.93 ms`) |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** | **`18,792.3 / 446.3`** | `253.1` *(`-d 512`)* | **`1.76×` nhanh hơn** (`94.1%` accept; `K=4` `100%`: `396.9`) |
| **`KVBits r=64` `pp2048 / tg128`** *(`4.4 MB`, `56.9×`)* | **`1,753.3 / 135.7`** | — | Đỉnh decode `KVBits` mới (`TPOT p50=7.34 ms`) |
| **5-run `--runs 5` (`kv=q8`)** | **`19,455.6 ± 452.7 / 270.9 ± 14.8`** | — | `p50=19,290.0 / 268.3`, `max=20,038.0 / 286.4`, `TTFT 26.6 ± 0.6 ms` (`p99=27.2`) |

  - **Concurrent Serving `acme-engine serve --parallel 4` (`Qwen3-0.6B-Q4_K_M`, `kv=q8`, `0` lỗi / `0` `503`):**

| Concurrency | `v0.11.4` (`Agg tok/s` / `E2E p95`) | **`v0.12.0`** (`Agg tok/s` / `Req/s`) | **`v0.12.0`** `TTFT p50` / `TPOT p50` / `E2E p95` | Cải thiện vs `v0.11.4` |
|---:|---:|---:|---:|---|
| **`c=1`** | `241.2` / `273 ms` | **`247.9` / `3.87`** | `12.5 ms` / `3.88 ms` / `265.2 ms` | `+2.8%` |
| **`c=4`** | `221.3` / `1,399 ms` | **`261.8` / `4.09`** | `18.3 ms` / `13.15 ms` / **`1,146.4 ms`** | **`+18.3%`** (`E2E p95 -18%`) |
| **`c=8`** | `246.4` / `2,183 ms` | **`306.5` / `4.79`** | `443.9 ms` / `12.80 ms` / **`1,660.0 ms`** | **`+24.4%`** (`E2E p95 -24%`) |

  - **Nút thắt mới lộ rõ ở `c=4/8` (`TPOT 12.8–13.2 ms`, mục tiêu `v0.12.1`):** Dù đã gộp trọng số trong GPU batched decode, `Agg tok/s` tăng lên `306.5 tok/s` thay vì `600–900+ tok/s` do 2 điểm nghẽn: (1) mỗi bước đang tải toàn bộ `B × 151,936` logits FP32 (`~2.4 MB/bước` ở `B=4`) về CPU để lấy mẫu thay vì chạy GPU batched Argmax/Top-K, và (2) kernel `mmq_small_q4_k/q6_k_dp4a` cho `B=2..9` chưa được vector hóa `uint4` 128-bit như `matvec` `v0.11.4`.

---

### `v0.12.1` — GPU Batched Argmax trong Scheduler & Vector hóa `mmq_small_q4_k/q6_k_dp4a`
- **Các thay đổi đã triển khai (giữ nguyên `0` crate proc-macro, `0` dependency mới, `63/63` kernel CUDA, ABI không đổi):**
  1. **Vector hóa `8`-lane `uint4` (`LDG.E.128`) cho `acme_mmq_small_q4_k_dp4a` ([`cuda/mmq_dp4a.cu`](../cuda/mmq_dp4a.cu)):** Thêm `q4k_vec4_dot_tok`, chia warp thành 4 nhóm `8` lane streaming `4` super-block/lượt với `__launch_bounds__(128, 8)`, nạp `uint4` trọng số & `uint2` (`LDG.E.64`) `x_q8` dùng chung qua tất cả `B=2..9` token.
  2. **Paired-Quadrant SWAR cho `acme_mmq_small_q6_k_dp4a` ([`cuda/mmq_dp4a.cu`](../cuda/mmq_dp4a.cu)):** Thay thế cách đọc rải rác bằng `q6k_swar_lane_dot_tok` (`__launch_bounds__(128, 8)`, chỉ nạp `uint32_t` căn lề 4 byte an toàn cho `Q6_K`), nạp & giải nén `ql`/`qh`/`sc`/`d` **1 lần / super-block** và tái dùng trên `B=2..9` token.
  3. **Vector hóa `float4` (`LDG.E.128`) cho `acme_batch_argmax` ([`cuda/ops.cu`](../cuda/ops.cu)):** Khi `vocab % 4 == 0` và con trỏ hàng căn lề 16 byte, đọc 4 logit mỗi lệnh `LDG.E.128`, giữ nguyên tie-breaking theo chỉ số nhỏ nhất.
  4. **GPU Batched Argmax end-to-end trong `scheduler.rs` ([`src/gpu_cuda/session.rs`](../src/gpu_cuda/session.rs), [`src/gpu_backend.rs`](../src/gpu_backend.rs), [`src/model/forward.rs`](../src/model/forward.rs), [`src/server/scheduler.rs`](../src/server/scheduler.rs)):** Tách `run_batched_decode_core`, thêm `batch_step_tokens_gpu_argmax` + `batched_decode_step_argmax` và trường `last_argmax_tok` trong `ActiveTask`. Khi mọi slot greedy không kèm grammar: `B=1` gọi `step_sample` (CUDA Graphs + GPU Top-K `8 B`), `B=2..16` chỉ tải **`B × 4` byte** token id thay vì **`B × 151,936 × 4` byte** logits (~`2.4 MB/bước` ở `B=4`).
  5. **Mở rộng test phần cứng ([`tests/cuda_parity.rs`](../tests/cuda_parity.rs)):** Bổ sung kiểm chứng `batched_decode_step` + `batched_decode_step_argmax` (`B=4` slot lệch độ dài prompt `3, 7, 5, 4`, `0` alloc decode) trên cả model `F16` lẫn **`Q4_K_M` `head_dim=128`** thực tế (kiểm tra thẳng `mmq_small_q4_k_dp4a` và `mmq_small_q6_k_dp4a`).
- **Kết quả đo thật trên Google Colab NVIDIA Tesla T4 (`76520ff`, `ptxas -v`: `0 B stack frame / 0 B spill`, `17,920 B` smem, `8/8` `cuda_parity` PASS trong `6.51s`, gồm cả `Q4_K_M` `head_dim=128` 4-slot `batched_decode_step` + `batched_decode_step_argmax` với `0` alloc decode):**
  - **Concurrent Serving `acme-engine serve --parallel 4` (`Qwen3-0.6B-Q4_K_M`, `kv=q8`, `0` lỗi / `0` `503`):**

| Concurrency | `v0.11.4` (`Agg tok/s` / `E2E p95`) | `v0.12.0` (`Agg tok/s` / `E2E p95`) | **`v0.12.1`** (`Agg tok/s` / `Req/s`) | **`v0.12.1`** `TTFT p50` / `TPOT p50` / `E2E p95` | Cải thiện vs `v0.12.0` / `v0.11.4` |
|---:|---:|---:|---:|---:|---|
| **`c=1`** | `241.2` / `273 ms` | `247.9` / `265.2 ms` | **`282.5` / `4.41`** | `8.8 ms` / **`3.41 ms`** (`p99 3.47`) / **`232.7 ms`** | **`+14.0%`** / **`+17.1%`** |
| **`c=4`** | `221.3` / `1,399 ms` | `261.8` / `1,146.4 ms` | **`349.9` / `5.47`** | `21.0 ms` / **`9.25 ms`** / **`892.3 ms`** | **`+33.7%`** / **`+58.1%`** (`E2E p95 -36.2%`) |
| **`c=8`** | `246.4` / `2,183 ms` | `306.5` / `1,660.0 ms` | **`426.0` / `6.66`** | `321.9 ms` / **`9.20 ms`** / **`1,191.8 ms`** | **`+39.0%`** / **`+72.9%` (`1.73×`)** (`E2E p95 -45.4%`) |

  - **Single-stream & N-gram `Qwen3-0.6B-Q4_K_M` (`Cell 7` & `Cell 10A`):**

| Kịch bản (`Qwen3-0.6B-Q4_K_M`, Colab T4) | ACME `v0.12.1` (`pp / tg tok/s`) | `llama.cpp` CUDA (`pp / tg tok/s`) | Chênh lệch / Ghi chú |
|---|---:|---:|---|
| **`kv=q8` `pp512 / tg128`** *(Auto / No-Graphs / `cuBLASLt`)* | **`19,869.0 / 277.2`** · `19,344.8 /` **`288.9`** · `19,497.5 / 288.2` | `10,148.4 / 256.0` *(`-d 512`; `-d 0`: `281.9`)* | **`+95.8%` pp**, **`+12.9%` `-d 512`**, **`+2.5%` `-d 0`** |
| **`kv=f16` `pp512 / tg128`** *(Auto)* | **`19,320.3 / 292.0`** | `10,836.9 / 271.6` *(`-d 512`; `-d 0`: `285.6`)* | **`+78.3%` pp**, **`+7.5%` `-d 512`**, **`+2.2%` `-d 0`** (`TPOT p50=3.40 ms`) |
| **`kv=q8` `pp2048 / tg128`** *(Auto)* | **`16,431.3 / 252.3`** | `8,913.8 / 219.9` *(`-d 2048`; `-d 0`: `281.2`)* | **`+84.3%` pp**, **`+14.7%` `-d 2048`** (`TPOT p50=3.93 ms`) |
| **`--draft-ngram 3 K=4`** | **`18,973.4 / 435.3`** | `256.0` *(`-d 512`)* | **`+9.7%` vs `v0.12.0` (`396.9`)**, `96.0%` accept |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** | **`19,383.8 / 467.6`** | `256.0` *(`-d 512`)* | **Kỷ lục mới (`1.83×`)**, **`+4.8%` vs `v0.12.0` (`446.3`)**, `89.7%` accept |
| **5-run `--runs 5` (`kv=q8`)** | **`19,284.6 ± 497.8 / 268.1 ± 11.7`** | — | `max=19,871.7 / 287.3`, `TTFT 26.9 ± 0.7 ms`, `TPOT p50=3.46 ms` |

  - **Chẩn đoán nút thắt kế tiếp (`v0.12.2`):** Dù `TPOT p50` ở `c=4/8` đã giảm mạnh **`13.15 → 9.25 ms`**, ở `B=4` mỗi bước decode hiện vẫn phát sinh **`620` lần launch kernel** (`956` ở `B=8`) gồm vòng lặp `for slot_i in 0..B` cho `qk_norm_rope_kv_append` + `splitk_part` + `splitk_reduce` và `Q/K/V`, `gate/up` riêng lẻ gây `~3–4.8 ms` overhead CPU dispatch. Gộp **Batched Split-K Attention** + **Fused `mmq_small` `QKV`/`Gate+Up`** là bước đi rõ ràng nhất để đẩy `c=4/8` vượt **`600–800+ tok/s`**.

---

### `v0.12.2` — Batched Attention/RoPE/KV-Append & Fused `mmq_small_q4_k_multi_dp4a`
- **Các thay đổi đã triển khai (`0` crate proc-macro, `0` dependency mới, `67/67` kernel CUDA, `0` alloc decode):**
  1. **Descriptor KV đa slot dùng chung `AcmeSlotKvDesc` (`48 B`, [`cuda/common.cuh`](../cuda/common.cuh), [`src/gpu_cuda/session.rs`](../src/gpu_cuda/session.rs)):** Đóng gói `(k_buf, v_buf, k_scales, v_scales, pos, n_ctx, q8_group_size)` vào buffer `batch_slot_meta` (`MAX_VERIFY_BATCH × 48 = 768 B`) upload **1 lần duy nhất mỗi bước decode** trước vòng lặp layer (không phát sinh HtoD theo tầng); mở rộng `fa_split_meta` & `fa_split_out` theo `MAX_VERIFY_BATCH`.
  2. **Batched QK-norm/RoPE/KV-append (`acme_qk_norm_rope_kv_append_batched`, 18 tham số, [`cuda/ops.cu`](../cuda/ops.cu)):** Tách helper `qk_norm_rope_kv_append_impl`, thay vòng lặp `B` launch mỗi tầng bằng **`1` launch** (`grid = (ceil((n_heads + n_kv_heads) / 4), B, 1)`).
  3. **Batched Split-K Flash-Decoding (`acme_flash_attn_decode_splitk_part_batched` 12 tham số & `acme_flash_attn_decode_splitk_reduce_batched` 9 tham số, [`cuda/flash_attn.cu`](../cuda/flash_attn.cu)):** Tách helper `flash_attn_decode_splitk_part_impl` & `flash_attn_decode_splitk_reduce_impl`, thay `2 × B` launch mỗi tầng bằng **`2` launch** cho toàn bộ `B` slot (`grid.z = B` cho `part`, `grid.y = B` cho `reduce`). Giữ nguyên nhánh `is_kvbits` và fallback `ACME_CUDA_SPLITK=0`.
  4. **Fused Multi-Projection Small-Batch MMQ (`acme_mmq_small_q4_k_multi_dp4a`, 13 tham số, [`cuda/mmq_dp4a.cu`](../cuda/mmq_dp4a.cu)):** Tách helper `q4k_small_row_dot` (`8`-lane `uint4`) và `q6k_small_row_dot` (Paired-Quadrant SWAR, chỉ nạp `uint32_t` căn lề 4 byte an toàn cho `Q6_K`). Gộp `Q+K+V` (kèm `Q6_K` `V`) và `Gate+Up` thành **`1` launch** cho cả **`run_batched_decode_core`** (`serve c=2..9`) lẫn **`launch_layer`** (`B=2..9`, tăng tốc luôn **N-gram / EAGLE-3 verify**!).
  5. **Audit & Parity ([`src/gpu_cuda/device.rs`](../src/gpu_cuda/device.rs), [`tests/cuda_parity.rs`](../tests/cuda_parity.rs)):** Nạp `67/67` kernel CUDA (`audit_v0106.py`: `AUDIT_OVERALL=PASS`, `ABI_FAIL=0`, `Q6_K_ALIGN_CHECK=OK`, `BOM_FAIL=0`), bổ sung kiểm chứng single-slot `B=4` `Q4_K_M` `prefill` đi qua `launch_layer` `mmq_small_q4_k_multi_dp4a`.
- **Giảm số kernel launch mỗi bước decode (`Qwen3-0.6B`, 28 tầng):**

| Batch (`B`) | `v0.12.1` (launches/step) | **`v0.12.2`** (launches/step) | Mức giảm |
|---:|---:|---:|---:|
| **`B=4`** | `620` (`1 + 28×22 + 3`) | **`284`** (`1 + 28×10 + 3`) | **`-54.2%` (`-336` launch/bước)** |
| **`B=8`** | `956` (`1 + 28×34 + 3`) | **`284`** (`1 + 28×10 + 3`) | **`-70.3%` (`-672` launch/bước)** |

- **Kết quả đo thật trên Google Colab NVIDIA Tesla T4 (`53751de`, `ptxas -v`: `0 B stack frame / 0 B spill`, `17,920 B` smem, `218`/`217` regs):**
  - **Parity (`Cell 4`):** `[A]` `kv=f16` PASS (`kl=1.693e-9`), `[B]` `cuBLASLt kv=q8` PASS (`kl=1.274e-9`), `[C]` `ACME_CUDA_SPLITK=0 kv=q8` PASS (`kl=7.450e-8`). `[D]` `cuda_parity`: **`6/8` PASS** (gồm **`test_cuda_hd128_q4km_wmma_fa2_and_swar_parity`** và **`test_cuda_kvbits_parity_and_zero_alloc`** đều PASS); 2 test chạy song song bị `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED (900)` / `INVALIDATED (901)` do `CU_STREAM_CAPTURE_MODE_GLOBAL` sẵn có tại `src/gpu_cuda/device.rs:292` (sẽ vá 1 dòng sang `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL` ở `v0.12.3`).
  - **Concurrent Serving `acme-engine serve --parallel 4` (`Qwen3-0.6B-Q4_K_M`, `kv=q8`, `0` lỗi / `0` `503`):**

| Concurrency | `v0.11.4` (`Agg tok/s` / `E2E p95`) | `v0.12.1` (`Agg tok/s` / `E2E p95`) | **`v0.12.2`** (`Agg tok/s` / `Req/s`) | **`v0.12.2`** `TTFT p50` / `TPOT p50` / `E2E p95` | Cải thiện vs `v0.12.1` / `v0.11.4` |
|---:|---:|---:|---:|---:|---|
| **`c=1`** | `241.2` / `273 ms` | `282.5` / `232.7 ms` | **`286.8` / `4.48`** | `8.0 ms` / **`3.40 ms`** (`p99 3.41`) / **`226.1 ms`** | **`+1.5%`** / **`+18.9%`** |
| **`c=4`** | `221.3` / `1,399 ms` | `349.9` / `892.3 ms` | **`409.7` / `6.40`** | `15.3 ms` / **`7.62 ms`** / **`774.2 ms`** | **`+17.1%`** / **`+85.1%`** (`E2E p95 -44.7%`) |
| **`c=8`** | `246.4` / `2,183 ms` | `426.0` / `1,191.8 ms` | **`508.7` / `7.95`** | `272.7 ms` / **`7.59 ms`** (`p99 7.72`) / **`1,002.4 ms`** | **`+19.4%`** / **`+106.5%` (`2.06×`)** (`E2E p95 -54.1%`) |

  - **Single-stream & N-gram `Qwen3-0.6B-Q4_K_M` (`Cell 7` & `Cell 10A`):**

| Kịch bản (`Qwen3-0.6B-Q4_K_M`, Colab T4) | ACME `v0.12.2` (`pp / tg tok/s`) | `llama.cpp` CUDA (`pp / tg tok/s`) | Chênh lệch / Ghi chú |
|---|---:|---:|---|
| **`kv=q8` `pp512 / tg128`** *(`cuBLASLt` / No-Graphs / MMQ / Auto)* | **`19,639.9 / 288.6`** · `19,573.4 / 286.6` · `3,432.4 /` **`292.9`** · `13,353.8 / 245.1` | `10,050.2 / 255.9` *(`-d 512`; `-d 0`: `281.1`)* | **Đỉnh decode `MMQ` `292.9`** (`TPOT p50=3.42 ms`); `Auto` lượt đơn lạnh |
| **`kv=f16` `pp512 / tg128`** *(Auto)* | **`20,228.0 / 291.3`** | `10,958.4 / 271.9` *(`-d 512`; `-d 0`: `285.9`)* | **Kỷ lục `pp512` mới (`+84.6%`)**, **`+7.1%` `-d 512`**, **`+1.9%` `-d 0`** |
| **`kv=q8` `pp2048 / tg128`** *(Auto)* | **`16,705.2 / 251.1`** | `8,934.3 / 219.7` *(`-d 2048`; `-d 0`: `280.3`)* | **`+87.0%` pp**, **`+14.3%` `-d 2048`** (`TPOT p50=3.94 ms`) |
| **`--draft-ngram 3 K=4`** | **`18,762.3 / 446.3`** | `255.9` *(`-d 512`)* | **`+2.5%` vs `v0.12.1` (`435.3`)**, `96.0%` accept |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** | **`19,063.8 / 474.3`** | `255.9` *(`-d 512`)* | **Kỷ lục N-gram mới (`1.85×`)**, **`+1.4%` vs `v0.12.1` (`467.6`)**, `89.7%` accept |
| **5-run `--runs 5` (`kv=q8`)** | `17,339.9 ± 2,737.7 / 234.6 ± 35.3` | — | `p50=18,881.4 / 243.1`, `max=19,537.5 / 279.5`, `TPOT p50=3.51 ms` *(dao động xung nhịp Colab ở `min=13,191.7 / 192.7`)* |

---

### `v0.12.3` — Thread-Local Graph Capture, Batched CUDA Graphs (`B=2..9`) & `2-Row/Warp` `mmq_small`
- **Các thay đổi đã triển khai (`0` crate proc-macro, `0` dependency mới, `67/67` kernel CUDA, ABI giữ nguyên, `0` alloc decode):**
  1. **Vá race đa luồng khi capture CUDA Graph ([`src/gpu_cuda/ffi.rs`](../src/gpu_cuda/ffi.rs), [`src/gpu_cuda/device.rs`](../src/gpu_cuda/device.rs)):** Chuyển `cuStreamBeginCapture_v2` từ `CU_STREAM_CAPTURE_MODE_GLOBAL` sang **`CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`** và thêm `CudaStream::abort_capture()` để dọn stream an toàn nếu capture gặp lỗi — xử lý triệt để lỗi `900/901` trên 2 thread test song song của `cuda_parity`.
  2. **Batched CUDA Graphs cho `B=2..9` ([`src/gpu_cuda/session.rs`](../src/gpu_cuda/session.rs)):** Lưu cache `batched_graphs: Mutex<HashMap<(usize, u32, bool), CudaGraphExec>>` trong `CudaShared` (khóa `(batch, kv_ty, with_argmax)`). Mỗi bước chỉ upload `tokens_dev` và `batch_slot_meta` (`AcmeSlotKvDesc`) ở **bên ngoài** graph, sau đó thay toàn bộ **`284` lệnh launch kernel** bằng **`1` `cuGraphLaunch` duy nhất** (áp dụng cho cả logits lẫn greedy `batch_argmax`).
  3. **Nâng cấp `2 rows/warp` (`8 rows/block`) cho `mmq_small` ([`cuda/mmq_dp4a.cu`](../cuda/mmq_dp4a.cu)):** Thêm `q4k_vec4_dot_row2_tok` / `q4k_small_row2_dot` (`uint4` 128-bit) và `q6k_swar_lane_dot_row2_tok` / `q6k_small_row2_dot` (`uint32_t`-only an toàn căn lề 4 byte `Q6_K`), nạp `x_q8` **1 lần** và tái dùng cho 2 hàng đầu ra trong thanh ghi (`__launch_bounds__(128, 4)` tránh spill). Áp dụng đồng thời cho `acme_mmq_small_q4_k_dp4a`, `acme_mmq_small_q6_k_dp4a` và `acme_mmq_small_q4_k_multi_dp4a` — tăng tốc cả **serve `c=4/8`** lẫn **`--draft-ngram` / `EAGLE-3` verify**.
  4. **Đồng bộ grid dispatch ([`src/gpu_cuda/device.rs`](../src/gpu_cuda/device.rs), [`src/gpu_cuda/session.rs`](../src/gpu_cuda/session.rs)):** Thêm `CudaModules::mmq_small_rows_per_block(ty)` trả về `8` cho `Q4_K`/`Q6_K`, `4` cho các kiểu còn lại; cập nhật `launch_mmq_small_q4_k_multi` dùng `div_ceil(8)`.
- **Kết quả đo thật trên Google Colab NVIDIA Tesla T4 (`1654148`, `ptxas -v`: `0 B stack frame / 0 B spill`, `17,920 B` smem, `218`/`217` regs):**
  - **Parity (`Cell 4`):** `[A]` `kv=f16` PASS (`kl=1.693e-9`), `[B]` `cuBLASLt kv=q8` PASS (`kl=1.274e-9`), `[C]` `ACME_CUDA_SPLITK=0 kv=q8` PASS (`kl=7.450e-8`), `[D]` **`8/8` `cuda_parity` PASS trong `6.51s`** (xác nhận vá dứt điểm race `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`, gồm **`test_cuda_hd128_q4km_wmma_fa2_and_swar_parity`** với 4-slot Batched CUDA Graphs + `2-row/warp` `mmq_small` và **`0` alloc decode**).
  - **Concurrent Serving `acme-engine serve --parallel 4` (`Qwen3-0.6B-Q4_K_M`, `kv=q8`, `0` lỗi / `0` `503`):**

| Concurrency | `v0.11.4` (`Agg tok/s` / `E2E p95`) | `v0.12.2` (`Agg tok/s` / `E2E p95`) | **`v0.12.3`** (`Agg tok/s` / `Req/s`) | **`v0.12.3`** `TTFT p50` / `TPOT p50` / `E2E p95` | Cải thiện vs `v0.12.2` / `v0.11.4` |
|---:|---:|---:|---:|---:|---|
| **`c=1`** | `241.2` / `273 ms` | `286.8` / `226.1 ms` | **`286.8` / `4.48`** | `8.2 ms` / **`3.39 ms`** (`p99 3.40`) / **`226.3 ms`** | `0.0%` / **`+18.9%`** |
| **`c=4`** | `221.3` / `1,399 ms` | `409.7` / `774.2 ms` | **`466.3` / `7.29`** | `17.4 ms` / **`6.37 ms`** / **`700.9 ms`** | **`+13.8%`** / **`+110.7%` (`2.11×`)** (`E2E p95 -49.9%`) |
| **`c=8`** | `246.4` / `2,183 ms` | `508.7` / `1,002.4 ms` | **`607.6` / `9.49`** | `236.0 ms` / **`6.31 ms`** (`p99 6.37`) / **`838.2 ms`** | **`+19.4%`** / **`+146.6%` (`2.47×`)** (`E2E p95 -61.6%`) |

  - **Single-stream & N-gram `Qwen3-0.6B-Q4_K_M` (`Cell 7` & `Cell 10A`):**

| Kịch bản (`Qwen3-0.6B-Q4_K_M`, Colab T4) | ACME `v0.12.3` (`pp / tg tok/s`) | `llama.cpp` CUDA (`pp / tg tok/s`) | Chênh lệch / Ghi chú |
|---|---:|---:|---|
| **`kv=q8` `pp512 / tg128`** *(Auto / `cuBLASLt` / No-Graphs)* | **`20,117.8 / 274.6`** · `19,694.5 / 291.4` · `19,576.2 /` **`291.7`** | `10,296.6 / 258.3` *(`-d 512`; `-d 0`: `285.4`)* | **Lần đầu `kv=q8 >20k` pp (`+95.4%`)**, **`+12.9%` `-d 512`**, **`+2.2%` `-d 0`** |
| **`kv=f16` `pp512 / tg128`** *(Auto)* | **`19,760.5 / 293.7`** | `11,507.5 / 288.1` *(`-d 0`; `-d 512`: `272.7`)* | **Kỷ lục decode đơn mới (`TPOT p50=3.39 / p99=3.61 ms`)**: **`+7.7%` `-d 512`**, **`+1.9%` `-d 0`** |
| **`kv=q8` `pp2048 / tg128`** *(Auto)* | **`16,945.4 / 254.3`** | `9,079.0 / 222.7` *(`-d 2048`; `-d 0`: `283.9`)* | **Kỷ lục `pp2048` mới**: **`+86.6%` pp**, **`+14.2%` `-d 2048`** (`TPOT p50=3.90 ms`) |
| **`--draft-ngram 3 K=4`** | **`19,134.5 / 525.9`** | `258.3` *(`-d 512`)* | **`+17.8%` vs `v0.12.2` (`446.3`)**, **`2.04×`**, `96.0%` accept |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** | **`19,229.4 / 583.0`** | `258.3` *(`-d 512`)* | **Kỷ lục N-gram mới (`2.26×`)**, **`+22.9%` vs `v0.12.2` (`474.3`)**, `89.7%` accept |
| **5-run `--runs 5` (`kv=q8`)** | **`287.9 ± 9.2 tok/s`** (`18,247.1 ± 2,849.2` pp) | — | `p50=19,455.7 / 291.1`, `max=19,927.4 / 294.2`, `TTFT 29.1 ± 5.7 ms`, `TPOT p50=3.40 ms` |

  - **Concurrent Serving `acme-engine serve --parallel 8` (`Qwen3-0.6B-Q4_K_M`, `kv=q8`, `24` req/mức, `0` lỗi / `0` `503`):**

| Concurrency | `Agg tok/s` / `Req/s` | `TTFT mean±std` (`p50 / p95 / p99 ms`) | `TPOT mean±std` (`p50 / p95 / p99 ms`) | `E2E p95 ms` | Cải thiện vs `v0.11.4` |
|---:|---:|---:|---:|---:|---|
| **`c=1`** | **`287.6` / `4.49`** | `10.0±1.0` (`9.7 / 11.7 / 13.6`) | `3.37±0.01` (`3.37 / 3.38 / 3.38`) | **`224.0`** | **`+19.2%`** |
| **`c=4`** | **`560.6` / `8.76`** | `40.3±69.7` (`17.8 / 188.1 / 280.0`) | `6.56±0.91` (`6.27 / 8.56 / 9.63`) | **`675.4`** | **`+153.3%` (`2.53×`)** |
| **`c=8`** | **`679.7` / `10.62`** | `72.6±122.1` (`21.2 / 349.3 / 451.5`) | `10.49±1.99` (`9.62 / 14.27 / 14.31`) | **`1,040.3`** | **`+175.9%` (`2.76×`)** |

---

### `v0.12.4` — Startup Batched Graph Pre-Warm, `DEFAULT_PREFILL_CHUNK = 512`, `Q6_K r4` (`16 rows/block`) & CI ABI Gate
- **Các thay đổi đã triển khai (`0` crate proc-macro, `0` dependency mới, `67/67` kernel CUDA, ABI giữ nguyên, `0` alloc decode):**
  1. **Pre-warm Batched CUDA Graphs (`B=2..=parallel.min(9)`) khi khởi động `serve` ([`src/gpu_cuda/session.rs`](../src/gpu_cuda/session.rs), [`src/gpu_backend.rs`](../src/gpu_backend.rs), [`src/model/forward.rs`](../src/model/forward.rs), [`src/server/scheduler.rs`](../src/server/scheduler.rs)):** Thêm `CudaSession::warm_batched_graphs` (re-export `warm_batched_cuda_graphs`) để capture & instantiate sẵn các graph `(b, kv_ty, with_argmax=true/false)` **không chạy kernel trên GPU** (KV cache từng slot vẫn nguyên vẹn, `kv_len == 0`) trước khi `init_tx.send(Ok(summary))` — loại bỏ spike `~260 ms` ở Wave 1 (`TTFT p99 = 280–451 ms`).
  2. **Tăng `DEFAULT_PREFILL_CHUNK` từ `128 → 512` ([`src/server/scheduler.rs`](../src/server/scheduler.rs)):** Khớp `-ub 512` của `llama-server`, giúp prompt `256–512` token prefill trọn 1 lượt thay vì xen kẽ nhiều chunk nhỏ với decode đang chạy.
  3. **Nâng cấp `acme_mmq_small_q6_k_dp4a` lên `4 rows/warp` (`16 rows/block`, `Q6_K r4`, [`cuda/mmq_dp4a.cu`](../cuda/mmq_dp4a.cu), [`src/gpu_cuda/device.rs`](../src/gpu_cuda/device.rs)):** Thêm `q6k_swar_lane_dot_row4_tok` và `q6k_small_row4_dot` (chỉ nạp `uint32_t` căn lề 4 byte an toàn `212 % 8 == 4`, `36` biến tích lũy scalar phẳng `a0..a8`, `b0..b8`, `c0..c8`, `d0..d8` tránh stack frame), cập nhật `mmq_small_rows_per_block(Q6_K) = 16`. Nhắm thẳng nút thắt `lm_head` `151,936 × 1,024` (`Q6_K`) cho cả `serve c=4/8` và `--draft-ngram` / `EAGLE-3`.
  4. **Cổng kiểm tra CUDA ABI & vệ sinh tài liệu trong CI ([`scripts/check_cuda_abi.py`](../scripts/check_cuda_abi.py), [`.github/workflows/ci.yml`](../.github/workflows/ci.yml)):** Tự động kiểm `BOM_FAIL=0`, `DUP_KERNELS=0`, `KERNELS_LOADED=67 KERNELS_DEFINED=67`, `ABI_FAIL=0`, `Q6_K_ALIGN_CHECK=OK` (gồm `q6k_*_row4*`), `LEGACY_HITS=0`, `VERSION_IN_NON_HISTORY_HEADERS=0` và tính hợp lệ JSON của notebook Colab trên mọi PR/push.
- **Kết quả đo thật trên Google Colab NVIDIA Tesla T4 (`b7623ed`, `ptxas -v`: `flash_attn.cu` `0 B stack frame / 0 B spill`, `17,920 B` smem, `218`/`217` regs):**
  - **Parity (`Cell 4`):** `[A]` `kv=f16` PASS (`kl=1.693e-9`), `[B]` `cuBLASLt kv=q8` PASS (`kl=1.274e-9`), `[C]` `ACME_CUDA_SPLITK=0 kv=q8` PASS (`kl=7.450e-8`), `[D]` **`8/8` `cuda_parity` PASS trong `6.08s`** (xác nhận `Q6_K r4` `16 rows/block` và pre-warm Batched CUDA Graphs đúng tuyệt đối, `0` alloc decode).
  - **Concurrent Serving `acme-engine serve --parallel 8 --ctx-size 16384` (`Qwen3-0.6B-Q4_K_M`, `kv=q8`, `24` req/mức, `0` lỗi / `0` `503`, `ready in 1.51s` gồm pre-warm graph):**

| Concurrency | `v0.11.4` (`Agg tok/s` / `E2E p95`) | `v0.12.3` (`Agg tok/s` / `TTFT p99` / `E2E p95`) | **`v0.12.4`** (`Agg tok/s` / `Req/s`) | **`v0.12.4`** `TTFT (p50/p95/p99)` / `TPOT (p50/p95/p99)` / `E2E p95` | Cải thiện vs `v0.12.3` / `v0.11.4` |
|---:|---:|---:|---:|---:|---|
| **`c=1`** | `241.2` / `273 ms` | `287.6` / `13.6 ms` / `224.0 ms` | **`278.5` / `4.35`** | `10.0 / 18.5 / 19.3 ms` · `3.43 / 3.56 / 3.57 ms` · `241.2 ms` | `-3.2%` / **`+15.5%`** |
| **`c=4`** | `221.3` / `1,399 ms` | `560.6` / `280.0 ms` / `675.4 ms` | **`605.8` / `9.47`** | `14.1 / 69.3 /` **`97.5 ms`** · **`6.26 / 6.94 / 7.20 ms`** · **`495.3 ms`** | **`+8.1%`** (`TTFT p99 -65.2%`) / **`+173.7%` (`2.74×`)** |
| **`c=8`** | `246.4` / `2,183 ms` | `679.7` / `451.5 ms` / `1,040.3 ms` | **`809.0` / `12.64`** | `25.2 / 138.7 /` **`169.7 ms`** · **`9.02 / 10.34 / 10.35 ms`** · **`740.5 ms`** | **`+19.0%`** (`TTFT p99 -62.4%`) / **`+228.3%` (`3.28×`)** (`E2E p95 -66.1%`) |

  - **Single-stream, N-gram & 5-run `Qwen3-0.6B-Q4_K_M` (`Cell 7` & `Cell 10A`):**

| Kịch bản (`Qwen3-0.6B-Q4_K_M`, Colab T4) | ACME `v0.12.4` (`pp / tg tok/s`) | `llama.cpp` CUDA (`pp / tg tok/s`) | Chênh lệch / Ghi chú |
|---|---:|---:|---|
| **`kv=q8` `pp512 / tg128`** *(Auto / `cuBLASLt` / No-Graphs / MMQ)* | **`19,645.8 / 292.6`** · `19,688.4 / 291.5` · `19,581.4 / 292.8` · `3,754.0 /` **`294.8`** | `10,158.6 / 284.2` *(`-d 0`)* · **`256.6`** *(`-d 512`)* | **`+93.4%` pp**, **`+14.0%` `-d 512`**, **`+3.0%` `-d 0`** (`MMQ TPOT p50=3.39 / p99=3.46 ms`) |
| **`kv=f16` `pp512 / tg128`** *(Auto)* | **`20,326.4 / 293.6`** | `11,454.9 / 285.9` *(`-d 0`)* · **`272.8`** *(`-d 512`)* | **Kỷ lục `pp512` mới (`+77.4%`)**, **`+7.6%` `-d 512`**, **`+2.7%` `-d 0`** (`TPOT p50=3.38 ms`) |
| **`kv=q8` `pp2048 / tg128`** *(Auto)* | **`16,647.8 / 253.5`** | `9,027.7 / 280.4` *(`-d 0`)* · **`222.8`** *(`-d 2048`)* | **`+84.4%` pp**, **`+13.8%` `-d 2048`** (`TPOT p50=3.92 ms`) |
| **`--draft-ngram 3 K=4`** | **`19,010.9 / 530.4`** | `256.6` *(`-d 512`)* | **`2.07×`**, `96.0%` accept (`+0.9%` vs `v0.12.3`) |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** | **`19,229.7 / 588.1`** | `256.6` *(`-d 512`)* | **Kỷ lục N-gram mới (`2.29×`)**, `89.7%` accept (`+0.9%` vs `v0.12.3`) |
| **5-run `--runs 5` (`kv=q8`)** | **`18,510.9 ± 1,512.0 / 287.2 ± 0.9`** | — | `p50=19,162.7 / 287.5`, `min=285.8`, `max=288.0`, `TTFT 28.1 ± 2.5 ms`, `TPOT 3.48 ± 0.11 ms` (`p50=3.45 ms`) |

---

### `v0.12.5` — Bảo mật GGUF/HTTP, Tự hạ `slot_ctx`, CI Shader/Lavapipe & `benchmarks/`
- **Xử lý dứt điểm các phát hiện review kỹ thuật:**
  1. **Chặn DoS metadata GGUF ([`src/model/config.rs`](../src/model/config.rs), [`src/model/weights.rs`](../src/model/weights.rs)):** Thêm trần an toàn (`MAX_MODEL_LAYERS=512`, `MAX_MODEL_DIM=131_072`, `MAX_MODEL_FFN_LEN=1_048_576`, `MAX_MODEL_HEADS=4_096`, `MAX_MODEL_HEAD_DIM=4_096`, `MAX_MODEL_VOCAB=4_194_304`, `MAX_MODEL_CTX=16_777_216`), kiểm tra tràn `head_count * head_dim`, và đối chiếu `g.tensors().len() >= n_layers * 9 + 2` trước `Vec::with_capacity`. Chặn hoàn toàn lỗi abort ~1 TB khi `block_count = 2147483647`.
  2. **Chống Slowloris bằng deadline tổng ([`src/server/http.rs`](../src/server/http.rs)):** Thay timeout theo từng lần đọc bằng `deadline = Instant::now() + read_timeout_ms`, cập nhật `set_read_timeout(remaining)` trước mỗi lần đọc header và từng chunk body, trả **`408 Request Timeout`** (`request_timeout`).
  3. **Tự động hạ `slot_ctx` cho model context nhỏ ([`src/server/scheduler.rs`](../src/server/scheduler.rs)):** Khi `total_ctx / parallel > model.cfg.n_ctx`, tự hạ `slot_ctx` xuống `model.cfg.n_ctx` kèm log cảnh báo để `acme-engine serve` mặc định chạy ngay trên model `ctx=512`.
  4. **Kiểm thử hồi quy ([`tests/server_hardening.rs`](../tests/server_hardening.rs)):** Thêm 3 test mới (`slowloris_trickle_bytes_hits_total_deadline_and_recovers`, `malicious_block_count_gguf_returns_error_without_abort`, `serve_defaults_start_cleanly_on_small_ctx_model`) và cập nhật kỳ vọng `408` cho `slow_client_hits_read_timeout_and_releases_worker`.
  5. **Siết chặt CI/Release & đồng bộ toolchain ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml), [`.github/workflows/release.yml`](../.github/workflows/release.yml), [`Dockerfile`](../Dockerfile)):** Đồng bộ `Dockerfile` lên `rust:1.97-slim-bookworm` khớp `rust-toolchain.toml`; thêm kiểm chứng compile `.comp → .spv` + `spirv-val` và smoke test Mesa Lavapipe Vulkan trên CI Linux; thêm bước chạy `cargo test --release --locked --lib --test server_hardening --test gguf_parse --test json` trước khi đóng gói release trên Linux/Windows.
  6. **Tài liệu & tái lập benchmark ([`benchmarks/README.md`](../benchmarks/README.md), [`benchmarks/v0.12.4_colab_t4_qwen3_0.6b.json`](../benchmarks/v0.12.4_colab_t4_qwen3_0.6b.json), [`README.md`](../README.md), [`README.vi.md`](../README.vi.md)):** Lưu trữ số liệu thô JSON `v0.12.4` kèm lệnh tái lập, bổ sung ghi chú trung thực so sánh CPU best-vs-best (`kv=f16`), và làm gọn phần ghi chú dưới bảng CUDA.

---

### `v0.12.6` — Giải mã suy đoán streaming theo từng vòng không chặn & vá CI
- **Xử lý dứt điểm phát hiện review #2 (speculative decoding chặn scheduler):**
  1. **Tách API `start_session` + `step_round` ([`src/speculative.rs`](../src/speculative.rs), [`src/eagle3.rs`](../src/eagle3.rs), [`src/lib.rs`](../src/lib.rs)):** Bổ sung `SpeculativeSessionState`, `PromptLookupSessionState` và `Eagle3SessionState` (tách riêng `bypass_remaining`, `low_accept_streak`, `bypass_window` theo từng slot để nhiều slot EAGLE-3 không ghi đè trạng thái nhau). Viết lại `generate()` của cả 3 runner thành vòng lặp mỏng gọi `start_session` + `step_round`.
  2. **Scheduler xen kẽ slot, stream thật & huỷ sớm ([`src/server/scheduler.rs`](../src/server/scheduler.rs)):** Thay toàn bộ 3 vòng chặn `runner.generate(...)` bằng 1 vòng thống nhất chạy đúng 1 round draft-verify mỗi tick cho từng slot đang `Decoding`. Cấp phát `draft_session` theo từng slot qua `Session::with_shared_slot` (dùng chung trọng số), tách hàm `emit_speculative_tokens` ghi nhận TTFT/TPOT thực tế theo từng round, kiểm tra `cancel_flag` và lỗi gửi `event_tx` ngay trong vòng phát token để dừng tức thì và trả slot về `Idle`.
  3. **Kiểm thử hồi quy ([`tests/server_hardening.rs`](../tests/server_hardening.rs)):** Thêm `speculative_ngram_streams_incrementally_and_honors_cancel` và `speculative_ngram_interleaves_concurrent_slots_without_blocking`.
- **Gộp các bản vá CI đã hợp nhất trên `main`:**
  - `7f630ca`: thay `coopmat<...> tiles[4] = {...}` bằng macro `STORE_TILE` trong 7 shader `src/gpu_vk/shaders/matmul_*_coopmat.comp` để qua `glslang 16.2.0` + `spirv-val 2026.1`.
  - `948d5a2`: thêm `catch_unwind` + `has_panic: AtomicBool` + chuyển tiếp `worker_panic` trong [`src/thread_pool.rs`](../src/thread_pool.rs), tránh worker chết âm thầm / deadlock trên Linux `--release`.

---

### `v0.13.0` — Gói vận hành Production Serving (Keep-Alive, Timeout `504`, NDJSON Logs & Soak Harness)
- **Xử lý chặng 1 các hạn chế vận hành serving (`0` crate mới, `0` proc-macro):**
  1. **HTTP/1.1 Keep-Alive chuẩn RFC 7230 ([`src/server/http.rs`](../src/server/http.rs)):** Giữ kết nối TCP dùng lại theo cờ `--keep-alive-timeout-ms` (mặc định `5000 ms`; `0` tắt) và `--keep-alive-max-requests` (mặc định `100`). Chờ byte đầu tiên theo lát cắt `100 ms` để dừng server nhanh và giữ nguyên deadline tổng chống Slowloris ngay khi có byte request kế tiếp. Trả `Connection: keep-alive` + `Keep-Alive: timeout=..., max=...` trên response non-streaming `Content-Length`; SSE vẫn giữ `Connection: close`.
  2. **Per-request inference timeout ([`src/server/scheduler.rs`](../src/server/scheduler.rs), [`src/server/routes.rs`](../src/server/routes.rs)):** Thêm `--request-timeout-ms` (mặc định `0` = không giới hạn), `GenerationRequest::deadline` và `StreamEvent::Timeout`. Khi quá hạn ở hàng đợi hoặc lúc đang sinh token, scheduler thu hồi slot ngay lập tức, trả HTTP **`504 Gateway Timeout`** (`inference_timeout`) hoặc SSE error + `[DONE]` và tăng `acme_requests_timed_out_total`.
  3. **Structured JSON logging ([`src/server/log.rs`](../src/server/log.rs), [`src/main.rs`](../src/main.rs)):** Thêm `ServerLogger` xuất NDJSON một dòng qua cờ `--log-json` (`server_start` và `http_request` kèm `request_id`, `method`, `path`, `status`, `stream`, `keep_alive`, `duration_ms`, `prompt_tokens`, `completion_tokens`, `finish_reason`, `error_code`), hoàn toàn không phụ thuộc crate ngoài.
  4. **Metrics mới ([`src/server/metrics.rs`](../src/server/metrics.rs)):** Bổ sung counter lock-free `acme_http_keepalive_requests_total` và `acme_requests_timed_out_total` trên `GET /metrics`.
  5. **Script kiểm thử tải bền & phát hiện rò rỉ ([`tools/soak_serve.py`](../tools/soak_serve.py)):** Viết bằng Python stdlib thuần, chạy tải hỗn hợp Keep-Alive + SSE + ngắt kết nối giữa chừng để theo dõi `slots_busy`, `connections_active`, error rate và mức tăng trưởng RSS theo thời gian.
  6. **Kiểm thử hồi quy ([`tests/server_hardening.rs`](../tests/server_hardening.rs)):** Thêm `http_keep_alive_reuses_connection_and_respects_max_requests`, `inference_request_timeout_returns_504_and_frees_slot`, và `structured_json_logging_emits_valid_ndjson_records` (`13/13` PASS).

---

### `v0.14.0` — SentencePiece BPE / Unigram Tokenizer & Pure NDJSON `--log-json`
- **Mở rộng phạm vi tokenizer chuẩn GGUF (`0` crate mới, `0` proc-macro):**
  1. **Module [`src/tokenizer/spm.rs`](../src/tokenizer/spm.rs):** Cài đặt **SentencePiece BPE O(N log N)** (`llama` / `spm`, `BinaryHeap` ưu tiên theo `score`) và **SentencePiece Unigram Viterbi** (`t5` / `unigram`), chuẩn hoá khoảng trắng `' ' → '▁'` (`add_space_prefix`), byte-fallback `<0x00>..<0xFF>` cho tiếng Việt/emoji và streaming `decode_one` không cắt đôi UTF-8.
  2. **Tích hợp liền mạch vào [`Bpe`](../src/tokenizer/bpe.rs) & XGrammar [`VocabTrie`](../src/grammar/trie.rs):** Hỗ trợ `tokenizer.ggml.model` ∈ `{gpt2, llama, spm, t5, unigram}`, đọc `tokenizer.ggml.scores`, `tokenizer.ggml.unknown_token_id`, `tokenizer.ggml.add_space_prefix`; bổ sung `<end_of_turn>` vào `stop_ids`/`is_stop`; tự loại `<unk>`/`unused`/`control` khỏi `VocabTrie`.
  3. **Log NDJSON thuần 100% ([`src/server/scheduler.rs`](../src/server/scheduler.rs), [`src/server/log.rs`](../src/server/log.rs), [`src/server/routes.rs`](../src/server/routes.rs)):** Chuyển cảnh báo tự hạ `slot_ctx` sang sự kiện JSON `{"event":"slot_ctx_clamped","level":"warn",...}` khi bật `--log-json` (không còn dòng plain text lẫn trên `stderr`).
  4. **Kiểm thử ([`src/tokenizer/spm.rs`](../src/tokenizer/spm.rs), [`tests/gguf_parse.rs`](../tests/gguf_parse.rs), [`tests/error_cases.rs`](../tests/error_cases.rs), [`tests/server_hardening.rs`](../tests/server_hardening.rs)):** Thêm 4 unit test SPM/Unigram + Grammar, test round-trip GGUF `llama`/`t5` (`Val::ArrF32`), cập nhật `case_16` sang `"unsupported_tok"`, và assert `slot_ctx_clamped` NDJSON.

---

### `v0.15.0` — Chat Template SentencePiece (`auto` / `llama2` / `mistral` / `gemma`) & Tách module lõi
- **Hoàn thiện trải nghiệm model SentencePiece và tách gọn 2 file lớn nhất ngoài SIMD (`0` crate mới, `0` proc-macro, giữ nguyên hành vi):**
  1. **Chat template chuẩn & tự nhận diện từ GGUF ([`src/tokenizer/template.rs`](../src/tokenizer/template.rs), [`src/tokenizer/bpe.rs`](../src/tokenizer/bpe.rs)):** Thêm `Template::Auto`, `Template::Llama2` (`<s>[INST] <<SYS>>...<</SYS>> ... [/INST] ... </s>`), `Template::Mistral` (`<s>[INST] ... [/INST]...</s>`), và `Template::Gemma` (`<bos><start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n`). Hàm `Template::detect_from_gguf` đọc `tokenizer.chat_template`, `general.architecture`, `tokenizer.ggml.model`, `general.name` và quét marker vocab (`<|im_start|>`, `<start_of_turn>`) mà không clone mảng vocab. Đặt `--template auto` làm mặc định cho `generate`, `chat`, `serve` và hiển thị ở `inspect`.
  2. **Tách `src/gpu_cuda/session.rs` → `src/gpu_cuda/session/` (6 module):** Tách file 4.490 dòng thành `mod.rs`, `kernels.rs`, `layer.rs`, `single.rs`, `eagle.rs`, `batched.rs` (giữ nguyên toàn bộ public API) và cập nhật [`scripts/check_cuda_abi.py`](../scripts/check_cuda_abi.py) kiểm toán toàn thư mục (`67/67` kernel, `ABI_FAIL=0`).
  3. **Tách `src/main.rs` → `src/main.rs` + `src/cli/` (6 module):** Thu gọn `src/main.rs` từ 2.908 dòng xuống bộ điều phối 51 dòng, tách `src/cli/{mod,options,generate,bench,inspect,tools}.rs`.
  4. **Kiểm thử ([`src/tokenizer/template.rs`](../src/tokenizer/template.rs), [`src/cli/options.rs`](../src/cli/options.rs), [`tests/gguf_parse.rs`](../tests/gguf_parse.rs), [`tests/server_hardening.rs`](../tests/server_hardening.rs)):** Thêm unit test render/detect `llama2`/`mistral`/`gemma`/`auto`, test parse cờ CLI, test tự nhận diện GGUF và test tích hợp `/v1/chat/completions` tự nhận diện Mistral.
- **Kết quả kiểm chứng thực tế trên Google Colab NVIDIA Tesla T4 (`acme-engine 0.15.0`, binary `5.0 MB`, `0 B` stack frame / `0 B` spill trên `flash_attn.cu` & `mmq_dp4a.cu`):**

| Hạng mục / Kịch bản | Kết quả | Ghi chú |
|---|---:|---|
| **`parity` (`MMQ kv=f16`, `cuBLASLt kv=q8`, `Split-K=0 kv=q8`)** | **3/3 PASS** | `MMQ kv=f16 logits 1-cos = 3.38e-10`, `top5 = 5/5` |
| **Bộ test phần cứng `cuda_parity` (`--release`)** | **`8/8` PASS (`6.40s`)** | Xác nhận 0 hồi quy sau khi tách `src/gpu_cuda/session/` thành 6 module |
| **Soak test CUDA 60s (`Qwen3-0.6B-Q4_K_M`, `--parallel 4 --log-json`)** | **`1,192` req (`0` lỗi, `0.00%`)** | `1,154` OK / `38` hủy / `741` Keep-Alive / `0` timeout · `P50/P95/P99 = 202.61/244.58/306.45 ms` · `slots_busy=0` · **`RSS +0.11%`** · **`1,204/1,204` dòng NDJSON hợp lệ** (`ready in 1.57s`) |
| **`Mistral-7B-Instruct-v0.3-Q4_K_M` (`pp512/tg128`, 3 lượt, `kv=q8`)** | **`1,409.0 ± 2.7 / 40.9 ± 0.1 tok/s`** | `TTFT 363.4 ± 0.7 ms`, `TPOT 24.45 ± 0.12 ms` (`p99 24.98 ms`), `kv=72.0 MB`, `rss=8,802 MB`; `inspect` nhận đúng `chat_template: mistral`, `0` tensor thiếu hỗ trợ; `generate` & `serve` `/v1/chat/completions` (`--template auto --llamacpp-layout`) trả HTTP `200` mạch lạc |

---

### `v0.16.0` — PagedAttention (`KV_BLOCK_SIZE = 16`), Chia sẻ Prefix xuyên slot & Preemption ẩn
- **Thay thế cách chia cứng `slot_ctx = total_ctx / parallel` bằng pool KV theo block vật lý dùng chung (`0` crate mới, `0` proc-macro):**
  1. **Bộ cấp phát block & băm chuỗi prefix ([`src/kv_paged.rs`](../src/kv_paged.rs)):** Block cố định `KV_BLOCK_SIZE = 16`, băm chuỗi 128-bit `BlockHash`, `SlotBlockTable` có `last_sealed_hash` (seal tăng dần O(1)), và `KvBlockAllocator` hỗ trợ `match_prefix`, `can_admit`, `pin_blocks`, `alloc_one`/`alloc_blocks`, `seal_block`, `release_blocks`, thu hồi LRU và `truncate_blocks`.
  2. **Pool KV paged trên CPU & Flash-Attention ([`src/kv_cache.rs`](../src/kv_cache.rs), [`src/ops/flash_attn.rs`](../src/ops/flash_attn.rs), [`src/model/layer.rs`](../src/model/layer.rs), [`src/model/forward.rs`](../src/model/forward.rs)):** Thêm `CpuPagedKvPool` (`Arc<RwLock<KvCache>>`), `flash_attention_decode_paged` / `flash_attention_prefill_paged` (`F32`/`F16`/`Q8`, khớp bit-exact với KV liền kề), `forward_layer*_paged`, và bộ API `Session` (`with_paged_cpu_pool`, `with_paged_pool`, `with_shared_paged_slot`, `is_paged_kv`, `paged_pool_blocks`, `set_paged_block_table`, `set_paged_pos`).
  3. **4 kernel CUDA paged mới (`67 → 71`) & Batched CUDA Graphs ([`cuda/common.cuh`](../cuda/common.cuh), [`cuda/ops.cu`](../cuda/ops.cu), [`cuda/flash_attn.cu`](../cuda/flash_attn.cu), [`src/gpu_cuda/`](../src/gpu_cuda/)):** Thêm `AcmePagedSlotDesc` (32 B), `CudaKvPool`, `acme_qk_norm_rope_kv_append_paged` (27 tham số), `acme_qk_norm_rope_kv_append_paged_batched` (23 tham số), `acme_flash_attn_prefill_paged` (17 tham số) và `acme_flash_attn_decode_splitk_part_paged_batched` (17 tham số). Buffer bảng block địa chỉ cố định giúp Batched CUDA Graphs (`B=2..9`, khóa `(b, kv_ty, with_argmax, is_paged)`) tương thích trực tiếp với paged KV. Đã cập nhật [`scripts/check_cuda_abi.py`](../scripts/check_cuda_abi.py) (`71/71`, `ABI_FAIL=0`).
  4. **Scheduler, CLI & Prometheus ([`src/server/scheduler.rs`](../src/server/scheduler.rs), [`src/server/metrics.rs`](../src/server/metrics.rs), [`src/server/routes.rs`](../src/server/routes.rs), [`src/cli/options.rs`](../src/cli/options.rs), [`src/cli/generate.rs`](../src/cli/generate.rs)):** Bật mặc định `--kv-paged` (tắt bằng `--no-kv-paged`, tự fallback cho `kvbits`/`shift`/speculative/Vulkan/`wgpu`), chia sẻ prefix xuyên slot (cả block đang active lẫn LRU), kiểm soát admission, preemption ẩn khi pool cạn (giữ nguyên token SSE đã stream, không lặp), và 4 metric Prometheus: `acme_kv_blocks_total`, `acme_kv_blocks_used`, `acme_kv_blocks_cached_prefix`, `acme_kv_preemptions_total`.
  5. **Kiểm thử ([`tests/paged_kv.rs`](../tests/paged_kv.rs), [`tests/cuda_parity.rs`](../tests/cuda_parity.rs)):** Thêm 4 test tích hợp CPU/server (khớp bit-exact trên block xáo trộn `F32`/`F16`/`Q8`, chia sẻ prefix xuyên slot + metric, prompt dài vượt `total_ctx / parallel`, và khôi phục preemption trên pool chặt 4 block khớp baseline greedy từng ký tự) cùng test CUDA #9 `test_cuda_paged_attention_parity_and_batched_graphs` (`#[cfg(feature = "gpu-cuda")]`, chờ chạy xác thực trên Colab T4).

---

### `v0.16.1` — Bản vá: Sửa `kv_pos` trong `cuda/ops.cu` & Suite kiểm chứng PagedAttention Colab T4
- **Khắc phục lỗi biên dịch `nvcc` ở Release `v0.16.0` (`53258362409`) và bổ sung kịch bản kiểm chứng PagedAttention trên Tesla T4:**
  1. **Hotfix CUDA ([`cuda/ops.cu`](../cuda/ops.cu)):** Đổi lại `pos → kv_pos` tại dòng `541` và `560` trong `qk_norm_rope_kv_append_impl` (giữ nguyên `pos` ở hai kernel packed tại dòng `956, 975, 1208, 1227`).
  2. **Guard kiểm toán tĩnh ([`scripts/check_cuda_abi.py`](../scripts/check_cuda_abi.py)):** Thêm `OPS_KV_POS_CHECK` khóa chặt `qk_norm_rope_kv_append_impl` không dùng `n_ctx + pos` và hai kernel packed không dùng `kv_pos` (`71/71`, `ABI_FAIL=0`, `AUDIT_OVERALL=PASS`).
  3. **Notebook Colab T4 ([`notebooks/acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb)):** Mở rộng báo cáo `ptxas -v` ở Cell 3 cho các kernel paged mới (`flash_attn.cu` & `ops.cu`) và thêm **Section 12** so sánh `--kv-paged` vs `--no-kv-paged` (`--parallel 8`), kiểm tra dynamic long context (`> 1024` token) + chia sẻ prefix xuyên slot, và khôi phục preemption trên pool 8 block CUDA (`exact_match`, `0` block rò rỉ).
- **Kết quả kiểm chứng thực tế trên Google Colab NVIDIA Tesla T4 `v0.16.1` (binary `5.3 MB`, CI `53261025817` & Release `53261031845` xanh 100%):**

| Kernel / Kiểm thử (`sm_75`) | Kết quả | Regs / SMEM / Spill |
|---|---:|---:|
| `acme_flash_attn_decode_splitk_part_paged_batched` | PASS | `56` regs · `4.128 B` smem · **`0 B` stack / `0 B` spill** |
| `acme_flash_attn_prefill_paged` | PASS | `179` regs · `17.920 B` smem · **`0 B` stack / `0 B` spill** |
| `acme_qk_norm_rope_kv_append_paged_batched` | PASS | `55` regs · `4.096 B` smem · **`0 B` stack / `0 B` spill** |
| `acme_qk_norm_rope_kv_append_paged` | PASS | `54` regs · `4.096 B` smem · **`0 B` stack / `0 B` spill** |
| `parity` (`[A]/[B]/[C]`) | **3/3 PASS** | `MMQ kv=f16`, `cuBLASLt kv=q8`, `Split-K=0 kv=q8` |
| `cuda_parity` (`--release`) | `8/9` PASS | Test #9 lộ lỗi nhánh generic `t_base = blockIdx.y * 4u` (đã vá ở `v0.16.2`) |

---

### `v0.16.2` — Bản vá: Chỉ số dòng prefill CUDA PagedAttention & upload descriptor `batch=1`
- **Khắc phục triệt để 2 lỗi biên của PagedAttention CUDA phát hiện từ lượt chạy Colab T4 `v0.16.1`:**
  1. **Chỉ số dòng nhánh generic paged prefill ([`cuda/flash_attn.cu`](../cuda/flash_attn.cu)):** Đổi `const uint32_t t_base = blockIdx.y * 4u;` sang `const uint32_t t_base = blockIdx.y * blockDim.y;` trong `acme_flash_attn_prefill_paged` cho khớp cấu hình launch `(32, 8, 1)` tại `src/gpu_cuda/session/layer.rs` với `head_dim != 64/128` (vá lỗi `test_cuda_paged_attention_parity_and_batched_graphs`: `cos=0.999609, max_abs=0.1214` trên `selftest` `head_dim = 8` do bỏ sót dòng `24..35`).
  2. **Upload `paged_slot_desc_dev` cho `batch == 1` non-graph ([`src/gpu_cuda/session/single.rs`](../src/gpu_cuda/session/single.rs)):** Tự động gọi `self.upload_paged_slot_desc(start_pos)?` ngay đầu `CudaSession::run_forward_internal` khi `batch == 1 && !use_dev_meta && self.is_paged()`, đảm bảo prefill 1 token, phần đuôi chunked prefill 1 token và suffix 1 token sau prefix-cache hit luôn truyền đúng `block_table_ptr`/`pos` cho `acme_flash_attn_decode_splitk_part_paged_batched` (bỏ 4 lời gọi trùng lặp ở `step_gpu`, `step_gpu_topk`, `trace_step_gpu`, `trace_step_token_gpu`; đường CUDA Graph vẫn giữ ở `update_graph_meta`).
  3. **Guard tĩnh & mở rộng test parity ([`scripts/check_cuda_abi.py`](../scripts/check_cuda_abi.py), [`tests/cuda_parity.rs`](../tests/cuda_parity.rs)):** Thêm `PAGED_PREFILL_TBASE_CHECK` (bắt buộc `blockIdx.y * blockDim.y`, cấm `blockIdx.y * 4u` trong `acme_flash_attn_prefill_paged`) và bổ sung vào `test_cuda_paged_attention_parity_and_batched_graphs` bài kiểm tra prefill paged 1 token trên slot mới (`p2`, trước mọi `step()`) cùng prefill tiếp nối 1 token đa block (`p0` tại `pos = 36`).

---

### `v0.16.3` — Bản vá: Xóa deadlock warp & xung đột union SMEM trong PagedAttention WMMA FA2
- **Khắc phục lỗi treo 21 phút ở Cell 12 trên Colab Tesla T4 (`Qwen3-0.6B`, `head_dim = 128`) và gia cố kernel WMMA paged prefill:**
  1. **Deadlock warp trên GPU khi `batch` lẻ ([`cuda/flash_attn.cu`](../cuda/flash_attn.cu)):** Thay epilogue có điều kiện `if (gt < batch) { __shfl_sync(ACME_FULL_WARP_MASK, inv_l, rr * 2u); ... }` trong `flash_attn_prefill_wmma_paged` (khi `batch` lẻ làm lane `0..15` kẹt vĩnh viễn ở `SHFL.SYNC` còn lane `16..31` kẹt ở `__syncwarp()`) bằng epilogue `float4` bank-free (`stride = 20u`, giữ `inv_l` theo từng lane, `0` `__shfl_sync`).
  2. **Chống ghi đè union SMEM & bổ sung barrier rescale ([`cuda/flash_attn.cu`](../cuda/flash_attn.cu)):** Đồng bộ theo mẫu `flash_attn_prefill_wmma` non-paged đã kiểm chứng: ghi `accS0`/`accS1` vô điều kiện + `__syncwarp()`, nạp `sWork[sg].sS` bằng `float4` vào thanh ghi `v[16]` + `__syncwarp()` trước khi ghi `sWork[sg].sP` (online softmax log2/exp2 có nhánh `all_causal`), và đặt đủ `__syncwarp()` quanh mỗi lần tái sử dụng `sP`/`sS` khi rescale 2 tile (`td += 2u`).
  3. **Guard tĩnh & test phần cứng `head_dim = 128` batch lẻ ([`scripts/check_cuda_abi.py`](../scripts/check_cuda_abi.py), [`tests/cuda_parity.rs`](../tests/cuda_parity.rs)):** Thêm `PAGED_WMMA_SYNC_CHECK` (cấm `__shfl_sync` và `if (gt < batch)` trong `flash_attn_prefill_wmma_paged`, bắt buộc `const float4* s_row4`) và thêm test #10 `test_cuda_paged_attention_wmma_hd128_odd_batch_parity` (`head_dim = 128`, prefill lẻ `35` token, `24` token, prefill mới `1` token, prefill tiếp nối `1` token tại `pos = 35`, decode đơn và `B=2` Batched CUDA Graphs trên cả `F32`/`F16`/`Q8`).
- **Kết quả kiểm chứng thực tế trên Google Colab NVIDIA Tesla T4 `v0.16.3` (`fafc6e4`, CI [`53268119297`](https://github.com/acmeai-vn/acme-engine/actions/runs/53268119297) & Release [`53268124878`](https://github.com/acmeai-vn/acme-engine/actions/runs/53268124878) xanh 100%):**

| Hạng mục / Kịch bản (`Qwen3-0.6B-Q4_K_M`, `kv=q8`) | `kv-paged=ON` | `kv-paged=OFF` | Ghi chú |
|---|---:|---:|---|
| **`parity` (`[A]/[B]/[C]`)** | **3/3 PASS** | — | `MMQ kv=f16 logits 1-cos = 3.38e-10`, `top5=5/5` |
| **`cuda_parity` (`--release`)** | **`10/10` PASS (`12.28s`)** | — | Gồm cả `head_dim=8` (#9) & `head_dim=128` lẻ `35` tok (#10) |
| **`[A]` Serve `c=1` (`--parallel 8`, `ctx=16384`)** | **`234.2 tok/s`** (`TTFT p95 48.8 ms`, `TPOT p95 3.62 ms`) | `287.4 tok/s` (`8.5 ms`, `3.41 ms`) | `-18.5%` (prefill paged chưa fuse + Split-K paged 1-head) |
| **`[A]` Serve `c=4`** | **`457.7 tok/s`** (`TTFT p95 145.3 ms`, `TPOT p95 8.07 ms`) | `611.0 tok/s` (`68.9 ms`, `6.89 ms`) | `-25.1%` |
| **`[A]` Serve `c=8`** | **`562.3 tok/s`** (`TTFT p95 343.1 ms`, `TPOT p95 13.28 ms`) | `799.4 tok/s` (`131.7 ms`, `10.27 ms`) | `-29.7%`, `ready in 2.02s` vs `1.51s` |
| **`[A]` Prefix cache hits (`74` req)** | **`73/74` (`98.6%`, `22.192` tok, `315` blocks)** | `66/74` (`89.2%`, `20.724` tok) | Chia sẻ xuyên slot, `kv_blocks_used=0`, `preemptions=0` |
| **`[B]` Dynamic long context (`--parallel 4`, `ctx=4096`)** | **HTTP `200`, `1.548` tok** | bị chặn (`1.024`/slot) | Phá trần chia cứng `4096 / 4 = 1024` |
| **`[B]` Chia sẻ prefix đồng thời 4 slot** | **HTTP `200×4`, `3` hits / `1.536` tok** | — | `kv_blocks_used=0` |
| **`[C]` Preemption pool chặt CUDA (`8` block, `A=54, B=57`)** | **HTTP `(200, 200)`, `preemptions=1`** | — | **`exact_match_A=True, exact_match_B=True`**, `kv_blocks_used=0` |

---

### `v0.16.4` — Tối ưu: Fused QKV/Direct-F16 Paged Prefill, `Auto >= 10` `cuBLASLt` & Split-K Paged 2-Head GQA
- **Thu hẹp khoảng cách `-18.5%..-29.7%` giữa `--kv-paged` và `--no-kv-paged` trên T4 `v0.16.3` (`71 → 74` kernel, `0` phá ABI):**
  1. **Fused QKV & Direct-F16 cho prefill paged ([`cuda/ops.cu`](../cuda/ops.cu), [`cuda/flash_attn.cu`](../cuda/flash_attn.cu), [`src/gpu_cuda/session/layer.rs`](../src/gpu_cuda/session/layer.rs)):** Tách `qk_norm_rope_kv_append_packed_impl` và `qk_norm_rope_kv_append_packed_f16_impl` (phân tách `rope_pos`/`kv_pos`), thêm **`acme_qk_norm_rope_kv_append_packed_paged`** (`24` tham số) và **`acme_qk_norm_rope_kv_append_packed_f16_paged`** (`25` tham số), template hóa `flash_attn_prefill_wmma_paged<OUT_F16, HEAD_DIM>` và thêm **`acme_flash_attn_prefill_paged_f16`** (`18` tham số). Mở khóa cả `fused_qkv_ok` lẫn `use_fa_f16` khi `is_paged`.
  2. **Hạ ngưỡng `Auto` `cuBLASLt` xuống `batch >= 10` ([`src/gpu_cuda/session/kernels.rs`](../src/gpu_cuda/session/kernels.rs), [`src/gpu_cuda/session/mod.rs`](../src/gpu_cuda/session/mod.rs)):** Đổi `CudaPrefillMode::Auto` từ `batch >= 64` sang `batch >= 10` (`2..=9` vẫn dùng `mmq_small`) và pre-warm heuristic `cuBLASLt` tại `m = 16` (`[16, 512, batch_cap]`), loại bỏ nút thắt tile `BM=64` trên các suffix `10..16` token sau prefix hit (`c=1 TTFT p95 = 48.8 ms` ở `v0.16.3`).
  3. **Split-K paged decode 2-head GQA ([`cuda/flash_attn.cu`](../cuda/flash_attn.cu)):** Nâng `acme_flash_attn_decode_splitk_part_paged_batched` (`Q8` `dp4a` và `F16` `uint2` `head_dim = 128`) lên vòng lặp 2-head `g += 2u`, unroll `2×` `p`/`p+4` và tái sử dụng `block_table` trong block 16 token (`b0`/`b1` khi `(p & 15) < 12`), giảm một nửa băng thông đọc KV cho `group_sz >= 2`.
  4. **Kiểm toán ABI tĩnh & Colab Cell 3 ([`scripts/check_cuda_abi.py`](../scripts/check_cuda_abi.py), [`notebooks/acme_engine_cuda_colab.ipynb`](../notebooks/acme_engine_cuda_colab.ipynb)):** Nâng kiểm toán lên `74/74` kernel (`ABI_FAIL=0`), mở rộng `OPS_KV_POS_CHECK` cho cả 3 helper `*_impl`, siết `PAGED_WMMA_SYNC_CHECK` đúng vùng epilogue và bổ sung 2 kernel packed paged mới vào báo cáo `ptxas -v` ở Cell 3.
