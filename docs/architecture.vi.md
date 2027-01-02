<p align="center">
  <a href="architecture.md">English</a> | <a href="architecture.vi.md">Tiếng Việt</a>
</p>

# Kiến trúc Thiết kế — ACME Engine

| Trường | Giá trị |
|---|---|
| Tên sản phẩm | **ACME Engine** (`acme-engine`) |
| Giấy phép | **`AGPL-3.0-only`** ([`LICENSE`](../LICENSE)) |
| Toolchain tối thiểu | Rust **`1.89+`** ([`rust-toolchain.toml`](../rust-toolchain.toml), Edition 2021) |
| Phụ thuộc mặc định, CUDA & Vulkan | **0 crate proc-macro** (`memmap2`, `half`; **`gpu-cuda = []` 0 crate thêm**; `ash` nạp động khi bật `gpu-vulkan`) |
| Mục tiêu | Engine suy luận LLM GGUF tự chủ, gọn nhẹ, tốc độ cao trên CPU (`AVX-512 VNNI`), **Native CUDA `sm_75+`** (`6` `.cu` / `71` kernel, PagedAttention), **Native Vulkan 1.3** (`56` SPIR-V) và fallback **`wgpu`** (`35` WGSL) |
| Tài liệu liên quan | [Sổ tay kỹ thuật](manual.vi.md) · [Lịch sử phiên bản](changelog.vi.md) · [Tiêu chuẩn code](../CODING_STANDARDS.md) · [README (VI)](../README.vi.md) |
| Đặc tả từng phiên bản (lưu trữ) | [`B-v0`](specs/B-v0-spec.md) · [`B-v1`](specs/B-v1-spec.md) · [`B-v2`](specs/B-v2-spec.md) · [`B-v3`](specs/B-v3-spec.md) · [`B-v4`](specs/B-v4-spec.md) · [`B-v5`](specs/B-v5-spec.md) · [`B-v6`](specs/B-v6-spec.md) · [`B-v7`](specs/B-v7-spec.md) · [`B-ilp-quant`](specs/B-ilp-quant-spec.md) |

---

## 0. Nguyên tắc thiết kế

1. **Đo trước, tối ưu sau.** Mọi thay đổi hiệu năng đều được đo lường và lưu vết trước/sau (`bench/results.csv`, `acme-engine profile-kernels`).
2. **Đúng trước, nhanh sau.** `scalar` / CPU là oracle chuẩn; mọi kernel SIMD, shader Vulkan/`wgpu`, lượng tử hóa hay giải mã suy đoán phải vượt qua kiểm chứng số học từng tầng (`acme-engine parity`).
3. **Decode bị nghẽn bởi băng thông bộ nhớ**, không phải FLOPs; **Prefill bị nghẽn bởi tính toán ma trận**.
4. **Đơn giản thắng phức tạp.** Với mô hình dense nhỏ–vừa (`64M–3B`), thiết kế phẳng, không abstraction rườm rà luôn nhanh và dễ bảo trì hơn.
5. **Tối thiểu phụ thuộc & 0 proc-macro.** Bản mặc định chỉ dùng `memmap2 = "=0.9.5"` và `half = "=2.4.1"`. Bản `--features gpu-vulkan` chỉ thêm `ash = "=0.38.0"` (nạp động `vulkan-1.dll` / `libvulkan.so.1`, không cần Vulkan SDK C), và `--features gpu-cuda` không thêm crate nào (`0` proc-macro). Toàn bộ `ThreadPool`, `Bpe`, `ChaCha20Rng`, `AppError`, CLI, JSON RFC 8259, HTTP/1.1 + SSE (bounded worker pool), `XGrammar`, `KVBits`, `EAGLE-3` và `NumericBridge` đều tự viết bằng Rust. Mọi `unsafe` bị cô lập chặt trong `src/gpu_vk/`, `src/gpu_cuda/`, `src/ops/simd/`, `mmap` prefetch, `ThreadPool` và đọc RSS.

---

## 1. Nguyên lý hiệu năng — Prefill vs Decode

### 1.1 Bài toán băng thông của decode

Ở mỗi bước sinh 1 token (`B = 1`), engine phải **đọc lại toàn bộ trọng số mô hình một lần**:

```text
Model 78M ở Q4   ≈ 43 MB trọng số
RAM laptop       ≈ 20 GB/s băng thông thực tế
Trần lý thuyết   ≈ 20 GB/s ÷ 43 MB ≈ 460 token/giây
```

Không engine nào vượt được trần vật lý này trên cùng phần cứng nếu vẫn giải mã tuần tự từng token. Ba hệ quả trực tiếp:

| Hệ quả | Ý nghĩa thực tế |
|---|---|
| **Lượng tử hóa là đòn bẩy số 1** | `Q4` giảm ~4× lượng byte phải đọc → decode nhanh gần ~4× |
| **Bố cục bộ nhớ (layout) quan trọng hơn thuật toán** | Repack `W4`/`W8` trên CPU và `uvec4` 8-block trên GPU giúp nạp liền mạch, tránh `gather` |
| **Giải mã suy đoán phá vỡ trần băng thông** | `EAGLE-3` GPU và `--draft-ngram` kiểm chứng nhiều token trong 1 lượt đọc trọng số, đẩy tốc độ vượt `1.5×–4×` trần decode đơn |

### 1.2 Khác biệt giữa Prefill, Decode và Small-Batch Verify

| Giai đoạn | Kích thước lô (`B`) | Nút thắt | Kernel tương ứng trên Native Vulkan 1.3 |
|---|---:|---|---|
| **Prefill** | `B >= 10` (mặc định chunk `512`) | **Tính toán ma trận (FLOPs)** | `matmul_*_coopmat_128` (`BM=128, BN=64`, `f16x2` LDS) |
| **Small-Batch Verify** | `2 <= B <= 9` | **Cân bằng băng thông & độ trễ** | `mmq_small_{q4_k,q6_k,q4_0,q8_0}_dp4a` (`B_TILE=9`, `0` shared mem, `0` spill) |
| **Decode** | `B = 1` | **Băng thông bộ nhớ** | `matvec_*_dp4a` (Wave32 `16`-row/WG, `Q8_1` activation, `MUL_MAT_ADD`) |

---

## 2. Định dạng model & Lượng tử hóa

Engine dùng **GGUF v2/v3** đọc zero-copy qua `mmap` (cùng hai sidecar nhị phân chuyên dụng là `MMKV` v1 cho `KVBits` và `MMEG` v1 cho `EAGLE-3`):

```text
GGUF header
├── metadata: kiến trúc (qwen3/llama/minimind), n_layers, d_model, n_heads, n_kv_heads, rope_theta, vocab...
├── tokenizer: danh sách token + merges (Byte-level BPE GPT-2)
└── tensors: trọng số ánh xạ trực tiếp từ mmap
```

### 2.1 Tập kiểu lượng tử hóa được hỗ trợ

| Kiểu | Bit / trọng số | Vai trò & tối ưu đặc thù |
|---|---:|---|
| **`F32`** | `32.0` | Chuẩn đối chiếu oracle, luôn giữ cho `*_norm.weight` và tensor 1D |
| **`F16`** | `16.0` | Chuẩn bán chính xác, embedding/head chất lượng cao |
| **`Q8_0`** | `8.5` | Gần như không mất chất lượng; gói `8-block uvec4` (`272 B / 256 pt`) trên Vulkan |
| **`Q5_0`** | `5.5` | Điểm trung gian Pareto giữa `Q4` và `Q6_K` cho kế hoạch ILP |
| **`Q4_0`** | `4.5` | Tốc độ giải nén cao; gói `8-block uvec4` (`144 B / 256 pt`) trên Vulkan |
| **`IQ4_NL`** | `4.5` | Bảng tra phi tuyến 16 tâm cho các tầng nhạy sai số ở mức 4.5 bit |
| **`Q4_K` / `Q4_K_M`** | `~4.5` | Super-block `QK_K=256`; điểm ngọt mặc định cho tốc độ & chất lượng |
| **`Q6_K`** | `~6.6` | Gần như không mất chất lượng; gói `8-block 105×uvec4` không byte rác (`-6.25%` VRAM trên Vulkan) |

Ngoài lượng tử hóa cố định (`acme-engine quantize --type ...`), bộ công cụ offline trong [`tools/ilp_quant/`](../tools/ilp_quant/) kết hợp `acme-engine profile-kernels` và `--plan plan.json` thực hiện **True-Fisher ILP hai ràng buộc** (`dung lượng` × `độ trễ thực đo`) kèm bù lỗi **`AquaPIC`** (`compensate_aquapic.py`) với `0` chi phí runtime.

---

## 3. Lộ trình tiến hóa

| Phiên bản | Nội dung chính | Cột mốc (`Qwen3-0.6B` / `MiniMind-3`) | Trạng thái |
|---|---|---|---|
| **`v0.0.0` (`v0`)** ([spec](specs/B-v0-spec.md)) | Đọc GGUF zero-copy, `F32`/`F16`, forward pass chuẩn PyTorch, KV cache, sampling, CLI | Logits trùng PyTorch (`< 1e-4`); `1.5 / 1.4 tok/s` (`1T scalar`) | Xong |
| **`v0.1.0` (`v1`)** ([spec](specs/B-v1-spec.md)) | `Q8_0`/`Q4_0`, `AVX2`/`NEON`, `ThreadPool` tất định, `quantize` | `45.6 / 33.3 tok/s` (`8T avx2`), `MiniMind-3` `268.8 tok/s` | Xong |
| **`v0.2.0` (`v2`)** ([spec](specs/B-v2-spec.md)) | `Q4_K_M`/`Q6_K`, `AVX-512 VNNI`, Flash-Attention CPU, KV `f16`/`q8` + `shift`, `0`-alloc decode | `167.4 / 26.4 tok/s` (`474 MB` RSS) | Xong |
| **`v0.3.0` (`v3`)** ([spec](specs/B-v3-spec.md)) | Backend `wgpu` (`Vulkan`/`DX12`/`Metal`), shader `WGSL`, Hybrid & Full-GPU | `474.0 / 51.5 tok/s` (prefill `2.83×` CPU) | Xong |
| **`v0.4.0` (`v4`)** ([spec](specs/B-v4-spec.md)) | HTTP/1.1 + SSE OpenAI server, Grammar/GBNF/`VocabTrie`, Tool Calling, Speculative, Continuous Batching | Prefix Cache `-76.2%` TTFT; 4-slot `1.49×` | Xong |
| **`v0.5.0` (`v5`)** ([spec](specs/B-v5-spec.md)) | `Repacked4x4` fused `QKV`/`GateUp`, `KV Q8_G`, 1-submit `wgpu` | CPU `q8` **`63.5 tok/s`** (**`+71.7%` vs `llama.cpp`**) | Xong |
| **`v0.6.0`–`v0.6.1` (`v6`)** ([spec](specs/B-v6-spec.md)) | VNNI 512-bit, `Repacked8x8`, Split-K `wgpu`, dynamic stealing, GQA KV-sharing, L1D `MT=8` | CPU `q8` `61.7` (`+83.4%` vs `llama.cpp`), `wgpu` `792.9 / 71.6`, load nhanh `2.6×` | Xong |
| **`v0.7.0`–`v0.7.1` (`v7`)** ([spec](specs/B-v7-spec.md)) | **Native Vulkan 1.3** (`ash`, `coopmat_128` `128×64`, `uvec4` 8-block, `dp4a`, fused RoPE/KV) | **`2428.2 / 76.3 tok/s`** (prefill **`+2.0%` vs `llama.cpp`**, `3.01×` `wgpu`) | Xong |
| **`v0.7.2`–`v0.8.0`** ([spec](specs/B-ilp-quant-spec.md)) | True-Fisher ILP (`Q5_0`, `IQ4_NL`, `profile-kernels`, `--plan`, `ppl`), **`AquaPIC`**, Stage 2 kernels, **`KVBits`** (`MMKV` v1) | `ilp-fast+AquaPIC` **`82.6 tok/s`** (PPL `96.21`); `KVBits r=64` nén **`57.3×`** (`4.4 MB`) | Xong |
| **`v0.8.1`–`v0.8.2`** | `Q6_K` `105×uvec4` zero-pad, `kv=f16` zero-conv FA, **`KVBits` Split-K `dp4a` `f16x2` coalesced** | `Q4_K_M q8` **`2432.9 / 80.7`**, `ilp-fast+AquaPIC` **`84.8`**, `KVBits` decode nhanh **`2.29×–4.46×`** | Xong |
| **`v0.8.3`** | **`XGrammar`** adaptive token mask cache, server `GrammarCache`, Vulkan GPU Masked Top-K | `compute_mask` `6.083 →` **`0.014 ms/tok`** (`435×`); JSON Schema **`82.68 tok/s`** | Xong |
| **`v0.8.4`** | **`NumericBridge`** (`acme-engine parity`) trace từng tầng & auto-bisect chéo backend | Khoanh vùng gốc rễ nhiễu `Q8_G` `L0` trên `Qwen3` (`0` overhead đường nóng) | Xong |
| **`v0.9.0`** | Speculative v2: Vulkan 1-submit `VkVerifyBuffers`, **Prompt Lookup N-gram** (`--draft-ngram`), vá `flash_attn_prefill_coopmat` RDNA3 | `--draft-ngram 3` `220.7 tok/s` (`bench`), `247.0 tok/s` (repeat `100%`) | Xong |
| **`v0.9.1`** | Sidecar **EAGLE-3** 1 tầng (`LlamaForCausalLMEagle3` / `MMEG` v1), 3-layer Vulkan feature tap, HF converter & Colab trainer | `F16` **`35.8 tok/s`** (`+30%`); `Q4_K_M` `61.3%` accept (`K=8`) | Xong |
| **`v0.9.2`** | **`VkEagleDraft`** chạy toàn bộ trên Vulkan (`Q8_0`/`Q4_0`), **GPU Verify Batch Argmax** (`B × 8 B`), **Auto-Bypass** (`K=0`) | Draft `10.3 →` **`1.63 ms/tok`** (`6.3×`); `Q4_K_M` `103.4`, `F16` **`77.4 tok/s`** (`2.94×`) | Xong |
| **`v0.9.3`** | **Small-Batch `dp4a` Verify** (`mmq_small_{q4_k,q6_k,q4_0,q8_0}_dp4a`, `B_TILE=9`, **`56` SPIR-V**) | `bench ngram` **`320.7 tok/s`** (`4.05×`), `EAGLE-3 Q4_K_M` **`131.1 tok/s`** (`1.53×`) | Xong |
| **`v0.10.0`–`v0.10.10`** | Zero-dep **Native CUDA (`sm_75+`)** (`gpu-cuda = []`, `6` `.cu` / `63` kernel: zero-stack-frame LPT bank-free WMMA FA2 w/ direct FP16 `Q`/`O`, FP16 `QKV`/`Gate+Up` `cuBLASLt`, phần cứng `F2FP`, bảng `f64` RoPE precomputed, `Q6_K` 4-row/warp `lm_head`, Split-K-16 Flash-Decoding, WMMA MMQ, `KVBits` Split-K `dp4a`, **`CUDA Graphs`**, [Colab 1-click](../notebooks/acme_engine_cuda_colab.ipynb)) | Colab T4 (`v0.10.10`): **`0 B` stack frame / `0 B` spill**, **`6/6` parity PASS (`2.37s`)**, thắng 6/6 fair-depth (`pp512 q8: 18,458.4`, `pp2048: 16,162.7`) | Xong |
| **`v0.11.0`–`v0.11.4`** | **Bounded HTTP worker pool**, RFC 7230 §6.6 half-close, histogram **`acme_*`**, `bench --runs N --json-out`, [`tools/bench_serve.py`](../tools/bench_serve.py), **strided `cuBLASLt` `ld_d`**, **dynamic `w_f16_scratch`**, tổng quát **`Q6_K r4`**, **`uint4` (`LDG.E.128`) `2`-row/warp `Q4_K`** | Colab T4 (**`6/6` parity `2.32s`**): `0.6B` **7/7 fair-depth** (đỉnh **`280.6`**, `tpot p50 3.53 ms`); **`Qwen3-4B` (`v0.11.4`)**: **`2,412.6 / 60.0`** (**`+24.4%` pp, `+22.8%` `-d 512`, `+14.9%` `-d 0`** vs `llama.cpp`) | Xong |
| **`v0.12.0`** | **Shared-Weight Multi-Slot CUDA** (`Arc<CudaShared>`, `CudaSession::clone_slot`, `Session::with_shared_slot`) + **True GPU Batched Decode `B=2..16`** (`CudaSession::batch_step_tokens_gpu`, `63/63` kernel) | Colab T4 (**`8/8` parity `5.22s`**): `kv=f16` **`20,061.4 / 292.7`**, `kv=q8` **`19,644.4 / 291.9`**, `serve c=8` **`306.5 tok/s`** (**`+24.4%`** vs `v0.11.4`) | Xong |
| **`v0.12.1`** | **GPU Batched Argmax `B×4 B`** (`scheduler.rs` + `float4` `acme_batch_argmax`) + **vectorized `uint4` `mmq_small_q4_k_dp4a` & SWAR `mmq_small_q6_k_dp4a`** (`63/63` kernel) | Colab T4 (**`8/8` parity `6.51s`**): **`ngram K=8 467.6`**, **`serve c=1/4/8: 282.5 / 349.9 / 426.0 tok/s`** (**`+72.9%` vs `v0.11.4`**, `TPOT p50 9.20 ms`) | Xong |
| **`v0.12.2`** | **`AcmeSlotKvDesc` (`48 B`) + Batched QK-norm/RoPE/KV-append + Batched Split-K Flash-Decoding + Fused `mmq_small_q4_k_multi_dp4a`** (`67/67` kernel) | Colab T4 (**`0 B` spill**, launch `B=4/8`: **`620/956 → 284`**): **`kv=f16 pp512 20,228.0`**, **`MMQ tg 292.9`**, **`ngram K=8 474.3`**, **`serve c=1/4/8: 286.8 / 409.7 / 508.7 tok/s`** (**`+106.5%` / `2.06×` vs `v0.11.4`**) | Xong |
| **`v0.12.3`** | **`CU_STREAM_CAPTURE_MODE_THREAD_LOCAL` + Batched CUDA Graphs (`B=2..9`) + `2 rows/warp` `mmq_small_{q4_k,q6_k,q4_k_multi}`** (`67/67` kernel) | Colab T4 (**`8/8` parity `6.51s`**, **`0 B` spill**): **`kv=q8 pp512 20,117.8`**, **`kv=f16 tg 293.7`**, **`pp2048 16,945.4 / 254.3`**, **`ngram K=8 583.0`** (`2.26×`), **`serve --parallel 8 c=1/4/8: 287.6 / 560.6 / 679.7 tok/s`** (`10.62 req/s`, **`2.76×` vs `v0.11.4`**), 5-run **`287.9 ± 9.2 tok/s`** | Đã kiểm chứng |
| **`v0.12.4`** | **Pre-warm Batched CUDA Graphs (`B=2..=parallel.min(9)`) + `DEFAULT_PREFILL_CHUNK = 512` + `4 rows/warp` (`16 rows/block`) `acme_mmq_small_q6_k_dp4a` + CI `scripts/check_cuda_abi.py`** (`67/67` kernel) | Colab T4 (**`8/8` parity `6.08s`**, `ready in 1.51s`): **`kv=f16 pp512 20,326.4`**, **`MMQ tg 294.8`**, **`ngram K=8 588.1`** (`2.29×`), **`serve --parallel 8 c=1/4/8: 278.5 / 605.8 / 809.0 tok/s`** (`12.64 req/s`, **`3.28×` vs `v0.11.4`**, `TTFT p99 -62.4%`), 5-run **`287.2 ± 0.9`** | Đã kiểm chứng |
| **`v0.12.5`** | **Trần metadata GGUF & đối chiếu tensor + deadline tổng chống Slowloris (`408`) + tự hạ `slot_ctx` + CI `.spv`/Lavapipe & test Release + `benchmarks/`** | Bản tăng cường bảo mật & tái lập (số đo thô T4 lưu tại [`benchmarks/`](../benchmarks/README.md)) | Đã kiểm chứng |
| **`v0.12.6`** | **Speculative streaming không chặn theo từng vòng (`start_session` + `step_round` cho `--draft-model`/`--draft-ngram`/`--eagle3`, huỷ sớm & xen kẽ slot) + vá `STORE_TILE` Vulkan & `ThreadPool` panic propagation** | Đã kiểm chứng CPU/CI (`tests/server_hardening.rs` 10/10) | Đã kiểm chứng |
| **`v0.13.0`** | **HTTP/1.1 Keep-Alive + per-request inference timeout (`504`) + structured NDJSON logs (`--log-json`) + metrics `keepalive`/`timed_out` + [`tools/soak_serve.py`](../tools/soak_serve.py)** | Đã kiểm chứng CPU/local (`tests/server_hardening.rs` 13/13) | Đã kiểm chứng |
| **`v0.14.0`** | **SentencePiece BPE (`llama`/`spm`) & Unigram Viterbi (`t5`/`unigram`) (`<0xHH>` fallback, XGrammar `VocabTrie`) + cảnh báo `slot_ctx_clamped` NDJSON** | `d9861df` | Đã kiểm chứng |
| **`v0.15.0`** | **Chat template `llama2` / `mistral` / `gemma` + `--template auto` tự nhận diện từ GGUF + tách `src/gpu_cuda/session/` (6 module) & `src/cli/` (6 module)** | Đã kiểm chứng Colab T4 (**`8/8` parity**, soak 60s **`0%` lỗi / `+0.11%` RSS**, **`Mistral-7B` `1,409.0 / 40.9 tok/s`**) | Xong |
| **`v0.16.0`** | **PagedAttention (`KV_BLOCK_SIZE = 16`)**: pool dùng chung `CpuPagedKvPool` / `CudaKvPool`, 4 kernel CUDA paged mới (**`71/71`**), băm chuỗi prefix 128-bit, chia sẻ xuyên slot, thu hồi LRU, preemption ẩn, `--kv-paged` / `--no-kv-paged` (mặc định bật), 4 metric Prometheus `acme_kv_*` | Đã kiểm chứng CPU/server (`tests/paged_kv.rs` **`4/4`** PASS gồm khôi phục preemption trên pool 4 block & khớp bit-exact) | Xong |
| **`v0.16.1`** | **Bản vá**: sửa `kv_pos` trong `cuda/ops.cu` (`qk_norm_rope_kv_append_impl`), guard `OPS_KV_POS_CHECK`, Section 12 Colab T4 | `62596db` (`ptxas -v`: `0 B` spill cả 4 kernel paged) | Xong |
| **`v0.16.2`** | **Bản vá**: sửa nhánh generic `acme_flash_attn_prefill_paged` (`t_base = blockIdx.y * blockDim.y`), upload descriptor `batch == 1`, `PAGED_PREFILL_TBASE_CHECK` | `91bff33` (CI & Release xanh) | Xong |
| **`v0.16.3`** | **Bản vá**: xóa deadlock `__shfl_sync` batch lẻ + xung đột union `sS`/`sP` trong `flash_attn_prefill_wmma_paged`, `PAGED_WMMA_SYNC_CHECK`, test `head_dim=128` batch lẻ (#10) | `fafc6e4` (Colab T4: `10/10` `cuda_parity` `12.28s`, Cell 12 PASS) | Xong |
| **`v0.16.4`** | **Tối ưu**: **`74/74` kernel CUDA** — `fused QKV`/`Direct-F16` prefill paged, `Auto` `cuBLASLt` `batch >= 10` (pre-warm `m=16`), Split-K paged 2-head GQA `p`/`p+4` tái dùng `block_table` | Chờ đo lại Colab T4 (đã kích hoạt Release `v0.16.4`) | **Hiện tại** |

---

## 4. Kỹ thuật cốt lõi

- **CPU SIMD & Repack:** Trọng số được đóng gói lại thành tile `W4`/`W8` căn lề `16`/`32 B` (`src/model/repack.rs`), gộp `QKV` và `Gate+Up` để giảm số lần đồng bộ barrier. Đường nóng dùng `AVX-512 VNNI`, `AVX2 + FMA + F16C`, hoặc `ARM NEON / sdot`, kèm `expf`/`roundf` thuần thanh ghi.
- **Native Vulkan 1.3 (`src/gpu_vk/`):** Nạp động `ash`, tách rõ 3 đường `matmul_*_coopmat_128` (`B >= 10`), `mmq_small_*_dp4a` (`2 <= B <= 9`, `0` shared mem, `18` thanh ghi vô hướng phẳng `a0..a8`/`b0..b8` tránh VGPR spill), và `matvec_*_dp4a` (`B = 1`). Dùng `vkQueueSubmit2` + Push Constants `64 B` để gộp **1 submit/token** và `VkArenaAllocator` + `HOST_CACHED` staging.
- **Quản lý KV Cache & Nén sâu:** Hỗ trợ `f32`, `f16`, `Q8_G` (`G=32` cho `head_dim=128/96`, `G=16` cho `head_dim=80`), chế độ `shift` giữ `--sink-tokens` xoay RoPE tại chỗ, và **`KVBits`** (`MMKV` v1) thực thi **Absorbed Latent Attention** trực tiếp trên mã `int4` group-32 (nén **`57.3×`** ở `r=64`, decode Split-K `dp4a` + `f16x2` transposed `E/D`).
- **XGrammar & Speculative Lossless:**
  - `CompiledGrammar` (`src/grammar/cache.rs`) tiền xử lý CFG mức byte + local DFA + `AdaptiveMask` (`Empty` / `Sparse` / `Bitset`), kết hợp **GPU-side Masked Top-K** (`argmax_topk_pass1.comp`) ngay trên Vulkan (`0.014 ms/tok` trên `vocab=151.669`).
  - Speculative v2 hỗ trợ 3 nguồn nháp loại trừ lẫn nhau: `--draft-model`, `--draft-ngram <2..=6>` (0 VRAM phụ), và `--eagle3 <path.eagle3>` (`VkEagleDraft` chạy thẳng trên GPU kèm **Auto-Bypass `K=0`**).

---

## 5. Kiểm chứng số học & Tự động hóa

1. **Oracle-first & Golden Logits:** Mọi kernel SIMD (`avx2`, `avx512`, `neon`), backend `wgpu`, Native Vulkan và `KVBits` đều đối chiếu với `scalar` / CPU và bộ logit chuẩn PyTorch (`tests/golden_qwen3.rs`, `tests/v1_kernels.rs`, `tests/vk_parity.rs`).
2. **Chẩn đoán từng tầng (`NumericBridge`):** Lệnh `acme-engine parity --ref <scalar|cpu> --cand <cpu|vulkan|wgpu>` thu thập `embed`, `L{i}.post_attn`, `L{i}.post_ffn` và `logits`, tính `max_abs_err`, `rmse`, `rel_l2_err`, `cosine_sim`, `top1`, `top5_overlap`, `kl_div`, tự chỉ ra **`first_divergent_stage`** và phân loại nguyên nhân gốc (`nan_or_inf`, `layout_or_indexing`, `norm_or_scale_mismatch`, `quant_or_rounding_drift`) với **`0` overhead** khi không bật trace.
3. **21 bộ test tích hợp trong `tests/`:** Kiểm soát chặt `0` heap alloc decode & grammar (`#[global_allocator]`), `0` GPU buffer alloc decode, `0` crate proc-macro (`default` & `gpu-vulkan`), tính tất định bit-exact đa luồng và độ tương thích API OpenAI/SSE.

---

## 6. Cấu trúc crate

Tổng cộng trong repository: mã nguồn Rust trong `src/`, **`6` module `.cu` (`63` kernel)** Native CUDA, **`56` file `.comp` + `56` file `.spv`** Native Vulkan 1.3, **`35` file `.wgsl`** `wgpu`, và bộ integration test trong `tests/`.

```text
acme-engine/
├── Cargo.toml             # acme-engine, rust-version 1.89, AGPL-3.0-only, 0 proc-macro (default, gpu-cuda, gpu-vulkan)
├── build.rs               # Biên dịch .cu -> .fatbin + PTX đa kiến trúc khi bật gpu-cuda
├── Dockerfile             # multi-stage rust:1.89-slim -> debian:bookworm-slim (non-root)
├── .github/workflows/     # CI Linux & Windows (fmt, clippy, 0 proc-macro check, test, selftest)
├── cuda/                  # 6 module .cu / 63 kernel: mmq_dp4a, prefill_gemm, flash_attn, kvbits_cuda, ops, eagle_cuda
├── notebooks/             # acme_engine_cuda_colab.ipynb (Colab T4/L4/A100 1-click)
├── scripts/               # build_cuda.sh
├── docs/                  # architecture(.vi).md, changelog(.vi).md, manual(.vi).md, specs/
├── tools/
│   ├── ilp_quant/         # calibrate_fisher.py, solve_ilp.py, compensate_aquapic.py, recalibrate_latency.py, quant_sim.py
│   ├── kvbits/            # train_kvbits.py, test_kvbits_py.py
│   ├── eagle3/            # convert_hf_eagle3.py, train_eagle3.py
│   ├── compile_vk_shaders.{ps1,sh}, bench.{ps1,sh}, convert_hf_to_gguf_v0.py, make_golden.py
├── src/
│   ├── main.rs            # Bộ điều phối CLI gọn nhẹ (51 dòng) gọi sang src/cli/
│   ├── cli/               # mod, options, generate (generate/chat/serve), bench, inspect, tools (selftest/ppl/parity/profile-kernels/quantize)
│   ├── lib.rs             # Public Rust API
│   ├── error.rs           # AppError + mã thoát 1..=9
│   ├── json.rs            # RFC 8259 parser/serializer thuần std (0 unsafe)
│   ├── cuda_build_spec.rs # Đặc tả biên dịch CUDA sm_75+ dùng chung với build.rs
│   ├── gpu_config.rs      # DeviceMode, GpuBackend (Auto/Cuda/Vulkan/Wgpu), GpuOffload
│   ├── gpu_backend.rs     # Abstraction hợp nhất Cpu / Cuda / Vulkan / Wgpu
│   ├── gguf/              # reader (+ mmap prefetch), tensor, types (F32/F16/Q8_0/Q4_0/Q5_0/IQ4_NL/Q4_K/Q6_K), value
│   ├── gpu_cuda/          # (#[cfg(feature = "gpu-cuda")], 0 crate thêm): ffi, device, kv_cache, eagle, session/{mod,kernels,layer,single,eagle,batched}
│   ├── gpu_vk/            # (#[cfg(feature = "gpu-vulkan")]): device, memory, buffer, pipelines, kv_cache, eagle (VkEagleDraft), session
│   │   └── shaders/       # 56 *.comp -> 56 *.spv (coopmat_128, dp4a, mmq_small_dp4a, kvbits Split-K, masked argmax)
│   ├── gpu/               # (#[cfg(feature = "gpu-wgpu")], 0 unsafe): device, buffer, pipelines, kv_cache, session
│   │   └── shaders/       # 35 *.wgsl (Vulkan/DX12/Metal fallback)
│   ├── grammar/           # (0 unsafe): gbnf, schema, trie, cache (XGrammar CompiledGrammar), matcher (0-alloc)
│   ├── speculative.rs     # (0 unsafe): SpeculativeRunner & PromptLookupRunner (--draft-ngram)
│   ├── eagle3.rs          # (0 unsafe): MMEG v1 loader, Eagle3Runner, Auto-Bypass (K=0)
│   ├── kvbits.rs          # (0 unsafe): MMKV v1 loader & Absorbed Latent Attention
│   ├── parity.rs          # (0 unsafe): NumericBridge per-layer trace & auto-bisect
│   ├── profile_kernels.rs # Micro-benchmark decode kernel xuất JSON cho ILP
│   ├── server/            # (0 unsafe): http, routes, sse, scheduler (+ GrammarCache, Prefix Cache), tools, guardrail, metrics
│   ├── ops/               # matvec, matmul, flash_attn, kquants, norm, quant, rope, silu, softmax, simd/{mod,scalar,avx2,avx512,neon}
│   ├── model/             # config, weights, repack (W4/W8), layer (+ traced hooks), forward, scratch
│   ├── tokenizer/         # bpe, spm (SentencePiece BPE/Unigram), bytes, pretok, template (auto/chatml/chatml-think/llama2/mistral/gemma + Role::Tool)
│   ├── quantize.rs        # F32/F16 -> Q8_0/Q4_0/Q5_0/IQ4_NL/Q4_K/Q4_K_M/Q6_K + --plan + --verify
│   ├── thread_pool.rs     # ThreadPool cố định + dynamic work-stealing + spin-then-park + --pin-threads
│   ├── kv_cache.rs        # KvCache f32/f16/Q8_G, KvMode strict/shift, truncate, --large-pages
│   ├── sampler.rs         # Temp -> RepeatPenalty -> TopK -> TopP -> Mask -> ChaCha20Rng / sample_residual
│   ├── bench.rs           # Prefill/decode/speculative benchmark + RSS peak + CSV
│   └── testkit.rs         # Sinh GGUF tổng hợp cho selftest & kiểm thử
└── tests/                 # integration test suites (cuda_parity, vk_parity, eagle3, kvbits, ilp_quant, parity_bridge, grammar, speculative, zero_alloc, ...)
```

### 6.1 Chính sách phụ thuộc

| Crate | Trạng thái | Vai trò |
|---|---|---|
| `memmap2 = "=0.9.5"` | Mặc định | Ánh xạ `mmap` file GGUF zero-copy |
| `half = "=2.4.1"` | Mặc định | Chuyển đổi `f16` ↔ `f32` (`cfg-if` transitive) |
| `gpu-cuda = []` | Tuỳ chọn (`--features gpu-cuda`) | FFI trực tiếp `libcuda` + `libcublasLt` (**0 crate thêm, 0 proc-macro**) |
| `ash = "=0.38.0"` | Tuỳ chọn (`--features gpu-vulkan`) | Nạp động Vulkan 1.3 runtime (**0 proc-macro, 0 C-SDK**) |
| `wgpu = "=24.0.5"`, `pollster = "=0.4.0"` | Tuỳ chọn (`--features gpu-wgpu`) | Fallback GPU đa nền tảng DX12 / Metal / WebGPU (`WGSL`) |
| `serde`, `tokio`, `hyper`, `axum`, `clap`, `anyhow`, `thiserror`, `rayon`, `regex` | **Không dùng** | Giữ binary siêu gọn (`3.84 MB` Windows Vulkan) và **0 proc-macro** |

---

## 6.5 Kiến trúc Runtime

### 6.5.1 Kiến trúc phân tầng tổng thể

```mermaid
flowchart TD
    subgraph L1["1. Giao diện CLI & OpenAI HTTP/SSE Server"]
        CLI["CLI (src/main.rs + src/cli/): serve | chat | generate | inspect | bench | ppl | parity | profile-kernels | quantize | selftest"]
        HTTP["HTTP/1.1 + SSE (src/server/: http, routes, sse, metrics, tools, guardrail)"]
    end

    subgraph L2["2. Điều phối, Ngữ pháp, Suy đoán & Chẩn đoán"]
        SCHED["Scheduler (scheduler.rs): Slot Pool + Prefix Cache + GrammarCache"]
        GRAM["XGrammar (src/grammar/): CompiledGrammar + VocabTrie + 0-alloc Matcher"]
        SPEC["Speculative v2 (speculative.rs, eagle3.rs): Draft Model | N-gram | EAGLE-3 + Auto-Bypass"]
        PAR["NumericBridge (parity.rs): Per-layer trace & auto-bisect"]
        TOK["Tokenizer (src/tokenizer/): GPT-2 BPE + SPM/Unigram + auto/ChatML/Llama2/Mistral/Gemma + Role::Tool"]
        SAMP["Sampler (sampler.rs): Temp/Repeat/TopK/TopP + ChaCha20Rng"]
    end

    subgraph L3["3. Tầng Mô hình & KV Cache"]
        FWD["Session (src/model/ + gpu_backend.rs): CPU | Hybrid | Full-GPU"]
        REPACK["RepackedWeights (repack.rs): Tile W4/W8 + Fused QKV/GateUp"]
        KVC["KvCache (kv_cache.rs): f32 | f16 | Q8_G + Strict/Shift + Truncate"]
        KVB["KVBits (kvbits.rs): MMKV v1 Absorbed Latent Attention"]
    end

    subgraph L4["4. Backend Tính toán"]
        CPU["CPU SIMD (src/ops/): AVX-512 VNNI | AVX2 | NEON | Scalar + ThreadPool"]
        VK["Native Vulkan 1.3 (src/gpu_vk/): 56 SPIR-V (coopmat_128, mmq_small_dp4a, dp4a, VkEagleDraft)"]
        WGPU["wgpu Fallback (src/gpu/): 35 WGSL (DX12 / Metal / WebGPU)"]
    end

    subgraph L5["5. Lưu trữ Zero-Copy"]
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

### 6.5.2 Sở hữu bộ nhớ & Đường nóng Zero-Alloc

```mermaid
flowchart LR
    DISK["File .gguf / .eagle3 / .kvbits"] -->|"Mmap::map + OS prefetch"| MMAP["Vùng nhớ mmap chỉ đọc"]
    MMAP -->|"zero-copy slice"| TV["TensorView (trọng số gốc)"]

    subgraph ONCE["Cấp phát 1 lần lúc khởi tạo"]
        RP["RepackedWeights (CPU W4/W8)"]
        KVM["KvCache / KVBits (CPU & VRAM)"]
        GR["GrammarMatcher & grammar_mask_buf (~19 KB)"]
        VKA["VkArenaAllocator + HOST_CACHED staging"]
        VKV["VkVerifyBuffers (lazy, max B=16, BatchArgmax B×8 B)"]
        VKE["VkEagleDraft + VkEagleTapBuffers (lazy, VRAM feature tap)"]
    end

    TV -.->|"đọc trực tiếp, không giải nén toàn ma trận"| HOT["Đường nóng Decode / Verify / XGrammar: 0 heap alloc & 0 GPU buffer alloc"]
    RP --> HOT
    KVM --> HOT
    GR --> HOT
    VKA --> HOT
    VKV --> HOT
    VKE --> HOT
```

### 6.5.3 Luồng thực thi 1 bước Decode & Verify trên Native Vulkan 1.3

```mermaid
flowchart TD
    IN["Input tokens (batch B, start_pos)"] --> EMB["embed_tokens.comp trên VRAM"]
    EMB --> ROUTE{"Chọn kernel theo kích thước lô B"}
    ROUTE -->|"B == 1 (Decode)"| MV["matvec_*_dp4a (Wave32 16-row/WG, Q8_1, MUL_MAT_ADD)"]
    ROUTE -->|"2 <= B <= 9 (Verify / Short Prefill)"| SM["mmq_small_*_dp4a (B_TILE=9, 0 smem, 18 regs phẳng)"]
    ROUTE -->|"B >= 10 (Prefill chunk)"| CM["matmul_*_coopmat_128 (128×64, f16x2 LDS)"]

    MV --> FA{"Loại KV Cache"}
    SM --> FA
    CM --> FA
    FA -->|"F32 / F16 / Q8_G"| FA_STD["qk_norm_rope + kv_append + flash_attn (Split-K / coopmat)"]
    FA -->|"KVBits (MMKV v1)"| FA_KVB["kvbits_encode (f16x2) + Split-K dp4a + reduce -> Q8_1"]

    FA_STD --> TAP{"Bật EAGLE-3?"}
    FA_KVB --> TAP
    TAP -->|"Có (3 tầng post_ffn)"| EAG["VkEagleTapBuffers -> VkEagleDraft (Q8_0/Q4_0, ~1.63 ms/tok)"]
    TAP -->|"Không"| HEAD
    EAG --> HEAD["rmsnorm_q8_1 + lm_head"]
    HEAD --> OUT["argmax_topk_pass1/2 (1-submit, MaskBuf XGrammar hoặc BatchArgmax B×8 B)"]
```

### 6.5.4 Đối chiếu bất biến thiết kế với mã nguồn & kiểm thử

| Bất biến thiết kế | Thực thi trong mã nguồn | Kiểm thử khoá chặt |
|---|---|---|
| **Zero-copy trọng số GGUF** | `GgufFile` giữ `Mmap`; `TensorView<'a>` mượn `&'a [u8]` | `tests/gguf_parse.rs` |
| **Đường nóng decode CPU & Grammar 0 heap alloc** | `Scratch`, `KvCache`, `Sampler`, `GrammarMatcher` cấp phát 1 lần | `tests/zero_alloc.rs`, `tests/grammar.rs` |
| **Đường nóng Full-GPU 0 GPU buffer alloc** | `VkArenaAllocator`, `grammar_mask_buf`, `VkVerifyBuffers` & `VkEagleDraft` | `tests/vk_parity.rs` (`test_vk_full_decode_zero_alloc`) |
| **0 crate proc-macro (`default` & `gpu-vulkan`)** | Chỉ `memmap2`, `half` (+ `ash` loaded động) | `ci.yml`, `tests/vk_parity.rs` (`test_vulkan_build_keeps_zero_proc_macros`) |
| **Khớp số học `scalar`/CPU qua mọi tối ưu** | `NumericBridge` (`src/parity.rs`), test `mmq_small`, `KVBits`, `EAGLE-3` | `tests/parity_bridge.rs`, `tests/vk_parity.rs`, `tests/eagle3.rs`, `tests/kvbits.rs` |
| **Suy đoán không mất chất lượng (lossless)** | `Draft-Verify-Truncate`, Dirac residual N-gram, `d2t` residual & Auto-Bypass | `tests/speculative.rs`, `tests/eagle3.rs` |
| **Đa luồng CPU tất định bit-exact** | Chia hàng độc lập, `ThreadPool` cố định | `tests/v1_kernels.rs`, `tests/continuous_batching.rs` |

---

## 7. Hiệu năng thực đo vs. `llama.cpp`

### 7.1 Vulkan 1.3 & CPU (AMD Ryzen 7 7840HS + Radeon 780M, `Qwen3-0.6B`)

| Kịch bản đo | ACME Engine | `llama.cpp b13141` | Ghi chú |
|---|---:|---:|---|
| **Vulkan `Q4_K_M`, `kv=q8` (`pp512`)** | **`2448.9 tok/s`** | `2374–2394 tok/s` | Nhanh hơn **`+2.3%..+3.1%`** |
| **Vulkan `Q4_K_M`, `kv=q8` (`tg128`)** | `79.1–80.7 tok/s` | `79.8–80.8 tok/s` | Ngang ngửa (`~100%`) |
| **Vulkan `ilp-fast + AquaPIC`, `kv=q8`** (`370 MB`, PPL `96.21`) | **`84.8 tok/s`** | `80.8 tok/s` | Nhanh hơn **`+5.0%`**, `-31 MB` đĩa, `-108 MB` RSS |
| **Vulkan `Q4_K_M`, `kv=f16` (`pp512 / tg128`)** | `2464.0 / 76.1 tok/s` | `2678.5 / 81.9 tok/s` | `bench` quét KV tại `pos=512..639`; chưa dùng `float16_t` trực tiếp |
| **Vulkan EAGLE-3 GPU (`Q8_0`, `K=4`, `temp=0`)** | **`120.4–131.1 tok/s`** | `80.76 tok/s` *(gốc)* | Nhanh hơn **`+49%..+62%`** |
| **Vulkan `F16` EAGLE-3 GPU (`K=4..8`)** | **`50.2–77.4 tok/s`** | `~26–27 tok/s` *(gốc)* | Nhanh hơn **`1.9×–2.9×`** |
| **Vulkan `--draft-ngram 3` (`bench`)** | **`320.7 tok/s`** | `79.1 tok/s` *(không draft)* | Tăng tốc **`4.05×`** |
| **Vulkan `--draft-ngram 3` (W1 lặp nguyên văn)** | **`266.1 tok/s`** | `85.2 tok/s` *(không draft)* | Tăng tốc **`3.12×`** |
| **JSON Schema (`XGrammar` + GPU Top-K)** | **`82.68 tok/s`** | — | Độ trễ mask **`0.007 ms/tok`** |
| **CPU 8T `Q4_K_M`, `kv=q8` (`tg128`)** | **`61.7–63.5 tok/s`** | `33.7–37.0 tok/s` | Nhanh hơn **`+71%..+83%`** |
| **CPU 8T `Q4_K_M`, `kv=f16` (`pp512 / tg128`)** | `691.6 / 75.4 tok/s` | `1662 / 93.7–100.2 tok/s` | Chưa gộp `vcvtph2ps` & GEMM rộng |
| **`KVBits r=64` (`ctx=2304`)** | **`4.4 MB` KV**, `1004.8 / 62.0 tok/s` | — | Nén KV **`57.3×`** (`pp2048 / tg128`) |

### 7.2 Native CUDA (Google Colab NVIDIA Tesla T4, `Qwen3-0.6B-Q4_K_M`)

| Kịch bản đo | ACME Engine (CUDA) | `llama.cpp` (CUDA) | Ghi chú |
|---|---:|---:|---|
| **`kv=q8` (`pp512 / tg128`)** | **`19,645.8 / 292.6 tok/s`** *(Auto; `MMQ`: `3,754.0 / 294.8`; `cuBLASLt`: `19,688.4 / 291.5`)* | `10,158.6 / 256.6 tok/s` *(`-d 512`; `-d 0`: `284.2`)* | **`+93.4%` pp / `+14.0%` `-d 512` / `+3.0%` `-d 0`** |
| **`kv=f16` (`pp512 / tg128`)** | **`20,326.4 / 293.6 tok/s`** | `11,454.9 / 285.9 tok/s` *(`-d 0`; `-d 512`: `272.8`)* | **`+77.4%` pp / `+7.6%` `-d 512` / `+2.7%` `-d 0`** |
| **`kv=q8` (`pp2048 / tg128`)** | **`16,647.8 / 253.5 tok/s`** | `9,027.7 / 222.8 tok/s` *(`-d 2048`; `-d 0`: `280.4`)* | **`+84.4%` pp / `+13.8%` `-d 2048`** |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** | **`588.1 tok/s`** *(`89.7%` accept)* | `256.6 tok/s` *(`-d 512`)* | **Nhanh hơn `2.29×`** (`K=4` `96%`: `530.4`) |
| **`KVBits r=64` (`ctx=2304`, `pp2048 / tg128`)** | **`4.4 MB` KV**, **`1,753.3 / 135.7 tok/s`** | — | **Nén KV `56.9×`** |
| **Serve `--parallel 8` (`--no-kv-paged`, `c=1/4/8`)** | **`287.4 / 611.0 / 799.4 tok/s`** *(`v0.12.4` đỉnh `c=8`: `809.0`)* | — | `66/74` (`89.2%`) prefix hits, `ready in 1.51s` |
| **PagedAttention (`--kv-paged`, `--parallel 8`, `c=1/4/8`)** | **`234.2 / 457.7 / 562.3 tok/s`** | — | **`73/74` (`98.6%`) hits xuyên slot**, ctx `1.548` tok, preemption `exact_match` (`-18.5%..-29.7%` vs `OFF`) |
| **`Mistral-7B-Instruct-v0.3-Q4_K_M` (`kv=q8`, 3 lượt)** | **`1,409.0 ± 2.7 / 40.9 ± 0.1 tok/s`** | — | SentencePiece BPE + tự nhận diện `[INST]` |

*(Chi tiết số đo từng mốc xem tại [`changelog.vi.md`](changelog.vi.md) và [`manual.vi.md §6`](manual.vi.md); đã xác nhận **`10/10` `cuda_parity` PASS (`12.28s`)**, `0 B stack frame / 0 B spill` trên mọi kernel paged & FA2, và soak test 60s **`0%` lỗi / `+0.11%` RSS**.)*

---

## 8. Rủi ro đã kiểm soát & Hạng mục ngoài scope

### 8.1 Rủi ro đã xử lý trong mã nguồn

| Rủi ro | Cách khắc phục |
|---|---|
| Lệch số âm thầm qua các tầng tối ưu | Golden logit tests + `NumericBridge` (`acme-engine parity`) tự định vị `first_divergent_stage` |
| Cấp phát heap / VRAM ngầm gây giật decode | `#[global_allocator]` (`tests/zero_alloc.rs`, `tests/grammar.rs`) & kiểm đếm GPU alloc (`tests/vk_parity.rs`, `tests/cuda_parity.rs`) |
| Lỗi driver Windows TDR (`LiveKernelEvent 141`) | Chia chunk `--gpu-prefill-chunk` (`<= 512`) và tách slab lớn |
| VGPR spill trong shader lô nhỏ `B = 2..9` | 18 thanh ghi vô hướng phẳng (`a0..a8`, `b0..b8`), `0` shared mem, xác thực qua `spirv-val` |
| Vỡ UTF-8 (`U+FFFD`) khi stream SSE | `StopStreamBuffer` và holdback `<tool_call>` luôn lùi về ranh giới UTF-8 hợp lệ |

### 8.2 Hạng mục còn ngoài scope

| Nhóm | Chưa hỗ trợ | Hướng phát triển tiếp theo |
|---|---|---|
| **Kiến trúc model** | **MoE**, Encoder-Decoder, Vision/Multimodal, `value_length != key_length` | Mở rộng `ModelConfig` & router |
| **GGUF & Quant** | **`Q2_K`, `Q3_K`, `Q5_K`, `IQ1..IQ3`**; chưa tự đảo hoán vị `Wq`/`Wk` của mọi GGUF `llama.cpp` | Thêm block decode & converter map |
| **Tokenizer & Template** | **BPE-dropout**, **Full Jinja2 template** | Mở rộng template engine |
| **GPU & Phân tán** | ROCm, **Multi-GPU / Tensor Parallel**, SSD streaming, `KVBits` chế độ `shift` trên CUDA, PagedAttention Vulkan/`wgpu` | Mở rộng backend đa GPU & paged KV Vulkan |
| **KV Cache & Serving** | **HTTP/2 / gRPC / TLS nội tại**, **Dynamic LoRA**, **Tree-attention verify**, tối ưu prefill paged CUDA fused & Split-K paged 2-head GQA | Dùng Nginx/Caddy cho TLS; tối ưu thông lượng paged CUDA |
| **Grammar & EAGLE-3** | JSON Schema `pattern` regex / `maximum` đầy đủ; `chat` CLI chưa nối speculative | Mở rộng compiler schema & nối CLI |

---

Bước đọc tiếp theo: xem lịch sử chi tiết từng phiên bản tại [`changelog.vi.md`](changelog.vi.md) và hướng dẫn vận hành, thông số giới hạn & đối chiếu `llama.cpp` tại [`manual.vi.md`](manual.vi.md).
