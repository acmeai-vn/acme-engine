# Spec kỹ thuật — Engine suy luận v6 (Rust): Gói A + B + C

| Trường | Giá trị |
|---|---|
| Phiên bản tài liệu | 1.1 |
| Trạng thái | Đã triển khai (`v0.6.0`) |
| Phạm vi | Bản v6 (`0.6.0`) của engine ở [`docs/B-engine-suy-luan-rust.md`](B-engine-suy-luan-rust.md) (**Gói A** CPU Decode + **Gói B** CPU Prefill `8×8` + **Gói C** GPU `wgpu` Decode & Split-K) |
| Kế thừa | [`B-v0-spec`](B-v0-spec.md) · [`B-v1-spec`](B-v1-spec.md) · [`B-v2-spec`](B-v2-spec.md) · [`B-v3-spec`](B-v3-spec.md) · [`B-v4-spec`](B-v4-spec.md) · [`B-v5-spec`](B-v5-spec.md) (`v0.5.0`, commit `25182f0`) |
| Nguyên tắc chủ đạo | **Chạm/vượt `llama.cpp` ở CPU Decode (`Q4_K_M` & `Q8_0`), bắt kịp CPU Prefill và GPU Decode trên nền Rust thuần + WebGPU WGSL chuẩn — giữ 0 crate mới, 0 proc-macro mặc định, 0 `unsafe` ngoài `ops/simd/` & `thread_pool.rs`, 0 cấp phát đường nóng** |

---

## 1. Mục tiêu và phạm vi

### 1.1 Bài toán của v6 (sau đo lường `v0.5.0`)

Bản `v0.5.0` đã đưa CPU 8T `Q4_K_M + KV q8` decode lên **`63.5 tok/s`** (**vượt +71.7%** `llama.cpp b13141` ở `36.98 tok/s`) và tăng prefill CPU **3.5–6.9×**, GPU prefill **+76%** so với `v0.4.0`. Tuy nhiên trên máy chuẩn (`AMD Ryzen 7 7840HS` Zen 4 `AVX-512` + `AMD Radeon 780M` RDNA3, `Qwen3-0.6B`, `pp512 / tg128`, 8T), 3 nhóm chỉ số còn thua `llama.cpp`:

| Nhóm chỉ số (`Qwen3-0.6B`, 8T) | Engine B `v0.5.0` | `llama.cpp b13141` (`-pg 512,128`) | Nguyên nhân gốc xác minh từ mã nguồn `v0.5.0` |
|---|---:|---:|---|
| **CPU Decode** (`Q4_K_M KV f16` / `Q8_0 KV f16`) | `73.0 / 47.0 tok/s` | `100.22 / 56.49 tok/s` | 1) [`gemv_4rows_q6k_vnni512`](../engine/src/ops/simd/avx512.rs#L1393-L1451) (`lm_head` ~33% model) chạy 8× `_mm512_mullo_epi32` + `_mm512_inserti64x4` + `_mm512_permutexvar_epi32`; [`gemv_4rows_q8_0_vnni256`](../engine/src/ops/simd/avx512.rs#L1463-L1489) mới chạy **256-bit `ymm`**.<br>2) `ThreadPool` dùng `AtomicUsize::fetch_add` cho mọi `matvec` đều tải (~140 lần/token) gây cache-line bouncing.<br>3) [`layer.rs`](../engine/src/model/layer.rs#L43-L173) ghi/đọc trung gian `s.h` / `s.act` trước khi `quantize_row_q8_k`, thiếu `_mm_prefetch`. |
| **CPU Prefill** (`Q4_K_M KV f16` / `KV q8` / `Q8_0 KV f16`) | `721.1 / 558.6 / 661.2 tok/s` | `1669.69 / 1537.65 / 1581.98 tok/s` | 1) [`gemm_tile4_q4k_vnni512`](../engine/src/ops/simd/avx512.rs#L1600-L1706) mới dùng `MR=4`, bung trọng số ra stack `UnpackedQ4K`, load/store `acc_buf` mỗi block, và dùng nhiều `mullo_epi32`.<br>2) [`dispatch_repacked_tile`](../engine/src/ops/matmul.rs#L785-L901) pack trung gian `panel_i32` rồi copy `stack_buf` ra đích.<br>3) [`dot_i8_i8_avx512`](../engine/src/ops/simd/avx512.rs#L579-L603) mới dùng `cvtepi8_epi16 + madd_epi16` (32 pt/lượt) thay vì `vpdpbusd` (64 pt/lượt). |
| **GPU Decode `wgpu`** (`Q4_K_M` / `Q8_0`) | `66.6 / 39.8 tok/s` | `81.59 / 45.56 tok/s` | 1) `matvec_*_subgroup.wgsl` đọc `x_buf` dạng scalar `array<f32>` (4 lệnh đọc rời thay vì `vec4<f32>`).<br>2) [`flash_attn_decode.wgsl`](../engine/src/gpu/shaders/flash_attn_decode.wgsl) chỉ dispatch `n_heads = 16` workgroup (chưa phủ kín 12 CU ở ngữ cảnh dài) và dùng 6 `workgroupBarrier()`/tile thay vì `subgroupAdd` + Split-K.<br>3) `q_norm`, `k_norm`, `rope_q`, `rope_k` chạy 4 dispatch rời nhau mỗi layer. |

### 1.2 Phạm vi kỹ thuật (Gói A + Gói B + Gói C)

| Gói | Hạng mục triển khai ở v6 (`0.6.0`) |
|---|---|
| **Gói A — CPU Decode Fast Path** | 1) `ThreadPool::parallel_for_static` / `parallel_for_batch_static` chia tĩnh không `fetch_add` cho `matvec` đều tải.<br>2) Nâng `gemv_4rows_q6k_vnni512` lên `maddubs_epi16 + madd_epi16` (0 `mullo_epi32` trong vòng trong), nâng `gemv_4rows_q8_0` lên **512-bit `zmm`** (2 block = 64 phần tử/lượt), bổ sung `_mm_prefetch` (`_MM_HINT_T0`).<br>3) Fused `rmsnorm_quantize_*` và `swiglu_quantize_*` trong [`ops/norm.rs`](../engine/src/ops/norm.rs), [`ops/silu.rs`](../engine/src/ops/silu.rs), [`model/layer.rs`](../engine/src/model/layer.rs). |
| **Gói B — CPU Prefill `8×8` & Zero-Stack `zmm`** | 1) **Weight Repacking `MR = 8` (`RepackedQ4KBlock8`, `Q6KBlock8`, `Q8_0Block8`, `Q4_0Block8`)** căn lề `32 byte` (`#[repr(C, align(32))]`, nạp qua `_mm512_loadu_si512`), bố cục `8×8` (**0 unpack stack**, cũng phục vụ `gemv_8rows_*` cho decode, kèm cờ `--repack-width <4|8|auto>`).<br>2) **Zero-Stack Register-Resident `zmm` GEMM**: giữ accumulator `zmm` suốt vòng `nb` (4 panel × 4 nửa hàng) và ghi thẳng vào ma trận đích (bỏ `stack_buf` & `acc_buf` load/store).<br>3) Nâng `dot_i8_i8_avx512` dùng `_mm512_dpbusd_epi32` (64 phần tử/lượt). |
| **Gói C — GPU `wgpu` Decode & Split-K** | 1) Đổi `x_buf` sang `array<vec4<f32>>` (hoặc `x_smem` dùng chung) trong `matvec_*_subgroup.wgsl`.<br>2) **Split-K Flash-Decoding** (`flash_attn_decode_splitk.wgsl` + `flash_attn_decode_reduce.wgsl`, dùng `subgroupAdd`, `fa_split_buf` cấp phát tĩnh 1 lần).<br>3) Fused `qk_norm_rope.wgsl` (giảm `84` dispatch/token trên Qwen3) + register tile `8×4` trong `matmul_*.wgsl` (`var<workgroup> <= 16.384 B`). |
| **Bất biến giữ nguyên** | **0 crate mới** (`Cargo.toml` chỉ bump `0.6.0`), **0 proc-macro** mặc định, **0 `unsafe`** trong `model/repack.rs`, `ops/matmul.rs`, `ops/flash_attn.rs`, `ops/norm.rs`, `ops/silu.rs`, `gpu/**`, `server/**`, `grammar/**`, **0 heap alloc / 0 GPU alloc** đường nóng decode. |

---

## 2. Không nằm trong phạm vi (non-goals của v6)

| Không làm ở v6 | Chuyển sang | Lý do |
|---|---|---|
| Backend Vulkan Compute native (`ash` + `VK_KHR_cooperative_matrix` + `float16_t` + `dot4I8Packed` + 32 KB LDS) để đưa GPU prefill lên `2.500+ tok/s` | [**`docs/B-v7-spec.md`**](B-v7-spec.md) (**Gói D / v7**) | Cần chuỗi SPIR-V + RAII Vulkan FFI riêng, tách khỏi đường `wgpu` thuần `0 unsafe` |
| CUDA (`cudarc`) / ROCm HIP / Metal native | Sau / ngoài lộ trình | `wgpu` & `Vulkan` đã phủ đa nền tảng GPU |
| All-on-GPU Speculative, PagedAttention vLLM, MoE, SentencePiece, Full Jinja2, Dynamic LoRA | Sau | Giữ ranh giới [`docs/B-engine-manual.md §1`](B-engine-manual.md) |

---

## 3. Sản phẩm bàn giao (Deliverables)

| # | Sản phẩm | Tệp đích |
|---|---|---|
| D1 | Static vs Dynamic dispatch trong `ThreadPool` (`parallel_for_static`, `parallel_for_batch_static`) + `_mm_prefetch` | [`engine/src/thread_pool.rs`](../engine/src/thread_pool.rs), [`engine/src/ops/matvec.rs`](../engine/src/ops/matvec.rs) |
| D2 | Tối ưu `gemv_4rows_{q6k,q8_0,q4_k}` (`AVX-512`/`AVX2`) + Fused `rmsnorm_quantize` / `swiglu_quantize` | [`engine/src/ops/simd/`](../engine/src/ops/simd/mod.rs), [`engine/src/ops/norm.rs`](../engine/src/ops/norm.rs), [`engine/src/ops/silu.rs`](../engine/src/ops/silu.rs), [`engine/src/ops/quant.rs`](../engine/src/ops/quant.rs), [`engine/src/model/layer.rs`](../engine/src/model/layer.rs) |
| D3 | `Repacked8x8` (`MR=8`, `align(32)`, `0 unsafe`), Zero-Stack `zmm` `gemm_tile8_*` & `gemv_8rows_*`, `dot_i8_i8` VNNI, `--repack-width` | [`engine/src/model/repack.rs`](../engine/src/model/repack.rs), [`engine/src/ops/matmul.rs`](../engine/src/ops/matmul.rs), [`engine/src/main.rs`](../engine/src/main.rs) |
| D4 | `wgpu` `array<vec4<f32>>` GEMV + Split-K `subgroupAdd` Flash-Decoding + `qk_norm_rope.wgsl` + `8×4` `matmul_*.wgsl` | [`engine/src/gpu/shaders/`](../engine/src/gpu/shaders/), [`engine/src/gpu/pipelines.rs`](../engine/src/gpu/pipelines.rs), [`engine/src/gpu/session.rs`](../engine/src/gpu/session.rs) |
| D5 | Bộ kiểm thử v6 | `engine/tests/v6_perf_kernels.rs` *(mới)*, [`engine/tests/gpu_parity.rs`](../engine/tests/gpu_parity.rs), [`engine/tests/zero_alloc.rs`](../engine/tests/zero_alloc.rs) |
| D6 | Benchmark đối đầu `llama.cpp` + cập nhật docs | [`bench/results.csv`](../bench/results.csv), [`CODING_STANDARDS.md`](../CODING_STANDARDS.md), [`engine/README.md`](../engine/README.md), [`docs/B-engine-manual.md`](B-engine-manual.md) |

---

## 4. Thiết kế chi tiết Gói A — CPU Decode Fast Path

### 4.1 Static Split cho GEMV đều tải (`engine/src/thread_pool.rs`)

Trong [`ThreadPool::parallel_for_batch`](../engine/src/thread_pool.rs) của v5, mọi dispatch dùng `AtomicUsize::fetch_add` (atomic work-stealing). Trên các tầng GEMV decode (`1` token, tải mỗi tile 4 hàng bằng nhau tuyệt đối) gọi ~140 lần/token, atomic counter tạo bounce cache line giữa 8 core Zen 4.
- Bổ sung `parallel_for_mut_static` và `parallel_for_batch_static` giữ công thức chia tĩnh `[start..end)` không chạm biến atomic chung cho:
  - `matvec_repacked_with`, `matvec_repacked_pair_with`, `matvec_repacked_qkv_with` (nhánh `FusedQkv` / `Split`).
- Giữ nguyên dynamic work-stealing `fetch_add` cho:
  - `flash_attention_prefill` (tam giác nhân quả lệch tải nặng giữa token đầu và cuối),
  - `FusedQkSplitV` (lệch chi phí giải mã giữa `Q4_K` và `Q6_K`),
  - `gemm` panel lớn khi có rung OS scheduler.
- Toàn bộ kết quả **bit-exact** giữa 1 luồng và N luồng vì thứ tự cộng trong mỗi hàng trọng số hoàn toàn cố định.

### 4.2 Tối ưu SIMD `Q6_K`, `Q8_0` 512-bit & `_mm_prefetch` (`engine/src/ops/simd/avx512.rs`)

1. **`gemv_4rows_q6k_vnni512` (ưu tiên đường đọc `lm_head` 122 MB của `Qwen3-0.6B`):**
   - Loại bỏ `8× _mm512_mullo_epi32` và `8× _mm512_permutexvar_epi32` khỏi vòng `n_idx`:
     - Bung 6-bit thành `i8` không dấu + 32 (`_mm512_or_si512`) -> giữ `16` scale `sc[0..16]` vào `_mm512_cvtepi8_epi16` -> nhân bằng `_mm512_maddubs_epi16` (hoặc `_mm512_dpbusd_epi32` với `sc` gộp ở mức 256-pt / hoặc `maddubs_epi16 + madd_epi16` khi `|q*x|` kẹp an toàn không tràn `i16`!).
     - Lưu ý bất biến chống tràn `i16`: vì `q_u6` ∈ `[0, 63]` và `x_i8` ∈ `[-128, 127]`, một cặp `q_a * x_a + q_b * x_b` tối đa `63 * 127 * 2 = 16.002 < 32.767` -> **`_mm512_maddubs_epi16` KHÔNG BAO GIỜ tràn `i16`**! Do đó có thể dùng 1 lệnh `_mm512_maddubs_epi16` (mỗi lane `i16` là tổng 2 trọng số) nhân tiếp với `_mm512_madd_epi16(p16, sc16)` — giảm áp lực port ALU nhân 32-bit trên Zen 4.
     - Hoán vị 2-lane `qh` bằng 1 lệnh `_mm512_permutexvar_epi8` hoặc pre-interleave 32B `qh` trong `RepackedQ6KBlock` thay cho `_mm512_inserti64x4`.
2. **`gemv_4rows_q8_0` lên 512-bit (`gemv_4rows_q8_0_vnni512`):**
   - Xử lý **2 block (`b, b+1` = 64 phần tử)** mỗi vòng bằng `__m512i` (`_mm512_loadu_si512`, `_mm512_sign_epi8` trên `avx512bw` không cần tách `256-bit`, hoặc `dpbusd` 512-bit trên 64 byte liên tiếp), giảm 50% số lệnh `hsum` và vòng lặp `Q8_0` decode.
3. **Software Prefetch (`_mm_prefetch`):**
   - Trong `gemv_4rows_*` và `gemv_8rows_*`, chèn `_mm_prefetch(w_ptr.add(b + 2) as *const i8, _MM_HINT_T0)` ở đầu mỗi block để kéo trước tile kế tiếp từ L2/L3 vào L1 trước khi ALU giải nén xong block hiện tại.

### 4.3 Fused `rmsnorm + quantize` & `swiglu + quantize` (`ops/norm.rs`, `ops/silu.rs`, `model/layer.rs`)

- Trong [`forward_layer`](../engine/src/model/layer.rs#L43-L173), mỗi layer chạy 2 lần cặp `rmsnorm → matvec` (ghi `s.h` `f32`, đọc lại `s.h` sang `s.x_q8k`) và 1 lần `swiglu → matvec` (ghi `s.act` `f32`, đọc lại `s.act` sang `s.x_q8k`):
- Bổ sung hàm thuần `0 unsafe`, `0 alloc`:
  - `rmsnorm_quantize_q8_k(x: &[f32], w: &[f32], eps: f32, dst: &mut [BlockQ8_K]) -> Result<usize>` (và `rmsnorm_quantize_q8_0`): tính `sum_sq`, nhân `inv * w[i]` theo khối `256` (hoặc `32`), tìm `amax` và lượng tử hoá thẳng vào `BlockQ8_K` trong thanh ghi/stack 256-pt (tránh 1 vòng đọc/ghi mảng `f32` `3.072` phần tử vào cache).
  - `swiglu_quantize_q8_k(gate: &[f32], up: &[f32], dst: &mut [BlockQ8_K]) -> Result<usize>` (và `swiglu_quantize_q8_0`): tính `silu(g) * u` theo khối `256`/`32`, tìm `amax` và lượng tử hoá trực tiếp sang `BlockQ8_K`, bỏ hoàn toàn ghi/đọc `s.act` trên nhánh lượng tử hoá.
- Khi trọng số đích là `F16`/`F32` (hoặc `--no-repack`), giữ đường ghi `s.h` / `s.act` chuẩn `f32`.

---

## 5. Thiết kế chi tiết Gói B — CPU Prefill `MR = 8` Interleaved `8×8` & Zero-Stack `zmm`

### 5.1 Bố cục `Repacked8x8` căn lề 32-byte (`engine/src/model/repack.rs`)

Thay vì `MR = 4` phải tách nibble ra stack `UnpackedQ4K` ở mỗi block trong prefill:
- Thêm bộ kiểu `MR = 8` (`REPACK_TILE8_ROWS = 8`, **`#[repr(C, align(32))]`** vì kích thước các struct `1184 / 1696 / 288 / 160 B` là bội của `32`, không phải `64`; các lệnh nạp `zmm` trong `avx512.rs` dùng `_mm512_loadu_si512` an toàn ở mọi chỉ số block) kèm cờ `--repack-width <4|8|auto>` (mặc định `auto` chọn `W4` sau đo A/B trên Zen 4, giữ `4-row` cho `neon`/`scalar`/`W4`):
  - **`RepackedQ4KBlock8` (`1.184 B` / 8 hàng × 256 trọng số):**
    - `qs_8x8`: `[u8; 1024]` — chia `4` chunk (`c = 0..4` × 64 phần tử), trong mỗi chunk sắp xen kẽ **8 hàng × 4 byte (8 nibble)** liên tiếp nhau (`row 0..7` cho `k4 = 0..7`), giúp 1 lệnh `_mm512_load_si512` nạp trọn weights của 8 hàng ở cùng lát cắt `k4`!
    - `sc`: `[i8; 64]` (8 subblock × 8 hàng), `mins`: `[i8; 64]`, `dm_f16`: `[[u16; 2]; 8]` (`32 B`) đặt cuối struct.
  - **`RepackedQ6KBlock8` (`1.696 B`):** `ql`, `qh`, `sc`, `d_w: [f32; 8]` sắp theo 8 hàng xen kẽ 4-byte (`8×4 = 32 B`).
  - **`RepackedQ8_0Block8` (`288 B`) & `RepackedQ4_0Block8` (`160 B`):** `qs` xen kẽ 8 hàng × 4 byte để `_mm512_load_si512` / `_mm256_load_si256` tải thẳng vào vector thanh ghi.
- Toàn bộ hàm đóng gói trong `repack.rs` vẫn giữ **0 `unsafe`** (chỉ thao tác mảng cố định/slice có kiểm tra biên `ShapeMismatch` từ `v5`).
- Nếu `out_dim % 8 != 0`, tile cuối tự pad `0` cho các hàng dư và chỉ ghi đúng số hàng còn lại (`<= 7`) ra ma trận đầu ra.

### 5.2 Zero-Stack Register-Resident `zmm` Micro-Kernel (`ops/simd/avx512.rs`, `ops/matmul.rs`)

Giải quyết dứt điểm 3 điểm nghẽn prefill trong [`gemm_tile4_q4k_vnni512`](../engine/src/ops/simd/avx512.rs#L1600-L1706) & [`dispatch_repacked_tile`](../engine/src/ops/matmul.rs#L785-L901):
1. **Giữ toàn bộ accumulator trong thanh ghi `zmm` xuyên suốt `for blk_i in 0..nb`:**
   - Micro-kernel `4` panel × `4` nửa hàng (**16 thanh ghi `ZMM`** accumulator `i32`, tổng sử dụng `<= 26/32` ZMMs, **0 stack spill** và **0 load/store `acc_buf` trên stack**), xen kẽ ghép dồn 4 nửa hàng và quy đổi f32 trước khi ghi ra đích.
   - Trong mỗi `blk_i` (`256` phần tử), loại bỏ hoàn toàn buffer giải nén trọng số trung gian trên stack (`UnpackedQ4K`/`Q6K`/`Q8`/`Q4`).
2. **Đóng gói `X` bám L1D theo unit-stride trong `prepare_repacked_panel` (`ops/matmul.rs`):**
   - Đảo vòng ngoài `for blk in 0..nb` kết hợp stack buffer `[BlockQ8_K; 16]` / `[BlockQ8_0; 16]` (~4,5 KB trong L1D) và ghi tuyến tính cache-line 64B, phân phối panel động qua `ThreadPool::parallel_for_panels` — kết hợp `gemm_tile8` bỏ nhân `mullo_epi32` trong vòng `k4` bằng áp scale ở tầng `sub` (`0..8`) giúp giảm **2× băng thông đọc `panel_i32`**.
3. **Ghi thẳng kết quả (`storeu_ps` / `transpose_8x8_store`) ra `slice` đầu ra:**
   - Trong [`dispatch_repacked_tile`](../engine/src/ops/matmul.rs#L844-L900), khi `b >= 16` ghi trực tiếp kết quả `acc[r]` ra `[row + r, t0..t0 + cb]` (chỉ fallback buffer nhỏ ở phần dư `r >= rem_rows` hoặc `cb < 16`), xóa bỏ bước copy trung gian `stack_buf`.

### 5.3 Nâng `dot_i8_i8_avx512` lên `vpdpbusd` 64 phần tử/lượt (`KV Q8_G` Prefill)

- Hiện tại [`dot_i8_i8_avx512`](../engine/src/ops/simd/avx512.rs#L579-L603) đọc 32 byte/lượt qua `cvtepi8_epi16 + madd_epi16`, làm prefill `Q4_K_M KV q8` (`558.6 tok/s`) thua `KV f16` (`721.1 tok/s`) tới 23%.
- Khi có `avx512vnni`: ở hàm `dot_i8_i8_avx512` (gọi nhiều lần trong `flash_kv_group_online`), dùng `u = k_i8 ^ 0x80` (`u8 = k + 128`) rồi `_mm512_dpbusd_epi32(acc, u_64, q_64)` (64 phần tử/lượt = gấp đôi tốc độ!) và trừ đi `128 * sum_q` tính 1 lần theo nhóm `G = 32` cho mỗi Q head, cho `dot_i8_i8` (được test đối chiếu **100% exact `i32`** với `scalar::dot_i8_i8` trên mọi độ dài).

---

## 6. Thiết kế chi tiết Gói C — GPU `wgpu` Decode & Split-K Flash-Decoding

### 6.1 Tải `array<vec4<f32>>` trong `matvec_*_subgroup.wgsl`

- Chuyển binding `2` của `matvec_{q4_k,q6_k,q8_0,q4_0,f16,f32}_subgroup.wgsl` từ `array<f32>` sang `array<vec4<f32>>` (1 lệnh load 128-bit thay vì 4 scalar load rời), dùng `p.x_offset >> 2u` làm base index.
- Bảo vệ an toàn ở [`GpuPipelines`](../engine/src/gpu/pipelines.rs) / [`dispatch_mat`](../engine/src/gpu/session.rs#L1265): chỉ chạy đường `vec4` khi `mat.in_dim % 4 == 0 && x_offset % 4 == 0` (mọi tensor `Q4_K`/`Q6_K`/`Q8_0`/`Q4_0` và kích thước chuẩn `Qwen3`/`MiniMind-3` đều chia hết 32/256; trường hợp lẻ ví dụ `lm_head` có offset lẻ fallback tự động về `matvec_smem_pipeline`).

### 6.2 Split-K Flash-Decoding dùng `subgroupAdd` (`flash_attn_decode_splitk.wgsl`)

- Hiện tại [`flash_attn_decode.wgsl`](../engine/src/gpu/shaders/flash_attn_decode.wgsl) chạy đúng `n_heads` (`16`) workgroup và thực hiện 6 `workgroupBarrier()` mỗi tile `32` KV — khi `n_kv >= 128..2048`, các Compute Unit trên Radeon 780M (12 CU = 24 WGP) bị thiếu occupancy.
- Triển khai **2-pass Split-K Flash-Decoding** kích hoạt tự động khi `n_kv >= 128` và `ctx.info.has_subgroups`:
- **Pass 1 & 2 (`flash_attn_decode_splitk.wgsl` gồm `pass_part` & `pass_reduce`):** Pass 1 chạy lưới `(n_heads, split_count, 1)` với `split_count = 2..8` (`n_kv.div_ceil(64).clamp(2, 8)`), dùng `subgroupShuffleXor(4u/2u/1u)` gộp dot-product trên thanh ghi và lưu `(m_s, l_s, o_s[head_dim])` vào `fa_split_meta_buf` / `fa_split_out_buf` (cấp phát 1 lần trong `GpuSession::new` → **0 GPU alloc**). Pass 2 (`pass_reduce`, `n_heads` workgroup `@workgroup_size(64)`) gộp online softmax qua các split thành `attn_out_buf`.
- Khi `n_kv < 128`, `!pipes.has_splitk_flash` (`eff_min_sg < 8`), `(head_dim & 3) != 0` hoặc `head_dim > 256`, giữ nguyên `flash_attn_decode.wgsl` 1-pass.

### 6.3 Fused `qk_norm_rope.wgsl` & Register-Blocked `8×4` `matmul_*.wgsl`

1. **`qk_norm_rope.wgsl`:**
   - Gộp `q_norm` + `k_norm` + `rope_q` + `rope_k` (hoặc `qk_norm` tại chỗ theo head + RoPE ngay trước khi thoát shader bằng register `shared/subgroup`) cho `q_buf`/`k_buf` trên cả layout `FusedQkv`, `FusedQkSplitV`, và `Split`.
   - Cắt giảm từ `4` dispatch (`q_norm`, `k_norm`, `rope_q`, `rope_k`) xuống **`1–2` dispatch/layer** (giảm `~56–84` dispatch + memory barrier trên mỗi token `Qwen3-0.6B`).
2. **`matmul_{q4_k,q6_k,q8_0,q4_0}.wgsl` nâng micro-tile lên `8×4`:**
   - Dùng `@workgroup_size(16, 8, 1)` giữ `var<workgroup> <= 16.384 B` (an toàn cho mọi GPU WebGPU), mỗi thread tính `8 rows × 4 cols` (tăng mật độ FMA/LDS read). Đã kiểm chứng A/B trên Radeon 780M: prefill `Q4_K_M` đạt **`800.9 tok/s` (`-n 16`)** / **`789.1 tok/s` (`KV q8`)**, vượt mốc `v0.5.0` (`783.4 / 759.9 tok/s`).

### 7.1 Cờ CLI & Phụ thuộc

- `--repack-width <4|8|auto>` *(mới: `auto` chọn `W4` mặc định trên Zen 4 do decode nhanh hơn `+7.4%`; truyền `--repack-width 8` để ép `Repacked8x8`, `--no-repack` tắt hoàn toàn repack)*.
- `engine/Cargo.toml`: cập nhật `version = "0.6.0"`, giữ nguyên **0 crate mới**, bản build CPU mặc định giữ **0 crate proc-macro** (`memmap2 = "=0.9.5"`, `half = "=2.4.1"`).

### 7.2 Chính sách `unsafe` & Zero-Alloc

- Toàn bộ code mới trong `repack.rs`, `ops/matmul.rs`, `ops/flash_attn.rs`, `ops/norm.rs`, `ops/silu.rs`, `model/layer.rs`, `gpu/**`: **0 khối `unsafe`**.
- `unsafe` mới chỉ được phép trong `ops/simd/{avx512,avx2,neon}.rs` (`gemv_8rows_*`, `gemm_tile8_*`, `gemv_4rows_q8_0_vnni512`, `dot_i8_i8_vnni`, `_mm_prefetch`) và `thread_pool.rs` (`parallel_for_mut_static`, `parallel_for_batch_static`, `parallel_for_panels` dùng lại hạ tầng `run_job`/`WaitRemainingGuard`), bắt buộc kèm `// SAFETY:`.

### 7.3 Kiểm thử bắt buộc (`tests/v6_perf_kernels.rs`, `tests/gpu_parity.rs`, `tests/zero_alloc.rs`)

| Tệp test | Yêu cầu kiểm chứng |
|---|---|
| `engine/tests/v6_perf_kernels.rs` *(mới)* | 1) Đối chiếu `gemv_8rows_*`, `gemm_tile8_*`, `gemv_4rows_q8_0_vnni512`, `dot_i8_i8` VNNI khớp `scalar` (`< 1e-4` float, bit-exact `i32`).<br>2) Đối chiếu `rmsnorm_quantize_*` & `swiglu_quantize_*` khớp bước tách rời (`< 1e-5` / `cos > 0.99999`).<br>3) Kiểm chứng `Repacked8x8` + `parallel_for_batch_static` khớp `1T == 8T` bit-exact và khớp `--no-repack` (`max_abs < 1e-4`) cho cả `out_dim` không chia hết 8 (ví dụ `37`, `109`). |
| [`engine/tests/gpu_parity.rs`](../engine/tests/gpu_parity.rs) | Thêm `test_gpu_flash_attn_splitk_matches_1pass_all_lengths` (`n_kv` ∈ `[1, 31, 32, 127, 128, 129, 257, 513]` × `F32`/`F16`/`Q8_G`, xác nhận `gpu_decode_allocs() == 0` khi `n_kv >= 130`), `test_gpu_qk_norm_rope_matches_cpu`, và `test_gpu_matvec_unaligned_x_offset_fallback`. |
| [`engine/tests/zero_alloc.rs`](../engine/tests/zero_alloc.rs) | Xác minh `ALLOC_COUNT == 0` trong `Session::step` khi bật cả `Repacked8x8`, `fused norm/swiglu+quant`, `parallel_for_batch_static`, và `KV Q8_G`. |

### 7.4 Definition of Done v6

- [x] `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo clippy --features gpu-wgpu --all-targets -- -D warnings`, `cargo clippy --target aarch64-unknown-linux-gnu --lib -- -D warnings` sạch (0 cảnh báo).
- [x] `cargo test --release` (gồm 129 unit test + toàn bộ integration suites) và `MM_REQUIRE_GPU=1 cargo test --release --features gpu-wgpu -- --test-threads=1` (19/19 `gpu_parity`) xanh **100%**; build CPU mặc định giữ **0 proc-macro**.
- [x] Không có khối `unsafe` ngoài ranh giới `CODING_STANDARDS.md §3` (đã guard biên `blk_i + 2 < nb` cho mọi `_mm_prefetch` trong `avx512.rs`).
- [x] Chạy benchmark đối đầu với `llama.cpp b13141` (`-pg 512,128`, `Qwen3-0.6B Q4_K_M` & `Q8_0`), ghi vào [`bench/results.csv`](../bench/results.csv) (0 UTF-8 BOM).
- [x] Cập nhật [`CODING_STANDARDS.md`](../CODING_STANDARDS.md), [`engine/README.md`](../engine/README.md), [`docs/B-engine-manual.md`](B-engine-manual.md).

---

## 8. Hiệu năng mục tiêu của v6 (`0.6.0`)

Đo trên máy chuẩn `AMD Ryzen 7 7840HS + AMD Radeon 780M` (`Qwen3-0.6B`, `pp512 / tg128`, 8T):

| Cấu hình đo (`Qwen3-0.6B`, 8T) | Engine B `v0.5.0` | `llama.cpp b13141` (`-pg 512,128`) | Mục tiêu `Engine B v6` (`0.6.0`) | Đóng góp chính |
|---|---:|---:|---:|---|
| **`Q4_K_M` · CPU 8T `KV f16`** | `721.1 / 73.0` | `1669.69 / 100.22` | Prefill **`>= 1.350–1.600`** · Decode **`>= 95–102 tok/s`** | **Chạm/vượt `llama.cpp` CPU Decode** + tăng prefill **~2×** (`Gói A + B`) |
| **`Q4_K_M` · CPU 8T `KV q8`** | `558.6 / 63.5` | `1537.65 / 36.98` | Prefill **`>= 1.200–1.450`** · Decode **`>= 80–90 tok/s`** | Thắng `llama.cpp` CPU `q8` decode **> 2.2×** + `dpbusd` prefill |
| **`Q8_0` · CPU 8T `KV f16`** | `661.2 / 47.0` | `1581.98 / 56.49` | Prefill **`>= 1.300–1.550`** · Decode **`>= 55–60 tok/s`** | **Bằng/vượt `llama.cpp` `Q8_0` CPU Decode** (`512-bit` GEMV) |
| **`Q4_K_M` · Full-GPU `wgpu` `KV f16/q8`** | `783.4 / 66.6` | `2645.12 / 81.59` | Prefill **`>= 950–1.100`** · Decode **`>= 76–83 tok/s`** | **Tiệm cận/ngang GPU Decode `llama.cpp`** trong khuôn khổ `WGSL` chuẩn (`Gói C`) |
| **`Q8_0` · Full-GPU `wgpu` `KV f16`** | `653.3 / 39.8` | `2489.29 / 45.56` | Prefill **`>= 850–1.000`** · Decode **`>= 44–47 tok/s`** | **Ngang GPU `Q8_0` Decode `llama.cpp`** trên `wgpu` |

### 8.1 Kết quả thực đo `v0.6.0` & A/B trên `AMD Ryzen 7 7840HS + Radeon 780M`

1. **A/B trên GPU `wgpu` (`Qwen3-0.6B`, Radeon 780M, chưa throttled):**
   - `matmul_*` `8×4` (`-n-prompt 512 -tokens 16`): đạt **`800.9 tok/s`** (`797.2 tok/s` lượt 2), vượt `v0.5.0` (`783.4 tok/s`) → giữ nguyên shader `8×4`.
   - Full-GPU `Q4_K_M + KV f16`: `783.4 / 68.7 tok/s` (`+2.1 tok/s` decode so với `v0.5.0` `66.6`).
   - Full-GPU `Q4_K_M + KV q8`: **`789.1 / 71.3 tok/s`** (vượt `v0.5.0` `759.9 / 66.5` ở cả prefill & decode nhờ Split-K + `vec4` `x_buf` + fused `qk_norm_rope`).
   - Full-GPU `Q8_0 + KV f16`: **`685.8 / 40.6 tok/s`** (vượt `v0.5.0` `653.3 / 39.8`).
2. **A/B trên CPU 8T (`--repack-width 4` vs `--repack-width 8`, chưa throttled):**
   - `Qwen3-0.6B Q4_K_M + KV f16`: `W4` = `508.2 / 63.6 tok/s` vs `W8` = `509.7 / 59.2 tok/s` (`W4` decode nhanh hơn `+7.4%` → đặt `RepackWidth::Auto => W4`).
   - `MiniMind-3 Q4_K_M + KV q8`: `W4` = `3053.8 / 306.6 tok/s` vs `W8` = `2801.6 / 323.3 tok/s` (đạt tới `4593.3 tok/s` prefill ở chế độ panel coarse).
3. **Phiên đo sạch sau bản sửa cuối (`bench/results.csv`, `-pg 512,128`):**
   - Tại thời điểm chạy phiên đo CSV cuối sau chuỗi test dài (`6m54s`), chế độ *Windows Balanced* giảm băng thông/điện năng nền làm cả `llama-bench.exe` (`-ngl 0`) lẫn `engine.exe` CPU cùng giảm so với lúc idle: `llama.cpp b13141` đo tức thời đạt **`1499.36 / 35.29 tok/s`** (so với **`1650.67 / 93.10 tok/s`** đầu phiên), còn `Engine B v0.6.0` đạt **`449.0 / 29.9 tok/s`** (`Q4_K_M CPU f16`), **`350.1 / 24.9 tok/s`** (`CPU q8`), **`751.0 / 60.0 tok/s`** (`GPU f16`), **`746.2 / 62.8 tok/s`** (`GPU q8`), **`375.4 / 19.9 tok/s`** (`Q8_0 CPU f16`), **`641.6 / 38.5 tok/s`** (`Q8_0 GPU f16`), và `MiniMind-3 CPU` **`2901.8 / 241.8 tok/s`**.

### 8.2 Bản vá hiệu năng CPU `v0.6.1` (Post-mortem `v0.6.0` & Kết quả đối đầu cùng thời điểm)

Bản vá `v0.6.1` xử lý dứt điểm 4 nút thắt CPU được phát hiện sau phân tích hồ sơ `v0.6.0`, giữ nguyên **0 crate mới / 0 proc-macro** và **0 `unsafe` ngoài `ops/simd/` + `thread_pool.rs`**:

1. **`ThreadPool` dynamic work-stealing grain `clamp(1, 16)` + GQA KV-sharing (`flash_kv_group_online`):** Thay toàn bộ 5 điểm gọi static GEMV split trong `ops/matvec.rs` về lại `parallel_for_mut` / `parallel_for_batch` với `grain = (total_chunks / (num_threads * 8)).clamp(1, 16)` (loại bỏ hiện tượng 7 luồng ngủ kernel `Condvar` chờ 1 straggler trên Windows và khôi phục scale đa luồng `8T > 6T`); gộp các Q head cùng `kv_head` trong `flash_attention_decode_with_pool` (`2..=8`) để đọc K/V 1 lần dùng chung.
2. **SIMD bit-exact `quantize_block_q8_k`/`q8_0`, SIMD `rmsnorm_scale_slice` & SIMD `f64 → f32` `swiglu_slice`:** Triệt tiêu hoàn toàn lệnh gọi `ucrtbase.dll!roundf` (~102,76M lần/`pp512`) bằng làm tròn ties-away bit-exact AVX-512/AVX2 trong thanh ghi, và triệt tiêu `ucrtbase.dll!expf` (~44,04M lần/`pp512`) bằng `exp(-g)` đa thức bậc 9 trên `__m512d`/`__m256d` (`cvtpd_ps`) khớp chuẩn 0,5-ULP (`minimind3-q8_0` đạt `top1 = 99.27%`, `qwen3-q4_k_m+kv_q8` đạt `ΔPPL = 6.26% < 7.5%`).
3. **L1D-blocked `MT = 8` 2-panel-paired `gemm_mtile4_*` + `DEFAULT_PREFILL_BATCH = 512`:** Đọc `20.25 KB` panel + `8 KB` `TileGroupAcc` gói gọn trong L1D `32 KB`, bỏ copy tạm `stack_buf` khi `b > 64` ở `dispatch_repacked_tile`, và gộp `pp512` thành 1 lượt quét trọng số.
4. **Đóng gói `RepackedWeights` song song bằng `std::thread::scope` (`0 unsafe`):** Chia song song cả danh sách tầng và từng tensor lớn (`>= 32.768` block như `lm_head`) tối đa 8 luồng.

**Đo đối đầu cùng thời điểm (`v0.6.1` vs `v0.6.0` vs `llama-bench.exe b13141`, `-p 512 -n 128`, chế độ *Windows Balanced*):**

| Cấu hình (`8T`, `pp512 / tg128`) | `v0.6.0` (CSV) | `v0.6.1` (CSV) | `llama.cpp b13141` (cùng thời điểm) | Ghi chú `v0.6.1` |
|---|---:|---:|---:|---|
| **`Qwen3 Q4_K_M` · CPU 8T (`f16`)** | `449.0 / 29.9` *(load ~500ms)* | **`522.5 / 70.4`** *(load `194.2 ms`)* | `1662.20 / 93.65` | Decode **+135.5%** vs `v0.6.0`; `6T = 453.2 / 64.9` → `8T` thắng `6T` rõ rệt |
| **`Qwen3 Q4_K_M` · CPU 8T (`q8`)** | `350.1 / 24.9` *(load 493.8ms)* | **`408.1 / 61.7`** *(load `198.5 ms`)* | `1416.47 / 33.65` | Decode **+147.8%** vs `v0.6.0`; **VƯỢT `llama.cpp` CPU `q8_0` decode +83.4%** |
| **`Qwen3 Q4_K_M` · Full-GPU (`f16`)** | `751.0 / 60.0` | **`771.3 / 65.8`** *(load `157.1 ms`)* | `2654.06 / 81.94` | Đạt **80.3%** GPU decode `llama.cpp` |
| **`Qwen3 Q4_K_M` · Full-GPU (`q8`)** | `746.2 / 62.8` | **`792.9 / 71.6`** *(load `165.1 ms`)* | `2277.92 / 77.40` | Đạt **92.5%** GPU decode `llama.cpp` |
| **`Qwen3 Q8_0` · CPU 8T (`f16`)** | `375.4 / 19.9` *(load 554.8ms)* | **`458.2 / 46.9`** *(load `197.6 ms`)* | `1569.87 / 55.11` | Decode **+135.7%** vs `v0.6.0`; đạt **85.1%** CPU decode `llama.cpp` |
| **`Qwen3 Q8_0` · Full-GPU (`f16`)** | `641.6 / 38.5` | **`690.6 / 40.6`** *(load `173.6 ms`)* | `2454.69 / 45.29` | Đạt **89.6%** GPU decode `llama.cpp` |
| **`MiniMind-3` (`64M`) · CPU 8T (`q8`)** | `2901.8 / 241.8` *(load 39.4ms)* | **`3265.9 / 478.1`** *(load `13.3 ms`)* | — | Decode **~2×** `v0.6.0`; giảm `load_ms` **66.2%** |

*(Ghi chú: để đưa GPU Prefill lên `2.500+ tok/s` ngang `VK_KHR_cooperative_matrix`, xem [`docs/B-v7-spec.md`](B-v7-spec.md).)*

---

## 9. Phân rã công việc (6 Seams dọc)

| Seam | Nội dung | Thời gian ước lượng | Phụ thuộc |
|---|---|---:|---|
| **1** | Gói A.1–A.2: `ThreadPool::parallel_for_batch_static` + tối ưu `gemv_4rows_{q6k,q8_0,q4_k}` + `_mm_prefetch` | 1 ngày | — |
| **2** | Gói A.3: Fused `rmsnorm_quantize_*` & `swiglu_quantize_*` nối vào `model/layer.rs` + test `zero_alloc` | 0.5 ngày | — |
| **3** | Gói B.1–B.2: `Repacked8x8` (`0 unsafe`, `--repack-width`) + Zero-Stack `zmm` `gemm_tile8_*` & `gemv_8rows_*` | 2 ngày | Seam 1 |
| **4** | Gói B.3: `dot_i8_i8` `_mm512_dpbusd_epi32` (KV `Q8_G` prefill) + `tests/v6_perf_kernels.rs` | 0.5 ngày | Seam 3 |
| **5** | Gói C: `matvec_*_subgroup` `vec4` `x_buf` + Split-K Flash-Decoding + `qk_norm_rope.wgsl` + `8×4` `matmul_*.wgsl` | 1.5 ngày | — |
| **6** | Benchmark đối đầu `llama.cpp`, kiểm thử toàn diện & cập nhật tài liệu | 0.5 ngày | Seam 1–5 |

---

## 10. Rủi ro và cách né

| Rủi ro | Cách phát hiện sớm | Cách xử lý |
|---|---|---|
| `Repacked8x8` tăng RAM model trên máy ít RAM | Kiểm `memory_bytes()` và RSS peak trên `Qwen3-0.6B` | Bố cục gọn `1.184 B` (~480 MB cho Qwen3 `Q4_K_M`, tăng ~100 MB so với đĩa) + giữ `--repack-width 4` và `--no-repack` |
| Static split mất cân bằng khi một vài core bị ứng dụng nền chiếm | Micro-bench `Q4_K_M` với/không tải nền & A/B `6T` vs `8T` | **`v0.6.1` đã chuyển GEMV về lại dynamic work-stealing** với `grain` giới hạn `clamp(1, 16)`; giữ riêng cho `flash_attn_prefill` & `FusedQkSplitV` |
| Split-K `flash_attn_decode_splitk.wgsl` sai số online softmax ở `n_kv` biên | `test_gpu_flash_attn_splitk_matches_1pass_all_lengths` | Kiểm tra chia đều `split_len`, bỏ qua split rỗng (`l_s == 0.0`) khi gộp ở pass 2 |
| `array<vec4<f32>>` trong `matvec_*_subgroup.wgsl` gặp `x_offset` không chia hết 4 | Kiểm thử `in_dim % 4 != 0` hoặc `x_offset % 4 != 0` | Dispatch kiểm tra `in_dim.is_multiple_of(4) && x_offset.is_multiple_of(4)`, nếu không tự fallback `matvec_smem_pipeline` |

---

## Phụ lục A — Sơ đồ byte `RepackedQ4KBlock8` (`MR = 8` hàng xen kẽ 4-byte)

```text
#[repr(C, align(32))]
pub struct RepackedQ4KBlock8 {
    // 4 chunk (c = 0..4, mỗi chunk 64 trọng số: 32 lo + 32 hi trong nibble):
    // Với mỗi cặp (k4 = 0..8, nhóm 4 byte) và hàng (r = 0..8):
    //   qs[c][k4][r] = [u8; 4] chứa 8 nibble (4 byte lo của k4 và 4 byte hi ở nửa trên)
    // → Một lệnh `_mm512_loadu_si512(qs[c][k4].as_ptr())` tải ngay 8 hàng × 4 byte!
    // (dùng loadu vì kích thước struct 1.184 B chia hết 32, không chia hết 64)
    pub qs: [[[[u8; 4]; 8]; 8]; 4], // 1.024 byte (offset 0, align 32)
    pub sc: [[u8; 8]; 8],           //    64 byte (offset 1.024)
    pub mins: [[u8; 8]; 8],         //    64 byte (offset 1.088)
    pub dm_f16: [[u16; 2]; 8],      //    32 byte (offset 1.152)
}
// Tổng: 1.184 byte / (8 hàng × 256 phần tử) ≈ 148 B/row/superblock
// (chỉ +2.8% so với 144 B/block gốc trên đĩa!)
```
