# Spec kỹ thuật — Engine suy luận v5 (Rust)

| Trường | Giá trị |
|---|---|
| Phiên bản tài liệu | 1.0 |
| Trạng thái | Đã triển khai (`v0.5.0`) |
| Phạm vi | Bản v5 (`0.5.0`) của engine ở [`docs/B-engine-suy-luan-rust.md`](B-engine-suy-luan-rust.md) (Gói 1 GPU + Gói 2 CPU) |
| Kế thừa | [`B-v0-spec`](B-v0-spec.md) · [`B-v1-spec`](B-v1-spec.md) · [`B-v2-spec`](B-v2-spec.md) · [`B-v3-spec`](B-v3-spec.md) · [`B-v4-spec`](B-v4-spec.md) (`v0.4.0`, 209 CPU test & 220 GPU test xanh) |
| Nguyên tắc chủ đạo | **Xoá bỏ 4 nút thắt lõi GPU/CPU để vượt `llama.cpp` ở GPU Decode & CPU `KV q8` và bắt kịp `ggml-cpu-zen4` ở CPU Prefill/Decode — giữ 0 crate mới, 0 proc-macro mặc định, 0 `unsafe` ở GPU/Server/Grammar, 0 cấp phát đường nóng** |

---

## 1. Mục tiêu và phạm vi

### 1.1 Bài toán của v5

Từ bảng benchmark đối đầu trực tiếp trên máy thật (`AMD Ryzen 7 7840HS` + `AMD Radeon 780M Graphics`, cùng file trọng số `Qwen3-0.6B`, `pp512` / `tg128`, 8 luồng — xem [`docs/B-engine-manual.md §6.6`](B-engine-manual.md)), Engine B `v0.4.0` có nền kiến trúc đúng đắn và đường nóng sạch, nhưng đang thua `llama.cpp` (`b13141`) ở 4 điểm đo cụ thể:

| Biến thể & Chế độ (`Qwen3-0.6B`, 8T) | Engine B `v0.4.0` (`pp512` / `tg128`) | `llama.cpp b13141` (`pp512` / `tg128`) | Nguyên nhân gốc trong mã nguồn `v0.4.0` |
|---|---:|---:|---|
| **`Q4_K_M` · CPU `KV f16`** | `104.0 / 12.8 tok/s` | `1500.1 / 94.9 tok/s` | 1) [`ops/flash_attn.rs`](../engine/src/ops/flash_attn.rs#L138-L143) giải `half::f16::to_f32()` scalar đơn luồng cho cả 16 Q-heads.<br>2) `DEFAULT_PREFILL_BATCH = 32` ([`ops/matmul.rs`](../engine/src/ops/matmul.rs#L15)) đọc lại `376 MB` trọng số **16 lần** và giải nén scale `128` lần. |
| **`Q4_K_M` · CPU `KV q8`** | `161.4 / 25.0 tok/s` | `1433.7 / 35.8 tok/s` | Chưa có Weight Repacking + 4-row GEMV + Fused `QKV`/`GateUp`; ngoài ra KV `q8` hiện dùng 1 scale/head nên làm `Qwen3-0.6B` tụt top-1 (`66.09%`). |
| **`Q4_K_M` · Full-GPU (`KV q8`)** | `468.4 / 51.6 tok/s` | `2391.4 / 80.5 tok/s` | 1) [`gpu/session.rs`](../engine/src/gpu/session.rs#L791-L835) chạy **2 lần `queue.submit` + `poll_wait()`** và copy **`608 KB` logits** mỗi token.<br>2) [`matvec_q4_k.wgsl`](../engine/src/gpu/shaders/matvec_q4_k.wgsl#L20) làm **1 hàng / workgroup** qua `smem[64]` + barrier thay vì `subgroupAdd`, và tách rời `Q/K/V`, `Gate/Up`. |
| **`Q8_0` · Full-GPU (`KV f16`)** | `534.3 / 31.1 tok/s` | `2445.7 / 45.9 tok/s` | Tương tự trên: chưa có `subgroup` 4-row GEMV + GPU argmax + fused `QKV`/`GateUp` + `BK=64` prefill tile. |

> **Phát hiện quan trọng từ toolchain hiện tại:** Trong `wgpu = "=24.0.5"` / `naga = "=24.0.0"`, frontend WGSL hỗ trợ `@builtin(subgroup_invocation_id)`, `@builtin(subgroup_id)`, `@builtin(subgroup_size)`, `subgroupAdd`, `unpack2x16float`, `unpack4xI8`, `unpack4xU8`, **nhưng chưa hỗ trợ** `enable f16;`, `dot4I8Packed` hay `KHR_coopmat` (`enable chromium_experimental_subgroup_matrix`). Mọi shader v5 trên `wgpu` bắt buộc tuân thủ tập lệnh chuẩn của `naga 24.0.0`.

### 1.2 Phạm vi kỹ thuật (Gói 1 + Gói 2)

| Hạng mục | Nội dung hỗ trợ ở v5 (`0.5.0`) |
|---|---|
| **Gói 1 — GPU `wgpu` Fast Path** | 1) Gộp **1 `queue.submit`** mỗi token + compute shader `argmax_topk.wgsl` đọc **`4 B` (greedy)** hoặc **`1.024 B` (top-128)** thay cho `608 KB`.<br>2) **Fused GPU matrices**: ghép `attn_qkv` và `ffn_gate_up` ngay lúc upload khi cùng `GgmlType`.<br>3) Bộ shader **`matvec_*_subgroup.wgsl`** (`4 hàng / subgroup`, `subgroupAdd`, tải `vec4<f32>` 1 lần, 0 shared memory barrier; tự fallback về `smem` khi `has_subgroups == false`).<br>4) Nâng cấp **`matmul_*.wgsl`** (`BK = 64`, nạp `vec4<f32>`, giữ `w_tile` + `x_tile` ≤ `16–24 KB`). |
| **Gói 2 — CPU Fast Path & KV `Q8_G`** | 1) **Weight Repacking** (`MR = 4` hàng xen kẽ căn lề 64-byte + giải mã sẵn `eff_scale`/`eff_min`, kèm `--no-repack`).<br>2) **Fused `QKV`/`GateUp`** trên CPU (1 lần quantize `x`, 1 barrier `ThreadPool`).<br>3) **True L2-Tiled Int8 GEMM** (`--prefill-batch` mặc định **`256`**, trần **`512`**, giữ 4 hàng trọng số trong L1 quét hết `NR = 8` token × toàn bộ `B` token trong 1 lần đọc DRAM).<br>4) **4-row GEMV (`gemv_4rows`)** cho decode trên `AVX-512` (VNNI), `AVX2`, `NEON`, `Scalar`.<br>5) **Vectorized `axpy_f16`** + **Multi-Head Parallel `flash_attention_decode`** trên `ThreadPool`.<br>6) **Sub-group KV `Q8_G`** (`G = 32` cho `head_dim = 128/96`, `G = 16` cho `head_dim = 80`) đồng bộ 100% CPU ↔ GPU. |
| **Chính sách bất biến** | Giữ **0 crate mới** (`Cargo.toml` chỉ thêm version bump `0.5.0`), **0 proc-macro** mặc định, **0 `unsafe`** trong `gpu/` / `server/` / `grammar/` / `json.rs` / `speculative.rs`, **0 heap alloc** & **0 GPU buffer alloc** trên đường nóng decode. |

### 1.3 Mô hình dùng để kiểm chứng

| Mô hình | Thông số đặc trưng | Mục tiêu kiểm chứng v5 |
|---|---|---|
| `selftest.gguf` | `D=8` (`G < 32`) | Test nhanh CI, `zero_alloc`, parity 4-row repack & GPU subgroup |
| `Part A 78M` (`minimind`) | `D=80` (`G=16`), non-256 fallback (`Q4_0`/`Q8_0`) | Kiểm chứng sub-group `G=16`, fallback `Q4_0`/`Q8_0` khi `ffn_len`/`d_model` không chia hết `256` |
| `MiniMind-3` (64M) | `L=8, d=768, D=96, V=6400` | Test parity `f32`/`f16`/`q8_g`, tốc độ CPU `>= 400 tok/s` decode |
| `Qwen3-0.6B` (`Q4_K_M`, `Q8_0`) | `L=28, d=1024, D=128, V=151936` | Nghiệm thu mục tiêu đối đầu trực tiếp với `llama.cpp b13141` (`§8`) và phục hồi `top-1` KV `Q8_G` (`§7.2`) |

---

## 2. Không nằm trong phạm vi (non-goals của v5)

| Không làm ở v5 | Chuyển sang | Lý do |
|---|---|---|
| Backend Vulkan SPIR-V thủ công (`ash` + `VK_KHR_cooperative_matrix`) / `cudarc` / Metal `simdgroup_matrix` | Gói 3 / v6 | Giữ đúng Gói 1 + Gói 2 trên `wgpu` & Rust `std`, tránh kéo bindgen/C-SDK làm gãy triết lý zero-dependency |
| All-on-GPU Speculative Decoding không round-trip CPU | Gói 3 / v6 | Gói 3 sẽ ghép sau khi GPU 1-submit & subgroup decode ổn định |
| PagedAttention khối ảo 16-token & Continuous Batching GPU | v6+ | Nằm ngoài Gói 1 + Gói 2 |
| `MoE`, Vision/Multimodal, `SentencePiece`, `Full Jinja2`, `Q2_K`/`Q3_K`/`IQ*`, Dynamic LoRA | Sau | Giữ nguyên ranh giới trong [`docs/B-engine-manual.md §1`](B-engine-manual.md) |

---

## 3. Sản phẩm bàn giao

| # | Sản phẩm | Tệp đích dự kiến |
|---|---|---|
| D1 | GPU Single-Submit + GPU Argmax/Top-K + Fused `QKV`/`GateUp` GPU | [`engine/src/gpu/session.rs`](../engine/src/gpu/session.rs), [`engine/src/gpu/buffer.rs`](../engine/src/gpu/buffer.rs), [`engine/src/gpu/pipelines.rs`](../engine/src/gpu/pipelines.rs), `engine/src/gpu/shaders/argmax_topk.wgsl` |
| D2 | Shader `matvec_*_subgroup.wgsl` (4-row/subgroup, 0 barrier) & nâng cấp `matmul_*.wgsl` (`BK=64`) | `engine/src/gpu/shaders/matvec_*_subgroup.wgsl`, `engine/src/gpu/shaders/matmul_*.wgsl` |
| D3 | CPU Weight Repacking (`--no-repack`) + Fused `QKV`/`GateUp` + True L2-Tiled Int8 GEMM (`prefill-batch` lên `512`) + `gemv_4rows` | `engine/src/model/repack.rs`, [`engine/src/model/weights.rs`](../engine/src/model/weights.rs), [`engine/src/ops/matmul.rs`](../engine/src/ops/matmul.rs), [`engine/src/ops/matvec.rs`](../engine/src/ops/matvec.rs), [`engine/src/ops/simd/`](../engine/src/ops/simd/) |
| D4 | CPU Vectorized `axpy_f16` + Multi-Head Parallel `flash_attention_decode` + Sub-group KV `Q8_G` (CPU + GPU) | [`engine/src/kv_cache.rs`](../engine/src/kv_cache.rs), [`engine/src/ops/flash_attn.rs`](../engine/src/ops/flash_attn.rs), [`engine/src/gpu/kv_cache.rs`](../engine/src/gpu/kv_cache.rs), `engine/src/gpu/shaders/{kv_append,kv_shift_rope,flash_attn_*}.wgsl` |
| D5 | Bộ kiểm thử v5 | `engine/tests/v5_perf_kernels.rs` + mở rộng [`tests/gpu_parity.rs`](../engine/tests/gpu_parity.rs), [`tests/quant_quality.rs`](../engine/tests/quant_quality.rs), [`tests/zero_alloc.rs`](../engine/tests/zero_alloc.rs) |
| D6 | Benchmark đối chiếu `llama.cpp` + cập nhật tài liệu | [`bench/results.csv`](../bench/results.csv), [`CODING_STANDARDS.md`](../CODING_STANDARDS.md), [`engine/README.md`](../engine/README.md), [`docs/B-engine-manual.md`](B-engine-manual.md) |

---

## 4. Thiết kế chi tiết Gói 1 — GPU `wgpu` Fast Path (`0 unsafe`)

### 4.1 Gộp 1 `queue.submit` & GPU Argmax / Top-K (`gpu/session.rs`, `argmax_topk.wgsl`)

Hiện tại ở [`GpuSession::step_gpu`](../engine/src/gpu/session.rs), mỗi token chạy **Submit #1** (`forward_gpu` + `poll_wait`) rồi **Submit #2** (`copy_buffer_to_buffer` `logits_buf -> logits_staging` + `poll_wait`) cho toàn bộ `V * 4 = 607.744 byte`. v5 hợp nhất thành **đúng 1 lần `queue.submit` + 1 lần `poll_wait`** theo 2 chế độ trong cùng `CommandEncoder`:

1. **Đường nhanh GPU Candidate Selection (`argmax_topk.wgsl`):**
   - Điều kiện kích hoạt an toàn (giữ **tính đúng tuyệt đối 100%** cho sampling & grammar):
     - `grammar.is_none() && repeat_penalty == 1.0 && logits_out_requested == false`, và
     - `temperature == 0.0` (chỉ cần Top-1 → copy `8 byte`: `u32 best_id` + `f32 best_val`), **hoặc** `top_k > 0 && top_k <= GPU_CAND_CAP` (`GPU_CAND_CAP = 128` → copy `128 * 8 = 1.024 byte`).
   - Kiến trúc 2 pass trong cùng `ComputePass` (vẫn dùng buffer tĩnh cấp phát sẵn trong `GpuSession::new`, **0 GPU buffer alloc**):
     - **Pass 1 (`argmax_reduce_pass1`):** chia `V` (`151.936`) thành `N_WG = V.div_ceil(256)` nhóm (`594` workgroup); mỗi nhóm tìm `(best_val, best_idx)` cục bộ (khi `temp == 0`) hoặc tìm top-`K` ứng viên trên mỗi dải (khi `top_k <= 128` dùng mảng thanh ghi/workgroup bitonic merge nhỏ), ghi ra buffer trung gian `cand_stage_buf` (`cap = 1024 * 128 * 8 B ≈ 1 MB` cấp phát 1 lần).
     - **Pass 2 (`argmax_reduce_pass2`):** 1 workgroup rút gọn `cand_stage_buf` về `cand_out_buf` (`<= 1.024 B`), ngay sau đó ghi `encoder.copy_buffer_to_buffer(&cand_out_buf, 0, &cand_staging_buf, 0, copy_bytes)` trước `queue.submit`.
   - Tại CPU sau `poll_wait`: `Sampler` chạy `sample_candidates(&cand_pairs)` trên tối đa `128` phần tử (giữ nguyên thứ tự `temperature → top-k → top-p → ChaCha20Rng`, phân phối giống hệt quét toàn mảng `V` vì mọi phần tử ngoài `top_k` đều bị cắt trước `top_p`!).
2. **Đường fallback (`logits_out`, `grammar`, `repeat_penalty != 1.0`, `top_k == 0`, hoặc `top_k > 128`):**
   - Vẫn gắn thẳng `encoder.copy_buffer_to_buffer(&self.logits_buf, 0, &self.logits_staging, 0, v_bytes)` **bên trong cùng `CommandEncoder` của `forward_gpu`** trước `queue.submit`, xoá vĩnh viễn lần `submit` & `poll_wait` thứ hai.

### 4.2 Fused `attn_qkv` & `ffn_gate_up` trên GPU (`gpu/buffer.rs`, `gpu/session.rs`)

Khi nạp mỗi layer từ CPU sang GPU (`GpuModel::from_model`):
- Kiểm tra `lw.attn_q.ty == lw.attn_k.ty && lw.attn_q.ty == lw.attn_v.ty` và tổng kích thước byte hợp lệ:
  - Ghép 3 ma trận theo chiều hàng `[q_width + kv_width + kv_width, d_model]` thành **1 `GpuMatrix` `attn_qkv`** (tự chia slab nếu tổng kích thước vượt `max_storage_buffer_binding_size`).
  - Dùng buffer đầu ra liên tiếp `qkv_buf: [batch_cap, q_width + 2 * kv_width]` (hoặc ghi nối tiếp khi `batch == 1`: `decode` có `batch = 1` nên `qkv_buf[0..q_width]` là `Q`, `[q_width..q_width+kv_width]` là `K`, `[q_width+kv_width..]` là `V` **không cần copy**!). Với `batch > 1` (prefill), giữ shader hoặc dùng offset stride `row_stride` trong `q_norm`/`k_norm`/`rope`/`kv_append` để tránh copy.
- Tương tự với `lw.ffn_gate.ty == lw.ffn_up.ty`: ghép `[2 * ffn_len, d_model]` thành **`ffn_gate_up`**, xuất ra `gate_up_buf`, và chỉnh `swiglu.wgsl` đọc nửa đầu (`0..ffn_len`) làm `gate`, nửa sau (`ffn_len..2*ffn_len`) làm `up` (stride `2 * ffn_len` khi `batch > 1`).
- Lợi ích: mỗi token giảm từ `7` kernel dispatch ma trận/layer (`Q, K, V, O, Gate, Up, Down`) xuống **`4` dispatch/layer** (`QKV, O, GateUp, Down`) — trên 28 layer của `Qwen3-0.6B` giảm **`84` dispatch + `84` uniform push/token**, đồng thời vector `x` chỉ đọc từ L1/VRAM 1 lần cho cả `Q+K+V` và `Gate+Up`.

### 4.3 Bộ shader `matvec_*_subgroup.wgsl` tương thích `naga 24.0.0`

**Ràng buộc cứng trên `wgpu 24.0.5` / `naga 24.0.0`:**
- Chỉ dùng built-in WGSL đã có trong `naga 24.0.0`:
  - `enable subgroups;` (nếu adapter có `wgpu::Features::SUBGROUP` như `AMD Radeon 780M`: `subgroups=true`, `warp/wave size = 64`),
  - `@builtin(subgroup_invocation_id)`, `@builtin(subgroup_id)`, `@builtin(subgroup_size)`,
  - `subgroupAdd(v)`, `unpack2x16float(u)`, `unpack4xU8(u)`, `unpack4xI8(u)`.
- **Không dùng** `enable f16;`, `dot4I8Packed` (chưa được `naga 24.0.0` implement trong parser WGSL).

**Thuật toán `ROWS_PER_SG = 4` cho `matvec_{q4_k,q6_k,q8_0,q4_0,f16,f32}_subgroup.wgsl`:**
- Mỗi workgroup có `1` (hoặc `2`) subgroup (ví dụ `@workgroup_size(64, 1, 1)` khớp `wave64` của AMD RDNA3 và `2 × wave32` nếu dùng `subgroup_id`), tính đồng thời **`4` hàng trọng số liên tiếp** `r0 = base_row + 0..3`.
- Mỗi thread phụ trách 1 lane theo chiều `in_dim` (`k_lane = lid.x`):
  - **Đọc `x_buf` 1 lần bằng `vec4<f32>`** vào thanh ghi cục bộ (`xv0..xv1` = 4–8 `f32`) thay vì mỗi hàng đọc lại `x_buf` (giảm **4× băng thông đọc `x_buf`**).
  - Giải mã nibble/byte của cả 4 hàng `r0..r3` (sử dụng `unpack4xU8` / `unpack4xI8` để bung 4 trọng số trong 1 lệnh thay vì loop `for (b = 0..4)` bit-shift rời rạc), nhân tích luỹ vào `acc0, acc1, acc2, acc3: f32`.
  - Kết thúc vòng lặp `nb`: đúng `4` lệnh `let s0 = subgroupAdd(acc0); ...`, thread `subgroup_invocation_id == 0u` ghi `out_buf[row_start + r0..r3]` (**0 `var<workgroup>`, 0 `workgroupBarrier()`**).
- Chọn pipeline an toàn lúc tạo `GpuPipelines`:
  - Nếu `ctx.info.has_subgroups == true` → nạp `matvec_*_subgroup.wgsl`; nếu `false` (như DX12 trên driver chưa bật `SUBGROUP` hoặc `Microsoft Basic Render Driver`) → giữ nguyên `matvec_*.wgsl` (`smem`) của v3.

### 4.4 Nâng cấp `matmul_*.wgsl` (`BK = 64`, `vec4<f32>` loads)

- Trong [`matmul_q4_k.wgsl`](../engine/src/gpu/shaders/matmul_q4_k.wgsl), [`matmul_q6_k.wgsl`](../engine/src/gpu/shaders/matmul_q6_k.wgsl), [`matmul_q8_0.wgsl`](../engine/src/gpu/shaders/matmul_q8_0.wgsl), [`matmul_q4_0.wgsl`](../engine/src/gpu/shaders/matmul_q4_0.wgsl):
  - Nạp `x_buf` bằng `vec4<f32>` thay vì 4 scalar load, tăng `BK` từ `32` lên **`64`** (nếu kích thước shared `w_tile` + `x_tile` vẫn nằm gọn trong `32 KB` của RDNA3/Vulkan spec: ví dụ `BM=64, BN=32, BK=64` hoặc `BM=64, BN=64, BK=32` chọn qua micro-bench để giảm một nửa số `workgroupBarrier()`).
  - Thay loop bit-shift `for (b = 0..4)` bằng `vec4<f32>(unpack4xI8(...))` / `vec4<f32>(unpack4xU8(...))`.

---

## 5. Thiết kế chi tiết Gói 2 — CPU Repacked GEMM/GEMV, Parallel `F16` Flash-Attn & Sub-group KV `Q8`

### 5.1 Weight Repacking căn lề 64-byte (`engine/src/model/repack.rs`)

Khi `Model::load_with_options(&gf, opts)` nạp mô hình để suy luận trên CPU (mặc định bật `repack = true`; tắt khi truyền `--no-repack` hoặc chỉ chạy Full-GPU):

1. **Ghép Fused Weights trước khi đóng gói:** nếu `attn_q/k/v` cùng `GgmlType` → gộp hàng vào **`rep_attn_qkv`**; nếu `ffn_gate/up` cùng `GgmlType` → gộp vào **`rep_ffn_gate_up`**.
2. **Bố cục `RepackedTensor` theo dải `MR = 4` hàng liên tiếp (`n_tiles = out_dim.div_ceil(4)`):**
   - Mỗi tile 4 hàng lưu thành chuỗi các **Super-Block `MR=4`** liên tiếp nhau cho `blk = 0..nb`, căn lề `64 byte`:
   - **`RepackedQ4K` (256 phần tử / super-block, phục vụ `_mm512_dpbusd_epi32` VNNI & AVX2):**
     - `qs`: `[u8; 4 * 128]` = **`512 byte`** cho 4 hàng × 128 byte nibble (giữ nguyên nén 4-bit, sắp theo thứ tự khối con 64 phần tử xen kẽ 4 hàng để 1 lệnh tải đọc đủ nibble cho cả 4 hàng).
     - `eff_scales`: `[f32; 8 * 4]` = **`128 byte`** (lưu sẵn `d_w * sc[sub]` của cả 4 hàng ngay lúc load — **xoá sạch `f16_to_f32` và `unpack_q4_k_scales` khỏi vòng decode/prefill**!).
     - `eff_mins`: `[f32; 8 * 4]` = **`128 byte`** (lưu sẵn `dmin_w * m[sub]` của cả 4 hàng).
     - Tổng: `768 byte / (4 × 256 phần tử)` = `192 byte / block 256` (so với `144 byte` gốc GGUF: `Qwen3-0.6B Q4_K_M` tăng từ `376 MB` lên **`~475 MB`** RAM, nhỏ hơn giới hạn VPS/laptop phổ thông rất nhiều nhưng loại bỏ toàn bộ giải mã bit scale).
   - **`RepackedQ6K` (256 phần tử / super-block):**
     - Sắp lại thành **`4 × 256` byte `u8` có dấu đã cộng bù `-32` (`qs_i8`)** hoặc giữ nibble `ql+qh` xen kẽ 4 hàng + bung sẵn `eff_scales: [f32; 16 * 4]`. *Ưu tiên bung 6-bit thành `i8` (`256 B/row`) + `eff_scales [f32; 16*4]` nếu dung lượng mô hình Q6_K ở mức `<= 25%` số layer (`Q4_K_M` chỉ dùng `Q6_K` ở ~20% layer, tăng `~55 MB`), hoặc giữ `ql+qh` xen kẽ `208 B` + `eff_scales` `f32` khi model toàn `Q6_K` (`--repack-mode compact|fast`, mặc định `fast` tự chọn theo `Q4_K_M` vs full `Q6_K`).*
   - **`RepackedQ8_0` & `RepackedQ4_0` (32 phần tử / block):**
     - `qs`: `4 × 32 B = 128 B` (cho `Q8_0`) hoặc `4 × 16 B = 64 B` (cho `Q4_0`), đi kèm `scales: [f32; 4]` (`16 B`) giải mã sẵn từ `f16`.
   - **`F16` / `F32`:** giữ bản gốc zero-copy mmap nếu ở tile đầu ra lẻ hoặc chuyển `4-row` packed khi `out_dim >= 256`.
3. **Fallback an toàn:**
   - Khi bật `--no-repack` hoặc chạy `engine inspect` / `engine quantize`, **không** phân bổ bộ nhớ repack (0 overhead RAM lúc mở file).
   - Khi `Model` giữ cả `TensorView<'g>` (zero-copy) và `Option<RepackedWeights>` (tạo sau khi xác nhận chạy CPU/Hybrid decode): nếu bất kỳ chiều nào không chia hết block size → nhánh đó tự rơi về `TensorView` chuẩn của v2.

### 5.2 Fused `QKV`/`GateUp` & 4-Row GEMV cho Decode (`ops/matvec.rs`, `ops/simd/`)

Thêm hàm trong `KernelTable`:
- `gemv_4rows_q4k(rep_tile_bytes: &[u8], x_q8k: &[BlockQ8_K], nb: usize, out4: &mut [f32; 4])`
- `gemv_4rows_q6k`, `gemv_4rows_q8_0`, `gemv_4rows_q4_0`, `gemv_4rows_f16`

Luồng thực thi `matvec_repacked`:
1. Lượng tử hoá vector đầu vào `x` sang `Scratch.x_q8k` (hoặc `x_q8`) **1 lần duy nhất**.
2. Chia các **dải `MR = 4` hàng** (`0..n_tiles`) trên `ThreadPool` (chunk tối thiểu `>= 4` tile = `16` hàng = `64 byte` tránh false sharing):
   - Mỗi lần đọc 1 `xb: &BlockQ8_K` từ L1, kernel giữ các thanh ghi `zmm` chứa `xb.qs[..]` rồi nhân `_mm512_dpbusd_epi32` lần lượt với cả **4 hàng `w0..w3`** trong 1 nhịp → **giảm 4× băng thông đọc `x_q8k`** và giữ ALU SIMD bão hoà liên tục.
3. Gộp `matvec_qkv` và `matvec_pair` thành **1 lời gọi `ThreadPool`** trên `rep_attn_qkv` / `rep_ffn_gate_up`, cắt một nửa số barrier mỗi layer (từ `4` barrier matvec/layer xuống **`2` barrier matvec/layer**).

### 5.3 True L2-Tiled Int8 GEMM cho CPU Prefill (`ops/matmul.rs`)

Thay vì `DEFAULT_PREFILL_BATCH = 32` (đọc trọng số `512 / 32 = 16` lần) của v2:
1. Nâng `DEFAULT_PREFILL_BATCH` lên **`256`** và `MAX_PREFILL_BATCH` lên **`512`** (`BatchScratch` cấp phát sẵn `q8k_batch` cho `batch <= 512` token khi prefill — trên `Qwen3-0.6B` `d=1024`, `512 × 4 × 292 B ≈ 600 KB`, hoàn toàn nằm gọn trong L2/L3 cache `16 MB` của Ryzen 7 7840HS!).
2. Lượng tử hoá toàn bộ `X[0..B, in_dim]` sang `x_q8k[B, nb]` **1 lần duy nhất** trước khi vào `ThreadPool`.
3. Chia `ThreadPool` theo dải `MR = 4` hàng trọng số (`n_tiles`):
   - Tại mỗi `tile = 0..n_tiles`, worker xử lý theo **ô `MR × NR` = `4 hàng × 8 token`** (`t_col = 0, 8, 16, ... < B`):
     - Mở 1 tile trọng số `[nb]` vào cache L1 **đúng 1 lần**, chạy qua các nhóm `8` token (`acc[4][8]` bằng thanh ghi `zmm`), cộng kết quả ra `out[t_col..t_col+8, row..row+4]`.
     - Khi `B = 512`, `Qwen3-0.6B` đọc trọng số `Q4_K_M` từ DRAM **tối đa 1–2 lần** thay vì 16 lần như v2 (`Prefill: 161 → ~1.200–1.500+ tok/s`).
   - Ghi chú quan trọng về **tính tất định (`bit-exact` đa luồng)**: mỗi `tile` sở hữu `4` hàng đầu ra độc lập tuyệt đối, nên `1 luồng` và `8 luồng` vẫn **khớp từng bit (`bit-exact`)** như bất biến v1/v2.

### 5.4 Vectorized `axpy_f16` & Multi-Head Parallel `flash_attention_decode` (`ops/flash_attn.rs`, `ops/simd/`)

1. Thêm vào `KernelTable`:
   - `axpy_f16: fn(acc: &mut [f32], weight: f32, src_f16_bytes: &[u8])`
   - Hiện thực `AVX-512` (`_mm256_cvtph_ps` → `_mm512_cvtph_ps` + `_mm512_fmadd_ps`), `AVX2 + F16C` (`_mm256_cvtph_ps` + `_mm256_fmadd_ps`), `NEON` (`vcvt_f32_f16` + `vfmaq_f32` / fallback scalar khi không bật `fp16`), và `scalar` oracle.
   - Đưa luôn `axpy_f32`, `axpy_q8_scale(acc: &mut [f32], group_scales: &[f32], v_i8: &[i8], prob: f32)` vào `KernelTable` để khử vòng lặp scalar `O += p * V` ở cả `F32`, `F16`, `Q8`.
2. Song song hoá `flash_attention_decode` theo `q_head = 0..n_heads`:
   - Chữ ký mở rộng thêm `pool: Option<&ThreadPool>` (hoặc wrapper `flash_attention_decode_par`):
   - Khi `n_heads >= 4 && n_kv >= 64` (và `pool.is_some()`), tách `out: &mut [f32]` thành các slice rời `head_dim` cho từng `q_head` và chạy qua `pool.parallel_for(...)` (mỗi worker giữ `[f32; FLASH_BK]` và `[i8; STACK_HEAD_CAP]` trên stack → **0 heap alloc**, **bit-exact** tuyệt đối giữa 1 luồng và N luồng).

### 5.5 Nâng cấp KV Cache `Q8` theo Sub-group (`KvType::Q8`, đồng bộ CPU & GPU)

Khắc phục triệt để hạn chế đã biết trên `Qwen3-0.6B` (`top-1 = 66.09%` ở `KV q8` per-head do K-outlier ở `head_dim = 128`):
- Đặt hàm thuần:
  ```rust
  pub const fn kv_q8_group_size(head_dim: usize) -> usize {
      if head_dim >= 32 && head_dim.is_multiple_of(32) { 32 }
      else if head_dim >= 16 && head_dim.is_multiple_of(16) { 16 }
      else { head_dim.max(1) }
  }
  ```
  - `Qwen3-0.6B` (`D=128`) → `G = 32` (`4` scale/head)
  - `MiniMind-3` (`D=96`) → `G = 32` (`3` scale/head)
  - `Part A 78M` (`D=80`) → `G = 16` (`5` scale/head)
  - `selftest.gguf` (`D=8`) → `G = 8` (`1` scale/head)
- Bố cục lưu trữ thống nhất CPU `KvCache` (`kv_cache.rs`) & GPU `GpuKvCache` (`gpu/kv_cache.rs`):
  - `k_q`, `v_q`: giữ nguyên shape `[n_layers, n_ctx, n_kv_heads * head_dim]` (`i8` CPU / packed `u32` GPU).
  - `k_s`, `v_s`: mở rộng từ `[n_layers, n_ctx, n_kv_heads]` thành **`[n_layers, n_ctx, n_kv_heads * groups_per_head]`** (`f32`), trong đó `groups_per_head = head_dim / G`.
  - Dung lượng `KV Q8` với `Qwen3-0.6B` (`ctx=2048`): tăng nhẹ từ `115.5 MB` lên **`126.0 MB`** (`+9%`, vẫn giảm **`3.56×`** so với `F32` `448 MB`), nhưng sai số lượng tử không bị K-outlier kéo sập cả head.
- Đồng bộ hoá phép toán:
  - Khi `shift` (`KvMode::Shift`): xoay RoPE rồi re-quantize từng nhóm `G` phần tử trên cả CPU và GPU shader `kv_shift_rope.wgsl`.
  - Trong `flash_attn` (CPU & GPU WGSL): tích vô hướng `Q · K` cộng dồn `int32` trên từng nhóm `G` phần tử rồi nhân `k_s[group] * q_s[group]` (vẫn dùng `q_i8` lượng tử theo cùng `G`), đảm bảo parity CPU ↔ GPU `< 1e-3`.

---

## 6. Cấu trúc crate, Cờ CLI & Chính sách

### 6.1 Cờ CLI mới

- `--no-repack` (cho `generate`, `chat`, `bench`, `serve`): tắt repacking trọng số CPU, đọc trực tiếp `mmap` nguyên bản (giảm RAM khi khởi động nhanh hoặc đo đối chứng A/B).
- Mở rộng `--prefill-batch <1..=512>`: nâng mặc định từ `32` lên **`256`** (`MAX_PREFILL_BATCH = 512`).

### 6.2 Chính sách phụ thuộc, `unsafe` & Zero-Alloc (`CODING_STANDARDS.md`)

- `engine/Cargo.toml`: cập nhật `version = "0.5.0"`, giữ nguyên **chỉ `memmap2 = "=0.9.5"` và `half = "=2.4.1"`** cho build CPU mặc định (**0 proc-macro**).
- **`unsafe` trong v5:**
  - `engine/src/gpu/**`, `engine/src/model/repack.rs` (dùng slice/align an toàn), `engine/src/server/**`, `engine/src/grammar/**`, `engine/src/speculative.rs`, `engine/src/json.rs`: **0 khối `unsafe`**.
  - `unsafe` chỉ được phép thêm ở các hàm SIMD `#[target_feature(enable = "...")]` trong `engine/src/ops/simd/{avx512,avx2,neon}.rs` cho `gemv_4rows_*`, `gemm_4x8_*`, `axpy_f16`, `axpy_f32`, kèm chú thích `// SAFETY:` và đối chiếu `scalar.rs`.
- **Zero-Alloc:** `tests/zero_alloc.rs` và `tests/gpu_parity.rs` (`test_gpu_full_decode_zero_buffer_alloc`) phải tiếp tục xác minh `0` cấp phát heap và `0` cấp phát VRAM ở cả đường Repacked CPU + Sub-group KV `Q8_G` + Single-Submit GPU.

---

## 7. Kiểm thử & Definition of Done v5

### 7.1 Bộ test bắt buộc

| Tệp test | Yêu cầu kiểm chứng mới ở v5 |
|---|---|
| `engine/tests/v5_perf_kernels.rs` *(mới)* | 1) Đối chiếu `gemv_4rows_*` & `gemm_4x8_*` (`avx512`/`avx2`/`neon`) khớp `scalar` (`< 1e-4`) cho cả kích thước chia hết và không chia hết `4`/`256`.<br>2) Đối chiếu `axpy_f16` và `flash_attention_decode` đa luồng bit-exact với 1 luồng.<br>3) Kiểm chứng `RepackedModel` + fused `QKV`/`GateUp` cho logits khớp `<= 1e-4` với đường không repack (`--no-repack`). |
| [`engine/tests/gpu_parity.rs`](../engine/tests/gpu_parity.rs) | Thêm test `test_gpu_subgroup_matvec_matches_smem_and_cpu`, `test_gpu_argmax_topk_matches_cpu_sampler`, `test_gpu_single_submit_zero_buffer_alloc`, `test_gpu_fused_qkv_gateup_parity`, và `KvType::Q8` sub-group parity. |
| [`engine/tests/quant_quality.rs`](../engine/tests/quant_quality.rs) | Khẳng định `Qwen3-0.6B Q4_K_M + KV Q8_G` (`G=32`) đạt **Top-1 agreement `>= 74%`** (phục hồi mức `KV f32`, xoá sụt giảm `66.09%` của v2). |
| [`engine/tests/zero_alloc.rs`](../engine/tests/zero_alloc.rs) | Xác minh `0` cấp phát heap trên cả cấu hình mặc định (Repacked + `KV Q8_G` + `Shift` + `flash_attention_decode_par`). |

### 7.2 Definition of Done v5

- [x] `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo clippy --features gpu-wgpu --all-targets -- -D warnings`, và `cargo clippy --target aarch64-unknown-linux-gnu --lib -- -D warnings` sạch (0 cảnh báo). *(Ghi chú môi trường Windows: thiếu C cross-linker nên kiểm tra aarch64 qua `--lib`.)*
- [x] `cargo test --release` và `MM_REQUIRE_GPU=1 cargo test --release --features gpu-wgpu -- --test-threads=1` xanh **100%** (`0` failed, `0` ignored); build CPU mặc định giữ **0 proc-macro**.
- [x] Không có khối `unsafe` ngoài danh sách được phê duyệt ở `CODING_STANDARDS.md §3` (0 `unsafe` trong `gpu/` và `model/repack.rs`).
- [x] Chạy lại benchmark đối đầu với `llama.cpp b13141` trên cùng máy (`Qwen3-0.6B Q4_K_M` & `Q8_0`), ghi kết quả Engine B vào [`bench/results.csv`](../bench/results.csv) (không UTF-8 BOM).
- [x] Cập nhật [`CODING_STANDARDS.md`](../CODING_STANDARDS.md), [`engine/README.md`](../engine/README.md), [`docs/B-engine-manual.md`](B-engine-manual.md).

---

## 8. Hiệu năng mục tiêu của v5 (Đối chiếu `Engine B v0.4.0` → `llama.cpp b13141` → Mục tiêu v5)

Đo trên máy chuẩn `AMD Ryzen 7 7840HS + AMD Radeon 780M` (`Qwen3-0.6B`, `pp512` / `tg128`, 8 threads):

| Cấu hình đo (`Qwen3-0.6B`) | `Engine B v0.4.0` (đã đo) | `llama.cpp b13141` (đã đo) | Mục tiêu `Engine B v5` | Ghi chú kỹ thuật |
|---|---:|---:|---:|---|
| **`Q4_K_M` · Full-GPU `KV q8`** | `468.4 / 51.6 tok/s` | `2391.4 / 80.5 tok/s` | Prefill **`>= 950 tok/s`** · Decode **`>= 85 tok/s`** | **Vượt `llama.cpp` ở GPU Decode** nhờ 1-submit GPU Top-K + `subgroupAdd` 4-row + fused `QKV`/`GateUp` |
| **`Q4_K_M` · Full-GPU `KV f16`** | `446.0 / 43.7 tok/s` | `2484.4 / 82.5 tok/s` | Prefill **`>= 950 tok/s`** · Decode **`>= 82 tok/s`** | Tiệm cận hoặc vượt GPU Decode `llama.cpp` |
| **`Q8_0` · Full-GPU `KV f16`** | `534.3 / 31.1 tok/s` | `2445.7 / 45.9 tok/s` | Prefill **`>= 1.000 tok/s`** · Decode **`>= 48 tok/s`** | **Vượt `llama.cpp` ở GPU `Q8_0` Decode** |
| **`Q4_K_M` · CPU 8T `KV q8`** | `161.4 / 25.0 tok/s` | `1433.7 / 35.8 tok/s` | Prefill **`>= 1.150 tok/s`** · Decode **`>= 55 tok/s`** | **Vượt `llama.cpp` CPU `KV q8` Decode** + bắt kịp Prefill CPU |
| **`Q4_K_M` · CPU 8T `KV f16`** | `104.0 / 12.8 tok/s` | `1500.1 / 94.9 tok/s` | Prefill **`>= 1.150 tok/s`** · Decode **`>= 75–90 tok/s`** | Phục hồi 6–7× CPU `KV f16` decode nhờ `axpy_f16` SIMD + đa luồng heads |
| **Chất lượng `Q4_K_M + KV q8`** | Top-1 `66.09%` | ~`98%` trên `KV q8_0` | Top-1 **`>= 74%`** (gần `KV f32` của `Q4_K_M`) | Sub-group `Q8_G` (`G=32`) khử K-outlier trên Qwen3 |

*(Ghi chú: GPU Prefill `wgpu` trên `WGSL` chuẩn kỳ vọng tăng từ `468` lên `~950–1.200 tok/s`; để chạm mốc `2.400+ tok/s` tương đương `KHR_coopmat` của Vulkan `llama.cpp` sẽ là mục tiêu của Gói 3 / v6 nếu cần.)*

### 8.1 Kết quả thực đo `v0.5.0` vs Mục tiêu `§8`

| Cấu hình đo (`Qwen3-0.6B`, 8T) | Thực đo `v0.5.0` (`pp512 / tg128`) | `llama.cpp b13141` (`-pg 512,128`) | Đánh giá so với mục tiêu `§8` |
|---|---:|---:|---|
| **`Q4_K_M` · Full-GPU `KV q8`** | **`759.9 / 66.5 tok/s`** | `2366.10 / 81.98 tok/s` | Prefill **+62%**, Decode **+29%** vs `v0.4.0` (`81%` decode `llama.cpp`; giới hạn phần cứng/WGSL chưa có `enable f16;`/`KHR_coopmat`) |
| **`Q4_K_M` · Full-GPU `KV f16`** | **`783.4 / 66.6 tok/s`** | `2645.12 / 81.59 tok/s` | Prefill **+76%**, Decode **+52%** vs `v0.4.0` (`82%` decode `llama.cpp`) |
| **`Q8_0` · Full-GPU `KV f16`** | **`653.3 / 39.8 tok/s`** | `2489.29 / 45.56 tok/s` | Prefill **+22%**, Decode **+28%** vs `v0.4.0` (**87%** decode `llama.cpp`) |
| **`Q4_K_M` · CPU 8T `KV q8`** | **`558.6 / 63.5 tok/s`** | `1537.65 / 36.98 tok/s` | **Đạt & Vượt mục tiêu Decode (`63.5 >= 55`, +71.7% vs `llama.cpp`)**; prefill **3.46×** `v0.4.0` |
| **`Q4_K_M` · CPU 8T `KV f16`** | **`721.1 / 73.0 tok/s`** | `1669.69 / 100.22 tok/s` | Prefill **6.93×**, Decode **5.70×** `v0.4.0` (tiệm cận mục tiêu `>= 75 tok/s` decode) |
| **Chất lượng `Q4_K_M + KV q8`** | **Top-1 `77.78%`**, `cos_ns=0.9692` | — | **Đạt & Vượt mục tiêu (`>= 74%`, +11.69% so với v2)** |
| **`MiniMind-3` (`Q4_K_M + KV q8`)** | 4T: **`3044.7 / 491.6`** · 8T: **`4685.7 / 544.8 tok/s`** | — | **Đạt & Vượt mục tiêu `§1.3` (`>= 400 tok/s` decode)** |

### 8.2 Ghi chú thiết kế thực tế khi triển khai

- **Bố cục `RepackedWeights` gọn (`592 B` `Q4_K` / `848 B` `Q6_K`) & `FusedQkSplitV`:** Thay vì bung trước `eff_scales` thành `768 B`, `RepackedQ4KBlock4` dùng căn lề `align(16)` (`592 B`: `qs` ở offset `0..512`, `sc`/`mins`/`dm_f16` ở cuối) để giảm 23% băng thông DRAM trên decode, đồng thời gộp thêm `FusedQkSplitV` (`Q+K` = `Q4_K`, `V` = `Q6_K`) cho các layer hỗn hợp của `Q4_K_M`. Không thêm `--repack-mode`; chỉ giữ `--no-repack`.
- **Panel 16-token L2-blocked GEMM, GQA prefill & dynamic `ThreadPool`:** Prefill CPU dùng `pack_q8*_panel_16` kết hợp strip-mining 64-token (`gemm_tile4_*`), Flash-Attention prefill nhóm các Q-head cùng KV head (`flash_kv_group_online`), và `ThreadPool` chuyển sang work-stealing `AtomicUsize::fetch_add` để triệt tiêu lệch tải tam giác causal.
- **Tương thích `wgpu 24.0.5` / `naga 24.0.0`:** Shader subgroup kích hoạt trực tiếp `@builtin(subgroup_*)` và `subgroupAdd` theo `wgpu::Features::SUBGROUP` (kèm fallback bảo thủ `eff_max_sg = 128` khi `max_subgroup_size == 0`), Flash-Attention GPU tích luỹ `Q · K` trên `f32`, và `matmul_{q4_k,q6_k,q8_0,q4_0}.wgsl` dùng `BM=64, BN=64, BK=32` với `array<vec4<f32>, 512>` (`16.384 B` `var<workgroup>`).

---

## 9. Phân rã công việc (6 Seams dọc)

| Seam | Nội dung | Thời gian ước lượng | Phụ thuộc |
|---|---|---:|---|
| **1** | Sub-group KV `Q8_G` (`kv_cache.rs`, `gpu/kv_cache.rs`, 4 shader WGSL KV/FA) + `tests/quant_quality` | 1 ngày | — |
| **2** | CPU `axpy_f16`/`axpy_f32` SIMD (`avx512`, `avx2`, `neon`, `scalar`) + Multi-Head Parallel `flash_attention_decode` | 0.5 ngày | Seam 1 |
| **3** | GPU 1-Submit + `argmax_topk.wgsl` + Fused `attn_qkv` / `ffn_gate_up` GPU + cập nhật `tests/gpu_parity` | 1.5 ngày | — |
| **4** | Bộ shader `matvec_*_subgroup.wgsl` (`4-row`, `subgroupAdd`, `unpack4xU8`/`I8`) + tối ưu `matmul_*.wgsl` (`BK=64`, `vec4`) | 1.5 ngày | Seam 3 |
| **5** | CPU `RepackedTensor` (`MR=4` + fused `QKV`/`GateUp` + `--no-repack`), `gemv_4rows` SIMD, và True L2-Tiled Int8 GEMM (`prefill-batch = 256..512`) | 2 ngày | Seam 2 |
| **6** | CLI flags, `tests/v5_perf_kernels.rs`, kiểm thử `zero_alloc`, benchmark đối đầu `llama.cpp` & cập nhật docs | 1 ngày | Seam 1–5 |

---

## 10. Rủi ro và cách né

| Rủi ro | Cách phát hiện sớm | Cách xử lý |
|---|---|---|
| Shader `subgroup` gặp khác biệt giữa `AMD wave64` và `NVIDIA/Intel wave32` | Dùng `@builtin(subgroup_size)` động hoặc kiểm tra lane trong WGSL | Không gán cứng `subgroup_size == 64` trong toán tử; mọi vòng lặp theo stride `@builtin(subgroup_size)`, có test trên `gpu_parity` |
| Sai số dấu chấm động khi Fused `QKV`/`GateUp` hoặc `RepackedTensor` đổi thứ tự cộng | `tests/golden_qwen3.rs` và `tests/v5_perf_kernels.rs` | Đảm bảo cộng trong khối `256` giữ nguyên chuẩn `scalar`, ngưỡng lệch `< 1e-4` (CPU) và `< 1e-3` (GPU) |
| Repacking tốn thêm RAM khi chạy đồng thời GPU Full-GPU | Bật `--device gpu --gpu-offload all` không dùng CPU linear | Chỉ build `RepackedWeights` khi cần đường CPU/Hybrid decode (`!is_full_gpu`), hỗ trợ `--no-repack` |
| `gpu-wgpu` với `Top-K` GPU làm đổi kết quả khi bật `repeat_penalty` hoặc `grammar` | Tự kiểm tra điều kiện tại runtime trong `step_gpu_sample` | Nhánh GPU `Top-K` chỉ chạy khi `grammar.is_none() && repeat_penalty == 1.0 && top_k <= 128`; các trường hợp khác tự fallback copy full logits trong cùng 1 `submit` |

---

## Phụ lục A — Sơ đồ byte `RepackedQ4K` (`MR = 4` hàng xen kẽ)

Với mỗi siêu khối `nb` (`256` phần tử / hàng, 4 hàng liên tiếp `r0..r3`), bố cục một `RepackedQ4KTile` căn lề 64-byte gồm:

```text
Offset 0..128   : eff_scales[8][4] : [f32; 32]   // = d_w[r] * sc[r][sub]   (sub = 0..7, r = 0..3)
Offset 128..256 : eff_mins[8][4]   : [f32; 32]   // = dmin_w[r] * min[r][sub]
Offset 256..768 : qs_4x128         : [u8; 512]   // 4 nhóm 64 phần tử × 4 hàng:
                                                 //   nhóm c=0..3: lần lượt byte 32B của r0, r1, r2, r3
                                                 //   (nibble thấp = 32 pt đầu, nibble cao = 32 pt sau)
Tổng kích thước : 768 byte / (4 hàng × 256 phần tử)
```

Khi chạy `AVX-512 VNNI`: nạp `raw = _mm256_loadu_si256` cho 1 hàng → tách `q_lo`, `q_hi` thành 64 byte `u8` → `_mm512_dpbusd_epi32` với **cùng 1 thanh ghi `xb.qs`** đang giữ sẵn trong L1/zmm, rồi nhân luôn với `eff_scales[sub][r]` dạng `f32` (không `f16→f32`, không tách bit 6-bit).

---

## Phụ lục B — Khung WGSL `matvec_q4_k_subgroup.wgsl` (tương thích `naga 24.0.0`)

```wgsl
enable subgroups;

struct Params {
    slab_rows: u32,
    total_out_dim: u32,
    in_dim: u32,
    batch: u32,
    row_offset: u32,
    x_offset: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> w_buf: array<u32>;
@group(0) @binding(2) var<storage, read> x_buf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(num_subgroups) num_sg: u32,
) {
    let tile_id = wg_id.y * num_wg.x + wg_id.x;
    let r_base = (tile_id * num_sg + sg_id) * 4u;
    if (r_base >= p.slab_rows) {
        return;
    }
    let nb = p.in_dim >> 8u;
    let total_lanes = nb * 8u; // mỗi lane đọc 2×vec4<f32> (= 8 phần tử lo + 8 phần tử hi)? Tương đương stride wg/subgroup

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    // Duyệt theo lane của subgroup; mỗi nhịp tải x_buf dưới dạng vec4<f32> 1 lần duy nhất
    // rồi nhân tích luỹ cho cả 4 hàng min(r_base + 0..3, slab_rows - 1) bằng unpack4xU8(...)
    var lane = sg_lane;
    loop {
        if (lane >= total_lanes) { break; }
        // (khung triển khai chi tiết: đọc x_lo_v4_a, x_lo_v4_b, x_hi_v4_a, x_hi_v4_b vào thanh ghi,
        //  rồi cộng dồn acc0..acc3 cho 4 hàng trọng số)
        lane += sg_size;
    }

    let s0 = subgroupAdd(acc0);
    let s1 = subgroupAdd(acc1);
    let s2 = subgroupAdd(acc2);
    let s3 = subgroupAdd(acc3);

    if (sg_lane == 0u) {
        for (var k: u32 = 0u; k < 4u; k += 1u) {
            let rr = r_base + k;
            if (rr < p.slab_rows) {
                let vals = array<f32, 4>(s0, s1, s2, s3);
                out_buf[p.row_offset + rr] = vals[k];
            }
        }
    }
}
```
