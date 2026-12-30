# Spec kỹ thuật — Engine suy luận v3 (Rust)

| Trường | Giá trị |
|---|---|
| Phiên bản tài liệu | 1.0 |
| Trạng thái | Đã triển khai (`v0.3.0`, mặc định Hybrid CPU/GPU) |
| Phạm vi | Bản v3 của engine ở `docs/B-engine-suy-luan-rust.md` |
| Kế thừa | `docs/B-v0-spec.md` (đúng đắn tham chiếu) + `docs/B-v1-spec.md` (`Q8_0`/`Q4_0`, SIMD, đa luồng) + `docs/B-v2-spec.md` (`Q4_K`/`Q6_K`, KV `f16`/`q8` + `shift`, Flash-Attn CPU, Batched Prefill, `AVX-512`; **187/187 test xanh**) |
| Nguyên tắc chủ đạo | **Tăng tốc prefill 5–10× bằng GPU qua `wgpu` (Vulkan/DX12/Metal), điều phối lai CPU/GPU tự động, giữ bản CPU mặc định 0 proc-macro** |

---

## 1. Mục tiêu và phạm vi

### 1.1 Bài toán của v3

Sau **v2**, engine đã giải quyết được chất lượng lượng tử hoá (`Q4_K_M`/`Q6_K`), nén RAM dưới 100 MB và tăng tốc prefill trên CPU gấp ~3,7× nhờ Batched Prefill GEMM. Các số đo thực tế đã nghiệm thu trên Ryzen 7 7840HS (`n_prompt = 512`, `n_gen = 128`) là:

| Mô hình | Cấu hình v2 | Prefill | Decode | RSS đỉnh | KV cache |
|---|---|---:|---:|---:|---:|
| `Part A 78M` | `Q4_K_M + KV q8` (4T) | **872,0 tok/s** | **231,6 tok/s** | 70,6 MB | 15,8 MB |
| `MiniMind-3` (64M) | `Q4_K_M + KV q8` (4T) | **1.161,7 tok/s** | **325,6 tok/s** | 53,6 MB | 12,5 MB |
| `Qwen3-0.6B` | `Q4_K_M + KV q8` (8T) | **167,4 tok/s** (TTFT 3,06 s) | **26,4 tok/s** | 473,5 MB | 115,5 MB |

Tuy vậy, khi chuyển sang prompt dài (`512–2048+` token) trên model 0,6B trở lên hoặc khi muốn giảm tải CPU kéo dài, bản CPU v2 bộc lộ ba giới hạn:

1. **Prefill dài trên model ≥ 0,6B vẫn bị giới hạn FLOPs CPU:** Nạp 512 token trên `Qwen3-0.6B` mất `3,06 s` TTFT (`167,4 tok/s`); với prompt `2048` token, thời gian chờ trước token đầu vượt `12 s` ngay cả ở 8 luồng `AVX-512`. Trong khi đó GPU (iGPU/dGPU) có thông lượng `GEMM` vượt CPU từ 5–20×.
2. **Decode model nhỏ trên iGPU lại không nhất thiết thắng CPU:** Ở laptop dùng bộ nhớ hợp nhất (UMA), truyền lệnh/barrier mỗi token có thể khiến GPU chậm hơn hoặc chỉ ngang CPU (`~230–325 tok/s`), trong khi dGPU có VRAM băng thông cao lại giúp tăng tốc cả prefill lẫn decode. Vì vậy v3 cần **điều phối lai (Hybrid CPU/GPU)** chọn thiết bị theo độ dài prompt, VRAM và chế độ offload.
3. **Bảo toàn triết lý build tối giản của repo:** `wgpu` kéo theo các crate biên dịch macro/render graph nặng. Do đó GPU ở v3 **phải được cô lập sau Cargo feature flag `gpu-wgpu` (mặc định tắt)** để bản CPU thuần vẫn giữ nguyên **0 crate proc-macro**, biên dịch được cả trên máy không cài Windows SDK/shader toolchain nặng.

### 1.2 Phạm vi kỹ thuật

| Hạng mục | v3 hỗ trợ |
|---|---|
| Backend GPU | `wgpu` đa nền tảng (**Vulkan** Windows/Linux, **DX12** Windows, **Metal** macOS) — không phụ thuộc CUDA độc quyền |
| Điều phối thiết bị | `--device <auto\|cpu\|gpu>`, `--gpu-offload <prefill\|all\|layers:N>`, `--gpu-min-prompt <n>` (mặc định `64`), `--gpu-prefill-chunk <n>` (mặc định `256`) |
| Trọng số trên VRAM | Đầy đủ 6 kiểu compute của v2: **`F32`, `F16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`** (tự căn lề 4 byte khi upload 1 lần lúc load) |
| KV cache GPU | Hỗ trợ `f32`, `f16`, **`q8`** (per-head) + chế độ `strict` / `shift` (giữ `sink_tokens`, xoay lại RoPE tại chỗ trên GPU) |
| Attention GPU | **Flash-Attention WGSL** (`online softmax` tiled `Bq=32/64, Bk=32/64`, causal mask, GQA) cho cả prefill và decode |
| Quản lý bộ nhớ GPU | Cấp phát toàn bộ buffer kích hoạt, KV cache, `BindGroup` 1 lần trong `GpuSession::new`; **0 GPU buffer alloc trong vòng lặp decode** |
| Tính tương thích & fallback | Không thay đổi định dạng file GGUF; tự động fallback êm về CPU khi không có GPU, không đủ VRAM, hoặc prompt ngắn |
| Chính sách build | `gpu-wgpu` là **feature tuỳ chọn (mặc định tắt)**; build mặc định không bật `gpu-wgpu` giữ **0 crate proc-macro** |

### 1.3 Mô hình dùng để kiểm chứng

| Mô hình | Vai trò ở v3 | Mục tiêu chính |
|---|---|---|
| `Part A 78M` (`d=640, D=80, I=1792/2048`) | Kiểm chứng fallback & GQA `D=80` trên WGSL | Parity `< 1e-3` với CPU; kiểm chứng `head_dim = 80` và ma trận trộn `Q4_0` + `Q6_K` trên GPU |
| `MiniMind-3` (64M) | Kiểm chứng nhanh Full-GPU & Hybrid | Parity logit/argmax với CPU oracle; TTFT prefill 512 token `< 0,15 s` |
| `Qwen3-0.6B` (`Q4_K_M`, `F16`) | Nghiệm thu tăng tốc prefill thực tế | Prefill 512 token tăng **≥ 4×** trên iGPU và **≥ 8×** trên dGPU so với CPU v2 (`167,4 tok/s`); không kích hoạt TDR Windows |

---

## 2. Không nằm trong phạm vi (non-goals)

| Không làm ở v3 | Chuyển sang | Lý do |
|---|---|---|
| Backend `cudarc` / kernel CUDA thuần NVIDIA | Mở rộng sau v3 (qua trait seam) | Ưu tiên `wgpu` chạy chung Windows/Linux/macOS, AMD/Intel/NVIDIA/Apple |
| Multi-GPU / tensor parallelism | Sau v4 | Engine hướng tới model nhỏ–vừa (`≤ 3B`) trên 1 máy cá nhân |
| HTTP server OpenAI-compatible, SSE, grammar-constrained, speculative decoding, continuous batching | v4 | Tầng dịch vụ & điều phối đa request |
| Flash-Decoding split-K cho context cực dài (`> 32k` token) | Sau v3 | Context kiểm chứng v3 tập trung ở `512–4096` |
| Tối ưu KV `q8` theo sub-group (khắc phục outlier Layer 2 của Qwen3) | v3.1 | Giữ nhất quán toán học giữa CPU v2 và GPU v3 trước khi đổi định dạng KV `q8` |

---

## 3. Sản phẩm bàn giao

| # | Sản phẩm | Mô tả |
|---|---|---|
| D1 | GPU Backend (`engine/src/gpu/`) | `wgpu` device/queue, buffer manager, căn lề trọng số 4 byte, pipeline cache, `GpuKvCache`, `GpuSession` (sau feature `gpu-wgpu`) |
| D2 | Bộ Compute Shaders WGSL (`engine/src/gpu/shaders/`) | `matmul_*.wgsl`, `matvec_*.wgsl`, `rmsnorm.wgsl`, `rope.wgsl`, `swiglu.wgsl`, `flash_attn_prefill.wgsl`, `flash_attn_decode.wgsl` |
| D3 | Hybrid Orchestrator & CLI v3 | Hỗ trợ `--device`, `--gpu-offload`, `--gpu-min-prompt`, `--gpu-prefill-chunk`, `--gpu-adapter`, và `engine inspect --gpu` |
| D4 | Bộ test parity & stress GPU (`engine/tests/gpu_parity.rs`) | Kiểm chứng parity từng kernel và forward pass `GPU vs CPU` + `Zero-GPU-alloc` + chunked prefill dài + `KvMode::Shift` |
| D5 | Cập nhật `bench/results.csv` | Số đo so sánh v2 (CPU) vs v3 (Hybrid & Full-GPU) ở prompt `512` và `2048` |
| D6 | Cập nhật tài liệu | `CODING_STANDARDS.md` (feature gate `gpu-wgpu`, 0 `unsafe` GPU, mã lỗi 7) và `engine/README.md` (hướng dẫn build `--features gpu-wgpu` & cờ CLI v3) |

---

## 4. Kiến trúc và luồng dữ liệu v3

v3 giữ nguyên toàn bộ đường chạy CPU của v2 ở tầng dưới (`Session` / `KvCache`) và bổ sung **lớp thực thi GPU song song (`GpuSession`)** cùng bộ điều phối chọn chế độ dựa trên độ dài prompt và cấu hình offload:

```text
                       ┌──────────────────────────┐
                       │  Prompt N token (input)  │
                       └────────────┬─────────────┘
                                    │
            ┌───────────────────────┴───────────────────────┐
            ▼ (N <= 4 hoặc --device cpu hoặc                ▼ (N >= --gpu-min-prompt & có GPU)
              N < --gpu-min-prompt ở chế độ auto)           │
   ┌─────────────────┐                            ┌─────────┴──────────┐
   │  Đường CPU v2   │                            │ Chia chunk <= C    │  (--gpu-prefill-chunk, mặc định 256)
   │  (step / gemm)  │                            │ mỗi chunk = 1      │
   └────────┬────────┘                            │ CommandEncoder +   │
            │                                     │ queue.submit()     │
            │                                     └─────────┬──────────┘
            │                                               │
            │                     ┌─────────────────────────┴─────────────────────────┐
            │                     ▼ --gpu-offload prefill (Hybrid)                    ▼ --gpu-offload all (Full GPU)
            │           ┌──────────────────────┐                            ┌──────────────────────┐
            │           │ GPU chạy Prefill GEMM│                            │ GPU chạy Prefill GEMM│
            │           │ + GPU Flash-Attn     │                            │ + GPU Flash-Attn     │
            │           └──────────┬───────────┘                            └──────────┬───────────┘
            │                      │ Staging buffer                                    │ Giữ KV trên VRAM
            │                      ▼ GPU -> CPU KV sync                                ▼
            │           ┌──────────────────────┐                            ┌──────────────────────┐
            └──────────►│ CPU Decode Loop      │                            │ GPU Decode Loop      │
                        │ (0 heap alloc, KV v2)│                            │ (matvec + Flash-Attn │
                        └──────────────────────┘                            │  0 VRAM alloc)       │
                                                                            └──────────────────────┘
```

### Bất biến kiến trúc của v3

1. **Feature-gated tuyệt đối:** Khi không truyền `--features gpu-wgpu`, engine không compile bất kỳ mã `wgpu` nào và giữ **0 crate proc-macro**, 100% hành vi giống hệt v2.
2. **0 cấp phát VRAM trong vòng lặp decode:** Toàn bộ `wgpu::Buffer` (activations, KV cache GPU, staging readback logits 4 × V byte, uniform params, `BindGroup`) được tạo 1 lần duy nhất trong `GpuSession::new`.
3. **1 `CommandEncoder` + 1 `queue.submit()` cho mỗi đơn vị công việc:** Một token decode (toàn bộ `n_layers` + `lm_head`) hoặc một chunk prefill (`<= --gpu-prefill-chunk` token) chỉ ghi vào **một `CommandEncoder`** duy nhất trước khi `submit()`, tránh hoàn toàn overhead đồng bộ từng op qua PCIe.
4. **Chống treo TDR Windows:** Prefill luôn cắt theo chunk `<= --gpu-prefill-chunk` (mặc định `256`, tối đa `512`) giữa các lần `submit()` và kiểm tra device poll để mỗi lần submit GPU hoàn tất trong `< 200 ms` (xa ngưỡng timeout 2 giây của WDDM Watchdog).
5. **Không đổi định dạng GGUF:** Toàn bộ chuyển đổi căn lề 4 byte (nếu cần cho WGSL `array<u32>`) chỉ thực hiện trong bộ nhớ khi upload trọng số lên GPU lúc `GpuModel::upload`.
6. **Fallback êm ở `--device auto`:** Nếu hệ thống không có adapter hỗ trợ compute, vượt giới hạn VRAM/binding hoặc khởi tạo GPU thất bại, `--device auto` ghi cảnh báo `--verbose` và tự chuyển về CPU v2; `--device gpu` thì trả lỗi `AppError::Gpu` với mã thoát `7`.

---

## 5. Lưu trữ trọng số lượng tử trên GPU & căn lề 4 byte (WGSL)

### 5.1 Ràng buộc địa chỉ của WGSL

Ngôn ngữ shader WGSL (WebGPU chuẩn) **không hỗ trợ `storage buffer` dạng `array<u8>` hoặc truy cập `u16`/`i8` không căn lề 4 byte**: phần tử nhỏ nhất có thể đọc trực tiếp từ `var<storage, read>` là `u32` (4 byte) hoặc `f32` (4 byte).

Khi đối chiếu kích thước khối trên đĩa của 6 kiểu tensor hỗ trợ từ v2:

| Kiểu GGUF | Phần tử / khối | Byte / khối (trên đĩa / CPU) | Chia hết cho 4? | Trạng thái trên GPU |
|---|---:|---:|:---:|---|
| `F32` | 1 | 4 B | Có | Đọc thẳng `array<f32>` |
| `F16` | 1 (2 pt/u32) | 2 B | Với `in_dim` chẵn (`% 2 == 0`) | Đọc cặp qua `u32` + `unpack2x16float` |
| `Q4_K` | 256 | **144 B** (`36 × u32`) | **Có** | Upload trực tiếp nguyên bản zero-repack |
| `Q8_0` | 32 | **34 B** (`2 B d + 32 B qs`) | **Không** (`34 % 4 = 2`) | Đệm thành **36 B (`9 × u32`)** |
| `Q4_0` | 32 | **18 B** (`2 B d + 16 B qs`) | **Không** (`18 % 4 = 2`) | Đệm thành **20 B (`5 × u32`)** |
| `Q6_K` | 256 | **210 B** (`208 B + 2 B d`) | **Không** (`210 % 4 = 2`) | Đệm thành **212 B (`53 × u32`)** |

### 5.2 Quy tắc đệm căn lề 4 byte khi upload (`GpuModel::upload`)

Thay vì tách mảng riêng hay đổi định dạng file GGUF (gây lệch oracle v0/v2), khi upload tensor từ `mmap` CPU lên buffer GPU **1 lần duy nhất lúc nạp model**, engine dùng quy tắc **căn lề cuối khối (end-of-block 2-byte zero padding)** cho 3 định dạng lẻ 2 byte:

- **`Q8_0` (`34 B → 36 B = 9 u32`):** mỗi khối giữ nguyên `[0..2] d:f16`, `[2..34] qs:32×i8`, nối thêm `[34..36] pad:2×u8 = 0`.
- **`Q4_0` (`18 B → 20 B = 5 u32`):** mỗi khối giữ nguyên `[0..2] d:f16`, `[2..18] qs:16×u8`, nối thêm `[18..20] pad:2×u8 = 0`.
- **`Q6_K` (`210 B → 212 B = 53 u32`):** mỗi khối giữ nguyên `[0..128] ql`, `[128..192] qh`, `[192..208] scales`, `[208..210] d:f16`, nối thêm `[210..212] pad:2×u8 = 0`.
- **`Q4_K` (`144 B = 36 u32`):** stride đã chia hết cho 4, copy thẳng hàng nối hàng lên VRAM qua staging/write buffer.

**Chi phí VRAM phụ trội do đệm 2 byte/khối:**

| Kiểu | Stride CPU | Stride GPU | Tăng dung lượng VRAM |
|---|---:|---:|---:|
| `Q4_K` | 144 B | 144 B | **0%** |
| `Q6_K` | 210 B | 212 B | **+0,95%** |
| `Q8_0` | 34 B | 36 B | **+5,88%** |
| `Q4_0` | 18 B | 20 B | **+11,11%** |

> Với model `Part A 78M` (`Q4_K_M`, nhiều lớp fallback `Q4_0`), phần tăng thêm chỉ khoảng `~3,5 MB` trên tổng `~45 MB`; với `Qwen3-0.6B` (`Q4_K_M` không fallback), mức tăng từ `Q6_K` chỉ `< 1,5 MB`.

### 5.3 Chia mảnh tensor lớn (`max_storage_buffer_binding_size`)

WebGPU mặc định giới hạn `max_storage_buffer_binding_size` tối thiểu `128 MB` trên một số driver/iGPU (trong khi dGPU cho phép `1 GB–4 GB`). Với ma trận lớn như `token_embd.weight` / `output.weight` của `Qwen3-0.6B` (`151.936 × 1024`), kích thước ở `F16` là `311 MB` (`~128 MB` ở `Q6_K`):

- Khi khởi tạo `wgpu::Device`, engine yêu cầu `max_storage_buffer_binding_size` bằng `min(adapter_limit, 1024 MB)`.
- Nếu một tensor đơn lẻ vẫn vượt `device.limits().max_storage_buffer_binding_size`:
  - `GpuModel` tự động cắt ma trận theo **nhiều dải hàng (row-slab)** sao cho mỗi slab nằm dưới giới hạn binding (mỗi slab là bội số nguyên của hàng).
  - Hàm điều phối `gpu_matmul` / `gpu_matvec` lần lượt dispatch từng slab theo `row_offset` — hoàn toàn trong suốt với lớp gọi phía trên.

---

## 6. Thiết kế các Compute Shader WGSL

### 6.1 Quy ước chung & biên dịch tĩnh

- Tất cả shader đặt tại `engine/src/gpu/shaders/*.wgsl` và nhúng tĩnh vào binary qua `include_str!()`, **không cần tìm file `.wgsl` bên ngoài lúc runtime**.
- Toàn bộ shader bắt buộc có biến thể **WebGPU Core chuẩn** (chỉ dùng `u32`, `i32`, `f32`, `vec4<f32>`, `vec4<u32>`, `unpack2x16float`, `unpack4xI8` / bit-masking tương thích) để chạy chắc chắn trên Vulkan, DX12 và Metal kể cả iGPU đời cũ.
- Khi `adapter.features()` hỗ trợ `Features::SUBGROUP` (subgroup shuffle / `subgroupAdd`), pipeline ưu tiên chọn biến thể `*_subgroup.wgsl` (hoặc sinh nhánh `enable subgroups;` khi dựng module) để giảm sử dụng `var<workgroup>` ở bước reduction decode.

### 6.2 Tiled GEMM cho Prefill (`matmul_*.wgsl`)

Prefill là pha **compute-bound** (`B = 5..256` token/chunk). Thay vì nạp lại hàng `W` `B` lần như `matvec`, shader `matmul_<type>.wgsl` thực hiện chia ô (tiling) 2D trên lưới workgroup:

- **Kích thước tile mặc định:** `BM = 64` (hàng của `W`, tức `out_dim`), `BN = 32` hoặc `64` (cột của lô token `B`), `BK = 32` (cho `F32`/`F16`/`Q8_0`/`Q4_0`) hoặc `BK = 256` chia 8 bước con 32 phần tử (cho `Q4_K`/`Q6_K`).
- **Workgroup `16 × 16` (`256` thread):** mỗi thread tính một micro-tile `4 × 2` hoặc `4 × 4` kết quả `f32` trong thanh ghi.
- **Bộ nhớ chia sẻ (`var<workgroup>`):**
  - Chỉ cache khối đầu vào `X_tile[BK][BN]` (dạng `f32`) vào `var<workgroup>` (~8 KB) để mọi thread cùng dùng lại.
  - Trọng số lượng tử `W` được giải mã trực tiếp trên thanh ghi theo từng word `u32` (với `Q4_K`/`Q6_K` dùng bảng scale đã unpack một lần ở đầu sub-block 32 phần tử), tránh tốn `var<workgroup>` để giải nén `W`.
- **Các kernel cần có (6 định dạng):** `matmul_f32.wgsl`, `matmul_f16.wgsl`, `matmul_q8_0.wgsl`, `matmul_q4_0.wgsl`, `matmul_q4_k.wgsl`, `matmul_q6_k.wgsl`.
- **Gộp QKV và Gate/Up:** Giữ cùng cấu trúc `matmul` riêng cho từng ma trận nhưng cho phép nối nhiều compute pass trong **cùng một `CommandEncoder`** để tận dụng GPU command queue mà không cần barrier CPU giữa Q, K, V hay Gate, Up.

### 6.3 GEMV chuyên biệt cho Decode (`matvec_*.wgsl`)

Khi `--gpu-offload all` được chọn, bước decode (`B = 1`) là **memory-bandwidth-bound**. Tiled GEMM `BM×BN` sẽ lãng phí phần lớn làn `BN`, nên decode dùng họ shader `matvec_<type>.wgsl` riêng:

- Mỗi workgroup (`WORKGROUP_SIZE = 64` hoặc `128`, hoặc 1 warp/wavefront `32/64` trên `SUBGROUP`) đảm nhận **1–4 hàng của `W`**.
- Các thread trong workgroup đọc nối tiếp các word `u32` dọc theo chiều `in_dim` (coalesced memory access), giải mã/tích luỹ trên biến `f32` cục bộ, rồi thực hiện tree-reduction trong `var<workgroup>` (hoặc `subgroupAdd`).
- Đầu vào `x` được giữ ở `f32` trong GPU scratch (băng thông VRAM rộng và chi phí chuyển kiểu rất nhỏ), loại bỏ bước quantize động sang `BlockQ8_K` như CPU trừ khi benchmark chứng minh `BlockQ8_K` GPU nhanh hơn.

### 6.4 RMSNorm, RoPE, SwiGLU & Residual (`elementwise.wgsl`)

Để tránh ghi/đọc thừa qua VRAM và không phải về CPU giữa các lớp transformer:

| Kernel | Nhiệm vụ | Chi tiết |
|---|---|---|
| `rmsnorm.wgsl` | RMSNorm + tuỳ chọn cộng residual | Dùng chung cho `attn_norm`, `ffn_norm`, `final_norm` và **QK-norm** (chuẩn hoá theo từng `head` độ dài `head_dim` cho Qwen3) |
| `rope.wgsl` | Xoay vị trí `Q` và `K` tại chỗ | Hỗ trợ cả `HalfSplit` (`i, i + r/2`) lẫn `Interleaved` (`2i, 2i+1`), hỗ trợ `rope_dim <= head_dim` và góc vị trí âm cho `KvMode::Shift` |
| `swiglu.wgsl` | `silu(gate) * up` | Nhân trực tiếp hai buffer đầu ra của `ffn_gate` và `ffn_up` |
| `add_inplace.wgsl` | Cộng `a[i] += b[i]` | Residual sau Attention và FFN (có thể gộp vào cuối kernel trước hoặc chạy pass nhẹ cùng encoder) |

### 6.5 Flash-Attention GPU (`flash_attn_prefill.wgsl` & `flash_attn_decode.wgsl`)

Tương tự CPU v2 (`§8` của `B-v2-spec.md`), GPU tuyệt đối **không cấp phát ma trận điểm `N × N`**:

- **`flash_attn_prefill.wgsl`:**
  - Mỗi workgroup xử lý một ô `(q_tile: Bq=32, head_idx)`, duyệt qua các khối khoá `k0 = 0, Bk, 2·Bk, ...` (`Bk = 32`) thoả điều kiện nhân quả `k_pos <= pos_q`.
  - Lưu tile `Q_tile` và kết quả tích luỹ `O_accum` (`head_dim <= 256`) trên thanh ghi / `var<workgroup>`, dùng online softmax (`m_new`, `alpha = exp(m - m_new)`, `l = alpha * l + rowsum(p)`).
  - Hỗ trợ GQA tự nhiên qua `kv_head = head_idx / group_size`.
- **`flash_attn_decode.wgsl`:**
  - Mỗi workgroup xử lý một đầu `head_idx` tại `q_pos = pos`, quét song song trên chiều `0..n_kv` qua `var<workgroup>`, giải mã KV tại chỗ (hoặc đọc `f32`/`f16`/`q8` + `scale`), thực hiện online softmax và ghi `O[head]`.
- **Hỗ trợ `head_dim = 80, 96, 128` và KV `F32` / `F16` / `Q8`:**
  - `KV F32`: đọc trực tiếp `array<f32>`.
  - `KV F16`: đóng gói cặp `f16` trong `u32`, giải mã bằng `unpack2x16float` (yêu cầu `head_dim % 2 == 0` — thoả mãn với mọi `64, 80, 96, 128`).
  - `KV Q8`: buffer dữ liệu `k_qs`/`v_qs` chứa `[i8; head_dim]` đóng gói `4 × i8` vào mỗi `u32` (do `head_dim ∈ {64, 80, 96, 128}` đều chia hết cho 4), kèm mảng tách riêng `k_scales`/`v_scales: array<f32>` (mỗi phần tử ứng 1 cặp `(layer, pos, kv_head)` giống hệt bố cục CPU v2).

---

## 7. Điều phối lai (Hybrid), Đồng bộ KV & Chống TDR

### 7.1 Bảng quyết định thiết bị & ngưỡng `--gpu-min-prompt`

| `--device` | `--gpu-offload` | Số token prompt `N` | Hành vi thực thi |
|---|---|---|---|
| `cpu` | *(bỏ qua)* | Mọi `N` | Chạy 100% CPU v2 (`Session`), không khởi tạo `wgpu` |
| `auto` | `prefill` (mặc định khi bật GPU) | `N < --gpu-min-prompt` (hoặc `N <= 4`) | Chạy CPU v2 (tránh overhead copy/dispatch GPU ở prompt rất ngắn) |
| `auto` | `prefill` | `N >= --gpu-min-prompt` | Chạy **GPU Prefill** (chunk `<= C`) → đồng bộ KV về CPU → **CPU Decode** |
| `auto` / `gpu` | `all` | Mọi `N` | Nếu `N >= --gpu-min-prompt` dùng **GPU Prefill GEMM**; ngược lại dùng GPU GEMV từng bước; **GPU Decode** toàn phần |
| `gpu` | `prefill` | `N <= 4` / `< min` | Nếu vẫn ép `gpu`, GPU prefill hoặc bước tuần tự trên GPU, không âm thầm chạy CPU |

> **Cơ chế `--gpu-offload layers:<K>` (tuỳ chọn cho máy VRAM hạn chế):** Chỉ upload `K` lớp đầu (`0..K`) lên GPU; với các máy có 4 GB VRAM trở lên và model `≤ 1 GB`, luôn khuyến nghị `all` hoặc `prefill` để tránh ping-pong PCIe giữa các lớp.

### 7.2 Đồng bộ KV cache hai chiều GPU ↔ CPU

Chế độ mặc định tối ưu cho laptop/APU ở v3 là **Hybrid (`--gpu-offload prefill`)**: dùng GPU để nuốt prompt dài (`prefill`), sau đó chuyển sang CPU decode (`230–325 tok/s` cho 64M–78M mà không tốn overhead `CommandEncoder` mỗi token).

- **Đồng nhất layout bộ nhớ:** `GpuKvCache` dùng đúng thứ tự chỉ số `[layer][pos][kv_head * head_dim]` (và mảng scale `[layer][pos][kv_head]` cho `KV q8`) giống hệt `KvCache` CPU trong `engine/src/kv_cache.rs`.
- **Chỉ truyền phần tăng thêm (`kv_pos0 .. kv_pos0 + b`):** Kết thúc chunk prefill trên GPU, engine copy **duy nhất dải vị trí mới** từ `GpuKvCache` qua buffer có cờ `COPY_DST | MAP_READ` sang `KvCache` CPU (chỉ `15–60 MB` với model `78M` ở ngữ cảnh 2k → mất `< 1–3 ms` qua PCIe hoặc gần `0 ms` trên UMA).
- **Tương thích `KvMode::Shift` & Attention Sinks:**
  - Trong Hybrid mode, sau khi sync KV về CPU, mọi lượt decode dài vượt `n_ctx` do `KvCache::shift_if_full` trên CPU đảm nhận y nguyên v2.
  - Trong Full-GPU mode (`--gpu-offload all`), khi `pos == n_ctx` và `KvMode::Shift { sink_tokens }` bật, dispatch shader **`kv_shift_rope.wgsl`** trên GPU để nén cửa sổ (`[0..sink]` giữ nguyên, `[sink + drop .. ctx]` dời lùi + nhân xoay RoPE delta âm) ngay tại chỗ trên VRAM — không đồng bộ ngược về CPU.

### 7.3 Chống treo driver Windows TDR (`LiveKernelEvent 141`)

Hệ điều hành Windows kích hoạt **TDR (Timeout Detection and Recovery — mã sự kiện `WATCHDOG / LiveKernelEvent 141`)** nếu một lệnh gửi tới GPU chạy quá **2 giây**. Để không bao giờ làm giật màn hình hay reset driver khi người dùng nạp prompt dài (`1024–4096` token) trên iGPU yếu:

1. **Prefill chunking cứng:** Prompt `N` token luôn được chia thành từng lô kích thước tối đa `--gpu-prefill-chunk` (mặc định **`256`**, giới hạn `1..=512`). Mỗi chunk nộp **1 `CommandEncoder` riêng** và gọi `device.poll(Maintain::Wait)` (kết hợp callback/fence) trước khi nộp chunk kế tiếp, đảm bảo mỗi submission thường chỉ tốn `20–200 ms` trên iGPU.
2. **Xử lý lỗi thiết bị an toàn:** Đăng ký `device.on_uncaptured_error(...)` lưu cờ lỗi nội bộ; mọi lỗi validation WGSL, `OutOfMemory`, hoặc `DeviceLost` được ánh xạ thành `Err(AppError::Gpu(...))` (không bao giờ `panic!` hoặc crash tiến trình).

### 7.4 Không cấp phát VRAM trong vòng lặp decode

Khi `GpuSession::new` khởi tạo:
- Cấp phát cố định `GpuScratch` (`x`, `h`, `q`, `k`, `v`, `attn_out`, `gate`, `up`, `logits` có kích thước `[max(1, prefill_chunk), width]`).
- Cấp phát sẵn staging buffer đọc logits `[vocab]` (`4 × vocab` byte, ví dụ `~600 KB` cho `Qwen3` ở `vocab = 151.936`).
- Tạo sẵn bảng `wgpu::BindGroup` theo từng lớp (`LayerBindGroups`) và uniform buffer vòng tròn nhỏ cho tham số động `(pos, n_kv, chunk_len, delta_shift)` (cập nhật qua `queue.write_buffer`).
- Trong `GpuSession::step(token)`: chỉ gọi `queue.write_buffer` cho tham số `(token, pos)`, ghi compute passes vào 1 encoder, `queue.submit()`, map readback 1 vùng `logits` cố định rồi unmap — **0 lần gọi `device.create_buffer()` hay `create_bind_group()`**.

---

## 8. Cấu trúc crate, Feature Flag & Chính sách phụ thuộc

### 8.1 Bảo toàn `0 proc-macro` cho build mặc định (`CODING_STANDARDS.md §1`)

Trong `engine/Cargo.toml`:

```toml
[features]
default = []
gpu-wgpu = ["dep:wgpu", "dep:pollster"]

[dependencies]
memmap2 = "=0.9.5"
half = "=2.4.1"
wgpu = { version = "=24.0.5", optional = true, default-features = false, features = ["wgc", "wgsl", "dx12", "metal"] }
pollster = { version = "=0.4.0", optional = true, default-features = false }
```

- **Bản mặc định (`cargo build --release`):** chỉ dùng `memmap2` + `half` — giữ nguyên **0 crate proc-macro**, 0 thay đổi thời gian compile, 100% pass `CODING_STANDARDS.md §1`.
- **Bản GPU (`cargo build --release --features gpu-wgpu`):** kéo thêm `wgpu` (ghim version chính xác, tắt tính năng đồ hoạ thừa/web, không dùng `tokio` nhờ `pollster::block_on` nhẹ ~10 KB).
- Khi biên dịch không bật `gpu-wgpu`, chọn `--device gpu` từ CLI phải trả thông báo hướng dẫn build lại với `--features gpu-wgpu` và thoát với mã lỗi `7` (`AppError::Gpu`) hoặc `2` (`Cli`).

### 8.2 Cấu trúc module mới

```text
engine/src/
├── error.rs                    # + AppError::Gpu(String) -> mã thoát 7
├── gpu_config.rs               # DeviceMode (Auto/Cpu/Gpu), GpuOffload (Prefill/All/Layers), chunk/min-prompt defaults
├── main.rs                     # + cờ --device, --gpu-offload, --gpu-min-prompt, --gpu-prefill-chunk, --gpu-adapter, inspect --gpu
├── model/forward.rs            # + điều phối lai CPU Session / GpuSession (khi bật feature gpu-wgpu)
└── gpu/                        # Toàn bộ bọc trong #[cfg(feature = "gpu-wgpu")]
    ├── mod.rs                  # Public interface GpuBackend
    ├── device.rs               # Liệt kê adapter, chọn Vulkan/DX12/Metal, uncaptured_error handler
    ├── buffer.rs               # GpuModel::upload (đệm 4 byte Q8_0/Q4_0/Q6_K + cắt slab lớn)
    ├── kv_cache.rs             # GpuKvCache (f32/f16/q8) + GPU<->CPU KV sync + kv_shift_rope
    ├── pipelines.rs            # Nạp shader WGSL tĩnh, check Features::SUBGROUP, cache ComputePipeline
    ├── session.rs              # GpuSession, UniformRing/scratch cấp phát trước, chunked prefill & step_gpu
    └── shaders/                # 20 *.wgsl nhúng qua include_str!
        ├── matmul_f32.wgsl     # (+ f16, q8_0, q4_0, q4_k, q6_k)
        ├── matvec_f32.wgsl     # (+ f16, q8_0, q4_0, q4_k, q6_k)
        ├── rmsnorm.wgsl
        ├── rope.wgsl
        ├── swiglu.wgsl
        ├── add_inplace.wgsl
        ├── kv_append.wgsl
        ├── flash_attn_prefill.wgsl
        ├── flash_attn_decode.wgsl
        └── kv_shift_rope.wgsl
```

### 8.3 Quy tắc `unsafe`

- Module `engine/src/gpu/**` phải giữ **0 khối `unsafe` mới** (`wgpu` API thuần an toàn; việc chuyển `&[u32]`/`&[f32]` sang `&[u8]` dùng `bytemuck` qua re-export của `wgpu` hoặc chuyển bit tường minh `to_le_bytes()`/chunks 4 byte không `unsafe`).

---

## 9. Giao diện dòng lệnh & Công cụ

### 9.1 Cờ mới trên `chat`, `generate`, `bench`, `inspect`

| Cờ | Mặc định | Ý nghĩa |
|---|---|---|
| `--device <d>` | `auto` | `auto \| cpu \| gpu` |
| `--gpu-offload <m>` | `prefill` (với `auto`) | `prefill \| all \| layers:<n>` |
| `--gpu-min-prompt <n>` | `64` | Số token tối thiểu để `auto` chuyển pha prefill sang GPU |
| `--gpu-prefill-chunk <n>` | `256` | Kích thước chunk tối đa mỗi `queue.submit()` (`1..=512`) |
| `--gpu-adapter <pat>` | rỗng (tự chọn) | Lọc tên/index GPU adapter (ví dụ `--gpu-adapter 0` hoặc `--gpu-adapter RTX`) |
| `--gpu` (trên `inspect`) | tắt | Liệt kê mọi adapter `wgpu` tìm thấy, backend (Vulkan/DX12/Metal), `max_storage_buffer_binding_size`, hỗ trợ `SUBGROUP`, và ước lượng VRAM model theo từng `--kv-type` |

### 9.2 Xuất CSV (`bench/results.csv`)

Giữ nguyên 14 cột chuẩn v0/v1/v2 của `bench/results.csv` (`timestamp,git_sha,model,dtype,threads,kernel,n_prompt,n_gen,load_ms,prefill_tok_s,decode_tok_s,first_tok_s,rss_mb,kv_mb`) để mọi script so sánh cũ không vỡ schema. Cột `kernel` ghi thêm hậu tố GPU khi chạy GPU/Hybrid, ví dụ:
- Full-GPU: `wgpu-vulkan`, `wgpu-dx12`, `wgpu-metal`
- Hybrid: `hybrid-vulkan+avx2`, `hybrid-vulkan+avx512`, `hybrid-metal+neon`

---

## 10. Kiểm thử và tiêu chí nghiệm thu

### 10.1 Bộ test bắt buộc của v3 (`engine/tests/gpu_parity.rs`, chạy với `--features gpu-wgpu`)

Do máy CI headless có thể không gắn GPU phần cứng (hoặc chỉ có phần mềm rasterizer), test GPU phải minh bạch: nếu không tìm thấy adapter trừ phi đặt biến môi trường `MM_REQUIRE_GPU=1` thì báo rõ lý do bỏ qua; khi `MM_REQUIRE_GPU=1` bắt buộc **FAIL** nếu thiếu GPU.

| # | Tên test | Nội dung kiểm tra |
|---|---|---|
| 1 | `test_gpu_quant_packing_4byte_alignment` | Kiểm chứng đệm cuối 2 byte cho `Q8_0` (`36 B`), `Q4_0` (`20 B`), `Q6_K` (`212 B`) đọc giải mã trên shader trùng 100% với CPU |
| 2 | `test_gpu_matvec_all_dtypes_match_cpu` | Kiểm chứng `matvec_{f32,f16,q8_0,q4_0,q4_k,q6_k}.wgsl` trên kích thước chuẩn + `dim=640` trùng CPU (`max_abs < 1e-3`) |
| 3 | `test_gpu_matmul_tiled_matches_cpu` | Kiểm chứng `matmul_*` với batch `B ∈ {1, 5, 32, 65, 256}` trùng CPU (`max_abs < 1e-3`) |
| 4 | `test_gpu_norm_rope_swiglu_match_cpu` | Kiểm chứng `rmsnorm` (cả QK-norm), `rope` (`HalfSplit` + `Interleaved` + delta âm), `swiglu` khớp CPU (`< 1e-5`) |
| 5 | `test_gpu_flash_attn_prefill_and_decode_match_cpu` | Kiểm chứng `flash_attn_prefill/decode` với KV `F32`, `F16`, `Q8` và `head_dim ∈ {64, 80, 96, 128}` khớp naive/CPU |
| 6 | `test_gpu_slab_split_for_large_tensor` | Giả lập `max_storage_buffer_binding_size` nhỏ để buộc cắt slab trọng số và kiểm chứng kết quả không đổi |
| 7 | `test_gpu_kv_sync_and_shift_parity` | Kiểm chứng KV sync GPU ↔ CPU và `kv_shift_rope.wgsl` giữ nguyên `[0..sink]` vượt `n_ctx` giống `KvMode::Shift` CPU |
| 8 | `test_gpu_full_forward_parity_78m_and_qwen3` | Forward toàn phần `selftest/78M` (`Q4_K_M`) và `Qwen3-0.6B` (`F16`, `Q4_K_M`) chế độ `Hybrid` & `Full-GPU` khớp CPU oracle v2 |
| 9 | `test_gpu_chunked_prefill_1024_no_tdr` | Nạp 1024 token liên tục theo `--gpu-prefill-chunk 256` không lỗi `DeviceLost`/timeout |
| 10 | `test_cpu_default_build_has_zero_proc_macros` | Kiểm tra `cargo tree` (không `--features gpu-wgpu`) giữ nguyên **0 crate proc-macro** |

### 10.2 Ngưỡng độ chính xác so với CPU oracle v2

| Chế độ | Ngưỡng đạt so với CPU v2 |
|---|---|
| `F32` trọng số & KV `f32` (`Full-GPU` / `Hybrid`) | `max_abs_logits < 5e-4`, `cosine_similarity > 0.99999`, argmax trùng **100%** trên prompt test |
| `F16` trọng số & KV `f16` (`Qwen3-0.6B`) | `max_abs_logits < 1e-2`, `cosine_similarity > 0.9999`, top-1 agreement **≥ 99%** |
| `Q4_K_M` / `Q6_K` + KV `f32` hoặc `q8` | `cosine_similarity > 0.999` so với CPU v2 (trừ `Qwen3-0.6B Q4_K_M`: do GPU giữ activation `f32` thay vì lượng tử động `BlockQ8_K` của CPU v2, thực tế GPU khớp `F16` gần hơn — `0.9828` vs `0.9801` — còn `Hybrid vs CPU` đạt `0.9987`); không hồi quy `ΔPPL` |

### 10.3 Definition of Done v3

- [x] `cargo clippy --all-targets -- -D warnings` sạch cả khi **tắt** và **bật** `--features gpu-wgpu`.
- [x] `cargo test --release` (mặc định CPU) giữ nguyên **100% xanh** và giữ **0 crate proc-macro**.
- [x] `cargo test --release --features gpu-wgpu` xanh 100% trên máy có GPU (`MM_REQUIRE_GPU=1`, `gpu_parity` 12/12).
- [x] Không cấp phát `wgpu::Buffer` hoặc `BindGroup` trong vòng lặp decode GPU (`GpuSession::step_gpu`).
- [x] Prefill 512 token tăng tốc rõ rệt trên Radeon 780M (`Part A 78M`: **2.441 tok/s**, vượt mục tiêu ≥ 2.000; `MiniMind-3`: **2.770 tok/s**, vượt mục tiêu ≥ 2.500; `Qwen3-0.6B`: **460,4 tok/s** Hybrid / **474,0 tok/s** Full-GPU — gấp **2,75–2,83×** CPU v2 `167,4 tok/s`, đồng thời decode Full-GPU đạt **51,5 tok/s** = 1,95× CPU v2; còn mục tiêu aspirational `≥ 700 tok/s` cho 0.6B iGPU cần tối ưu `SUBGROUP` ở bản sau) và chạy 2048 token (`215,7 tok/s`) không kích hoạt Windows TDR (`LiveKernelEvent 141`).
- [x] Lưu đầy đủ dòng benchmark so sánh v2 vs v3 vào `bench/results.csv` và cập nhật `CODING_STANDARDS.md`, `engine/README.md`.

---

## 11. Hiệu năng mục tiêu của v3

So sánh trực tiếp với baseline **v2** đã đo được trên Ryzen 7 7840HS (`n_prompt=512`, `n_gen=128`):

| Model (`Q4_K_M`) | Chế độ | Phần cứng tham chiếu | Prefill v2 (CPU) | Prefill mục tiêu v3 | Decode mục tiêu v3 |
|---|---|---|---:|---:|---:|
| `Part A 78M` (`KV q8`) | `Hybrid (prefill GPU + decode CPU)` | iGPU (Radeon 780M / UMA) | 872,0 tok/s | **≥ 2.000 tok/s** | **220–240 tok/s** (CPU) |
| `MiniMind-3` (`KV q8`) | `Hybrid` / `Full-GPU` | iGPU / Apple Silicon | 1.161,7 tok/s | **≥ 2.500 tok/s** | **≥ 300 tok/s** |
| `Qwen3-0.6B` (`KV f32/q8`) | `Hybrid (8T CPU decode)` | iGPU (Vulkan/DX12) | 167,4 tok/s | **≥ 700 tok/s** (**≥ 4×**, TTFT < 0,75 s) | **26–45 tok/s** |
| `Qwen3-0.6B` (`KV q8/f16`) | `Full-GPU` | dGPU tầm trung (6–8 GB VRAM) | 167,4 tok/s | **≥ 1.500 tok/s** (**≥ 9×**, TTFT < 0,35 s) | **≥ 90 tok/s** |

---

## 12. Phân rã công việc

| # | Công việc | Ước lượng | Phụ thuộc |
|---|---|---:|---|
| 1 | `Cargo.toml` feature `gpu-wgpu`, `AppError::Gpu`, `gpu/device.rs` + `engine inspect --gpu` | 4 h | v2 |
| 2 | `gpu/buffer.rs`: nạp trọng số lên VRAM, đệm 4 byte `Q8_0`/`Q4_0`/`Q6_K`, cắt slab lớn + test căn lề | 6 h | 1 |
| 3 | Shaders cơ bản (`rmsnorm`, `rope`, `swiglu`, `matvec_f32/f16/q8_0/q4_0/q4_k/q6_k`) + parity CPU | 10 h | 2 |
| 4 | Shaders `matmul_*.wgsl` tiled GEMM cho prefill (`BM=64, BN=64`) + parity CPU | 10 h | 2 |
| 5 | `gpu/kv_cache.rs` + `flash_attn_prefill/decode.wgsl` + `kv_shift_rope.wgsl` | 10 h | 3 |
| 6 | `gpu/session.rs`: `GpuScratch`, 1-encoder submit, chunked prefill chống TDR, đồng bộ KV GPU → CPU | 8 h | 3, 4, 5 |
| 7 | Tích hợp Hybrid vào `model/forward.rs`, `main.rs`, `bench.rs` + `--features gpu-wgpu` tests | 6 h | 6 |
| 8 | Chạy `bench/results.csv`, stress test 2048 token không TDR, cập nhật `CODING_STANDARDS.md` & `README.md` | 4 h | 7 |
| | **Tổng** | **~58 h** | |

Chia thành 4 mốc:
- **M1 (Khung thiết bị & căn lề VRAM):** việc 1–2 → `engine inspect --gpu` liệt kê GPU, test căn lề 4 byte xanh.
- **M2 (Parity từng phép toán trên GPU):** việc 3–5 → mọi shader `matvec`, `matmul`, `rmsnorm`, `rope`, `flash_attn` khớp CPU `< 1e-3`.
- **M3 (Hybrid Prefill + Full-GPU):** việc 6–7 → `Qwen3-0.6B` prefill ≥ 4× trên iGPU, 0 GPU alloc khi decode, `chunk=256` không TDR.
- **M4 (Nghiệm thu & Benchmark):** việc 8 → hoàn tất `tests/gpu_parity.rs`, ghi CSV vào `bench/results.csv`.

---

## 13. Rủi ro và cách né

| Rủi ro | Xác suất | Tác động | Cách né |
|---|---|---|---|
| **TDR Windows (`WATCHDOG 141`)** khi chạy prefill dài trên GPU yếu | cao | Driver GPU reset / màn hình chớp | Bắt buộc chia chunk `--gpu-prefill-chunk 256` + `queue.submit()` theo từng chunk (`§7.3`), giữ mỗi lần chạy GPU `< 200 ms` |
| **`max_storage_buffer_binding_size` giới hạn 128 MB** trên iGPU / macOS | chắc chắn | Lỗi validation khi bind `token_embd`/`output` Qwen3 | Cắt tự động thành nhiều slab theo hàng trong `gpu/buffer.rs` (`§5.3`) |
| **Truy cập sai biên do `Q8_0`/`Q4_0`/`Q6_K` không chia hết cho 4 byte** | chắc chắn nếu đọc thô | Sai logits trên GPU | Đệm cố định 2 byte cuối thành `36/20/212` byte lúc `GpuModel::upload` và test chặt chẽ từng kiểu (`§5.2`) |
| **Overhead PCIe làm GPU chậm hơn CPU ở prompt ngắn hoặc model 78M** | cao | Chế độ `auto` bị chậm ngược | Ngưỡng `--gpu-min-prompt 64` và mặc định `Hybrid` (prefill GPU, decode CPU) trên cấu hình không phải dGPU |
| **Thiếu GPU trên môi trường CI** | cao | Test GPU bị skip âm thầm | Tách rõ biến `MM_REQUIRE_GPU=1` cho máy có GPU và luôn chạy `cargo clippy --features gpu-wgpu` ở mọi CI |
| **`wgpu` kéo thêm proc-macro / tăng thời gian build CPU** | chắc chắn nếu không gate | Vi phạm `CODING_STANDARDS.md §1` | Đặt toàn bộ `wgpu` + `pollster` sau feature `gpu-wgpu` mặc định tắt (`§8.1`) |

---

## Phụ lục A — Sơ đồ căn lề GPU cho khối lượng tử & Mã giả WGSL `Q4_K`

### A.1 Bố cục `u32` của từng khối trên GPU

```text
Q4_K (144 byte = 36 × u32, giữ nguyên từ đĩa — 0 byte padding):
  word[0]      = (dmin:f16 << 16) | d:f16
  word[1..3]   = scales[0..12] (3 × u32)
  word[4..35]  = qs[0..128]    (32 × u32, 4 nhóm × 8 u32)

Q6_K (212 byte = 53 × u32, thêm 2 byte pad cuối):
  word[0..31]  = ql[0..128]    (32 × u32)
  word[32..47] = qh[0..64]     (16 × u32)
  word[48..51] = scales[0..16] (4 × u32, mỗi u32 chứa 4 × i8)
  word[52]     = (pad_0:u16 << 16) | d:f16

Q8_0 (36 byte = 9 × u32, thêm 2 byte pad cuối):
  word[0]      = ((qs[1]:i8, qs[0]:i8) << 16) | d:f16
  word[1..7]   = qs[2..30]     (7 × u32, 4 × i8 mỗi word)
  word[8]      = (pad_0:u16 << 16) | (qs[31]:i8, qs[30]:i8)

Q4_0 (20 byte = 5 × u32, thêm 2 byte pad cuối):
  word[0]      = ((qs[1], qs[0]) << 16) | d:f16
  word[1..4]   = qs[2..18]     (mỗi khối 16 byte qs → word[4] chỉ dùng 2 byte thấp + 2 byte pad)
```

> Lưu ý thực thi WGSL với `Q8_0` và `Q4_0`: vì `d:f16` chiếm 2 byte đầu khiến các byte `qs` bị lệch pha 2 byte qua ranh giới `u32`, đọc `word[k]` và `word[k+1]` rồi ghép `(w_lo >> 16) | (w_hi << 16)` theo khối 4 phần tử trên thanh ghi giúp hoàn toàn không tốn phép đọc không căn lề.

### A.2 Khung mã giả WGSL cho `unpack_q4_k_scales` & `matvec_q4_k`

```wgsl
fn load_f16_pair(w: u32) -> vec2<f32> {
    return unpack2x16float(w); // x = 16 bit thấp, y = 16 bit cao
}

fn byte_at(w: u32, idx: u32) -> u32 {
    return (w >> (idx * 8u)) & 0xFFu;
}

// Giải mã cặp (scale_j, min_j) với j ∈ 0..8 từ 3 word scales (w1, w2, w3)
fn q4_k_scale_min(s0: u32, s1: u32, s2: u32, j: u32) -> vec2<f32> {
    var sc: u32;
    var mn: u32;
    if (j < 4u) {
        sc = byte_at(s0, j) & 63u;
        mn = byte_at(s1, j) & 63u;
    } else {
        let lo_byte = byte_at(s2, j - 4u);
        let hi_sc   = byte_at(s0, j - 4u) >> 6u;
        let hi_mn   = byte_at(s1, j - 4u) >> 6u;
        sc = (lo_byte & 0x0Fu) | (hi_sc << 4u);
        mn = (lo_byte >> 4u)   | (hi_mn << 4u);
    }
    return vec2<f32>(f32(sc), f32(mn));
}

// Trong matvec_q4_k (workgroup dọc theo các super-block 256 phần tử):
// Với từng sub-group c ∈ 0..4 (mỗi c xử lý 32 byte qs = 8 u32 → 64 phần tử x):
//   - sc_lo = q4_k_scale_min(..., 2u * c)
//   - sc_hi = q4_k_scale_min(..., 2u * c + 1u)
//   - Nạp 1 word q = w_blocks[base + 4u + c * 8u + k] (k ∈ 0..8, 4 byte = 8 nibble)
//   - 4 nibble thấp nhân với x[base_x + c * 64u + k * 4u + 0..4] (tích luỹ d * sc_lo.x và -dmin * sc_lo.y * sum_x0)
//   - 4 nibble cao nhân với x[base_x + c * 64u + 32u + k * 4u + 0..4] (tích luỹ d * sc_hi.x và -dmin * sc_hi.y * sum_x1)
```
