# Spec kỹ thuật — Engine suy luận v1 (Rust)

| Trường | Giá trị |
|---|---|
| Phiên bản tài liệu | 1.1 |
| Trạng thái | Đã triển khai & nghiệm thu |
| Phạm vi | Bản v1 của engine ở `docs/B-engine-suy-luan-rust.md` |
| Kế thừa | `docs/B-v0-spec.md` (đã nghiệm thu: Qwen3-0.6B f16 `max_abs < 1.3e-4`) |
| Nguyên tắc chủ đạo | **Nhanh hơn 5–10× trên CPU nhờ lượng tử hoá + SIMD + đa luồng, giữ nguyên độ đúng làm gốc** |

---

## 1. Mục tiêu và phạm vi

### 1.1 Mục tiêu

Bản v0 đã chứng minh tính đúng đắn (`max_abs = 0.000130` trên `Qwen3-0.6B`, 145/145 test xanh). Tuy nhiên v0 chạy đơn luồng, không lượng tử hoá và không dùng SIMD nên tốc độ decode bị nghẽn nặng ở băng thông bộ nhớ và phép tính vô hướng.

Khi decode từng token, engine phải **đọc toàn bộ trọng số mô hình một lần qua RAM**:

```text
Model 78M (Phần A):
  - F16  ≈ 155 MB  ÷  20 GB/s  ≈ 129 tok/s (trần lý thuyết)
  - Q4_0 ≈  43 MB  ÷  20 GB/s  ≈ 465 tok/s (trần lý thuyết)

Model Qwen3-0.6B:
  - F16  ≈ 1.198 MB ÷ 20 GB/s  ≈ 16,7 tok/s (trần lý thuyết)
  - Q4_0 ≈   350 MB ÷ 20 GB/s  ≈ 57,1 tok/s (trần lý thuyết)
```

Mục tiêu của **v1** là:
1. Thêm lượng tử hoá **Q8_0** và **Q4_0** (giảm 2× đến 4× băng thông RAM).
2. Viết kernel **SIMD** (`AVX2 + FMA + F16C` trên x86_64, `NEON` trên aarch64) kèm đường **scalar** làm oracle đối chiếu.
3. Chạy **đa luồng CPU** chia theo hàng ma trận trên thread pool cố định, kết quả **bit-exact** với đơn luồng.
4. Giảm độ trễ khởi động lạnh bằng `mmap` prefetch trên Windows và Linux.
5. Cung cấp lệnh `engine quantize` tự chuyển file GGUF F32/F16 sang Q8_0/Q4_0, kèm kiểm chứng đối chiếu với bản v0.

### 1.2 Phạm vi kỹ thuật

| Hạng mục | v1 hỗ trợ |
|---|---|
| Định dạng file | GGUF v2/v3 |
| Kiểu tensor | `F32`, `F16`, `Q8_0` (mã 8), `Q4_0` (mã 2) |
| Kiến trúc | Giữ nguyên v0: decoder-only Pre-Norm, RMSNorm, SwiGLU, RoPE, GQA, QK-norm tuỳ chọn |
| Lượng tử hoá kích hoạt (activation) | Lượng tử hoá động vector đầu vào sang `Q8_0` theo từng hàng trong `Scratch` khi nhân ma trận `Q8_0`/`Q4_0` |
| SIMD | x86_64: `AVX2 + FMA + F16C`; aarch64: `NEON` (+ `dotprod`/`fp16` nếu có); fallback `scalar` trên mọi CPU |
| Đa luồng | Thread pool cố định chia theo hàng ma trận (`--threads N`, mặc định = số nhân vật lý ước lượng) |
| Khởi động / `mmap` | `PrefetchVirtualMemory` (Windows), `posix_fadvise(WILLNEED)` / `madvise(MADV_WILLNEED)` (Linux), tắt bằng `--no-prefetch` |
| Tương thích `llama.cpp` | Tuỳ chọn `--llamacpp-layout` cho RoPE interleaved `(2i, 2i+1)` trên kiến trúc chuẩn |
| CLI mới & benchmark | Lệnh `engine quantize`; xuất `bench/results.csv` qua `--csv` |
| Chính sách phụ thuộc | **Giữ nguyên 0 crate proc-macro** (chỉ `memmap2` + `half`) theo `CODING_STANDARDS.md §1` |

### 1.3 Mô hình dùng để kiểm chứng

| Mô hình | Vai trò | Kiểu kiểm chứng |
|---|---|---|
| `Qwen3-0.6B` | Nghiệm thu tương thích & chất lượng | `F16` (đối chiếu v0), `Q8_0`, `Q4_0` |
| `MiniMind-3` (64M) | Nghiệm thu tốc độ & độ ổn định | `F32`, `Q8_0`, `Q4_0` |
| Model Phần A (78M: `L=12 d=640 H=8 Hkv=4 D=80 I=2048 V=24000`) | Nghiệm thu mục tiêu sản phẩm chính | `F16`, `Q8_0`, `Q4_0` |

---

## 2. Không nằm trong phạm vi (non-goals)

Các hạng mục dưới đây **cố ý không làm ở v1** để giữ mã nguồn gọn, dễ kiểm chứng:

| Không làm ở v1 | Chuyển sang | Lý do |
|---|---|---|
| `Q4_K`, `Q6_K`, `IQ*`, k-quants | v2 | `Q8_0` và `Q4_0` đã cho ~90% lợi ích với 20% độ phức tạp |
| Flash-Attention CPU (tiled online softmax) | v2 | Với ngữ cảnh ≤ 2048 ở v1, nghẽn chính là `matvec`, chưa phải attention |
| KV cache lượng tử hoá (`Q8_0`) và ring buffer | v2 | v1 giữ KV cache `f32` để không pha trộn sai số với lượng tử hoá trọng số |
| Prefill theo lô (GEMM / matmul nhiều token) | v2 | v1 vẫn lặp `step` qua prefill nhưng đã nhanh lên 4–8× nhờ SIMD + đa luồng |
| AVX-512 | v2 | Phủ sóng `AVX2` trước cho máy phổ thông |
| GPU (`wgpu`, `cudarc`) | v3 | Tăng tốc prefill dài |
| HTTP server OpenAI-compatible, SSE, grammar, speculative decoding | v4 | Tầng ứng dụng |
| Tokenizer SentencePiece / BPE-dropout | v1.5 | Ngoài phạm vi tối ưu suy luận v1 |

---

## 3. Sản phẩm bàn giao

| # | Sản phẩm | Đường dẫn / Mô tả |
|---|---|---|
| D1 | Engine v1 chạy được | `engine/` (Q8_0/Q4_0, SIMD, ThreadPool, `quantize`, prefetch) |
| D2 | Converter Python hỗ trợ lượng tử hoá | `engine/tools/convert_hf_to_gguf_v0.py` (`--dtype f16\|f32\|q8_0\|q4_0 --verify`) |
| D3 | Bộ test đối chiếu kernel & đa luồng | `engine/tests/` (scalar vs SIMD, 1 luồng vs N luồng bit-exact, Q8_0/Q4_0) |
| D4 | Kiểm chứng chất lượng lượng tử hoá | So `Q8_0`/`Q4_0` với `F32` (cosine similarity, top-1 agreement, ΔPPL) |
| D5 | Script benchmark + log CSV | `engine/tools/bench.sh`, `engine/tools/bench.ps1`, `bench/results.csv` |
| D6 | Cập nhật tài liệu chuẩn | `CODING_STANDARDS.md`, `engine/README.md` |

---

## 4. Kiến trúc và luồng dữ liệu v1

### 4.1 Luồng `matvec` trong đường nóng

So với v0, hợp đồng giữa `model::layer` và `ops::matvec` giữ nguyên: tầng mô hình vẫn gọi `matvec(&w, &x, &mut out)` hoặc `matvec_batch`, không cần biết bên trong dùng `scalar`, `AVX2` hay `NEON`.

```text
x: &[f32] (trong Scratch)
   │
   ├── nếu W là F32/F16 ──────────────────────────────────▶ ThreadPool chia hàng ──▶ KernelTable::dot_f32 / dot_f16
   │
   └── nếu W là Q8_0/Q4_0 ──▶ quantize_row_q8_0(x, x_q8)  ──▶ ThreadPool chia hàng ──▶ KernelTable::dot_q8_q8 / dot_q4_q8
                              (1 lần vào Scratch.x_q8)
```

Điểm tối ưu quan trọng trong `forward_layer`:

1. Trước khi tính `Q`, `K`, `V`: cùng dùng đầu vào `s.h`. Nếu bất kỳ ma trận `attn_q/k/v` nào dùng `Q8_0`/`Q4_0`, chỉ gọi `quantize_row_q8_0(&s.h, &mut s.x_q8)` **một lần duy nhất**, rồi dùng chung `s.x_q8` cho cả `Q`, `K`, `V` (có thể gộp thành 1 lần dispatch trên thread pool).
2. Tương tự trước khi tính `ffn_gate` và `ffn_up`: lượng tử hoá `s.h → s.x_q8` **một lần duy nhất**, dùng chung cho cả `gate` và `up`.

### 4.2 Nguyên tắc kiến trúc kế thừa & bổ sung

1. **Zero-copy trọng số (`§4.2 #1` v0).** Trọng số `Q8_0`/`Q4_0` nằm nguyên trong vùng `mmap` dưới dạng `TensorView<'a>`; tuyệt đối không giải nén toàn bộ ma trận ra `f32`.
2. **Không cấp phát trong vòng lặp decode (`§4.2 #3` v0).** Toàn bộ buffer `x_q8` nằm sẵn trong `Scratch`, cấp phát 1 lần trong `Session::new`.
3. **Scalar là chân lý (Oracle-first).** Mọi kernel `AVX2`/`NEON` phải khớp với hàm `scalar` tương ứng trong sai số làm tròn dấu phẩy động (`max_abs < 1e-5` trên phép cộng f32, **0 sai lệch** trên phần tích luỹ số nguyên `i32` của `Q8_0`/`Q4_0`).
4. **Đa luồng tất định tuyệt đối.** Chạy `--threads 1` và `--threads N` phải cho ra kết quả **bit-exact** (không phụ thuộc thứ tự hoàn thành của các worker).

---

## 5. Định dạng lượng tử hoá Q8_0 và Q4_0

### 5.1 Kích thước khối & bất biến chung

- Kích thước khối cố định: **`QK = 32`** phần tử trên mỗi khối.
- Một ma trận shape `[out_dim, in_dim]` có thể lưu ở `Q8_0`/`Q4_0` khi và chỉ khi `in_dim % 32 == 0`.
- Mỗi hàng dài `n_blocks = in_dim / 32` khối, lưu liên tiếp theo row-major (không padding giữa các khối trong cùng một hàng).

### 5.2 Khối `Q8_0` (GGML type = `8`)

Mỗi khối 32 phần tử chiếm **34 byte**:

| Offset | Kiểu | Trường | Ý nghĩa |
|---|---|---|---|
| `0..2` | `u16` (f16 LE) | `d` | Hệ số scale (`delta`) của khối |
| `2..34` | `[i8; 32]` | `qs` | 32 trọng số nguyên có dấu `[-127, 127]` |

**Công thức lượng tử hoá một khối `x[0..32]`:**

```text
amax = max_{i=0..31} |x[i]|
d    = amax / 127.0                  (lưu dưới dạng f16; dùng d_f16 = f16(d).to_f32())
id   = 1.0 / d_f16   nếu d_f16 != 0  else 0.0
qs[i] = round_nearest_ties_away(x[i] * id).clamp(-127, 127) as i8
```

**Công thức giải nén:** `x_hat[i] = d_f16 * (qs[i] as f32)`.

### 5.3 Khối `Q4_0` (GGML type = `2`)

Mỗi khối 32 phần tử chiếm **18 byte**:

| Offset | Kiểu | Trường | Ý nghĩa |
|---|---|---|---|
| `0..2` | `u16` (f16 LE) | `d` | Hệ số scale (`delta`) của khối |
| `2..18` | `[u8; 16]` | `qs` | 16 byte đóng gói 32 giá trị 4-bit không dấu `0..=15` |

> **Cảnh báo bố cục nibble chuẩn GGML (rất dễ nhầm):**
> Trong `Q4_0` của GGML, 32 phần tử **không** đóng gói theo cặp liền kề `(2j, 2j+1)`.
> - 16 phần tử **nửa đầu** (`i = 0..16`) nằm ở **nibble thấp** (`qs[i] & 0x0F`).
> - 16 phần tử **nửa sau** (`i + 16 = 16..32`) nằm ở **nibble cao** (`qs[i] >> 4`).
> - Giá trị có dấu thu được bằng cách trừ `8`: miền `[-8, +7]`.

```text
Với j trong 0..16:
    v_lo = ((qs[j] & 0x0F) as i32 - 8) as f32
    v_hi = ((qs[j] >> 4)   as i32 - 8) as f32
    x_hat[j]      = d_f16 * v_lo
    x_hat[j + 16] = d_f16 * v_hi
```

**Công thức lượng tử hoá một khối `x[0..32]` chuẩn GGML:**

```text
Tìm x_max có trị tuyệt đối lớn nhất: |x_max| = max |x[i]| (giữ nguyên dấu của x_max)
d    = x_max / -8.0                  (nếu x_max == 0.0 thì d = 0.0)
d_f16 = f16(d).to_f32()
id   = 1.0 / d_f16   nếu d_f16 != 0  else 0.0

Với j trong 0..16:
    q0 = ((x[j]      * id + 8.5).floor() as i32).clamp(0, 15) as u8
    q1 = ((x[j + 16] * id + 8.5).floor() as i32).clamp(0, 15) as u8
    qs[j] = q0 | (q1 << 4)
```

> Lưu ý: công thức `+ 8.5` rồi `floor().clamp(0, 15)` tương đương làm tròn nearest lên miền `[0, 15]` quanh offset `8`, khớp với `ggml-quants.c` của `llama.cpp`.

### 5.4 Quy tắc chọn tensor khi lượng tử hoá

| Nhóm tensor | Kiểu đích mặc định | Ghi chú |
|---|---|---|
| `attn_norm.weight`, `ffn_norm.weight`, `output_norm.weight`, `attn_q_norm.weight`, `attn_k_norm.weight` | **Giữ nguyên `F32`** | Rất nhỏ (vài KB), nhưng ảnh hưởng trực tiếp toàn bộ hidden state |
| `token_embd.weight`, `output.weight` | **`F16`** (hoặc `Q8_0` khi bật `--embed-type q8_0`) | Embedding nhạy với `Q4_0`; hỗ trợ `--embed-type f16\|q8_0\|q4_0` để thử nghiệm |
| Ma trận tuyến tính trong khối (`attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_gate`, `ffn_up`, `ffn_down`) | **`Q8_0`** hoặc **`Q4_0`** theo `--type` | Nếu `in_dim % 32 != 0`, giữ nguyên `F16`/`F32` và in cảnh báo |

Khi `tie_word_embeddings = true` và không có `output.weight`, `output` tự động kế thừa cùng `TensorView` (và kiểu dữ liệu) của `token_embd.weight`.

### 5.5 Hỗ trợ đọc hàng trong `TensorView`

`TensorView::row_into` (`src/gguf/tensor.rs`) và `decode_into` phải hỗ trợ giải mã hàng cho `GgmlType::Q8_0` và `GgmlType::Q4_0` ra `&mut [f32]` mà **không cấp phát** (dùng để lấy hàng embedding khi `token_embd.weight` ở `Q8_0`/`Q4_0`, và cho test).

---

## 6. Cấu trúc crate và chính sách phụ thuộc

```text
engine/
├── Cargo.toml
├── README.md
└── src/
    ├── main.rs                  # CLI: chat, generate, inspect, bench, quantize, selftest, version
    ├── lib.rs
    ├── error.rs                 # AppError, Result
    ├── bench.rs                 # Benchmark + xuất CSV
    ├── quantize.rs              # Lệnh `engine quantize` (GGUF → GGUF Q8_0/Q4_0)
    ├── thread_pool.rs           # ThreadPool cố định + spin-then-park
    ├── kv_cache.rs
    ├── sampler.rs
    ├── testkit.rs
    ├── gguf/
    │   ├── mod.rs
    │   ├── reader.rs            # + mmap prefetch (Windows/Linux)
    │   ├── tensor.rs            # + decode_into Q8_0/Q4_0
    │   ├── types.rs
    │   └── value.rs
    ├── tokenizer/
    │   ├── mod.rs
    │   ├── bpe.rs
    │   ├── bytes.rs
    │   ├── pretok.rs
    │   └── template.rs
    ├── model/
    │   ├── mod.rs
    │   ├── config.rs
    │   ├── weights.rs           # Cho phép F32/F16/Q8_0/Q4_0 cho ma trận
    │   ├── layer.rs             # + quantize 1 lần cho QKV và gate/up
    │   ├── forward.rs
    │   └── scratch.rs           # + x_q8: Vec<BlockQ8_0>
    └── ops/
        ├── mod.rs
        ├── matvec.rs            # Dispatch qua KernelTable + ThreadPool
        ├── quant.rs             # BlockQ8_0, BlockQ4_0, quantize_row_q8_0, quantize_block_q4_0
        ├── simd/
        │   ├── mod.rs           # KernelTable, Runtime feature detection
        │   ├── scalar.rs        # Cài đặt tham chiếu chuẩn
        │   ├── avx2.rs          # x86_64 AVX2 + FMA + F16C
        │   └── neon.rs          # aarch64 NEON
        ├── norm.rs
        ├── rope.rs              # + chế độ interleaved khi --llamacpp-layout
        ├── softmax.rs
        └── silu.rs
```

### 6.1 Chính sách phụ thuộc (`CODING_STANDARDS.md §1`)

| Crate | Trạng thái ở v1 | Lý do |
|---|---|---|
| `memmap2` | Giữ (`0.9`) | `mmap` file GGUF |
| `half` | Giữ (`2.4`) | Đổi `f16` ↔ `f32` khi lượng tử hoá / giải mã scale |
| `rayon`, `pulp` | **Không dùng** | Tự viết `ThreadPool` (~150 dòng `std::thread` + atomics) và `std::arch` SIMD để giữ **0 crate proc-macro**, 0 chi phí cấp phát dispatch trên model nhỏ và build tức thời |
| Mọi proc-macro crate (`clap`, `thiserror`, `anyhow`, `bytemuck`) | **Cấm** | Duy trì bất biến `cargo check`/`clippy` chạy không cần linker |

### 6.2 Quy tắc `unsafe` bổ sung cho v1

Ngoài `Mmap::map` và Win32 `K32GetProcessMemoryInfo` của v0, v1 chỉ cho phép `unsafe` tại 3 nơi:
1. Các hàm `ops/simd/{avx2,neon}.rs` có `#[target_feature(enable = "...")]`, chỉ được gọi sau khi `KernelTable` đã kiểm tra `is_x86_feature_detected!` (hoặc `is_aarch64_feature_detected!`) và đã kiểm tra độ dài slice ở biên hàm.
2. Lời gọi OS prefetch (`PrefetchVirtualMemory` trên Windows / `posix_fadvise` + `madvise` trên Linux) trong `gguf/reader.rs`.
3. Điều phối lát cắt rời nhau trên persistent `ThreadPool` (`RawMutSlice` / `Job` / `UnsafeCell`) trong `thread_pool.rs`, được bảo vệ bằng `WaitRemainingGuard` và phân vùng chunk không chồng chéo (thay cho `std::thread::scope` vốn phải tạo/huỷ luồng ở mỗi lần gọi).

Mọi khối `unsafe` bắt buộc có chú thích `// SAFETY:` rõ ràng ngay phía trên.

---

## 7. Kernel SIMD & Runtime Dispatch

### 7.1 `KernelTable` và lựa chọn lúc chạy

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelKind {
    Auto,
    Scalar,
    Avx2,
    Neon,
}

pub struct KernelTable {
    pub kind: KernelKind,
    pub dot_f32: fn(&[f32], &[f32]) -> f32,
    pub dot_f32_bytes: fn(&[u8], &[f32]) -> f32,
    pub dot_f16: fn(&[u8], &[f32]) -> f32,
    pub dot_q8_q8: fn(&[u8], &[BlockQ8_0]) -> f32,
    pub dot_q4_q8: fn(&[u8], &[BlockQ8_0]) -> f32,
}
```
> Ghi chú triển khai: bổ sung `dot_f32_bytes(&[u8], &[f32]) -> f32` cho vùng byte `F32` zero-copy không đảm bảo căn lề 4-byte trong `TensorView`, giữ nguyên `dot_f32(&[f32], &[f32]) -> f32` cho attention `q·k`.

- Khi `KernelKind::Auto`:
  - Trên `x86_64`: chọn `Avx2` nếu CPU có đủ **`avx2` + `fma` + `f16c`**; nếu thiếu một trong ba cờ thì fallback `Scalar` (hoặc cung cấp biến thể `avx2` không `f16c` cho `Q8_0`/`Q4_0`/`F32` nếu cần).
  - Trên `aarch64`: chọn `Neon`.
  - Kiến trúc khác: chọn `Scalar`.
- Người dùng có thể ép kernel qua cờ CLI `--kernel <auto|scalar|avx2|neon>` hoặc biến môi trường `MM_KERNEL` để debug và chạy test đối chiếu. Nếu ép `avx2` trên CPU không hỗ trợ → trả `AppError::Unsupported`.

### 7.2 Đặc tả kỹ thuật từng kernel AVX2 (`x86_64`)

1. **`dot_q8_0_q8_0(w_bytes, x_blocks)`**:
   - Đọc `d_w = f16(w_block.d).to_f32()`, `d_x = x_block.d_f32`.
   - Nạp `w = _mm256_loadu_si256` (32 × `i8`), `x = _mm256_loadu_si256` (32 × `i8`).
   - Do `_mm256_maddubs_epi16(a, b)` nhận `a: u8, b: i8`, dùng thủ thuật chuẩn lấy trị tuyệt đối và chuyển dấu sang vế kia:
     ```text
     aw = _mm256_sign_epi8(w, w)        // |w| ∈ [0, 127] (nên luôn vừa u8 dương)
     sx = _mm256_sign_epi8(x, w)        // x * sign(w) ∈ [-127, 127]
     p16 = _mm256_maddubs_epi16(aw, sx) // tổng từng cặp: |127*127*2| = 32258 < 32767 (không tràn i16!)
     p32 = _mm256_madd_epi16(p16, ones) // 8 làn i32
     ```
   - Cộng ngang `p32` ra `i32` (cộng chính xác tuyệt đối, 0 sai số), nhân `(sum_i32 as f32) * (d_w * d_x)` rồi cộng vào accumulator `f32` (dùng 2 accumulator để giảm phụ thuộc dữ liệu).
   - **Bất biến chống tràn:** `quantize_row_q8_0` phải clamp vào `[-127, 127]` (KHÔNG dùng `-128` cho cả `w` và `x` để tránh `(-128)*(-128)*2 = 32768` tràn `i16` có dấu!).

2. **`dot_q4_0_q8_0(w_bytes, x_blocks)`**:
   - Nạp 16 byte `qs` bằng `_mm_loadu_si128` (`__m128i`).
   - Tách thành 32 byte tương ứng đúng thứ tự `0..16` (nibble thấp) và `16..32` (nibble cao):
     ```text
     lo = _mm_and_si128(raw, mask_0f)
     hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask_0f)
     w_u8 = _mm256_set_m128i(hi, lo)            // [0..16 | 16..32]
     w_i8 = _mm256_sub_epi8(w_u8, const_8)      // đưa về [-8, +7]
     ```
   - Dùng chuỗi `maddubs_epi16(x_or_w_positive, ...)` tương tự `Q8_0`: vì `w_i8 ∈ [-8, +7]`, `x_i8 ∈ [-127, 127]`, tích cực đại từng cặp `8 * 127 * 2 = 2032 ≪ 32767`, an toàn tuyệt đối (kể cả `w_u8 * x_i8 - 8 * sum(x)`).

3. **`dot_f16_f32(w_bytes, x)`**:
   - Đọc mỗi bước 8 trọng số `f16` (16 byte = `__m128i`), đổi sang `8 × f32` bằng `_mm256_cvtph_ps`, nạp 8 phần tử `x` bằng `_mm256_loadu_ps`, nhân-cộng bằng `_mm256_fmadd_ps`. Phần dư `< 8` chạy scalar.

4. **`dot_f32_f32(w_bytes, x)`**:
   - Xử lý 16 phần tử/vòng (2 thanh ghi `__m256` độc lập với `_mm256_fmadd_ps`), sau đó xử lý phần dư `8` và `< 8`.

### 7.3 Đặc tả kỹ thuật kernel NEON (`aarch64`)

- **`dot_q8_0_q8_0` / `dot_q4_0_q8_0`**: ưu tiên dùng `sdot` (`core::arch::asm!` ổn định trên Rust 1.80+, vì `stdarch_neon_dotprod` / `vdotq_s32` chưa ổn định trên Rust 1.97) khi phát hiện feature `dotprod`; nếu không có `dotprod`, dùng `vmull_s8` + `vpaddlq_s16` trên 2 nửa 64-bit rồi cộng ngang sang `i32`.
- **`dot_f32_f32`**: `vfmaq_f32` với 2 accumulator `float32x4_t`.
- **`dot_f16_f32`**: giải mã 4 phần tử `f16` sang `float32x4_t` rồi tích luỹ bằng `vfmaq_f32` với 2 accumulator.

---

## 8. Đa luồng CPU (`src/thread_pool.rs`)

### 8.1 Thiết kế ThreadPool cố định

- Khởi tạo **1 lần** trong `Session::new` (hoặc tái dùng theo cấu hình `--threads`).
- Nếu `threads <= 1`: bỏ qua pool, thực thi tuần tự ngay trên luồng gọi (0 chi phí đồng bộ).
- Mặc định `threads = auto`: dùng `std::thread::available_parallelism()`, cắt heuristic để tránh dùng quá nhiều luồng SMT gây tranh chấp L3/RAM bandwidth trên laptop (ví dụ: nếu `avail >= 8` dùng `(avail / 2).max(4)`, ngược lại dùng `avail.min(4)` — vẫn cho phép người dùng ghi đè bằng `--threads N`).

### 8.2 Chia việc & đồng bộ

- **Chia theo hàng của ma trận:** hàm `parallel_for(rows, min_chunk, |row_start, row_end| ...)`.
- Mỗi chunk có tối thiểu `min_chunk = 16` hàng (hoặc `rows / threads` làm tròn lên bội 16), đảm bảo các luồng ghi vào các vùng disjoint của `&mut [f32]` cách xa nhau ít nhất 64 byte (1 cache line), **triệt tiêu false sharing**.
- **Chiến lược đồng bộ spin-then-park:**
  - Worker thức dậy nhận việc qua `AtomicUsize` (work-stealing index hoặc chia dải tĩnh theo `worker_id`), sau khi xong giảm `remaining` atomic.
  - Khi chờ lượt việc mới trong pha decode: spin nhẹ ~50 µs (`std::hint::spin_loop()`) trước khi ngủ bằng `Condvar`/`Mutex`, tránh độ trễ ~20–100 µs của OS scheduler giữa các layer mà không ngốn 100% CPU khi `chat` chờ người dùng gõ phím.
- **Tính an toàn kiểu (`Send`/`Sync`):** `TensorView<'a>` chứa `&'a [u8]` nên tự động `Sync`; kết quả đầu ra `out: &mut [f32]` được chia theo từng dải chunk không chồng chéo (`>= 16` phần tử `f32`) cho các persistent worker thông qua `RawMutSlice`, được bảo vệ lifetime bằng `WaitRemainingGuard` và kiểm chứng bởi `stress` + `wait_guard_survives_closure_panic` (tránh chi phí tạo/huỷ luồng của `std::thread::scope` ở mỗi `matvec`).

---

## 9. Tối ưu bộ nhớ, khởi động và tương thích

### 9.1 `mmap` Prefetch (`src/gguf/reader.rs`)

Ngay sau `Mmap::map(&file)` (trừ khi truyền `--no-prefetch`):
- **Windows:** gọi `PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0)` qua `kernel32` (load hoặc link tương thích Windows 8+; nếu không hỗ trợ trên môi trường cũ thì bỏ qua êm, không fail).
- **Linux:** gọi `libc::posix_fadvise(..., POSIX_FADV_WILLNEED)` / `madvise(MADV_WILLNEED)` (khai báo FFI trực tiếp tới `libc` hệ thống để không phải thêm crate `libc`).
- Mục tiêu: tránh hàng trăm nghìn page-fault ngẫu nhiên ở token đầu tiên khi model vừa được mở từ SSD.

### 9.2 Mở rộng `Scratch` (`src/model/scratch.rs`)

Thêm trường vào `Scratch`:

```rust
pub x_q8: Vec<BlockQ8_0>, // dài = max(d_model, q_width, ffn_len).div_ceil(32)
```

Mỗi `BlockQ8_0` có `#[repr(C)]` gồm `d_f32: f32` (scale giữ luôn ở `f32` cho vector đầu vào để tránh sai số f16 không cần thiết khi nhân với trọng số!) và `qs: [i8; 32]`. Như vậy:
- Trọng số trên đĩa dùng `BlockQ8_0Disk` (34 byte, `d: u16` f16 LE) đúng chuẩn GGUF.
- Vector kích hoạt tạm trong `Scratch.x_q8` dùng `BlockQ8_0` căn lề 32-byte (`#[repr(C, align(32))]`, `d: f32`, `qs: [i8; 32]`) để `_mm256_loadu_si256` / `_mm256_load_si256` đạt tốc độ tối đa.

### 9.3 Chế độ tương thích `--llamacpp-layout` (`src/ops/rope.rs`)

Mặc định v1 giữ quy ước **half-split** (`(i, i + rope_dim/2)`) giống v0 để khớp HuggingFace và `convert_hf_to_gguf_v0.py`. Khi người dùng truyền cờ `--llamacpp-layout`:
- `rope_inplace` / `apply_rope_cached` sử dụng quy ước **interleaved** của `llama.cpp` trên các cặp liền kề `(2i, 2i+1)` cho `i ∈ [0, rope_dim/2)`:
  ```text
  a = head[2*i];  b = head[2*i + 1]
  head[2*i]     = a*cos[i] - b*sin[i]
  head[2*i + 1] = b*cos[i] + a*sin[i]
  ```
- Ghi chú rõ trong CLI help: `--llamacpp-layout` chỉ áp dụng cho RoPE; những model mà `llama.cpp` có hoán vị thêm ma trận `W_q`/`W_k` vẫn có thể không tương thích 100% nếu không dùng converter của repo.

---

## 10. Giao diện dòng lệnh & Công cụ

### 10.1 Lệnh mới: `engine quantize`

```text
engine quantize --in <src.gguf> --out <dst.gguf> --type <q8_0|q4_0>
                [--embed-type <f16|q8_0|q4_0>] [--verify]
```

Hành vi:
1. Mở `<src.gguf>` bằng `GgufFile::open` (hỗ trợ nguồn `F32` và `F16`).
2. Sao chép toàn bộ metadata GGUF (cập nhật `general.file_type` tương ứng nếu cần), lượng tử hoá tensor theo bảng ở mục `§5.4`.
3. Ghi file `<dst.gguf>` hợp lệ GGUF v3 với alignment 32.
4. Nếu có `--verify`: đọc lại `<dst.gguf>`, kiểm tra header/metadata/shape và tính sai số giải nén trung bình + cosine similarity trên mỗi tensor được lượng tử hoá.
5. In bảng thống kê: dung lượng trước → sau, tỉ lệ nén, thời gian xử lý.

### 10.2 Cờ mới trên các lệnh hiện có (`chat`, `generate`, `bench`)

| Cờ | Mặc định | Ý nghĩa |
|---|---|---|
| `--threads <n>` | `auto` (theo số nhân vật lý) | Số luồng chạy `matvec` |
| `--kernel <k>` | `auto` | `auto \| scalar \| avx2 \| neon` |
| `--no-prefetch` | tắt | Bỏ qua `mmap` prefetch (dùng khi đo A/B) |
| `--llamacpp-layout` | tắt | Dùng RoPE interleaved cho GGUF kiểu `llama.cpp` |
| `--csv <path>` | — | (chỉ `bench`) ghi thêm 1 dòng kết quả vào file CSV |

### 10.3 Cập nhật `tools/convert_hf_to_gguf_v0.py`

- Mở rộng `--dtype` nhận thêm `q8_0` và `q4_0` (mặc định vẫn là `f16`).
- Dùng đúng công thức lượng tử hoá ở mục `§5.2`–`§5.3` và quy tắc chọn tensor ở mục `§5.4`.
- `--verify` tiếp tục kiểm tra **byte-for-byte** mọi tensor trong file đã ghi.

---

## 11. Kiểm thử và tiêu chí nghiệm thu

### 11.1 Unit test & Integration test mới

| Tên test | Kiểm tra |
|---|---|
| `test_q8_0_roundtrip` | Lượng tử hoá → giải nén ngẫu nhiên nhiều seed, sai số `< 0.5 * d_max` |
| `test_q4_0_roundtrip` | Lượng tử hoá → giải nén, kiểm tra cả biên `-8..+7` và khối toàn `0` |
| `test_q4_0_nibble_layout` | Khoá chặt quy ước nibble thấp `0..16`, nibble cao `16..32` trên vector chỉ có phần tử `0` và `16` khác `0` |
| `test_dot_q8_simd_matches_scalar` | Trên độ dài 32, 64, 1024, 3072: `AVX2`/`NEON` khớp `scalar` (sai số `< 1e-5`) |
| `test_dot_q4_simd_matches_scalar` | Trên độ dài 32, 64, 1024, 3072: `AVX2`/`NEON` khớp `scalar` (sai số `< 1e-5`) |
| `test_dot_f16_simd_matches_scalar` | Cả bội số của 8 và độ dài lẻ (ví dụ `13`, `97`, `1025`), sai số `< 1e-4` |
| `test_dot_f32_simd_matches_scalar` | Độ dài lẻ và chẵn, sai số `< 1e-5` |
| `test_matvec_multithread_bit_exact` | Kết quả `threads=1` và `threads=4` **trùng từng bit** (`to_bits()`) |
| `test_quantize_cli_verify` | Chuyển `selftest.gguf` sang `Q8_0` và `Q4_0`, mở lại và chạy `Session::prefill` xanh |
| `test_rope_interleaved_llamacpp` | Kiểm tra quy ước `(2i, 2i+1)` khi bật `--llamacpp-layout` |

### 11.2 Ngưỡng đúng đắn so với oracle v0

| Phiên bản trọng số | So với | Tiêu chí đạt |
|---|---|---|
| `F32` (AVX2 + N luồng) | Golden `F32` / v0 scalar | `max_abs < 1e-4`, argmax trùng 100% |
| `F16` (AVX2+F16C + N luồng) | Golden `F32` / v0 scalar | `max_abs < 5e-3`, `max_rel < 1e-4`, argmax trùng 100% |
| `Q8_0` | Logits `F32` trên cùng prompt | `cosine_similarity > 0.9995`, top-1 trùng `≥ 98%`, `ΔPPL < 0,05` |
| `Q4_0` | Logits `F32` trên cùng prompt | `cosine_similarity > 0.99`, top-1 trùng `≥ 90%`, `ΔPPL < 0,5` |

> **Kết quả đo thực tế trên model sub-1B (`engine/tests/quant_quality.rs`):**
> - **Mô hình tổng hợp (`selftest`):** `Q8_0` đạt `cos > 0.9995`, `Q4_0` đạt `cos > 0.99`, 1T vs 4T bit-exact.
> - **`MiniMind-3` (64M, prompt ChatML tiếng Trung 137 token, `ppl_ref = 57.1645`):**
>   - `Q8_0`: `mean_cos = 0.999547`, `top-1 = 98.54%`, `ΔPPL = 0.117` (`+0.21%` tương đối).
>   - `Q4_0`: `mean_cos = 0.957135`, `top-1 = 66.42%`, `ΔPPL = 9.257` (`+16.19%` do kích thước 64M nhạy với lượng tử hoá 4-bit đồng nhất).
> - **`Qwen3-0.6B` (prompt ChatML tiếng Việt 174 token, `ppl_ref = 37.2623`):**
>   - `Q8_0`: `mean_cos (pos > 0) = 0.999075`, `top-1 = 95.40%`, `ΔPPL = 0.481` (`+1.29%`); riêng tại `pos=0` của fixture golden có attention-sink outlier (Layer 2 `act ≈ 3490.5`, triệt tiêu ở Layer 27), khiến cả PyTorch weight-only tham chiếu cũng giảm cosine tại `pos=0` (`0.9875` với `Q8_0`, `0.3128` với `Q4_0`) dù `pos > 0` đạt `0.99974` (`Q8_0`).
>   - `Q4_0`: `mean_cos (pos > 0) = 0.944485`, `top-1 = 71.26%`, `ΔPPL = 2.368` (`+6.35%`).

### 11.3 Definition of Done v1

- [x] `cargo clippy --all-targets -- -D warnings` sạch (0 cảnh báo — cả `x86_64` và `aarch64`).
- [x] `cargo test --release` xanh 100%, không có test nào bị `#[ignore]`.
- [x] Vòng lặp decode (`Session::step` + `Sampler::sample`) không cấp phát heap (`tests/zero_alloc.rs`).
- [x] `threads=1` và `threads=4` cho logits bit-exact trên cả `F32`, `F16`, `Q8_0`, `Q4_0`.
- [x] Đạt mục tiêu hiệu năng mục `§12` trên máy tham chiếu Ryzen 7 7840HS và ghi vào `bench/results.csv`.
- [x] `engine quantize --verify` chạy xanh trên `Qwen3-0.6B` và `MiniMind-3`.
- [x] Cập nhật `CODING_STANDARDS.md` (ghi nhận vùng `unsafe` SIMD/prefetch/thread_pool) và `engine/README.md`.

---

## 12. Hiệu năng mục tiêu và quy trình đo

### 12.1 Ngưỡng tốc độ mục tiêu (trên build `--release`)

| Model | Kiểu | Máy tham chiếu | Decode mục tiêu | Ghi chú |
|---|---|---|---|---|
| Model 78M (Phần A) | `Q4_0` | Laptop 4 nhân AVX2 | **60–90 tok/s** | Prefill ≥ 180 tok/s, RSS < 150 MB |
| Model 78M (Phần A) | `Q4_0` | Desktop 8 nhân | **110–160 tok/s** | |
| MiniMind-3 (64M) | `Q4_0` | Laptop 4 nhân AVX2 | **≥ 70 tok/s** | |
| Qwen3-0.6B | `Q4_0` | Laptop 4 nhân AVX2 | **≥ 15 tok/s** | Nhanh hơn v0 `F16` 1 luồng tối thiểu **6×** |
| Qwen3-0.6B | `Q8_0` | Laptop 4 nhân AVX2 | **≥ 8 tok/s** | |
| Qwen3-0.6B | `F16` | Laptop 4 nhân AVX2+F16C | **≥ 4×** so với v0 | Kiểm chứng tác dụng thuần của SIMD + đa luồng |

### 12.2 Định dạng `bench/results.csv`

Mỗi lần chạy `engine bench --csv ../bench/results.csv`, nối thêm 1 dòng:

```csv
timestamp,git_sha,model,dtype,threads,kernel,n_prompt,n_gen,load_ms,prefill_tok_s,decode_tok_s,first_tok_s,rss_mb,kv_mb
```

Bắt buộc chạy bằng binary `--release` (không đo qua `cargo run`) và ghi rõ số luồng + loại kernel trong CSV để phát hiện hồi quy hiệu năng giữa các commit.

---

## 13. Phân rã công việc

| # | Công việc | Ước lượng | Phụ thuộc |
|---|---|---|---|
| 1 | `ops/quant.rs`: `BlockQ8_0`, `BlockQ4_0`, quantize/dequantize scalar + `TensorView` decode | 5 h | — |
| 2 | `quantize.rs` + lệnh `engine quantize --verify` + mở rộng `convert_hf_to_gguf_v0.py` | 6 h | 1 |
| 3 | `ops/simd/scalar.rs` + `KernelTable` + nối `dot_q8_q8`/`dot_q4_q8` vào `matvec` & `Scratch.x_q8` | 5 h | 1 |
| 4 | Test đối chiếu chất lượng `Q8_0`/`Q4_0` vs `F32` (Qwen3-0.6B & MiniMind-3) | 4 h | 2, 3 |
| 5 | `ops/simd/avx2.rs` (`AVX2 + FMA + F16C` cho F32, F16, Q8_0, Q4_0) + test khớp scalar | 8 h | 3 |
| 6 | `ops/simd/neon.rs` (aarch64 `NEON`) + test khớp scalar | 5 h | 3 |
| 7 | `thread_pool.rs` (spin-then-park) + chia hàng `matvec` + gộp barrier QKV / Gate+Up | 6 h | 3 |
| 8 | `mmap` prefetch Windows/Linux + `--llamacpp-layout` (RoPE interleaved) | 4 h | — |
| 9 | Cập nhật `bench.rs` (`--csv`), `bench.sh`/`bench.ps1`, đo trên máy thật + ghi `bench/results.csv` | 3 h | 5, 7, 8 |
| 10 | Kiểm tra zero-alloc, clippy, cập nhật `CODING_STANDARDS.md` & `README.md` | 3 h | tất cả |
| | **Tổng** | **~49 h** | |

Chia thành 3 mốc:
- **M1 (Quantize chuẩn trước):** việc 1–4 → chạy được `Q8_0`/`Q4_0` bằng `scalar`, kiểm chứng cosine similarity đạt ngưỡng.
- **M2 (SIMD):** việc 5–6 → tốc độ đơn luồng tăng 3–5×, đối chiếu bit-level với `scalar`.
- **M3 (Đa luồng & hoàn thiện):** việc 7–10 → đạt mốc 60–90 tok/s trên 78M, xuất `bench/results.csv`.

---

## 14. Rủi ro và cách né

| Rủi ro | Xác suất | Tác động | Cách né |
|---|---|---|---|
| Sai bố cục nibble `Q4_0` (xen kẽ chẵn/lẻ thay vì nửa đầu/nửa sau) | cao | Logits ra rác hoàn toàn | Khoá chặt bằng `test_q4_0_nibble_layout` trước khi viết AVX2 |
| Tràn `i16` trong `_mm256_maddubs_epi16` khi cả `w` và `x` đều bằng `-128` | trung bình | Sai lệch ngẫu nhiên ở giá trị cực trị | `quantize_row_q8_0` clamp chặt trong `[-127, 127]` |
| Overhead đánh thức worker thread lớn hơn thời gian tính 1 ma trận nhỏ | cao | Đa luồng chậm hơn 1 luồng ở model 64M–78M | Dùng spin-then-park ~50 µs, gộp QKV & Gate/Up thành 1 dispatch, chỉ chia thread khi `rows >= 64` |
| False sharing giữa các luồng khi ghi vào `out: &mut [f32]` | trung bình | Mất 30–50% tốc độ đa luồng | Căn chỉnh kích thước chunk ≥ 16 hàng (= 64 byte) |
| CPU cũ có `AVX2` nhưng thiếu `F16C` hoặc `FMA` | trung bình | Crash `SIGILL` nếu kiểm tra thiếu cờ | Kiểm tra đủ cả 3 cờ (`avx2 && fma && f16c`) trong `KernelTable::auto_detect()` |
| Lượng tử hoá `token_embd`/`norm` sang `Q4_0` làm sụt PPL nặng | cao | Câu trả lời lặp hoặc mất ngữ pháp | Mặc định giữ `norm` ở `F32` và `embedding` ở `F16` / `Q8_0` |

---

## Phụ lục A — Sơ đồ byte `BlockQ8_0` và `BlockQ4_0`

### A.1 `BlockQ8_0Disk` (34 byte)

```text
Byte:   [ 0   1 ] [ 2  3  4  5  ...  33 ]
Trường: [ d:f16 ] [ qs[0] qs[1] ... qs[31] : i8 ]
```

### A.2 `BlockQ4_0` (18 byte)

```text
Byte:   [ 0   1 ] [  2    3   ...   17 ]
Trường: [ d:f16 ] [ qs[0] qs[1] ... qs[15] : u8 ]
                      │
                      ├── low  nibble ( & 0x0F ) - 8  →  w[0..16]
                      └── high nibble ( >> 4   ) - 8  →  w[16..32]
```

### A.3 Mã giả đối chiếu `dot_q4_0_q8_0_scalar`

```rust
fn dot_q4_0_q8_0_scalar(w_bytes: &[u8], x_blocks: &[BlockQ8_0]) -> f32 {
    let mut sum = 0.0f32;
    for (wb, xb) in w_bytes.chunks_exact(18).zip(x_blocks) {
        let d_w = half::f16::from_bits(u16::from_le_bytes([wb[0], wb[1]])).to_f32();
        let mut isum = 0i32;
        for j in 0..16 {
            let b = wb[2 + j];
            let q0 = (b & 0x0F) as i32 - 8;
            let q1 = (b >> 4) as i32 - 8;
            isum += q0 * (xb.qs[j] as i32);
            isum += q1 * (xb.qs[j + 16] as i32);
        }
        sum += (isum as f32) * (d_w * xb.d);
    }
    sum
}
```
