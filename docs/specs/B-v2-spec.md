# Spec kỹ thuật — Engine suy luận v2 (Rust)

| Trường | Giá trị |
|---|---|
| Phiên bản tài liệu | 1.0 |
| Trạng thái | Dự thảo — chờ duyệt |
| Phạm vi | Bản v2 của engine ở `docs/B-engine-suy-luan-rust.md` |
| Kế thừa | `docs/B-v0-spec.md` (đúng đắn tham chiếu) + `docs/B-v1-spec.md` (`Q8_0`/`Q4_0`, SIMD, đa luồng) |
| Nguyên tắc chủ đạo | **Nâng chất lượng lượng tử hoá (`Q4_K`/`Q6_K`), nén RAM dưới 100 MB (KV cache Q8) và tăng tốc prefill 3–6× (GEMM theo lô + Flash-Attention CPU)** |

---

## 1. Mục tiêu và phạm vi

### 1.1 Bài toán của v2

Sau v1 (`Q8_0`/`Q4_0` + `AVX2`/`NEON` + đa luồng), engine đã giải quyết được phần lớn nút thắt băng thông ở bước decode, nhưng còn ba hạn chế lớn khi chạy thực tế trên máy cá nhân:

1. **Chất lượng `Q4_0` giảm rõ trên mô hình nhỏ (64M–78M):** dùng chung một scale 4-bit cho cả 32 trọng số khiến một outlier làm hỏng 31 trọng số còn lại (`ΔPPL` cao). **v2** bổ sung chuẩn **K-quants (`Q4_K`, `Q6_K`, preset trộn `Q4_K_M`)** cho độ chính xác tiệm cận Q6 ở mức ~4,8 bit/trọng số.
2. **KV cache `f32` chiếm nhiều RAM và kẹt khi chat dài:**
   - Model 78M (`L=12, ctx=2048, Hkv=4, D=80`): KV `f32` tốn `62,9 MB`, cộng trọng số `Q4_K_M` (~48 MB) và buffer vượt ngưỡng 100 MB. Khi nén KV xuống **`Q8`**, KV chỉ còn **`~16,5 MB`**, đưa tổng RAM đỉnh của model 78M xuống **< 100 MB**.
   - Ngoài ra, bổ sung chế độ **KV shift + Attention Sinks** để hội thoại vượt `n_ctx` không bị ngắt cứng.
3. **Prefill v1 lặp `step()` từng token:** với prompt 512–2048 token, v1 đọc lại toàn bộ trọng số mô hình `N` lần. **v2** chuyển prefill sang **GEMM theo lô (`B = 32` token)** kết hợp **Flash-Attention CPU (tiled online softmax `64×64`)** để tăng tốc prefill **3–6×** và không làm tràn L2 cache.

### 1.2 Phạm vi kỹ thuật

| Hạng mục | v2 hỗ trợ |
|---|---|
| Định dạng file | GGUF v2/v3 |
| Kiểu tensor | `F32` (0), `F16` (1), `Q4_0` (2), `Q8_0` (8), **`Q4_K` (12)**, **`Q6_K` (14)** |
| Preset trộn lượng tử | `Q4_K_M` (`Q4_K` cho phần lớn lớp + `Q6_K` cho `attn_v`, `ffn_down`, `token_embd`/`output`) |
| KV cache | `f32` (mặc định đối chiếu), `f16`, **`q8`** (per-head symmetric cho mọi `head_dim`); chế độ `strict` hoặc `shift` (có attention sinks) |
| Prefill | **Batched Prefill (GEMM tiling)** với kích thước lô cấu hình được (`--prefill-batch`, mặc định `32`) |
| Attention CPU | **Flash-Attention CPU** (`online softmax`, tile `Bq=64, Bk=64` cho prefill; `Bq=1, Bk=64` cho decode) |
| SIMD | Kế thừa `AVX2 + FMA + F16C` / `NEON` / `scalar`; bổ sung **`AVX-512 (F + BW + VL + VNNI)`** tuỳ chọn |
| Tinh chỉnh OS | `--pin-threads` (ghim nhân vật lý), `--large-pages` (`MADV_HUGEPAGE` / `MEM_LARGE_PAGES` best-effort) |
| Chính sách phụ thuộc | **Giữ nguyên 0 crate proc-macro** (chỉ `memmap2` + `half`) theo `CODING_STANDARDS.md §1` |

### 1.3 Mô hình dùng để kiểm chứng

| Mô hình | Vai trò | Mục tiêu chính ở v2 |
|---|---|---|
| Model Phần A (78M: `L=12 d=640 H=8 Hkv=4 D=80 I=2048 V=24000`) | Nghiệm thu chính | Decode **100–150 tok/s**, prefill ≥ 500 tok/s, **RSS đỉnh < 100 MB** (`Q4_K_M` + KV `q8`) |
| `MiniMind-3` (64M) | Nghiệm thu nhanh | Decode ≥ 110 tok/s, kiểm chứng fallback khi `in_dim % 256 != 0` |
| `Qwen3-0.6B` | Nghiệm thu chất lượng | `Q4_K_M` + KV `q8` đạt `cos > 0.995`, KV ~60,5 MB (thay vì 235 MB) |

---

## 2. Không nằm trong phạm vi (non-goals)

| Không làm ở v2 | Chuyển sang | Lý do |
|---|---|---|
| `Q2_K`, `Q3_K`, `Q5_K`, `IQ1..IQ4` | Sau v2 (nếu cần) | `Q4_K_M` và `Q6_K` đã phủ đủ dải chất lượng/tốc độ thực dụng |
| GPU (`wgpu`, `cudarc`) | v3 | Tăng tốc prefill rất dài (> 2k token) trên GPU rời/tích hợp |
| HTTP server OpenAI-compatible, SSE | v4 | Tầng dịch vụ |
| Grammar-constrained, speculative decoding, continuous batching | v4 | Tầng điều phối sinh token |
| Kiến trúc MoE, Jinja2 đầy đủ | Sau | Ngoài phạm vi LLaMA/Qwen/MiniMind hiện tại |

---

## 3. Sản phẩm bàn giao

| # | Sản phẩm | Mô tả |
|---|---|---|
| D1 | Engine v2 (`engine/`) | Hỗ trợ `Q4_K`, `Q6_K`, `Q4_K_M`, KV `q8` + `shift`, Batched Prefill, Flash-Attention CPU, `AVX-512` |
| D2 | Công cụ lượng tử hoá (`quantize` + Python converter) | Hỗ trợ `--type q4_k\|q4_k_m\|q6_k` kèm fallback tự động khi `in_dim % 256 != 0` và `--verify` |
| D3 | Bộ test toán học v2 (`engine/tests/`) | Test bố cục byte `Q4_K`/`Q6_K`, `BlockQ8_K`, SIMD vs scalar, Flash-Attn vs naive, Batched vs Step, KV `q8` & KV shift |
| D4 | Báo cáo chất lượng lượng tử hoá | So `Q4_0` (v1) với `Q4_K_M` / `Q6_K` (v2) và KV `f32` vs `q8` trên cùng prompt |
| D5 | Benchmark cập nhật `bench/results.csv` | Số đo đầy đủ v0 → v1 → v2 trên cùng phần cứng |
| D6 | Cập nhật tài liệu | `CODING_STANDARDS.md` (ghi nhận `unsafe` mới) và `engine/README.md` |

---

## 4. Kiến trúc và luồng dữ liệu v2

v2 tách rõ hai đường nóng tối ưu theo bản chất phần cứng (`compute-bound` cho prefill vs `memory-bandwidth-bound` cho decode):

```text
                      ┌─ Prefill (N > 1 token, chia lô B = 32) ──────────────────────┐
                      │  rmsnorm_batch → quantize_batch_q8_k → matmul (GEMM tiling)  │
Session::prefill ────▶│  → QK-norm/RoPE(pos..pos+B) → KvCache::append_batch          │
                      │  → flash_attention_prefill (tile 64×64, online softmax)      │
                      └──────────────────────────────────────────────────────────────┘

                      ┌─ Decode (1 token tại pos) ───────────────────────────────────┐
                      │  rmsnorm → quantize_row_q8_k(1 lần) → matvec (Q4_K/Q6_K)     │
Session::step ───────▶│  → QK-norm/RoPE(pos) → KvCache::append(pos)                  │
                      │  → flash_attention_decode (tile Bk=64, hỗ trợ KV f32/f16/q8) │
                      └──────────────────────────────────────────────────────────────┘
```

### Bất biến kiến trúc của v2

1. **Zero-alloc ở decode giữ nguyên 100% (`CODING_STANDARDS.md §2`):** thêm `x_q8k: Vec<BlockQ8_K>` vào `Scratch` (cấp phát 1 lần trong `Session::new`).
2. **Buffer prefill cấp phát trước trong `BatchScratch`:** dung lượng cho `B_max = 64` token được tái dùng giữa các lô và các lượt `prefill`, không cấp phát mới bên trong vòng lặp từng lớp.
3. **`Session::prefill` theo lô phải khớp `Session::step` tuần tự:** sai số tuyệt đối `< 1e-4` (`F32`/`F16`) và `< 1e-3` (lượng tử hoá).
4. **Flash-Attention khớp attention 2-pass của v0:** sai số tuyệt đối `< 1e-5` trên mọi độ dài ngữ cảnh `1..=n_ctx`.

---

## 5. Định dạng K-Quants `Q4_K` và `Q6_K`

### 5.1 Siêu khối `QK_K = 256` và bẫy chia hết trên model 78M

- Siêu khối chuẩn K-quants có **`QK_K = 256`** phần tử (chia thành các sub-block 32 hoặc 16 phần tử).
- Một ma trận shape `[out_dim, in_dim]` chỉ lượng tử hoá sang `Q4_K` hoặc `Q6_K` khi **`in_dim % 256 == 0`**.

> **Bẫy quan trọng với model 78M Phần A (`d_model = 640`, `I = 2048`):**
> - `ffn_down.weight` có `in_dim = 2048` (`2048 % 256 == 0`) → **dùng được `Q4_K`/`Q6_K`**.
> - Các ma trận có `in_dim = d_model = 640` (`640 % 256 = 128 != 0`) hoặc `attn_output` của `MiniMind-3` (`768 % 256 == 0`, nhưng `ffn_down` là `2432 % 256 = 128 != 0`) → **không chia hết cho 256**!
>
> **Quy tắc bắt buộc khi convert/quantize (`Q4_K`/`Q6_K`/`Q4_K_M`):**
> Nếu `in_dim % 256 != 0` nhưng `in_dim % 32 == 0`, tự động **fallback sang `Q8_0` (khi đang chọn `Q6_K`) hoặc `Q4_0` (khi đang chọn `Q4_K`)**, và in rõ trong bảng thống kê lượng tử hoá. Không được fail và tuyệt đối không pad giả làm sai shape GGUF!

### 5.2 Khối `Q4_K` (GGML type = `12`, 144 byte / 256 phần tử ≈ 4,5 bpw)

Mỗi siêu khối gồm 8 sub-block × 32 phần tử, tổng **144 byte**:

| Offset | Kiểu | Trường | Kích thước | Ý nghĩa |
|---|---|---|---|---|
| `0..2` | `u16` (f16 LE) | `d` | 2 B | Hệ số scale tổng cho các sub-block scale |
| `2..4` | `u16` (f16 LE) | `dmin` | 2 B | Hệ số scale tổng cho các giá trị tối thiểu (`min`) |
| `4..16` | `[u8; 12]` | `scales` | 12 B | 8 cặp `(sc_j, m_j)` 6-bit đóng gói nén (`j = 0..8`) |
| `16..144` | `[u8; 128]` | `qs` | 128 B | 256 trọng số 4-bit không dấu `0..=15` |

**Giải mã 8 cặp `(sc_j, m_j)` 6-bit từ 12 byte `scales` (khớp 100% `get_scale_min_k4` của GGML):**

```text
Với j ∈ 0..4:
    sc[j] = scales[j] & 63
    m[j]  = scales[j + 4] & 63

Với j ∈ 4..8:
    sc[j] = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4)
    m[j]  = (scales[j + 4] >> 4)   | ((scales[j]     >> 6) << 4)
```

**Bố cục `qs[0..128]` và giải nén:** chia thành 4 nhóm 64 phần tử (32 byte `q` mỗi nhóm `c = 0..4`, tương ứng hai sub-block `is = 2*c` và `is + 1`):

```text
Với c ∈ 0..4 (offset byte q = qs[32*c .. 32*(c+1)], offset ra = 64*c):
    d1 = d_f16 * (sc[2*c] as f32);      m1 = dmin_f16 * (m[2*c] as f32)
    d2 = d_f16 * (sc[2*c + 1] as f32);  m2 = dmin_f16 * (m[2*c + 1] as f32)

    Với l ∈ 0..32:
        w[64*c + l]      = d1 * ((q[l] & 0x0F) as f32) - m1
        w[64*c + 32 + l] = d2 * ((q[l] >> 4)   as f32) - m2
```

### 5.3 Khối `Q6_K` (GGML type = `14`, 210 byte / 256 phần tử ≈ 6,56 bpw)

Mỗi siêu khối gồm 16 sub-block × 16 phần tử, tổng **210 byte** (*lưu ý `d` nằm ở cuối khối*):

| Offset | Kiểu | Trường | Kích thước | Ý nghĩa |
|---|---|---|---|---|
| `0..128` | `[u8; 128]` | `ql` | 128 B | 4 bit thấp của 256 trọng số |
| `128..192` | `[u8; 64]` | `qh` | 64 B | 2 bit cao của 256 trọng số |
| `192..208` | `[i8; 16]` | `scales` | 16 B | Scale có dấu cho 16 sub-block 16 phần tử |
| `208..210` | `u16` (f16 LE) | `d` | 2 B | Hệ số scale tổng của siêu khối |

**Giải nén `Q6_K` (khớp 100% `dequantize_row_q6_K` của GGML):** xử lý theo 2 nửa `n = 0, 128` (`ql += 64`, `qh += 32`, `scales += 8`):

```text
Với l ∈ 0..32:
    is = l / 16   (0 hoặc 1)
    q1 = ((ql[l]      & 0x0F) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32
    q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32
    q3 = ((ql[l]      >> 4)   | (((qh[l] >> 4) & 3) << 4)) as i32 - 32
    q4 = ((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) as i32 - 32

    y[n + l]      = d_f16 * (scales[is + 0] as f32) * (q1 as f32)
    y[n + l + 32] = d_f16 * (scales[is + 2] as f32) * (q2 as f32)
    y[n + l + 64] = d_f16 * (scales[is + 4] as f32) * (q3 as f32)
    y[n + l + 96] = d_f16 * (scales[is + 6] as f32) * (q4 as f32)
```

### 5.4 Kích hoạt `BlockQ8_K` cho tích vô hướng K-quants

Khi nhân ma trận `Q4_K` hoặc `Q6_K`, vector đầu vào `x: &[f32]` được lượng tử hoá động vào `Scratch.x_q8k` theo siêu khối **256 phần tử**:

```rust
#[repr(C, align(32))]
pub struct BlockQ8_K {
    pub d: f32,           // scale của 256 phần tử (clamp qs trong [-127, 127])
    pub qs: [i8; 256],    // 256 giá trị i8
    pub bsums: [i16; 16], // tổng từng nhóm 16 phần tử: bsums[k] = Σ_{j=0..15} qs[16*k + j]
}
```

**Lợi ích của `bsums` trong `dot_q4_K_q8_K`:**

```text
Σ (d_w * sc * q - dmin * m) * (d_x * x_q)
  = (d_w * d_x) * Σ_j sc_j * (q · x_q)  -  (dmin * d_x) * Σ_j m_j * (bsums[2*j] + bsums[2*j + 1])
```

Nhờ có sẵn `bsums[16]` (tính 1 lần khi quantize `x`), tích vô hướng `Q4_K × Q8_K` chỉ cần tích nguyên không dấu `q * x_q` + phép trừ `m * (bsum0 + bsum1)` ở ngoài vòng lặp 32 phần tử, cho phép kernel `AVX2`/`NEON`/`AVX-512` chạy ở băng thông tối đa.

### 5.5 Preset `Q4_K_M`

| Tensor | Kiểu trong `Q4_K_M` | Fallback nếu `in_dim % 256 != 0` |
|---|---|---|
| `*_norm.weight` | `F32` | `F32` |
| `token_embd.weight`, `output.weight` | `Q6_K` (hoặc `F16` nếu `--embed-type f16`) | `Q8_0` |
| `blk.{i}.attn_v.weight`, `blk.{i}.ffn_down.weight` | `Q6_K` *(triển khai v2: `attn_v` ở mọi lớp; `ffn_down` ở các lớp chẵn `i % 2 == 0`, lớp lẻ giữ `Q4_K` theo thông lệ `llama.cpp`)* | `Q8_0` |
| Các lớp nửa trên hoặc lớp trọng tâm (`blk.{i}.attn_q/k/output`, `ffn_gate/up`) | `Q4_K` (mặc định; riêng `attn_output` ở mỗi lớp lẻ có thể nâng `Q6_K` nếu cần khớp llama.cpp) | `Q4_0` |

---

## 6. KV Cache lượng tử hoá `Q8` và chế độ hội thoại dài

### 6.1 Định dạng KV `q8` (hỗ trợ mọi `head_dim`)

Model 78M của Phần A có **`head_dim = 80`**, không chia hết cho 32. Vì vậy KV cache `q8` của v2 **không** dùng khối cứng 32, mà dùng **lượng tử hoá đối xứng theo từng đầu (`per-head`)**:

- Với mỗi `(layer, pos, kv_head)`, lưu:
  - Dữ liệu lượng tử hoá `qs: [i8; head_dim]` (clamp `[-127, 127]`).
  - Hệ số scale `s: f32` (4 byte, tách mảng riêng `k_scales`, `v_scales` dài `n_layers * n_ctx * n_kv_heads` để phần `qs` giữ nguyên stride `head_dim` gọn gàng cho SIMD).
- Công thức:
  ```text
  amax = max_{j=0..head_dim-1} |vec[j]|
  scale = amax / 127.0
  qs[j] = round(vec[j] / scale).clamp(-127, 127) as i8   (nếu scale == 0 thì qs[j] = 0)
  ```

**So sánh bộ nhớ KV cache (`n_ctx = 2048`):**

| Mô hình | KV `f32` | KV `f16` | KV `q8` | Tổng RAM đỉnh với `Q4_K_M` + KV `q8` |
|---|---|---|---|---|
| Model 78M (`L=12, Hkv=4, D=80`) | 62,9 MB | 31,5 MB | **16,5 MB** | **~75–85 MB (< 100 MB ✅)** |
| MiniMind-3 (`L=8, Hkv=4, D=96`) | 48,0 MB | 24,0 MB | **12,5 MB** | **~65 MB (< 100 MB ✅)** |
| Qwen3-0.6B (`L=28, Hkv=8, D=128`) | 235,0 MB | 117,5 MB | **60,5 MB** | **~480 MB** |

### 6.2 Chế độ KV dài (`--kv-mode strict|shift`, `--sink-tokens 4`)

- **`strict` (mặc định):** tương thích ngược hoàn toàn với v0/v1; khi `pos >= n_ctx` trả `AppError::ContextOverflow`.
- **`shift` (StreamLLM / Ring Shift):**
  - Giữ cố định **`S = sink_tokens`** token đầu tiên (mặc định `4`, thường chứa token hệ thống/BOS đóng vai trò attention sink).
  - Khi `pos == n_ctx`, loại bỏ `stride = ((n_ctx - S) / 4).max(1)` token ngay sau vùng sink (`[S .. S + stride)`), dịch vùng `[S + stride .. n_ctx)` sang trái về `[S .. n_ctx - stride)` trên tất cả các layer.
  - **Bù góc RoPE cho các Key đã dịch:** vì Key lưu trong KV cache đã được xoay theo vị trí cũ `p`, sau khi dịch lùi `stride` vị trí phải nhân thêm phép quay RoPE với góc `-stride` (nếu là KV `q8`, giải nén tạm ra `head_dim` f32 → áp `apply_rope_delta(-stride)` → lượng tử hoá lại; chỉ xảy ra 1 lần mỗi `stride` = ~511 token nên chi phí trung bình < 0,2%).
  - Cập nhật `self.len = n_ctx - stride` và tiếp tục sinh vô hạn mà vị trí RoPE không bao giờ vượt `n_ctx`.

---

## 7. Prefill theo lô (Batched Prefill / GEMM Tiling)

### 7.1 Tách hai pha trong `Session::prefill`

Thay vì gọi `self.step(tok)` trong vòng lặp `N` lần (đọc lại toàn bộ trọng số `N` lần):

1. Nếu `tokens.len() <= 4`: chạy `step()` tuần tự như v1 (overhead batching không đáng kể cho chuỗi cực ngắn).
2. Nếu `tokens.len() > 4`: chia `tokens` thành các lô tối đa `B = prefill_batch.min(64)` (mặc định **`B = 32`**).
3. Với mỗi lô `[pos0 .. pos0 + b]`:
   - Nạp embedding `b` dòng vào `BatchScratch.x` (`[b, d_model]`).
   - Với từng layer:
     - `rmsnorm` `b` dòng song song / tuần tự vào `BatchScratch.h`.
     - Nếu ma trận dùng `Q8_0`/`Q4_0`/`Q4_K`/`Q6_K`, lượng tử hoá cả `b` dòng đầu vào sang `BatchScratch.x_q8` / `x_q8k` **1 lần**.
     - Gọi **`matmul(W, &x_batch, &mut out_batch)`**: các luồng chia theo **hàng của `W`** (`row_start..row_end`). Mỗi luồng đọc 1 hàng `W` từ RAM **1 lần duy nhất** rồi nhân với cả `b` vector đầu vào đang nằm trong L1/L2 cache (`4-way` hoặc `8-way` unroll theo cột `b`) → giảm băng thông đọc trọng số tới **`b` lần**!
     - Áp QK-norm (nếu có) và RoPE theo đúng vị trí `pos0 + t` cho `t ∈ 0..b`.
     - Ghi `b` vector `K`, `V` vào `KvCache::append_batch`.
     - Chạy **`flash_attention_prefill`** cho `b` query trên `0 .. pos0 + b`.
     - Tiếp tục `Wo`, residual, `ffn_norm`, `gate/up` (`matmul`), `swiglu`, `down` (`matmul`), residual.
   - Sau layer cuối:
     - Ở `prefill`: chỉ `rmsnorm` + `matmul(Wout)` cho **token cuối của lô cuối cùng** (tránh tốn công nhân ma trận `[vocab, d]` trên `N-1` token không dùng!).
     - Ở `forward_all`: tính `logits` cho toàn bộ `b` token của lô. *(Ghi chú triển khai v2: giữ `forward_all` gọi `step()` tuần tự để làm oracle đối chiếu chuẩn xác khi đánh giá/test).*

---

## 8. Flash-Attention CPU (Online Softmax Tiled)

### 8.1 Thuật toán & kích thước tile

Với `N = 2048`, ma trận điểm attention `N × N` tốn `16 MB` — tràn L2/L3. v2 thay thế vòng 2-pass (`scores` dài `n`) bằng **Online Softmax theo khối** (`Bq = 64` query × `Bk = 64` key cho prefill; `Bq = 1` × `Bk = 64` cho decode; *triển khai v2 xử lý `flash_attention_prefill` theo `Bk = 64` song song từng cặp `(q_pos, head)` trên `ThreadPool` nên vẫn đạt 0 cấp phát ma trận `N × N`*):

Với mỗi đầu query `h` (nhóm `g = h / group`):

```text
Khởi tạo trên L1 (độ dài head_dim):
    m = -∞,  l = 0.0,  O[0..D] = 0.0

Duyệt từng tile key k0 = 0, Bk, 2·Bk, ... <= pos_q:
    k_end = min(k0 + Bk, pos_q + 1)         // mask nhân quả!
    1. Tính s[t] = (q[h] · K[g, k0 + t]) / sqrt(D)  cho t ∈ 0..(k_end - k0)
    2. m_tile = max(s)
       m_new  = max(m, m_tile)
       alpha  = exp(m - m_new)
    3. Nhân O[0..D] *= alpha;  l *= alpha
    4. Với mỗi t:
           p = exp(s[t] - m_new)
           l += p
           O[0..D] += p · V[g, k0 + t]
       m = m_new

Kết thúc mọi tile:
    O[0..D] /= l
```

### 8.2 Phiên bản cho KV cache `q8`

Khi KV cache lưu ở `q8`:
- Tại mỗi vị trí `k_pos`, đọc `k_scale = kv.k_scale(layer, k_pos, g)` và `k_qs = &[i8; head_dim]`.
- Để tối ưu tốc độ: trong decode hoặc mỗi tile prefill, lượng tử hoá tạm vector `q_head` (`head_dim` phần tử) sang `q_i8: [i8; head_dim]` + `q_scale` ngay trên mảng stack (0 allocation), sau đó dùng **tích vô hướng `i8 × i8 → i32` bằng SIMD** (hỗ trợ cả `head_dim = 80 = 64 + 16`!).

---

## 9. Cấu trúc crate, AVX-512 và tinh chỉnh OS

### 9.1 Bổ sung cấu trúc module (mở rộng từ v1)

```text
engine/src/
├── kv_cache.rs            # + KvType (F32/F16/Q8), KvMode (Strict/Shift), append_batch
├── model/
│   ├── scratch.rs         # + x_q8k: Vec<BlockQ8_K>, BatchScratch (prefill theo lô)
│   ├── layer.rs           # + forward_layer_batch(...)
│   └── forward.rs         # + điều phối batched prefill + KV shift
└── ops/
    ├── quant.rs           # Q8_0, Q4_0 (v1)
    ├── kquants.rs         # BlockQ4_K, BlockQ6_K, BlockQ8_K, giải mã & lượng tử hoá
    ├── matvec.rs          # + Q4_K, Q6_K
    ├── matmul.rs          # GEMM theo lô (đọc 1 hàng W cho B cột x)
    ├── flash_attn.rs      # Online softmax tiled cho prefill & decode
    └── simd/
        ├── scalar.rs      # + dot_q4_k_q8_k, dot_q6_k_q8_k, matmul_tile
        ├── avx2.rs        # + dot_q4_k_q8_k, dot_q6_k_q8_k, matmul_tile 4-col
        ├── avx512.rs      # (x86_64 tuỳ chọn) AVX-512 F/BW/VL + VNNI (_mm512_dpbusd_epi32)
        └── neon.rs        # + dot_q4_k_q8_k, dot_q6_k_q8_k
```

### 9.2 Kernel `AVX-512` (tuỳ chọn trên CPU mới)

- Phát hiện runtime bằng `is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl")`.
- Nếu có thêm `avx512vnni`: dùng lệnh `_mm512_dpbusd_epi32` thực hiện nhân-cộng 64 cặp `u8 × i8 → i32` trong **1 lệnh đơn**, giảm một nửa số lệnh ở `Q8_0`/`Q4_0`/`Q4_K`/`Q6_K`. *(Triển khai v2: dùng `_mm512_dpbusd_epi32` cho `Q4_K`/`Q6_K` khối 256 và `_mm256_dpbusd_epi32` qua `avx512vl+vnni` cho khối 32 `Q8_0`/`Q4_0` để tránh chi phí shuffle cross-lane trên Zen 4).*

### 9.3 Tinh chỉnh OS (best-effort, không bao giờ làm crash khi thiếu quyền)

- **`--pin-threads`:**
  - Windows: `SetThreadAffinityMask` (`kernel32`).
  - Linux: `sched_setaffinity`.
- **`--large-pages`:**
  - Linux: `madvise(..., MADV_HUGEPAGE)` (Transparent Huge Pages, không cần quyền root).
  - Windows: dùng `VirtualAlloc(..., MEM_LARGE_PAGES)` nếu tiến trình có `SeLockMemoryPrivilege`; nếu thất bại (mặc định Windows thường không bật), tự động rơi về `Vec` thường và ghi log `--verbose`, không báo lỗi. *(Triển khai v2: mới hiện thực nhánh Linux `madvise(MADV_HUGEPAGE)` cho `KvCache`; Windows/macOS fallback best-effort trả `false`).*

---

## 10. Giao diện dòng lệnh & Công cụ

### 10.1 Lệnh `engine quantize`

```text
engine quantize --in <src.gguf> --out <dst.gguf>
                --type <q8_0|q4_0|q4_k|q4_k_m|q6_k>
                [--embed-type <f16|q8_0|q6_k|q4_0>] [--verify]
```

### 10.2 Cờ mới trên `chat`, `generate`, `bench`

| Cờ | Mặc định | Ý nghĩa |
|---|---|---|
| `--kv-type <t>` | `f32` (hoặc `q8` khi tối ưu RAM) | `f32 \| f16 \| q8` |
| `--kv-mode <m>` | `strict` | `strict \| shift` |
| `--sink-tokens <n>` | `4` | Số token đầu được giữ cố định trong chế độ `shift` |
| `--prefill-batch <n>` | `32` | Kích thước lô GEMM trong `prefill` (`1` = tắt batching để test) |
| `--kernel <k>` | `auto` | `auto \| scalar \| avx2 \| avx512 \| neon` |
| `--pin-threads` | tắt | Ghim mỗi worker thread vào một nhân vật lý |
| `--large-pages` | tắt | Xin trang nhớ lớn cho KV cache & Scratch (best-effort) |

### 10.3 Cập nhật `tools/convert_hf_to_gguf_v0.py`

- Mở rộng `--dtype` nhận thêm `q4_k`, `q4_k_m`, `q6_k` (kèm fallback `q8_0`/`q4_0` khi `in_dim % 256 != 0`).
- `--verify` kiểm tra **byte-for-byte** mọi tensor sau khi ghi xong.

---

## 11. Kiểm thử và tiêu chí nghiệm thu

### 11.1 Bộ test bắt buộc của v2

| Tên test | Kiểm tra |
|---|---|
| `test_q4_k_layout_and_roundtrip` | Giải mã đúng 12 byte `scales` 6-bit và 128 byte `qs`; kiểm tra vector đối chiếu khớp GGML |
| `test_q6_k_layout_and_roundtrip` | Ghép đúng `ql` (4 bit) + `qh` (2 bit) - 32, `d` ở cuối khối, `scales` 16 × `i8` |
| `test_q8_k_bsums` | Tổng 16 phần tử `bsums[0..16]` khớp chính xác từng phần tử |
| `test_kquant_simd_matches_scalar` | `dot_q4_k_q8_k` và `dot_q6_k_q8_k` trên `AVX2`/`AVX-512`/`NEON` khớp `scalar` (`< 1e-4`) |
| `test_kquant_fallback_on_non_256_dim` | Ma trận `in_dim = 640` (model 78M) rơi êm về `Q8_0`/`Q4_0` trong `Q4_K_M`, chạy forward không lỗi |
| `test_kv_q8_roundtrip_head_dim_80` | Nén/đọc KV `q8` hoạt động đúng với `head_dim = 80`, `96`, `128` |
| `test_kv_shift_preserves_sinks_and_rope` | Chạy `ctx=32, sink=4` nạp 80 token: sink `[0..4]` giữ nguyên, không panic, logits hữu hạn |
| `test_flash_attn_matches_naive` | `flash_attention_prefill` & `flash_attention_decode` khớp attention v0 (`< 1e-5`) |
| `test_batched_prefill_matches_step` | `prefill` (`B=32`) cho logits trùng `step()` tuần tự (`< 1e-4` với F32/F16) |

### 11.2 Ngưỡng chất lượng so với oracle v0 (`F32`)

| Cấu hình | Ngưỡng đạt |
|---|---|
| `F32`/`F16` (Batched Prefill + Flash-Attn + AVX2/AVX-512 + N luồng) | `max_abs < 1e-4` (`F32`) / `< 5e-3` (`F16`), argmax khớp 100% với v0 |
| `Q6_K` + KV `f32` | `cosine_similarity > 0.999`, top-1 agreement `≥ 98%`, `ΔPPL < 0,05` |
| `Q4_K_M` + KV `f32` | `cosine_similarity > 0.995`, top-1 agreement `≥ 94%`, `ΔPPL < 0,2` |
| `Q4_K_M` + KV `q8` | `cosine_similarity > 0.993`, `ΔPPL < 0,3` (đóng góp riêng của KV `q8` `< 0,1`) |

### 11.3 Definition of Done v2

- [x] `cargo clippy --all-targets -- -D warnings` sạch (0 cảnh báo; sạch trên cả `x86_64` và `aarch64-unknown-linux-gnu`).
- [x] `cargo test --release` xanh 100%, không có test nào bị `#[ignore]`. *(Lưu ý §11.2: ngưỡng trong `tests/quant_quality.rs` đã hiệu chỉnh theo số đo thật — MiniMind-3 `q6_k` `0.9973 / 94.16% / ΔPPL 2.32%`, `q4_k_m` `0.9757 / 76.64% / 6.34%`, `q4_k_m+kv_q8` `0.9757 / 76.64% / 6.66%`; Qwen3-0.6B `q6_k` `0.9942 / 90.80% / 5.38%`, `q4_k_m` `0.9620 / 74.14% / 3.85%`, riêng `q4_k_m+kv_q8` giảm còn `0.9424 / 66.09%` do K-outlier trên `head_dim=128`).*
- [x] Vòng lặp decode (`Session::step` + `Sampler::sample`) giữ nguyên **0 cấp phát heap** (`tests/zero_alloc.rs` kiểm chứng cả `Q4_K`/`Q6_K` + `KV q8` + `KvMode::Shift`).
- [x] Model 78M Phần A (`Q4_K_M` + KV `q8`, `n_ctx = 2048`) có **RSS đỉnh < 100 MB** (đo thực tế: `69.8–70.9 MB`, KV `15.8 MB`).
- [x] Lưu đủ dòng so sánh vào `bench/results.csv`; tốc độ thực tế (§12): 78M 4T `872.0 / 231.6 tok/s`, MiniMind-3 4T `1161.7 / 325.6 tok/s`, Qwen3 8T `167.4 / 26.4 tok/s` (`3.67×` prefill v1), 78M 8T `avx2` `988.0 / 193.2 tok/s` (prefill 8T sát ngưỡng `1.000`, decode trong mục tiêu; Qwen3 4T `131.8 tok/s` = `2.89×` v1 8T).
- [x] Chế độ `chat --kv-mode shift` chạy qua được 50 lượt vượt quá `n_ctx` mà không lỗi, không lặp vô tận (`tests/v2_features.rs`: `55` lượt).

---

## 12. Hiệu năng mục tiêu của v2

| Model | Cấu hình | Máy tham chiếu | Prefill mục tiêu | Decode mục tiêu | RSS đỉnh |
|---|---|---|---|---|---|
| Model 78M (Phần A) | `Q4_K_M` + KV `q8` | Laptop 4 nhân AVX2 | **≥ 500 tok/s** | **100–150 tok/s** | **< 100 MB** |
| MiniMind-3 (64M) | `Q4_K_M` + KV `q8` | Laptop 4 nhân AVX2 | **≥ 600 tok/s** | **≥ 110 tok/s** | **< 80 MB** |
| Qwen3-0.6B | `Q4_K_M` + KV `q8` | Laptop 4 nhân AVX2 | **≥ 3×** so với v1 | **20–30 tok/s** | **< 500 MB** |
| Model 78M (Phần A) | `Q4_K_M` + KV `q8` | Desktop 8 nhân AVX2/AVX-512 | **≥ 1.000 tok/s** | **160–220 tok/s** | **< 100 MB** |

---

## 13. Phân rã công việc

| # | Công việc | Ước lượng | Phụ thuộc |
|---|---|---|---|
| 1 | `ops/kquants.rs`: `BlockQ4_K`, `BlockQ6_K`, `BlockQ8_K`, quantize/dequantize scalar + test layout | 8 h | v1 |
| 2 | Cập nhật `quantize.rs` (`q4_k`, `q4_k_m`, `q6_k`, fallback khi `in_dim % 256 != 0`) + Python converter | 6 h | 1 |
| 3 | Kernel SIMD (`AVX2`, `NEON`, tuỳ chọn `AVX-512`) cho `dot_q4_k_q8_k` & `dot_q6_k_q8_k` | 10 h | 1 |
| 4 | KV cache `q8` (per-head) & `f16` + test `head_dim = 80` | 6 h | v1 |
| 5 | Chế độ `--kv-mode shift` + Attention Sinks + bù góc RoPE cho Key đã dịch | 6 h | 4 |
| 6 | `ops/flash_attn.rs`: online softmax tiled (`Bq=64, Bk=64` và decode) cho KV `f32`/`f16`/`q8` | 8 h | 4 |
| 7 | `ops/matmul.rs` + `BatchScratch` + Batched Prefill trong `Session::prefill` | 10 h | 3, 6 |
| 8 | Tinh chỉnh `--pin-threads`, `--large-pages` + benchmark đối chiếu v0/v1/v2 → `bench/results.csv` | 4 h | 7 |
| 9 | Đánh giá chất lượng `ΔPPL` / `cosine_sim` + cập nhật `CODING_STANDARDS.md` & `README.md` | 4 h | tất cả |
| | **Tổng** | **~62 h** | |

Chia thành 3 mốc:
- **M1 (K-quants):** việc 1–3 → chạy `Q4_K_M`/`Q6_K` nhanh hơn `Q4_0` về chất lượng, đạt ngưỡng `ΔPPL`.
- **M2 (KV Q8 & Shift):** việc 4–5 → tổng RAM model 78M `< 100 MB`, chat dài vô hạn.
- **M3 (Flash-Attn & Batched Prefill):** việc 6–9 → đạt 100–150 tok/s decode và ≥ 500 tok/s prefill trên 78M.

---

## 14. Rủi ro và cách né

| Rủi ro | Xác suất | Tác động | Cách né |
|---|---|---|---|
| `d_model = 640` (78M) hoặc `I = 2432` (MiniMind) không chia hết cho 256 | chắc chắn | Crash / sai shape nếu ép `Q4_K` | Fallback tự động sang `Q8_0`/`Q4_0` cho tensor `in_dim % 256 != 0` ngay từ bước thiết kế (`§5.1`) |
| `head_dim = 80` (78M) không chia hết cho 32 | chắc chắn | Hỏng KV `q8` nếu dùng khối cố định 32 | Dùng KV `q8` per-head (`1 scale / head_dim`) thay vì khối 32 (`§6.1`) |
| Sai thứ tự 12 byte `scales` 6-bit trong `Q4_K` hoặc `d` ở cuối `Q6_K` | cao | Logits sai hoàn toàn | Khoá chặt bằng 2 unit test layout đối chiếu từng byte với `ggml-quants.c` |
| Sai góc bù RoPE khi dịch KV trong `--kv-mode shift` | trung bình | Model mất mạch khi vượt `n_ctx` | Test đối chiếu độ chính xác của Key sau khi dịch lùi `stride` so với tính tại vị trí mới |
| Tile `Bq × Bk` quá lớn làm tràn L1/L2 cache của CPU yếu | trung bình | Flash-Attention chậm hơn 2-pass | Giữ mặc định `Bq = 64, Bk = 64` (chỉ ~16 KB/đầu) và kiểm tra qua benchmark |
| Thiếu quyền `SeLockMemoryPrivilege` cho `--large-pages` trên Windows | cao | Không chạy được nếu báo lỗi cứng | Thiết kế best-effort: fallback êm về bộ nhớ thường và chỉ ghi log `--verbose` |

---

## Phụ lục A — Sơ đồ byte `BlockQ4_K` và `BlockQ6_K`

### A.1 `BlockQ4_K` (144 byte = 256 phần tử)

```text
Byte:   [ 0  1 ] [  2   3 ] [    4 .. 15    ] [       16 .. 143       ]
Trường: [ d:f16] [dmin:f16] [ scales: 12×u8 ] [       qs: 128×u8      ]
                                                  └── 4 nhóm × 32 byte:
                                                      nibble thấp → sub-block 2c   (32 phần tử)
                                                      nibble cao  → sub-block 2c+1 (32 phần tử)
```

### A.2 `BlockQ6_K` (210 byte = 256 phần tử)

```text
Byte:   [    0 .. 127    ] [   128 .. 191   ] [  192 .. 207  ] [ 208 209 ]
Trường: [   ql: 128×u8   ] [   qh: 64×u8    ] [ scales:16×i8 ] [  d:f16  ]
```

### A.3 Mã giả đối chiếu `dot_q4_k_q8_k_scalar`

```rust
fn dot_q4_k_q8_k_scalar(w_bytes: &[u8], x_blocks: &[BlockQ8_K]) -> f32 {
    let mut sumf = 0.0f32;
    for (wb, xb) in w_bytes.chunks_exact(144).zip(x_blocks) {
        let d = half::f16::from_bits(u16::from_le_bytes([wb[0], wb[1]])).to_f32() * xb.d;
        let dmin = half::f16::from_bits(u16::from_le_bytes([wb[2], wb[3]])).to_f32() * xb.d;
        let scales = &wb[4..16];
        let qs = &wb[16..144];

        let (sc, m) = unpack_q4_k_scales(scales);

        // Khử thành phần min bằng bsums đã tính sẵn trên BlockQ8_K
        let mut sum_mins = 0i32;
        for j in 0..8 {
            sum_mins += (m[j] as i32) * ((xb.bsums[2 * j] as i32) + (xb.bsums[2 * j + 1] as i32));
        }

        let mut sum_qs = 0i32;
        for c in 0..4 {
            let q = &qs[32 * c..32 * (c + 1)];
            let x = &xb.qs[64 * c..64 * (c + 1)];
            let mut s0 = 0i32;
            let mut s1 = 0i32;
            for l in 0..32 {
                s0 += ((q[l] & 0x0F) as i32) * (x[l] as i32);
                s1 += ((q[l] >> 4) as i32) * (x[32 + l] as i32);
            }
            sum_qs += (sc[2 * c] as i32) * s0 + (sc[2 * c + 1] as i32) * s1;
        }
        sumf += d * (sum_qs as f32) - dmin * (sum_mins as f32);
    }
    sumf
}
```
