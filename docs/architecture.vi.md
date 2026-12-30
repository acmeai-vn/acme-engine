# Phần B — Engine suy luận AI viết bằng Rust

| Trường | Giá trị |
|---|---|
| Phiên bản hiện tại | **`v0.4.0`** (đã hoàn thành v0 → v4) |
| Mục tiêu | Self-contained inference engine tương tự `llama.cpp`, viết hoàn toàn bằng Rust, tối ưu CPU + GPU `wgpu` trên thiết bị cá nhân |
| Tài liệu chi tiết & vận hành | [`docs/B-engine-manual.md`](manual.vi.md) (thông số context, KV, giới hạn, ngoài scope sau v4, API & tuning) |
| Đặc tả từng phiên bản | [`B-v0-spec`](specs/B-v0-spec.md) · [`B-v1-spec`](specs/B-v1-spec.md) · [`B-v2-spec`](specs/B-v2-spec.md) · [`B-v3-spec`](specs/B-v3-spec.md) · [`B-v4-spec`](specs/B-v4-spec.md) |
| Tiêu chuẩn code & README | [`CODING_STANDARDS.md`](../CODING_STANDARDS.md) · [`engine/README.md`](../README.md) |

---

## 0. Nguyên tắc thiết kế

1. **Đo trước, tối ưu sau.** Không tối ưu khi chưa có số đo (`bench/results.csv`).
2. **Đúng trước, nhanh sau.** Logits phải trùng PyTorch/scalar trước khi tối ưu SIMD/GPU.
3. **Nghẽn thật nằm ở băng thông bộ nhớ**, không phải ở phép tính (với decode).
4. **Đơn giản thắng phức tạp.** Với model nhỏ–vừa (`≤ 3B`), kiến trúc gọn, không phụ thuộc nặng.
5. **Tối thiểu phụ thuộc & 0 proc-macro ở bản CPU mặc định.** Runtime mặc định chỉ dùng `memmap2 = "=0.9.5"` và `half = "=2.4.1"`; GPU `wgpu`/`pollster` nằm sau feature tuỳ chọn `--features gpu-wgpu`. `ThreadPool`, `Bpe`, `ChaCha20Rng`, `AppError`, CLI, JSON RFC 8259, HTTP/1.1 + SSE và Grammar `VocabTrie` đều tự viết thuần Rust (**0 `unsafe`** trong `gpu/`, `json.rs`, `grammar/`, `speculative.rs`, `server/`).

---

## 1. Nguyên lý hiệu năng — đọc kỹ mục này

### 1.1 Bài toán thật sự

Khi sinh token, mỗi bước phải **đọc toàn bộ trọng số một lần**:

```
Model 78M ở Q4  ≈ 43 MB trọng số
RAM laptop      ≈ 20 GB/s băng thông thực tế
Trần lý thuyết  ≈ 20 GB/s ÷ 43 MB ≈ 460 token/giây
```

Nghĩa là: **không có engine nào vượt được 460 tok/s** trên máy đó với model này.
Engine tốt đạt 30–40% trần; engine viết ẩu đạt 2%.

### 1.2 Ba hệ quả thiết kế

| Hệ quả | Ý nghĩa thực tế |
|---|---|
| **Quantize là tính năng số 1** | Q4 giảm 4× byte phải đọc → nhanh gần 4× |
| **Layout quan trọng hơn thuật toán** | Đóng gói xen kẽ để một lệnh SIMD xử lý trọn khối |
| **SSD gần như không liên quan** | Model 78M nằm trọn trong RAM; chỉ cần `mmap` để khởi động nhanh |

> Tối ưu SSD chỉ có ý nghĩa với model 70B. Với model của bạn, đừng phí thời gian.
> Việc cần làm là `mmap` + `PrefetchVirtualMemory` (Windows) hoặc
> `posix_fadvise(WILLNEED)` (Linux) để lần chạy đầu không bị chờ đọc đĩa.

### 1.3 Phân biệt prefill và decode

| Giai đoạn | Đặc điểm | Nghẽn |
|---|---|---|
| **Prefill** (nạp ngữ cảnh) | xử lý N token cùng lúc, ma trận × ma trận | **tính toán** |
| **Decode** (sinh từng token) | 1 token mỗi bước, ma trận × vector | **băng thông bộ nhớ** |

Vì vậy GPU giúp **prefill** rất nhiều nhưng giúp **decode** rất ít với model nhỏ.
Đây là lý do lộ trình đặt GPU ở v3, không phải v0.

---

## 2. Định dạng model

### 2.1 Chọn GGUF

Dùng **GGUF** thay vì định dạng riêng, vì:

- Đã có sẵn cách đóng gói metadata + tensor
- `llama.cpp` có thể đọc để **đối chiếu kết quả** (oracle)
- Công cụ quantize có sẵn, không phải tự viết từ đầu
- Cộng đồng đã quen

Sau này nếu cần tối ưu riêng, thêm định dạng `.mmq` của bạn — nhưng **đừng bắt đầu từ đó**.

### 2.2 Cấu trúc cần đọc

```
GGUF header
├── metadata: kiến trúc, n_layers, d_model, n_heads, n_kv_heads, rope_theta, vocab...
├── tokenizer: danh sách token + merges (BPE)
└── tensors:  từng tensor kèm kiểu lượng tử hoá (F32 / F16 / Q8_0 / Q4_0 / Q4_K)
```

### 2.3 Bảng kiểu lượng tử hoá cần làm

| Kiểu | Bit/trọng số | Chất lượng | Độ khó | Thứ tự làm |
|---|---|---|---|---|
| F32 | 32 | chuẩn tham chiếu | dễ | v0 |
| F16 | 16 | gần như chuẩn | dễ | v0 |
| Q8_0 | 8,5 | rất tốt | dễ | v1 |
| Q4_0 | 4,5 | tốt | trung bình | v1 |
| Q4_K | ~4,5 | tốt hơn Q4_0 | khó | v2 |
| Q6_K | ~6,6 | gần như không mất | khó | v2 |

**Bắt đầu bằng Q8_0 và Q4_0.** Hai kiểu này đã cho 90% lợi ích với 20% công sức.

---

## 3. Lộ trình 5 phiên bản

| Bản | Nội dung | Tiêu chí hoàn thành | Trạng thái |
|---|---|---|---|
| **v0** ([spec](specs/B-v0-spec.md)) | Đọc GGUF, trọng số F32/F16, forward pass, KV cache, sampling, CLI `generate`/`chat`/`inspect`/`bench` | **Logits trùng PyTorch** (`< 1e-4`) | Đã xong |
| **v1** ([spec](specs/B-v1-spec.md)) | `Q8_0` + `Q4_0`, kernel `AVX2`/`NEON`, `ThreadPool` đa luồng tất định, `quantize` CLI | 50–100+ tok/s (model 64M–78M đạt `205–269 tok/s`) | Đã xong |
| **v2** ([spec](specs/B-v2-spec.md)) | `Q4_K`/`Q4_K_M`/`Q6_K`, Flash-Attention CPU, KV `f16`/`q8` + `shift`, `AVX-512` VNNI, Prefill GEMM, 0 heap alloc decode | `100–325+ tok/s`, KV giảm ~3.9× | Đã xong |
| **v3** ([spec](specs/B-v3-spec.md)) | GPU qua `wgpu` (`Vulkan`/`DX12`/`Metal`), 20 shader `WGSL`, Hybrid CPU/GPU mặc định + Full-GPU, chunked prefill chống TDR | Prefill nhanh 2.8–7.6× (`2.441–2.811 tok/s` trên 64M–78M) | Đã xong |
| **v4** ([spec](specs/B-v4-spec.md)) | HTTP/1.1 + SSE OpenAI server (`engine serve`), Grammar/JSON Schema/`VocabTrie`, Tool Calling `<tool_call>`, Speculative Decoding, Continuous Batching + Prefix Caching | Phục vụ SDK/`curl` thật; Prefix Cache `-76.2%` TTFT; `97.4%` Speculative accept trên Qwen3-0.6B | Đã xong (`v0.4.0`) |

> Kiến trúc không nhảy cóc đã giữ đúng nền toán học v0 xuyên suốt đến v4. Xem chi tiết giới hạn sau v4 và bảng thông số đầy đủ tại [`docs/B-engine-manual.md`](manual.vi.md).

---

## 4. Kỹ thuật cốt lõi

### 4.1 Kernel lượng tử hoá với AVX2

Đây là trái tim của engine. Công thức nhân một khối 32 trọng số Q8 với 32 giá trị f32:

```rust
// Ý tưởng, không phải code chạy được
let w: __m256i = _mm256_loadu_si256(w_ptr);   // 32 × i8
let x: __m256i = _mm256_loadu_si256(x_ptr);   // 32 × i8 (đã quantize input)
let p = _mm256_maddubs_epi16(w, x);           // i8 × i8 → i16 theo cặp
let s = _mm256_madd_epi16(p, _mm256_set1_epi16(1)); // i16 → i32
let sum = hsum_epi32(s) as f32 * scale;
```

**Điểm mấu chốt:** phải **hoán vị trọng số lúc quantize** để mỗi lane SIMD nhận đúng
4 byte liền nhau. Nếu không, bạn phải `gather` — và mất toàn bộ lợi ích của SIMD.

Quy tắc layout:

```
Sai:  [w0 w1 w2 ... w31] [w32 ... ]   ← phải gather
Đúng: [w0 w1 w2 w3] [w4 w5 w6 w7] ... ← nạp liền, không gather
```

### 4.2 Đa luồng

- Chia theo **hàng của ma trận**, không chia theo cột
- Thread pool cố định = **số nhân vật lý** (không phải số luồng logic)
- Dùng `rayon::scope` hoặc thanh chắn thủ công; tránh barrier mỗi lớp
- Gộp 2–3 lớp rồi đồng bộ một lần nếu đo thấy chi phí barrier cao

```rust
// phác thảo
rows.par_chunks_mut(chunk).for_each(|out| {
    matvec_q4(&w, &x, out);
});
```

### 4.3 KV cache

```rust
struct KVCache {
    k: Vec<f32>,   // [n_layers, max_seq, n_kv_heads, head_dim]
    v: Vec<f32>,
    len: usize,    // số vị trí đã dùng
}
```

- **Cấp phát trước** `max_seq_len`, không `Vec::push` trong vòng lặp
- Dạng **ring buffer** cho hội thoại dài
- Lượng tử hoá q8 → giảm 4× RAM, mất < 0,1 perplexity
- Với model 78M, `max_seq_len` 2048, 12 lớp, 4 đầu kv, `head_dim` 80:
  `2 × 12 × 2048 × 4 × 80 × 4 byte ≈ 63 MB` (f32) → 16 MB (q8)

### 4.4 Flash-attention trên CPU

Vấn đề: ma trận attention N×N với N = 2048 là 4 triệu phần tử → 16 MB, tràn cache.

Giải pháp: **tile 64×64 + online softmax**

```
cho mỗi khối 64 query:
    chạy max, sum, và output tích luỹ
    cập nhật khi gặp khối key mới
```

Lợi ích: không bao giờ ghi ma trận N×N ra RAM; dữ liệu nằm trong L2 cache.
Với ngữ cảnh 2k token, nhanh hơn 2–4× so với cách viết ngây thơ.

### 4.5 Tránh cấp phát trong vòng lặp

```rust
// Sai: cấp phát mỗi token
for _ in 0..max_new_tokens { let mut buf = vec![0.0; d]; ... }

// Đúng: arena cấp phát một lần
struct Scratch { x: Vec<f32>, q: Vec<f32>, k: Vec<f32>, v: Vec<f32>, logits: Vec<f32> }
```

Với 150 tok/s, cấp phát 100 lần/giây là đủ để mất 20–30% hiệu năng.

### 4.6 mmap và khởi động

```rust
let file = File::open(path)?;
let mmap = unsafe { Mmap::map(&file)? };
// trỏ thẳng vào vùng nhớ, không copy
```

- Windows: `PrefetchVirtualMemory` để nạp trước
- Linux: `posix_fadvise(fd, 0, 0, POSIX_FADV_WILLNEED)`
- `madvise(MADV_SEQUENTIAL)` khi đọc tuần tự lúc prefill

---

## 5. Kiểm chứng đúng — bước không được bỏ

Trước khi tối ưu 1 giây, phải chứng minh **logits trùng khớp**.

### 5.1 Quy trình

1. Chạy PyTorch với một câu cố định, lưu logits của 20 token đầu ra `golden.bin`
2. Engine Rust đọc cùng trọng số, so từng phần tử
3. Ngưỡng: sai số tuyệt đối < 1e-4 (F32), < 1e-3 (F16), < 1e-2 (Q4)

### 5.2 Lỗi thường gặp khi lệch logits

| Triệu chứng | Nguyên nhân thường gặp |
|---|---|
| Lệch đều mọi vị trí | thiếu QK-norm, hoặc sai thứ tự Q/K/V |
| Lệch tăng dần theo vị trí | sai RoPE (`theta`, cách ghép cos/sin) |
| Lệch ở các đầu cụ thể | sai `head_dim` với GQA (không repeat đúng) |
| Lệch chỉ ở token cuối | sai mask nhân quả |
| Lệch ngẫu nhiên | sai layout lượng tử hoá hoặc scale |

### 5.3 Test tự động

```
tests/
├── test_rope.rs        # so cos/sin với giá trị tính tay
├── test_matvec.rs      # so Q4 matvec với f32 matvec
├── test_logits.rs      # so toàn bộ forward với golden.bin
└── test_tokenizer.rs   # encode/decode vòng tròn
```

---

## 6. Cấu trúc crate (`engine/` — v0.4.0)

```text
engine/
├── Cargo.toml             # version 0.4.0, rust-version 1.89, 0 proc-macro mặc định
├── Dockerfile             # multi-stage rust:1.89-slim -> debian:bookworm-slim (non-root)
├── src/
│   ├── main.rs            # CLI & server: serve, chat, generate, inspect, bench, quantize, selftest, version
│   ├── lib.rs             # Public Rust API
│   ├── error.rs           # AppError + mã thoát 1..=9
│   ├── json.rs            # RFC 8259 parser/serializer thuần std (depth <= 64, surrogate pair)
│   ├── gpu_config.rs      # DeviceMode (Auto/Cpu/Gpu), GpuOffload (Prefill/All/Layers)
│   ├── gguf/              # reader (+ mmap prefetch), tensor (+ decode_into), types, value
│   ├── gpu/               # (#[cfg(feature = "gpu-wgpu")], 0 unsafe): device, buffer, pipelines, kv_cache, session, 20 *.wgsl
│   ├── grammar/           # (0 unsafe): gbnf, schema, trie (VocabTrie), matcher (0-alloc + snapshot/restore)
│   ├── speculative.rs     # (0 unsafe): SpeculativeRunner lossless (Draft-Verify-Truncate + adaptive K)
│   ├── server/            # (0 unsafe): http, routes, sse (StopStreamBuffer), scheduler, tools, guardrail, metrics
│   ├── ops/               # matvec, matmul (Prefill GEMM), flash_attn, kquants, norm, quant, rope, silu, softmax,
│   │                      # simd/{mod,scalar,avx2,avx512,neon} (+ biến thể *_x4)
│   ├── model/             # config, weights, layer, forward (Hybrid, batched_decode_step, truncate), scratch
│   ├── tokenizer/         # bpe (cache <= 10.000 mục, stop_ids), bytes, pretok, template (ChatML + Role::Tool)
│   ├── quantize.rs        # F32/F16 -> Q8_0/Q4_0/Q4_K/Q4_K_M/Q6_K (+ fallback non-256, --verify)
│   ├── thread_pool.rs     # ThreadPool cố định + spin-then-park + --pin-threads
│   ├── kv_cache.rs        # KvCache f32/f16/q8, KvMode strict/shift, truncate, --large-pages
│   ├── sampler.rs         # Temp -> RepeatPenalty -> TopK -> TopP -> Mask -> ChaCha20Rng / sample_residual
│   ├── bench.rs           # đo prefill/decode/speculative + RSS peak + CSV không BOM
│   └── testkit.rs         # sinh GGUF tổng hợp cho selftest & test tích hợp
└── tests/                 # 16 integration suites (json, grammar, speculative, continuous_batching, server_api,
                           # gpu_parity, golden_qwen3, quant_quality, zero_alloc, v1_kernels, v2_features, ...)
```

### 6.1 Thư viện & Chính sách phụ thuộc

| Crate | Trạng thái | Dùng cho |
|---|---|---|
| `memmap2 = "=0.9.5"` | Mặc định | `mmap` file GGUF zero-copy |
| `half = "=2.4.1"` | Mặc định | Chuyển đổi `f16` ↔ `f32` (`cfg-if` transitive) |
| `wgpu = "=24.0.5"`, `pollster = "=0.4.0"` | Tuỳ chọn (`--features gpu-wgpu`) | Backend GPU đa nền tảng Vulkan / DX12 / Metal + `WGSL` |
| `rayon`, `bytemuck`, `clap`, `anyhow`, `thiserror`, `serde`, `tokio`, `hyper`, `axum`, `regex`, `tracing` | **Cấm thêm** | Bảo toàn **0 crate proc-macro** trên build CPU mặc định và tự chủ toàn bộ hot path |

---

## 6.5 Kiến trúc thiết kế thực tế của Engine (`v4 / 0.4.0`)

> Phần này phản ánh kiến trúc đang chạy thực tế trong `engine/` ở bản **`v0.4.0`** (giữ **0 crate proc-macro** mặc định và **0 `unsafe`** ở `gpu/`, `json.rs`, `grammar/`, `speculative.rs`, `server/`).

### 6.5.1 Kiến trúc phân tầng tổng thể (`v0.4.0`)

```mermaid
flowchart TD
    subgraph L1["1. Giao diện CLI & OpenAI HTTP/SSE Server"]
        CLI["CLI (main.rs): serve | chat | generate | inspect | bench | quantize | selftest | version"]
        HTTP["HTTP/1.1 + SSE (server/{http,routes,sse,metrics,tools,guardrail}.rs)"]
    end

    subgraph L2["2. Điều phối đa luồng, Ngữ pháp & Suy đoán"]
        SCHED["Scheduler (scheduler.rs): Slot Pool + Prefix Cache + batched_decode_step"]
        GRAM["Grammar (grammar/{schema,gbnf,trie,matcher}.rs): JSON Schema, GBNF, VocabTrie"]
        SPEC["Speculative (speculative.rs): Draft-Verify-Truncate lossless + adaptive K"]
        TOK["Tokenizer (tokenizer/{bpe,bytes,pretok,template}.rs): ChatML + Role::Tool"]
        SAMP["Sampler (sampler.rs): Temp -> RepeatPenalty -> TopK -> TopP -> Mask -> ChaCha20Rng"]
    end

    subgraph L3["3. Tầng Mô hình & KV Cache (model/ + kv_cache.rs)"]
        FWD["Session: Hybrid CPU/GPU, forward_all_batched, batched_decode_step, truncate"]
        KV["KvCache CPU (f32 | f16 | q8, Strict | Shift sinks, truncate)"]
        SCR["Scratch & BatchScratch (x_q8, x_q8k, rope_cos/sin, logits)"]
    end

    subgraph L4["4. Backend Tính toán (CPU SIMD & GPU wgpu)"]
        CPU["CPU: ops/{matvec,matmul,flash_attn,kquants,rope,norm,silu} + ThreadPool"]
        SIMD["ops/simd/{avx512 VNNI, avx2, neon, scalar}"]
        GPU["GPU tuỳ chọn (gpu/ — 20 shader WGSL, UniformRing, chunk <= 512 chống TDR)"]
    end

    subgraph L5["5. Lưu trữ Zero-Copy (gguf/)"]
        GF["GgufFile (Mmap + PrefetchVirtualMemory / posix_fadvise)"]
        TV["TensorView (F32, F16, Q8_0, Q4_0, Q4_K, Q6_K)"]
    end

    CLI --> HTTP
    CLI --> TOK
    CLI --> SAMP
    CLI --> FWD
    HTTP --> SCHED
    HTTP --> TOK
    SCHED --> GRAM
    SCHED --> SPEC
    SCHED --> SAMP
    SCHED --> FWD
    SPEC --> FWD
    GRAM --> SAMP
    FWD --> KV
    FWD --> SCR
    FWD --> CPU
    FWD --> GPU
    CPU --> SIMD
    FWD --> TV
    GPU --> TV
    GF --> TV
```

### 6.5.2 Sở hữu bộ nhớ: Zero-Copy trọng số & Zero-Alloc đường nóng

```mermaid
flowchart LR
    DISK["File .gguf trên SSD"] -->|"Mmap::map + OS prefetch"| MMAP["Vùng nhớ mmap chỉ đọc (trọn đời 'g)"]
    MMAP -->|"zero-copy &'g [u8]"| TV["Weights: TensorView (F32/F16/Q8_0/Q4_0/Q4_K/Q6_K)"]

    subgraph ONCE["Cấp phát 1 lần khi khởi tạo Session / GrammarMatcher / GpuSession"]
        KVC["KvCache CPU (f32/f16/q8) & GpuKvCache"]
        SCRB["Scratch & BatchScratch + ThreadPool cố định"]
        SBUF["Sampler (buf, probs = vocab) & ChaCha20Rng"]
        GRAMBUF["VocabTrie & GrammarMatcher (pool, dfs_levels, allowed_mask, tok_buf)"]
        GPUBUF["GpuSession: Staging & UniformRing (chỉ bản gpu-wgpu)"]
    end

    TV -.->|"đọc trực tiếp, không giải nén toàn ma trận"| HOT["Đường nóng CPU/GPU decode + Grammar: 0 heap alloc / 0 GPU buffer alloc"]
    KVC --> HOT
    SCRB --> HOT
    SBUF --> HOT
    GRAMBUF --> HOT
    GPUBUF --> HOT
```

### 6.5.3 Luồng dữ liệu trong một bước `Session::step(token)`

```mermaid
flowchart TD
    IN["Input: token u32, pos usize"] --> EMB["token_embd.row_into(token, &mut s.x) (không cấp phát)"]
    EMB --> ROPE_TAB["fill_rope_tables(pos) -> s.rope_cos, s.rope_sin (1 lần cho cả L layer)"]
    ROPE_TAB --> LOOP["Lặp layer = 0 .. L-1: forward_layer"]

    subgraph LAYER["Một khối Transformer (forward_layer)"]
        N1["s.h = rmsnorm(s.x, attn_norm)"] --> QKV["matvec_qkv_with(Wq, Wk, Wv, s.h) -> s.q, s.k, s.v (quantize s.h 1 lần, 1 barrier)"]
        QKV --> QKN{"has_qk_norm?"}
        QKN -->|"Có (Qwen3/MiniMind-3)"| QK_DO["rmsnorm_heads(s.q), rmsnorm_heads(s.k)"]
        QKN -->|"Không"| ROPE_AP
        QK_DO --> ROPE_AP["apply_rope_cached_with_layout (HalfSplit hoặc Interleaved)"]
        ROPE_AP --> KVA["kv.append(layer, pos, &s.k, &s.v)"]
        KVA --> ATTN["GQA Attention: dot_f32(q_head, k_0..pos) / sqrt(D) -> softmax_inplace -> tổng hợp V -> s.attn"]
        ATTN --> WO["matvec_with(attn_out, s.attn) -> s.proj; s.x += s.proj"]
        WO --> N2["s.h = rmsnorm(s.x, ffn_norm)"]
        N2 --> GU["matvec_pair_with(ffn_gate, ffn_up, s.h) -> s.gate, s.up (quantize s.h 1 lần, 1 barrier)"]
        GU --> SWI["s.act = silu(s.gate) * s.up"]
        SWI --> DOWN["matvec_with(ffn_down, s.act) -> s.proj; s.x += s.proj"]
    end

    LOOP --> LAYER
    LAYER --> OUT_N["s.h = rmsnorm(s.x, output_norm)"]
    OUT_N --> LM["matvec_with(output, s.h) -> s.logits"]
    LM --> POS_INC["self.pos = pos + 1 -> trả &mut s.logits"]
```

### 6.5.4 Thực thi `matvec`: Lượng tử hoá động + ThreadPool + KernelTable

```mermaid
flowchart LR
    X["Vector đầu vào x: &[f32]"] --> CHK{"Trọng số W thuộc loại nào?"}
    CHK -->|"F32 / F16"| TP["ThreadPool::parallel_for_batch (chunk >= 16 hàng = 64 byte, tránh false sharing)"]
    CHK -->|"Q8_0 / Q4_0"| Q8["quantize_row_q8_0(x, &mut s.x_q8) (clamp [-127, 127], scale d: f32)"]
    Q8 --> TP

    TP -->|"Worker 0 (luồng gọi) + Worker 1..N-1 (spin ~50 us rồi Condvar)"| KT{"KernelTable::resolve"}
    KT -->|"x86_64 có avx2+fma+f16c"| AVX["avx2.rs: _mm256_maddubs_epi16 / _mm256_cvtph_ps / _mm256_fmadd_ps"]
    KT -->|"aarch64"| NEON["neon.rs: sdot (dotprod) hoặc vmull_s8 / vfmaq_f32"]
    KT -->|"Fallback / --kernel scalar"| SCAL["scalar.rs (Oracle tham chiếu chuẩn)"]

    AVX --> OUT["Ghi vào lát cắt rời nhau &mut out[row_start..row_end] (bit-exact với 1 luồng)"]
    NEON --> OUT
    SCAL --> OUT
```

### 6.5.5 Luồng tương tác `generate`/`chat` và pipeline chuyển đổi `quantize`

```mermaid
sequenceDiagram
    actor User as Người dùng
    participant CLI as main.rs
    participant BPE as tokenizer::Bpe
    participant SES as Session
    participant SMP as Sampler

    User->>CLI: Prompt UTF-8 + tuỳ chọn (--threads, --kernel, --template)
    CLI->>BPE: render(ChatML) + bpe.encode(prompt)
    BPE-->>CLI: token IDs
    CLI->>SES: session.prefill(&ids)
    SES-->>CLI: logits cuối prompt
    loop Tối đa max_new_tokens bước
        CLI->>SMP: sample(logits, &recent)
        SMP-->>CLI: next_token
        alt next_token là EOS / <|im_end|>
            CLI-->>User: Dừng sinh
        else Token thường
            CLI->>BPE: decode_one(next_token, &mut pending_utf8)
            BPE-->>User: Chuỗi UTF-8 hợp lệ (không phát sinh U+FFFD)
            CLI->>SES: session.step(next_token)
            SES-->>CLI: logits mới
        end
    end
```

```mermaid
flowchart LR
    HF["HuggingFace Checkpoint (*.safetensors + config.json + tokenizer.json)"] -->|"convert_hf_to_gguf_v0.py (--dtype f16|f32|q8_0|q4_0 --verify)"| GGUF_SRC["File GGUF nguồn (F32 / F16)"]
    GGUF_SRC -->|"engine quantize --type q8_0|q4_0 --verify"| GGUF_Q["File GGUF đích (norm=F32, embd=F16, linear=Q8_0/Q4_0)"]
    GGUF_Q -->|"verify_quantized: đối chiếu header, metadata, shape, mean_cos"| OK["Sẵn sàng chạy generate / chat / bench"]
```

### 6.5.6 Bảng đối chiếu bất biến thiết kế với mã nguồn

| Bất biến thiết kế | Thực thi trong mã nguồn | Test khoá chặt bất biến |
|---|---|---|
| **Zero-copy trọng số** | `GgufFile` giữ `Mmap`; `TensorView<'a>` mượn `&'a [u8]` trực tiếp | `gguf_parse` (`reads_tensor_values_without_copy`) |
| **Đường nóng decode CPU & Grammar 0 heap alloc** | `Scratch`, `KvCache` (`f16`/`q8` + `shift`), `Sampler`, `GrammarMatcher` (`pool`, `dfs_levels`, `allowed_mask`, `tok_buf`) cấp phát 1 lần | `tests/zero_alloc.rs`, `tests/grammar.rs` (`ALLOC_COUNT == 0` với `#[global_allocator]`) |
| **Đường nóng Full-GPU 0 GPU buffer alloc** | Mọi scratch buffer GPU và `UniformRing` cấp phát trước lúc khởi tạo `GpuSession` | `tests/gpu_parity.rs` (`test_gpu_full_decode_zero_buffer_alloc`) |
| **0 crate proc-macro (mặc định) & 0 `unsafe` mới v3/v4** | Chỉ `memmap2` + `half` ở bản mặc định; 0 `unsafe` trong `gpu/`, `json.rs`, `grammar/`, `speculative.rs`, `server/` | `tests/gpu_parity.rs` (`test_cpu_default_build_has_zero_proc_macros`), `cargo tree` |
| **Scalar là chân lý (Oracle-first)** | Mọi kernel `avx2`/`avx512`/`neon` và shader `wgpu` đối chiếu `scalar`/CPU; Speculative lossless hoàn trả phân phối chuẩn | `tests/v1_kernels.rs`, `tests/golden_qwen3.rs`, `tests/quant_quality.rs`, `tests/gpu_parity.rs`, `tests/speculative.rs` |
| **Đa luồng tất định tuyệt đối** | Chia chunk cố định `>= 16` hàng (64 byte), mỗi phần tử `out[o]` tính độc lập; `batched_decode_step` dùng lại `&ThreadPool` | `tests/v1_kernels.rs` (`test_matvec_multithread_bit_exact`, `test_session_multithread_bit_exact`), `tests/continuous_batching.rs` |

---

## 7. Hiệu năng thực đo (`Ryzen 7 7840HS + Radeon 780M`)

Đo bằng binary `--release` (`n_prompt = 512`, `n_gen = 128`, ghi nhận đầy đủ trong [`bench/results.csv`](../bench/results.csv)):

| Model | Cấu hình | Backend / Threads | Prefill | Decode | RSS đỉnh |
|---|---|---|---:|---:|---:|
| `Qwen3-0.6B` | `F16` | 1T / `scalar` (16/16) | 1.5 tok/s | 1.4 tok/s | 1200 MB |
| `Qwen3-0.6B` | `Q4_0` | 8T / `avx2` | 45.6 tok/s | 33.3 tok/s | 730 MB |
| `Qwen3-0.6B` | `Q4_K_M + KV q8` | 8T / `avx512` | 167.4 tok/s | 26.4 tok/s | 474 MB |
| `Qwen3-0.6B` | `Q4_K_M + KV q8` | 8T / `hybrid-vulkan+avx512` | **460.4 tok/s** | 24.5 tok/s | 938 MB |
| `Qwen3-0.6B` | `Q4_K_M + KV q8` | 8T / `wgpu-vulkan` (Full-GPU) | **474.0 tok/s** | **51.5 tok/s** | 977 MB |
| `MiniMind-3` (64M) | `Q4_K_M + KV q8` | 4T / `avx512` | 1161.7 tok/s | **325.6 tok/s** | 54 MB |
| `MiniMind-3` (64M) | `Q4_K_M + KV q8` | 4T / `wgpu-vulkan` (Full-GPU) | **2811.0 tok/s** | 250.5 tok/s | 238 MB |
| `Part A 78M` (tổng hợp) | `Q4_K_M + KV q8` | 4T / `avx512` | 872.0 tok/s | **231.6 tok/s** | 71 MB |
| `Part A 78M` (tổng hợp) | `Q4_K_M + KV q8` | 4T / `hybrid-vulkan+avx512` | **2441.4 tok/s** | 170.7 tok/s | 276 MB |

**Các chỉ số v4 bổ sung:**
- **Grammar `VocabTrie::compute_mask` (`tests/grammar.rs`):** `Part A 78M` (`24k` vocab) đạt trung bình **`0.012 ms/tok`**; `Qwen3-0.6B` (`151k` vocab) đạt trung bình **`6.134 ms/tok`** (`0` cấp phát heap).
- **Continuous Batching & Prefix Cache (`tests/continuous_batching.rs`, `Part A 78M`, 4T CPU):** 4 slot song song đạt **`250.1 tok/s`** so với 1 slot `167.5 tok/s` (**`1.49×`**); Prefix Cache giảm TTFT lượt 2 từ `291.1 ms` xuống **`69.2 ms`** (**`-76.2%`**).
- **Speculative Decoding (`bench`):** `Qwen3-0.6B F16` + draft `Q4_K_M` (8T CPU) đạt `accept_rate = 97.4%` (`K = 8`), `15.3 tok/s` so với standalone F16 `14.5 tok/s`.

---

## 8. Rủi ro và cách né

| Rủi ro | Cách đã xử lý trong mã nguồn |
|---|---|
| Logits lệch âm thầm qua các tầng tối ưu | Golden logit tests (`tests/golden_qwen3.rs`), `tests/v1_kernels.rs`, `tests/quant_quality.rs`, `tests/gpu_parity.rs` |
| Cấp phát heap / GPU ngầm làm giật decode | Đo bằng `#[global_allocator]` (`tests/zero_alloc.rs`, `tests/grammar.rs`) và `test_gpu_full_decode_zero_buffer_alloc` |
| Driver Windows TDR (`LiveKernelEvent 141`) khi prefill GPU dài | Chia chunk `--gpu-prefill-chunk` (`256`, tối đa `512`) và tách slab lớn |
| Nghẽn băng thông / tràn queue trên HTTP server | Cố định `--parallel <= 16`, đọc HTTP header giới hạn dòng (`32 KiB`), tràn `--max-queue` trả `503` |
| Multi-byte tiếng Việt bị vỡ (`U+FFFD`) khi streaming SSE | `StopStreamBuffer` và holdback `<tool_call>` luôn lùi về ranh giới ký tự UTF-8 hợp lệ |

### 8.5 Phạm vi còn ngoài scope sau v0–v4 (`v0.4.0`)

Các hạng mục dưới đây **chưa nằm trong phạm vi `v0.4.0`** (chi tiết từng giới hạn và thông số ngữ cảnh xem tại [`docs/B-engine-manual.md §1–§2`](manual.vi.md)):

| Nhóm | Chưa hỗ trợ ở `v0.4.0` | Định hướng nếu làm tiếp (v5+) |
|---|---|---|
| **Kiến trúc model** | **MoE**, Encoder-Decoder, Vision/Multimodal, `value_length != key_length` | Mở rộng `ModelConfig` & router |
| **GGUF & Quant** | **`Q2_K`, `Q3_K`, `Q5_K`, `IQ1..IQ4`**; chưa tự giải hoán vị `Wq`/`Wk` của mọi GGUF từ `llama.cpp` | Thêm block decode + converter map |
| **Tokenizer & Template** | **SentencePiece / Unigram / BPE-dropout**; **Full Jinja2 template** | Nạp thêm tokenizer model + template engine |
| **KV Cache & Context** | **PagedAttention** khối ảo 16-token; **Flash-Decoding split-K** (`> 32k` ctx); **KV `q8` sub-group** (`v3.1`) | Phân mảnh trang KV + sub-group scale |
| **GPU & Phân tán** | **`cudarc` (CUDA thuần)** / ROCm; **Multi-GPU / Tensor Parallel**; **Multi-node**; **SSD streaming** | Trait backend + multi-device |
| **Server, Adapter, Grammar, Speculative** | **HTTP/2, gRPC, TLS nội tại** (dùng Nginx/Caddy); **Dynamic LoRA**; JSON Schema `pattern`/`maximum`/full `[^...]` Unicode; Speculative chưa gộp batch trong `serve` / chưa gắn `chat` CLI | TLS proxy ở ngoài; mở rộng scheduler & schema compiler |

---

## 9. Bảng kiểm tiến độ

**v0**
- [x] Đọc GGUF header + metadata + tensor F32/F16
- [x] Forward pass (Pre-RMSNorm, RoPE, QK-norm, GQA, SwiGLU) + KV cache + Sampling
- [x] ChatML template + **Test logits trùng PyTorch** (`golden_qwen3.rs`)

**v1**
- [x] Quantize `Q8_0`, `Q4_0` nội tại (`engine quantize --verify`)
- [x] Kernel `AVX2` / `NEON` / `Scalar` + `ThreadPool` tự viết bit-exact đa luồng
- [x] Benchmark đa cấu hình trong `bench/results.csv`

**v2**
- [x] `Q4_K`, `Q4_K_M`, `Q6_K` (+ non-256 fallback) & `AVX-512` VNNI
- [x] Flash-Attention CPU (tiling online softmax `Bk = 64`) & Prefill GEMM (`1..=64`)
- [x] KV cache `f16`/`q8` + `KvMode::Shift` + **0 cấp phát heap** vòng lặp decode

**v3**
- [x] Backend `wgpu` (`Vulkan`/`DX12`/`Metal`, 20 shader `WGSL`) với **Hybrid CPU/GPU mặc định** & Full-GPU
- [x] Chunked prefill (`<= 512`) chống Windows TDR + đồng bộ KV hai chiều + 0 cấp phát GPU decode

**v4 (`0.4.0`)**
- [x] Pure Rust RFC 8259 JSON + HTTP/1.1 + SSE OpenAI server (`engine serve`, `/metrics`, Auth/CORS/Limits)
- [x] Grammar-Constrained Sampling (JSON Schema, GBNF, `VocabTrie`, **0 heap alloc**), Tool Calling `<tool_call>` & Guardrail
- [x] Speculative Decoding lossless (`KvCache::truncate` CPU/GPU, adaptive `K`, residual sampling)
- [x] Continuous Batching (`batched_decode_step` dùng lại `&ThreadPool`) + Prefix Caching + `Dockerfile`

---

## 10. Lịch sử triển khai thực tế

```text
v0 -> GGUF + forward pass chuẩn PyTorch (Qwen3-0.6B golden logits < 1e-4)
v1 -> Q8_0 / Q4_0 + AVX2 / NEON + ThreadPool bit-exact + CLI quantize
v2 -> Q4_K_M / Q6_K + AVX-512 VNNI + Flash-Attention CPU + KV f16/q8/shift + 0-alloc
v3 -> wgpu (20 WGSL shaders) + Hybrid CPU/GPU mặc định + Full-GPU + chunked prefill chống TDR
v4 -> JSON RFC 8259 + HTTP/SSE serve + Grammar VocabTrie + Tool Calling + Speculative + Continuous Batching
```

Bước đọc tiếp theo: xem sổ tay chi tiết thông số, context, giới hạn ngoài scope và hướng dẫn vận hành tại [`docs/B-engine-manual.md`](manual.vi.md).
