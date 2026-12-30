# Spec kỹ thuật — Engine suy luận v0 (Rust)

| Trường | Giá trị |
|---|---|
| Phiên bản tài liệu | 1.0 |
| Trạng thái | Sẵn sàng triển khai |
| Phạm vi | Bản v0 của engine ở `docs/B-engine-suy-luan-rust.md` |
| Nguyên tắc chủ đạo | **Đúng trước, nhanh sau** |

---

## 1. Mục tiêu và phạm vi

### 1.1 Mục tiêu

Xây một chương trình Rust đọc file GGUF, chạy được forward pass của một mô hình
transformer decoder-only, sinh văn bản và **cho ra logits trùng khớp với PyTorch**.

v0 là **bản tham chiếu đúng đắn** (correctness reference). Mọi tối ưu ở v1/v2 sẽ được
đo so với v0. Nếu v0 sai, toàn bộ các bản sau đều vô nghĩa.

### 1.2 Phạm vi kỹ thuật

| Hạng mục | v0 hỗ trợ |
|---|---|
| Định dạng file | GGUF v2/v3 |
| Kiểu tensor | F32, F16 |
| Kiến trúc | LLaMA-style decoder-only: Pre-Norm, RMSNorm, SwiGLU, RoPE, GQA |
| QK-norm | Có (tuỳ chọn theo metadata) |
| Tokenizer | BPE byte-level (GPT-2 style) |
| Chat template | ChatML / `<|im_start|>` — viết cứng, không dùng Jinja |
| Suy luận | Prefill + decode tuần tự, KV cache f32 |
| Sampling | greedy, temperature, top-k, top-p, repetition penalty |
| Nền tảng | Linux x86_64 + Windows x86_64 (cùng code, `cfg` khi cần) |
| Luồng | Đơn luồng |

### 1.3 Mô hình dùng để kiểm chứng

| Mô hình | Vai trò | Vì sao |
|---|---|---|
| `Qwen3-0.6B` | nghiệm thu chính | có QK-norm, `head_dim=128 ≠ d/n_heads`, tie embedding |
| `MiniMind-3` (64M) | nghiệm thu phụ | kiến trúc đích của Phần A, rất nhẹ để test nhanh |
| một model LLaMA-style không QK-norm | kiểm tra cờ cấu hình | đảm bảo không hardcode |

---

## 2. Không nằm trong phạm vi (non-goals)

Ghi rõ để tránh phình scope:

| Không làm ở v0 | Lý do / chuyển sang |
|---|---|
| Lượng tử hoá (Q4/Q8) | v1 |
| SIMD (AVX2/NEON) | v1 |
| Đa luồng | v1 |
| GPU | v3 |
| MoE | sau, khi model đích cần |
| Jinja2 template đầy đủ | v4; v0 chỉ ChatML |
| Tokenizer SentencePiece / BPE-dropout | v1.5 |
| Tương thích 100% với GGUF do `llama.cpp` tạo | chỉ hỗ trợ GGUF do converter riêng của ta tạo (mục 5) |
| Speculative decoding, grammar-constrained | v4 |
| Continuous batching, server HTTP | v4 |
| Tối ưu SSD / streaming layer | không cần với model ≤ 300M |
| Large pages, NUMA pinning | v2 |

> Quyết định quan trọng: **v0 không cố tương thích với GGUF của llama.cpp.**
> Lý do ở mục 5.2.

---

## 3. Sản phẩm bàn giao

| # | Sản phẩm | Đường dẫn |
|---|---|---|
| D1 | Crate Rust chạy được | `engine/` |
| D2 | Script chuyển đổi HF → GGUF (bản của ta) | `tools/convert_hf_to_gguf_v0.py` |
| D3 | Script sinh golden logits | `tools/make_golden.py` |
| D4 | Golden fixtures | `tests/fixtures/golden/` |
| D5 | Bộ test tự động | `tests/` |
| D6 | Script benchmark | `tools/bench.sh`, `tools/bench.ps1` |
| D7 | README hướng dẫn chạy | `engine/README.md` |

---

## 4. Kiến trúc tổng thể

### 4.1 Luồng dữ liệu

```
             ┌──────────────┐
  .gguf ───▶ │ GgufFile     │  mmap, parse header + metadata + tensor info
             └──────┬───────┘
                    │ TensorView (zero-copy)
             ┌──────▼───────┐
             │ ModelConfig  │  đọc từ metadata
             └──────┬───────┘
                    │
             ┌──────▼───────┐
             │ Weights      │  ánh xạ tên tensor → LayerWeights
             └──────┬───────┘
                    │
  prompt ──▶ Tokenizer ──▶ Vec<u32>
                    │
             ┌──────▼───────┐
             │ Model::forward│  prefill (N token) → logits
             └──────┬───────┘
                    │
             ┌──────▼───────┐
             │ Sampler       │  logits → token_id
             └──────┬───────┘
                    │  lặp decode
                    ▼
                 detokenize → stdout
```

### 4.2 Nguyên tắc kiến trúc

1. **Zero-copy trọng số.** `mmap` file, `TensorView` chỉ là `&[u8]` + metadata. Không
   `Vec<f32>` toàn bộ model (trừ khi `--preload` để đo).
2. **Toán hạng luôn f32.** Trọng số f16 được chuyển sang f32 khi tính. Không dùng
   f16 accumulation ở v0.
3. **Không cấp phát trong vòng lặp decode.** Mọi buffer nằm trong `Scratch`.
4. **Hàm thuần, dễ test.** `matvec`, `rmsnorm`, `rope`, `softmax` là hàm tự do nhận
   slice, không phụ thuộc struct.
5. **Chỗ nào v1 sẽ thay, đánh dấu rõ.** `matvec` là điểm thay thế duy nhất khi thêm
   SIMD/lượng tử.

---

## 5. Định dạng đầu vào

### 5.1 GGUF cần đọc

```
offset 0 : b"GGUF"
offset 4 : u32 version           (2 hoặc 3)
offset 8 : u64 tensor_count      (v1 là u32 — từ chối nếu gặp v1)
offset 16: u64 metadata_kv_count
tiếp theo: metadata_kv_count × cặp (string key, value)
tiếp theo: tensor_count × TensorInfo
tiếp theo: padding tới bội số của alignment (mặc định 32)
tiếp theo: vùng dữ liệu tensor
```

`string` = `u64 len` + `len byte` UTF-8 (không có ký tự kết thúc).

`value_type`:

| Mã | Kiểu | Mã | Kiểu |
|---|---|---|---|
| 0 | UINT8 | 7 | BOOL |
| 1 | INT8 | 8 | STRING |
| 2 | UINT16 | 9 | ARRAY (u32 elem_type + u64 len + phần tử) |
| 3 | INT16 | 10 | UINT64 |
| 4 | UINT32 | 11 | INT64 |
| 5 | INT32 | 12 | FLOAT64 |
| 6 | FLOAT32 | | |

`TensorInfo`:

```
name    : string
n_dims  : u32
dims    : u64 × n_dims          ← thứ tự GGML: ne[0] là chiều biến thiên nhanh nhất
type    : u32                   (ggml type)
offset  : u64                   (tương đối so với đầu vùng dữ liệu)
```

**Bẫy quan trọng:** GGML ghi chiều **ngược** với PyTorch. Một trọng số tuyến tính
`W` có shape PyTorch `(out_features, in_features)` sẽ được ghi là
`dims = [in_features, out_features]`. Nhờ vậy **bố cục bộ nhớ vẫn giống PyTorch
(row-major, mỗi hàng là một `out` neuron)** và chỉ cần đảo lại khi đọc.

### 5.2 Vì sao dùng converter riêng, không dùng của llama.cpp

`convert_hf_to_gguf.py` của llama.cpp có thể **hoán vị (permute)** trọng số `q`/`k`
cho một số kiến trúc, kèm quy ước RoPE khác với HuggingFace. Nếu không biết chính xác
nó làm gì, logits sẽ lệch và rất khó truy.

Quyết định: **tự viết converter, lưu tensor nguyên trạng, không hoán vị.**
Đổi lại:

- v0 khớp tuyệt đối với `transformers` (thứ ta dùng làm oracle).
- Không đọc được GGUF của llama.cpp ngay → chấp nhận, ghi vào non-goals.
- v1 có thể thêm cờ `--llamacpp-layout` để hỗ trợ ngược.

### 5.3 Metadata bắt buộc

| Key | Kiểu | Ghi chú |
|---|---|---|
| `general.architecture` | string | `llama`, `qwen2`, `qwen3`, `minimind` |
| `{arch}.block_count` | u32 | số khối |
| `{arch}.embedding_length` | u32 | `d_model` |
| `{arch}.feed_forward_length` | u32 | `I` |
| `{arch}.attention.head_count` | u32 | số đầu q |
| `{arch}.attention.head_count_kv` | u32 | số đầu kv (có thể thiếu → = head_count) |
| `{arch}.attention.key_length` | u32 | **tuỳ chọn nhưng ưu tiên**; thiếu thì `d/n_heads` |
| `{arch}.attention.layer_norm_rms_epsilon` | f32 | mặc định 1e-5 |
| `{arch}.rope.freq_base` | f32 | mặc định 10000.0 |
| `{arch}.rope.dimension_count` | u32 | mặc định = head_dim |
| `{arch}.context_length` | u32 | chỉ để kiểm tra |
| `{arch}.attention.qk_norm` | bool | cờ riêng của ta, bật QK-norm |
| `{arch}.tie_word_embeddings` | bool | thiếu `output.weight` thì suy ra từ đây |
| `tokenizer.ggml.model` | string | phải là `gpt2` |
| `tokenizer.ggml.tokens` | array\<string\> | bảng từ |
| `tokenizer.ggml.merges` | array\<string\> | `"a b"` theo thứ tự ưu tiên |
| `tokenizer.ggml.token_type` | array\<i32\> | 1=normal, 2=unknown, 3=control, 4=user_defined, 5=unused, 6=byte |
| `tokenizer.ggml.bos_token_id` | u32 | |
| `tokenizer.ggml.eos_token_id` | u32 | |
| `tokenizer.chat_template` | string | chỉ đọc để log, v0 không render |

### 5.4 Tên tensor

| Tên GGUF | Shape (PyTorch) | Ghi chú |
|---|---|---|
| `token_embd.weight` | `[vocab, d]` | |
| `output_norm.weight` | `[d]` | |
| `output.weight` | `[vocab, d]` | thiếu → dùng `token_embd` |
| `blk.{i}.attn_norm.weight` | `[d]` | |
| `blk.{i}.attn_q.weight` | `[n_heads*head_dim, d]` | |
| `blk.{i}.attn_k.weight` | `[n_kv*head_dim, d]` | |
| `blk.{i}.attn_v.weight` | `[n_kv*head_dim, d]` | |
| `blk.{i}.attn_output.weight` | `[d, n_heads*head_dim]` | |
| `blk.{i}.attn_q_norm.weight` | `[head_dim]` | chỉ khi QK-norm |
| `blk.{i}.attn_k_norm.weight` | `[head_dim]` | chỉ khi QK-norm |
| `blk.{i}.ffn_norm.weight` | `[d]` | |
| `blk.{i}.ffn_gate.weight` | `[I, d]` | |
| `blk.{i}.ffn_up.weight` | `[I, d]` | |
| `blk.{i}.ffn_down.weight` | `[d, I]` | |

Thiếu tensor bắt buộc → lỗi `MissingTensor { name }`, không được panic.

### 5.5 Script converter (D4)

```
python tools/convert_hf_to_gguf_v0.py \
    --model Qwen/Qwen3-0.6B \
    --out models/qwen3-0.6b-f16.gguf \
    --dtype f16
```

Yêu cầu:

- Đọc `config.json` của HF, ánh xạ sang metadata ở mục 5.3
- Ghi tensor **nguyên trạng**, không hoán vị, không transpose
- Hỗ trợ `f32` và `f16`
- Xử lý `tie_word_embeddings`: không ghi `output.weight` nếu trùng
- In ra bảng kiểm: số tensor, tổng byte, mọi key metadata
- Có `--verify`: đọc lại file vừa ghi, so byte với bản gốc

---

## 6. Cấu trúc crate

```
engine/
├── Cargo.toml
├── README.md
└── src/
    ├── main.rs              # CLI, exit code
    ├── lib.rs               # re-export
    ├── error.rs             # AppError, Result
    ├── gguf/
    │   ├── mod.rs
    │   ├── reader.rs        # parse header, metadata
    │   ├── value.rs         # MetadataValue
    │   ├── tensor.rs        # TensorInfo, TensorView, f16→f32
    │   └── types.rs         # GgmlType, ValueType
    ├── tokenizer/
    │   ├── mod.rs
    │   ├── bpe.rs           # merges, ranks
    │   ├── bytes.rs         # byte ↔ unicode mapping
    │   ├── pretok.rs        # tách sơ bộ bằng regex
    │   └── template.rs      # ChatML
    ├── model/
    │   ├── mod.rs
    │   ├── config.rs        # ModelConfig::from_metadata
    │   ├── weights.rs       # ánh xạ tên tensor
    │   ├── layer.rs         # attention, mlp
    │   ├── forward.rs       # vòng lặp chính
    │   └── scratch.rs       # buffer tái dùng
    ├── ops/
    │   ├── mod.rs
    │   ├── matvec.rs        # ← điểm thay thế khi thêm SIMD
    │   ├── norm.rs          # rmsnorm
    │   ├── rope.rs
    │   ├── softmax.rs
    │   └── silu.rs
    ├── kv_cache.rs
    ├── sampler.rs
    └── bench.rs
```

### 6.1 Phụ thuộc

**Đã chốt sau khi dựng M1 — engine giữ 0 crate proc-macro.**

| Crate | Phiên bản | Mục đích |
|---|---|---|
| `memmap2` | 0.9 | mmap file GGUF |
| `half` | 2.4 | f16 → f32 |

`dev-dependencies`: `half` (test tích hợp dựng file GGUF tổng hợp).

Những thứ **cố ý không dùng** và lý do:

| Không dùng | Thay bằng | Lý do |
|---|---|---|
| `thiserror` | `impl Display` + `impl Error` viết tay (~40 dòng) | proc-macro cần linker để build; bỏ đi thì `cargo check` chạy được trên máy chưa có MSVC linker |
| `clap` | parse `std::env::args()` thủ công | 4 cờ + 4 lệnh không đáng kéo cả `syn`/`quote` |
| `anyhow` | `AppError` duy nhất | đã có kiểu lỗi đủ tốt, thêm crate là thừa |
| `bytemuck` | `f32::from_le_bytes` thủ công | 3 dòng, không cần crate |
| `fancy-regex` | `tokenizer/pretok.rs` viết tay đúng biểu thức GPT-2 | regex engine nặng hơn cả tokenizer; viết tay còn nhanh hơn trên chuỗi ngắn |
| `tracing` | `--verbose` + `eprintln!` | v0 chưa cần log có cấu trúc |
| `rand_chacha` | (M3) `ChaCha8` tự viết hoặc `getrandom` | quyết định ở M3 |

Hệ quả thực tế: **`cargo check` và `cargo clippy` chạy được ngay cả khi máy chưa
cài Windows SDK**, vì không có build script hay proc-macro nào cần link. Chỉ
`cargo build`/`cargo test` (ra binary) mới cần linker.

Yêu cầu toolchain: **Rust ≥ 1.80**, ghim bằng `engine/rust-toolchain.toml`.
Trên Windows cần MSVC linker + Windows SDK (thành phần *Windows 10/11 SDK* của
Visual Studio Build Tools).

---

## 7. Kiểu dữ liệu và API công khai

### 7.1 Đọc GGUF

```rust
pub struct GgufFile {
    mmap: Mmap,
    pub metadata: Metadata,
    pub tensors: HashMap<String, TensorInfo>,
    data_start: usize,
    alignment: usize,
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self>;
    pub fn tensor(&self, name: &str) -> Result<TensorView<'_>>;
    pub fn has_tensor(&self, name: &str) -> bool;
}

pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<usize>,     // đã đảo về thứ tự PyTorch
    pub ty: GgmlType,
    pub offset: usize,        // tuyệt đối trong mmap
}

pub struct TensorView<'a> {
    pub data: &'a [u8],
    pub dims: &'a [usize],
    pub ty: GgmlType,
}

impl<'a> TensorView<'a> {
    /// shape theo thứ tự PyTorch
    pub fn shape(&self) -> &[usize];
    /// copy một hàng ra Vec<f32>
    pub fn row_f32(&self, i: usize) -> Result<Vec<f32>>;
    /// giải nén toàn bộ (chỉ dùng cho tensor nhỏ như norm weight)
    pub fn to_f32(&self) -> Result<Vec<f32>>;
    /// độ dài một hàng tính theo byte
    pub fn row_bytes(&self) -> usize;
}

pub enum GgmlType { F32, F16 }
pub enum MetadataValue {
    U8(u8), I8(i8), U16(u16), I16(i16), U32(u32), I32(i32),
    F32(f32), Bool(bool), String(String), Array(Vec<MetadataValue>),
    U64(u64), I64(i64), F64(f64),
}
```

**Bất biến:**

- `dims` luôn đảo về thứ tự PyTorch ngay khi parse; phần còn lại của code không
  bao giờ thấy thứ tự GGML.
- `TensorView` không copy dữ liệu.
- Mọi phép đọc có kiểm tra biên, trả `Result`, không panic.

### 7.2 Cấu hình

```rust
pub struct ModelConfig {
    pub arch: String,
    pub n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,       // ưu tiên key_length
    pub ffn_len: usize,
    pub vocab: usize,
    pub n_ctx: usize,
    pub rope_theta: f32,
    pub rope_dim: usize,
    pub rms_eps: f32,
    pub has_qk_norm: bool,
    pub tie_embeddings: bool,
}

impl ModelConfig {
    pub fn from_metadata(m: &Metadata) -> Result<Self>;
    /// kiểm tra chéo: n_heads*head_dim, chia hết, kv <= heads, ...
    pub fn validate(&self) -> Result<()>;
}
```

**Kiểm tra bắt buộc trong `validate()`:**

- `n_heads * head_dim` khớp shape `attn_q.weight` (dòng)
- `n_heads % n_kv_heads == 0`
- `d_model` khớp shape `attn_norm.weight`
- `ffn_len` khớp shape `ffn_gate.weight`
- `vocab` khớp shape `token_embd.weight`

### 7.3 Mô hình

```rust
pub struct Weights {
    pub token_embd: TensorView<'static>,   // thực tế là 'a gắn với GgufFile
    pub output_norm: Vec<f32>,
    pub output: TensorView<'static>,
    pub layers: Vec<LayerWeights>,
}

pub struct LayerWeights {
    pub attn_norm: Vec<f32>,
    pub wq: TensorView<'static>,
    pub wk: TensorView<'static>,
    pub wv: TensorView<'static>,
    pub wo: TensorView<'static>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub w_gate: TensorView<'static>,
    pub w_up: TensorView<'static>,
    pub w_down: TensorView<'static>,
}

pub struct Model<'a> {
    pub cfg: ModelConfig,
    pub w: Weights<'a>,
    pub kv: KvCache,
    scratch: Scratch,
}

impl<'a> Model<'a> {
    pub fn load(gguf: &'a GgufFile) -> Result<Self>;
    /// nạp token tại các vị trí start_pos.., trả logits của vị trí cuối
    pub fn forward(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<f32>>;
    /// như trên nhưng trả logits mọi vị trí (dùng cho test)
    pub fn forward_all(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<Vec<f32>>>;
    pub fn reset(&mut self);
}
```

### 7.4 Tham số tính toán

Mọi hàm trong `ops` là hàm tự do, nhận slice:

```rust
pub fn matvec(w: &TensorView, x: &[f32], out: &mut [f32]) -> Result<()>;
pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]);
pub fn rope_inplace(v: &mut [f32], pos: usize, head_dim: usize, theta: f32, rope_dim: usize);
pub fn softmax_inplace(x: &mut [f32]);
pub fn silu(x: f32) -> f32;
```

---

## 8. Tokenizer BPE

### 8.1 Ánh xạ byte → ký tự

Chuẩn GPT-2:

```
33..=126, 161..=172, 174..=255  →  giữ nguyên ký tự Unicode tương ứng
còn lại (0..=32, 127..=160, 173) →  U+0100 + b
```

Bảng này phải là hằng số, sinh một lần bằng `LazyLock`.

### 8.2 Tách sơ bộ (pre-tokenization)

Dùng đúng biểu thức của GPT-2, không tự chế:

```
'(?:s|t|re|ve|m|ll|d)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
```

Thứ tự thử các nhánh **phải đúng như trên** (`\s+(?!\S)` đứng trước `\s+`), nếu
không khoảng trắng sẽ bị tách khác so với lúc train tokenizer.

Cài đặt: **không dùng crate `regex`** — `tokenizer/pretok.rs` viết tay đúng thứ
tự nhánh trên (xem mục 6.1). Regex engine tổng quát nặng hơn cả tokenizer và
chậm hơn trên chuỗi ngắn.

### 8.3 Ghép cặp (BPE merge)

```rust
pub struct Bpe {
    ranks: HashMap<(u32, u32), u32>,   // (id trái, id phải) → thứ hạng
    vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    byte_map: [char; 256],
    byte_decoder: HashMap<char, u8>,
    special: HashMap<String, u32>,
    pub bos: u32,
    pub eos: u32,
}

impl Bpe {
    pub fn encode(&self, text: &str) -> Vec<u32>;
    pub fn decode(&self, ids: &[u32]) -> String;
}
```

Thuật toán `encode`:

1. Tách text theo mục 8.2
2. Với mỗi mảnh: đổi chuỗi → dãy symbol id (tra `token_to_id`); ký tự không có
   trong bảng → dùng id của byte tương ứng
3. Lặp: tìm cặp liền kề có `ranks` nhỏ nhất, gộp; dừng khi không còn cặp
4. Nối id các mảnh, chèn thêm token đặc biệt nếu chuỗi chứa chúng

**Tối ưu tối thiểu (v0 vẫn phải làm):**

- Duyệt cặp bằng vòng lặp tuyến tính; với văn bản ngắn (< 1k token) là đủ.
- Cache kết quả cho các mảnh lặp lại bằng `HashMap<String, Vec<u32>>` có giới hạn
  10.000 phần tử. Không cache thì prefill chậm bất thường.

### 8.4 Token đặc biệt

- Đọc từ `tokenizer.ggml.token_type`: type 3 (control) và 4 (user_defined) là đặc biệt
- Khi encode: quét chuỗi, tách tại vị trí xuất hiện token đặc biệt **trước** khi BPE
- `<|im_start|>`, `<|im_end|>`, `<|endoftext|>` là bắt buộc phải nhận đúng

### 8.5 Kiểm thử

| Test | Điều kiện đạt |
|---|---|
| `test_byte_roundtrip` | `decode(encode(s)) == s` với 256 byte |
| `test_vi_roundtrip` | 1.000 câu tiếng Việt có dấu, round-trip đúng 100% |
| `test_special` | `<|im_start|>assistant` → 2 token, không bị tách |
| `test_match_ref` | id trùng `transformers` trên 200 câu (so từng phần tử) |

---

## 9. Forward pass — đặc tả toán học chính xác

Ký hiệu: `d = d_model`, `H = n_heads`, `Hkv = n_kv_heads`, `D = head_dim`,
`I = ffn_len`, `G = H / Hkv`.

### 9.1 Chuẩn hoá

```
rmsnorm(x, w) = w ⊙ x / sqrt(mean(x²) + eps)
```

Toàn bộ tính bằng f32. `mean` trên `d` hoặc trên `D` (với QK-norm).

### 9.2 Vị trí (RoPE)

Quy ước của spec này: **half-split**, giống HuggingFace LLaMA/Qwen.

```
Với pos và cặp i trong [0, rope_dim/2):
    freq_i  = pos * theta^(-2i / rope_dim)
    cos_i   = cos(freq_i);  sin_i = sin(freq_i)
    a = x[i];  b = x[i + rope_dim/2]
    x[i]              = a*cos_i - b*sin_i
    x[i + rope_dim/2] = b*cos_i + a*sin_i
```

Áp dụng cho `q` và `k`, trên từng đầu, trước khi đưa vào attention.

> Ghi chú kỹ thuật: đây là quy ước "rotate_half" của HF. Nếu trọng số đến từ GGUF
> của llama.cpp, cần hoán vị trước — lý do ta dùng converter riêng (mục 5.2).

### 9.3 Attention

```
h  = rmsnorm(x, attn_norm, eps)
q  = Wq · h                       # [H·D]
k  = Wk · h                       # [Hkv·D]
v  = Wv · h                       # [Hkv·D]

chia đầu: q[h, j], k[g, j], v[g, j]

nếu có QK-norm:
    q[h, :] = rmsnorm(q[h, :], q_norm, eps)
    k[g, :] = rmsnorm(k[g, :], k_norm, eps)

rope(q, k, pos)

ghi k, v vào KV cache tại vị trí pos

với mỗi đầu h:
    g = h / G
    s[j] = (q[h] · K[g, j]) / sqrt(D)   với j = 0..=pos
    p = softmax(s[:pos+1])
    o[h] = Σ_j p[j] · V[g, j]

out = Wo · concat(o[0..H])
x = x + out
```

### 9.4 MLP (SwiGLU)

```
h2 = rmsnorm(x, ffn_norm, eps)
x  = x + Wdown · ( silu(Wgate · h2) ⊙ (Wup · h2) )
```

`silu(x) = x * sigmoid(x)`.

### 9.5 Đầu ra

```
x_final = rmsnorm(x, output_norm, eps)
logits  = Wout · x_final          # [vocab]
```

Nếu không có `output.weight` và `tie_embeddings` → `Wout = token_embd`.

### 9.6 Bố cục ma trận

Tất cả `matvec` dùng layout **row-major `[out, in]`** khớp PyTorch:

```
out[o] = Σ_i W[o, i] · x[i]
```

Đây là hợp đồng duy nhất giữa `ops` và `model`. v1 có thể đổi bên trong
`matvec` mà không ảnh hưởng nơi gọi.

---

## 10. KV cache

### 10.1 Bố cục

```
K, V: Vec<f32>  độ dài = n_layers * n_ctx * n_kv_heads * head_dim
        chỉ số = ((layer * n_ctx) + pos) * (n_kv_heads * head_dim) + (g * head_dim + j)
```

Cấp phát **một lần** trong `Model::load`, kích thước theo `--ctx-size`
(mặc định 2048, giới hạn bởi `{arch}.context_length`).

### 10.2 API

```rust
pub struct KvCache {
    k: Vec<f32>,
    v: Vec<f32>,
    pub len: usize,
    n_layers: usize,
    n_ctx: usize,
    kv_width: usize,   // n_kv_heads * head_dim
}

impl KvCache {
    pub fn new(cfg: &ModelConfig, n_ctx: usize) -> Self;
    pub fn append(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]);
    pub fn k(&self, layer: usize, g: usize) -> &[f32];   // [len * head_dim], stride
    pub fn v(&self, layer: usize, g: usize) -> &[f32];
    pub fn reset(&mut self) { self.len = 0; }
    pub fn bytes(&self) -> usize;
}
```

### 10.3 Ràng buộc

- `pos` phải bằng `self.len` khi prefill/decode tuần tự; lệch → lỗi `KvPosMismatch`.
- `pos >= n_ctx` → lỗi `ContextOverflow`, in ra gợi ý tăng `--ctx-size`.
- Không dùng ring buffer ở v0 (đơn giản trước); chỉ cần `reset()` cho hội thoại mới.
- Ước lượng RAM cho Qwen3-0.6B, `n_ctx=2048`:
  `2 × 28 × 2048 × 8 × 128 × 4 byte ≈ 235 MB`. Ghi con số này vào README.

---

## 11. Sampling

### 11.1 Cấu hình

```rust
pub struct SamplerConfig {
    pub temperature: f32,        // 0.0 = greedy
    pub top_k: usize,            // 0 = tắt
    pub top_p: f32,              // 1.0 = tắt
    pub repetition_penalty: f32, // 1.0 = tắt
    pub rep_window: usize,       // 64 mặc định
    pub seed: u64,
}
```

Giá trị mặc định (khớp thực dụng cho chat): `temperature=0.8`, `top_k=40`,
`top_p=0.9`, `repetition_penalty=1.05`, `seed=42`.

### 11.2 Thứ tự áp dụng (bắt buộc, không đảo)

```
1. logits /= temperature           (temperature > 0)
2. repetition penalty trên cửa sổ cuối
3. top-k
4. top-p
5. softmax
6. multinomial (hoặc argmax nếu temperature == 0)
```

Đảo thứ tự sẽ cho kết quả khác đáng kể và không tái lập được.

### 11.3 Công thức

**Repetition penalty** — với mọi `t` trong `last N` token đã sinh:

```
logit[t] = logit[t] / penalty   nếu logit[t] > 0
logit[t] = logit[t] * penalty   nếu logit[t] <= 0
```

**Top-k:** giữ `k` giá trị lớn nhất, còn lại `-inf`.

**Top-p:** sắp xếp giảm dần, cộng dồn softmax, cắt sau phần tử đầu tiên vượt `p`;
**luôn giữ ít nhất 1 token**.

**Greedy:** `temperature == 0.0` → bỏ qua 2–5, lấy `argmax`. Phải cho kết quả
**hoàn toàn tất định**, dùng làm test.

### 11.4 RNG

Dùng `rand_chacha::ChaCha20Rng::seed_from_u64(seed)`. Cùng seed + cùng prompt +
cùng tham số → cùng output, trên mọi nền tảng. Đây là yêu cầu kiểm thử.

---

## 12. Giao diện dòng lệnh

### 12.1 Lệnh

```
engine chat     --model <path.gguf> [tuỳ chọn]
engine generate --model <path.gguf> --prompt <string> [tuỳ chọn]
engine inspect  --model <path.gguf>
engine bench    --model <path.gguf> [--tokens 128]
```

### 12.2 Tuỳ chọn chung

| Cờ | Mặc định | Ý nghĩa |
|---|---|---|
| `--model` | (bắt buộc) | đường dẫn GGUF |
| `--ctx-size` | 2048 | số vị trí KV cache |
| `--max-new-tokens` | 256 | số token sinh tối đa |
| `--temperature` | 0.8 | 0 = greedy |
| `--top-k` | 40 | |
| `--top-p` | 0.9 | |
| `--repeat-penalty` | 1.05 | |
| `--seed` | 42 | |
| `--threads` | 1 | v0 chỉ hỗ trợ 1; >1 → cảnh báo "chưa hỗ trợ" |
| `--system` | "" | prompt hệ thống |
| `--template` | `chatml` | `chatml` \| `chatml-think` \| `none` |
| `--stream` | bật | in từng token |
| `--verbose` | tắt | log metadata, thời gian từng giai đoạn |
| `--logits-out` | — | ghi logits thô ra file (cho test) |

### 12.3 Hành vi

**`chat`**: đọc stdin theo lượt, giữ KV cache giữa các lượt, `/reset` để xoá,
`/exit` để thoát. Ctrl+C thoát sạch (không panic).

**`generate`**: một lượt, in ra stdout, thoát.

**`inspect`**: in bảng metadata + danh sách tensor + ước lượng RAM. Dùng để debug
converter. Không nạp trọng số vào tính toán.

**`bench`**: chạy prefill với prompt cố định 512 token, decode 128 token, in:

```
prefill:   512 tok in 3.42 s  →  149.7 tok/s
decode:    128 tok in 2.10 s  →   61.0 tok/s
first tok: 0.41 s
rss peak:  812 MB
kv cache:  235 MB
```

### 12.4 Mã thoát

| Mã | Ý nghĩa |
|---|---|
| 0 | thành công |
| 1 | lỗi chung |
| 2 | tham số CLI sai |
| 3 | không mở được file / GGUF hỏng |
| 4 | metadata thiếu hoặc không hợp lệ |
| 5 | tensor thiếu hoặc shape sai |
| 6 | tràn ngữ cảnh |

---

## 13. Xử lý lỗi và log

### 13.1 Kiểu lỗi

```rust
// Không proc-macro: Display/Error viết tay (xem mục 6.1).
pub enum AppError {
    Io { path: String, source: std::io::Error },
    BadGguf(String),
    UnsupportedVersion(u32),
    MissingMetadata(String),
    BadMetadataType(String),
    MissingTensor(String),
    ShapeMismatch { tensor: String, expected: Vec<usize>, got: Vec<usize> },
    UnsupportedTensorType(u32),
    ContextOverflow { pos: usize, ctx: usize },
    Tokenizer(String),
    Cli(String),
    Unsupported(String),
}
```

**Quy tắc:**

- Không `unwrap()` / `expect()` ngoài test và hằng số đã chứng minh.
- Không `panic!` trên input người dùng.
- Mọi thông báo lỗi phải nêu **tên tensor / key / đường dẫn** cụ thể.
- Lỗi shape phải in cả hai phía để dễ truy.

### 13.2 Log

Dùng `tracing`. Mức mặc định `warn`. `--verbose` → `debug`.
Các mốc cần log ở mức `debug`:

```
gguf: mở <path>, <n> tensor, <bytes> MB
config: <arch> L=<n> d=<d> H=<h> Hkv=<hkv> D=<D> I=<I>
load: <ms> ms
prefill: <n> token, <ms> ms
decode: token <i> @ <ms>
```

---

## 14. Kiểm thử và tiêu chí nghiệm thu

### 14.1 Test đơn vị

| Tên | Kiểm tra |
|---|---|
| `test_gguf_header` | parse đúng file mẫu tối thiểu 3 tensor |
| `test_dims_reversed` | `dims` sau parse khớp shape PyTorch |
| `test_f16_to_f32` | 1.000 giá trị ngẫu nhiên, sai số 0 |
| `test_rmsnorm` | so với công thức viết tay |
| `test_rope` | so với bảng giá trị tính bằng Python, sai số < 1e-6 |
| `test_softmax` | tổng = 1, ổn định với giá trị lớn |
| `test_silu` | so với bảng |
| `test_matvec_f32` | so với numpy, sai số < 1e-5 |
| `test_bpe_roundtrip` | 1.000 câu tiếng Việt |
| `test_bpe_match` | id trùng `transformers` |
| `test_sampler_greedy` | tất định |
| `test_sampler_seed` | cùng seed → cùng dãy |

### 14.2 Test tích hợp — golden logits

Quy trình:

1. `tools/make_golden.py` chạy `transformers`, lưu:
   - `tokens.json`: danh sách id đầu vào
   - `logits_<model>_<pos>.bin`: mảng f32 little-endian
   - `meta.json`: shape, tên model, dtype, revision
2. Test Rust đọc, chạy `forward_all`, so từng phần tử.

**Ngưỡng nghiệm thu:**

| Model | Vị trí so | Ngưỡng sai số tuyệt đối tối đa | Ngưỡng tương đối |
|---|---|---|---|
| Qwen3-0.6B (f32) | last + 3 vị trí giữa | `1e-4` | `1e-5` |
| Qwen3-0.6B (f16) | last | `5e-3` | `1e-4` |
| MiniMind-3 (f32) | last | `1e-4` | `1e-5` |

Nếu vượt ngưỡng: **dừng lại**, không tối ưu. Dùng bảng triệu chứng ở
`docs/B-engine-suy-luan-rust.md` mục 5.2.

### 14.3 Test sinh văn bản

| Test | Điều kiện đạt |
|---|---|
| greedy determinism | 2 lần chạy cho ra chuỗi giống hệt |
| seed reproducibility | cùng seed → giống hệt, khác seed → khác |
| EOS stop | dừng đúng token, không sinh quá `max_new_tokens` |
| chat multi-turn | lượt 2 dùng đúng KV cache, không lặp lại lượt 1 |
| Vietnamese output | prompt tiếng Việt → không có ký tự thay thế U+FFFD |

### 14.4 Tiêu chí nghiệm thu v0 (Definition of Done)

- [ ] `engine inspect` chạy đúng trên Qwen3-0.6B và MiniMind-3
- [ ] Logits khớp ngưỡng ở mục 14.2 cho cả hai model
- [ ] `chat` giữ được 5 lượt hội thoại, không tràn ngữ cảnh
- [ ] Greedy tất định, seed tái lập
- [ ] Không panic với 20 trường hợp đầu vào hỏng (file cắt cụt, tensor thiếu,
      metadata sai kiểu, ctx quá nhỏ, prompt rỗng, UTF-8 hỏng)
- [ ] `cargo clippy -- -D warnings` sạch
- [ ] `cargo test` xanh, không test nào bị `#[ignore]`
- [ ] RSS đỉnh < kích thước file + KV cache + 300 MB
- [ ] README có lệnh chạy lại từ đầu trên máy trắng

---

## 15. Hiệu năng mục tiêu của v0

v0 **không tối ưu**, nhưng phải đủ dùng để không ai phải chờ.

| Model | Máy | Decode tối thiểu | Ghi chú |
|---|---|---|---|
| MiniMind-3 (64M) | 4 nhân, f32 | ≥ 15 tok/s | mục tiêu chính của Phần A |
| Qwen3-0.6B | 4 nhân, f16 | ≥ 2 tok/s | chỉ để kiểm chứng |
| Qwen3-0.6B | 4 nhân, f32 | ≥ 1 tok/s | chấp nhận chậm |

Nếu thấp hơn: kiểm tra theo thứ tự

1. Có đang copy trọng số mỗi token không? (`TensorView` phải zero-copy)
2. Có cấp phát trong vòng lặp decode không?
3. `matvec` có bị `Vec` tạm cho từng hàng không?
4. Build có `--release` không?

> Không dùng `cargo run` để đo. Luôn `cargo build --release` rồi chạy binary.

---

## 16. Phân rã công việc

| # | Công việc | Ước lượng | Phụ thuộc |
|---|---|---|---|
| 1 | Khung crate + `error.rs` + CLI `inspect` rỗng | 2 h | — |
| 2 | Parse GGUF header + metadata (đủ 13 kiểu) | 6 h | 1 |
| 3 | `TensorView`, f16→f32, kiểm tra shape | 4 h | 2 |
| 4 | Converter Python + `--verify` | 6 h | — |
| 5 | Tokenizer: byte map, pre-tok, BPE, special | 10 h | 3 |
| 6 | `ops`: rmsnorm, silu, softmax, matvec, rope | 8 h | 3 |
| 7 | `ModelConfig::from_metadata` + `validate` | 3 h | 2 |
| 8 | `Weights` + ánh xạ tên tensor | 3 h | 3, 7 |
| 9 | Forward pass một khối | 6 h | 6, 8 |
| 10 | Forward đủ lớp + đầu ra | 3 h | 9 |
| 11 | KV cache | 4 h | 10 |
| 12 | Golden generator + test logits | 6 h | 4, 10 |
| 13 | Sampler | 4 h | 10 |
| 14 | `chat` + streaming + `/reset` | 5 h | 11, 13 |
| 15 | `bench` + đo RSS | 2 h | 14 |
| 16 | Bộ test lỗi (20 ca) + clippy | 5 h | tất cả |
| 17 | README + dọn dẹp | 3 h | tất cả |
| | **Tổng** | **~80 h** | |

Chia thành 3 mốc:

- **M1 (nửa đầu)**: 1–8 → `inspect` chạy đúng, tokenizer round-trip xanh.
- **M2**: 9–12 → logits khớp. **Đây là mốc quan trọng nhất.**
- **M3**: 13–17 → chat được, đo được, sạch lỗi.

---

## 17. Rủi ro và cách né

| Rủi ro | Xác suất | Tác động | Cách né |
|---|---|---|---|
| RoPE sai quy ước (half-split vs interleaved) | cao | logits lệch | converter riêng, test rope riêng trước khi test cả model |
| `head_dim` bị suy ra sai (Qwen3) | cao | crash shape | ưu tiên `key_length`, kiểm tra chéo |
| Thứ tự dims GGML | trung bình | shape đảo | test `test_dims_reversed` |
| BPE khác `transformers` | trung bình | sinh rác | so id trên 200 câu, dùng đúng regex GPT-2 |
| GQA repeat sai | trung bình | lệch nhẹ, khó thấy | test riêng hàm repeat |
| Cấp phát trong vòng lặp | cao | chậm 3–10× | `Scratch` từ đầu, review kỹ |
| Tốn thời gian vì cố tương thích llama.cpp | trung bình | trễ | đã loại khỏi phạm vi |
| Test logits dùng sai dtype (f16 vs f32) | trung bình | ngưỡng sai | ghi rõ dtype trong `meta.json` |

---

## Phụ lục A — Bảng kiểu GGML cho v0

| Mã | Tên | Hỗ trợ v0 |
|---|---|---|
| 0 | F32 | ✅ |
| 1 | F16 | ✅ |
| 2 | Q4_0 | ❌ v1 |
| 3 | Q4_1 | ❌ |
| 6 | Q5_0 | ❌ |
| 7 | Q5_1 | ❌ |
| 8 | Q8_0 | ❌ v1 |
| 10..14 | Q*_K | ❌ v2 |

Gặp kiểu chưa hỗ trợ → lỗi `UnsupportedTensorType`, in gợi ý chuyển sang f16.

## Phụ lục B — Cấu hình tham chiếu

**Qwen3-0.6B**

| Trường | Giá trị |
|---|---|
| arch | `qwen3` |
| n_layers | 28 |
| d_model | 1024 |
| n_heads / n_kv_heads | 16 / 8 |
| head_dim | **128** (khác `d/n_heads = 64`) |
| ffn_len | 3072 |
| vocab | 151936 |
| rope_theta | 1e6 |
| qk_norm | có |
| tie_embeddings | có |

**MiniMind-3**

| Trường | Giá trị |
|---|---|
| arch | `minimind` |
| n_layers | 8 |
| d_model | 768 |
| n_heads / n_kv_heads | 8 / 4 |
| head_dim | 96 |
| ffn_len | 2432 |
| vocab | 6400 |
| rope_theta | 1e6 |
| qk_norm | có |
| tie_embeddings | có |

## Phụ lục C — Định dạng golden fixture

```
tests/fixtures/golden/
├── qwen3-0.6b/
│   ├── tokens.json        # {"ids": [151644, 872, 198, ...]}
│   ├── meta.json          # {"model": "...", "dtype": "f32", "revision": "...", "shape": [L, V]}
│   ├── logits_last.bin    # f32 little-endian, V phần tử
│   └── logits_pos_3.bin
└── minimind-3/
    └── ...
```

Test so sánh:

```rust
let expect = read_f32_le("logits_last.bin")?;
let got = model.forward_all(&ids, 0)?;
let last = got.last().unwrap();
let max_abs = expect.iter().zip(last).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
assert!(max_abs < 1e-4, "max abs diff = {max_abs}");
```

