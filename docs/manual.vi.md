<p align="center">
  <a href="manual.md">English</a> | <a href="manual.vi.md">Tiếng Việt</a>
</p>

# Sổ tay Kỹ thuật & Vận hành — ACME Engine

| Trường | Giá trị |
|---|---|
| Tên sản phẩm / Binary | **ACME Engine** (`acme-engine`, [`Cargo.toml`](../Cargo.toml), **`AGPL-3.0-only`**) |
| Toolchain tối thiểu | Rust **`1.89`** (`rust-version = "1.89"`, ghim trong [`rust-toolchain.toml`](../rust-toolchain.toml)) |
| Đặc tả thành phần (lưu trữ) | [`B-v0-spec`](specs/B-v0-spec.md) · [`B-v1-spec`](specs/B-v1-spec.md) · [`B-v2-spec`](specs/B-v2-spec.md) · [`B-v3-spec`](specs/B-v3-spec.md) · [`B-v4-spec`](specs/B-v4-spec.md) · [`B-v5-spec`](specs/B-v5-spec.md) · [`B-v6-spec`](specs/B-v6-spec.md) · [`B-v7-spec`](specs/B-v7-spec.md) · [`B-ilp-quant-spec`](specs/B-ilp-quant-spec.md) |
| Kiến trúc tổng quan & tiêu chuẩn | [`docs/architecture.vi.md`](architecture.vi.md) · [`docs/changelog.vi.md`](changelog.vi.md) · [`CODING_STANDARDS.md`](../CODING_STANDARDS.md) |

Tài liệu này tổng hợp **phạm vi hỗ trợ chính thức và những hạng mục còn ngoài scope**, **quy chuẩn thông số Context & KV Cache**, **toàn bộ hằng số giới hạn trong mã nguồn**, **hợp đồng CLI/API**, **hướng dẫn tối ưu cấu hình** và **benchmark đối đầu `llama.cpp`**.

---

## Mục lục

1. [Phạm vi hỗ trợ & Non-goals chính thức](#1-ph%E1%BA%A1m-vi-h%E1%BB%97-tr%E1%BB%A3--non-goals-ch%C3%ADnh-th%E1%BB%A9c)
2. [Thông số Context, KV Cache & Ước lượng bộ nhớ](#2-th%C3%B4ng-s%E1%BB%91-context-kv-cache--%C6%B0%E1%BB%9Bc-l%C6%B0%E1%BB%A3ng-b%E1%BB%99-nh%E1%BB%9B)
3. [Bảng tham chiếu đầy đủ thông số, hằng số & mã thoát](#3-b%E1%BA%A3ng-tham-chi%E1%BA%BFu-%C4%91%E1%BA%A7y-%C4%91%E1%BB%A7-th%C3%B4ng-s%E1%BB%91-h%E1%BA%B1ng-s%E1%BB%91--m%C3%A3-tho%C3%A1t)
4. [Quy trình sử dụng & Hợp đồng HTTP/OpenAI API](#4-quy-tr%C3%ACnh-s%E1%BB%AD-d%E1%BB%A5ng--h%E1%BB%A3p-%C4%91%E1%BB%93ng-httpopenai-api)
5. [Hướng dẫn chọn cấu hình (Tuning Guide), Hiệu năng chuẩn & Lộ trình](#5-h%C6%B0%E1%BB%9Bng-d%E1%BA%ABn-ch%E1%BB%8Dn-c%E1%BA%A5u-h%C3%ACnh-tuning-guide-hi%E1%BB%87u-n%C4%83ng-chu%E1%BA%A9n--l%E1%BB%99-tr%C3%ACnh)
6. [So sánh chi tiết & Benchmark với `llama.cpp`](#6-so-s%C3%A1nh-chi-ti%E1%BA%BFt--benchmark-v%E1%BB%9Bi-llamacpp)

---

## 1. Phạm vi hỗ trợ & Non-goals chính thức

Qua 5 vòng v0 → v4, đa số các hạng mục từng trì hoãn ở những phiên bản đầu (`Q4_0`/`Q8_0`/`Q4_K_M`/`Q6_K`, SIMD `AVX2`/`AVX-512 VNNI`/`NEON`, `ThreadPool`, Flash-Attention CPU, KV `f16`/`q8` + `shift`, GPU `wgpu` Hybrid/Full-GPU, OpenAI HTTP/SSE server, Grammar/JSON Schema/`VocabTrie`, Tool Calling, Speculative Decoding, Continuous Batching & Prefix Cache) **đều đã được triển khai**.

Bảng dưới đây chốt rõ ranh giới giữa **phạm vi đã hỗ trợ** và **phần thực sự còn ngoài scope / giới hạn đã biết**:

| Nhóm | Đã hỗ trợ | Ngoài scope / Giới hạn đã biết | Nguồn spec & mã nguồn |
|---|---|---|---|
| **Kiến trúc model** | Decoder-only dense Transformer (Pre-RMSNorm, RoPE Half-Split & Interleaved, tuỳ chọn QK-norm, GQA/MQA/MHA, SwiGLU MLP, tied hoặc separate embeddings). Đã kiểm chứng trên `Qwen3`, `MiniMind-3`, `Part A 78M`, `LLaMA`-style | **Không hỗ trợ MoE** (Mixture of Experts), Encoder-Decoder, Vision/Multimodal, kiến trúc có `attention.value_length != attention.key_length` (báo `AppError::Unsupported`) | `v0 §2`, `v2 §2`; [`config.rs`](../src/model/config.rs#L50-L56) |
| **Định dạng GGUF & Quantization** | Đọc GGUF `v2`/`v3` qua `mmap`; tensor **`F32`, `F16`, `Q8_0`, `Q4_0`, `Q5_0`, `IQ4_NL`, `Q4_K`, `Q4_K_M`, `Q6_K`** + **ILP 2 ràng buộc (`--plan`, `profile-kernels`, `recalibrate_latency.py`, `acme-engine ppl`)**. Tự fallback khi `in_dim % 256 != 0`: `Q6_K → Q8_0`, `Q4_K → Q4_0` | **Không hỗ trợ `Q2_K`, `Q3_K`, `Q5_K`, `IQ1..IQ3`** (`AppError::UnsupportedTensorType`). Không cam kết tương thích 100% mọi file GGUF bên ngoài từ `llama.cpp`: cờ `--llamacpp-layout` chỉ đổi RoPE interleaved `(2i, 2i+1)`, **không** tự đảo hoán vị ma trận trọng số `Wq`/`Wk` | `v0 §2`, `v2 §2`, [`B-ilp-quant-spec`](specs/B-ilp-quant-spec.md); [`quantize.rs`](../src/quantize.rs), [`gguf/types.rs`](../src/gguf/types.rs) |
| **Tokenizer & Chat Template** | Byte-level BPE chuẩn GPT-2 (`tokenizer.ggml.model = "gpt2"`, 256 byte-token) **và SentencePiece BPE (`"llama"`/`"spm"`) + Unigram Viterbi (`"t5"`/`"unigram"`)** (byte-fallback `<0xHH>`, `add_space_prefix`, `<end_of_turn>`, XGrammar `VocabTrie`); cache mảnh `<= 10.000` mục; template tích hợp `auto` (tự nhận diện từ GGUF), `chatml`, `chatml-think`, `llama2`, `mistral`, `gemma`, `none` và cặp thẻ `<tool_call>` / `<tool_response>` cho `Role::Tool` | **Không hỗ trợ BPE-dropout / full Jinja2 template engine** | `v0 §2`, `v1 §2`, `v4 §2`, `v0.14.0`, `v0.15.0`; [`bpe.rs`](../src/tokenizer/bpe.rs), [`spm.rs`](../src/tokenizer/spm.rs), [`template.rs`](../src/tokenizer/template.rs) |
| **KV Cache & Context** | Lưu `f32`, `f16`, **`q8` sub-group `Q8_G`** (`G=32` với `head_dim=128/96`, `G=16` với `head_dim=80`), và **`--kvbits <path.kvbits>`** (`MMKV` v1, **Absorbed Latent Attention** `int4` group-32 trên CPU + Native Vulkan); chế độ `strict` hoặc `shift` (`--sink-tokens`); GPU **Split-K Flash-Decoding** (`n_kv >= 128`, `2..=8` split + `subgroupShuffleXor`); `KvCache::truncate` (CPU + GPU) phục vụ Speculative & Prefix Caching | **Không có PagedAttention** khối ảo 16-token kiểu vLLM; `wgpu` chưa hỗ trợ `KVBits`; `flash_attn_kvbits_decode.comp` chưa có Split-K. Trên server, khi slot bị `shift` (`shift_count > 0`), Prefix Cache trên slot đó tự bị xoá | `v3 §2`, `v4 §2`, `v5 §5`, `v6 §6.2`, [`B-ilp-quant-spec §8.3`](specs/B-ilp-quant-spec.md); [`kv_cache.rs`](../src/kv_cache.rs), [`kvbits.rs`](../src/kvbits.rs), [`scheduler.rs`](../src/server/scheduler.rs) |
| **GPU & Mở rộng phần cứng** | **3 backend GPU tuỳ chọn** (`--gpu-backend <auto\|cuda\|vulkan\|wgpu>`): **`--features gpu-cuda`** (`0` crate mới, `sm_75+`, `6` `.cu` / **`71` kernel**: Split-K-16 Flash-Decoding `ACME_CUDA_SPLITK=0\|1`, Reg-WMMA FA2 & fused WMMA MMQ prefill `ACME_CUDA_PREFILL_MODE=auto\|mmq\|cublas`, PagedAttention (`KV_BLOCK_SIZE = 16`), `KVBits` Split-K `dp4a`, CUDA Graphs `ACME_CUDA_GRAPHS=0\|1`, `CudaEagleDraft`, [Colab 1-click](../notebooks/acme_engine_cuda_colab.ipynb)), **`--features gpu-vulkan`** (**v0.9.0**: Native Vulkan 1.3 Compute qua `ash =0.38.0` `loaded`, **0 proc-macro, 0 C-SDK**, **56 shader GLSL→SPIR-V**: `coopmat_128` `128×64` `uint`-LDS `f16x2` Prefill với `BK=64` `31.0 KB` + `XBuf uvec4` cho `q4_k`/`q6_k`, **4 shader `mmq_small_{q4_k,q6_k,q4_0,q8_0}_dp4a` (`B_TILE=9`, `0` shared mem, `0` spill)** cho kiểm chứng Speculative & prefill ngắn `2 <= batch <= 9`, Wave32 `16`-row/WG `dp4a` `uvec4` + `uvec2` `Q8_1` + `MUL_MAT_ADD` Decode, 8-block `uvec4` `Q8_0`/`Q4_0`/`IQ4_NL`/`Q5_0` & **`105×uvec4` zero-pad `Q6_K`**, GPU `embed_tokens` (`weight_type=0..7`), Wave32 fused `qk_norm_rope + kv_append`, GQA register Split-K Flash-Decoding + `Q8_1` out + `kv=f16` zero-conv, 4 shader `KVBits` Split-K `dp4a`, **GPU-side masked `argmax_topk_pass1`** `1`-submit cho XGrammar, **NumericBridge `acme-engine parity` per-layer trace/auto-bisect**, **1-submit Vulkan Batched Verify (`VkVerifyBuffers`, `VK_MAX_VERIFY_BATCH=16`) + Prompt Lookup N-gram (`--draft-ngram`)**, kèm vá lỗi `flash_attn_prefill_coopmat` RDNA3 `last_wg_toks <= 16`, 1-submit `vkQueueSubmit2` + Push Constants) và **`--features gpu-wgpu`** (**35 shader `WGSL`** `Vulkan`/`DX12`/`Metal`), mặc định **Hybrid**, tuỳ chọn Full-GPU (`--gpu-offload all`) | **Không có ROCm / Multi-GPU / Tensor Parallelism**, **Distributed multi-node**, hay **SSD layer streaming**. `KVBits` trên CUDA yêu cầu `--kv-mode strict` | [`gpu/`](../src/gpu/), [`gpu_vk/`](../src/gpu_vk/), [`gpu_cuda/`](../src/gpu_cuda/) |
| **Adapter trọng số** | Trọng số gốc đóng gói trong GGUF | **Không hỗ trợ nạp / hoán đổi LoRA adapter động theo request** | `v4 §2` |
| **HTTP Server & Mạng** | HTTP/1.1 thuần `std::net` với **bounded worker pool** (`--max-connections`, `--http-workers`, `--read-timeout-ms`, `--write-timeout-ms`, `503` + `Retry-After`), **HTTP/1.1 Keep-Alive** (`--keep-alive-timeout-ms`, `--keep-alive-max-requests`), **timeout suy luận mỗi request** (`--request-timeout-ms` → `504`), **log NDJSON có cấu trúc** (`--log-json`), chống `Transfer-Encoding` (`501`) / smuggling (`400`), `GET /health` (kèm `connections_active`/`max`), `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, `GET /metrics` (histogram lock-free **`acme_*`**: `ttft_ms`, `tpot_ms`, `queue_wait_ms`, `http_keepalive_requests_total`, `requests_timed_out_total`), chunked SSE, Bearer auth constant-time, CORS | **Không hỗ trợ HTTP/2, gRPC, TLS/HTTPS nội tại** (triển khai HTTPS & rate limiting bằng reverse proxy Nginx / Caddy / Cloudflare ở phía trước). SSE vẫn dùng `Connection: close` và không nhận request body `Transfer-Encoding: chunked` | `v4 §2`, `v4 §5`, `v0.11.0`, `v0.13.0`; [`http.rs`](../src/server/http.rs), [`log.rs`](../src/server/log.rs), [`metrics.rs`](../src/server/metrics.rs), [`routes.rs`](../src/server/routes.rs) |
| **Grammar & Speculative (giới hạn tập con)** | JSON Schema (`type`, `properties`, `required`, `additionalProperties`, `enum`, `const`, `items`, `minItems`/`maxItems`, `anyOf`/`oneOf`, `$defs`/`$ref`, `minLength`/`maxLength`, `minimum`), GBNF, `VocabTrie`, triggered `<tool_call>`; **Speculative v2 + EAGLE-3 (`v0.9.1`)** lossless (`--draft-model`, `--draft-ngram <2..=6>` không cần model nháp, hoặc `--eagle3 <path.eagle3>` 1-layer sidecar `MMEG` v1 kèm 3-layer Vulkan feature tap, `1..=8`, adaptive `K`, + Grammar snapshot, **Vulkan 1-submit batched verify**) | JSON Schema chưa hỗ trợ `pattern` regex, `maximum` (và `minimum` mới chặn dấu `< 0` / `<= 0` chứ chưa chặn ngưỡng số dương như `>= 5`); `minLength`/`maxLength` kẹp ở `32`, `minItems`/`maxItems` kẹp ở `16`; GBNF `[^...]` chưa loại trừ ký tự Unicode `> 0x7F` ở nhánh đa byte; `--draft-model` đòi hỏi **cùng tokenizer** (`vocab_hash`), chỉ chọn 1 trong 3 (`--draft-model`/`--draft-ngram`/`--eagle3`), trong `serve` chạy tuần tự theo từng slot, và CLI chưa nối speculative vào `chat`. Tree-attention verify chờ bản sau | `v4 §6`, `v4 §7`, `v4 §10`; [`schema.rs`](../src/grammar/schema.rs), [`gbnf.rs`](../src/grammar/gbnf.rs), [`main.rs`](../src/main.rs) |

---

## 2. Thông số Context, KV Cache & Ước lượng bộ nhớ

### 2.1 Quy tắc quyết định kích thước ngữ cảnh (`--ctx-size`)

Engine đọc sức chứa thiết kế tối đa của model từ metadata GGUF `{arch}.context_length` (fallback về `2048` nếu metadata thiếu). Cờ `--ctx-size` được giải khác nhau tuỳ theo lệnh trong [`main.rs`](../src/main.rs) và [`bench.rs`](../src/bench.rs):

| Lệnh | Biến/Hằng số mặc định | Giá trị mặc định khi bỏ trống `--ctx-size` | Ràng buộc khi truyền `--ctx-size` |
|---|---|---|---|
| `inspect` | `DEFAULT_CTX_CAP = 2048` | `min(model.n_ctx, 2048)` để ước lượng VRAM mẫu | Không nhận `--ctx-size` riêng |
| `generate` | `DEFAULT_CTX_CAP = 2048` | `min(model.n_ctx, 2048)`; kiểm tra đủ chứa `prompt + max_new_tokens + 1` (khi `strict`) hoặc `sink_tokens + 2` (khi `shift`) | `need <= ctx <= model.n_ctx` (vượt báo `ContextOverflow`, mã thoát `6`) |
| `chat` | `DEFAULT_CHAT_RESERVE = 512`, `DEFAULT_CTX_CAP = 2048` | `min(model.n_ctx, 2048)`; đảm bảo ít nhất `min(512, model.n_ctx)` token cho hội thoại nhiều lượt | `1 <= ctx <= model.n_ctx` |
| `bench` | `DEFAULT_CTX_CAP = 2048` | `min(model.n_ctx, 2048)` | `need <= ctx <= model.n_ctx` |
| `serve` | `DEFAULT_SERVER_CTX = 8192` | Tổng pool mặc định **`8192`**, chia đều cho `--parallel` slot: `slot_ctx = total_ctx / parallel` | Bắt buộc `slot_ctx >= 32` và `slot_ctx <= model.n_ctx` |

> **Lưu ý quan trọng khi chạy `acme-engine serve`:**
> Nếu model có `n_ctx = 2048` (ví dụ `Part A 78M`) mà không truyền `--ctx-size`, mặc định `DEFAULT_SERVER_CTX = 8192` với `--parallel 4` cho `slot_ctx = 2048` (`<= model.n_ctx`, hợp lệ). Ngược lại, nếu model có `n_ctx = 2048` và bạn giảm `--parallel 2` với `--ctx-size 8192` thì `slot_ctx = 4096 > 2048` → server từ chối khởi động với `ContextOverflow`. Khi phục vụ request có **nhiều tool schema** (ví dụ 4 hàm Phần A ~567 token), cần đặt `slot_ctx >= 1024` (ví dụ `--ctx-size 2048 --parallel 2`, hoặc với `MiniMind-3` có `n_ctx = 32768` có thể dùng `--ctx-size 4096 --parallel 4` để mỗi slot có `1024` token).

### 2.2 Chế độ tràn ngữ cảnh (`--kv-mode`) & Tương tác

- **`--kv-mode strict` (mặc định):** Khi tổng vị trí vượt `ctx`, engine dừng và trả `AppError::ContextOverflow { pos, ctx }`.
- **`--kv-paged` / `--no-kv-paged` (mặc định bật ở `serve`):** Bật **PagedAttention (`KV_BLOCK_SIZE = 16`)** với pool block vật lý dùng chung (`CpuPagedKvPool` trên CPU, `CudaKvPool` trên CUDA), băm chuỗi prefix 128-bit, chia sẻ prefix xuyên slot, thu hồi LRU, kiểm soát admission, preemption ẩn (không lặp token đã stream) và 4 metric Prometheus (`acme_kv_blocks_total`, `acme_kv_blocks_used`, `acme_kv_blocks_cached_prefix`, `acme_kv_preemptions_total`). Tự động fallback cho `kvbits`, `--kv-mode shift`, chế độ speculative và Vulkan/`wgpu`.
- **`--kv-mode shift`:** Giữ nguyên `--sink-tokens` (mặc định `DEFAULT_SINK_TOKENS = 4`) ở đầu ngữ cảnh, dịch phần KV phía sau lên theo bước trượt và xoay lại RoPE key bằng góc delta âm (`fill_rope_tables_signed`) ngay trên buffer sẵn có (0 cấp phát heap; hỗ trợ cả CPU lẫn GPU KV cache).
- **Tương tác với v4:**
  - Trong `serve`, bất kỳ slot nào từng kích hoạt `shift` (`slot.session.shift_count() > 0`) sẽ **tự xoá `slot.cached_tokens`** để Prefix Cache không khớp nhầm tiền tố cũ với KV đã trượt.
  - Nếu dùng `--kv-mode shift` kèm Speculative Decoding và `shift` xảy ra giữa nhịp draft/verify, `truncate(keep_len)` có thể gặp `KvPosMismatch`; nên ưu tiên `strict` (hoặc đặt `ctx` đủ lớn) khi bật `--draft-model`.

### 2.3 Công thức & Bảng kích thước KV Cache (`kv_bytes`) trên 3 model tham chiếu

Gọi $L$ là số layer, $H_{kv}$ là số KV head, $D$ là `head_dim`, $\text{ctx}$ là số vị trí KV cấp phát cho **một slot**:

$$\text{KV}_{\text{f32}} = 2 \cdot L \cdot \text{ctx} \cdot H_{kv} \cdot D \cdot 4 \text{ byte}$$

$$\text{KV}_{\text{f16}} = 2 \cdot L \cdot \text{ctx} \cdot H_{kv} \cdot D \cdot 2 \text{ byte}$$

$$\text{KV}_{\text{q8}} = 2 \cdot L \cdot \text{ctx} \cdot H_{kv} \cdot (D + 4) \text{ byte} \quad (\text{1 byte } i8/\text{phần tử} + 4\text{ byte scale } f32/\text{head})$$

| Model (thông số kiến trúc thực tế từ `acme-engine inspect`) | `--ctx-size` (1 slot) | `kv=f32` | `kv=f16` | `kv=q8` |
|---|---:|---:|---:|---:|
| **`MiniMind-3` (64M)** — `arch=qwen3, L=8, d=768, H=8, Hkv=4, D=96, I=2432, V=6400, n_ctx=32768, qk_norm=true, tied=true` | `2048` | `48.0 MB` | `24.0 MB` | **`12.5 MB`** |
| **`MiniMind-3` (64M)** (cho `serve --parallel 4 --ctx-size 4096` → `1024/slot`) | `1024` × 4 slot | `96.0 MB` tổng | `48.0 MB` tổng | **`25.0 MB` tổng** |
| **`Part A 78M` (tổng hợp)** — `arch=minimind, L=12, d=640, H=8, Hkv=4, D=80, I=2048, V=24000, n_ctx=2048, qk_norm=true, tied=true` | `2048` | `60.0 MB` | `30.0 MB` | **`15.8 MB`** |
| **`Part A 78M`** (`serve --parallel 4 --ctx-size 2048` → `512/slot`) | `512` × 4 slot | `60.0 MB` tổng | `30.0 MB` tổng | **`15.8 MB` tổng** |
| **`Qwen3-0.6B`** — `arch=qwen3, L=28, d=1024, H=16, Hkv=8, D=128, I=3072, V=151936, n_ctx=40960, qk_norm=true, tied=true` | `2048` | `448.0 MB` | `224.0 MB` | **`115.5 MB`** |
| **`Qwen3-0.6B`** (`serve --parallel 4 --ctx-size 4096` → `1024/slot`) | `1024` × 4 slot | `896.0 MB` tổng | `448.0 MB` tổng | **`231.0 MB` tổng** |

*(Lưu ý: với `MiniMind-3` ở `kv=f32, ctx=2048`, tổng kích thước là `48,0 MiB`; dùng hệ số 1024² của engine là `48.0 MB`, khớp chính xác cột `kv_mb` trong `bench/results.csv`.)*

---

## 3. Bảng tham chiếu đầy đủ thông số, hằng số & mã thoát

### 3.1 Hằng số cấu hình & giới hạn hệ thống

| Phân hệ | Hằng số / Cờ CLI | Mặc định | Miền hợp lệ / Giới hạn cứng | File nguồn |
|---|---|---|---|---|
| **Sampling** | `--max-new-tokens` (`--max-tokens`, `-n`) | `256` (`DEFAULT_MAX_NEW_TOKENS`) | `>= 0` | [`main.rs`](../src/main.rs#L39) |
| | `--temperature` | `0.8` (`DEFAULT_TEMP`) | `0.0` = greedy argmax | [`main.rs`](../src/main.rs#L41) |
| | `--top-k` | `40` (`DEFAULT_TOP_K`) | `0` = tắt lọc top-k | [`main.rs`](../src/main.rs#L42) |
| | `--top-p` | `0.9` (`DEFAULT_TOP_P`) | `(0.0, 1.0]` | [`main.rs`](../src/main.rs#L43) |
| | `--repeat-penalty` / `repeat_last_n` | `1.05` / `64` | Áp dụng 1 lần mỗi token xuất hiện trong cửa sổ | [`main.rs`](../src/main.rs#L44-L45) |
| | `--seed` | `42` (`DEFAULT_SEED`) | `ChaCha20Rng` tất định RFC 8439 | [`main.rs`](../src/main.rs#L46) |
| **Prefill & CPU** | `--prefill-batch` (`DEFAULT_PREFILL_BATCH`) | `512` | `1..=512` (`MAX_PREFILL_BATCH`); prompt `<= 4` fallback `step` (`PREFILL_BATCH_MIN_TOKENS = 5`) | [`ops/matmul.rs`](../src/ops/matmul.rs#L17-L21) |
| | Flash-Attention CPU `FLASH_BK` | `64` | `STACK_HEAD_CAP = 512` (fallback heap nếu `head_dim > 512`) | [`ops/flash_attn.rs`](../src/ops/flash_attn.rs#L16-L18) |
| | `ThreadPool` (`--threads`, `--pin-threads`) | `auto` (nhân vật lý ước lượng) | `>= 1`; `MIN_CHUNK_ROWS = 16`, `PARALLEL_ROW_THRESHOLD = 64`, spin `50 µs` | [`thread_pool.rs`](../src/thread_pool.rs#L16-L26) |
| **GPU (`gpu-vulkan` / `gpu-wgpu`)** | `--device` / `--gpu-backend` / `--gpu-offload` | `auto` / `auto` / `prefill` | `device`: `auto\|cpu\|gpu`; `gpu-backend`: `auto\|vulkan\|wgpu`; `offload`: `prefill\|all\|layers:<n>` | [`gpu_config.rs`](../src/gpu_config.rs) |
| | `--kvbits <path.kvbits>` | tắt | Nạp sidecar `MMKV` v1 (tự bật `KvType::KvBits`, chỉ CPU & Native Vulkan) | [`kvbits.rs`](../src/kvbits.rs) |
| | `--gpu-min-prompt` / `--gpu-prefill-chunk` | `64` / `512` | `--gpu-prefill-chunk`: `1..=512` (`MAX_GPU_PREFILL_CHUNK`, mặc định `512` từ `v7.1`, chống TDR Windows); `GPU_ALIGN = 4` byte | [`gpu_config.rs`](../src/gpu_config.rs#L9-L15) |
| **Server & Scheduler** | `--host` / `--port` | `127.0.0.1` / `8080` | `port: u16` (`0` = ephemeral port trong test) | [`server/http.rs`](../src/server/http.rs#L13-L14) |
| | `--parallel` | `4` (`DEFAULT_PARALLEL_SLOTS`) | `1..=16` (`MAX_PARALLEL_SLOTS`) | [`server/scheduler.rs`](../src/server/scheduler.rs#L22-L23) |
| | `--ctx-size` (`serve`) / `--prefill-chunk` / `--max-queue` | `8192` / `128` / `32` | `slot_ctx >= 32`; `prefill_chunk >= 1`; `max_queue >= 1` (vượt trả `503`) | [`server/scheduler.rs`](../src/server/scheduler.rs#L24-L26) |
| | `MAX_HEADER_BYTES` / `--max-body-bytes` / `--read-timeout-ms` | `32 KiB` / `4 MiB` / `10.000 ms` | Đọc header giới hạn dòng `32 KiB`; vượt body trả `413`; sai Bearer token trả `401` | [`server/http.rs`](../src/server/http.rs#L15-L17) |
| **JSON & Grammar** | `MAX_JSON_DEPTH` / `MAX_SCHEMA_DEPTH` | `64` / `24` | JSON lồng `> 64` hoặc malformed bị từ chối sạch | [`json.rs`](../src/json.rs#L11), [`schema.rs`](../src/grammar/schema.rs#L91) |
| | `GrammarMatcher` (`MAX_ACTIVE_STACKS`, `POOL_INITIAL_CAP`) | `256` / `16.384` | `compute_mask`, `mask_logits`, `advance_token`: **0 heap alloc** | [`matcher.rs`](../src/grammar/matcher.rs#L9-L11) |
| **Speculative** | `--draft-tokens` / `--draft-adaptive` | `4` / tắt | `1..=8` (`MAX_DRAFT_TOKENS`); adaptive tăng `K` khi EMA accept `> 0.80`, giảm khi `< 0.45` | [`speculative.rs`](../src/speculative.rs#L12-L13) |
| **GGUF, Quant & BPE** | `MAX_STRING_BYTES` / `MAX_ARRAY_PREALLOC` / `MAX_ARRAY_DEPTH` | `64 MiB` / `65.536` / `8` | Chặn OOM abort từ file GGUF hỏng; `GGUF_ALIGNMENT = 32` | [`gguf/reader.rs`](../src/gguf/reader.rs#L17-L23) |
| | Ngưỡng `--verify` khi `quantize` | `Q8_0>=0.98`, `Q6_K>=0.97`, `Q4_K>=0.90`, `Q4_0>=0.85` | Cosine similarity giữa vector tham chiếu F32 và giải lượng tử | [`quantize.rs`](../src/quantize.rs#L22-L25) |
| | `Bpe` cache | `MAX_CACHE_ENTRIES = 10_000` | Bắt buộc `tokenizer.ggml.model = "gpt2"` + đủ 256 byte token | [`tokenizer/bpe.rs`](../src/tokenizer/bpe.rs#L24) |
| **Benchmark** | `--n-prompt` / `--tokens` (`--n-gen`) | `512` / `128` | Xuất CSV 14 cột UTF-8 **không BOM** | [`bench.rs`](../src/bench.rs#L18-L22) |

### 3.2 Mã thoát CLI (`AppError::exit_code()`)

Định nghĩa tại [`src/error.rs`](../src/error.rs#L48-L61):

| Mã | Nhóm `AppError` | Ý nghĩa |
|---:|---|---|
| `0` | — | Thành công |
| `1` | `UnsupportedTensorType`, `KvPosMismatch`, `Tokenizer`, `InvalidInput`, `Unsupported` | Lỗi vận hành / dữ liệu đầu vào chung |
| `2` | `Cli` | Tham số dòng lệnh không hợp lệ |
| `3` | `Io`, `BadGguf`, `UnsupportedVersion` | Lỗi đọc/ghi file, sai magic hoặc phiên bản GGUF không hỗ trợ |
| `4` | `MissingMetadata`, `BadMetadataType` | Thiếu hoặc sai kiểu metadata GGUF |
| `5` | `MissingTensor`, `ShapeMismatch` | Thiếu tensor hoặc lệch chiều ma trận |
| `6` | `ContextOverflow` | `pos >= max_ctx` hoặc yêu cầu `--ctx-size` vượt `model.n_ctx` |
| `7` | `Gpu` | Lỗi GPU / không tìm thấy adapter / gọi `--device gpu` trên bản CPU không bật `gpu-wgpu` |
| `8` | `Grammar` | JSON Schema / GBNF không hợp lệ hoặc grammar rơi vào trạng thái chết |
| `9` | `Server` | Lỗi bind cổng HTTP hoặc cấu hình/vận hành scheduler server |

---

## 4. Quy trình sử dụng & Hợp đồng HTTP/OpenAI API

### 4.1 Pipeline end-to-end từ HuggingFace tới phục vụ sản phẩm

```bash
# 1. Chuyển HuggingFace (.safetensors) sang GGUF F16 chuẩn hoá (kiểm tra đối xứng)
python tools/convert_hf_to_gguf_v0.py \
    --model ./checkpoints/parta-78m \
    --out ./models/parta-78m-f16.gguf --dtype f16 --verify

# 2. Lượng tử hoá sang Q4_K_M + Q6_K cho embedding/head (+ kiểm tra cosine)
./target/release/acme-engine quantize \
    --in ./models/parta-78m-f16.gguf \
    --out ./models/parta-78m-q4_k_m.gguf \
    --type q4_k_m --embed-type q6_k --verify

# 3. Kiểm tra cấu hình model, GPU adapter & ước lượng VRAM
./target/release/acme-engine inspect --gpu --model ./models/parta-78m-q4_k_m.gguf

# 4a. Chat tương tác dài trên terminal (giữ KV cache + trượt cửa sổ)
./target/release/acme-engine chat \
    --model ./models/minimind-3-q4_k_m.gguf --kv-type q8 --kv-mode shift

# 4b. Chạy HTTP server OpenAI-compatible + Continuous Batching + Metrics
./target/release/acme-engine serve \
    --model ./models/minimind-3-q4_k_m.gguf \
    --host 127.0.0.1 --port 8080 --parallel 4 --ctx-size 4096 --metrics
```

### 4.2 Endpoints & Mã lỗi HTTP (`acme-engine serve`)

- **Endpoints:**
  - `GET /health` → `{"status":"ok","model":...,"device":...,"slots_total":...,"slots_busy":...,"queue_depth":...}`
  - `GET /v1/models` → danh sách OpenAI model đang nạp (`id`, `object="model"`, `owned_by="minimind"`).
  - `POST /v1/chat/completions` → hỗ trợ `messages` (`system`, `user`, `assistant`, `tool`, hỗ trợ lịch sử `tool_calls`), `stream` + `stream_options.include_usage`, `stop` (`<= 4` chuỗi), `temperature`, `top_k`, `top_p`, `repetition_penalty`, `seed`, `max_tokens` / `max_completion_tokens` (mặc định bằng `slot_ctx` hoặc `--max-tokens` trên `serve` nếu client bỏ trống), `response_format` (`json_object` | `json_schema` `strict=true`), `tools` & `tool_choice` (`none` | `auto` | `required` | `{"type":"function","function":{"name":...}}`).
  - `POST /v1/completions` → sinh tiếp nối trên prompt thô (`stream`, `response_format`, `stop`, guardrail).
  - `GET /metrics` (khi bật `--metrics`) → Prometheus metrics (`minimind_requests_total`, `minimind_requests_active`, `minimind_queue_depth`, `minimind_slots_total`, `minimind_slots_busy`, `minimind_prefill_tokens_total`, `minimind_decode_tokens_total`, `minimind_ttft_ms_sum`, `minimind_ttft_ms_count`, `minimind_prefix_cache_hits_total`, `minimind_prefix_cached_tokens_total`, `minimind_speculative_drafted_total`, `minimind_speculative_accepted_total`, `minimind_process_rss_bytes`).
- **Mã lỗi HTTP chuẩn:** `400` (`invalid_request_error`: JSON sai/quá sâu `64`, sai `model`, vượt `slot_ctx`, schema/grammar hỏng), `401` (thiếu/sai `Authorization: Bearer <key>` khi đặt `--api-key`), `404` (endpoint không tồn tại hoặc tắt `--metrics`), `413` (`payload_too_large` vượt `--max-body-bytes`), `503` (`queue_full` vượt `--max-queue`).

### 4.3 Ví dụ gọi `curl` & Guardrail

**1) `response_format: json_schema` (`strict: true`) & `tools`:**

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "minimind-3-q4_k_m.gguf",
    "messages": [{"role": "user", "content": "Gợi ý một món chay đơn giản"}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "recipe",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {
            "title": {"type": "string"},
            "minutes": {"type": "integer"}
          },
          "required": ["title", "minutes"],
          "additionalProperties": false
        }
      }
    },
    "temperature": 0,
    "max_tokens": 96
  }'
```

**2) Cấu hình `--guardrail guardrail.json` (tệp JSON mảng hoặc `{"rules":[...]}`):**

```json
{
  "rules": [
    {"pattern": "tuyệt đối khỏi bệnh", "mode": "block", "message": "Nội dung vượt quá phạm vi tư vấn y tế."},
    {"pattern": "thực phẩm chức năng", "mode": "append_disclaimer", "message": "Lưu ý: thông tin chỉ mang tính tham khảo dinh dưỡng."}
  ]
}
```

*(Chế độ `mode` gồm `block`, `append_disclaimer`, `warn`; hoạt động cho cả non-streaming và SSE `Done` ở cả `/v1/chat/completions` và `/v1/completions`.)*

---

## 5. Hướng dẫn chọn cấu hình (Tuning Guide), Hiệu năng chuẩn & Lộ trình

### 5.1 Ma trận chọn cấu hình theo tình huống

| Tình huống sử dụng | Khuyến nghị cờ cấu hình | Lý do kỹ thuật |
|---|---|---|
| **Mặc định trên máy có iGPU / dGPU (`Vulkan`/`DX12`/`Metal`)** | `--device auto --gpu-offload prefill --gpu-prefill-chunk 512` | **Hybrid mặc định**: tận dụng GPU cho prefill song song và decode CPU giữ độ trễ thấp không tốn copy lặp |
| **Model trung bình (`~0.6B`) cần decode GPU nhanh** | `--device gpu --gpu-offload all --kv-type f16` | Trên `Qwen3-0.6B` iGPU 780M, Full-GPU đạt **`51.5 tok/s`** decode (~2× CPU); tránh `kv=q8` nếu cần khớp argmax tuyệt đối |
| **Chat CLI hoặc Server nhiều lượt dài vượt `n_ctx`** | `--kv-mode shift --sink-tokens 4 --kv-type q8` (hoặc `f16` trên Qwen3) | Dịch cửa sổ + xoay lại RoPE tại chỗ (0 heap alloc); giữ 4 sink token đầu để ổn định PPL |
| **Server nhiều user đồng thời (`serve`)** | `--parallel 4 --ctx-size <4 * slot_ctx> --prefill-chunk 128 --kv-type q8` | Cân bằng giữa thông lượng decode gộp và dung lượng Prefix Cache cho từng slot |
| **Speculative Decoding (`--draft-model`)** | Target lớn (`F16`) + draft nhỏ (`<= 0.15B`, `Q4_K_M`, **cùng tokenizer**), `--draft-tokens 4 --draft-adaptive` | Cặp lệch kích thước (ví dụ 0.6B–1.5B target + 78M draft) mới bù được chi phí `forward_all_batched` của target |
| **Tránh treo driver Windows (`TDR`) khi prompt rất dài (`>= 1024`)** | Giữ `--gpu-prefill-chunk 128..256` (tối đa `512`) | Tách submit compute shader thành từng chunk vừa ngưỡng timeout WDDM |

### 5.2 Chất lượng lượng tử hoá đối chiếu (`cargo test --release --test quant_quality`)

| Model | Biến thể | ΔPPL | Cosine (non-sink) | Top-1 agreement | Khuyến nghị thực tế |
|---|---|---:|---:|---:|---|
| `MiniMind-3` (`ppl_ref=57.1645`) | `Q8_0` | 0.44% | `0.999548` | `98.54%` | Gần như không mất chất lượng |
| `MiniMind-3` | `Q4_K_M` / `+ KV q8` | 6.34% / 6.66% | `0.9757` | `76.64%` | Điểm ngọt tốc độ + RAM (`54 MB`) |
| `Qwen3-0.6B` (`ppl_ref=37.2622`) | `Q8_0` | 1.13% | `0.999325` | `98.28%` | Khuyên dùng khi ưu tiên độ chính xác |
| `Qwen3-0.6B` | `Q4_K_M` (`KV f32`) | 3.85% | `0.961956` | `74.14%` | Ổn định; giữ KV `f32`/`f16` |
| `Qwen3-0.6B` (v5 `Q8_G`, `G=32`) | `Q4_K_M + KV q8` | 6.26% | `0.969212` | **`77.78%`** | Khôi phục khớp top-1 ngang `KV f32` (vượt ngưỡng `74%`) |
| `Qwen3-0.6B` (lịch sử v2 per-head) | `Q4_K_M + KV q8` | 1.84% | `0.942437` | `66.09%` | Đã được thay thế bởi `Q8_G` ở v5 |

### 5.3 Lộ trình nâng cấp

1. **Native CUDA `sm_75+` (đang tối ưu):** feature `gpu-cuda = []` 0 phụ thuộc học từ [`jepa-rs`](https://github.com/acmeai-vn/jepa-rs) (`build.rs` `.fatbin` + PTX đa kiến trúc, `ACME_CUDA_ARCHS`, `ACME_CUDA_CHECK_ONLY=1`, FFI trực tiếp `libcuda` + `libcublasLt` trong [`src/gpu_cuda/`](../src/gpu_cuda/), `6` module `.cu` / `63` kernel, **`CUDA Graphs`**, `scripts/build_cuda.sh`, `6/6` `cuda_parity` PASS trên Colab T4 ở `v0.10.8` trong `2.40s`). Đã tích hợp LPT WMMA FA2 không bank conflict với FP16 `Q`/`O` trực tiếp, trung gian FP16 cho `QKV`/`Gate+Up` `cuBLASLt`, phần cứng `F2FP`, bảng `rope_inv_freq`, `rmsnorm_f16`/`swiglu_f16` và `Q6_K` 4-row/warp cho `lm_head` (**`kv=q8 pp512 14,686.0` `+46.2%`**, **`kv=f16 pp512 14,596.5` `+29.3%`**, **`pp2048 8,563.5` `95.8%`**, **`tg128 d=512 +4.4%`**, **`d=2048 +3.8%`**, **`ngram K=8 444.9` `1.75×`**, **`KVBits 1,757.0 / 131.0`**).
2. **PagedAttention (block KV 16-token) & Prefix Cache phân cấp:** giải phóng giới hạn `slot_ctx = total_ctx / parallel` cố định và giữ Prefix Cache ngay cả khi một số request cũ trượt ngữ cảnh.
3. **Nâng cấp `acme-engine serve` + Speculative gộp batch:** thêm worker thread pool cho HTTP accept thay vì spawn thread per-connection, hỗ trợ `Transfer-Encoding: chunked`, và gộp draft-verify vào vòng Continuous Batching (cùng `--draft-model` trên `chat` CLI).
4. **Mở rộng hệ sinh thái model (chỉ khi bài toán yêu cầu):** Multi-GPU, kiến trúc MoE, tokenizer SentencePiece, Full Jinja2, mở rộng JSON Schema (`pattern`, `maximum`, regex đầy đủ) và hoán đổi LoRA động.

---

## 6. So sánh chi tiết & Benchmark với `llama.cpp`

Phần này đối chiếu trực tiếp **ACME Engine (`acme-engine`)** với **`llama.cpp` (`b13141`, hệ `ggml` + `llama-bench` / `llama-server`)** trên cả phương diện thiết kế mã nguồn lẫn benchmark thực đo cùng file trọng số trên máy `AMD Ryzen 7 7840HS + AMD Radeon 780M Graphics` và Google Colab NVIDIA Tesla T4.

### 6.1 Tổng quan định vị, quy mô & an toàn bộ nhớ

| Tiêu chí | ACME Engine (mốc `v0.4.0` → hiện tại) | `llama.cpp` (`b13141`) |
|---|---|---|
| **Ngôn ngữ & quy mô mã nguồn** | Rust thuần: **62 file `.rs` (`23.526` dòng)** + **20 shader `.wgsl` (`1.908` dòng)** | C/C++ + kernel đa nền tảng: hàng trăm nghìn dòng (`ggml`, `llama`, `server`, `tools`) |
| **Phụ thuộc build** | Bản CPU mặc định chỉ dùng **2 crate trực tiếp** (`memmap2`, `half`), **0 crate proc-macro**; GPU tuỳ chọn (`--features gpu-wgpu`) thêm `wgpu` + `pollster` | CMake + toolchain C++17; bật từng GPU backend cần SDK hãng tương ứng (Vulkan SDK, CUDA Toolkit, ROCm, Metal…) |
| **An toàn bộ nhớ** | Kiểm soát bởi Rust compiler; **0 khối `unsafe`** trong `gpu/`, `json.rs`, `grammar/`, `speculative.rs`, `server/`. `unsafe` chỉ khoanh vùng ở SIMD, `mmap` prefetch, `ThreadPool`, RSS | C/C++ quản lý bộ nhớ & con trỏ thủ công; giàu kinh nghiệm cộng đồng nhưng không có borrow-checker đảm bảo tĩnh |
| **Định vị mục tiêu** | Engine gọn, dễ đọc/sửa, nhúng trực tiếp thành crate Rust cho **model dense nhỏ–vừa (`<= 3B`)** trên 1 máy cá nhân / 1 VPS | Chuẩn công nghiệp đa năng cho mọi LLM/VLM từ `50M` đến `600B+` từ laptop tới cụm multi-GPU |

### 6.2 Kiến trúc Model, GGUF & Lượng tử hoá

| Tiêu chí | ACME Engine (`v0.4.0`) | `llama.cpp` |
|---|---|---|
| **Kiến trúc hỗ trợ** | **Decoder-only dense** (`LLaMA`, `Qwen3`, `MiniMind`, `Part A 78M`; `key_length == value_length`) | **100+ kiến trúc**: Dense, **MoE** (DeepSeek, Mixtral, Qwen3-MoE), SSM/Hybrid (Mamba, RWKV, Jamba), **Vision/Multimodal**, Embedding, Reranker |
| **Tương thích GGUF** | Đọc GGUF `v2`/`v3` (zero-copy `mmap`); phân biệt `model.vocab_size` (ví dụ `151936`) với `tokenizer.ggml.tokens.len()` (`151669`). Tối ưu cho file từ converter riêng ([`convert_hf_to_gguf_v0.py`](../tools/convert_hf_to_gguf_v0.py)); `--llamacpp-layout` chỉ đổi RoPE interleaved, chưa tự giải hoán vị `Wq`/`Wk` | Định nghĩa chuẩn GGUF và tương thích 100% kho GGUF HuggingFace. Lưu ý thực tế: `llama.cpp` suy `n_vocab` từ `tokenizer.ggml.tokens.len()` nên sẽ **từ chối load** GGUF nếu không pad `tokens` & `token_type` lên bằng số hàng `token_embd.weight` (`151936`) |
| **Kiểu lượng tử hoá** | `F32`, `F16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q4_K_M`, `Q6_K` (+ tự fallback khi `in_dim % 256 != 0`) | Đầy đủ `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0/1`, `Q5_0/1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ1..IQ4`, `TQ1/TQ2` + `imatrix` |
| **Dynamic LoRA** | Chưa hỗ trợ | Hỗ trợ nạp nhiều LoRA adapter động theo request |

### 6.3 Backend CPU/GPU, KV Cache & Điều phối đa request

| Tiêu chí | ACME Engine (`v0.4.0`) | `llama.cpp` |
|---|---|---|
| **CPU SIMD** | `AVX-512` (gồm VNNI), `AVX2`, `ARM NEON`, `Scalar` oracle; `ThreadPool` tự viết bit-exact đa luồng | `AVX-512` (VNNI/BF16), `AMX`, `AVX2`, `NEON` (i8mm/dotprod/KleidiAI), `RVV`, kèm micro-kernel **repack trọng số theo cache L1/L2** (`ggml-cpu-zen4`) |
| **GPU Backend** | **1 backend chung `wgpu`** (`Vulkan`/`DX12`/`Metal`, 20 shader `WGSL`), mặc định **Hybrid** (prefill GPU + decode CPU), có Full-GPU (`--gpu-offload all`) | Backend bản địa riêng từng hãng: CUDA (`cuBLAS`/MMQ/FA), Metal, **Vulkan (`KHR_coopmat` hardware matrix cores)**, ROCm, SYCL, OpenCL, RPC/Multi-GPU |
| **KV Cache & Tràn ngữ cảnh** | `f32`, `f16`, **`q8` per-head symmetric**; `strict` hoặc `shift` (`--sink-tokens`); `KvCache::truncate` (CPU+GPU). Đường CPU `kv=f16` hiện giải mã `f16→f32` từng phần tử trong attention nên chậm hơn `kv=q8` | `f32`, `f16`, `bf16`, **`q8_0` theo block-32** (giữ chất lượng tốt hơn trên Qwen3 outlier), `q4_0/1`, `q5_0/1`; Context shifting + Sliding Window Attention |
| **Batching & Prefix Cache** | Slot pool cố định (`1..=16`), chunked prefill, `batched_decode_step` dùng lại `&ThreadPool`; Prefix Cache theo slot (`-76.2%` TTFT lượt 2) | Continuous batching + Flash-Attention GPU + Unified KV Cache + Prompt Cache chia sẻ / lưu đĩa |

### 6.4 Tokenizer, Template, Grammar, Tool Calling, Speculative & HTTP Server

| Tiêu chí | ACME Engine (`v0.4.0`) | `llama.cpp` |
|---|---|---|
| **Tokenizer & Template** | GPT-2 BPE + SentencePiece BPE/Unigram + template tích hợp `auto`/`chatml`/`chatml-think`/`llama2`/`mistral`/`gemma`/`none` + `<tool_call>` / `<tool_response>` | BPE, SentencePiece, Unigram, WordPiece… + **Minja (Jinja2)** tự đọc `tokenizer.chat_template` từ GGUF |
| **Grammar & Tool Calling** | **`v0.8.3` XGrammar (`arXiv:2411.15100`)**: `CompiledGrammar` adaptive mask cache + server `GrammarCache` (cap `64`) + **Vulkan GPU-side masked Top-K** (**0 heap alloc**, `0` GPU alloc): **`0.000 ms/tok`** (24k vocab), **`0.014 ms/tok`** (151k vocab, nhanh `435×` so với `v0.4.0` `6.134 ms/tok`), JSON Schema Full-GPU **`82.68` vs `82.29 tok/s`** tự do (~100%); Triggered `<tool_call>` + **có sẵn `Guardrail`** (`block`/`append_disclaimer`/`warn`) | Trình biên dịch JSON Schema → GBNF đầy đủ hơn (`pattern`, arithmetic `minimum`/`maximum`, `llguidance`); parser tool call riêng theo từng họ model; không kèm guardrail nội dung |
| **Speculative Decoding** | Draft-Verify-Truncate lossless + adaptive `K` (`1..=8`) + Grammar snapshot; chưa gộp batch trong `serve` | Draft model + NGram / Prompt Lookup / Self-speculative / Eagle, tích hợp sâu hơn trong server |
| **HTTP Server & WebUI** | Thuần `std::net` HTTP/1.1 (**bounded worker pool**, `503` + `Retry-After`, chống smuggling `400`/`501`, `Connection: close`, chưa HTTP/2/TLS), `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/metrics` (histogram **`acme_*`**: `ttft_ms`, `tpot_ms`, `queue_wait_ms`), Auth/CORS; WebUI tách rời | `llama-server`: OpenAI API rộng hơn (`/v1/embeddings`, `/v1/rerank`, `/tokenize`, `/slots`), keep-alive, SSL tuỳ chọn và **WebUI nhúng sẵn trong binary** |

### 6.5 Khi nào nên chọn bên nào?

- **Chọn ACME Engine (`acme-engine`) khi:** cần làm chủ toàn bộ stack suy luận bằng Rust thuần gọn nhẹ (`~25k` dòng, 0 proc-macro mặc định), nhúng thẳng làm thư viện vào ứng dụng/sản phẩm Phần A, cần cơ chế `Guardrail` / custom tool grammar / 0-alloc đảm bảo ở cấp compiler cho model dense `64M–3B` BPE + ChatML.
- **Chọn `llama.cpp` khi:** ưu tiên tối đa tốc độ thực chiến (nhất là prefill dài hoặc model `1.5B–70B+`), hoặc cần chạy ngay mọi kiến trúc/GGUF công khai (`MoE`, `Vision`, `SentencePiece`, `Jinja2`, `IQ*`/`Q2_K..Q5_K`).

### 6.6 Mốc nền `v0.4.0` vs. `llama.cpp b13141` (`Qwen3-0.6B`, Ryzen 7 7840HS + Radeon 780M)

Để đối chiếu công bằng **trên cùng bộ trọng số GGUF y hệt từng byte tensor**, hai file `qwen3-0.6b-q4_k_m.gguf` (`381.9 MB`) và `qwen3-0.6b-q8_0.gguf` (`748.9 MB`) được pad thêm metadata placeholder `[PAD151669..151935]` (`token_type = 5`) sao cho `tokenizer.ggml.tokens.len() == 151936` mà **giữ nguyên 100% payload tensor**. Cả hai engine cùng chạy trực tiếp chuỗi `n_prompt = 512`, `n_gen = 128`, `threads = 8` (`llama-bench` bản `b13141` tải `ggml-cpu-zen4.dll` + `AMD Radeon 780M Graphics` với `KHR_coopmat`, trung bình 3 lượt `-r 3 -fa 1`).

| Biến thể & Chế độ chạy | Engine / Backend | KV Type | Prefill `pp512` (tok/s) | Decode `tg128` (tok/s) | Tỷ lệ `llama / ACME Engine` |
|---|---|---|---:|---:|---|
| **`Q4_K_M` · CPU 8T** | **ACME Engine** (`avx512`) | `f16` | `104.0` | `12.8` | Baseline |
| **`Q4_K_M` · CPU 8T** | **`llama.cpp`** (`ggml-cpu-zen4`, `-ngl 0`) | `f16` | **`1500.05 ± 111.43`** | **`94.94 ± 1.12`** | Prefill `14.4×` · Decode `7.4×` |
| **`Q4_K_M` · CPU 8T** | **ACME Engine** (`avx512`) | `q8` | `161.4` | `25.0` | Baseline |
| **`Q4_K_M` · CPU 8T** | **`llama.cpp`** (`ggml-cpu-zen4`, `-ngl 0`) | `q8_0` | **`1433.66 ± 51.03`** | **`35.80 ± 0.35`** | Prefill `8.9×` · Decode **`1.43×`** |
| **`Q4_K_M` · Hybrid GPU** | **ACME Engine** (`hybrid-vulkan+avx512`) | `q8` | `461.7` | `26.0` | — |
| **`Q4_K_M` · Full-GPU** | **ACME Engine** (`wgpu-vulkan`) | `f16` | `446.0` | `43.7` | Baseline |
| **`Q4_K_M` · Full-GPU** | **`llama.cpp`** (`Vulkan ngl=99`) | `f16` | **`2484.41 ± 215.60`** | **`82.51 ± 0.17`** | Prefill `5.6×` · Decode **`1.89×`** |
| **`Q4_K_M` · Full-GPU** | **ACME Engine** (`wgpu-vulkan`) | `q8` | `468.4` | **`51.6`** | Baseline |
| **`Q4_K_M` · Full-GPU** | **`llama.cpp`** (`Vulkan ngl=99`) | `q8_0` | **`2391.41 ± 12.46`** | **`80.49 ± 0.44`** | Prefill `5.1×` · Decode **`1.56×`** |
| **`Q8_0` · CPU 8T** | **ACME Engine** (`avx512`) | `f16` | `100.9` | `12.7` | Baseline |
| **`Q8_0` · CPU 8T** | **`llama.cpp`** (`ggml-cpu-zen4`, `-ngl 0`) | `f16` | **`1559.98 ± 13.98`** | **`56.05 ± 1.55`** | Prefill `15.5×` · Decode `4.4×` |
| **`Q8_0` · Full-GPU** | **ACME Engine** (`wgpu-vulkan`) | `f16` | `534.3` | **`31.1`** | Baseline |
| **`Q8_0` · Full-GPU** | **`llama.cpp`** (`Vulkan ngl=99`) | `f16` | **`2445.65 ± 188.58`** | **`45.90 ± 0.07`** | Prefill `4.6×` · Decode **`1.48×`** |

**Nhận xét kỹ thuật từ số đo thực tế:**
1. **Khoảng cách lớn nhất nằm ở Prefill (`pp512`):** `ggml-cpu-zen4` đóng gói lại (repack) ma trận lượng tử hoá vào cache L1/L2 cho micro-kernel GEMM `AVX-512` (`1.434–1.560 tok/s` ngay trên CPU), còn Vulkan của `llama.cpp` tận dụng tập lệnh phần cứng **`KHR_coopmat`** trên Radeon 780M RDNA3 (`2.391–2.484 tok/s`). Ngược lại, ACME Engine chạy prefill GEMM trực tiếp trên vùng `mmap` ở CPU và dùng `WGSL` thuần chuẩn của `wgpu` (chưa có matrix-core intrinsic), nên prefill chậm hơn `4.6–5.6×` trên GPU và `8.9–15.5×` trên CPU.
2. **Decode (`tg128`) trên GPU & CPU `KV q8` thu hẹp khoảng cách rõ rệt:** Do decode bị nghẽn băng thông RAM, **Full-GPU `wgpu` của ACME Engine đã đạt `64–68%` tốc độ `llama.cpp` Vulkan** (`51.6` vs `80.49 tok/s` ở `Q4_K_M + KV q8`; `31.1` vs `45.90 tok/s` ở `Q8_0 + KV f16`). Trên CPU 8T với `KV q8`, ACME Engine cũng đạt **`70%`** tốc độ `llama.cpp` (`25.0` vs `35.80 tok/s`).
3. **Điểm cần tối ưu ngay ở ACME Engine nếu làm tiếp v5:** Đường CPU `kv=f16` hiện giải nén `f16 → f32` từng phần tử trong attention nên decode bị giảm một nửa (`12.8 tok/s` so với `25.0 tok/s` của `kv=q8`) — bổ sung kernel SIMD `f16` cho Flash-Attention CPU và weight-repack cho `ops/matmul.rs` sẽ cải thiện ngay cả hai điểm yếu này.

**Lệnh tái lập bài đo trên cùng máy:**

```powershell
# ACME Engine (ví dụ Full-GPU Q4_K_M + KV q8 và CPU 8T KV q8)
.\target\release\acme-engine.exe bench --model <path-gguf-pad> --device gpu --gpu-offload all --kv-type q8 --threads 8 --n-prompt 512 --tokens 128
.\target\release\acme-engine.exe bench --model <path-gguf-pad> --device cpu --kv-type q8 --threads 8 --n-prompt 512 --tokens 128

# llama.cpp b13141 (Vulkan ngl=99 và CPU ngl=0)
.\llama-bench.exe -m <path-gguf-pad> -ngl 99 -t 8 -p 512 -n 128 -r 3 -fa 1 -ctk q8_0 -ctv q8_0
.\llama-bench.exe -m <path-gguf-pad> -ngl 0  -t 8 -p 512 -n 128 -r 3 -fa 1 -ctk q8_0 -ctv q8_0
```

### 6.7 Benchmark đối đầu trực tiếp ACME Engine `v0.5.0` vs `llama.cpp b13141` (`Qwen3-0.6B`, cùng phiên đo)

Để loại bỏ khác biệt phương pháp tính `n_kv` khi đo decode (chạy `-p 512` rồi `-n 128` liền mạch trên cùng KV context), phiên đo v5 đối chiếu trực tiếp `acme-engine.exe bench --n-prompt 512 --tokens 128 --threads 8 --llamacpp-layout` với `llama-bench.exe -ngl <99|0> -t 8 -fa 1 -p 512 -n 128 -pg 512,128` (báo cáo phần combined `-pg 512,128`) trên cùng file trọng số `Qwen3-0.6B` trên máy `AMD Ryzen 7 7840HS + Radeon 780M`:

| Cấu hình (`Qwen3-0.6B`, 8T) | ACME Engine `v0.4.0` (`pp512 / tg128`) | ACME Engine `v0.5.0` (`pp512 / tg128`) | `llama.cpp b13141` (`-pg 512,128`) | Ghi chú so sánh `v0.5.0` vs `v0.4.0` & `llama.cpp` |
|---|---:|---:|---:|---|
| **`Q4_K_M` · Full-GPU (`KV f16`)** | `446.0 / 43.7 tok/s` | **`783.4 / 66.6 tok/s`** | `2645.12 / 81.59 tok/s` | Prefill **1.76×**, Decode **1.52×** `v0.4.0`; đạt **82%** GPU decode `llama.cpp` (trên `WGSL` chuẩn không `KHR_coopmat`) |
| **`Q4_K_M` · Full-GPU (`KV q8`)** | `468.4 / 51.6 tok/s` | **`759.9 / 66.5 tok/s`** | `2366.10 / 81.98 tok/s` | Prefill **1.62×**, Decode **1.29×** `v0.4.0`; đạt **81%** GPU decode `llama.cpp` và giữ Top-1 `77.78%` (`Q8_G`) |
| **`Q4_K_M` · Full-GPU (`KV f32`)** | — | **`592.2 / 61.4 tok/s`** | — | Mức tối đa chất lượng KV không mất mát trên GPU |
| **`Q8_0` · Full-GPU (`KV f16`)** | `534.3 / 31.1 tok/s` | **`653.3 / 39.8 tok/s`** | `2489.29 / 45.56 tok/s` | Prefill **1.22×**, Decode **1.28×** `v0.4.0`; đạt **87%** GPU decode `llama.cpp` |
| **`Q4_K_M` · CPU 8T (`KV f16`)** | `104.0 / 12.8 tok/s` | **`721.1 / 73.0 tok/s`** | `1669.69 / 100.22 tok/s` | Prefill **6.93×**, Decode **5.70×** `v0.4.0`; đạt **73%** CPU decode `llama.cpp` |
| **`Q4_K_M` · CPU 8T (`KV q8`)** | `161.4 / 25.0 tok/s` | **`558.6 / 63.5 tok/s`** | `1537.65 / 36.98 tok/s` | Prefill **3.46×**, Decode **2.54×** `v0.4.0`; **VƯỢT `llama.cpp` CPU `q8_0` decode +71.7%** (`63.5` vs `36.98 tok/s`) |
| **`Q4_K_M` · CPU 8T (`KV f32`)** | — | **`702.0 / 70.1 tok/s`** | — | Tương đồng `KV f16` ở CPU |
| **`Q8_0` · CPU 8T (`KV f16`)** | `100.9 / 12.7 tok/s` | **`661.2 / 47.0 tok/s`** | `1581.98 / 56.49 tok/s` | Prefill **6.55×**, Decode **3.70×** `v0.4.0`; đạt **83%** CPU decode `llama.cpp` |

> **Đo bổ sung `MiniMind-3` (`64M`, `Q4_K_M + KV q8`, `pp512 / tg128`):** CPU 4T đạt **`3044.7 / 491.6 tok/s`**, CPU 8T đạt **`4685.7 / 544.8 tok/s`**, Full-GPU đạt **`3797.2 / 409.8 tok/s`** (vượt mốc `>= 400 tok/s` decode trong `B-v5-spec.md §1.3`).
>
> **Nhận xét kỹ thuật cho v5 (`0.5.0`):**
> 1. **CPU `Q4_K_M + KV q8` decode vượt `llama.cpp` +71.7%** (`63.5` vs `36.98 tok/s`) và `KV f16` tăng **5.70×** (`12.8 → 73.0 tok/s`) nhờ compact offset-0 4-row `RepackedWeights`, fused `QKV`/`GateUp`, L2-blocked 16-token SIMD GEMM panels, `axpy_f16`/`f32` SIMD, multi-head Flash-Attention, và dynamic `AtomicUsize` work-stealing `ThreadPool`.
> 2. **Full-GPU `wgpu` đạt 81–87% decode của `llama.cpp` Vulkan** dù bị ràng buộc bởi WebGPU `WGSL` di động (`naga 24.0.0` chưa có `enable f16;`, `dot4I8Packed`, hay `VK_KHR_cooperative_matrix`), và prefill GPU đạt **`783.4 tok/s`** (+75.6% so với `v0.4.0`) nhờ 1-submit + `argmax_topk.wgsl` + fused `QKV`/`GateUp` + `vec4<f32>` tiled GEMM `16 KB` LDS.

### 6.8 Benchmark & Tối ưu hoá ACME Engine `v0.6.0` → `v0.6.1` (Gói A + B + C & Bản vá CPU)

Bản **`v0.6.0`** bổ sung đồng bộ 3 gói tối ưu trên nền thuần Rust + `WGSL` chuẩn (`0` crate mới, `0` proc-macro mặc định):
- **CPU (`Gói A + B`):** static GEMV split (`parallel_for_mut_static` / `parallel_for_batch_static`), `gemv_4rows_q6k_vnni512` (`maddubs_epi16 + madd_epi16`), `gemv_4rows_q8_0_vnni512` 512-bit, `_mm_prefetch` có guard biên, fused `rmsnorm_quantize_*` / `swiglu_quantize_*`, `dot_i8_i8_vnni512` (64 pt/lượt), tuỳ chọn `--repack-width <4|8|auto>` (`Repacked8x8` `#[repr(C, align(32))]` + 4-panel register-resident `gemm_tile8_*`), và `prepare_repacked_panel` tuần tự trên L1D (`parallel_for_panels`). Mặc định `auto` chọn `W4` trên Zen 4 do decode `Q4_K_M` nhanh hơn `+7.4%` (`63.6` vs `59.2 tok/s` khi máy không throttled), trong khi `--repack-width 8` vẫn mở sẵn và tăng prefill trên model nhỏ (`MiniMind-3` đạt `3496–4593 tok/s`).
- **GPU `wgpu` (`Gói C`):** `matvec_*_subgroup.wgsl` nạp `array<vec4<f32>>` (tự fallback `matvec_smem_pipeline` nếu `in_dim` hoặc `x_offset` không chia hết 4), `flash_attn_decode_splitk.wgsl` (2-pass `subgroupShuffleXor` khi `n_kv >= 128`, 0 GPU alloc), fused `qk_norm_rope.wgsl` (tiết kiệm dispatch/token), và `8×4` `matmul_*.wgsl` (`@workgroup_size(16, 8, 1)`).

Bản vá **`v0.6.1`** khắc phục các nút thắt CPU lộ ra ở phép đo `v0.6.0`:
1. Chuyển GEMV về **dynamic work-stealing** với `grain` giới hạn `clamp(1, 16)` + gộp GQA KV-sharing trong `flash_attention_decode_with_pool` (`flash_kv_group_online`), chấm dứt nghẽn `Condvar` trên straggler (`8T` thắng `6T` trở lại) và tăng decode CPU **+135–148%**.
2. Thay lời gọi `ucrtbase!roundf/expf` trong `quantize_block_q8_k`/`q8_0`, `rmsnorm_scale_slice` và `swiglu_slice` bằng SIMD AVX-512/AVX2 thuần thanh ghi (tính `exp(-g)` ở `f64` bậc 9 hạ về `f32` chuẩn 0.5-ULP).
3. Bổ sung `gemm_mtile4_*` L1D-blocked (`MT = 8`, 2-panel weight broadcast) + `DEFAULT_PREFILL_BATCH = 512` bỏ copy `stack_buf`, và song song hoá `RepackedWeights` bằng `std::thread::scope` (`0 unsafe`), giảm `load_ms` trên `Qwen3-0.6B` từ `~494–555 ms → 194–199 ms` và `MiniMind-3` từ `39.4 ms → 13.3 ms`.

| Cấu hình (`8T`, `pp512 / tg128`) | `v0.5.0` | `v0.6.0` (CSV, *Win Balanced*) | `v0.6.1` (CSV, *cùng thời điểm*) | `llama.cpp b13141` *(cùng thời điểm `v0.6.1`)* |
|---|---:|---:|---:|---:|
| **`Qwen3 Q4_K_M` · Full-GPU (`KV f16`)** | `783.4 / 66.6` | `751.0 / 60.0` | **`771.3 / 65.8`** *(load `157.1 ms`)* | `2654.06 / 81.94` |
| **`Qwen3 Q4_K_M` · Full-GPU (`KV q8`)** | `759.9 / 66.5` | `746.2 / 62.8` | **`792.9 / 71.6`** *(load `165.1 ms`)* | `2277.92 / 77.40` *(đạt **92.5%** decode)* |
| **`Qwen3 Q8_0` · Full-GPU (`KV f16`)** | `653.3 / 39.8` | `641.6 / 38.5` | **`690.6 / 40.6`** *(load `173.6 ms`)* | `2454.69 / 45.29` *(đạt **89.6%** decode)* |
| **`Qwen3 Q4_K_M` · CPU 8T (`KV f16`)** | `721.1 / 73.0` | `449.0 / 29.9` *(6T nhanh hơn 8T)* | **`522.5 / 70.4`** *(load `194.2 ms`)* | `1662.20 / 93.65` *(6T ACME Engine: `453.2 / 64.9`)* |
| **`Qwen3 Q4_K_M` · CPU 8T (`KV q8`)** | `558.6 / 63.5` | `350.1 / 24.9` | **`408.1 / 61.7`** *(load `198.5 ms`)* | `1416.47 / 33.65` *(vượt **+83.4%** decode)* |
| **`Qwen3 Q8_0` · CPU 8T (`KV f16`)** | `661.2 / 47.0` | `375.4 / 19.9` | **`458.2 / 46.9`** *(load `197.6 ms`)* | `1569.87 / 55.11` *(đạt **85.1%** decode)* |
| **`MiniMind-3` (`64M`) · CPU 8T (`q8`)** | `4685.7 / 544.8` | `2901.8 / 241.8` *(load 39.4ms)* | **`3265.9 / 478.1`** *(load `13.3 ms`)* | — |

### 6.9 Benchmark ACME Engine `v0.7.0` (Native Vulkan Compute: `coopmat` + `dp4a`) vs `wgpu` vs `llama.cpp b13141`

Đo trực tiếp cùng thời điểm trên nhánh `main` (commit `b5d3940`, binary `--features "gpu-wgpu,gpu-vulkan"` vs `llama-bench b13141 -ngl 99 -p 512 -n 128 -r 3`), cùng máy chuẩn `AMD Ryzen 7 7840HS + AMD Radeon 780M Graphics` (`vk=1.3.277`, `coopmat=true`, `f16=true`, `dp4a=true`, `lds_bytes=32768`, `uma_rebar=true`).

| Cấu hình đo (`pp512 / tg128`, 8T, Full-GPU) | `ACME Engine wgpu-vulkan` (`b5d3940`) | `ACME Engine vulkan` (`b5d3940`) | `llama.cpp b13141` (`Vulkan -ngl 99`) | So sánh (`ACME Engine vulkan`) |
|---|---:|---:|---:|---|
| **`Qwen3-0.6B Q4_K_M` · `KV f16`** | `785.32 / 68.68` *(first `0.652 s`)* | **`1577.90 / 75.72`** *(load `122.5 ms`, RSS `1038.5 MB`, first `0.325 s`)* | `2657.90 ± 23.26 / 81.54 ± 0.62` | Prefill **`2.01×` `wgpu`** (**59.4%** `llama.cpp`); Decode **92.9%** `llama.cpp` |
| **`Qwen3-0.6B Q4_K_M` · `KV q8`** | `768.36 / 71.72` *(first `0.667 s`)* | **`1567.39 / 78.68`** *(load `117.2 ms`, RSS `1038.6 MB`, first `0.327 s`)* | `2394.35 ± 21.61 / 81.02 ± 0.99` | Prefill **`2.04×` `wgpu`** (**65.5%** `llama.cpp`); Decode **97.1%** `llama.cpp` |
| **`Qwen3-0.6B Q8_0` · `KV f16`** | `673.77 / 40.31` *(RSS `2336.5 MB`)* | **`1339.97 / 42.12`** *(load `136.7 ms`, RSS `1945.4 MB`, first `0.382 s`)* | `2532.38 ± 7.62 / 45.66 ± 0.14` | Prefill **`1.99×` `wgpu`**, giảm RSS **`391 MB`**; Decode **92.2%** `llama.cpp` |
| **`MiniMind-3` (`64M`) `Q4_K_M` · `KV q8`** | `3766.85 / 498.73` *(first `0.136 s`)* | **`6690.96 / 530.38`** *(load `5.8 ms`, RSS `166.0 MB`, first `0.077 s`)* | — | Prefill **`1.78×` `wgpu`**, Decode **`+6.3%`**, first token nhanh **`1.77×`** |

**Nhận xét kỹ thuật sau v7:**
1. **Prefill tăng gấp đôi `wgpu` (`~2.0×`)** nhờ `VK_KHR_cooperative_matrix` (`16×16×16` `f16×f16→f32`) + `BK=64` LDS trên RDNA3; khoảng cách còn lại với `llama.cpp` (`~59–65%`) chủ yếu đến từ `BM=64` 1-buffer so với `BM=128` 2-buffer của `llama.cpp`.
2. **Decode `dp4a` + `Q8_1` đạt 92.2–97.1% `llama.cpp` Vulkan**, đặc biệt trên cấu hình chuẩn `Q4_K_M + KV q8` (`78.68` vs `81.02 tok/s`) kết hợp độ chính xác cao của `KV Q8_G`.
3. **Nạp gọn & ít RAM hơn `wgpu`:** không qua biên dịch WGSL runtime hay ring buffer phụ của `wgpu`, giảm Peak RSS của `Q8_0` từ `2336.5 MB` xuống `1945.4 MB` (`-391 MB`).

### 6.10 Benchmark ACME Engine `v0.7.1` (RDNA3 `128×64` `coopmat_128` + Wave32 `16`-row `dp4a` + Fused RoPE/KV) vs `llama.cpp b13141`

Đo trực tiếp trên nhánh `main` tại Commit 1 (`620eb78`, binary `--features "gpu-wgpu,gpu-vulkan"`, `--device gpu --gpu-offload all --n-prompt 512 --tokens 128`) cùng thời điểm với `llama-bench b13141 -ngl 99 -p 512 -n 128 -r 3` trên máy chuẩn `AMD Ryzen 7 7840HS + AMD Radeon 780M Graphics`:

| Cấu hình đo (`pp512 / tg128`, 8T, Full-GPU) | `ACME Engine v7.0` (`b5d3940`, `vulkan`) | `ACME Engine v7.1` (`620eb78`, `wgpu-vulkan`) | `ACME Engine v7.1` (`620eb78`, `vulkan`) | `llama.cpp b13141` (`Vulkan -ngl 99`) | So sánh (`ACME Engine v7.1 vulkan`) |
|---|---:|---:|---:|---:|---|
| **`Qwen3-0.6B Q4_K_M` · `KV q8`** | `1567.39 / 78.68` | `807.63 / 68.39` *(first `0.634 s`)* | **`2428.20 / 76.25`** *(load `142.7 ms`, RSS `1039.0 MB`, first `0.211 s`)* | `2379.73 ± 7.48 / 79.38 ± 0.91` | Prefill **`+2.0%` vượt `llama.cpp`** (**`1.55×` `v7.0`**, **`3.01×` `wgpu`**); Decode **96.1%** `llama.cpp` |
| **`Qwen3-0.6B Q4_K_M` · `KV f16`** | `1577.90 / 75.72` | `783.48 / 63.61` *(first `0.654 s`)* | **`2214.15 / 66.64`** *(load `178.0 ms`, RSS `1039.1 MB`, first `0.231 s`)* | `2564.61 ± 55.27 / 77.72 ± 0.76` | Prefill **`1.40×` `v7.0`** (**`2.83×` `wgpu`**, **86.3%** `llama.cpp`); Decode **85.7%** `llama.cpp` |
| **`Qwen3-0.6B Q8_0` · `KV f16`** | `1339.97 / 42.12` | `714.29 / 39.92` *(RSS `2336.3 MB`)* | **`2036.02 / 42.14`** *(load `167.4 ms`, RSS `1881.6 MB`, first `0.252 s`)* | `2430.81 ± 39.23 / 44.32 ± 0.94` | Prefill **`1.52×` `v7.0`** (**`2.85×` `wgpu`**, **83.8%** `llama.cpp`), giảm RSS **`454.7 MB`**; Decode **95.1%** `llama.cpp` |
| **`MiniMind-3` (`64M`) `Q4_K_M` · `KV q8`** | `6690.96 / 530.38` | `3782.82 / 457.76` *(first `0.135 s`)* | **`9907.93 / 565.76`** *(load `5.9 ms`, RSS `221.9 MB`, first `0.052 s`)* | — | Prefill **`1.48×` `v7.0`** (**`2.62×` `wgpu`**), Decode **`+6.7%` vs `v7.0`** (**`+23.6%` vs `wgpu`**) |

> **Lưu ý phương pháp đo:** ACME Engine đo `decode 128 token` ngay sau `prefill 512 token` (`pos = 512..639`), trong khi `llama-bench -p 512 -n 128` đo `pp512` và `tg128` tách riêng (`tg128` bắt đầu ở `pos = 0..127`). `v7.1` đẩy Prefill trên RDNA3 tăng **+40.3% đến +54.9%** so với `v7.0` (đạt **`2.62×–3.01×` `wgpu`**) và **vượt `llama.cpp b13141` ở Prefill `Q4_K_M + KV q8` (`2428.20` vs `2379.73 tok/s`)**.

### 6.11 Kết quả sau ILP Pha 2 — `AquaPIC`, Stage 2 Kernel Opts & `KVBits` (cùng phiên đo `llama.cpp b13141`)

Chi tiết kỹ thuật và kiểm thử parity xem [`docs/B-ilp-quant-spec.md §8`](specs/B-ilp-quant-spec.md). Tổng hợp các chỉ số đo trực tiếp trên `AMD Ryzen 7 7840HS + AMD Radeon 780M Graphics` (`Qwen3-0.6B`, `ilp-p2-eval.txt` 256 token held-out):

| Cấu hình (`Qwen3-0.6B`, 8T, `pp512 / tg128`) | Đĩa / RSS đỉnh | **PPL (`vulkan`)** | `pp512` (`tok/s`) | **`tg128` (`tok/s`)** | So sánh với `llama.cpp b13141` |
|---|---:|---:|---:|---:|---|
| `llama.cpp b13141` (`q4_k_m-pad`, `kv=q8_0`) | `376.26 MiB` / — | — | `2393.88 ± 30.53` | `79.79 ± 0.51` | baseline đối thủ |
| `llama.cpp b13141` (`q4_k_m-pad`, `kv=f16`) | `376.26 MiB` / — | — | `2594.68 ± 48.97` | `79.94 ± 1.19` | baseline đối thủ |
| ACME Engine `Q4_K_M` · Vulkan `kv=q8` (Stage 2) | `400.48 MB` / `1039 MB` | `97.3840` | **`2410.0`** *(+28.6)* | `75.7` *(+3.3)* | Prefill **`+0.7%` vượt `llama.cpp`**, Decode `94.9%` |
| ACME Engine `Q4_K_M` · Vulkan `kv=f16` (Stage 2) | `400.48 MB` / `1039 MB` | — | **`2410.0`** *(+24.8)* | `72.7` | Prefill `92.9%`, Decode `90.9%` |
| ACME Engine `ilp-fast` RTN · Vulkan `kv=q8` (Stage 2) | `369.61 MB` / `932 MB` | `102.8711` | `2368.7` *(+65.1)* | **`82.0`** *(+0.3)* | Decode **`+2.8%` vượt `llama.cpp`** |
| **ACME Engine `ilp-fast + AquaPIC`** (`damp=0.10`, Vulkan `kv=q8`) | **`369.61 MB` / `931 MB`** | **`96.2087`** *(-6.66 vs RTN, -1.18 vs `q4_k_m`)* | `2358.0` | **`82.6`** | Decode **`+3.5%` vượt `llama.cpp`**, nhỏ hơn `30.9 MB` & `-108 MB` RSS vs `q4_k_m` |
| ACME Engine `ilp-balanced` RTN · Vulkan `kv=q8` (Stage 2) | `403.58 MB` / `1001 MB` | `96.6431` | `2290.7` *(+45.0)* | `74.5` *(+0.8)* | Decode `93.4%`, `-38 MB` RSS |
| ACME Engine `ilp-balanced + AquaPIC` (`damp=0.10`, `kv=q8`) | `403.58 MB` / `1000 MB` | `98.5946` | `2302.8` | `74.7` | — |
| ACME Engine `Q4_K_M` · CPU 8T `kv=f16 W4` (Stage 2) | `400.48 MB` / — | — | **`691.6`** *(+169.1, +32.4%)* | **`75.4`** *(+5.0, +7.1%)* | `W8`=`629.3 / 60.3` → giữ `Auto=W4` |

| Cấu hình bổ sung | Đĩa / KV VRAM | Chất lượng (PPL) | Tốc độ `v0.8.0` | Ghi chú |
|---|---:|---:|---:|---|
| `MiniMind-3` (`ilp-p2 + AquaPIC`, `damp=0.01`) | — | `719.24 → 714.06 →` **`670.16`** | `0` chi phí runtime | Held-out PPL (`vulkan`, `-49.08` vs `q4_k_m`) |
| `KVBits r=64` (`Qwen3-0.6B`, `ctx=2304`) | **`4.4 MB`** (`57.3×`) | — | `1573.7 / 30.3` (`pp512`) · `918.1 / 20.7` (`pp2048`) | `2,016 B/tok` (vs `252.0 MB` `f16`, `141.8 MB` `q8`) |
| `KVBits r=128` (`Qwen3-0.6B`, `ctx=2304`) | **`8.9 MB`** (`28.3×`) | `599,341.89 →` **`4,338.33`** | — | `4,032 B/tok`; KL healing `100` bước CPU (`138.2×`↓) |

### 6.12 Benchmark `v0.8.1` (Gói 1) & `v0.8.2` (Gói 2 — `KVBits` Split-K `dp4a`) vs `llama.cpp b13141`

Xem chi tiết kỹ thuật và link tài liệu tại [`docs/changelog.vi.md`](changelog.vi.md). Đo cùng phiên trên `AMD Ryzen 7 7840HS + AMD Radeon 780M Graphics`:

| Cấu hình (`Qwen3-0.6B`, Vulkan Full-GPU) | `KV` | ACME Engine `v0.8.0` | **ACME Engine `v0.8.2`** | `llama.cpp b13141` | Ghi chú |
|---|---:|---:|---:|---:|---|
| `Q4_K_M` `kv=q8` (`pp512 / tg128`) | `126.0 MB` | `2410.0 / 75.7` | **`2432.9 / 80.7`** | `2374.29 / 80.76` | Prefill **`+2.5%` vượt `llama.cpp`**, Decode **`99.9%`** (up `+5.0`) |
| `Q4_K_M` `kv=f16` (`pp512 / tg128`) | `224.0 MB` | `2410.0 / 72.7` | **`2464.0 / 76.1`** | `2678.50 / 81.87` | Prefill `+54.0`, Decode `+3.4` (`92.9%`) |
| **`ilp-fast + AquaPIC` `kv=q8`** (`370 MB`, PPL `96.21`) | `126.0 MB` | `2358.0 / 82.6` | **`2346.7 / 84.8`** | `2374.29 / 80.76` | Decode **`+5.0%` vượt `llama.cpp`**, `-30.9 MB`, `-108 MB` RSS |
| `KVBits r=64` (`pp512 / tg128`) | **`3.9 MB`** | `1573.7 / 30.3` | **`1753.6 / 69.5`** | — | Decode nhanh **`2.29×`** |
| `KVBits r=64` (`pp2048 / tg128`, `ctx=2304`) | **`4.4 MB`** | `918.1 / 20.7` | **`1004.8 / 62.0`** | — | Decode nhanh **`3.00×`**, **`94.4%`** tốc độ `q8` (`65.7`) ở **`1/32` KV** |
| `KVBits r=128` (`pp512 / tg128`) | **`7.9 MB`** | `1129.3 / 19.1` | **`1408.6 / 62.7`** | — | Decode nhanh **`3.28×`** |
| `KVBits r=128` (`pp2048 / tg128`, `ctx=2304`) | **`8.9 MB`** | `562.3 / 12.5` | **`786.9 / 55.7`** | — | Decode nhanh **`4.46×`**, PPL `4328.27` (`-0.23%` vs `v0.8.0`) |

### 6.13 Benchmark `v0.9.0` — Speculative Decoding v2 (Vulkan 1-Submit Batched Verify & `--draft-ngram`)

Xem chi tiết kỹ thuật tại [`docs/changelog.vi.md`](changelog.vi.md). Đo trực tiếp trên `AMD Ryzen 7 7840HS + AMD Radeon 780M Graphics` (`Qwen3-0.6B`, Vulkan Full-GPU `kv=q8`, so với `llama.cpp b13141` `79.79–80.76 tok/s`):

| Kịch bản đo | Standalone (`tok/s`) | `v0.9.0` Speculative (`tok/s`) | Accept / K | Tăng tốc |
|---|---:|---:|---:|---:|
| `bench` `Q4_K_M` `512/128` (baseline 3 lần) | **`79.4`** (`79.3–79.6`) | — | — | không hồi quy |
| `bench` `Q4_K_M` `--draft-ngram 3 -k 8 --draft-adaptive` *(synthetic-repeat)* | `79.4` | **`220.7`** (`pp 2399.0`) | **`89.0%` / `K=8`** | **`2.78×`** (`2.73×` vs `llama.cpp`) |
| W1 Verbatim Repeat (`generate` 128 tok, `temp=0`, exact match) | `84.68` | **`247.03`** *(gộp prefill)* | **`100.0%` / `K=8`** | **`2.92×`** (`3.06×` vs `llama.cpp`) |
| W2b Direct Code-Edit (`generate` 64 tok, `temp=0`, no `<think>`) | `80.48` | **`91.43`** *(gộp 0.07s prefill)* | `35.6%` / `K=5` | **`1.14×`** (~`1.26×` thuần decode) |
| W2 ChatML Code-Edit (`generate` 128 tok, có `<think>`) | `84.23` | **`86.91`** | `34.5%` / `K=7` | `+3.2%` |
| W3 JSON Schema (`generate` 27 tok, JSON hợp lệ) | `84.82` | `68.42` *(0.39s gộp 0.06s prefill)* | `0%` (`0` hit) | ~`81.8 tok/s` thuần decode |
| W4 Open-ended Chat (`generate` 128 tok, low-overlap) | `84.39` | **`86.35`** | `87.5%` (`1` hit) | `+2.3%` (~0 overhead) |
| W5 `--draft-model`: `F16` target + `Q4_K_M` draft (`128 tok`) | `27.25` | **`40.76`** *(adaptive `K=8`)* / **`37.29`** *(fixed `K=4`)* | **`77.2%`** / **`77.0%`** | **`1.50×`** / **`1.37×`** |

```powershell
# Prompt Lookup N-gram Speculative (0 model nháp, 0 VRAM phụ)
.\target\release\acme-engine.exe generate --model models\qwen3-0.6b-q4_k_m.gguf `
  --device gpu --gpu-backend vulkan --gpu-offload all --kv-type q8 `
  --draft-ngram 3 --draft-tokens 8 --draft-adaptive --temperature 0 --max-new-tokens 128 --prompt "..."
```

### 6.14 `v0.9.1`–`v0.9.2` — EAGLE-3 1-Layer Sidecar & Vulkan GPU Draft (`--eagle3`, chuẩn `LlamaForCausalLMEagle3` / `MMEG` v1)

Tương thích trực tiếp `LlamaForCausalLMEagle3` (SGLang / SpecForge). Trích 3 tầng `post_ffn` (`[1, L//2-1, L-4]`) trực tiếp trên CPU và Native Vulkan (`VkEagleTapBuffers`, `0` sửa shader, `0` alloc decode thường); **`VkEagleDraft`** chạy toàn bộ 1 tầng nháp + `lm_head` + `argmax_topk` ngay trên GPU (`Q8_0` mặc định, đặt `MM_EAGLE3_GPU_QUANT=q4` nếu muốn tiết kiệm VRAM), kết hợp **GPU Verify Batch Argmax** (`B × 8 B`) và **Auto-Bypass (`K=0`)**, kéo chi phí mỗi từ nháp từ **`~10.3 ms` (CPU) → `~1.63 ms` (GPU, nhanh hơn `6.3×`)**:

| Model / Kịch bản (`kv=q8`, `128 tok`, `temp=0`) | Baseline (`tok/s`) | EAGLE-3 GPU (`tok/s`) | Accept / Cấu hình | Tăng tốc / Ghi chú |
|---|---:|---:|---|---|
| `Qwen3-0.6B Q4_K_M` — `"The capital of France is"` | `81.72` | **`103.42`** | `67.6%` / adaptive `K=8` | **`1.27×`** (`+28.1%` vs `llama.cpp 80.76`) |
| `Qwen3-0.6B Q4_K_M` — ChatML `<think>` BST | `81.17` | **`69.05`** | `15.6%` (bypass) | Tăng từ `50.22` (`v0.9.1`) |
| `Qwen3-0.6B F16` — `"The capital of France is"` | `26.32` | **`77.40`** | `55.3%` / `K=8` | **`2.94×`** |
| `Qwen3-0.6B F16` — `"AI 1950s"` | `26.28` | **`50.19`** | `52.1%` / `K=4` | **`1.91×`** |
| `Qwen3-0.6B F16` — `"def fibonacci(n):"` | `26.39` | **`34.82`** | `26.3%` / `K=4` | **`1.32×`** |

- **Convert checkpoint HuggingFace:** `python tools/eagle3/convert_hf_eagle3.py --src GavinLucky/SGLang-EAGLE3-Qwen3-0.6B-SpecForge --out qwen3-0.6b-specforge.eagle3` (`106.64 MB`, `tap=[1, 13, 24]`, `V_d=32000/151936`, pure Python + NumPy).
- **Huấn luyện offline (Colab GPU / CPU):** `python tools/eagle3/train_eagle3.py --hf-model Qwen/Qwen3-0.6B --out qwen3.eagle3 --device cuda --bf16 --hf-dataset Aeala/ShareGPT_Vicuna_unfiltered --max-samples 20000 --batch-size 4 --save-every 500`.

```powershell
# Convert & chạy EAGLE-3 sidecar SpecForge MMEG v1 trên Vulkan GPU (mặc định Q8_0; đặt MM_EAGLE3_GPU_QUANT=q4 nếu cần Q4_0)
python tools\eagle3\convert_hf_eagle3.py --src GavinLucky/SGLang-EAGLE3-Qwen3-0.6B-SpecForge --out qwen3-0.6b-specforge.eagle3
.\target\release\acme-engine.exe generate --model models\qwen3-0.6b-q4_k_m.gguf `
  --eagle3 qwen3-0.6b-specforge.eagle3 --draft-tokens 4 --draft-adaptive `
  --device gpu --gpu-backend vulkan --gpu-offload all --kv-type q8 --temperature 0 --repeat-penalty 1.0 --max-new-tokens 128 --prompt "..."
```

### 6.15 `v0.9.3` — Small-Batch `dp4a` Verify (`mmq_small_*_dp4a`, `B = 2..=9`)

Bổ sung 4 shader `mmq_small_{q4_k,q6_k,q4_0,q8_0}_dp4a` (`B_TILE=9`, Wave32 `2`-row/subgroup, `8` rows/WG, `0` shared memory, `18` thanh ghi vô hướng phẳng `0` spill, hỗ trợ `MUL_MAT_ADD`) nâng tổng số shader Native Vulkan lên **`56` SPIR-V** (`0` sửa 52 `.spv` cũ). Áp dụng tự động cho `2 <= batch <= 9` (`QKV`, `attn_out`, `gate_up`, `ffn_down`, `lm_head`; prefill ngắn `5 tok` giảm **`47.9 → 18.2 ms`**, `2.63×`):

| Kịch bản đo (`Qwen3-0.6B Q4_K_M`, `kv=q8`, `128 tok`, `temp=0`) | Trước (`v0.9.0`/`v0.9.2`) | `v0.9.3` (`tok/s`) | Tăng tốc / Ghi chú |
|---|---:|---:|---|
| `bench` `512/128` baseline | `2448.9 / 79.4` | **`2448.9 / 79.1`** | Không hồi quy |
| `bench` `--draft-ngram 3 -k 8 --draft-adaptive` | `220.7` | **`320.7`** | `+45.3%`, **`4.05×` baseline**, **`4.02×` `llama.cpp`** |
| W1 Verbatim Repeat (`ngram=3`, `100%` accept) | `247.03` | **`266.05`** | **`3.12×` baseline** |
| EAGLE-3 GPU (`Q8_0`, `K=4`) — `"The capital of France is"` | `98.76` | **`131.10`** | **`1.53×` baseline**, **`+62.3%` vs `llama.cpp`** |
| EAGLE-3 GPU (`Q8_0`, `K=4`) — `"AI 1950s"` | `70.59` | **`120.37`** | **`1.40×` baseline** |
| EAGLE-3 GPU (`Q8_0`, `K=4`) — `"def fibonacci(n):"` | `57.43` | **`87.92`** | **`1.04×` baseline** |
| EAGLE-3 GPU (`Q8_0`, adaptive) — ChatML `<think>` | `69.05` | **`78.03`** | `+55.4%` vs `v0.9.1` |

### 6.16 Native CUDA (`v0.10.0`–`v0.11.4` vs. `llama.cpp`, Google Colab NVIDIA Tesla T4)

Model: `Qwen3-0.6B-Q4_K_M.gguf` (đơn vị: `tok/s`, `pp / tg`). Số đo chi tiết từng bản xem tại [`changelog.vi.md`](changelog.vi.md).

| Phiên bản | `kv=q8 pp512/tg128` | `kv=f16 pp512/tg128` | `kv=q8 pp2048/tg128` | `ngram K=4 / K=8` | `KVBits r=64 pp2048` | `cuda_parity` |
|---|---:|---:|---:|---:|---:|---:|
| `v0.10.0` (`ac96d85`) | `721.0 / 50.8` | `1,271.6 / 63.3` | `340.4 / 27.0` | `44.9` / — | `893.0 / 58.3` | `5/5` (`1.56s`) |
| `v0.10.1` (`d2d1ce1`) | `3,149.7 / 225.1` *(No-Graphs)* | `3,166.5 / 227.7` | `2,058.8 / 171.8` | `244.4` / — | — | `5/5` (`1.65s`) |
| `v0.10.2` (`7cb0712`) | `8,805.9 / 219.7` *(No-Graphs)* | `8,841.6 / 222.5` | `3,370.9 / 186.1` | `396.7` / — | `1,607.3 / 121.1` | `5/5` (`1.51s`) |
| `v0.10.3` (`2e1b207`) | `11,737.5 / 234.4` *(`cuBLASLt`)* | `12,138.5 / 235.7` | `6,376.0 / 203.7` | `391.8` / `438.9` | `1,655.2 / 123.2` | `5/6` |
| `v0.10.4` (`76d72a0`) | `8,944.2 / 258.5` *(No-Graphs)* · `8,942.7 / 259.1` *(`cuBLASLt`)* | `9,220.7 / 260.7` | `6,658.8 / 227.8` | `409.3` / **`463.7`** | `1,691.6 / 129.3` | **`6/6` (`2.45s`)** |
| `v0.10.5` (`0c41bd0`) | `11,886.1 / 266.0` *(No-Graphs)* · `10,789.6 / 263.2` *(`cuBLASLt`)* | `12,613.8 / 264.3` | `8,019.2 / 232.8` | `403.2` / `460.9` | `1,757.8 / 130.8` | **`6/6` (`2.27s`)** |
| `v0.10.7` (`b0c94c5`) | `12,951.6 / 261.6` *(Auto)* · `12,785.6 / 263.0` *(`cuBLASLt`)* | `9,931.6 / 253.2` *(Colab throttle, `load=713ms`)* | `8,502.9 / 229.6` | `370.4` / `425.5` | `1,715.4 / 128.0` | **`6/6` (`2.33s`)** |
| `v0.10.8` (`1ea90bd`) | `14,686.0 / 263.7` *(No-Graphs)* · `14,676.0 / 265.3` *(`cuBLASLt`)* | `14,596.5 / 265.0` | `8,563.5 / 229.8` | `390.7` / `444.9` | **`1,757.0 / 131.0`** | **`6/6` (`2.40s`)** |
| `v0.10.9` (`8aa2a7c`) | `14,175.5 / 217.6` *(Auto)* · `14,130.9 / 257.0` *(`cuBLASLt`)* | `13,826.7 / 254.1` | `8,244.7 / 222.6` | `382.3` / `431.4` | `1,739.0 / 129.0` | **`6/6` (`2.49s`)** |
| **`v0.10.10`** (`ea538a6`) | **`18,458.4 / 259.2`** *(`cuBLASLt`)* · `17,743.1 / 259.9` *(No-Graphs)* | **`18,227.0 / 259.4`** | **`16,162.7 / 225.0`** | `379.0` / **`415.0`** | `1,753.2 / 128.6` | **`6/6` (`2.37s`)** |
| **`v0.11.2`** (`93c68e9`) | **`19,299.6`** *(Auto)* · **`18,487.8 / 264.7`** *(No-Graphs)* · **`18,381.8 / 264.2`** *(`cuBLASLt`)* | **`18,260.5 / 266.6`** | **`16,372.5 / 229.9`** | `385.3` / **`448.6`** | **`1,775.1 / 131.7`** | **`6/6` (`3.06s`)** |
| **`llama.cpp` CUDA** *(phiên `v0.11.2`)* | `9,845.0 / 273.5` *(`-d 0`)* · **`254.3`** *(`-d 512`)* | `11,398.5 / 289.2` *(`-d 0`)* · **`266.4`** *(`-d 512`)* | `8,944.2 / 281.6` *(`-d 0`)* · **`220.4`** *(`-d 2048`)* | — | — | — |

> Lưu ý: **`v0.11.2` (`93c68e9`, `6/6` `cuda_parity` PASS trong `3.06s`)** xác nhận **`0 bytes stack frame / 0 bytes spill`** qua `ptxas -v` (SMEM `17,920 B`), đo kèm độ trễ `TTFT`/`TPOT` (`p99 = 3.93 ms` ở `kv=f16`, `4.02 ms` ở `kv=q8` No-Graphs, `4.70 ms` ở `pp2048`), và **thắng trọn 7/7 mốc fair-depth** — gồm lần đầu thắng cả **`kv=f16 -d 512` (`266.6` vs `266.4`, `+0.1%`)**, **`pp512 q8` `19,299.6` (`+96.0%` / `1.96×`)**, **`pp512 f16` `18,260.5` (`+60.2%`)**, **`pp2048` `16,372.5 / 229.9` (`+83.1%` / `+4.3%`)**, **`ngram K=8` `448.6` (`1.76×`)**, và kỷ lục **`KVBits r=64` (`1,775.1 / 131.7`)**. `llama-bench` mặc định đo `tg128` tại KV cache rỗng (`-d 0`), còn `-d 512` / `-d 2048` khớp đúng độ sâu KV của `acme-engine bench` (`pos=512..639` / `2048..2175`).

**Kiểm chứng thống kê đa lượt (`--runs 5`, `kv=q8`) & tải đồng thời (`serve --parallel 4`, `0` lỗi / `0` `503`):**
- `bench --runs 5 --warmup 1`: prefill **`17,856.3 ± 974.8 tok/s`** (`p50=18,275.9`), decode **`261.3 ± 3.5 tok/s`** (`p50=262.7`, `min=255.1 > 254.3` `-d 512` trên cả 5/5 lượt), `TTFT 29.0 ± 1.7 ms` (`p95=31.3`), `TPOT 3.83 ± 0.14 ms` (`p95=4.31`, `p99=4.34`).

| Concurrency (`prompt=256`, `max=64`) | OK/Total | `503` | `Agg tok/s` | `TTFT (p50/p95/p99 ms)` | `TPOT (p50/p95/p99 ms)` | `E2E p95 ms` |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `8/8` | `0` | **`232.5`** | `12.3/16.3/16.4` | `4.17/4.19/4.19` | `278.7` |
| `4` | `8/8` | `0` | `208.5` | `18.5/310.5/345.1` | `17.16/19.79/20.03` | `1417.6` |
| `8` | `8/8` | `0` | **`231.3`** | `577.9/1150.0/1155.1` | `17.08/17.21/17.22` | `2209.1` |

*(Hiện `batched_decode_step` ở `src/model/forward.rs` đang fallback tuần tự `sess.step(tok)` trên full-GPU nên `Agg tok/s` đi ngang ở `c=4/8`; GPU Batched Decode là nâng cấp trọng tâm kế tiếp.)*

**Kiểm chứng `Qwen3-4B-Q4_K_M` (`v0.11.3` `33ecda1`, `kv=q8`, `--runs 3`, `rss=5451 MB`, `kv=162.0 MB`):**

| Engine (`Qwen3-4B-Q4_K_M`, `kv=q8`, Colab T4) | `pp512` (`tok/s`) | `tg128` (`tok/s`) | `TTFT` / `TPOT (p50/p95/p99 ms)` | So sánh / Ghi chú |
|---|---:|---:|---|---|
| ACME Engine `v0.11.2` (`93c68e9`) | `40.3 ± 3.0` | `47.2 ± 2.7` | `12765.1` / `21.23 (20.95/22.90/23.26)` | Trước bản vá `w_f16_scratch` `32 MiB` |
| ACME Engine `v0.11.3` (`33ecda1`) | **`2,636.7 ± 29.9`** | `47.1 ± 0.5` | `194.5` / `21.24 (21.27/21.86/21.97)` | `65.4×` vs `v0.11.2`, `+28.7%` pp vs `llama.cpp` |
| **ACME Engine `v0.11.4` (`34b3866`)** | **`2,412.6 ± 48.0`** | **`60.0 ± 0.3`** | `212.5` / **`16.67 (16.65/17.00/17.73)`** | **`+24.4%` pp, `+22.8%` `-d 512`, `+14.9%` `-d 0`** (`+27.4%` vs `v0.11.3`) |
| `llama.cpp` CUDA *(phiên `v0.11.4`, `-ngl 99 -fa 1`)* | `1,939.74 ± 12.02` | `52.20 ± 0.81` *(`-d 0`)* · **`48.85 ± 0.43`** *(`-d 512`)* | — | Cùng file `Qwen3-4B-Q4_K_M.gguf` |

*(`v0.11.4` `Qwen3-0.6B` 5-run: `18,230.0 ± 386.0 / 265.4 ± 14.1 tok/s`, peak **`280.6`**, `tpot p50 = 3.53 ms`; `serve 1/4/8`: **`241.2 / 221.3 / 246.4 tok/s`**, `0` `503`; `6/6` `cuda_parity` PASS trong `2.32s`.)*

**Kiểm chứng PagedAttention CUDA (`--kv-paged` vs `--no-kv-paged`, Colab T4, `Qwen3-0.6B-Q4_K_M`, `kv=q8`, `10/10` `cuda_parity` PASS trong `12.28s`):**

| Mức đồng thời / Kịch bản (`--parallel 8 --ctx-size 16384`) | `--kv-paged` (ON) | `--no-kv-paged` (OFF) | Chênh lệch / Ghi chú |
|---|---:|---:|---|
| **`c=1` (`Agg tok/s` / `TTFT p95` / `TPOT p95`)** | `234.2` / `48.8 ms` / `3.62 ms` | **`287.4`** / **`8.5 ms`** / **`3.41 ms`** | **`-18.5%`** |
| **`c=4` (`Agg tok/s` / `TTFT p95` / `TPOT p95`)** | `457.7` / `145.3 ms` / `8.07 ms` | **`611.0`** / **`68.9 ms`** / **`6.89 ms`** | **`-25.1%`** |
| **`c=8` (`Agg tok/s` / `TTFT p95` / `TPOT p95`)** | `562.3` / `343.1 ms` / `13.28 ms` | **`799.4`** / **`131.7 ms`** / **`10.27 ms`** | **`-29.7%`** (`ready in 2.02s` vs `1.51s`) |
| **Prefix cache hits (`74` req)** | **`73/74` (`98.6%`, `22.192` tok, `315` blocks)** | `66/74` (`89.2%`, `20.724` tok) | Chia sẻ xuyên slot, `kv_blocks_used=0` |
| **Dynamic long context (`--parallel 4 --ctx-size 4096`)** | **HTTP `200`, `1.548` tok** | bị chặn (`1.024`/slot) | Chia sẻ prefix 4 slot: `3` hits / `1.536` tok |
| **Preemption pool chặt (`8` block, `A=54, B=57` tok)** | **HTTP `(200, 200)`, `preemptions=1`** | — | **`exact_match_A=True, exact_match_B=True`**, `0` block rò rỉ |

> Lưu ý đánh đổi: `--kv-paged` hiện chưa bật đường prefill `QKV`/`Direct-F16` đã fuse và dùng kernel Split-K paged 1-head (`acme_flash_attn_decode_splitk_part_paged_batched`), nên đổi **`-18.5%..-29.7%` thông lượng đỉnh** lấy chia sẻ prefix xuyên slot (`98.6%` hits), context động vượt `total_ctx / parallel` và preemption ẩn không lặp token. Có thể truyền `--no-kv-paged` khi ưu tiên thông lượng đỉnh theo lát cố định.

```bash
# Build & chạy thử trên máy NVIDIA sm_75+ (hoặc mở notebooks/acme_engine_cuda_colab.ipynb trên Colab)
./scripts/build_cuda.sh
./target/release/acme-engine bench --model Qwen3-0.6B-Q4_K_M.gguf --gpu-backend cuda --kv-type q8 --n-prompt 512 --tokens 128 --runs 5 --warmup 1 --json-out bench_qwen3.json

# Benchmark tải đồng thời HTTP/SSE (1/4/8 client, TTFT/TPOT P50/P95/P99) và so sánh với llama-server
python3 tools/bench_serve.py --url http://127.0.0.1:8080 --name acme-engine \
  --model Qwen3-0.6B-Q4_K_M.gguf --concurrency 1,4,8 --requests-per-level 8 \
  --prompt-tokens 256 --max-tokens 64 --warmup 2 --json-out serve_acme.json
python3 tools/bench_serve.py --compare serve_acme.json serve_llama.json
```
