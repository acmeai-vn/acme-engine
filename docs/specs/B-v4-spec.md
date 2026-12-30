# Spec kỹ thuật — Engine suy luận v4 (Rust)

| Trường | Giá trị |
|---|---|
| Phiên bản tài liệu | 1.0 |
| Trạng thái | Đã triển khai (`v0.4.0`) |
| Phạm vi | Bản v4 của engine ở `docs/B-engine-suy-luan-rust.md` |
| Kế thừa | `docs/B-v0-spec.md` + `docs/B-v1-spec.md` + `docs/B-v2-spec.md` + `docs/B-v3-spec.md` (`gpu-wgpu`, Hybrid CPU/GPU) |
| Nguyên tắc chủ đạo | **Đưa engine vào sản phẩm thật — HTTP Server OpenAI-compatible + SSE, Grammar/JSON Schema & Tool Calling, Speculative Decoding không mất chất lượng, Continuous Batching + Prefix Caching, giữ bản CPU mặc định 0 crate proc-macro** |

---

## 1. Mục tiêu và phạm vi

### 1.1 Bài toán của v4

Từ **v0 → v3**, engine đã hoàn thiện lõi suy luận: đúng chuẩn logits, lượng tử hoá `Q4_K`/`Q6_K`/`Q8_0`/`Q4_0`, SIMD (`AVX2`/`AVX-512`/`NEON`), KV cache `q8` + `shift`, Flash-Attention, Batched Prefill và backend GPU `wgpu`. Tuy vậy, khi tích hợp vào ứng dụng thật (đặc biệt là trợ lý 78M kèm 4 công cụ ở `docs/A-model-tro-chuyen-chuyen-de.md §5`), CLI từng lượt vẫn còn bốn khoảng trống lớn:

1. **Chưa có HTTP API chuẩn công nghiệp:** ứng dụng web, mobile, bot hay SDK Python/TypeScript chưa thể gọi engine qua chuẩn OpenAI (`/v1/chat/completions`, streaming SSE) hay giám sát qua `/health`, `/metrics`.
2. **Model nhỏ (64M–78M) dễ sinh JSON lỗi cú pháp khi gọi tool:** chỉ sai một dấu ngoặc hay tên trường là hỏng toàn bộ bước tra cứu công thức nấu ăn / dinh dưỡng (`search_recipe`, `get_nutrition`). Cần **Grammar-Constrained Sampling** (JSON Schema & GBNF) và hỗ trợ **Triggered Tool Calling**.
3. **Decode trên model vừa/lớn (0,6B–3B) vẫn bị nghẽn băng thông đọc trọng số:** khi có sẵn cặp mô hình cùng dòng/cùng bảng từ (hoặc model nháp nhỏ 64M cho model đích lớn hơn), cần **Speculative Decoding** để tăng tốc decode **1,5–2,5×** mà **không thay đổi phân phối xác suất đầu ra**.
4. **Phục vụ đồng thời nhiều người dùng / nhiều hội thoại gây nghẽn hàng đợi:** xử lý nối đuôi từng request làm tăng TTFT và lãng phí công tính lại system prompt lặp đi lặp lại. Cần **Continuous Batching** (slot pool cố định + gộp bước decode) kết hợp **Prefix Caching**.

### 1.2 Phạm vi kỹ thuật

| Hạng mục | v4 hỗ trợ |
|---|---|
| HTTP Server & SSE | `engine serve` chạy trên `std::net::TcpListener` (HTTP/1.1 + `Transfer-Encoding: chunked` cho SSE), không kéo `tokio`/`axum` |
| JSON thuần Rust | `engine/src/json.rs` tự viết (parse + serialize, hỗ trợ `\uXXXX` / surrogate pair tiếng Việt, giới hạn độ sâu `64`, **0 proc-macro**) |
| Endpoint OpenAI-compatible | `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, `GET /metrics` (Prometheus text) |
| Grammar-Constrained Sampling | Biên dịch **JSON Schema** (tập con đầy đủ thực dụng) & **GBNF** thành pushdown state machine; lọc vocab qua **Byte-Trie** + bitset tái dùng (`0 heap alloc` trong decode) |
| Tool Calling & Guardrail | Mở rộng ChatML thêm `Role::Tool`, `<tool_call>` / `<tool_response>`; hỗ trợ `tools` & `tool_choice` (`none \| auto \| required \| function`); guardrail kiểm tra đầu ra tuỳ chọn (`Phần A §7.2`) |
| Speculative Decoding | `--draft-model <path.gguf>`, `--draft-tokens K` (`1..=8`), `--draft-adaptive`; thuật toán kiểm chứng **lossless** + `KvCache::truncate` `O(1)` cho cả CPU & GPU |
| Continuous Batching & Prefix Cache | Slot pool cố định (`--parallel S`), tái dùng KV prefix khớp dài nhất giữa các request, gộp bước decode đa slot qua `matmul` |
| Bảo toàn chính sách build | Bản CPU mặc định giữ nguyên **0 crate proc-macro** (`memmap2` + `half`); toàn bộ mã mới của v4 giữ **0 khối `unsafe`** |

### 1.3 Mô hình dùng để kiểm chứng

| Mô hình | Vai trò ở v4 | Hạng mục kiểm chứng |
|---|---|---|
| `Part A 78M` (`d=640, D=80, V=24000`) | Nghiệm thu Tool Calling & Serving | `tools` 4 hàm Phần A + JSON Schema `tool_choice` + Continuous Batching 4 slot + Prefix Cache system prompt |
| `MiniMind-3` (64M) | Nghiệm thu Server & Grammar nhẹ | Server smoke test `chat/completions` SSE tiếng Việt + JSON Schema + Continuous Batching |
| `Qwen3-0.6B` | Nghiệm thu Speculative & OpenAI API | `Qwen3-0.6B` làm target (hoặc so cặp draft/target cùng vocab) + kiểm chứng lossless greedy/sampling + lọc 151.936 token `< 3 ms` |

---

## 2. Không nằm trong phạm vi (non-goals)

| Không làm ở v4 | Chuyển sang | Lý do |
|---|---|---|
| HTTP/2, gRPC, TLS/HTTPS nội tại | Reverse proxy (Nginx / Caddy) | Giữ binary nhẹ và 0 phụ thuộc TLS/OpenSSL trong crate lõi |
| Distributed multi-node / multi-GPU | Sau v4 | Engine tập trung cho 1 máy cá nhân hoặc 1 VPS đơn |
| PagedAttention cấp khối ảo 16-token (kiểu vLLM) | Sau v4 | Slot pool cố định (`≤ 16` slot) + `truncate` prefix cache đơn giản hơn, không thay đổi kiến trúc `KvCache` hiện có |
| Hoán đổi LoRA adapter động theo request | Sau v4 | Ngoài phạm vi v4 |
| Full Jinja2 template engine | Sau v4 | v4 dùng ChatML mở rộng `<tool_call>` / `<tool_response>` viết cứng, 0 proc-macro |

---

## 3. Sản phẩm bàn giao

| # | Sản phẩm | Mô tả |
|---|---|---|
| D1 | JSON & HTTP/1.1 + SSE Server | `engine/src/json.rs`, `engine/src/server/*`, lệnh `engine serve` tương thích OpenAI SDK / `curl` |
| D2 | Grammar & Tool Calling | `engine/src/grammar/*` (JSON Schema, GBNF, Byte-Trie, Triggered `<tool_call>`), mở rộng `tokenizer/template.rs` + `guardrail.rs` |
| D3 | Speculative Decoding lossless | `engine/src/speculative.rs` + `KvCache::truncate` (CPU + GPU) + `Session::truncate` |
| D4 | Continuous Batching & Prefix Cache | `engine/src/server/scheduler.rs` (slot pool cố định, prefix matching, batched decode step) |
| D5 | Bộ test tự động v4 | `tests/json.rs`, `tests/grammar.rs`, `tests/speculative.rs`, `tests/continuous_batching.rs`, `tests/server_api.rs` |
| D6 | Cập nhật tài liệu & đóng gói | `CODING_STANDARDS.md`, `engine/README.md`, `bench/results.csv`, `engine/Dockerfile` tối giản |

---

## 4. Kiến trúc tổng thể và luồng xử lý v4

```text
  OpenAI SDK / curl / Web UI (HTTP/1.1 + SSE)
                     │
                     ▼
          ┌──────────────────────┐
          │   HttpServer         │  TcpListener, API key, body limit (4 MB), JSON parse
          └──────────┬───────────┘
                     ▼
          ┌──────────────────────┐
          │   RequestQueue       │  Hàng đợi có giới hạn (--max-queue, đầy → 503)
          └──────────┬───────────┘
                     ▼
     ┌───────────────────────────────────┐
     │   Scheduler (Continuous Batching) │  1. Tìm slot Idle có common_prefix dài nhất
     │   [Slot 0] [Slot 1] ... [Slot S-1]│  2. Prefill 1 chunk/tick cho slot Prefilling
     └───────────────┬───────────────────┘  3. Gộp mọi slot Decoding → matmul theo lô
                     │
         ┌───────────┴───────────┐
         ▼ (Chế độ thường)       ▼ (Khi có --draft-model)
   ┌──────────────┐       ┌─────────────────────────┐
   │ Backend v2/v3│       │ SpeculativeRunner       │
   │ CPU / Hybrid │       │ Draft K bước → Target   │
   │ / Full GPU   │       │ verify batch → truncate │
   └──────┬───────┘       └────────────┬────────────┘
          └──────────────┬─────────────┘
                         ▼
               ┌───────────────────┐
               │  GrammarMatcher   │  Byte-Trie + bitset → đặt -inf token cấm
               └─────────┬─────────┘
                         ▼
               ┌───────────────────┐
               │  Sampler          │  T → repeat_penalty → top-k → top-p → ChaCha20
               └─────────┬─────────┘
                         ▼
               ┌───────────────────┐
               │  ToolParser +     │  Tách <tool_call>, decode UTF-8 an toàn,
               │  Guardrail (opt)  │  flush SSE chunk về đúng socket
               └───────────────────┘
```

### Bất biến kiến trúc của v4

1. **0 crate proc-macro trên bản CPU mặc định:** Toàn bộ JSON, HTTP/1.1, SSE, Grammar và Scheduler viết bằng `std` của Rust; không thêm `serde`, `tokio`, `hyper`, `axum`, `regex`.
2. **Cấp phát bộ nhớ tĩnh khi khởi động `engine serve`:** Toàn bộ `S` slot (`KvCache` + `Scratch` + `GrammarMatcher` bitset + bảng `VocabTrie`) được cấp phát 1 lần khi mở server.
3. **An toàn tuyệt đối trên input mạng:** mọi HTTP header, JSON, JSON Schema, GBNF bị lỗi hoặc client đột ngột đóng kết nối giữa SSE chỉ trả lỗi HTTP/4xx/5xx hoặc giải phóng slot, **không bao giờ `panic!`**.
4. **0 `unsafe` mới ở v4:** mọi module `json`, `grammar`, `speculative`, `server` dùng 100% Rust an toàn.

---

## 5. HTTP Server OpenAI-Compatible & Streaming SSE (`engine/src/server/`)

### 5.1 Parser JSON thuần Rust (`engine/src/json.rs`)

```rust
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>), // giữ thứ tự key
}
```

- Giới hạn độ sâu lồng tối đa `MAX_JSON_DEPTH = 64` (vượt ngưỡng trả `AppError::InvalidInput`, chống tràn stack).
- Hỗ trợ đầy đủ escape chuỗi JSON chuẩn RFC 8259: `\"`, `\\`, `\/`, `\b`, `\f`, `\n`, `\r`, `\t`, và `\uXXXX` kể cả cặp surrogate UTF-16 (`\uD83D\uDE00`) cho emoji và ký tự tiếng Việt.
- Có sẵn serializer `to_json_string()` và helper truy xuất kiểu tường minh (`as_str`, `as_i64`, `as_f64`, `as_bool`, `as_array`, `get(key)`).

### 5.2 Tầng HTTP/1.1 (`engine/src/server/http.rs`)

- **Bind mặc định:** `127.0.0.1:8080` (cần lộ ra mạng ngoài phải truyền tường minh `--host 0.0.0.0`).
- **Bảo vệ tài nguyên:**
  - Giới hạn header (`<= 32 KB`) và kích thước body (`--max-body-bytes`, mặc định `4 MiB`; vượt trả `413 Payload Too Large`).
  - Timeout đọc request (`--read-timeout-ms`, mặc định `10.000 ms`) chống Slowloris.
  - Khi bật `--api-key <secret>`: kiểm tra `Authorization: Bearer <secret>` bằng **so sánh hằng thời gian (constant-time)**; sai/thiếu trả `401 Unauthorized`.
  - Hỗ trợ CORS preflight `OPTIONS` với `--cors-origin` (mặc định không bật hoặc cấu hình tường minh).
- **Quản lý I/O:** Thread pool nhỏ cho HTTP acceptor/reader tách biệt khỏi **Engine Worker Loop** (1 vòng lặp điều phối duy nhất sở hữu model & scheduler, giao tiếp qua kênh `mpsc` chuẩn `std::sync::mpsc`).

### 5.3 Các Endpoint API

| Method & Path | Chức năng | Ghi chú |
|---|---|---|
| `GET /health` | Trạng thái sống & tải slot | Trả `200 OK` kèm `model`, `device`, `slots_total`, `slots_busy`, `queue_depth` |
| `GET /v1/models` | Danh sách model đang phục vụ | Chuẩn OpenAI `{"object":"list","data":[...]}` |
| `POST /v1/chat/completions` | Chat OpenAI-compatible | Hỗ trợ `messages`, `tools`, `tool_choice`, `response_format`, `stream`, `stream_options`, `stop`, tham số sampling |
| `POST /v1/completions` | Completion thô từ `prompt` | Hỗ trợ `stream`, `response_format`, `grammar`, `stop`, tham số sampling |
| `GET /metrics` | Metrics dạng Prometheus text | Chỉ mở khi truyền `--metrics`; đếm request, queue depth, TTFT, tok/s prefill/decode, acceptance rate, RSS |

**Trường được hỗ trợ trong `POST /v1/chat/completions`:**
- `messages`: mảng `{role: "system"|"user"|"assistant"|"tool", content, tool_calls?, tool_call_id?}`.
- `tools`: mảng `{type: "function", function: {name, description?, parameters}}`.
- `tool_choice`: `"none" | "auto" | "required" | {"type":"function","function":{"name":"..."}}`.
- `response_format`: `{"type": "text"}`, `{"type": "json_object"}`, hoặc `{"type": "json_schema", "json_schema": {"name": "...", "strict": true, "schema": {...}}}`.
- Tham số sinh: `max_tokens` (mặc định `256`), `temperature`, `top_p`, `top_k`, `repeat_penalty`, `seed`, `stop` (chuỗi hoặc mảng tối đa 4 chuỗi), `stream` (mặc định `false`), `stream_options: {"include_usage": true}`.

### 5.4 Streaming SSE & Chuỗi dừng (`stop`)

- Header SSE: `HTTP/1.1 200 OK`, `Content-Type: text/event-stream; charset=utf-8`, `Cache-Control: no-cache`, `Transfer-Encoding: chunked`.
- **An toàn UTF-8 đa byte:** dùng `bpe.decode_one(tok, &mut pending)` + `flush_pending` giống CLI v0 để **không bao giờ đẩy nửa ký tự tiếng Việt ra giữa 2 sự kiện SSE**.
- **Chuỗi dừng (`stop` sequences):** giữ cửa sổ đệm đuôi dài `max_stop_len` byte trước khi gửi cho client ở chế độ stream; nếu chuỗi đang chờ có thể là tiền tố của một `stop` sequence thì tạm giữ tối đa `max_stop_len - 1` byte để không lỡ gửi phần bị cắt của `stop` ra client!
- **Kết thúc luồng:** phát event cuối có `"finish_reason": "stop" | "length" | "tool_calls"` (kèm `"usage"` nếu yêu cầu), rồi phát `data: [DONE]\n\n`.
- **Ngắt kết nối client:** nếu ghi socket gặp `BrokenPipe` / `ConnectionReset`, đánh dấu request `cancelled` để scheduler thu hồi slot ở ngay vòng lặp kế tiếp.

### 5.5 Mã lỗi HTTP chuẩn

| HTTP Status | Trường hợp | Body |
|---|---|---|
| `400 Bad Request` | JSON hỏng, thiếu `messages`/`prompt`, `temperature < 0`, schema/gbnf không hợp lệ | `{"error":{"message":"...","type":"invalid_request_error","code":"..."}}` |
| `401 Unauthorized` | Sai hoặc thiếu `Authorization: Bearer` | `{"error":{"message":"...","type":"authentication_error","code":"invalid_api_key"}}` |
| `404 Not Found` | Sai endpoint hoặc sai tên `model` | `{"error":{"message":"...","type":"invalid_request_error","code":"model_not_found"}}` |
| `413 Payload Too Large` | Request vượt `--max-body-bytes` | `{"error":{"message":"...","type":"invalid_request_error","code":"payload_too_large"}}` |
| `503 Service Unavailable` | Hàng đợi `--max-queue` đầy | `{"error":{"message":"...","type":"server_busy","code":"queue_full"}}` |

---

## 6. Grammar-Constrained Sampling & Tool Calling (`engine/src/grammar/`)

### 6.1 Trình biên dịch JSON Schema & GBNF

**Tập con JSON Schema được biên dịch sang GBNF / Pushdown State Machine (`src/grammar/schema.rs`):**

| Từ khoá JSON Schema | Hành vi sinh bắt buộc |
|---|---|
| `type` | `"object"`, `"array"`, `"string"`, `"number"`, `"integer"`, `"boolean"`, `"null"` |
| `properties`, `required`, `additionalProperties` | Thứ tự khoá cố định theo `properties` (hoặc linh hoạt cho phép thuộc tính tuỳ chọn), bắt buộc đủ mọi khoá trong `required`, cấm khoá ngoài khi `additionalProperties: false` |
| `enum`, `const` | Chỉ cho phép khớp chính xác một trong các hằng JSON đã khai báo |
| `items`, `minItems`, `maxItems` | Mảng đồng nhất hoặc tuple, ràng buộc số phần tử |
| `anyOf`, `oneOf`, `$defs` / `$ref` (nội bộ `#/$defs/...`) | Nhánh lựa chọn có kiểm tra chống đệ quy vô hạn (giới hạn độ sâu lồng) |
| `minLength`, `maxLength`, `minimum`, `maximum` | Ràng buộc độ dài chuỗi / khoảng số ở mức từ vựng nếu có thể hoặc post-check |

Ngoài ra, `src/grammar/gbnf.rs` hỗ trợ nạp trực tiếp ngữ pháp dạng **GBNF** tối giản (non-terminal, chuỗi literal `"..."`, lớp ký tự `[a-z0-9]`, phủ định `[^"]`, lặp `*`, `+`, `?`, nhóm `( ... )`, lựa chọn `|`).

### 6.2 Byte-Trie lọc 151k vocab trong `< 3 ms` (0 alloc khi decode)

Với `vocab = 151.936` (Qwen3), nếu kiểm tra từng chuỗi token từ đầu trên pushdown automaton ở mỗi bước decode sẽ tốn hàng chục mili-giây. v4 giải quyết bằng **`VocabTrie`**:

1. **Xây dựng 1 lần khi load `Bpe`:** chuyển toàn bộ `vocab` thành dãy byte UTF-8 (đã giải mã ngược từ ánh xạ byte GPT-2) và dựng cây tiền tố **`VocabTrie`** nén mảng phẳng (`nodes: Vec<TrieNode>`, không dùng con trỏ heap rải rác).
2. **Tiền lọc byte đầu (`first_byte_mask: [u64; 4]` = 256 bit):** tại trạng thái hiện tại của `GrammarMatcher`, thu tập tất cả byte hợp lệ có thể tiếp nhận kế tiếp. Mọi nhánh con ở gốc `VocabTrie` có byte đầu nằm ngoài tập này bị **cắt tỉa ngay lập tức (`O(256)` thay vì `O(151.936)`)**.
3. **Duyệt các nhánh sống & cập nhật bitset tái dùng:** với các nhánh qua vòng 1, duyệt sâu theo cây tiền tố (kèm trạng thái pushdown stack chia sẻ theo node cha) và bật bit tương ứng trong `allowed_mask: Vec<u64>` (độ dài `vocab.div_ceil(64)`, cấp phát sẵn 1 lần). Token `eos` / stop chỉ được bật bit khi grammar đang ở trạng thái **chấp nhận kết thúc (`is_accepting()`)**.
4. **Áp mask trong `Sampler::sample`:**
   - Vị trí áp: **sau `temperature` & `repeat_penalty`, TRƯỚC `argmax` (greedy) và TRƯỚC `top-k` / `top-p` / `softmax` (`B-v0-spec.md §11.2`)**.
   - Với mọi token có bit = `0` trong `allowed_mask`, gán `logits[t] = f32::NEG_INFINITY`.
   - Nếu toàn bộ bitset đều `0` (trạng thái chết không lối thoát) → trả `Err(AppError::Grammar(...))`, tuyệt đối không trả token rác.
5. **Snapshot & Rollback:** `GrammarMatcher::snapshot()` / `restore()` sao chép stack trạng thái vào buffer có sẵn để hoạt động trơn tru với **Speculative Decoding**.

### 6.3 Giao thức Tool Calling & Triggered Grammar

Mở rộng `src/tokenizer/template.rs`:
- Thêm `Role::Tool` và định dạng ChatML chuẩn Phần A:
  - Chèn danh sách `tools` vào phần `system` prompt.
  - Tin nhắn tool call của assistant: `<tool_call>{"name":"...","arguments":{...}}</tool_call>`.
  - Kết quả trả về từ ứng dụng (`role: "tool"`): `<|im_start|>tool\n<tool_response>...</tool_response><|im_end|>\n`.
- Ba chế độ `tool_choice`:
  - **`none`:** không ép grammar, không parse `<tool_call>`.
  - **`required` hoặc chỉ định hàm `name`:** ép grammar ngay từ token đầu tiên theo mẫu `<tool_call>{"name": "<tên_hàm>", "arguments": <schema_tham_số>}</tool_call>`.
  - **`auto` (Triggered Grammar):** đầu phiên sinh ở chế độ tự do (`grammar = None`). Ngay khi văn bản vừa sinh xuất hiện tiền tố khớp chuỗi kích hoạt **`<tool_call>`**, `GrammarMatcher` tự động bật ngay ở token kế tiếp để ép phần JSON bên trong tuân thủ tuyệt đối schema của `tools` cho đến khi đóng thẻ **`</tool_call>`**, sau đó chuyển sang trạng thái hoàn tất tool call (`finish_reason = "tool_calls"`).

### 6.4 Guardrail đầu ra tuỳ chọn (`src/server/guardrail.rs`)

Theo yêu cầu an toàn nội dung của model chuyên đề sức khoẻ/thiền (`docs/A-model-tro-chuyen-chuyen-de.md §7.2`), khi truyền `--guardrail <rules.json>`:
- Đọc danh sách quy tắc gồm `{pattern, mode: "block" | "append_disclaimer" | "warn", message}`.
- Nếu văn bản đầu ra khớp mẫu cấm (ví dụ khẳng định "chữa khỏi", "trị bệnh" hoặc khuyên nhịn ăn cực đoan), tự động chặn thay thế bằng thông điệp an toàn hoặc nối khuyến cáo ở cuối lượt trả lời; mặc định tắt khi không truyền cờ.

---

## 7. Speculative Decoding không mất chất lượng (`engine/src/speculative.rs`)

### 7.1 Điều kiện sử dụng & nạp model nháp

- Kích hoạt bằng `--draft-model <path.gguf>` trên `generate`, `chat`, `bench`, hoặc `serve`.
- Kiểm tra tương thích lúc khởi tạo:
  1. Bảng từ (`vocab` và thứ tự token `0..V`) của `draft` và `target` phải **trùng khớp 100%** (so hash toàn bộ danh sách token).
  2. `bos` và `eos` phải khớp; `max_ctx` của hai phiên khớp nhau.
  3. Lệch → trả lỗi `AppError::Tokenizer("draft model không cùng tokenizer với target model")`.

### 7.2 Rollback KV cache `O(1)`: `KvCache::truncate`

Để huỷ các token nháp bị target từ chối mà không phải chạy lại từ đầu:

- **`KvCache::truncate(&mut self, new_len: usize) -> Result<()>`** (CPU): kiểm tra `new_len <= self.len`, sau đó gán `self.len = new_len` và `self.layer_lens.fill(new_len)` — **O(n_layers), 0 copy, 0 allocation**.
- **`GpuKvCache::truncate(&mut self, new_len: usize) -> Result<()>`** (GPU `wgpu` v3): cập nhật `self.len = new_len` trên struct host và uniform `n_kv` — **0 VRAM copy/alloc**.
- **`Session::truncate(&mut self, new_len: usize) -> Result<()>`**: đặt lại `self.pos = new_len` và gọi `kv.truncate(new_len)`.

### 7.3 Thuật toán Draft-Verify-Truncate (Lossless 100%)

Ở mỗi vòng lặp khi đang có vị trí xác nhận cuối cùng `committed_pos` (với logits đã biết hoặc nạp từ token xác nhận cuối cùng `last_tok`):

1. **Pha Draft (`K` bước):**
   - Lưu snapshot `grammar` (nếu có).
   - Chạy `draft_session.step(cur)` tối đa `K` lần (dừng sớm nếu gặp `eos`/`stop`), áp cùng `SamplerConfig` + `GrammarMatcher` để thu dãy token nháp `t_1 .. t_k` (`k <= K`) và phân phối xác suất đầy đủ `q_1 .. q_k`.
2. **Pha Verify (1 lần gọi target):**
   - Phục hồi snapshot `grammar` về trạng thái trước pha draft.
   - Đưa dãy `[last_tok, t_1, ..., t_{k-1}]` (hoặc `[t_1 .. t_k]` nếu `logits(last_tok)` đã có sẵn ở bước trước) qua **`target_session.forward_all(...)`** bằng **Batched Prefill GEMM** (CPU v2) hoặc **GPU Prefill** (v3) trong **1 lần đọc trọng số target duy nhất**, thu `k + 1` vector phân phối mục tiêu `p_1 .. p_{k+1}`.
3. **Pha Chấp nhận / Từ chối chuẩn Leviathan et al. (2023):**
   - **`temperature == 0.0` (greedy):** duyệt `i = 1..=k`; giữ `t_i` khi `t_i == argmax(p_i)`. Ngay khi gặp vị trí `r` lệch, dừng và chọn `next_tok = argmax(p_r)`.
   - **`temperature > 0.0` (sampling):** với mỗi `i = 1..=k`, rút `u ~ Uniform(0, 1)` từ `ChaCha20Rng`:
     - Nếu `u < min(1.0, p_i[t_i] / q_i[t_i].max(1e-12))`: **chấp nhận `t_i`** và đẩy `grammar` tiến 1 bước theo `t_i`.
     - Ngược lại (từ chối tại `r`): dựng phân phối hiệu chỉnh `p'_r[v] = max(0.0, p_r[v] - q_r[v])`, chuẩn hoá tổng về `1.0`, rồi rút 1 token bù `next_tok ~ p'_r` (chỉ có xác suất `> 0` trên các token hợp lệ với grammar vì cả `p_r` và `q_r` đều đã mask!).
   - Nếu cả `k` token đều được chấp nhận (và `t_k` chưa phải `eos`): rút thêm 1 token bonus `next_tok` từ `p_{k+1}`.
4. **Cập nhật KV cache:** gọi `draft_session.truncate(new_pos)` và `target_session.truncate(new_pos)` về đúng vị trí đã xác nhận, đồng bộ lại `last_tok = next_tok`.
5. **Adaptive `K` (`--draft-adaptive`):** theo dõi tỷ lệ chấp nhận trượt `ema_alpha`: nếu `ema_alpha > 0.80` tăng `K = (K + 1).min(8)`; nếu `ema_alpha < 0.45` giảm `K = (K - 1).max(1)`.

---

## 8. Continuous Batching & Prefix Caching (`engine/src/server/scheduler.rs`)

### 8.1 Slot Pool cố định & Phân bổ bộ nhớ

- Khi khởi động `engine serve --parallel S --ctx-size C` (mặc định `S = 4`, `C = 8192`):
  - Mỗi slot sở hữu dung lượng ngữ cảnh `slot_ctx = C / S` (kiểm tra `slot_ctx <= model.cfg.n_ctx` và `slot_ctx >= 128`).
  - Cấp phát sẵn mảng `slots: Vec<Slot>` gồm `S` `KvCache` + buffer `Scratch` dùng chung / theo slot.
  - Ở chế độ CPU v2 dùng `KV q8` trên model `Part A 78M`, `4 slot × 2048 ctx` chỉ tốn `4 × 16,5 MB = 66 MB` KV + `48 MB` trọng số ≈ **`~120 MB` tổng RAM** cho 4 phiên song song!

### 8.2 Prefix Caching theo Slot

Mỗi slot giữ `cached_tokens: Vec<u32>` (tối đa `slot_ctx` phần tử, cấp phát trước):
1. Khi một slot hoàn tất request, chuyển sang trạng thái `Idle` nhưng **giữ nguyên KV cache và `cached_tokens`** (chỉ xoá khi bị ghi đè).
2. Khi lấy request mới `req` từ hàng đợi:
   - Duyệt mọi slot `Idle`, tính `p = common_prefix_len(&slot.cached_tokens, &req.prompt_tokens)`.
   - Chọn slot có `p` lớn nhất (nếu cùng `p = 0`, chọn slot có thời gian rảnh lâu nhất).
   - Nếu `p == req.prompt_tokens.len()` (trùng trọn vẹn cả prompt!), lùi `p = p.saturating_sub(1)` để chạy ít nhất 1 bước tạo `logits` mới.
   - Gọi `slot.session.truncate(p)` và chỉ đưa phần đuôi `&req.prompt_tokens[p..]` vào pha `Prefilling`!

### 8.3 Iteration-level Scheduling & Gộp bước Decode

Mỗi tick của Scheduler loop:

1. **Nhận request mới / Huỷ request ngắt kết nối:** kiểm tra kênh lệnh từ `HttpServer`; đóng/giải phóng ngay mọi slot bị `cancelled`.
2. **Prefill có kiểm soát độ trễ (Chunked Prefill):** chọn tối đa **1** slot đang `Prefilling`, chạy 1 chunk kích thước tối đa `--prefill-chunk` (mặc định `128` token) qua `Batched Prefill GEMM` (CPU v2) hoặc `GpuSession` (v3). Nhờ giới hạn chunk nhỏ, các slot đang `Decoding` không phải chờ quá lâu khi có một prompt dài vừa nhảy vào.
3. **Gộp lô Decode (`Batched Decode Step`):**
   - Gom toàn bộ `B_act` slot đang ở trạng thái `Decoding` (`B_act >= 1`).
   - Nếu `B_act == 1`: chạy `step()` thông thường (`matvec`).
   - Nếu `B_act > 1`: chạy chung **1 lượt qua từng layer** bằng **`matmul` theo lô (`B = B_act`)** cho mọi phép chiếu tuyến tính (`Wq, Wk, Wv, Wo, Wgate, Wup, Wdown, Wout`) — **đọc trọng số `W` từ RAM/VRAM đúng 1 lần duy nhất cho cả `B_act` slot**, sau đó chạy phần Attention/KV riêng từng slot `s ∈ 0..B_act` trên `KvCache` tương ứng của slot đó!
4. **Grammar + Sample + Phát SSE:** sinh token kế tiếp cho từng slot trong `B_act`, giải mã UTF-8 an toàn (`decode_one`), kiểm tra `stop`/`eos`/`max_tokens`, đẩy delta qua kênh SSE về connection thread; nếu hoàn tất chuyển slot sang `Idle` (giữ `cached_tokens`).

---

## 9. Cấu trúc crate, Mã lỗi & Chính sách phụ thuộc

### 9.1 Chính sách phụ thuộc (`CODING_STANDARDS.md §1`)

- Bản CPU mặc định (`cargo build --release`) giữ nguyên **0 crate proc-macro**: chỉ có `memmap2 = "=0.9.5"` và `half = "=2.4.1"`.
- Feature `gpu-wgpu` từ v3 giữ nguyên trạng thái tuỳ chọn (`default = []`).
- **0 khối `unsafe` mới** trong toàn bộ mã v4 (`json.rs`, `grammar/`, `speculative.rs`, `server/`).

### 9.2 Mở rộng `AppError` (`engine/src/error.rs`)

| Variant mới | Mã thoát CLI (`§12.4`) | Khi nào trả về |
|---|---|---|
| `AppError::Grammar(String)` | `8` | JSON Schema / GBNF không hợp lệ, hoặc grammar rơi vào trạng thái chết không có token hợp lệ |
| `AppError::Server(String)` | `9` | Không bind được cổng HTTP, lỗi cấu hình server |

### 9.3 Cấu trúc module mở rộng từ v3

```text
engine/src/
├── error.rs                    # + Grammar(String) -> 8, Server(String) -> 9
├── kv_cache.rs                 # + KvCache::truncate(new_len)
├── model/forward.rs            # + Session::truncate(new_len), batched_decode_step(...)
├── tokenizer/template.rs       # + Role::Tool, <tool_call>, <tool_response>
├── json.rs                     # Parser & serializer JSON thuần Rust (0 proc-macro, depth limit)
├── speculative.rs              # SpeculativeSession, adaptive K, lossless verify + truncate
├── grammar/
│   ├── mod.rs                  # Public API Grammar, GrammarKind
│   ├── schema.rs               # Biên dịch JSON Schema -> pushdown rules
│   ├── gbnf.rs                 # Parser GBNF tối giản & state machine
│   ├── trie.rs                 # VocabTrie (Byte-Trie nén phẳng từ Bpe)
│   └── matcher.rs              # GrammarMatcher, allowed_mask bitset, Triggered <tool_call>, snapshot/restore
└── server/
    ├── mod.rs                  # ServerConfig, khởi động engine serve
    ├── http.rs                 # HTTP/1.1 parser/writer thuần std::net, CORS, Bearer auth, timeout, body limit
    ├── sse.rs                  # Chunked SSE emitter an toàn UTF-8 + stop sequence buffer
    ├── routes.rs               # /health, /v1/models, /v1/chat/completions, /v1/completions, /metrics
    ├── scheduler.rs            # Slot pool, Prefix Caching, iteration-level batching
    ├── tools.rs                # Render tools vào ChatML + trích xuất tool_calls JSON
    ├── metrics.rs              # Bộ đếm Prometheus text format
    └── guardrail.rs            # Kiểm tra từ khoá/quy tắc an toàn đầu ra (tuỳ chọn --guardrail)
```

---

## 10. Giao diện dòng lệnh (`engine serve` & cờ mới)

### 10.1 Lệnh mới: `engine serve`

```text
engine serve --model <path.gguf> [tuỳ chọn]
```

| Cờ | Mặc định | Ý nghĩa |
|---|---|---|
| `--host <ip>` | `127.0.0.1` | Địa chỉ lắng nghe |
| `--port <n>` | `8080` | Cổng HTTP |
| `--parallel <n>` | `4` | Số slot chạy đồng thời (`1..=16`) |
| `--ctx-size <n>` | `8192` | Tổng ngữ cảnh chia đều cho `--parallel` slot (mỗi slot `ctx / parallel`) |
| `--prefill-chunk <n>` | `128` | Số token prefill tối đa mỗi tick khi đang phục vụ decode song song |
| `--max-queue <n>` | `32` | Số request tối đa trong hàng đợi (vượt trả `503`) |
| `--max-body-bytes <n>` | `4194304` | Giới hạn body JSON request (4 MiB, vượt trả `413`) |
| `--api-key <key>` | rỗng (tắt) | Yêu cầu `Authorization: Bearer <key>` cho mọi `/v1/*` |
| `--cors-origin <orig>` | rỗng (tắt) | Giá trị header `Access-Control-Allow-Origin` |
| `--metrics` | tắt | Mở endpoint `GET /metrics` (Prometheus) |
| `--guardrail <path.json>` | rỗng (tắt) | Nạp tệp quy tắc kiểm soát nội dung đầu ra |

### 10.2 Cờ mới dùng chung trên `generate`, `chat`, `bench`, `serve`

| Cờ | Mặc định | Ý nghĩa |
|---|---|---|
| `--json-schema <path.json>` | rỗng | Ràng buộc đầu ra tuân thủ tệp JSON Schema (cho `generate`/`chat`) |
| `--grammar <path.gbnf>` | rỗng | Ràng buộc đầu ra tuân thủ ngữ pháp GBNF |
| `--draft-model <path.gguf>` | rỗng | Bật Speculative Decoding với mô hình nháp |
| `--draft-tokens <n>` | `4` | Số token nháp tối đa mỗi lượt (`1..=8`) |
| `--draft-adaptive` | tắt | Tự động điều chỉnh `K` theo tỷ lệ chấp nhận |

---

## 11. Kiểm thử và tiêu chí nghiệm thu

### 11.1 Bộ test tự động bắt buộc của v4

| File test | Nội dung kiểm tra bắt buộc |
|---|---|
| `tests/json.rs` | Round-trip UTF-8/tiếng Việt, surrogate pair, lồng sâu > 64 bị từ chối sạch, JSON lỗi cú pháp không panic |
| `tests/grammar.rs` | Biên dịch JSON Schema (`required`, `enum`, `additionalProperties: false`, nested object/array), GBNF, `VocabTrie` khớp duyệt vét cạn 100%, triggered `<tool_call>`, **100% chuỗi sinh bởi `selftest.gguf` parse được thành JSON hợp lệ**, snapshot/rollback, không cấp phát heap trong `GrammarMatcher::mask_logits` |
| `tests/speculative.rs` | `KvCache::truncate` khớp chạy lại từ đầu; từ chối khi draft ≠ target vocab; greedy (`T=0`) trùng **100% chuỗi id** với target chạy độc lập; sampling (`T>0`) kiểm định phân phối không lệch trên bài toán phân phối đồ chơi; speculative + grammar vẫn hợp lệ 100% schema |
| `tests/continuous_batching.rs` | 4 request song song độ dài lệch nhau (ngắn kết thúc sớm, slot được tái sử dụng ngay); logits từng slot khớp chạy tuần tự; Prefix Caching ở lượt 2 cắt giảm token prefill về chỉ phần đuôi mới; huỷ slot giữa chừng không rò rỉ |
| `tests/server_api.rs` | Dựng server trên `127.0.0.1:0` (port động): test `GET /health`, `GET /v1/models`, `GET /metrics`, `POST /v1/chat/completions` (`stream: true` SSE & `false`), `response_format: json_schema`, `tools` (`auto`/`required`), `POST /v1/completions`, `401` sai Bearer key, `413` vượt body, `503` đầy hàng đợi, tiếng Việt đa byte qua SSE **không bao giờ xuất hiện `U+FFFD`** |

### 11.2 Definition of Done v4

- [x] `cargo clippy --all-targets -- -D warnings` và `cargo clippy --all-targets --features gpu-wgpu -- -D warnings` sạch (0 cảnh báo).
- [x] `cargo test --release` xanh 100%, không có test nào bị `#[ignore]`; build mặc định giữ **0 crate proc-macro**.
- [x] Không có khối `unsafe` mới nào trong `src/json.rs`, `src/grammar/`, `src/speculative.rs`, `src/server/`.
- [x] `engine serve` chạy ổn định với `curl` / `Invoke-RestMethod` thực tế (đã xác minh streaming SSE + `include_usage`, `response_format: json_schema` `strict=true` trên `minimind-3-q4_k_m.gguf` và `tools` 4 hàm Phần A `search_recipe`/`add_to_pantry`/`create_shopping_list`/`get_nutrition` với `tool_choice="required"`).
- [x] Chạy benchmark đo Speculative và Continuous Batching / Prefix Cache trên máy thật, ghi Speculative vào [`bench/results.csv`](../bench/results.csv) (không UTF-8 BOM):
  - `VocabTrie::compute_mask`: `parta-78m` (24k) đạt `0.012 ms/tok` (đạt mục tiêu `< 1 ms/tok`); `qwen3-0.6b` (151k) đạt `6.134 ms/tok` (vượt mục tiêu lý tưởng `< 3 ms/tok`, dưới ngưỡng `< 10 ms/tok`).
  - Continuous Batching (`parta-78m-q4_k_m`, 4T CPU): 4-slot đạt `250.1 tok/s` vs 1-slot `167.5 tok/s` (`1.49×` trên CPU 4 luồng; thấp hơn mốc lý tưởng `>= 2.2×` do nghẽn băng thông/cache ở batch 4); Prefix Caching giảm TTFT Turn 2 từ `291.1 ms` xuống `69.2 ms` (**`-76.2%`**, đạt mục tiêu `>= 70%`).
  - Speculative (`qwen3-0.6b-f16` + `qwen3-0.6b-q4_k_m`, 8T CPU): `accept_rate = 97.4%` (`111/114`, `K=8`), decode `15.3 tok/s` vs F16 standalone `14.5 tok/s` (`1.06×` vì dùng cặp self-speculative cùng 28 layer thay vì draft `<= 0.15B` trên target lớn hơn; `parta-78m-f16` tổng hợp có logits nhiễu phẳng nên `accept_rate = 0.0%`).
- [x] Cập nhật [`CODING_STANDARDS.md`](../CODING_STANDARDS.md), [`engine/README.md`](../engine/README.md) và thêm [`engine/Dockerfile`](../engine/Dockerfile) multi-stage tối giản.

---

## 12. Hiệu năng mục tiêu của v4

| Tính năng | Điều kiện đo tham chiếu | Mục tiêu v4 |
|---|---|---|
| **Grammar Mask (`VocabTrie`)** | Vocab 24k (`Part A 78M`) / Vocab 151k (`Qwen3`) | **`< 1 ms/token`** (24k), **`< 3 ms/token`** (151k); 0 heap alloc |
| **Speculative Decoding** | Cặp cùng dòng/cùng vocab (draft ≤ 0,15B, target ≥ 0,6B) | Tăng tốc decode **1,5–2,5×**, acceptance rate **`≥ 60%`**, giữ 100% phân phối |
| **Continuous Batching** | `--parallel 4` trên `Part A 78M` hoặc `Qwen3-0.6B` | Tổng thông lượng decode (tok/s cộng dồn 4 slot) tăng **`≥ 2,2×`** so với 1 slot |
| **Prefix Caching** | Chung system prompt + `tools` 512 token, lượt 2+ | Giảm TTFT lượt 2+ **`≥ 70%`** |
| **HTTP/SSE Overhead** | Payload chat qua `127.0.0.1` | Phụ trội `< 2 ms/request` |

---

## 13. Phân rã công việc

| # | Công việc | Ước lượng | Phụ thuộc |
|---|---|---:|---|
| 1 | `json.rs` (parser + serializer RFC 8259) + `tests/json.rs` | 5 h | — |
| 2 | `grammar/` (`VocabTrie`, `gbnf.rs`, `schema.rs`, `matcher.rs` + snapshot/rollback) + `tests/grammar.rs` | 16 h | 1 |
| 3 | `tokenizer/template.rs` (`Role::Tool`, `<tool_call>`) + `server/tools.rs` + Triggered Grammar | 6 h | 2 |
| 4 | `KvCache::truncate` (CPU + GPU) + `speculative.rs` (adaptive K + lossless verify) + `tests/speculative.rs` | 10 h | 2 |
| 5 | `Session::batched_decode_step` + `server/scheduler.rs` (slot pool + Prefix Caching) + `tests/continuous_batching.rs` | 12 h | 4 |
| 6 | `server/http.rs`, `sse.rs`, `routes.rs`, `metrics.rs`, `guardrail.rs`, `engine serve` + `tests/server_api.rs` | 12 h | 1, 3, 5 |
| 7 | Kiểm thử thực tế với OpenAI SDK / 4 tool Phần A, benchmark CSV, `Dockerfile`, cập nhật `CODING_STANDARDS.md` & `README.md` | 5 h | 6 |
| | **Tổng** | **~66 h** | |

Chia thành 4 mốc:
- **M1 (JSON & Grammar):** việc 1–3 → sinh 100% JSON hợp lệ và `<tool_call>` chuẩn trên `selftest`/`78M`.
- **M2 (Speculative Decoding):** việc 4 → `KvCache::truncate` + verify lossless đạt parity 100% greedy & sampling.
- **M3 (Continuous Batching & Prefix Cache):** việc 5 → phục vụ `S` slot song song + gộp bước decode `matmul`.
- **M4 (HTTP Server OpenAI & Đóng gói):** việc 6–7 → `engine serve` chạy được với SDK ngoài, `tests/server_api.rs` và `Dockerfile` hoàn tất.

---

## 14. Rủi ro và cách né

| Rủi ro | Xác suất | Tác động | Cách né |
|---|---|---|---|
| **Grammar mask chậm trên vocab 151k** nếu duyệt từng token mỗi bước | cao | Rớt tok/s dưới mức đọc được | Dùng `VocabTrie` + `first_byte_mask` 256-bit cắt tỉa ngay tầng gốc (`§6.2`) |
| **Lệch phân phối ở Speculative Decoding** (quên `max(0, p - q)` hoặc lệch mask grammar giữa draft và target) | cao | Đánh mất tính lossless, làm lặp/hỏng câu trả lời | Bắt buộc dùng cùng `GrammarMatcher` snapshot khi draft & verify; kiểm định thống kê trong `tests/speculative.rs` |
| **Cắt giữa ký tự UTF-8 tiếng Việt hoặc lỡ phát nửa `stop` token qua SSE** | cao | Hiển thị ký tự `` hoặc lọt chuỗi `<\|im_end\|>` ra client | Dùng `decode_one` + hàng đợi đuôi `max_stop_len` byte trước khi đóng gói chunk SSE (`§5.4`) |
| **`KvCache::truncate` quên cập nhật `layer_lens` hoặc uniform GPU** | trung bình | Lỗi `KvPosMismatch` hoặc đọc nhầm key cũ sau rollback | Đồng bộ `self.len = new_len` và `layer_lens.fill(new_len)` trong 1 hàm duy nhất; test rollback ngay trong `tests/speculative.rs` |
| **Rò rỉ slot hoặc treo server** khi client đóng tab giữa chừng SSE | cao | Hết slot sau vài lượt huỷ | Bắt `BrokenPipe`/`ConnectionReset`, đánh dấu `cancelled` và thu hồi slot ở ngay tick scheduler kế tiếp |
| **Bị lợi dụng qua HTTP** (request khổng lồ, Slowloris, lộ cổng ra LAN) | trung bình | OOM hoặc treo socket | Bind mặc định `127.0.0.1`, giới hạn body 4 MB (`413`), timeout socket, `--api-key` so sánh hằng thời gian |

---

## Phụ lục A — Hợp đồng API `POST /v1/chat/completions` (ví dụ `tools` Phần A)

### A.1 Request mẫu với `tools` + `stream: true`

```json
{
  "model": "part-a-78m-q4_k_m",
  "messages": [
    {"role": "system", "content": "Bạn là người bạn đồng hành sống tối giản, ăn chay."},
    {"role": "user", "content": "Gợi ý món chay từ đậu hũ và cà chua."}
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "search_recipe",
        "description": "Tìm công thức món chay theo nguyên liệu",
        "parameters": {
          "type": "object",
          "properties": {
            "ingredients": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "max_minutes": {"type": "integer", "minimum": 5}
          },
          "required": ["ingredients"],
          "additionalProperties": false
        }
      }
    }
  ],
  "tool_choice": "auto",
  "temperature": 0.2,
  "stream": true
}
```

### A.2 Dòng SSE trả về khi hoàn tất `tool_calls`

```text
data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1733817500,"model":"part-a-78m-q4_k_m","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"search_recipe","arguments":"{\"ingredients\":[\"đậu hũ\",\"cà chua\"]}"}}]},"finish_reason":"tool_calls"}]}

data: [DONE]
```

---

## Phụ lục B — Mã giả đối chiếu vòng lặp Speculative Decoding lossless

```rust
fn speculative_step(
    draft: &mut Session<'_, '_>,
    target: &mut Session<'_, '_>,
    last_tok: u32,
    k_draft: usize,
    sampler_draft: &mut Sampler,
    sampler_target: &mut Sampler,
    grammar: Option<&mut GrammarMatcher>,
) -> Result<Vec<u32>> {
    let base_pos = target.pos();
    let g_snap = grammar.as_ref().map(|g| g.snapshot());

    // 1) Draft K token từ last_tok
    let mut draft_toks = Vec::with_capacity(k_draft);
    let mut draft_probs = Vec::with_capacity(k_draft);
    let mut cur = last_tok;
    for _ in 0..k_draft {
        let logits = draft.step(cur)?;
        let q = sampler_draft.distribution(logits, grammar.as_deref())?;
        let tok = sampler_draft.sample_from_probs(&q);
        draft_toks.push(tok);
        draft_probs.push(q);
        if let Some(g) = grammar.as_deref_mut() {
            g.advance(tok)?;
        }
        cur = tok;
        if draft.is_stop(tok) {
            break;
        }
    }

    // 2) Verify 1 lần trên target: chạy [last_tok, t_1 .. t_{k-1}] (hoặc cả t_k để lấy bonus)
    if let (Some(g), Some(snap)) = (grammar.as_deref_mut(), g_snap) {
        g.restore(&snap);
    }
    let mut verify_in = Vec::with_capacity(draft_toks.len() + 1);
    verify_in.push(last_tok);
    verify_in.extend_from_slice(&draft_toks);
    let target_logits = target.forward_all(&verify_in)?; // k + 1 vị trí

    // 3) So từng vị trí 0..draft_toks.len()
    let mut accepted = Vec::with_capacity(draft_toks.len() + 1);
    for i in 0..draft_toks.len() {
        let p = sampler_target.distribution(&target_logits[i], grammar.as_deref())?;
        let t = draft_toks[i];
        let ok = if sampler_target.is_greedy() {
            t == argmax(&p)
        } else {
            let ratio = (p[t as usize] / draft_probs[i][t as usize].max(1e-12)).min(1.0);
            sampler_target.next_f32() < ratio
        };

        if ok {
            accepted.push(t);
            if let Some(g) = grammar.as_deref_mut() {
                g.advance(t)?;
            }
        } else {
            // Từ chối ở vị trí i: `t_1..t_i` đã có trong KV ở `[base_pos + 1 .. base_pos + i + 1]`.
            // Token `corrected` chưa được nạp — nó trở thành `last_tok` cho lượt kế tiếp.
            let corrected = if sampler_target.is_greedy() {
                argmax(&p)
            } else {
                sampler_target.sample_residual(&p, &draft_probs[i])
            };
            accepted.push(corrected);
            if let Some(g) = grammar.as_deref_mut() {
                g.advance(corrected)?;
            }
            let new_len = base_pos + 1 + i;
            draft.truncate(new_len)?;
            target.truncate(new_len)?;
            return Ok(accepted);
        }
    }

    // 4) Toàn bộ k token nháp được chấp nhận:
    //    `target` đã xử lý tới `t_k` (pos = base_pos + 1 + k), còn `draft` mới tới `t_{k-1}` → nạp nốt `t_k` cho `draft`.
    if let Some(&last_draft) = draft_toks.last() {
        if !draft.is_stop(last_draft) {
            draft.step(last_draft)?;
        }
    }
    if let Some(last_logits) = target_logits.last() {
        let p_bonus = sampler_target.distribution(last_logits, grammar.as_deref())?;
        let bonus = sampler_target.sample_from_probs(&p_bonus);
        accepted.push(bonus); // trở thành `last_tok` cho lượt kế tiếp
        if let Some(g) = grammar.as_deref_mut() {
            g.advance(bonus)?;
        }
    }
    Ok(accepted)
}
```
