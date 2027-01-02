<p align="center">
  <img src="assets/acme-engine-banner.webp" alt="ACME Engine — Engine suy luận GGUF Rust ít phụ thuộc (0 proc-macro) + GPU gốc" width="100%" />
</p>

<h1 align="center">ACME Engine</h1>

<p align="center">
  <strong>Engine suy luận LLM GGUF viết bằng Rust (0 proc-macro, tối thiểu dependency) + Kernel GPU gốc (CUDA / Vulkan 1.3)</strong>
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/acmeai-vn/acme-engine/blob/main/notebooks/acme_engine_cuda_colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" /></a>
  <a href="https://github.com/acmeai-vn/acme-engine/actions/workflows/ci.yml"><img src="https://github.com/acmeai-vn/acme-engine/actions/workflows/ci.yml/badge.svg" alt="CI status" /></a>
  <img src="https://img.shields.io/badge/Rust-2021%20%7C%201.89%2B-orange?logo=rust" alt="Rust 1.89+" />
  <img src="https://img.shields.io/badge/Vulkan-1.3%20coopmat%20%7C%20dp4a-00D4FF?logo=vulkan" alt="Vulkan 1.3 coopmat and dp4a" />
  <img src="https://img.shields.io/badge/CUDA-sm__75%2B%20cuBLASLt%20%7C%20Graphs-76B900?logo=nvidia" alt="CUDA sm_75+ cuBLASLt and CUDA Graphs" />
  <img src="https://img.shields.io/badge/Dependencies-0%20proc--macros-blue" alt="Zero proc-macro dependencies" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-AGPL--3.0--only-green" alt="AGPL-3.0-only License" /></a>
</p>

<p align="center">
  <a href="README.md">English</a> |
  <a href="README.vi.md">Tiếng Việt</a> ·
  <a href="docs/changelog.vi.md">Lịch sử phiên bản</a> ·
  <a href="docs/manual.vi.md">Sổ tay kỹ thuật</a> ·
  <a href="docs/architecture.vi.md">Kiến trúc</a> ·
  <a href="llms.txt">llms.txt</a>
</p>

**`ACME Engine`** (`acme-engine`) là engine suy luận mô hình ngôn ngữ lớn định dạng **GGUF** độc lập, **0 proc-macro, tối thiểu dependency** (mặc định chỉ `memmap2` và `half`), kết hợp kernel **NVIDIA CUDA `sm_75+`** C++/CUDA (`libcuda` + **CUDA Graphs** + **Split-K Flash-Decoding** + **WMMA FlashAttention-2 & MMQ prefill** + **PagedAttention** + **`KVBits`** + `Auto`/`cuBLASLt`, `6` file `.cu` / `74` kernel — có sẵn [Colab 1-click](notebooks/acme_engine_cuda_colab.ipynb)), **56 shader Vulkan 1.3 SPIR-V** (`coopmat` / `dp4a` + Small-Batch verify), fallback **`wgpu`** (`35` WGSL shader) và nhân **CPU AVX-512 VNNI / L1D-tiled**. Toàn bộ đóng gói trong **một file thực thi duy nhất**: tích hợp sẵn OpenAI HTTP/SSE server được tăng cường bảo mật (bounded worker pool, PagedAttention block KV 16 token, Prometheus histogram `acme_*`), **EAGLE-3 chạy trên GPU**, đoán trước **N-gram**, **XGrammar JSON Schema**, nén KV **KVBits** và lượng tử hóa **True-Fisher ILP**.

---

## Kết quả Benchmark: ACME Engine vs. `llama.cpp`

### Vulkan 1.3 & CPU (AMD Ryzen 7 7840HS + Radeon 780M, `Qwen3-0.6B`)

| Kịch bản đo | ACME Engine | `llama.cpp b13141` | Chênh lệch |
|-------------|-------------|--------------------|------------|
| **Vulkan `Q4_K_M`, `kv=q8` (`pp512`)** | **`2448.9 tok/s`** | `2374–2394 tok/s` | **Nhanh hơn `+2.3%..+3.1%`** |
| **Vulkan `Q4_K_M`, `kv=q8` (`tg128`)** | `79.1–80.7 tok/s` | `79.8–80.8 tok/s` | Ngang ngửa (`~100%`) |
| **Vulkan `ilp-fast + AquaPIC`, `kv=q8`** (`370 MB`, PPL `96.21`) | **`84.8 tok/s`** | `80.8 tok/s` | **Nhanh hơn `+5.0%`**, nhẹ hơn `31 MB` đĩa / `108 MB` RAM |
| **Vulkan `Q4_K_M`, `kv=f16` (`pp512 / tg128`)** | `2464.0 / 76.1 tok/s` | `2678.5 / 81.9 tok/s` | Theo dõi tối ưu `float16_t` & đồng bộ KV bench |
| **Vulkan EAGLE-3 GPU (`Q8_0`, `K=4`, `temp=0`)** | **`120.4–131.1 tok/s`** | `80.76 tok/s` (gốc) | **Nhanh hơn `+49%..+62%`** |
| **Vulkan `F16` EAGLE-3 GPU (`K=4..8`)** | **`50.2–77.4 tok/s`** | `~26–27 tok/s` (gốc) | **Nhanh hơn `1.9×–2.9×`** |
| **Vulkan `--draft-ngram 3` (`bench`)** | **`320.7 tok/s`** | `79.1 tok/s` (không draft) | **Nhanh hơn `4.05×`** |
| **Vulkan `--draft-ngram 3` (W1 lặp nguyên văn)** | **`266.1 tok/s`** | `85.2 tok/s` (không draft) | **Nhanh hơn `3.12×`** |
| **JSON Schema (`XGrammar` + GPU Top-K)** | **`82.68 tok/s`** | — | Độ trễ mask chỉ `0.007 ms/tok` |
| **CPU 8T `Q4_K_M`, `kv=q8` (`tg128`)** | **`61.7–63.5 tok/s`** | `33.7–37.0 tok/s` | **Nhanh hơn `+71%..+83%`** |
| **CPU 8T `Q4_K_M`, `kv=f16` (`pp512 / tg128`)** | `691.6 / 75.4 tok/s` | `1662 / 93.7–100.2 tok/s` | Chưa gộp `vcvtph2ps` & micro-kernel GEMM rộng |
| **`KVBits r=64` (`ctx=2304`)** | **`4.4 MB` KV**, `1004.8 / 62.0 tok/s` (`pp2048/tg128`) | — | **Nén KV `57.3×`** |

> Lưu ý CPU: mức dẫn `+71–83%` phía trên chỉ tính ở **`kv=q8`**. Khi so cấu hình CPU nhanh nhất của mỗi bên (`kv=f16`), `llama.cpp` hiện **nhanh hơn khoảng 20–25% khi decode** (`93.7–100.2` vs `75.4 tok/s`) và **nhanh hơn khoảng 2.4× khi prefill** (`1,662` vs `691.6 tok/s`).

### Native CUDA (Google Colab NVIDIA Tesla T4, `Qwen3-0.6B-Q4_K_M`)

| Kịch bản đo | ACME Engine (CUDA) | `llama.cpp` (CUDA) | Chênh lệch / Ghi chú |
|-------------|-------------------:|-------------------:|----------------------|
| **`kv=q8` (`pp512 / tg128`)** | **`19,645.8 / 292.6 tok/s`** *(Auto; `MMQ`: `3,754.0 /` **`294.8`**; `cuBLASLt`: `19,688.4 / 291.5`; No-Graphs: `19,581.4 / 292.8`)* | `10,158.6 / 256.6 tok/s` *(`-d 512`; `-d 0`: `284.2`)* | **`+93.4%` pp / `+14.0%` `-d 512` / `+3.0%` `-d 0`** (`TPOT p50 = 3.39 ms`) |
| **`kv=f16` (`pp512 / tg128`)** | **`20,326.4 / 293.6 tok/s`** | `11,454.9 / 285.9 tok/s` *(`-d 0`; `-d 512`: `272.8`)* | **`+77.4%` pp / `+7.6%` `-d 512` / `+2.7%` `-d 0`** (`TPOT p50 = 3.38 ms`) |
| **`kv=q8` (`pp2048 / tg128`)** | **`16,647.8 / 253.5 tok/s`** | `9,027.7 / 222.8 tok/s` *(`-d 2048`; `-d 0`: `280.4`)* | **`+84.4%` pp / `+13.8%` `-d 2048`** (`TPOT p50 = 3.92 ms`) |
| **`--draft-ngram 3 -k 8 --draft-adaptive`** | **`588.1 tok/s`** *(`19,229.7` pp, `89.7%` accept)* | `256.6 tok/s` *(`-d 512`)* | **Nhanh hơn `2.29×`** (`K=4` `96%`: `530.4`, `2.07×`) |
| **`KVBits r=64` (`ctx=2304`, `pp2048 / tg128`)** | **`4.4 MB` KV**, **`1,753.3 / 135.7 tok/s`** | — | **Nén KV `56.9×`** (`TPOT p50 = 7.34 ms`) |
| **Serve đa luồng `--parallel 8` (`c=1/4/8`, `kv=q8`, `--no-kv-paged`)** | **`287.4 / 611.0 / 799.4 tok/s`** *(`ready in 1.51s`, `66/74` prefix hits; `v0.12.4` peak `c=8`: `809.0`)* | — | **`+173.7%` (`2.74×`) ở `c=4`, `+228.3%` (`3.28×`) ở `c=8`** vs `v0.11.4` |
| **PagedAttention CUDA (`--kv-paged`, `--parallel 8`, `kv=q8`)** | **`234.2 / 457.7 / 562.3 tok/s`** *(`73/74` = `98.6%` hits xuyên slot, ctx động `1.548` tok, preemption `exact_match`)* | — | `-18.5% / -25.1% / -29.7%` vs `--no-kv-paged`; **`10/10` `cuda_parity` (`12.28s`)**, `0` block rò rỉ |
| **`Qwen3-4B-Q4_K_M` (`kv=q8`, `pp512 / tg128`, 3 lượt)** | **`2,412.6 ± 48.0 / 60.0 ± 0.3 tok/s`** *(`v0.11.3` peak pp: `2,636.7`)* | `1,939.74 / 48.85 tok/s` *(`-d 512`; `-d 0`: `52.20`)* | **`+24.4%` pp / `+22.8%` tg đúng độ sâu KV** (**`+14.9%` vs `-d 0`**) |
| **`Mistral-7B-Instruct-v0.3-Q4_K_M` (`kv=q8`, `--template auto --llamacpp-layout`, 3 lượt)** | **`1,409.0 ± 2.7 / 40.9 ± 0.1 tok/s`** | — | `TTFT 363.4 ms`, `TPOT p50 24.43 ms`, tự nhận diện SentencePiece BPE + `[INST]`, HTTP `200` `/v1/chat/completions` |
| **Soak test CUDA 60s (`Qwen3-0.6B`, `--parallel 4 --log-json`)** | **`1,192` req (`0` lỗi, `741` Keep-Alive, `RSS +0.11%`, `1,204/1,204` NDJSON hợp lệ)** | — | `P50/P95/P99 = 202.6/244.6/306.5 ms`, `slots_busy=0`, `ready in 1.57s` |

> Số liệu gốc & lệnh tái lập nằm tại [`benchmarks/`](benchmarks/README.md) ([`v0.12.4_colab_t4_qwen3_0.6b.json`](benchmarks/v0.12.4_colab_t4_qwen3_0.6b.json)). Tiến trình chi tiết từng phiên bản xem tại [`docs/changelog.vi.md`](docs/changelog.vi.md).

---

## Tính năng nổi bật

- **Siêu nhẹ, 0 proc-macro**: Rust 2021 (`1.89+`), mặc định chỉ dùng `memmap2` + `half`; bật `--features gpu-vulkan` chỉ thêm `ash` (tải động driver Vulkan khi chạy). Không dùng `serde`, `tokio`, `clap`, `anyhow`. Hỗ trợ cả tokenizer **GPT-2 BPE** lẫn **SentencePiece BPE (`llama`/`spm`) & Unigram Viterbi (`t5`/`unigram`)** cùng các chat template tích hợp (`auto`, `chatml`, `chatml-think`, `llama2`, `mistral`, `gemma`, `none`).
- **PagedAttention (`KV_BLOCK_SIZE = 16`) & Chia sẻ Prefix xuyên slot**: Cờ `--kv-paged` bật mặc định (tắt bằng `--no-kv-paged`) trong `serve` thay thế lát cố định `total_ctx / parallel` bằng pool KV vật lý dùng chung (`CpuPagedKvPool` trên CPU, `CudaKvPool` trên CUDA với 4 kernel paged mới nâng tổng lên `74/74`), băm chuỗi prefix 128-bit ref-counted, thu hồi LRU, kiểm soát admission, preemption ẩn (không lặp token SSE khi tiếp tục) và 4 metric Prometheus (`acme_kv_blocks_total`, `acme_kv_blocks_used`, `acme_kv_blocks_cached_prefix`, `acme_kv_preemptions_total`). Tự fallback cho `kvbits`, `--kv-mode shift`, speculative và Vulkan/`wgpu`.
- **Dùng chung trọng số CUDA đa slot & GPU Batched Decode (`B=2..16`)**: `Arc<CudaShared>` chia sẻ trọng số, `CUcontext`, `CUstream`, `CUmodule`s, `cuBLASLt` và vùng scratch giữa các slot `--parallel N` qua `CudaSession::clone_slot` / `clone_paged_slot` (không nhân bản VRAM trọng số). `batched_decode_step` / `batched_decode_step_argmax` gộp `B=2..16` token decode vào 1 lượt đọc trọng số với KV cache hoặc pool `CudaKvPool` dùng chung & vị trí độc lập từng slot, kernel `mmq_small` `uint4`/`SWAR` (`Q4_K`/`Q6_K`), và GPU batched Argmax `B×4 B` (`float4` `acme_batch_argmax`) ngay trong `scheduler.rs` (`74/74` kernel CUDA, gồm batched QK-norm/RoPE/KV-append, batched Split-K Flash-Decoding, biến thể paged và fused `mmq_small_q4_k_multi_dp4a` cắt launch `B=4/8` từ `620/956 → 284` rồi replay qua **batched CUDA Graphs `B=2..9`** (`1 cuGraphLaunch/bước`) kèm **`2-row/warp` `mmq_small`** và capture thread-local).
- **Backend Vulkan 1.3 gốc (`56` SPIR-V shader)**:
  - Prefill bằng `coopmat`, decode bằng `dp4a` cho `Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, `Q5_0`, `IQ4_NL`, `F16`.
  - **Small-Batch `dp4a` Verify (`B_TILE=9`)**: `mmq_small_{q4_k,q6_k,q4_0,q8_0}_dp4a.spv` (0 shared mem, 0 register spill), rút ngắn verify 5 token từ `47.9 → 18.2 ms` (`2.6×`).
  - **GPU EAGLE-3 Draft (`VkEagleDraft`)**: Sidecar 1 tầng `MMEG` v1 chạy hoàn toàn trên GPU (`Q8_0` mặc định, `Q4_0` qua `MM_EAGLE3_GPU_QUANT=q4`), giảm độ trễ nháp từ `10.3 → 1.63 ms/tok` (`6.3×`), kèm GPU batch argmax và tự động bypass `K=0`.
  - Fallback `wgpu` (`35` WGSL shader) cho DX12 / Metal.
- **CPU nhanh**: Repack tile `W4`/`W8`, AVX-512 VNNI & L1D-tiled micro-kernel, gộp QKV và Gate+Up.
- **Lượng tử hóa ILP & nén KV**: Pipeline Python [`tools/ilp_quant/`](tools/ilp_quant/) giải bài toán **True-Fisher ILP hai ràng buộc** + `acme-engine profile-kernels` + `acme-engine quantize --plan plan.json`. Hỗ trợ `Q8_0` KV và `KVBits` (`57.3×` ở `r=64`).
- **Server OpenAI & XGrammar**: HTTP/1.1 + SSE server (hỗ trợ HTTP/1.1 Keep-Alive, timeout suy luận `504`, log NDJSON `--log-json` và [`tools/soak_serve.py`](tools/soak_serve.py)), continuous batching, prefix cache, `/metrics` Prometheus, ràng buộc JSON Schema/GBNF và lệnh `parity` đối chiếu số học từng tầng giữa CPU & GPU.

---

## Tải nhanh bản dựng sẵn (Releases)

Tải binary biên dịch sẵn tách riêng theo từng backend tại [**GitHub Releases mới nhất**](https://github.com/acmeai-vn/acme-engine/releases/latest) (kèm `SHA256SUMS.txt` kiểm tra toàn vẹn):

| Backend | Phần cứng / Yêu cầu | Nền tảng |
|---------|---------------------|----------|
| **CPU** | Mọi x86-64 (AVX-512 VNNI / AVX2 / scalar), Linux ARM64 (NEON) hoặc Apple Silicon | Linux (`x86_64`, `aarch64`) · Windows · macOS (`arm64`) |
| **Native Vulkan 1.3** | GPU AMD / Intel / NVIDIA có driver Vulkan 1.3 (`coopmat` + `dp4a`) | Linux · Windows |
| **Native NVIDIA CUDA** | GPU NVIDIA Turing (`sm_75`) → Blackwell (`sm_120`); cần CUDA driver + `cuBLASLt` | Linux · Windows |
| **`wgpu`** | Fallback đa nền tảng DX12 / Metal / WebGPU | Linux · Windows · macOS (`arm64`) |

---

## Cài đặt & Sử dụng nhanh

```bash
# Build CPU mặc định
cargo build --release
./target/release/acme-engine selftest

# Build Native Vulkan 1.3 (khuyên dùng cho AMD / NVIDIA / Intel)
cargo build --release --features gpu-vulkan
./target/release/acme-engine bench --model Qwen3-0.6B-Q4_K_M.gguf --gpu-backend vulkan --kv-type q8 \
  --runs 5 --warmup 1 --json-out bench_qwen3.json

# Đo tải đồng thời server (1/4/8 client, TTFT/TPOT P95/P99) so với llama-server
python tools/bench_serve.py --url http://127.0.0.1:8080 --name acme-engine \
  --concurrency 1,4,8 --requests-per-level 8 --max-tokens 64 --json-out serve_acme.json
python tools/bench_serve.py --compare serve_acme.json serve_llama.json

# Chạy chat kèm EAGLE-3 GPU
acme-engine chat --model Qwen3-0.6B-Q4_K_M.gguf --gpu-backend vulkan --kv-type q8 \
  --eagle3-model qwen3-0.6b.eagle3 --draft-tokens 4

# Chạy server OpenAI-compatible HTTP/SSE (bounded worker pool + Prometheus histogram)
acme-engine serve --model Qwen3-0.6B-Q4_K_M.gguf --gpu-backend vulkan --kv-type q8 \
  --host 127.0.0.1 --port 8080 --max-connections 64 --write-timeout-ms 30000 \
  --api-key "$ACME_API_KEY" --metrics
```

---

## Triển khai Production

`acme-engine serve` dùng **bounded HTTP/1.1 worker pool** (`--max-connections`, `--http-workers`, `--read-timeout-ms`, `--write-timeout-ms`), từ chối request `Transfer-Encoding` (`501`) và header smuggling (`400`), trả `503` + `Retry-After: 1` khi quá tải, và xuất histogram Prometheus lock-free `acme_*` (`acme_ttft_ms`, `acme_tpot_ms`, `acme_queue_wait_ms`). **Không mở trực tiếp ra Internet công cộng** — hãy đặt sau **Nginx, Caddy hoặc Cloudflare** để xử lý TLS, HTTP/2, lọc IP và rate limiting:

```text
Internet → Cloudflare / Nginx / Caddy (TLS + Rate Limit) → acme-engine serve (127.0.0.1:8080)
```

---

## Backend NVIDIA CUDA gốc (`sm_75+`)

Triển khai đúng kiến trúc 0-dependency học từ [`jepa-rs`](https://github.com/acmeai-vn/jepa-rs): feature **`gpu-cuda = []`** (0 crate mới, 0 proc-macro), biên dịch `.fatbin` + PTX đa kiến trúc qua [`build.rs`](build.rs) & [`src/cuda_build_spec.rs`](src/cuda_build_spec.rs) (`ACME_CUDA_ARCHS`, `ACME_CUDA_CHECK_ONLY=1`), FFI trực tiếp `libcuda` + `libcublasLt` cô lập trong [`src/gpu_cuda/`](src/gpu_cuda/) với **6 module `.cu`** ([`cuda/`](cuda/): `mmq_dp4a.cu`, `prefill_gemm.cu`, `flash_attn.cu`, `kvbits_cuda.cu`, `ops.cu`, `eagle_cuda.cu` — **`74` kernel**, gồm PagedAttention), **`CUDA Graphs` (`cuGraphLaunch`)** cho cả decode `B=1` lẫn Batched `B=2..9` (`ACME_CUDA_GRAPHS=0` để tắt), `ACME_CUDA_PREFILL_MODE=auto|mmq|cublas`, và `--gpu-backend auto|cuda|vulkan|wgpu`.

Chạy `./scripts/build_cuda.sh` hoặc mở [Colab 1-click](notebooks/acme_engine_cuda_colab.ipynb) trên máy có GPU NVIDIA (T4 `sm_75` tới RTX 50xx `sm_120`) để biên dịch `.fatbin` và kiểm chứng `acme-engine parity --ref cpu --cand cuda`. *(Đã xác minh **`10/10` `cuda_parity` PASS (`12.28s`)** trên Google Colab NVIDIA Tesla T4 với `1-cos = 3.38e-10` — gồm cả PagedAttention `head_dim=8` và `head_dim=128` batch lẻ — **Cell 12 PagedAttention PASS** (`73/74` hit xuyên slot, ctx động `1.548` tok, preemption 8 block `exact_match`, `0` block rò rỉ), soak test 60s `0%` lỗi / `+0.11%` RSS, **`Mistral-7B-Instruct-v0.3-Q4_K_M` `1,409.0 / 40.9 tok/s`**, cùng `ACME_CUDA_CHECK_ONLY=1` trên `clippy`, `0` proc-macro và kiểm đếm `74/74` ký hiệu kernel.)*

---

## Tài liệu dự án

- [README (English)](README.md)
- [Lịch sử phiên bản & công nghệ](docs/changelog.vi.md)
- [Sổ tay kỹ thuật & so sánh llama.cpp](docs/manual.vi.md)
- [Thiết kế kiến trúc Rust](docs/architecture.vi.md)
- [Đặc tả v0–v7 & ILP](docs/specs/)
- [Quy chuẩn code](CODING_STANDARDS.md)
- [Tóm tắt cho AI (`llms.txt`)](llms.txt)

---

## Giấy phép

Phát hành theo giấy phép **`AGPL-3.0-only`**. Xem [LICENSE](LICENSE) để biết chi tiết.
