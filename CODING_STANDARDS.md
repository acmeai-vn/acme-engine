# Tiêu chuẩn viết code — ACME Engine

Tài liệu này là nguồn chuẩn duy nhất cho mọi đóng góp và review trong repo, bổ sung và làm rõ các quy ước kỹ thuật từ bộ đặc tả lưu trữ [`docs/specs/`](docs/specs/) (`B-v0` → `B-v7`, `B-ilp-quant`).

- Toolchain: `rust-version = "1.89"` (MSRV khai báo trong [`Cargo.toml`](Cargo.toml)), toolchain dùng để build/test được ghim trong [`rust-toolchain.toml`](rust-toolchain.toml).

---

## 1. Phụ thuộc tối thiểu & 0 proc-macro (`spec §6.1`)

- Crate `acme-engine` giữ **0 crate proc-macro** để `cargo check` và `cargo clippy` chạy được cả trên máy chưa cài Windows SDK / MSVC linker.
- Phụ thuộc runtime mặc định (ghim chính xác phiên bản trong `Cargo.toml`):
  - `memmap2 = "=0.9.5"` (`mmap` file GGUF)
  - `half = "=2.4.1"` (`f16` ↔ `f32`)
- Feature tuỳ chọn **`gpu-wgpu`** (`default = []`, `gpu-wgpu = ["dep:wgpu", "dep:pollster"]`):
  - `wgpu = { version = "=24.0.5", optional = true, default-features = false, features = ["wgc", "wgsl", "dx12", "metal"] }`
  - `pollster = { version = "=0.4.0", optional = true, default-features = false }`
- Feature tuỳ chọn **`gpu-vulkan`** (`gpu-vulkan = ["dep:ash"]`, có thể bật song song với `gpu-wgpu` qua `--gpu-backend <auto|cuda|vulkan|wgpu>`):
  - `ash = { version = "=0.38.0", optional = true, default-features = false, features = ["loaded"] }` (nạp động `vulkan-1.dll`/`libvulkan.so.1`, `0` C-SDK lúc build, shader SPIR-V biên dịch sẵn qua `include_bytes!`).
- Feature tuỳ chọn **`gpu-cuda`** (`gpu-cuda = []`):
  - **0 crate phụ thuộc thêm**, FFI `extern "C"` trực tiếp tới `libcuda` và `libcublasLt` cô lập trong `src/gpu_cuda/`, kernel nguồn tại `cuda/` (`6` module `.cu`, `60` kernel).
  - Bản build mặc định (`default`), `--features gpu-vulkan` và `--features gpu-cuda` **bắt buộc** giữ nguyên **0 crate proc-macro**.
- FFI hệ điều hành cho `--pin-threads` (`SetThreadAffinityMask` / `sched_setaffinity`) và `--large-pages` (`madvise(MADV_HUGEPAGE)`) được khai báo `extern` thủ công, không thêm crate `libc`/`windows-sys`.
- **Cấm** thêm `thiserror`, `clap`, `anyhow`, `bytemuck`, `fancy-regex`, `tracing`, `rand_chacha`, và từ v4 **cấm** thêm `serde`, `serde_json`, `tokio`, `hyper`, `axum`, `regex` (mọi tầng `json.rs`, `grammar/**`, `server/**` viết thuần `std`).
  - `AppError` viết tay `impl Display` + `impl std::error::Error`.
  - CLI tự parse `std::env::args()`.
  - RNG dùng `ChaCha20Rng` thuần Rust tự viết (chuẩn RFC 8439, tất định đa nền tảng).
  - JSON (`src/json.rs`), HTTP/1.1 + SSE (`src/server/http.rs`, `src/server/sse.rs`) và Pushdown Grammar + `VocabTrie` (`src/grammar/**`) viết thuần `std`, bảo toàn **0 crate proc-macro** trên bản build CPU mặc định.

---

## 2. Đường nóng decode không cấp phát (`spec §4.2 #3`)

- Sau khi `Session::new` và `Sampler::new` hoàn tất, **không cấp phát bộ nhớ heap** (`Vec::new`, `.to_vec()`, `String::new`, `vec![]`, resize ngầm) trong vòng lặp decode mỗi token (`Session::step` và `Sampler::sample`).
- Mọi buffer trung gian của forward pass nằm trong `model::scratch::Scratch`, bao gồm bảng `rope_cos`/`rope_sin` được tính **1 lần mỗi token** trước khi chạy các layer, `x_q8` (`Vec<BlockQ8_0>`, căn lề 32 byte) và `x_q8k` (`Vec<BlockQ8_K>`) cho lượng tử hoá kích hoạt động.
- (v2) KV cache `q8`/`f16` và `KvMode::Shift` hoạt động tại chỗ trên buffer đã cấp phát sẵn: dịch cửa sổ (giữ `sink_tokens`) và xoay lại RoPE bằng bảng delta âm (`fill_rope_tables_signed`) không được cấp phát heap. Từ v5, **`KV Q8` dùng lượng tử hoá sub-group `Q8_G`** (`G = 32` khi `head_dim % 32 == 0`, `G = 16` khi `head_dim % 16 == 0`, else `head_dim`; bộ đệm `k_s`/`v_s` kích thước `[n_layers, n_ctx, n_kv_heads * (head_dim / G)]` cấp phát 1 lần khi tạo `KvCache`). Buffer của Batched Prefill (`BatchScratch`, `MatmulScratch`) cấp phát 1 lần khi tạo `Session` (`--prefill-batch` hỗ trợ `1..=512`, mặc định `256`).
- (v5/v6) `RepackedWeights` (`src/model/repack.rs`) đóng gói trước các hàng `Q4_K`/`Q6_K`/`Q8_0`/`Q4_0` thành siêu khối 4-hàng (`#[repr(C, align(16))]`, `592/848/144/80 B`) hoặc 8-hàng (`#[repr(C, align(32))]`, `1184/1696/288/160 B`, chọn qua `--repack-width <4|8|auto>`, mặc định `auto` = `W4` trên CPU hiện tại) và ghép `QKV`/`QK+V`/`Gate+Up` khi `Model::load` (bỏ qua khi `--no-repack`). Trên đường nóng CPU (`v6`), `rmsnorm_quantize_*` / `swiglu_quantize_*` lượng tử hoá thẳng vào `s.x_q8` / `s.x_q8k` với `0` cấp phát heap, và `matvec` dùng `ThreadPool::parallel_for_mut_static` / `parallel_for_batch_static` không chạm biến atomic chung.
- Test `tests/zero_alloc.rs` phải bao phủ cả `Q4_K`/`Q6_K` repacked + fused norm/swiglu + `KV Q8_G` + `KvMode::Shift`.
- (v3/v5/v6) Trên đường GPU Full-GPU (`GpuSession::step_gpu`), **không cấp phát** `wgpu::Buffer` hay `wgpu::BindGroup` mới trong vòng lặp decode mỗi token (`test_gpu_full_decode_zero_buffer_alloc` & `test_gpu_flash_attn_splitk_matches_1pass_all_lengths`). Toàn bộ một bước decode (hoặc prefill chunk) gộp thành **đúng 1 `CommandEncoder` + 1 `ComputePass` + 1 `queue.submit`**, kèm `argmax_topk.wgsl` đọc về tối đa `128 * 8 B = 1.024 B`, fused `qk_norm_rope.wgsl` (với `dummy_rw` tránh alias 2 binding `read_write`), `matvec_*_subgroup.wgsl` dùng `array<vec4<f32>>` (chỉ bật khi `in_dim % 4 == 0 && x_offset % 4 == 0`, fallback `matvec_smem_pipeline` nếu lẻ), và Split-K Flash-Decoding (`flash_attn_decode_splitk.wgsl` khi `n_kv >= 128`, cấp phát sẵn `fa_split_meta_buf` / `fa_split_out_buf` lúc khởi tạo `GpuSession`).
- (v5/v6) Mọi shader WGSL trong `src/gpu/shaders/` phải giữ tổng kích thước `var<workgroup>` **<= `16.384 B` (`16 KB`)** và đặt mọi `workgroupBarrier()` / `subgroupAdd()` / `subgroupShuffleXor()` trong luồng điều khiển đồng nhất (uniform control flow).
- (v7/v7.1) Trên đường Native Vulkan Full-GPU (`VkSession::step_gpu` / `step_token_gpu_topk`), **0 cấp phát bộ nhớ/descriptor** trong vòng lặp decode (`test_vk_full_decode_zero_alloc`):
  - Toàn bộ pass chạy trong **1 `VkCommandBuffer` + 1 `vkQueueSubmit2` + 1 `VkFence`** với `VkDescriptorPool` tĩnh dựng sẵn, `vkCmdPushConstants` (`<= 64 B`, `0` `UniformRing`), và `vkCmdPipelineBarrier2` (`VK_KHR_synchronization2`).
  - (v0.8.2) Đóng gói cục bộ trong `gpu_vk/buffer.rs` nhóm 8 khối căn lề `uvec4` (`16 B`) cho `Q8_0` (`272 B / 256 pt`, `34.0 B/block`), `Q4_0`/`IQ4_NL` (`144 B / 256 pt`, `18.0 B/block`), `Q5_0` (`176 B / 256 pt`), và **`Q6_K` `105 × uvec4 = 1680 B / 8 blocks`** (0 byte rác, tail `1 + rem × 13`); GPU Token Embedding (`embed_tokens.comp`) giải mã trực tiếp `token_ids` khi tied 1 slab; hợp nhất `qk_norm_rope + kv_append` trên `FusedQkv`/`FusedQkSplitV`; `KVBits` dùng `E/D` `f16x2` transposed coalesced + Split-K `dp4a` + fused `Q8_1` out; `DEFAULT_GPU_PREFILL_CHUNK = 512`.
  - Prefill dùng `VK_KHR_cooperative_matrix` (`16×16×16` `f16×f16 + f32 -> f32`, `Wave32`, `19.0 KB` `uint`-LDS `128×64` `coopmat_128` — `BK=64`, `31.0 KB` LDS cho `q4_k`/`q6_k` — kèm direct `coopMatStore` + `f16x2` handoff cho `batch > 64 && row_count >= 64`, `<= 20 KB` `64×64` cho batch nhỏ, fallback `*_f16.comp` / `matmul_f32.comp` khi không có `coopmat`); decode dùng `SPV_KHR_integer_dot_product` (`dotPacked4x8EXT`, `128`-thread `Wave32` `4`-row/subgroup `uvec4` kèm `MUL_MAT_ADD` `pad0 = 1`) + kích hoạt `Q8_1` (`40 B = 10 × u32 / 32`, `uvec2` load ở `q4_k`/`q6_k`) và `GQA` register Flash-Decoding; mọi shader SPIR-V giữ tổng shared memory **`<= 32.768 B` (`32 KB`)** và chỉ sử dụng `barrier()` đồng nhất toàn workgroup.
  - Đọc lại kết quả lớn (`logits`, `hidden`, KV `download_range_to_cpu`) dùng `HostStaging` có `HOST_CACHED` nếu buffer `DeviceLocal` không gắn cờ `HOST_CACHED` (tránh đọc uncached Write-Combining chậm).
- `ops::rope_inplace` dùng stack buffer cho `head_dim <= 512` (chỉ fallback cấp phát với `head_dim` lớn bất thường).
- `Sampler::new` cấp phát trước `buf` và `probs` đủ dung lượng `vocab` ngay khi khởi tạo.
- (v4) `GrammarMatcher::compute_mask`, `GrammarMatcher::mask_logits` và `Sampler::sample_with_mask` **không được cấp phát bộ nhớ heap** trên vòng lặp decode (`tests/grammar.rs` kiểm chứng `ALLOC_COUNT == 0`).
- (v4) `batched_decode_step` ở chế độ Continuous Batching **bắt buộc** tái sử dụng `&ThreadPool` từ caller (cấm khởi tạo `ThreadPool::new` theo từng bước token).
- Trọng số lớn giữ dạng zero-copy qua `TensorView<'a>` trên `mmap`; không giải nén cả ma trận ra `Vec<f32>`.

---

## 3. Xử lý lỗi, kiểm tra biên & `unsafe` (`spec §7.1, §12.4, §13.1`)

- Mọi lỗi dùng `AppError` và ánh xạ đúng mã thoát CLI trong `spec §12.4`:
  - `2`: `Cli`
  - `3`: `Io`, `BadGguf`, `UnsupportedVersion`
  - `4`: `MissingMetadata`, `BadMetadataType`
  - `5`: `MissingTensor`, `ShapeMismatch`
  - `6`: `ContextOverflow`
  - `7`: `Gpu` (lỗi GPU / adapter / chưa bật feature `gpu-wgpu`)
  - `8`: `Grammar` (lỗi JSON Schema / GBNF / grammar rơi vào trạng thái chết)
  - `9`: `Server` (lỗi bind HTTP, request/scheduler server)
  - `1`: lỗi chung khác (`UnsupportedTensorType`, `KvPosMismatch`, `Tokenizer`, `InvalidInput`, `Unsupported`)
- **Không** dùng `unwrap()` / `expect()` ngoài module `#[cfg(test)]` và các bất biến hằng số đã chứng minh (ví dụ `args.split_first()` ngay sau khi kiểm `!args.is_empty()`). Khi đọc mảng byte cố định từ slice, dùng helper `take_array::<const N: usize>` thay cho `try_into().unwrap()`.
- **Không** `panic!` trên bất kỳ input nào từ người dùng hoặc file GGUF hỏng.
- Mọi lỗi phải nêu rõ **tên tensor / key metadata / đường dẫn file** cụ thể; lỗi `ShapeMismatch` phải in cả `expected` và `got`.
- API thư viện (`model`, `kv_cache`, `gguf`, `ops`, `tokenizer`, `quantize`) **không** trả `AppError::Cli` — dùng `InvalidInput`, `ShapeMismatch`, `ContextOverflow`, `KvPosMismatch`, hoặc variant chuyên biệt tương ứng.
- Chặn cấp phát quá mức do file GGUF độc hại (OOM abort): dù đã kiểm `len <= remaining()`, giới hạn dung lượng khởi tạo `Vec::with_capacity(len.min(65_536))` khi đọc mảng metadata.
- Slice trong `kv_cache` (`layer_k`, `layer_v`) phải kiểm tra biên và trả `Result`.
- `unsafe` chỉ được phép tại các điểm được phê duyệt và **bắt buộc** có chú thích `// SAFETY:` giải thích bất biến ngay phía trên:
  1. `Mmap::map` và lời gọi OS `mmap` prefetch (`PrefetchVirtualMemory` trên Windows / `posix_fadvise` + `madvise` trên Linux) trong `gguf::reader`.
  2. Đọc RSS đỉnh qua Win32 FFI (`K32GetProcessMemoryInfo`) trong `bench`.
  3. Các kernel SIMD `#[target_feature(enable = "...")]` trong `ops::simd::{avx2, avx512, neon}` (kể cả v5 `gemv_4rows_*`, `gemm_tile4_*`, `axpy_f16`/`f32`, và v6 `gemv_8rows_*`, `gemm_tile8_*`, `gemv_4rows_q8_0_vnni512`, `dot_i8_i8_vnni512`, `_mm_prefetch` có guard biên `blk_i + 2 < nb`), chỉ gọi sau khi `KernelTable` đã kiểm tra cờ CPU lúc chạy và kiểm tra biên slice ở hàm bao an toàn.
     - Do mọi `*Block8` dùng `#[repr(C, align(32))]` (kích thước `1184 / 1696 / 288 / 160 B` là bội của `32`, không phải `64`), các block ở chỉ số lẻ trong slice chỉ căn lề 32 byte → mọi lệnh nạp `zmm` từ `*Block8` trong `avx512.rs` **bắt buộc dùng `_mm512_loadu_si512`** (không dùng `_mm512_load_si512`).
     - (v2) `avx512` yêu cầu `is_x86_feature_detected!` cho `avx512f`, `avx512bw`, `avx512vl`, `fma`, `f16c`; nhánh VNNI (`_mm256_dpbusd_epi32` / `_mm512_dpbusd_epi32`) chỉ chạy khi thêm `avx512vnni`, nếu không phải fallback về đường `avx512bw`/`avx2`. Chỉ định `--kernel avx512` trên CPU không hỗ trợ phải trả `Err(AppError::Unsupported(...))`, không được `panic!`/SIGILL.
     - Mọi kernel mới (kể cả `*_x4`, `gemv_4rows_*`, `gemm_tile4_*`, `gemv_8rows_*`, `gemm_tile8_*`, `axpy_f16`/`axpy_f32`) phải có test đối chiếu với `scalar`.
  4. Điều phối lát cắt rời nhau (`RawMutSlice` / `Job` / `StaticBatchCtx` / `PanelCtx`) trong `thread_pool`, được bảo vệ bởi `WaitRemainingGuard` và phân vùng chunk/panel không chồng chéo.
  5. (v2) FFI best-effort `SetThreadAffinityMask` / `sched_setaffinity` trong `thread_pool` (`--pin-threads`) và `madvise(MADV_HUGEPAGE)` trong `kv_cache` (`--large-pages`, chỉ Linux). Lỗi từ OS bị bỏ qua (không ảnh hưởng tính đúng), không được `panic!`.
- (v3) Toàn bộ `src/gpu/**` và tầng trừu tượng `src/gpu_backend.rs` **không được chứa bất kỳ khối `unsafe` nào** (0 `unsafe`); chuyển slice sang `&[u8]` bằng bitshift/copy thuần Rust an toàn.
- (v7) Mọi lệnh giao tiếp Vulkan C ABI qua `ash` đều **cô lập kín trong `src/gpu_vk/**`** (`#6` trong danh sách phê duyệt):
  - Mọi khối `unsafe` và `unsafe impl` trong `gpu_vk/**` **bắt buộc** có chú thích `// SAFETY:` ngay phía trên.
  - Đọc/ghi SPIR-V byte slice sang `&[u32]` qua `chunks_exact(4)` + `u32::from_le_bytes` (`0` cast con trỏ).
  - Mọi tài nguyên Vulkan được bọc RAII (`VkContext`, `VkArenaAllocator`/`MemoryChunk`/`VkAllocatedBuffer`, `VkPipelines`, `VkSession`) với thứ tự `Drop` bảo đảm gọi `device.device_wait_idle()` **trước khi** huỷ fence, command pool, descriptor pool, pipeline, buffer, `VkDeviceMemory` và `VkDevice` / `VkInstance`.
- Toàn bộ `src/json.rs`, `src/grammar/**`, `src/speculative.rs`, `src/server/**` **không được chứa bất kỳ khối `unsafe` nào** (0 `unsafe`).
- `src/kvbits.rs`, `src/model/repack.rs`, `src/ops/matmul.rs`, `src/ops/flash_attn.rs`, `src/ops/norm.rs`, `src/ops/silu.rs`, `src/model/layer.rs`, và mọi hàm mới trong `src/kv_cache.rs` giữ **0 `unsafe`** (chỉ giữ lại duy nhất `#[cfg(target_os = "linux")] madvise` có sẵn tại `kv_cache.rs:167`).

---

## 4. Logging (`spec §6.1` ghi đè `§13.2`)

- Không dùng crate `tracing`. Dùng cờ `--verbose` kết hợp `eprintln!`.
- Khi bật `--verbose`, in đủ 5 mốc chuẩn ở `stderr`:
  - `gguf: mở <path>, <n> tensor, <bytes> MB`
  - `config: <arch> L=<n> d=<d> H=<h> Hkv=<hkv> D=<D> I=<I>`
  - `load: <ms> ms`
  - `prefill: <n> token, <ms> ms`
  - `decode: token <i> @ <ms>`

---

## 5. Bố cục module & phần mở rộng được chấp thuận (`spec §6`)

```text
src/
├── main.rs            # CLI & điều phối lệnh (serve, chat, generate, inspect, bench, quantize, selftest, version)
├── lib.rs             # Public API (kèm json, grammar, speculative, server, batched_decode_step)
├── error.rs           # AppError, Result (mã thoát 1..=9)
├── json.rs            # Parser/serializer JSON RFC 8259 thuần std (độ sâu <= 64, surrogate pair UTF-16, 0 unsafe)
├── grammar/           # (0 unsafe): mod, gbnf, schema, trie (VocabTrie), matcher (GrammarMatcher 0-alloc + snapshot/restore), cache (XGrammar)
├── speculative.rs     # (0 unsafe): SpeculativeRunner & PromptLookupRunner lossless
├── eagle3.rs          # (0 unsafe): sidecar EAGLE-3 MMEG v1 + Auto-Bypass
├── parity.rs          # (0 unsafe): NumericBridge per-layer cross-backend checker
├── server/            # (0 unsafe): mod, http (TCP + Bearer auth + CORS), routes (/health, /v1/models, /v1/*, /metrics),
│                      #             sse (StopStreamBuffer UTF-8 an toàn), scheduler (Continuous Batching + Prefix Cache + GrammarCache),
│                      #             tools (ToolDef/ToolChoice/extract_tool_calls), guardrail, metrics
├── gpu_config.rs      # DeviceMode (Auto/Cpu/Gpu), GpuBackend (Auto/Cuda/Vulkan/Wgpu), GpuOffload (Prefill=Hybrid/All/Layers), ngưỡng chunk/prompt
├── gpu_backend.rs     # (0 unsafe): hằng số layout 4-byte, pack_rows_for_gpu, estimate_vram_bytes, BackendSession thống nhất
├── cuda_build_spec.rs # Đặc tả biên dịch đa kiến trúc CUDA sm_75+ (build.rs dùng chung)
├── bench.rs           # Đo hiệu năng (kèm Speculative) + RSS đỉnh + xuất CSV (không BOM)
├── quantize.rs        # Chuyển đổi GGUF F32/F16 → Q8_0/Q4_0/Q5_0/IQ4_NL/Q4_K/Q4_K_M/Q6_K (+ --plan, fallback non-256, --verify)
├── thread_pool.rs     # ThreadPool cố định + spin-then-park + dynamic work-stealing (grain [1..16]) & static helper (+ parallel_for_panels, --pin-threads)
├── kv_cache.rs        # KvCache f32/f16/q8_g (sub-group G=32/16)/kvbits, KvMode strict/shift (sinks), truncate, --large-pages
├── kvbits.rs          # (0 unsafe, 0 alloc decode): sidecar MMKV v1 + Absorbed Latent Attention CPU (int4 group-32)
├── sampler.rs         # Sampler, SamplerConfig, ChaCha20Rng, sample_with_mask, sample_residual, sample_top_candidates
├── testkit.rs         # Sinh GGUF tổng hợp (mở rộng được chấp thuận)
├── gguf/              # reader (+ mmap prefetch), tensor (+ Q8_0/Q4_0/Q5_0/IQ4_NL/Q4_K/Q6_K decode_into), types, value
├── gpu/               # (#[cfg(feature = "gpu-wgpu")], 0 unsafe): device, buffer (+ fused QKV/GateUp), pipelines, kv_cache (+ Q8_G/truncate),
│                      # session (1-submit + Top-K + Split-K Flash-Decoding + qk_norm_rope), shaders/ (35 *.wgsl, <= 16 KB shared)
├── gpu_vk/            # (#[cfg(feature = "gpu-vulkan")], ash 0.38.0): device (VkContext/VkCaps), memory (VkArenaAllocator UMA/Staging),
│                      # buffer (VkModel + 8-block uvec4 Q8_0/Q4_0/IQ4_NL/Q5_0 + 105×uvec4 Q6_K), pipelines (Push Constants 64B, Wave32), kv_cache (VkKvCache + KVBits),
│                      # eagle (VkEagleDraft), session (VkSession 1-submit 0-alloc), shaders/ (56 *.comp + spv/*.spv đã kiểm chứng spirv-val)
├── gpu_cuda/          # (#[cfg(feature = "gpu-cuda")], 0 crate thêm): ffi, device, kv_cache, eagle, session (CUDA Graphs + cuBLASLt)
├── tokenizer/         # bpe (cache <= 10.000 mục, grammar_token_bytes, vocab_hash), bytes, pretok, template (+ Role::Tool)
├── model/             # config, weights (+ ModelLoadOptions / repack), repack (0 unsafe, song song std::thread::scope, 4-row align(16) & 8-row align(32) + fused QKV/GateUp),
│                      # layer (+ fused rmsnorm/swiglu+quant, forward_layer_batch, forward_layer_decode_multi), forward (SessionOptions, repack_width, batched_decode_step), scratch
└── ops/               # matvec (*_prequant_with), matmul (direct L1D multi-tile panel GEMM, batch=512), flash_attn (+ GQA KV-sharing), kquants, norm (rmsnorm_quantize_*), quant,
                       # rope, silu (swiglu_quantize_*), softmax, simd/{mod,scalar,avx2,avx512,neon} (+ gemv_{4,8}rows_*, gemm_mtile4_*, gemm_tile8_*, quant/swiglu/norm SIMD)
cuda/                  # 6 module .cu / 60 kernel: mmq_dp4a, prefill_gemm, flash_attn, kvbits_cuda, ops, eagle_cuda
```

**Phần mở rộng được chấp thuận so với `spec`:**
- Module `testkit` và lệnh CLI `selftest`, `version` phục vụ tự kiểm tra nhanh khi chưa tải checkpoint thật.
- `GgmlType::Other(u32)` kèm bảng kích thước khối lượng tử giúp lệnh `acme-engine inspect` hiển thị thông tin chính xác trước khi từ chối chạy tính toán các kiểu chưa hỗ trợ (hiện đã hỗ trợ: `F32`, `F16`, `Q4_0`, `Q5_0`, `IQ4_NL`, `Q8_0`, `Q4_K`, `Q6_K`; `Q2_K`, `Q3_K`, `Q5_K`, ... vẫn bị từ chối với `UnsupportedTensorType`).
- (v2) Lượng tử hoá K-quant **bắt buộc** fallback tự động khi `in_dim % 256 != 0`: `Q6_K → Q8_0`, `Q4_K → Q4_0`; số tensor fallback được log ra stderr khi chạy `quantize`.

---

## 6. Chất lượng mã nguồn & kiểm thử

- Không lặp lại nhánh logic giống nhau (ví dụ: hợp nhất `read_value`/`read_typed_value`, bảng `GgmlType`, `Builder` trong `testkit`, parser `--flag=value`).
- Dùng hằng số có tên (ví dụ `DEFAULT_MAX_NEW_TOKENS`, `DEFAULT_CTX_SIZE`) và `size_of::<f32>()` thay vì số trần rải rác.
- `cargo clippy --all-targets -- -D warnings`, `cargo clippy --features gpu-vulkan --all-targets -- -D warnings`, `cargo clippy --features gpu-wgpu --all-targets -- -D warnings` và `cargo clippy --features "gpu-wgpu,gpu-vulkan" --all-targets -- -D warnings` phải sạch hoàn toàn.
- `cargo test --release` (CPU mặc định: bao gồm `json`, `grammar`, `speculative`, `continuous_batching`, `server_api`, `v1_kernels`, `v2_features`, `v5_perf_kernels`, `v6_perf_kernels`, `quant_quality`, `zero_alloc`, `e2e`), `MM_REQUIRE_VULKAN=1 cargo test --release --features gpu-vulkan -- --test-threads=1` (`vk_parity`) và `MM_REQUIRE_GPU=1 cargo test --release --features gpu-wgpu -- --test-threads=1` (`gpu_parity`) phải xanh **100%**, không được đánh dấu `#[ignore]`.
- `cargo clippy --target aarch64-unknown-linux-gnu --lib -- -D warnings` (khi không có C cross-linker) hoặc `--all-targets` phải sạch hoàn toàn để kiểm chứng nhánh `ARM NEON`.
