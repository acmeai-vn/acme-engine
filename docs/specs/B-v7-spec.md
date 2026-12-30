# Spec kỹ thuật — Engine suy luận v7 (Rust): Gói D — Native Vulkan Compute Backend

| Trường | Giá trị |
|---|---|
| Phiên bản tài liệu | 1.1 |
| Trạng thái | Đã duyệt v7 (`0.7.0`, commit `b5d3940`); đang triển khai bổ sung **`v7.1` (`0.7.1`)** |
| Phạm vi | Bản v7 (`0.7.0`) & bản tối ưu **`v7.1` (`0.7.1`)** của engine ở [`docs/B-engine-suy-luan-rust.md`](B-engine-suy-luan-rust.md) (**Gói D**: Backend Native Vulkan Compute `--features gpu-vulkan`) |
| Kế thừa | [`B-v0-spec`](B-v0-spec.md) · [`B-v1-spec`](B-v1-spec.md) · [`B-v2-spec`](B-v2-spec.md) · [`B-v3-spec`](B-v3-spec.md) · [`B-v4-spec`](B-v4-spec.md) · [`B-v5-spec`](B-v5-spec.md) · [`B-v6-spec`](B-v6-spec.md) |
| Nguyên tắc chủ đạo | **Đưa GPU Prefill (`2.500+ tok/s`) và GPU Decode (`85–92 tok/s`) ngang hoặc vượt `llama.cpp` Vulkan bằng `VK_KHR_cooperative_matrix` (`WMMA`), `float16_t` + `32 KB` LDS, `dotPacked4x8EXT` (`dp4a`) và Push Constants — giữ 0 C-SDK khi build, 0 proc-macro, và giữ song song `gpu-wgpu` / CPU thuần** |

---

## 1. Mục tiêu và phạm vi

### 1.1 Vì sao cần v7 (Gói D) tách riêng khỏi `gpu-wgpu`

Trong `v0.5.0` và lộ trình `v0.6.0` ([`B-v6-spec.md`](B-v6-spec.md)), backend `gpu-wgpu` (`wgpu =24.0.5` / `naga =24.0.0`) chạm trần kiến trúc của chuẩn WebGPU `WGSL` trên phần cứng thực tế (`AMD Radeon 780M` RDNA3):

| Giới hạn của `wgpu 24.0.5` (`WGSL`) | Năng lực bản địa trên Vulkan 1.3 (`llama.cpp ggml-vulkan`) | Tác động hiệu năng trên `Qwen3-0.6B` |
|---|---|---|
| Không hỗ trợ `VK_KHR_cooperative_matrix` (chỉ nhân FP32 ALU ~3.84 TFLOPS) | **`VK_KHR_cooperative_matrix`** (`WMMA` 16×16×16 FP16 đạt ~15.4 TFLOPS trên RDNA3) | Prefill GPU `783 tok/s` (`v0.5.0`) vs **`2.645 tok/s`** (`llama.cpp`) |
| Không hỗ trợ `enable f16;` & `var<workgroup> <= 16.384 B` | **`VK_KHR_16bit_storage` + `VK_KHR_shader_float16_int8` + `32 KB` LDS** | Gấp đôi sức chứa shared tile & nhân toán học `float16_t` |
| Không hỗ trợ `dot4I8Packed` | **`SPV_KHR_integer_dot_product` (`dotPacked4x8EXT`)** trên `Q8_1` | Tăng mật độ decode `Q4_K`/`Q8_0` lên **85–92 tok/s** |
| Phải đẩy ~140 dynamic uniform offset + barrier bảo thủ của `wgpu-core` | **Push Constants (`<= 128 B`) + `VK_KHR_synchronization2`** + memory Unified/ReBAR | Giảm chi phí submit/dispatch mỗi token decode GPU |

### 1.2 Phạm vi kỹ thuật của v7 (`0.7.0`)

| Hạng mục | Nội dung hỗ trợ ở v7 (`0.7.0`) |
|---|---|
| **Feature & Backend lựa chọn** | Thêm cargo feature **`gpu-vulkan = ["dep:ash"]`** song song với **`gpu-wgpu`** và bản CPU mặc định (`default = []`). Hỗ trợ chọn lúc chạy qua `--gpu-backend <auto|vulkan|wgpu>` (`auto`: ưu tiên `vulkan` nếu có driver Vulkan 1.3 hợp lệ → fallback `wgpu` → CPU). |
| **Tải động 0 C-SDK, 0 proc-macro** | Dùng crate **`ash = "=0.38.0"`** với `features = ["loaded"]` (`default-features = false`): tự `dlopen`/`LoadLibrary` `vulkan-1.dll` / `libvulkan.so.1` lúc chạy; **0 proc-macro crate**, **không cần** cài Vulkan SDK, CMake, hay trình biên dịch C++ khi `cargo build --features gpu-vulkan`. |
| **Prefill phần cứng (`coopmat` + `f16`)** | Chuỗi shader GLSL 4.60 biên dịch sẵn sang SPIR-V (`*.spv`): `matmul_{q4_k,q6_k,q8_0,q4_0}_coopmat.comp` dùng `VK_KHR_cooperative_matrix` (`16×16×16` `float16_t`, **32 KB LDS**, `VK_EXT_subgroup_size_control` ép `subgroup_size = 32` cho RDNA3 WMMA), kèm biến thể `matmul_*_f16.comp` cho GPU chưa có `coopmat`. |
| **Decode phần cứng (`Q8_1` + `dp4a`)** | Fused `rmsnorm_q8_1.comp` & `swiglu_q8_1.comp` lượng tử hoá kích hoạt sang `Q8_1` (`32 × i8 + f16 d + f16 s`), bộ shader `matvec_*_dp4a.comp` (`4 rows / subgroup`, `dotPacked4x8EXT`), Split-K `flash_attn_decode_splitk.comp` (`f16`/`f32`/`Q8_G`), `argmax_topk.comp`, và **Push Constants**. |
| **Single-Submit + 0 VRAM Alloc** | Mỗi bước decode GPU ghi vào `VkCommandBuffer` tái dùng sẵn → **1 `vkQueueSubmit` + 1 `vkWaitForFences`**, **0 `vkAllocateMemory` / `vkCreateBuffer` / `vkAllocateDescriptorSets`**, ưu tiên vùng `DEVICE_LOCAL | HOST_VISIBLE` (ReBAR / iGPU UMA) để đọc `Top-K` (`8..1.024 B`) không cần staging copy phụ. |
| **Chế độ Hybrid & Serve** | Tái sử dụng toàn bộ `GpuOffload::{Prefill, All, Layers(n)}`, `KvType::{F32, F16, Q8}` (`Q8_G`), `KvMode::{Strict, Shift}`, `truncate`, Grammar, Speculative, `engine serve` qua trait/enum backend thống nhất. |

---

## 2. Không nằm trong phạm vi (non-goals của v7)

| Không làm ở v7 | Lý do |
|---|---|
| Biên dịch GLSL → SPIR-V lúc runtime (`shaderc-rs` / `glslang` C++ FFI) | Tránh kéo trình biên dịch C++ / build script phức tạp; `.spv` được biên dịch trước bằng script chuẩn và nhúng tĩnh (`include_bytes!`) |
| CUDA (`cudarc`), ROCm HIP, hoặc Metal Objective-C riêng | DX12 & macOS Metal tiếp tục chạy qua `gpu-wgpu` |
| Multi-GPU / Tensor Parallelism / PagedAttention khối ảo vLLM | Giữ mô hình đơn GPU cá nhân; PagedAttention để v8+ |
| Thay thế hoặc xoá bỏ `gpu-wgpu` | `gpu-wgpu` giữ nguyên **0 `unsafe`** làm backend di động (DX12, Metal, hoặc khi không dùng `gpu-vulkan`) |

---

## 3. Sản phẩm bàn giao (Deliverables)

| # | Sản phẩm | Tệp đích dự kiến |
|---|---|---|
| D1 | Lớp trừu tượng Backend GPU thống nhất cho `Session` / `inspect` / `bench` | `engine/src/gpu_backend.rs` *(mới)*, [`engine/src/gpu_config.rs`](../engine/src/gpu_config.rs), [`engine/src/model/forward.rs`](../engine/src/model/forward.rs), [`engine/src/main.rs`](../engine/src/main.rs) |
| D2 | Tầng RAII Vulkan `ash`: loader động, device/extension negotiation, arena VRAM & iGPU UMA, command pool, descriptor slab & pipeline cache | `engine/src/gpu_vk/{mod,device,memory,buffer,pipelines,kv_cache,session}.rs` *(mới)* |
| D3 | Bộ compute shader GLSL 4.60 & nhị phân SPIR-V (`*.comp`, `spv/*.spv`) + script biên dịch/kiểm chứng `spirv-val` | `engine/src/gpu_vk/shaders/{*.comp,spv/*.spv}`, `engine/tools/compile_vk_shaders.{ps1,sh}` *(mới)* |
| D4 | Tích hợp `Cargo.toml` (`gpu-vulkan = ["dep:ash"]`), `0 proc-macro` trên cả CPU mặc định & `gpu-vulkan` | [`engine/Cargo.toml`](../engine/Cargo.toml), [`engine/Cargo.lock`](../engine/Cargo.lock) |
| D5 | Bộ kiểm thử `engine/tests/vk_parity.rs` (`MM_REQUIRE_VULKAN=1`) | `engine/tests/vk_parity.rs` *(mới)* |
| D6 | Benchmark đối đầu `llama.cpp b13141` + cập nhật tài liệu | [`bench/results.csv`](../bench/results.csv), [`CODING_STANDARDS.md`](../CODING_STANDARDS.md), [`engine/README.md`](../engine/README.md), [`docs/B-engine-manual.md`](B-engine-manual.md) |

---

## 4. Kiến trúc Backend Native Vulkan (`engine/src/gpu_vk/`)

### 4.1 Phụ thuộc & Ranh giới `unsafe` nghiêm ngặt

1. **`Cargo.toml` (`0 proc-macro` ở mọi tổ hợp không có `wgpu`):**
   ```toml
   [features]
   default = []
   gpu-wgpu = ["dep:wgpu", "dep:pollster"]
   gpu-vulkan = ["dep:ash"]

   [dependencies]
   memmap2 = "=0.9.5"
   half = "=2.4.1"
   ash = { version = "=0.38.0", optional = true, default-features = false, features = ["loaded"] }
   ```
   - Kiểm chứng bắt buộc bằng `cargo tree --edges normal,build,dev` và `cargo tree --features gpu-vulkan --edges normal,build,dev`: **0 proc-macro crate**.
2. **Kiến trúc cô lập `unsafe` (`CODING_STANDARDS.md §3`):**
   - Khác với `gpu/` (`gpu-wgpu`, giữ **0 `unsafe`** tuyệt đối), `gpu_vk/` giao tiếp trực tiếp với Vulkan C ABI qua `ash` nên bắt buộc sử dụng `unsafe`.
   - Mọi `VkDevice`, `VkBuffer`, `VkDeviceMemory`, `VkPipeline`, `VkCommandPool`, `VkFence` phải được bọc trong **struct RAII riêng tư trong `gpu_vk/`** (không `pub` raw Vulkan handle ra ngoài `gpu_vk/`), đảm bảo thứ tự huỷ chuẩn (`device_wait_idle()` trong `Drop` của `VkContext` sau khi drop hết child handle nhờ thứ tự field trong Rust struct).
   - Mọi khối `unsafe` đều có chú thích `// SAFETY:` giải thích vòng đời handle, căn lề con trỏ, phạm vi bộ nhớ đã map, và kích thước Push Constant.
   - Tuyệt đối **không** thêm `unsafe` ở `gpu/`, `gpu_backend.rs`, `model/`, `server/`, `grammar/`, `kv_cache.rs`.

### 4.2 Thương lượng Vulkan 1.3 & Mở rộng phần cứng (`gpu_vk/device.rs`)

Khi khởi tạo `VkContext`:
1. Tải động thư viện hệ thống (`ash::Entry::load()`); nếu không có `vulkan-1.dll` / `libvulkan.so.1`, trả `Err(AppError::Gpu(...))` để `--gpu-backend auto` rơi êm về `wgpu` hoặc CPU (**không panic**).
2. Xác định năng lực từng `VkPhysicalDevice` qua `vkGetPhysicalDeviceProperties2` & `vkGetPhysicalDeviceFeatures2`:
   - `subgroup_size_control`: `min_subgroup_size`, `max_subgroup_size`, `max_compute_workgroup_subgroups`.
   - `coopmat`: gọi `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`, tìm cấu hình `(M=16, N=16, K=16, A=f16, B=f16, C=f32, Result=f32, Scope=Subgroup)`.
   - `dp4a`: kiểm `shaderIntegerDotProduct` (`integerDotProduct4x8BitPackedSignedAccelerated` & `MixedSignednessAccelerated`).
   - `f16_int8`: kiểm `storageBuffer16BitAccess`, `shaderFloat16`, `shaderInt8`.
   - `max_shared_mem`: đọc `limits.maxComputeSharedMemorySize` (thường `65.536 B` trên RDNA3/RTX, chọn tile dùng **`<= 32.768 B` (`32 KB`)** để đạt occupancy >= 2 workgroup/CU).
3. Kích hoạt `VK_KHR_synchronization2`, `VK_EXT_subgroup_size_control`, và chọn queue family hỗ trợ `VK_QUEUE_COMPUTE_BIT` (ưu tiên Dedicated Compute Queue hoặc Graphics+Compute Queue phù hợp với driver).

### 4.3 Bộ cấp phát VRAM, Unified Memory & Zero-Alloc Decode (`gpu_vk/memory.rs`, `session.rs`)

- Phân loại 3 pool memory từ `VkPhysicalDeviceMemoryProperties`:
  1. `VRAM` (`DEVICE_LOCAL_BIT`): trọng số, `GpuKvCache`, buffer kích hoạt.
  2. `UMA_OR_REBAR` (`DEVICE_LOCAL_BIT | HOST_VISIBLE_BIT | HOST_COHERENT_BIT`): dùng ngay nếu có (Radeon 780M chia sẻ RAM hệ thống hỗ trợ map thẳng) cho `cand_out_buf` (`<= 1.024 B`), `token_id`, staging đầu/cuối — **triệt tiêu copy `VkBuffer -> Staging` phụ trên iGPU**.
  3. `STAGING` (`HOST_VISIBLE_BIT | HOST_COHERENT_BIT | HOST_CACHED_BIT`): fallback cho dGPU khi `DEVICE_LOCAL` không map được trực tiếp.
- **Arena Sub-allocation:** gộp các tensor nhỏ (như `attn_norm`, `q_norm`, `k_norm`, hoặc activation scratch) thành ít `VkDeviceMemory` block căn lề `max(nonCoherentAtomSize, 256)` để tránh chạm trần `maxMemoryAllocationCount` (4.096 trên một số driver).
- **1-Submit Decode (`VkSession::step_vk`):**
  - Cấp phát cố định `2` `VkCommandBuffer` (hoặc 1 với `VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES = false`) + 1 `VkFence` + descriptor set cố định lúc tạo `VkSession`.
  - Mọi tham số từng dispatch (`layer, out_dim, in_dim, batch, pos, scale, ...`) truyền qua **`vkCmdPushConstants`** (`<= 64 B`) — **0 `UniformRing`, 0 `write` dynamic offset**.
  - Giữa các kernel phụ thuộc dùng `vkCmdPipelineBarrier2` (`COMPUTE_SHADER | SHADER_WRITE` → `COMPUTE_SHADER | SHADER_READ`), chỉ đồng bộ memory barrier cần thiết.

---

## 5. Thiết kế Shader GLSL 4.60 → SPIR-V (`engine/src/gpu_vk/shaders/`)

### 5.1 Prefill `matmul_{q4_k,q6_k,q8_0,q4_0}_coopmat.comp` (`VK_KHR_cooperative_matrix`, `32 KB` LDS)

Mỗi shader khai báo:
```glsl
#version 460
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_memory_scope_semantics : enable
#extension GL_KHR_cooperative_matrix : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : enable
```
- Pipeline `matmul_*_coopmat` gắn `VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT { required_subgroup_size = 32 }` (khi `minSubgroupSize <= 32 <= maxSubgroupSize` như AMD RDNA3 `Wave32` WMMA và NVIDIA `Warp32`) để khớp đúng kích thước phần cứng `16×16×16`.
- **Chiến lược tile (`BM = 64, BN = 64, BK = 32` trên `float16_t`, shared `= 16 KB` cho 1 buffer hoặc `32 KB` double-buffered):**
  - `shared float16_t w_smem[64 * 40];` (`BK + 8` padding tránh bank conflict = `5.120 B`, double buffer = `10.240 B`)
  - `shared float16_t x_smem[64 * 40];` (`5.120 B`, double buffer = `10.240 B`)
  - Tổng shared memory `<= 20.480 B` (hoặc `BM=128, BN=64, BK=32` `<= 32.768 B` chọn bằng hằng số biên dịch SPIR-V).
  - Trong vòng lặp `K`: nạp song song & giải nén trực tiếp trọng số `Q4_K`/`Q6_K`/`Q8_0`/`Q4_0` → `float16_t` vào `w_smem`, đồng thời ép kiểu `X` (`f32` → `float16_t`) vào `x_smem`.
  - Mỗi subgroup `Wave32` tính cụm `coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>` × `coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>` cộng dồn vào `coopmat<float32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>` (`coopMatMulAdd`), rồi xuất `float32_t` ra `out_buf` qua `coopMatStore`.
- **Fallback không `coopmat` (`matmul_*_f16.comp`):** khi GPU không có `VK_KHR_cooperative_matrix`, dùng `float16_t` `vec4/f16vec4` + `32 KB` LDS (vẫn nhanh hơn `wgpu` FP32 `16 KB`).

### 5.2 Fused `rmsnorm_q8_1.comp`, `swiglu_q8_1.comp` & `matvec_*_dp4a.comp` (`SPV_KHR_integer_dot_product`)

1. **Định dạng kích hoạt `Q8_1` trong VRAM (`40 B / 32 phần tử` = `10 × uint32_t`):**
   - Mỗi block `32` phần tử gồm: `float32_t d_x` (1 word) + `uint32_t bsum_packed` (`2 × int16_t` cho nửa thấp/cao `sum(q)` khử bias `-min * sum(x)` của `Q4_K`/`Q4_0` và `-32 * d * s` của `Q6_K`) + `int8_t qs[32]` (`8 × uint32_t` packed). Dùng `f32 d_x` thay vì `f16 d` giúp tránh tràn `float16_t` trên activation outlier lớn của Qwen3 mà không làm chậm decode (`dp4a` dùng chung 1 thanh ghi).
2. **`rmsnorm_q8_1.comp` & `swiglu_q8_1.comp`:**
   - Khi `batch == 1` (decode) và trọng số kế tiếp là lượng tử hoá: tính `rmsnorm` (hoặc `swiglu`), tìm `absmax` từng nhóm 32 bằng `subgroupMax`, lượng tử hoá sang `i8` + ghi thẳng `q8_1_buf` (`36 B/block`) — loại bỏ bước đọc `f32` trong mọi kernel `matvec_*_dp4a`.
3. **`matvec_{q4_k,q6_k,q8_0,q4_0}_dp4a.comp`:**
   - Khai báo `#extension GL_EXT_integer_dot_product : enable`.
   - Mỗi subgroup (`required_subgroup_size = 64` trên RDNA3 hoặc `32` trên NVIDIA) tính **4 hàng** đồng thời: nạp 1 lần `uint32_t xq_packed` từ `q8_1_buf` vào thanh ghi, chạy **`dotPacked4x8EXT`** với cả 4 hàng (`u8` × `i8` không tràn, chính xác từng bit), dùng `subgroupAdd` rút gọn 1 lần và ghi 4 kết quả `f32`.

### 5.3 Flash-Attention Vulkan (`flash_attn_prefill_coopmat.comp` & `flash_attn_decode_splitk.comp`)

- **Prefill (`flash_attn_prefill_coopmat.comp`):** tính khối `Br × Bc` trên `float16_t` (`coopmat` cho `Q·K^T` và `P·V` khi `head_dim % 16 == 0`), đọc thẳng `KV f32`, `KV f16`, hoặc `KV Q8_G` (`G = 32/16`).
- **Decode (`flash_attn_decode_splitk.comp` + `reduce`):** tách `n_kv` thành `S = 4..8` split, dùng `subgroupAdd` và Push Constants, đạt băng thông đỉnh đọc KV `f16`/`Q8_G`.

### 5.4 Biên dịch SPIR-V & Reproducibility (`engine/tools/compile_vk_shaders.{ps1,sh}`)

- Toàn bộ tệp nguồn `.comp` lưu trong `engine/src/gpu_vk/shaders/` kèm file `.spv` đã tối ưu lưu trong `engine/src/gpu_vk/shaders/spv/`.
- Script `engine/tools/compile_vk_shaders.{ps1,sh}` biên dịch mọi `.comp` bằng `glslc --target-env=vulkan1.3 -O` (hoặc `glslangValidator -V --target-env vulkan1.3`) và chạy **`spirv-val --target-env vulkan1.3`** để xác thực tính hợp lệ SPIR-V trước khi commit.
- Người dùng build `cargo build --release --features gpu-vulkan` **không cần** chạy script hay cài Vulkan SDK — Rust nhúng thẳng `spv/*.spv` bằng `include_bytes!`.

---

## 6. CLI, Tích hợp Backend, Kiểm thử & Definition of Done

### 6.1 Cờ CLI & `inspect --gpu`

- `--gpu-backend <auto|vulkan|wgpu>` *(cho `generate`, `chat`, `bench`, `serve`)*:
  - `auto` *(mặc định)*: nếu binary bật `gpu-vulkan` và tìm được thiết bị Vulkan 1.3 hợp lệ → chọn `vulkan`; ngược lại nếu bật `gpu-wgpu` → chọn `wgpu`; ngược lại → CPU.
  - `--gpu-backend vulkan` trên binary không bật `gpu-vulkan` trả lỗi rõ ràng `AppError::Gpu(...)` (**mã thoát `7`**).
- `engine inspect --gpu`: mở rộng hiển thị cả khả năng Vulkan 1.3 nếu có: `coopmat=true/false`, `f16=true/false`, `dp4a=true/false`, `lds_bytes=...`, `uma_rebar=true/false`.

### 6.2 Bộ kiểm thử `engine/tests/vk_parity.rs` (`MM_REQUIRE_VULKAN=1`)

| Test trong `vk_parity.rs` | Yêu cầu kiểm chứng |
|---|---|
| `test_vk_device_discovery_and_capabilities` | Phát hiện Vulkan adapter (skip êm nếu không set `MM_REQUIRE_VULKAN=1` và máy không có ICD Vulkan; fail nếu `MM_REQUIRE_VULKAN=1` mà không thấy device). |
| `test_vk_coopmat_and_f16_gemm_parity` | Đối chiếu `matmul_{q4_k,q6_k,q8_0,q4_0}_coopmat` & `*_f16` với CPU (`max_abs < 1e-2`) trên mọi shape chuẩn + tail (`out=37, 128`, `batch=5, 17, 33, 64`). |
| `test_vk_dp4a_gemv_q8_1_matches_cpu` | Đối chiếu `rmsnorm_q8_1 + matvec_*_dp4a` với CPU `matvec_with` (`cos > 0.999`, `max_abs < 1e-2`). |
| `test_vk_flash_attn_prefill_and_decode_parity` | Parity Flash-Attention Vulkan (`f32`, `f16`, `Q8_G` `G=16` và `G=32`, kèm `KvMode::Shift` & `truncate`) khớp CPU (`cos > 0.9999`). |
| `test_vk_full_forward_qwen3_and_minimind3` | Parity end-to-end prefill + 16 bước decode greedy trên `MiniMind-3` / `Qwen3-0.6B` / `Part A 78M` (`cos > 0.9999`, argmax trùng 100% ở token hợp lệ). |
| `test_vk_full_decode_zero_alloc` | Xác nhận **0 cấp phát bộ nhớ VRAM / descriptor / buffer** trong suốt 24 bước `step_vk` + `shift` + `Top-K`. |
| `test_vk_chunked_prefill_1024_no_tdr` | Prefill 1.024 token với `--gpu-prefill-chunk 256` không lỗi TDR/device-lost. |
| `test_vulkan_build_keeps_zero_proc_macros` | Kiểm chứng `cargo tree` với bản mặc định và `--features gpu-vulkan` giữ **0 crate proc-macro**. |

### 6.3 Definition of Done v7

- [x] `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo clippy --features gpu-wgpu --all-targets -- -D warnings`, `cargo clippy --features gpu-vulkan --all-targets -- -D warnings`, `cargo clippy --features "gpu-wgpu,gpu-vulkan" --all-targets -- -D warnings` đều **0 cảnh báo**.
- [x] `cargo test --release` và `MM_REQUIRE_VULKAN=1 cargo test --release --features gpu-vulkan -- --test-threads=1` và `MM_REQUIRE_GPU=1 cargo test --release --features gpu-wgpu -- --test-threads=1` xanh **100%**.
- [x] `cargo tree --edges normal,build,dev` (mặc định) và `cargo tree --features gpu-vulkan --edges normal,build,dev` đều giữ **0 proc-macro**.
- [x] Toàn bộ `unsafe` mới chỉ nằm trong `engine/src/gpu_vk/` với `// SAFETY:` đầy đủ và `Drop` RAII đúng thứ tự.
- [x] Benchmark đối đầu trực tiếp `llama.cpp b13141` (`-ngl 99 -pg 512,128`), ghi kết quả vào [`bench/results.csv`](../bench/results.csv) (0 UTF-8 BOM) và cập nhật [`CODING_STANDARDS.md`](../CODING_STANDARDS.md), [`engine/README.md`](../engine/README.md), [`docs/B-engine-manual.md`](B-engine-manual.md).

---

## 7. Hiệu năng mục tiêu của v7 (`0.7.0`, Native Vulkan)

Đo trên máy chuẩn `AMD Ryzen 7 7840HS + AMD Radeon 780M Graphics` (`Qwen3-0.6B`, `pp512 / tg128`, 8T):

| Cấu hình đo (`Qwen3-0.6B`, Full-GPU) | `v0.5.0` (`wgpu`) | `llama.cpp b13141` (`Vulkan -ngl 99 -pg 512,128`) | Mục tiêu `Engine B v7` (`gpu-vulkan`) | Lý do vượt / đạt |
|---|---:|---:|---:|---|
| **`Q4_K_M` · Full-GPU `KV f16`** | `783.4 / 66.6` | `2645.12 / 81.59` | Prefill **`>= 2.500–2.800`** · Decode **`>= 85–92 tok/s`** | **`VK_KHR_cooperative_matrix` + `32 KB` LDS** + **`dp4a` `Q8_1`** + iGPU UMA ReBAR |
| **`Q4_K_M` · Full-GPU `KV q8`** | `759.9 / 66.5` | `2366.10 / 81.98` | Prefill **`>= 2.400–2.700`** · Decode **`>= 85–92 tok/s`** | **Bằng/vượt `llama.cpp`** cả Prefill & Decode + giữ Top-1 `77.78%` (`Q8_G`) |
| **`Q8_0` · Full-GPU `KV f16`** | `653.3 / 39.8` | `2489.29 / 45.56` | Prefill **`>= 2.450–2.750`** · Decode **`>= 48–52 tok/s`** | **Bằng/vượt `llama.cpp` `Q8_0`** ở cả Prefill & Decode |
| **`MiniMind-3` (`64M`) · Full-GPU `KV q8`** | `3797.2 / 409.8` | — | Prefill **`>= 8.000`** · Decode **`>= 600 tok/s`** | Xoá hoàn toàn chi phí driver `wgpu` |

### Kết quả đo thực tế cùng thời điểm trên commit `b5d3940` (`0.7.0`, `pp512 / tg128`, 8T)

| Cấu hình đo (Full-GPU) | `Engine B wgpu` (`b5d3940`) | `Engine B vulkan` (`b5d3940`) | `llama.cpp b13141` (`Vulkan -ngl 99 -p 512 -n 128 -r 3`) | Nhận xét so với `wgpu` & `llama.cpp` |
|---|---:|---:|---:|---|
| **`Qwen3-0.6B Q4_K_M` · `KV f16`** | `785.32 / 68.68` | **`1577.90 / 75.72`** *(load `122.5 ms`, RSS `1038.5 MB`, first `0.325 s`)* | `2657.90 ± 23.26 / 81.54 ± 0.62` | Prefill **`2.01×` `wgpu`** (**59.4%** `llama.cpp`); Decode **92.9%** `llama.cpp` |
| **`Qwen3-0.6B Q4_K_M` · `KV q8`** | `768.36 / 71.72` | **`1567.39 / 78.68`** *(load `117.2 ms`, RSS `1038.6 MB`, first `0.327 s`)* | `2394.35 ± 21.61 / 81.02 ± 0.99` | Prefill **`2.04×` `wgpu`** (**65.5%** `llama.cpp`); Decode **97.1%** `llama.cpp` |
| **`Qwen3-0.6B Q8_0` · `KV f16`** | `673.77 / 40.31` | **`1339.97 / 42.12`** *(load `136.7 ms`, RSS `1945.4 MB`, first `0.382 s`)* | `2532.38 ± 7.62 / 45.66 ± 0.14` | Prefill **`1.99×` `wgpu`** (**52.9%** `llama.cpp`), giảm RSS **`391 MB`**; Decode **92.2%** `llama.cpp` |
| **`MiniMind-3` (`64M`) `Q4_K_M` · `KV q8`** | `3766.85 / 498.73` | **`6690.96 / 530.38`** *(load `5.8 ms`, RSS `166.0 MB`, first `0.077 s`)* | — | Prefill **`1.78×` `wgpu`**, Decode **`+6.3%`**, first token nhanh gần **`1.8×`** (`0.077 s` vs `0.136 s`) |

> **Ghi chú thực tế:** Decode `dp4a` đã tiến sát trần băng thông iGPU LPDDR5 của `llama.cpp` (**92–97%**); Prefill `coopmat` (`BK=64`) tăng gấp đôi so với `wgpu` (`~1.58k` vs `~0.79k tok/s`) và đạt ~53–65% `llama.cpp` (do tile `BM=64` 1-buffer thay vì `BM=128` 2-buffer của `llama.cpp`, có thể tối ưu thêm về sau nếu cần).

---

## 8. Phân rã công việc (6 Seams dọc)

| Seam | Nội dung | Thời gian ước lượng | Phụ thuộc |
|---|---|---:|---|
| **1** | `gpu_backend.rs` + `gpu_config.rs` (`--gpu-backend`) + `Cargo.toml` (`ash =0.38.0` `loaded`, 0 proc-macro) + `gpu_vk/{device,memory,buffer}.rs` | 1.5 ngày | — |
| **2** | Pipeline SPIR-V loader + `tools/compile_vk_shaders.{ps1,sh}` (`spirv-val`) + compute cơ bản (`rmsnorm`, `rope`, `swiglu`, `add`, `argmax_topk`, `kv_append`, `kv_shift_rope`) | 1.5 ngày | Seam 1 |
| **3** | Prefill `matmul_{q4_k,q6_k,q8_0,q4_0}_{coopmat,f16}.comp` (32 KB LDS, `Wave32` WMMA) + `test_vk_coopmat_and_f16_gemm_parity` | 2 ngày | Seam 2 |
| **4** | Decode `rmsnorm_q8_1`, `swiglu_q8_1` & `matvec_{q4_k,q6_k,q8_0,q4_0}_dp4a.comp` (`dotPacked4x8EXT`) + `test_vk_dp4a_gemv_q8_1_matches_cpu` | 1.5 ngày | Seam 2 |
| **5** | `flash_attn_prefill_coopmat.comp` & `flash_attn_decode_splitk.comp` + `VkSession` (1-submit, 0 alloc, Hybrid KV sync) + toàn bộ `tests/vk_parity.rs` | 2 ngày | Seam 3, 4 |
| **6** | Benchmark đối đầu `llama.cpp b13141`, tối ưu tile/subgroup RDNA3, kiểm thử toàn diện & cập nhật docs | 1 ngày | Seam 1–5 |

---

## 9. Rủi ro và cách né

| Rủi ro | Cách phát hiện sớm | Cách xử lý |
|---|---|---|
| Kích thước subgroup `coopmat` khác nhau giữa AMD RDNA3 (`Wave32`) và RDNA3 default (`Wave64`) | Kiểm `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` + `required_subgroup_size = 32` | Đặt tường minh `VK_EXT_subgroup_size_control` (`required_subgroup_size = 32` cho shader `coopmat`; `64` trên RDNA3 cho `dp4a` GEMV nếu nhanh hơn); fallback tự động sang `*_f16.comp` nếu driver không hỗ trợ |
| Sai số `float16_t` tràn trên outlier kích hoạt (`Qwen3` Layer 2 có thể lớn) | `test_vk_full_forward_qwen3_and_minimind3` so `cos_f32` với CPU `f32` | Tích luỹ `coopmat` bằng **`float32_t` accumulator** (`coopMatMulAdd` `f16 × f16 + f32 -> f32`); kẹp trước giá trị đưa vào `f16` (`clamp(-65504.0, 65504.0)`) |
| Rò rỉ hoặc double-free handle Vulkan / crash lúc tắt process | Chạy lặp tạo/huỷ `VkSession` trong `tests/vk_parity.rs` + Vulkan Validation Layers (`VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` lúc dev) | Đóng gói mọi handle vào RAII wrapper, gọi `device_wait_idle()` trước khi giải phóng memory/pipeline/command pool |
| Windows TDR (`WATCHDOG 141`) khi prompt dài chạy `coopmat` | `test_vk_chunked_prefill_1024_no_tdr` | Giữ nguyên chia chunk `--gpu-prefill-chunk` (`256` mặc định, trần `512`) và `vkQueueSubmit` + `vkWaitForFences` từng chunk |
| Lệch giữa `.comp` và `.spv` nhúng sẵn | Kiểm tra timestamp / checksum trong CI hoặc test | Gắn comment phiên bản & kiểm tra bằng `tools/compile_vk_shaders` (`glslc` + `spirv-val`) mỗi lần sửa shader |

---

## Phụ lục A — Khung GLSL `matmul_q4_k_coopmat.comp` & `matvec_q4_k_dp4a.comp`

```glsl
// 1) Khung Prefill CoopMat (Wave32 trên RDNA3 / NVIDIA): M=16, N=16, K=16 FP16 -> F32
#version 460
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_memory_scope_semantics : enable
#extension GL_KHR_cooperative_matrix : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in; // 4 × Wave32 WMMA
layout(push_constant) uniform Push {
    uint slab_rows;
    uint total_out_dim;
    uint in_dim;
    uint batch;
    uint row_offset;
    uint x_offset;
} p;

const uint BM = 64u, BN = 64u, BK = 32u, PAD = 8u;
shared float16_t w_smem[BM * (BK + PAD)]; // 64 × 40 × 2B = 5.120 B
shared float16_t x_smem[BN * (BK + PAD)]; // 64 × 40 × 2B = 5.120 B (<= 11 KB, vừa 32 KB kể cả double-buffer)

void main() {
    // 4 subgroup đảm nhiệm tile 2×2 các ma trận 16×16 → phủ 64×64 đầu ra
    coopmat<float32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> acc[2][2];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j)
            acc[i][j] = coopmat<float32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
    // Vòng lặp K: nạp + giải nén Q4_K → float16_t vào w_smem, X → float16_t vào x_smem, barrier(),
    // rồi coopMatLoad + coopMatMulAdd qua 2 lát K=16, barrier(), rồi coopMatStore ra f32 out_buf.
}
```

```glsl
// 2) Khung Decode dp4a 4-row/subgroup: dùng dotPacked4x8EXT trên Q4_K (u8 nibble) × Q8_1 (i8)
#version 460
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_arithmetic : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_EXT_integer_dot_product : enable

// Mỗi block Q8_1 kích thước 36 B: uint32_t qs[8] + f16vec2 ds (d, s = sum(x))
// acc_i32 += sc_sub * dotPacked4x8EXT(w_u4_packed_4bytes, x_i8_packed_4bytes)
// Kết quả block = xb.d * (d_w * sum_pos_i32) - (dmin_w * sum_mins_dot_s)
```

---

## 10. Đặc tả bổ sung v7.1 (`0.7.1`) — Gói tối ưu vi kiến trúc RDNA3 vượt `llama.cpp`

Sau đối chiếu thực tế bản `0.7.0` (`b5d3940`) với `llama.cpp b13141`, bản **`v7.1` (`0.7.1`)** xử lý triệt để các nút thắt vi kiến trúc trong `gpu_vk/` và điều phối prefill chunk, giữ nguyên toàn bộ bất biến (`0` crate mới, `0` proc-macro ở `default` & `gpu-vulkan`, `0 unsafe` ngoài `gpu_vk/**`, `0` cấp phát VRAM/heap trong vòng decode).

### 10.1 Đóng gói 8 khối `uvec4` cho `Q8_0`/`Q4_0` + GPU Token Embedding + Chunk `512` + Fused `qk_norm_rope + kv_append`

1. **Đóng gói 8 khối căn lề 16 byte (`gpu_vk/buffer.rs` cục bộ — không chạm `gpu/` `wgpu`):**
   - `Q8_0` đóng gói theo siêu nhóm 8 block (`256` phần tử → `68 × u32 = 17 × uvec4 = 272 B` = **`34.0 B/block`**, giảm `5.88%` băng thông DRAM và 100% căn lề `uvec4`): `words 0..3` chứa 8 scale `f16`, `words 4..67` chứa `8 × 8` word `qs`; nếu `rem = n_blocks % 8 > 0`, phần đuôi giữ `4 + rem * 8` `u32` (cũng căn 16 byte).
   - `Q4_0` đóng gói theo siêu nhóm 8 block (`256` phần tử → `36 × u32 = 9 × uvec4 = 144 B` = **`18.0 B/block`**, giảm `10.0%` băng thông DRAM và 100% căn lề `uvec4`): `words 0..3` chứa 8 scale `f16`, `words 4..35` chứa `8 × 4` word `qs`; nếu `rem > 0`, phần đuôi giữ `4 + rem * 4` `u32`.
2. **GPU Token Embedding (`embed_tokens.comp`):**
   - Khi `tie_embeddings && upload_output` và `output` nằm trong 1 slab (`omat.slabs.len() == 1`), giải mã trực tiếp `token_ids` từ buffer `output` sẵn có trên VRAM (`0 B` VRAM trọng số phụ): chỉ truyền `4 B`/token khi decode và `2 KB`/chunk (`512` token) khi prefill thay vì giải nén trên CPU + copy `2 MB`.
3. **Chunk `512` mặc định & Fused `qk_norm_rope + kv_append`:**
   - Nâng `DEFAULT_GPU_PREFILL_CHUNK` từ `256` lên **`512`** (`pp512` chạy trọn trong **1 `vkQueueSubmit2` duy nhất**).
   - Hợp nhất ghi KV cache (`kv_k`/`kv_v`/`kv_ks`/`kv_vs`) trực tiếp vào `qk_norm_rope.comp` khi `is_qkv_fused` (`FusedQkv` / `FusedQkSplitV`, cờ `flags & 16u`, kèm `flags & 32u` bỏ ghi `K` ngược về `q_buf` khi decode), xoá `28` dispatch `kv_append` + `28` global barrier mỗi lượt trên `Qwen3-0.6B` (giữ `kv_append` riêng cho nhánh `Split`).

### 10.2 Đường nóng Decode (`Wave32` `128`-Thread `16`-Row `uvec4` `dp4a` + `MUL_MAT_ADD` + GQA Register Flash-Decoding)

1. **`matvec_{q4_k,q6_k,q8_0,q4_0}_dp4a.comp` (`Wave32` `128`-Thread `uvec4` + `MUL_MAT_ADD`):**
   - Chạy ở cấu hình RDNA3 full occupancy **`128` luồng/WG** (`local_size_x = 32, local_size_y = 4`, `0 B` LDS, `0` barrier), mỗi Wave32 tính **`4` hàng đầu ra** (**`16` hàng / workgroup**), đọc `w_v4[]` 128-bit (`uvec4` cho `Q4_K`/`Q8_0`/`Q4_0`) và dùng lại `q8_in` trong thanh ghi cho cả 4 hàng.
   - Hỗ trợ cờ `pad0 != 0` (`MUL_MAT_ADD`): cộng dồn trực tiếp `y_out += sg` vào `x_buf` tại `attn_out` và `ffn_down` khi chạy `dp4a`; `ffn_norm` (`mode = 2` / `3`) và `attn_norm` tầng kế (`mode = 2` / `3`) đọc thẳng `x_buf` và xoá bước `add_inplace` cuối tầng khi `down_dp4a` bật.
2. **Subgroup Quantize & Giảm Barrier (`rmsnorm_q8_1`, `swiglu_q8_1`, `quantize_q8_1`, `qk_norm_rope`, `argmax_topk_pass1`):**
   - Biên dịch ở chế độ **`Wave32`** (`supports_wave32 && has_subgroup_arithmetic`), thay cây giảm kích thước qua LDS bằng `subgroupMax`/`subgroupAdd` + `subgroupBarrier()` (`0` workgroup `barrier()` trong vòng block của `rmsnorm_q8_1`, `swiglu_q8_1`, `quantize_q8_1`, và nhánh nhanh `1`-barrier Wave32 greedy trên `argmax_topk_pass1`).
   - Thêm cờ `mode & 4u` (`SKIP_F32_OUT`) cho `rmsnorm_q8_1.comp`, hỗ trợ `row_offset` để `output_norm` prefill chỉ chạy `1` workgroup thay vì `batch` workgroup, và bỏ ghi `gate[i] = y` ở `swiglu_q8_1.comp` khi `ffn_down` chạy `dp4a`.
3. **GQA Register-Resident Flash-Decoding + Fused `Q8_1` Output:**
   - `flash_attn_decode_splitk_part.comp` (`local_size_x = 32, local_size_y = 4`, `req_wave32 = true`): khi `(pad2 & 1u) != 0u` (`group_sz <= 8 && head_dim <= 128 && (head_dim & 3) == 0`), gộp toàn bộ `group_sz` Q-head cùng nhóm GQA vào 1 workgroup (`grid = (n_kv_heads, split_count, 1)`), phát song song tải `K`/`V` vào thanh ghi, tích luỹ Online Softmax trong thanh ghi với `0` barrier trong vòng lặp token và gộp 2 đầu GQA trong **1 barrier** duy nhất (`g_cnt == 2`).
   - Khi `(pad2 & 2u) != 0u` (`(head_dim & 31) == 0` và `Wo` chạy `dp4a`), `flash_attn_decode_splitk_reduce.comp` (`Wave32`) và `flash_attn_decode.comp` lượng tử hoá thẳng kết quả ra `q8_1_buf`, xoá `28` dispatch `quantize_q8_1` + barrier trước `Wo`.

### 10.3 Đường nóng Prefill (`128×64` `uint`-LDS `coopmat` + Packed `f16x2` Activation + Register-`mQ` Flash-Attention)

1. **Bộ 5 shader `matmul_{f16,q8_0,q4_0,q4_k,q6_k}_coopmat_128.comp`:**
   - Tile **`BM = 128, BN = 64, BK = 32`** (`local_size_x = 128` = `4` Wave32, `req_wave32 = true`, mỗi Wave32 giữ `4×2 = 8` accumulator `16×16`), dùng `shared uint` (`smem_a[128 * 20]`, `smem_b[64 * 20]`, `smem_c[4 * 256]`, tổng LDS **`19.0 KB <= 32 KB`**, `3` WG/WGP), tự chọn khi `batch > 64 && row_count >= 64`; ghi thẳng bằng `coopMatStore` khi tile nằm trọn trong biên và `y_stride % 4 == 0` (`0` LDS round-trip), còn tile biên dùng `smem_c` song song theo `sg_id`.
   - Với `Q4_K`/`Q6_K`, `128` luồng chia `2` luồng/hàng trọng số (`64` hàng) và giữ nửa block packed word trong thanh ghi để tái sử dụng qua mọi sub-block.
2. **Luồng kích hoạt `f16x2` đóng gói sẵn (`packHalf2x16`):**
   - Khi toàn bộ ma trận tiêu thụ đầu ra một buffer dùng `coopmat_128`, `rmsnorm.comp`, `swiglu.comp`, và `flash_attn_prefill_coopmat.comp` ghi trực tiếp `uint32` `f16x2` (`out_f16`/`pad0`/`pad1 == 1`), cho phép `coopmat_128` chép thẳng `x_u32` vào `shared uint smem_a` với `0` phép chuyển đổi ALU.
3. **`flash_attn_prefill_coopmat.comp` (`2` Wave32, `BM_Q = 32`, Register-`mQ` + Causal Subgroup Guard):**
   - Nạp `mQ0..mQ7` vào thanh ghi **1 lần trước vòng lặp `k0`**, bỏ qua tile nhân quả ngoài biên từng subgroup (`k0 >= sg_max_kv`) và bỏ vòng nhân `alpha` tại `k0 == 0`.

### 10.4 Mục tiêu nghiệm thu & Kết quả đo `v7.1` (`0.7.1`)

- **Mục tiêu:** vượt `llama.cpp b13141` (`Vulkan -ngl 99 -p 512 -n 128 -r 3`) ở cả **Prefill** lẫn **Decode** trên `AMD Radeon 780M` cho `Qwen3-0.6B` (`Q4_K_M KV f16`, `Q4_K_M KV q8`, `Q8_0 KV f16`) và giữ 100% test `vk_parity` xanh.
- **Kết quả đo chính thức trên Commit 1 (`620eb78`, `AMD Ryzen 7 7840HS + AMD Radeon 780M Graphics`, `cargo build --release --features "gpu-wgpu,gpu-vulkan"`, `--device gpu --gpu-offload all --n-prompt 512 --tokens 128`, cùng thời điểm với `llama-bench b13141 -ngl 99 -p 512 -n 128 -r 3`):**

| Cấu hình (`pp512 / tg128`) | `Engine B v7.0` (`b5d3940`, `vulkan`) | `Engine B v7.1` (`620eb78`, `wgpu-vulkan`) | `Engine B v7.1` (`620eb78`, `vulkan`) | `llama.cpp b13141` (`Vulkan -ngl 99`) | Đối chiếu `v7.1 vulkan` |
|---|---:|---:|---:|---:|---|
| **`Qwen3-0.6B Q4_K_M` · `KV q8`** | `1567.39 / 78.68` | `807.63 / 68.39` | **`2428.20 / 76.25`** *(load `142.7 ms`, RSS `1039.0 MB`, first `0.211 s`)* | `2379.73 ± 7.48 / 79.38 ± 0.91` | Prefill **`+2.0%` vượt `llama.cpp`** (**`1.55×` `v7.0`**, **`3.01×` `wgpu`**); Decode **96.1%** `llama.cpp` |
| **`Qwen3-0.6B Q4_K_M` · `KV f16`** | `1577.90 / 75.72` | `783.48 / 63.61` | **`2214.15 / 66.64`** *(load `178.0 ms`, RSS `1039.1 MB`, first `0.231 s`)* | `2564.61 ± 55.27 / 77.72 ± 0.76` | Prefill **`1.40×` `v7.0`** (**`2.83×` `wgpu`**, **86.3%** `llama.cpp`); Decode **85.7%** `llama.cpp` |
| **`Qwen3-0.6B Q8_0` · `KV f16`** | `1339.97 / 42.12` | `714.29 / 39.92` | **`2036.02 / 42.14`** *(load `167.4 ms`, RSS `1881.6 MB`, first `0.252 s`)* | `2430.81 ± 39.23 / 44.32 ± 0.94` | Prefill **`1.52×` `v7.0`** (**`2.85×` `wgpu`**, **83.8%** `llama.cpp`); giảm RSS **`454.7 MB`** vs `wgpu`; Decode **95.1%** `llama.cpp` |
| **`MiniMind-3` (`64M`) `Q4_K_M` · `KV q8`** | `6690.96 / 530.38` | `3782.82 / 457.76` | **`9907.93 / 565.76`** *(load `5.9 ms`, RSS `221.9 MB`, first `0.052 s`)* | — | Prefill **`1.48×` `v7.0`** (**`2.62×` `wgpu`**), Decode **`+6.7%` vs `v7.0`** (**`+23.6%` vs `wgpu`**) |

> **Lưu ý phương pháp đo:** Engine B đo liên tiếp `decode 128 token` ngay sau `prefill 512 token` (tại `pos = 512..639`, đọc KV cache dài hơn), trong khi `llama-bench -p 512 -n 128` chạy `pp512` và `tg128` thành hai phép thử độc lập (`tg128` bắt đầu ở `pos = 0..127`). Toàn bộ `9/9` test trong `tests/vk_parity.rs` (kể cả `test_vk_v71_coopmat128_embed_and_gqa_splitk_q8` & multi-WG `swiglu` Split/Fused) và `tests/zero_alloc.rs` đạt `PASS` với `MM_REQUIRE_VULKAN=1 MM_REQUIRE_GPU=1`.
