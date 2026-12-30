//! GPU backend qua `wgpu` (Vulkan / DX12 / Metal) cho Engine v3 (`docs/B-v3-spec.md`).
//!
//! Toàn bộ module này được bọc sau `#[cfg(feature = "gpu-wgpu")]` để giữ
//! **0 crate proc-macro** trên bản CPU mặc định. Giữ 0 `unsafe` trong toàn bộ `gpu/`.

pub mod buffer;
pub mod device;
pub mod kv_cache;
pub mod pipelines;
pub mod session;

pub use buffer::{
    create_storage_buffer_from_bytes, pack_rows_for_gpu, quant_block_layout, row_byte_strides,
    upload_f32_vector, GpuFfnUpWeights, GpuLayerWeights, GpuMatrix, GpuMatrixSlab, GpuModel,
    GpuQkvWeights,
};
pub use device::{
    bytes_to_f32_slice, enumerate_adapters, f32_slice_to_bytes, u32_slice_to_bytes, GpuAdapterInfo,
    GpuContext,
};
pub use kv_cache::GpuKvCache;
pub use pipelines::GpuPipelines;
pub use session::{GpuSession, GPU_TOPK_MAX};
