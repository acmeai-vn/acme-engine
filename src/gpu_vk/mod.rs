//! Native Vulkan 1.3 Compute Backend (`ash`, `0` C-SDK, `0` proc-macro) cho Engine v7 (`docs/B-v7-spec.md`).
//!
//! Toàn bộ khối `unsafe` giao tiếp với Vulkan C ABI được cô lập kín trong `gpu_vk/`
//! và bọc bằng RAII handle có thứ tự `Drop` an toàn (`device_wait_idle` trước khi huỷ tài nguyên).

pub mod buffer;
pub mod device;
pub mod eagle;
pub mod kv_cache;
pub mod memory;
pub mod pipelines;
pub mod session;

pub use buffer::{VkFfnUpWeights, VkLayerWeights, VkMatrix, VkMatrixSlab, VkModel, VkQkvWeights};
pub use device::{enumerate_adapters, VkAdapterInfo, VkCaps, VkContext};
pub use eagle::VkEagleDraft;
pub use kv_cache::VkKvCache;
pub use memory::{MemoryPoolKind, VkArenaAllocator, VkBufferSlice};
pub use pipelines::VkPipelines;
pub use session::VkSession;
