//! Native NVIDIA CUDA (`sm_75+`) runtime backend built on 0-dependency
//! `libcuda` + `libcublasLt` FFI, multi-arch `.fatbin` + PTX, and **CUDA Graphs**.
//!
//! All `unsafe` CUDA driver calls are strictly isolated inside this module.

pub mod device;
pub mod eagle;
pub mod ffi;
pub mod kv_cache;
pub mod session;

pub use device::{enumerate_adapters, CudaAdapterInfo, CudaContext};
pub use kv_cache::CudaKvCache;
pub use session::CudaSession;
