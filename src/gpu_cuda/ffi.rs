#![allow(non_camel_case_types, non_snake_case, dead_code)]

//! Minimal 0-dependency `extern "C"` bindings for CUDA Driver API (`libcuda`)
//! (including **CUDA Graphs**) and `cuBLASLt` (`libcublasLt`).
//!
//! Link flags (`cuda`, `cublasLt`) are emitted by `build.rs` when `CARGO_FEATURE_GPU_CUDA`
//! is enabled and `ACME_CUDA_CHECK_ONLY != "1"`.

use std::ffi::{c_char, c_void, CStr};
use std::ptr;

use crate::error::{AppError, Result};

// ---------------------------------------------------------------------------
// Opaque CUDA Driver & cuBLASLt handle types
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct CUctx_st {
    _private: [u8; 0],
}
#[repr(C)]
pub struct CUstream_st {
    _private: [u8; 0],
}
#[repr(C)]
pub struct CUmod_st {
    _private: [u8; 0],
}
#[repr(C)]
pub struct CUfunc_st {
    _private: [u8; 0],
}
#[repr(C)]
pub struct CUgraph_st {
    _private: [u8; 0],
}
#[repr(C)]
pub struct CUgraphExec_st {
    _private: [u8; 0],
}
#[repr(C)]
pub struct cublasLtContext {
    _private: [u8; 0],
}
#[repr(C)]
pub struct cublasLtMatmulDescOpaque_t {
    _private: [u8; 0],
}
#[repr(C)]
pub struct cublasLtMatrixLayoutOpaque_t {
    _private: [u8; 0],
}
#[repr(C)]
pub struct cublasLtMatmulPreferenceOpaque_t {
    _private: [u8; 0],
}

pub type CUresult = i32;
pub type CUdevice = i32;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut CUctx_st;
pub type CUstream = *mut CUstream_st;
pub type CUmodule = *mut CUmod_st;
pub type CUfunction = *mut CUfunc_st;
pub type CUgraph = *mut CUgraph_st;
pub type CUgraphExec = *mut CUgraphExec_st;

pub type CublasStatus = i32;
pub type CublasLtHandle = *mut cublasLtContext;
pub type CublasLtMatmulDesc = *mut cublasLtMatmulDescOpaque_t;
pub type CublasLtMatrixLayout = *mut cublasLtMatrixLayoutOpaque_t;
pub type CublasLtMatmulPreference = *mut cublasLtMatmulPreferenceOpaque_t;

// ---------------------------------------------------------------------------
// Constants (`cuda.h`, `library_types.h`, `cublasLt.h`)
// ---------------------------------------------------------------------------

pub const CUDA_SUCCESS: CUresult = 0;

pub const CU_STREAM_NON_BLOCKING: u32 = 1;
pub const CU_STREAM_CAPTURE_MODE_GLOBAL: u32 = 0;
pub const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: u32 = 1;

pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: i32 = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: i32 = 76;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: i32 = 97;

pub const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;

pub const CUDA_R_32F: i32 = 0;
pub const CUDA_R_16F: i32 = 2;

pub const CUBLAS_COMPUTE_32F: i32 = 68;
pub const CUBLAS_OP_N: i32 = 0;
pub const CUBLAS_OP_T: i32 = 1;

pub const CUBLASLT_MATMUL_DESC_TRANSA: i32 = 3;
pub const CUBLASLT_MATMUL_DESC_TRANSB: i32 = 4;
pub const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: i32 = 1;

/// `cublasLtMatmulAlgo_t`: 8 × u64 = 64 bytes, 8-byte aligned.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CublasLtMatmulAlgo {
    pub data: [u64; 8],
}

/// `cublasLtMatmulHeuristicResult_t` (64-bit CUDA 12.x ABI): 96 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CublasLtMatmulHeuristicResult {
    pub algo: CublasLtMatmulAlgo,
    pub workspace_size: usize,
    pub state: CublasStatus,
    pub waves_count: f32,
    pub reserved: [i32; 4],
}

const _: () = assert!(std::mem::size_of::<CublasLtMatmulAlgo>() == 64);
#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<CublasLtMatmulHeuristicResult>() == 96);

// ---------------------------------------------------------------------------
// extern "C" bindings (Rust 2021 syntax)
// ---------------------------------------------------------------------------

extern "C" {
    pub fn cuInit(flags: u32) -> CUresult;
    pub fn cuDeviceGetCount(count: *mut i32) -> CUresult;
    pub fn cuDeviceGet(device: *mut CUdevice, ordinal: i32) -> CUresult;
    pub fn cuDeviceGetName(name: *mut c_char, len: i32, dev: CUdevice) -> CUresult;
    pub fn cuDeviceTotalMem_v2(bytes: *mut usize, dev: CUdevice) -> CUresult;
    pub fn cuDeviceGetAttribute(pi: *mut i32, attrib: i32, dev: CUdevice) -> CUresult;

    pub fn cuCtxCreate_v2(pctx: *mut CUcontext, flags: u32, dev: CUdevice) -> CUresult;
    pub fn cuCtxDestroy_v2(ctx: CUcontext) -> CUresult;
    pub fn cuCtxSetCurrent(ctx: CUcontext) -> CUresult;

    pub fn cuStreamCreate(ph_stream: *mut CUstream, flags: u32) -> CUresult;
    pub fn cuStreamSynchronize(h_stream: CUstream) -> CUresult;
    pub fn cuStreamDestroy_v2(h_stream: CUstream) -> CUresult;

    pub fn cuStreamBeginCapture_v2(h_stream: CUstream, mode: u32) -> CUresult;
    pub fn cuStreamEndCapture(h_stream: CUstream, ph_graph: *mut CUgraph) -> CUresult;
    pub fn cuGraphInstantiateWithFlags(
        ph_graph_exec: *mut CUgraphExec,
        h_graph: CUgraph,
        flags: u64,
    ) -> CUresult;
    pub fn cuGraphLaunch(h_graph_exec: CUgraphExec, h_stream: CUstream) -> CUresult;
    pub fn cuGraphExecDestroy(h_graph_exec: CUgraphExec) -> CUresult;
    pub fn cuGraphDestroy(h_graph: CUgraph) -> CUresult;

    pub fn cuMemAlloc_v2(dptr: *mut CUdeviceptr, bytesize: usize) -> CUresult;
    pub fn cuMemFree_v2(dptr: CUdeviceptr) -> CUresult;
    pub fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> CUresult;

    pub fn cuMemcpyHtoDAsync_v2(
        dst_device: CUdeviceptr,
        src_host: *const c_void,
        byte_count: usize,
        h_stream: CUstream,
    ) -> CUresult;
    pub fn cuMemcpyDtoHAsync_v2(
        dst_host: *mut c_void,
        src_device: CUdeviceptr,
        byte_count: usize,
        h_stream: CUstream,
    ) -> CUresult;
    pub fn cuMemcpyDtoDAsync_v2(
        dst_device: CUdeviceptr,
        src_device: CUdeviceptr,
        byte_count: usize,
        h_stream: CUstream,
    ) -> CUresult;
    pub fn cuMemsetD8Async(
        dst_device: CUdeviceptr,
        uc: u8,
        n: usize,
        h_stream: CUstream,
    ) -> CUresult;

    pub fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> CUresult;
    pub fn cuModuleUnload(hmod: CUmodule) -> CUresult;
    pub fn cuModuleGetFunction(
        hfunc: *mut CUfunction,
        hmod: CUmodule,
        name: *const c_char,
    ) -> CUresult;
    pub fn cuLaunchKernel(
        f: CUfunction,
        grid_dim_x: u32,
        grid_dim_y: u32,
        grid_dim_z: u32,
        block_dim_x: u32,
        block_dim_y: u32,
        block_dim_z: u32,
        shared_mem_bytes: u32,
        h_stream: CUstream,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CUresult;

    pub fn cuGetErrorName(error: CUresult, p_str: *mut *const c_char) -> CUresult;
    pub fn cuGetErrorString(error: CUresult, p_str: *mut *const c_char) -> CUresult;

    pub fn cublasLtCreate(light_handle: *mut CublasLtHandle) -> CublasStatus;
    pub fn cublasLtDestroy(light_handle: CublasLtHandle) -> CublasStatus;

    pub fn cublasLtMatmulDescCreate(
        matmul_desc: *mut CublasLtMatmulDesc,
        compute_type: i32,
        scale_type: i32,
    ) -> CublasStatus;
    pub fn cublasLtMatmulDescDestroy(matmul_desc: CublasLtMatmulDesc) -> CublasStatus;
    pub fn cublasLtMatmulDescSetAttribute(
        matmul_desc: CublasLtMatmulDesc,
        attr: i32,
        buf: *const c_void,
        size_in_bytes: usize,
    ) -> CublasStatus;

    pub fn cublasLtMatrixLayoutCreate(
        mat_layout: *mut CublasLtMatrixLayout,
        data_type: i32,
        rows: u64,
        cols: u64,
        ld: i64,
    ) -> CublasStatus;
    pub fn cublasLtMatrixLayoutDestroy(mat_layout: CublasLtMatrixLayout) -> CublasStatus;

    pub fn cublasLtMatmulPreferenceCreate(pref: *mut CublasLtMatmulPreference) -> CublasStatus;
    pub fn cublasLtMatmulPreferenceDestroy(pref: CublasLtMatmulPreference) -> CublasStatus;
    pub fn cublasLtMatmulPreferenceSetAttribute(
        pref: CublasLtMatmulPreference,
        attr: i32,
        buf: *const c_void,
        size_in_bytes: usize,
    ) -> CublasStatus;

    pub fn cublasLtMatmulAlgoGetHeuristic(
        light_handle: CublasLtHandle,
        operation_desc: CublasLtMatmulDesc,
        a_desc: CublasLtMatrixLayout,
        b_desc: CublasLtMatrixLayout,
        c_desc: CublasLtMatrixLayout,
        d_desc: CublasLtMatrixLayout,
        preference: CublasLtMatmulPreference,
        requested_algo_count: i32,
        heuristic_results_array: *mut CublasLtMatmulHeuristicResult,
        return_algo_count: *mut i32,
    ) -> CublasStatus;

    pub fn cublasLtMatmul(
        light_handle: CublasLtHandle,
        compute_desc: CublasLtMatmulDesc,
        alpha: *const c_void,
        a: *const c_void,
        a_desc: CublasLtMatrixLayout,
        b: *const c_void,
        b_desc: CublasLtMatrixLayout,
        beta: *const c_void,
        c: *const c_void,
        c_desc: CublasLtMatrixLayout,
        d: *mut c_void,
        d_desc: CublasLtMatrixLayout,
        algo: *const CublasLtMatmulAlgo,
        workspace: *mut c_void,
        workspace_size_in_bytes: usize,
        stream: CUstream,
    ) -> CublasStatus;
}

// ---------------------------------------------------------------------------
// Error translation helpers
// ---------------------------------------------------------------------------

pub fn check_cu(res: CUresult, op: &str) -> Result<()> {
    if res == CUDA_SUCCESS {
        return Ok(());
    }
    let mut name_ptr: *const c_char = ptr::null();
    let mut msg_ptr: *const c_char = ptr::null();
    // SAFETY: Driver writes pointers to static NUL-terminated strings when returning `CUDA_SUCCESS`.
    let (name, msg) = unsafe {
        let name = if cuGetErrorName(res, &mut name_ptr) == CUDA_SUCCESS && !name_ptr.is_null() {
            CStr::from_ptr(name_ptr).to_string_lossy().into_owned()
        } else {
            "CUDA_ERROR_UNKNOWN".to_string()
        };
        let msg = if cuGetErrorString(res, &mut msg_ptr) == CUDA_SUCCESS && !msg_ptr.is_null() {
            CStr::from_ptr(msg_ptr).to_string_lossy().into_owned()
        } else {
            "unknown CUDA driver error".to_string()
        };
        (name, msg)
    };
    Err(AppError::Gpu(format!(
        "CUDA {op} thất bại: {name} ({res}): {msg}"
    )))
}

pub fn check_cublas(status: CublasStatus, op: &str) -> Result<()> {
    if status == CUBLAS_STATUS_SUCCESS {
        return Ok(());
    }
    let label = match status {
        1 => "CUBLAS_STATUS_NOT_INITIALIZED",
        3 => "CUBLAS_STATUS_ALLOC_FAILED",
        7 => "CUBLAS_STATUS_INVALID_VALUE",
        8 => "CUBLAS_STATUS_ARCH_MISMATCH",
        11 => "CUBLAS_STATUS_MAPPING_ERROR",
        13 => "CUBLAS_STATUS_EXECUTION_FAILED",
        14 => "CUBLAS_STATUS_INTERNAL_ERROR",
        15 => "CUBLAS_STATUS_NOT_SUPPORTED",
        16 => "CUBLAS_STATUS_LICENSE_ERROR",
        _ => "CUBLAS_STATUS_UNKNOWN",
    };
    Err(AppError::Gpu(format!(
        "cuBLASLt {op} thất bại: {label} ({status})"
    )))
}
