//! RAII wrappers for CUDA contexts, streams, device buffers, `cuBLASLt`,
//! embedded `.fatbin` modules, and **CUDA Graphs**.

use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::cuda_build_spec::MIN_SUPPORTED_SM;
use crate::error::{AppError, Result};
use crate::gguf::GgmlType;
use crate::gpu_backend::row_major_gemm_to_col_major_strided;
use crate::gpu_cuda::ffi::{
    check_cu, check_cublas, cuCtxCreate_v2, cuCtxDestroy_v2, cuCtxSetCurrent, cuDeviceGet,
    cuDeviceGetAttribute, cuDeviceGetCount, cuDeviceGetName, cuDeviceTotalMem_v2, cuGraphDestroy,
    cuGraphExecDestroy, cuGraphInstantiateWithFlags, cuGraphLaunch, cuInit, cuLaunchKernel,
    cuMemAlloc_v2, cuMemFree_v2, cuMemGetInfo_v2, cuMemcpyDtoDAsync_v2, cuMemcpyDtoHAsync_v2,
    cuMemcpyHtoDAsync_v2, cuMemsetD8Async, cuModuleGetFunction, cuModuleLoadData, cuModuleUnload,
    cuStreamBeginCapture_v2, cuStreamCreate, cuStreamDestroy_v2, cuStreamEndCapture,
    cuStreamSynchronize, cublasLtCreate, cublasLtDestroy, cublasLtMatmul,
    cublasLtMatmulAlgoGetHeuristic, cublasLtMatmulDescCreate, cublasLtMatmulDescDestroy,
    cublasLtMatmulDescSetAttribute, cublasLtMatmulPreferenceCreate,
    cublasLtMatmulPreferenceDestroy, cublasLtMatmulPreferenceSetAttribute,
    cublasLtMatrixLayoutCreate, cublasLtMatrixLayoutDestroy, CUcontext, CUdevice, CUdeviceptr,
    CUfunction, CUgraph, CUgraphExec, CUmodule, CUstream, CublasLtHandle, CublasLtMatmulAlgo,
    CublasLtMatmulDesc, CublasLtMatmulHeuristicResult, CublasLtMatmulPreference,
    CublasLtMatrixLayout, CUBLASLT_MATMUL_DESC_TRANSA, CUBLASLT_MATMUL_DESC_TRANSB,
    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, CUBLAS_COMPUTE_32F, CUBLAS_OP_N, CUBLAS_OP_T,
    CUDA_R_16F, CUDA_R_32F, CUDA_SUCCESS, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    CU_STREAM_NON_BLOCKING,
};

// Embedded `.fatbin` modules compiled by `build.rs`.
// Under `ACME_CUDA_CHECK_ONLY=1` these are empty placeholder byte slices.
const MMQ_DP4A_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/mmq_dp4a.fatbin"));
const PREFILL_GEMM_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/prefill_gemm.fatbin"));
const FLASH_ATTN_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/flash_attn.fatbin"));
const OPS_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ops.fatbin"));
const EAGLE_CUDA_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/eagle_cuda.fatbin"));
const KVBITS_CUDA_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kvbits_cuda.fatbin"));

/// Discovered NVIDIA CUDA adapter metadata (`sm_75+`).
#[derive(Debug, Clone)]
pub struct CudaAdapterInfo {
    pub index: usize,
    pub name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sm_count: i32,
    pub total_mem_bytes: usize,
    pub max_optin_smem_bytes: u32,
}

impl CudaAdapterInfo {
    pub fn sm(&self) -> u32 {
        (self.cc_major.max(0) * 10 + self.cc_minor.max(0)) as u32
    }

    pub fn is_supported(&self) -> bool {
        self.sm() >= MIN_SUPPORTED_SM
    }
}

/// Enumerates visible CUDA GPUs; returns an empty `Vec` if no CUDA driver/GPU is present.
pub fn enumerate_adapters() -> Vec<CudaAdapterInfo> {
    // SAFETY: `cuInit(0)` has no aliasing preconditions.
    if unsafe { cuInit(0) } != CUDA_SUCCESS {
        return Vec::new();
    }
    let mut count: i32 = 0;
    // SAFETY: `count` is a valid stack pointer.
    if unsafe { cuDeviceGetCount(&mut count) } != CUDA_SUCCESS || count <= 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count as usize);
    for idx in 0..count {
        let mut dev: CUdevice = 0;
        // SAFETY: `idx` is within `0..count`.
        if unsafe { cuDeviceGet(&mut dev, idx) } != CUDA_SUCCESS {
            continue;
        }
        let mut name_buf = [0 as c_char; 256];
        // SAFETY: `name_buf` is 256 writable bytes.
        let name = if unsafe { cuDeviceGetName(name_buf.as_mut_ptr(), 256, dev) } == CUDA_SUCCESS {
            // SAFETY: Driver NUL-terminates `name_buf` on success.
            unsafe { CStr::from_ptr(name_buf.as_ptr()) }
                .to_string_lossy()
                .into_owned()
        } else {
            format!("CUDA Device #{idx}")
        };
        let mut total_mem = 0usize;
        // SAFETY: `total_mem` is a valid writable stack location.
        let _ = unsafe { cuDeviceTotalMem_v2(&mut total_mem, dev) };
        let cc_major =
            query_attr(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).unwrap_or_default();
        let cc_minor =
            query_attr(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).unwrap_or_default();
        let sm_count = query_attr(dev, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).unwrap_or(0);
        let max_optin_smem_bytes =
            query_attr(dev, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
                .unwrap_or(49152)
                .max(0) as u32;
        out.push(CudaAdapterInfo {
            index: idx as usize,
            name,
            cc_major,
            cc_minor,
            sm_count,
            total_mem_bytes: total_mem,
            max_optin_smem_bytes,
        });
    }
    out
}

fn query_attr(dev: CUdevice, attrib: i32) -> Result<i32> {
    let mut val: i32 = 0;
    // SAFETY: `val` is a valid writable stack pointer.
    check_cu(
        unsafe { cuDeviceGetAttribute(&mut val, attrib, dev) },
        "cuDeviceGetAttribute",
    )?;
    Ok(val)
}

/// Explicit CUDA Driver context + allocation counter for `decode_gpu_allocs()`.
pub struct CudaContext {
    pub info: CudaAdapterInfo,
    device: CUdevice,
    ctx: CUcontext,
    alloc_count: AtomicUsize,
}

// SAFETY: `cuCtxSetCurrent` binds the context explicitly on calls, `alloc_count` is atomic,
// and `CudaSession` holds exclusive `&mut` access to streams/buffers referencing this context.
unsafe impl Send for CudaContext {}
unsafe impl Sync for CudaContext {}

impl CudaContext {
    pub fn open(adapter_filter: Option<&str>) -> Result<Arc<Self>> {
        let adapters = enumerate_adapters();
        if adapters.is_empty() {
            return Err(AppError::Gpu(
                "không tìm thấy GPU NVIDIA CUDA nào khả dụng".into(),
            ));
        }
        let chosen = if let Some(filter) = adapter_filter {
            let trimmed = filter.trim();
            if let Ok(idx) = trimmed.parse::<usize>() {
                adapters.iter().find(|a| a.index == idx).ok_or_else(|| {
                    AppError::Gpu(format!(
                        "không tìm thấy CUDA adapter #{idx} (có {} GPU)",
                        adapters.len()
                    ))
                })?
            } else {
                let needle = trimmed.to_ascii_lowercase();
                adapters
                    .iter()
                    .find(|a| a.name.to_ascii_lowercase().contains(&needle))
                    .ok_or_else(|| {
                        AppError::Gpu(format!("không tìm thấy CUDA adapter khớp `{trimmed}`"))
                    })?
            }
        } else {
            adapters.iter().find(|a| a.is_supported()).ok_or_else(|| {
                AppError::Gpu(format!(
                    "không có GPU CUDA nào đạt chuẩn sm_{MIN_SUPPORTED_SM}+ (Turing trở lên)"
                ))
            })?
        };
        if !chosen.is_supported() {
            return Err(AppError::Gpu(format!(
                "CUDA GPU `{}` (sm_{}) không được hỗ trợ; tối thiểu sm_{MIN_SUPPORTED_SM}",
                chosen.name,
                chosen.sm()
            )));
        }

        let mut device: CUdevice = 0;
        // SAFETY: `chosen.index` came from `cuDeviceGetCount`.
        check_cu(
            unsafe { cuDeviceGet(&mut device, chosen.index as i32) },
            "cuDeviceGet",
        )?;
        let mut ctx: CUcontext = ptr::null_mut();
        // SAFETY: `device` is valid and `ctx` is writable.
        check_cu(
            unsafe { cuCtxCreate_v2(&mut ctx, 0, device) },
            "cuCtxCreate_v2",
        )?;
        if ctx.is_null() {
            return Err(AppError::Gpu("cuCtxCreate_v2 trả về null context".into()));
        }

        Ok(Arc::new(Self {
            info: chosen.clone(),
            device,
            ctx,
            alloc_count: AtomicUsize::new(0),
        }))
    }

    pub fn make_current(&self) -> Result<()> {
        // SAFETY: `self.ctx` lives until `Drop`.
        check_cu(unsafe { cuCtxSetCurrent(self.ctx) }, "cuCtxSetCurrent")
    }

    pub fn mem_info(&self) -> Result<(usize, usize)> {
        self.make_current()?;
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        // SAFETY: Output pointers are valid stack locations.
        check_cu(
            unsafe { cuMemGetInfo_v2(&mut free_b, &mut total_b) },
            "cuMemGetInfo_v2",
        )?;
        Ok((free_b, total_b))
    }

    pub fn alloc_count(&self) -> usize {
        self.alloc_count.load(Ordering::Relaxed)
    }

    pub fn record_alloc(&self) {
        self.alloc_count.fetch_add(1, Ordering::Relaxed);
    }

    pub fn device(&self) -> CUdevice {
        self.device
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            // SAFETY: All streams, buffers, modules, graphs, and cuBLASLt handles hold `Arc<CudaContext>`.
            unsafe {
                let _ = cuCtxDestroy_v2(self.ctx);
            }
            self.ctx = ptr::null_mut();
        }
    }
}

/// Non-blocking CUDA stream owning a handle to `CudaContext`.
pub struct CudaStream {
    raw: CUstream,
    ctx: Arc<CudaContext>,
}

// SAFETY: Access to the stream is serialized by `CudaShared::exec_mu`.
unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn new(ctx: Arc<CudaContext>) -> Result<Self> {
        ctx.make_current()?;
        let mut raw: CUstream = ptr::null_mut();
        // SAFETY: Context is current and `raw` is writable.
        check_cu(
            unsafe { cuStreamCreate(&mut raw, CU_STREAM_NON_BLOCKING) },
            "cuStreamCreate",
        )?;
        if raw.is_null() {
            return Err(AppError::Gpu("cuStreamCreate trả về null stream".into()));
        }
        Ok(Self { raw, ctx })
    }

    pub fn raw(&self) -> CUstream {
        self.raw
    }

    pub fn sync(&self) -> Result<()> {
        self.ctx.make_current()?;
        // SAFETY: `self.raw` is live until `Drop`.
        check_cu(
            unsafe { cuStreamSynchronize(self.raw) },
            "cuStreamSynchronize",
        )
    }

    pub fn begin_capture(&self) -> Result<()> {
        self.ctx.make_current()?;
        // SAFETY: `self.raw` is a non-blocking stream owned by `self`.
        check_cu(
            unsafe { cuStreamBeginCapture_v2(self.raw, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
            "cuStreamBeginCapture_v2",
        )
    }

    pub fn abort_capture(&self) {
        let mut graph: CUgraph = ptr::null_mut();
        // SAFETY: Best-effort cleanup if an error occurred while capturing.
        unsafe {
            let _ = cuStreamEndCapture(self.raw, &mut graph);
            if !graph.is_null() {
                let _ = cuGraphDestroy(graph);
            }
        }
    }

    pub fn end_capture_instantiate(&self) -> Result<CudaGraphExec> {
        let mut graph: CUgraph = ptr::null_mut();
        // SAFETY: Matches a preceding `begin_capture` call on `self.raw`.
        check_cu(
            unsafe { cuStreamEndCapture(self.raw, &mut graph) },
            "cuStreamEndCapture",
        )?;
        if graph.is_null() {
            return Err(AppError::Gpu("cuStreamEndCapture trả về null graph".into()));
        }
        let mut exec: CUgraphExec = ptr::null_mut();
        // SAFETY: `graph` is valid and destroyed immediately after instantiation.
        let res = unsafe { cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
        unsafe {
            let _ = cuGraphDestroy(graph);
        }
        check_cu(res, "cuGraphInstantiateWithFlags")?;
        Ok(CudaGraphExec {
            raw: exec,
            _ctx: Arc::clone(&self.ctx),
        })
    }

    pub fn launch_graph(&self, exec: &CudaGraphExec) -> Result<()> {
        self.ctx.make_current()?;
        // SAFETY: `exec.raw` was instantiated on the same context as `self.raw`.
        check_cu(
            unsafe { cuGraphLaunch(exec.raw, self.raw) },
            "cuGraphLaunch",
        )
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: Sync before destroying the stream.
            unsafe {
                let _ = cuCtxSetCurrent(self.ctx.ctx);
                let _ = cuStreamSynchronize(self.raw);
                let _ = cuStreamDestroy_v2(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

/// RAII wrapper for an instantiated executable CUDA Graph (`CUgraphExec`).
pub struct CudaGraphExec {
    raw: CUgraphExec,
    _ctx: Arc<CudaContext>,
}

// SAFETY: Used exclusively by the owning `CudaSession`.
unsafe impl Send for CudaGraphExec {}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: Context is still alive via `_ctx`.
            unsafe {
                let _ = cuCtxSetCurrent(self._ctx.ctx);
                let _ = cuGraphExecDestroy(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

/// RAII GPU device allocation (`cuMemAlloc_v2` / `cuMemFree_v2`).
pub struct CudaBuffer {
    ptr: CUdeviceptr,
    bytes: usize,
    ctx: Arc<CudaContext>,
}

// SAFETY: Shared read-only weights or scratch serialized by `CudaShared::exec_mu`.
unsafe impl Send for CudaBuffer {}
unsafe impl Sync for CudaBuffer {}

impl CudaBuffer {
    pub fn alloc(ctx: Arc<CudaContext>, bytes: usize) -> Result<Self> {
        let alloc_bytes = bytes.max(16);
        ctx.make_current()?;
        let mut ptr: CUdeviceptr = 0;
        // SAFETY: `ptr` is a valid writable stack location and context is current.
        check_cu(
            unsafe { cuMemAlloc_v2(&mut ptr, alloc_bytes) },
            "cuMemAlloc_v2",
        )?;
        ctx.record_alloc();
        Ok(Self {
            ptr,
            bytes: alloc_bytes,
            ctx,
        })
    }

    pub fn from_bytes(ctx: Arc<CudaContext>, stream: &CudaStream, data: &[u8]) -> Result<Self> {
        let buf = Self::alloc(ctx, data.len())?;
        if !data.is_empty() {
            buf.upload_bytes(stream, 0, data)?;
            stream.sync()?;
        }
        Ok(buf)
    }

    pub fn zeroed(ctx: Arc<CudaContext>, stream: &CudaStream, bytes: usize) -> Result<Self> {
        let buf = Self::alloc(ctx, bytes)?;
        buf.memset_zero(stream)?;
        stream.sync()?;
        Ok(buf)
    }

    pub fn ptr(&self) -> CUdeviceptr {
        self.ptr
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn memset_zero(&self, stream: &CudaStream) -> Result<()> {
        self.ctx.make_current()?;
        // SAFETY: `self.ptr` owns `self.bytes` valid device bytes.
        check_cu(
            unsafe { cuMemsetD8Async(self.ptr, 0, self.bytes, stream.raw()) },
            "cuMemsetD8Async",
        )
    }

    pub fn upload_bytes(&self, stream: &CudaStream, offset: usize, src: &[u8]) -> Result<()> {
        if offset + src.len() > self.bytes {
            return Err(AppError::Gpu(format!(
                "CUDA HtoD tràn buffer (offset={offset}, len={}, cap={})",
                src.len(),
                self.bytes
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        self.ctx.make_current()?;
        // SAFETY: Bounds checked above; `src` stays alive until stream sync/copy completes.
        check_cu(
            unsafe {
                cuMemcpyHtoDAsync_v2(
                    self.ptr + offset as u64,
                    src.as_ptr() as *const c_void,
                    src.len(),
                    stream.raw(),
                )
            },
            "cuMemcpyHtoDAsync_v2",
        )
    }

    pub fn download_bytes(&self, stream: &CudaStream, offset: usize, dst: &mut [u8]) -> Result<()> {
        if offset + dst.len() > self.bytes {
            return Err(AppError::Gpu(format!(
                "CUDA DtoH tràn buffer (offset={offset}, len={}, cap={})",
                dst.len(),
                self.bytes
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.ctx.make_current()?;
        // SAFETY: Bounds checked above; caller synchronizes stream before reading `dst`.
        check_cu(
            unsafe {
                cuMemcpyDtoHAsync_v2(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr + offset as u64,
                    dst.len(),
                    stream.raw(),
                )
            },
            "cuMemcpyDtoHAsync_v2",
        )
    }

    pub fn copy_from_device(
        &self,
        stream: &CudaStream,
        dst_off: usize,
        src: &CudaBuffer,
        src_off: usize,
        len: usize,
    ) -> Result<()> {
        if dst_off + len > self.bytes || src_off + len > src.bytes {
            return Err(AppError::Gpu("CUDA DtoD tràn buffer".into()));
        }
        if len == 0 {
            return Ok(());
        }
        self.ctx.make_current()?;
        // SAFETY: Both ranges validated above.
        check_cu(
            unsafe {
                cuMemcpyDtoDAsync_v2(
                    self.ptr + dst_off as u64,
                    src.ptr + src_off as u64,
                    len,
                    stream.raw(),
                )
            },
            "cuMemcpyDtoDAsync_v2",
        )
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        if self.ptr != 0 {
            // SAFETY: Context is still alive via `self.ctx`.
            unsafe {
                let _ = cuCtxSetCurrent(self.ctx.ctx);
                let _ = cuMemFree_v2(self.ptr);
            }
            self.ptr = 0;
        }
    }
}

type CublasAlgoKey = (usize, usize, usize, usize, i32);
type CublasAlgoEntry = Option<(CublasLtMatmulAlgo, usize)>;

/// Wrapper around `cuBLASLt` for FP16-input -> FP32-output Tensor Core GEMMs,
/// caching descriptor, preference, and per-shape heuristic algorithms.
pub struct CudaCublasLt {
    handle: CublasLtHandle,
    desc: CublasLtMatmulDesc,
    pref: CublasLtMatmulPreference,
    workspace: CudaBuffer,
    algo_cache: Mutex<HashMap<CublasAlgoKey, CublasAlgoEntry>>,
    ctx: Arc<CudaContext>,
}

// SAFETY: Access is serialized by `CudaShared::exec_mu`, and `algo_cache` is guarded by `Mutex`.
unsafe impl Send for CudaCublasLt {}
unsafe impl Sync for CudaCublasLt {}

impl CudaCublasLt {
    pub const WORKSPACE_BYTES: usize = 32 * 1024 * 1024;

    pub fn new(ctx: Arc<CudaContext>, stream: &CudaStream) -> Result<Self> {
        ctx.make_current()?;
        let mut handle: CublasLtHandle = ptr::null_mut();
        // SAFETY: Context is current and `handle` is writable.
        check_cublas(unsafe { cublasLtCreate(&mut handle) }, "cublasLtCreate")?;
        let workspace = CudaBuffer::zeroed(Arc::clone(&ctx), stream, Self::WORKSPACE_BYTES)?;

        let mut desc: CublasLtMatmulDesc = ptr::null_mut();
        let mut pref: CublasLtMatmulPreference = ptr::null_mut();
        // SAFETY: Created once and destroyed in `Drop` before `cublasLtDestroy`.
        unsafe {
            check_cublas(
                cublasLtMatmulDescCreate(&mut desc, CUBLAS_COMPUTE_32F, CUDA_R_32F),
                "cublasLtMatmulDescCreate",
            )?;
            let trans_a = CUBLAS_OP_T;
            let trans_b = CUBLAS_OP_N;
            let _ = cublasLtMatmulDescSetAttribute(
                desc,
                CUBLASLT_MATMUL_DESC_TRANSA,
                &trans_a as *const i32 as *const c_void,
                std::mem::size_of::<i32>(),
            );
            let _ = cublasLtMatmulDescSetAttribute(
                desc,
                CUBLASLT_MATMUL_DESC_TRANSB,
                &trans_b as *const i32 as *const c_void,
                std::mem::size_of::<i32>(),
            );
            check_cublas(cublasLtMatmulPreferenceCreate(&mut pref), "prefCreate")?;
            let max_ws = workspace.bytes();
            let _ = cublasLtMatmulPreferenceSetAttribute(
                pref,
                CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                &max_ws as *const usize as *const c_void,
                std::mem::size_of::<usize>(),
            );
        }
        Ok(Self {
            handle,
            desc,
            pref,
            workspace,
            algo_cache: Mutex::new(HashMap::new()),
            ctx,
        })
    }

    /// Computes row-major `D[m, n] = alpha * X[m, k] * W[n, k]^T + beta * D[m, n]`
    /// where `X` and `W` are FP16 (`CUDA_R_16F`) and `D` is FP32 (`CUDA_R_32F`),
    /// using `CUBLAS_COMPUTE_32F` Tensor Core accumulation.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f16_nt_to_f32(
        &self,
        stream: &CudaStream,
        m: usize,
        n: usize,
        k: usize,
        x_f16: CUdeviceptr,
        w_f16: CUdeviceptr,
        d_f32: CUdeviceptr,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        self.gemm_f16_nt_typed(
            stream, m, n, k, n, x_f16, w_f16, d_f32, alpha, beta, CUDA_R_32F,
        )
    }

    /// Computes a strided row-major output slice `D[m, n]` with row stride `ld_d` (`>= n`),
    /// enabling tiled `cuBLASLt` prefill in a single GEMM launch per tile.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f16_nt_to_f32_strided(
        &self,
        stream: &CudaStream,
        m: usize,
        n: usize,
        k: usize,
        ld_d: usize,
        x_f16: CUdeviceptr,
        w_f16: CUdeviceptr,
        d_f32: CUdeviceptr,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        self.gemm_f16_nt_typed(
            stream, m, n, k, ld_d, x_f16, w_f16, d_f32, alpha, beta, CUDA_R_32F,
        )
    }

    /// Computes row-major `D[m, n] = alpha * X[m, k] * W[n, k]^T + beta * D[m, n]`
    /// where `X`, `W`, and `D` are FP16 (`CUDA_R_16F`), using `CUBLAS_COMPUTE_32F`
    /// Tensor Core accumulation.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f16_nt_to_f16(
        &self,
        stream: &CudaStream,
        m: usize,
        n: usize,
        k: usize,
        x_f16: CUdeviceptr,
        w_f16: CUdeviceptr,
        d_f16: CUdeviceptr,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        self.gemm_f16_nt_typed(
            stream, m, n, k, n, x_f16, w_f16, d_f16, alpha, beta, CUDA_R_16F,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_f16_nt_typed(
        &self,
        stream: &CudaStream,
        m: usize,
        n: usize,
        k: usize,
        ld_d: usize,
        x_f16: CUdeviceptr,
        w_f16: CUdeviceptr,
        d_out: CUdeviceptr,
        alpha: f32,
        beta: f32,
        out_dtype: i32,
    ) -> Result<()> {
        self.ctx.make_current()?;
        let map = row_major_gemm_to_col_major_strided(m, n, k, ld_d);
        let mut a_desc: CublasLtMatrixLayout = ptr::null_mut();
        let mut b_desc: CublasLtMatrixLayout = ptr::null_mut();
        let mut c_desc: CublasLtMatrixLayout = ptr::null_mut();
        let max_ws = self.workspace.bytes();

        // SAFETY: Layouts created and destroyed cleanly before returning; `self.desc`/`self.pref` live until `Drop`.
        unsafe {
            // Column-major view:
            // D^T[n, m] = W_col^T[n, k] * X_col[k, m] where W is stored row-major [n, k] => col-major [k, n].
            check_cublas(
                cublasLtMatrixLayoutCreate(&mut a_desc, CUDA_R_16F, k as u64, n as u64, k as i64),
                "layout A",
            )?;
            if let Err(e) = check_cublas(
                cublasLtMatrixLayoutCreate(&mut b_desc, CUDA_R_16F, k as u64, m as u64, k as i64),
                "layout B",
            ) {
                let _ = cublasLtMatrixLayoutDestroy(a_desc);
                return Err(e);
            }
            if let Err(e) = check_cublas(
                cublasLtMatrixLayoutCreate(
                    &mut c_desc,
                    out_dtype,
                    map.cm_m as u64,
                    map.cm_n as u64,
                    map.cm_ld as i64,
                ),
                "layout C",
            ) {
                let _ = cublasLtMatrixLayoutDestroy(b_desc);
                let _ = cublasLtMatrixLayoutDestroy(a_desc);
                return Err(e);
            }

            let key = (m, n, k, map.cm_ld, out_dtype);
            let cached = {
                let mut cache = self.algo_cache.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(&entry) = cache.get(&key) {
                    entry
                } else {
                    let mut heuristic = CublasLtMatmulHeuristicResult::default();
                    let mut returned = 0i32;
                    let h_status = cublasLtMatmulAlgoGetHeuristic(
                        self.handle,
                        self.desc,
                        a_desc,
                        b_desc,
                        c_desc,
                        c_desc,
                        self.pref,
                        1,
                        &mut heuristic,
                        &mut returned,
                    );
                    let entry = if h_status == 0 && returned > 0 {
                        Some((heuristic.algo, heuristic.workspace_size.min(max_ws)))
                    } else {
                        None
                    };
                    cache.insert(key, entry);
                    entry
                }
            };

            let run_res = if let Some((algo, ws_bytes)) = cached {
                check_cublas(
                    cublasLtMatmul(
                        self.handle,
                        self.desc,
                        &alpha as *const f32 as *const c_void,
                        w_f16 as *const c_void,
                        a_desc,
                        x_f16 as *const c_void,
                        b_desc,
                        &beta as *const f32 as *const c_void,
                        d_out as *const c_void,
                        c_desc,
                        d_out as *mut c_void,
                        c_desc,
                        &algo,
                        self.workspace.ptr() as *mut c_void,
                        ws_bytes,
                        stream.raw(),
                    ),
                    "cublasLtMatmul",
                )
            } else {
                check_cublas(
                    cublasLtMatmul(
                        self.handle,
                        self.desc,
                        &alpha as *const f32 as *const c_void,
                        w_f16 as *const c_void,
                        a_desc,
                        x_f16 as *const c_void,
                        b_desc,
                        &beta as *const f32 as *const c_void,
                        d_out as *const c_void,
                        c_desc,
                        d_out as *mut c_void,
                        c_desc,
                        ptr::null(),
                        ptr::null_mut(),
                        0,
                        stream.raw(),
                    ),
                    "cublasLtMatmul(default)",
                )
            };

            let _ = cublasLtMatrixLayoutDestroy(c_desc);
            let _ = cublasLtMatrixLayoutDestroy(b_desc);
            let _ = cublasLtMatrixLayoutDestroy(a_desc);
            run_res
        }
    }
}

impl Drop for CudaCublasLt {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: Context is still alive via `self.ctx`.
            unsafe {
                let _ = cuCtxSetCurrent(self.ctx.ctx);
                if !self.pref.is_null() {
                    let _ = cublasLtMatmulPreferenceDestroy(self.pref);
                    self.pref = ptr::null_mut();
                }
                if !self.desc.is_null() {
                    let _ = cublasLtMatmulDescDestroy(self.desc);
                    self.desc = ptr::null_mut();
                }
                let _ = cublasLtDestroy(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

/// Loads all 6 `.fatbin` modules and resolves every `CUfunction` once at session init.
pub struct CudaModules {
    _mods: [CUmodule; 6],
    ctx: Arc<CudaContext>,

    // ops.cu
    pub embed_tokens: CUfunction,
    pub rmsnorm_f32: CUfunction,
    pub rmsnorm_f16: CUfunction,
    pub rmsnorm_q8_1: CUfunction,
    pub quantize_q8_1: CUfunction,
    pub qk_norm_rope_kv_append: CUfunction,
    pub qk_norm_rope_kv_append_paged: CUfunction,
    pub qk_norm_rope_kv_append_batched: CUfunction,
    pub qk_norm_rope_kv_append_paged_batched: CUfunction,
    pub qk_norm_rope_kv_append_packed: CUfunction,
    pub qk_norm_rope_kv_append_packed_paged: CUfunction,
    pub qk_norm_rope_kv_append_packed_f16: CUfunction,
    pub qk_norm_rope_kv_append_packed_f16_paged: CUfunction,
    pub kv_shift_rope: CUfunction,
    pub swiglu: CUfunction,
    pub swiglu_f16: CUfunction,
    pub swiglu_packed_f16: CUfunction,
    pub swiglu_packed_f16_in: CUfunction,
    pub add_inplace: CUfunction,
    pub f32_to_f16: CUfunction,
    pub argmax_topk_pass1: CUfunction,
    pub argmax_topk_pass2: CUfunction,
    pub batch_argmax: CUfunction,
    pub copy_tap_feature: CUfunction,

    // mmq_dp4a.cu
    pub matvec_q4_k: CUfunction,
    pub matvec_q4_k_multi: CUfunction,
    pub matvec_q6_k: CUfunction,
    pub matvec_q6_k_r4: CUfunction,
    pub matvec_q4_0: CUfunction,
    pub matvec_q8_0: CUfunction,
    pub matvec_q5_0: CUfunction,
    pub matvec_iq4_nl: CUfunction,
    pub matvec_f16: CUfunction,
    pub matvec_f32: CUfunction,

    pub mmq_small_q4_k: CUfunction,
    pub mmq_small_q4_k_multi: CUfunction,
    pub mmq_small_q6_k: CUfunction,
    pub mmq_small_q4_0: CUfunction,
    pub mmq_small_q8_0: CUfunction,
    pub mmq_small_q5_0: CUfunction,
    pub mmq_small_iq4_nl: CUfunction,
    pub mmq_small_f16: CUfunction,
    pub mmq_small_f32: CUfunction,

    // prefill_gemm.cu
    pub dequant_f16_q4_k: CUfunction,
    pub dequant_f16_q6_k: CUfunction,
    pub dequant_f16_q4_0: CUfunction,
    pub dequant_f16_q8_0: CUfunction,
    pub dequant_f16_q5_0: CUfunction,
    pub dequant_f16_iq4_nl: CUfunction,
    pub dequant_f16_f32: CUfunction,

    pub mmq_prefill_q4_k: CUfunction,
    pub mmq_prefill_q6_k: CUfunction,
    pub mmq_prefill_q4_0: CUfunction,
    pub mmq_prefill_q8_0: CUfunction,
    pub mmq_prefill_q5_0: CUfunction,
    pub mmq_prefill_iq4_nl: CUfunction,
    pub mmq_prefill_f16: CUfunction,
    pub mmq_prefill_f32: CUfunction,

    // flash_attn.cu
    pub flash_attn_prefill: CUfunction,
    pub flash_attn_prefill_f16: CUfunction,
    pub flash_attn_prefill_paged: CUfunction,
    pub flash_attn_prefill_paged_f16: CUfunction,
    pub flash_attn_decode: CUfunction,
    pub flash_attn_decode_splitk_part: CUfunction,
    pub flash_attn_decode_splitk_part_batched: CUfunction,
    pub flash_attn_decode_splitk_part_paged_batched: CUfunction,
    pub flash_attn_decode_splitk_reduce: CUfunction,
    pub flash_attn_decode_splitk_reduce_batched: CUfunction,

    // eagle_cuda.cu
    pub eagle_gather_tap3: CUfunction,
    pub eagle_concat_norm: CUfunction,

    // kvbits_cuda.cu
    pub kvbits_encode: CUfunction,
    pub kvbits_attn_decode_part: CUfunction,
    pub kvbits_attn_decode_reduce: CUfunction,
    pub kvbits_attn_prefill: CUfunction,
}

// SAFETY: Immutable `CUfunction` handles after load; kernel launches are serialized by `CudaShared::exec_mu`.
unsafe impl Send for CudaModules {}
unsafe impl Sync for CudaModules {}

impl CudaModules {
    pub fn load(ctx: Arc<CudaContext>) -> Result<Self> {
        ctx.make_current()?;
        let load_mod = |bytes: &[u8], label: &str| -> Result<CUmodule> {
            if bytes.is_empty() {
                return Err(AppError::Gpu(format!(
                    "fatbin `{label}` rỗng (binary được build với ACME_CUDA_CHECK_ONLY=1)"
                )));
            }
            let mut m: CUmodule = ptr::null_mut();
            // SAFETY: `bytes` is a valid embedded fatbin byte slice.
            check_cu(
                unsafe { cuModuleLoadData(&mut m, bytes.as_ptr() as *const c_void) },
                &format!("cuModuleLoadData({label})"),
            )?;
            Ok(m)
        };
        let get_fn = |m: CUmodule, name: &str| -> Result<CUfunction> {
            let cname = CString::new(name)
                .map_err(|_| AppError::Gpu(format!("invalid kernel name `{name}`")))?;
            let mut f: CUfunction = ptr::null_mut();
            // SAFETY: `m` is a loaded module and `cname` is NUL-terminated.
            check_cu(
                unsafe { cuModuleGetFunction(&mut f, m, cname.as_ptr()) },
                &format!("cuModuleGetFunction({name})"),
            )?;
            Ok(f)
        };

        let m_mmq = load_mod(MMQ_DP4A_FATBIN, "mmq_dp4a")?;
        let m_pre = load_mod(PREFILL_GEMM_FATBIN, "prefill_gemm")?;
        let m_fa = load_mod(FLASH_ATTN_FATBIN, "flash_attn")?;
        let m_ops = load_mod(OPS_FATBIN, "ops")?;
        let m_eag = load_mod(EAGLE_CUDA_FATBIN, "eagle_cuda")?;
        let m_kvb = load_mod(KVBITS_CUDA_FATBIN, "kvbits_cuda")?;

        Ok(Self {
            _mods: [m_mmq, m_pre, m_fa, m_ops, m_eag, m_kvb],
            ctx,
            embed_tokens: get_fn(m_ops, "acme_embed_tokens")?,
            rmsnorm_f32: get_fn(m_ops, "acme_rmsnorm_f32")?,
            rmsnorm_f16: get_fn(m_ops, "acme_rmsnorm_f16")?,
            rmsnorm_q8_1: get_fn(m_ops, "acme_rmsnorm_q8_1")?,
            quantize_q8_1: get_fn(m_ops, "acme_quantize_q8_1")?,
            qk_norm_rope_kv_append: get_fn(m_ops, "acme_qk_norm_rope_kv_append")?,
            qk_norm_rope_kv_append_paged: get_fn(m_ops, "acme_qk_norm_rope_kv_append_paged")?,
            qk_norm_rope_kv_append_batched: get_fn(m_ops, "acme_qk_norm_rope_kv_append_batched")?,
            qk_norm_rope_kv_append_paged_batched: get_fn(
                m_ops,
                "acme_qk_norm_rope_kv_append_paged_batched",
            )?,
            qk_norm_rope_kv_append_packed: get_fn(m_ops, "acme_qk_norm_rope_kv_append_packed")?,
            qk_norm_rope_kv_append_packed_paged: get_fn(
                m_ops,
                "acme_qk_norm_rope_kv_append_packed_paged",
            )?,
            qk_norm_rope_kv_append_packed_f16: get_fn(
                m_ops,
                "acme_qk_norm_rope_kv_append_packed_f16",
            )?,
            qk_norm_rope_kv_append_packed_f16_paged: get_fn(
                m_ops,
                "acme_qk_norm_rope_kv_append_packed_f16_paged",
            )?,
            kv_shift_rope: get_fn(m_ops, "acme_kv_shift_rope")?,
            swiglu: get_fn(m_ops, "acme_swiglu")?,
            swiglu_f16: get_fn(m_ops, "acme_swiglu_f16")?,
            swiglu_packed_f16: get_fn(m_ops, "acme_swiglu_packed_f16")?,
            swiglu_packed_f16_in: get_fn(m_ops, "acme_swiglu_packed_f16_in")?,
            add_inplace: get_fn(m_ops, "acme_add_inplace")?,
            f32_to_f16: get_fn(m_ops, "acme_f32_to_f16")?,
            argmax_topk_pass1: get_fn(m_ops, "acme_argmax_topk_pass1")?,
            argmax_topk_pass2: get_fn(m_ops, "acme_argmax_topk_pass2")?,
            batch_argmax: get_fn(m_ops, "acme_batch_argmax")?,
            copy_tap_feature: get_fn(m_ops, "acme_copy_tap_feature")?,

            matvec_q4_k: get_fn(m_mmq, "acme_matvec_q4_k_dp4a")?,
            matvec_q4_k_multi: get_fn(m_mmq, "acme_matvec_q4_k_multi_dp4a")?,
            matvec_q6_k: get_fn(m_mmq, "acme_matvec_q6_k_dp4a")?,
            matvec_q6_k_r4: get_fn(m_mmq, "acme_matvec_q6_k_r4_dp4a")?,
            matvec_q4_0: get_fn(m_mmq, "acme_matvec_q4_0_dp4a")?,
            matvec_q8_0: get_fn(m_mmq, "acme_matvec_q8_0_dp4a")?,
            matvec_q5_0: get_fn(m_mmq, "acme_matvec_q5_0_dp4a")?,
            matvec_iq4_nl: get_fn(m_mmq, "acme_matvec_iq4_nl_dp4a")?,
            matvec_f16: get_fn(m_mmq, "acme_matvec_f16")?,
            matvec_f32: get_fn(m_mmq, "acme_matvec_f32")?,

            mmq_small_q4_k: get_fn(m_mmq, "acme_mmq_small_q4_k_dp4a")?,
            mmq_small_q4_k_multi: get_fn(m_mmq, "acme_mmq_small_q4_k_multi_dp4a")?,
            mmq_small_q6_k: get_fn(m_mmq, "acme_mmq_small_q6_k_dp4a")?,
            mmq_small_q4_0: get_fn(m_mmq, "acme_mmq_small_q4_0_dp4a")?,
            mmq_small_q8_0: get_fn(m_mmq, "acme_mmq_small_q8_0_dp4a")?,
            mmq_small_q5_0: get_fn(m_mmq, "acme_mmq_small_q5_0_dp4a")?,
            mmq_small_iq4_nl: get_fn(m_mmq, "acme_mmq_small_iq4_nl_dp4a")?,
            mmq_small_f16: get_fn(m_mmq, "acme_mmq_small_f16")?,
            mmq_small_f32: get_fn(m_mmq, "acme_mmq_small_f32")?,

            dequant_f16_q4_k: get_fn(m_pre, "acme_dequant_f16_q4_k")?,
            dequant_f16_q6_k: get_fn(m_pre, "acme_dequant_f16_q6_k")?,
            dequant_f16_q4_0: get_fn(m_pre, "acme_dequant_f16_q4_0")?,
            dequant_f16_q8_0: get_fn(m_pre, "acme_dequant_f16_q8_0")?,
            dequant_f16_q5_0: get_fn(m_pre, "acme_dequant_f16_q5_0")?,
            dequant_f16_iq4_nl: get_fn(m_pre, "acme_dequant_f16_iq4_nl")?,
            dequant_f16_f32: get_fn(m_pre, "acme_dequant_f16_f32")?,

            mmq_prefill_q4_k: get_fn(m_pre, "acme_mmq_prefill_q4_k")?,
            mmq_prefill_q6_k: get_fn(m_pre, "acme_mmq_prefill_q6_k")?,
            mmq_prefill_q4_0: get_fn(m_pre, "acme_mmq_prefill_q4_0")?,
            mmq_prefill_q8_0: get_fn(m_pre, "acme_mmq_prefill_q8_0")?,
            mmq_prefill_q5_0: get_fn(m_pre, "acme_mmq_prefill_q5_0")?,
            mmq_prefill_iq4_nl: get_fn(m_pre, "acme_mmq_prefill_iq4_nl")?,
            mmq_prefill_f16: get_fn(m_pre, "acme_mmq_prefill_f16")?,
            mmq_prefill_f32: get_fn(m_pre, "acme_mmq_prefill_f32")?,

            flash_attn_prefill: get_fn(m_fa, "acme_flash_attn_prefill")?,
            flash_attn_prefill_f16: get_fn(m_fa, "acme_flash_attn_prefill_f16")?,
            flash_attn_prefill_paged: get_fn(m_fa, "acme_flash_attn_prefill_paged")?,
            flash_attn_prefill_paged_f16: get_fn(m_fa, "acme_flash_attn_prefill_paged_f16")?,
            flash_attn_decode: get_fn(m_fa, "acme_flash_attn_decode")?,
            flash_attn_decode_splitk_part: get_fn(m_fa, "acme_flash_attn_decode_splitk_part")?,
            flash_attn_decode_splitk_part_batched: get_fn(
                m_fa,
                "acme_flash_attn_decode_splitk_part_batched",
            )?,
            flash_attn_decode_splitk_part_paged_batched: get_fn(
                m_fa,
                "acme_flash_attn_decode_splitk_part_paged_batched",
            )?,
            flash_attn_decode_splitk_reduce: get_fn(m_fa, "acme_flash_attn_decode_splitk_reduce")?,
            flash_attn_decode_splitk_reduce_batched: get_fn(
                m_fa,
                "acme_flash_attn_decode_splitk_reduce_batched",
            )?,

            eagle_gather_tap3: get_fn(m_eag, "acme_eagle_gather_tap3")?,
            eagle_concat_norm: get_fn(m_eag, "acme_eagle_concat_norm")?,

            kvbits_encode: get_fn(m_kvb, "acme_kvbits_encode")?,
            kvbits_attn_decode_part: get_fn(m_kvb, "acme_kvbits_attn_decode_part")?,
            kvbits_attn_decode_reduce: get_fn(m_kvb, "acme_kvbits_attn_decode_reduce")?,
            kvbits_attn_prefill: get_fn(m_kvb, "acme_kvbits_attn_prefill")?,
        })
    }

    pub fn matvec_rows_per_block(ty: GgmlType) -> u32 {
        match ty {
            GgmlType::Q4_K => 8,
            _ => 4,
        }
    }

    pub fn mmq_small_rows_per_block(ty: GgmlType) -> u32 {
        match ty {
            GgmlType::Q6_K => 16,
            GgmlType::Q4_K => 8,
            _ => 4,
        }
    }

    pub fn matvec_fn(&self, ty: GgmlType) -> Result<CUfunction> {
        match ty {
            GgmlType::Q4_K => Ok(self.matvec_q4_k),
            GgmlType::Q6_K => Ok(self.matvec_q6_k),
            GgmlType::Q4_0 => Ok(self.matvec_q4_0),
            GgmlType::Q8_0 => Ok(self.matvec_q8_0),
            GgmlType::Q5_0 => Ok(self.matvec_q5_0),
            GgmlType::Iq4Nl => Ok(self.matvec_iq4_nl),
            GgmlType::F16 => Ok(self.matvec_f16),
            GgmlType::F32 => Ok(self.matvec_f32),
            GgmlType::Other(c) => Err(AppError::UnsupportedTensorType(c)),
        }
    }

    pub fn mmq_small_fn(&self, ty: GgmlType) -> Result<CUfunction> {
        match ty {
            GgmlType::Q4_K => Ok(self.mmq_small_q4_k),
            GgmlType::Q6_K => Ok(self.mmq_small_q6_k),
            GgmlType::Q4_0 => Ok(self.mmq_small_q4_0),
            GgmlType::Q8_0 => Ok(self.mmq_small_q8_0),
            GgmlType::Q5_0 => Ok(self.mmq_small_q5_0),
            GgmlType::Iq4Nl => Ok(self.mmq_small_iq4_nl),
            GgmlType::F16 => Ok(self.mmq_small_f16),
            GgmlType::F32 => Ok(self.mmq_small_f32),
            GgmlType::Other(c) => Err(AppError::UnsupportedTensorType(c)),
        }
    }

    pub fn dequant_f16_fn(&self, ty: GgmlType) -> Result<Option<CUfunction>> {
        match ty {
            GgmlType::F16 => Ok(None),
            GgmlType::Q4_K => Ok(Some(self.dequant_f16_q4_k)),
            GgmlType::Q6_K => Ok(Some(self.dequant_f16_q6_k)),
            GgmlType::Q4_0 => Ok(Some(self.dequant_f16_q4_0)),
            GgmlType::Q8_0 => Ok(Some(self.dequant_f16_q8_0)),
            GgmlType::Q5_0 => Ok(Some(self.dequant_f16_q5_0)),
            GgmlType::Iq4Nl => Ok(Some(self.dequant_f16_iq4_nl)),
            GgmlType::F32 => Ok(Some(self.dequant_f16_f32)),
            GgmlType::Other(c) => Err(AppError::UnsupportedTensorType(c)),
        }
    }

    pub fn mmq_prefill_fn(&self, ty: GgmlType) -> Result<CUfunction> {
        match ty {
            GgmlType::Q4_K => Ok(self.mmq_prefill_q4_k),
            GgmlType::Q6_K => Ok(self.mmq_prefill_q6_k),
            GgmlType::Q4_0 => Ok(self.mmq_prefill_q4_0),
            GgmlType::Q8_0 => Ok(self.mmq_prefill_q8_0),
            GgmlType::Q5_0 => Ok(self.mmq_prefill_q5_0),
            GgmlType::Iq4Nl => Ok(self.mmq_prefill_iq4_nl),
            GgmlType::F16 => Ok(self.mmq_prefill_f16),
            GgmlType::F32 => Ok(self.mmq_prefill_f32),
            GgmlType::Other(c) => Err(AppError::UnsupportedTensorType(c)),
        }
    }
}

impl Drop for CudaModules {
    fn drop(&mut self) {
        // SAFETY: All dependent graphs/streams are synchronized before module drop.
        unsafe {
            let _ = cuCtxSetCurrent(self.ctx.ctx);
            for m in self._mods {
                if !m.is_null() {
                    let _ = cuModuleUnload(m);
                }
            }
        }
    }
}

/// Launches a CUDA kernel with explicit grid/block dimensions and parameter pointers.
///
/// # Safety
/// Every pointer in `params` must point to a value matching the exact ABI of `func`.
pub unsafe fn launch_kernel(
    stream: &CudaStream,
    func: CUfunction,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    params: &mut [*mut c_void],
    label: &str,
) -> Result<()> {
    check_cu(
        cuLaunchKernel(
            func,
            grid.0,
            grid.1,
            grid.2,
            block.0,
            block.1,
            block.2,
            0,
            stream.raw(),
            params.as_mut_ptr(),
            ptr::null_mut(),
        ),
        label,
    )
}
