//! Forward pass của decoder-only transformer, chạy tuần tự từng token.
//!
//! Bố cục một khối (đúng như HuggingFace LLaMA/Qwen):
//!
//! ```text
//! h  = rmsnorm(x, attn_norm)
//! q  = Wq·h   k = Wk·h   v = Wv·h
//! q, k = qk_norm(q), qk_norm(k)          (nếu có)
//! q, k = rope(q, pos), rope(k, pos)
//! attn = softmax(q·kᵀ / √head_dim) · v   (GQA, nhân quả)
//! x  = x + Wo·attn
//! h2 = rmsnorm(x, ffn_norm)
//! x  = x + Wdown·(silu(Wgate·h2) ⊙ Wup·h2)
//! ```
//!
//! Ra khỏi khối cuối: `logits = Wout · rmsnorm(x, output_norm)`.
//!
//! Mọi bộ đệm được cấp phát một lần trong [`Session::new`]; `step` không cấp
//! phát. Đây là điều kiện để v1 chỉ cần thay `ops::matvec` là nhanh lên, không
//! phải sửa tầng này.

use crate::error::{AppError, Result};
use crate::gguf::GgufFile;
#[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
use crate::gpu_backend::BackendSession;
use crate::gpu_backend::{check_backend_compile_support, GPU_TOPK_MAX};
use crate::gpu_config::{
    DeviceMode, GpuBackend, GpuOffload, DEFAULT_GPU_MIN_PROMPT, DEFAULT_GPU_PREFILL_CHUNK,
    MAX_GPU_PREFILL_CHUNK,
};
use crate::kv_cache::{CpuPagedKvPool, KvCache, KvMode, KvType};
use crate::kvbits::KvBitsWeights;
use crate::model::layer::{
    forward_layer, forward_layer_batch, forward_layer_batch_paged, forward_layer_batch_traced,
    forward_layer_decode_multi, forward_layer_decode_multi_paged, forward_layer_paged,
    forward_layer_traced, ExecContext,
};
use crate::model::repack::{RepackWidth, RepackedWeights};
use crate::model::scratch::{BatchScratch, Scratch};
use crate::model::weights::Weights;
use crate::model::ModelConfig;
use crate::ops::{
    fill_rope_tables, matmul_repacked_with, matvec_repacked_prequant_with, matvec_repacked_with,
    matvec_with, rmsnorm, rmsnorm_quantize_q8_0, rmsnorm_quantize_q8_k, KernelKind, KernelTable,
    QuantScratch, RopeLayout, DEFAULT_PREFILL_BATCH, MAX_PREFILL_BATCH, PREFILL_BATCH_MIN_TOKENS,
};
use crate::sampler::Sampler;
use crate::thread_pool::{default_threads, ThreadPool};

/// Cấu hình + trọng số, không trạng thái.
pub struct Model<'a> {
    pub cfg: ModelConfig,
    pub w: Weights<'a>,
    pub repacked: Option<RepackedWeights>,
}

impl<'a> Model<'a> {
    pub fn load(g: &'a GgufFile) -> Result<Self> {
        Self::load_with_options(g, true)
    }

    /// Nạp model; tắt `repack` để giữ nguyên mmap gốc (vd `--inspect`, `--no-repack`, hoặc Full-GPU).
    pub fn load_with_options(g: &'a GgufFile, repack: bool) -> Result<Self> {
        Self::load_with_repack(g, repack.then_some(RepackWidth::Auto))
    }

    /// Nạp model với chiều rộng repack chỉ định (`None` tắt hoàn toàn repack CPU).
    pub fn load_with_repack(g: &'a GgufFile, repack_width: Option<RepackWidth>) -> Result<Self> {
        let meta = g.metadata();
        let mut cfg = ModelConfig::from_metadata(meta)?;
        let tie_key = format!("{}.tie_word_embeddings", cfg.arch);
        if meta.get(&tie_key).is_none()
            && !g.has_tensor("output.weight")
            && g.has_tensor("token_embd.weight")
        {
            cfg.tie_embeddings = true;
        }
        let qk_norm_key = format!("{}.attention.qk_norm", cfg.arch);
        if meta.get(&qk_norm_key).is_none()
            && g.has_tensor("blk.0.attn_q_norm.weight")
            && g.has_tensor("blk.0.attn_k_norm.weight")
        {
            cfg.has_qk_norm = true;
        }
        let w = Weights::load(g, &cfg)?;
        let repacked = match repack_width {
            Some(width) => Some(RepackedWeights::from_weights_with_width(&w, width)?),
            None => None,
        };
        Ok(Self { cfg, w, repacked })
    }
}

impl std::fmt::Debug for Model<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model")
            .field("cfg", &self.cfg)
            .field("elements", &self.w.total_elements())
            .finish()
    }
}

/// Tuỳ chọn thực thi cho một `Session` (số luồng, kernel SIMD, KV cache, batch prefill, GPU/Hybrid).
#[derive(Debug, Clone)]
pub struct SessionOptions {
    /// `None` dùng `default_threads()`.
    pub threads: Option<usize>,
    pub kernel: KernelKind,
    pub rope_layout: RopeLayout,
    pub kv_type: KvType,
    pub kv_mode: KvMode,
    pub prefill_batch: usize,
    pub pin_threads: bool,
    pub large_pages: bool,
    pub device: DeviceMode,
    pub gpu_backend: GpuBackend,
    pub gpu_offload: GpuOffload,
    pub gpu_min_prompt: usize,
    pub gpu_prefill_chunk: usize,
    pub gpu_adapter: Option<String>,
    pub no_repack: bool,
    pub repack_width: RepackWidth,
    pub kvbits_path: Option<std::path::PathBuf>,
    pub kvbits: Option<std::sync::Arc<KvBitsWeights>>,
}

impl Default for SessionOptions {
    fn default() -> Self {
        Self {
            threads: None,
            kernel: KernelKind::Auto,
            rope_layout: RopeLayout::HalfSplit,
            kv_type: KvType::F32,
            kv_mode: KvMode::Strict,
            prefill_batch: DEFAULT_PREFILL_BATCH,
            pin_threads: false,
            large_pages: false,
            device: DeviceMode::Auto,
            gpu_backend: GpuBackend::Auto,
            gpu_offload: GpuOffload::Prefill,
            gpu_min_prompt: DEFAULT_GPU_MIN_PROMPT,
            gpu_prefill_chunk: DEFAULT_GPU_PREFILL_CHUNK,
            gpu_adapter: None,
            no_repack: false,
            repack_width: RepackWidth::Auto,
            kvbits_path: None,
            kvbits: None,
        }
    }
}

#[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
struct GpuRuntime {
    session: BackendSession,
    offload: GpuOffload,
    min_prompt: usize,
    chunk_size: usize,
}

struct CpuPagedState {
    pool: CpuPagedKvPool,
    block_table: Vec<u32>,
}

/// Trạng thái một phiên sinh: KV cache + bộ đệm trung gian + pool & kernel (+ GPU tuỳ chọn).
pub struct Session<'m, 'g> {
    model: &'m Model<'g>,
    kv: KvCache,
    cpu_paged: Option<CpuPagedState>,
    paged_max_slot_ctx: Option<usize>,
    pos: usize,
    scratch: Scratch,
    batch_scratch: Option<BatchScratch>,
    kernels: KernelTable,
    pool: ThreadPool,
    rope_layout: RopeLayout,
    prefill_batch: usize,
    total_tokens_processed: usize,
    shift_count: usize,
    #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
    gpu: Option<GpuRuntime>,
    #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
    gpu_cand_buf: Vec<(u32, f32)>,
    gpu_synced_pos: usize,
    gpu_synced_shifts: usize,
    gpu_fallback_reason: Option<String>,
    device_mode: DeviceMode,
    no_repack: bool,
    kvbits: Option<std::sync::Arc<KvBitsWeights>>,
}

impl<'m, 'g> Session<'m, 'g> {
    /// Cấp phát toàn bộ bộ đệm với cấu hình mặc định (auto kernel, auto threads).
    pub fn new(model: &'m Model<'g>, max_ctx: usize) -> Result<Self> {
        Self::with_options(model, max_ctx, SessionOptions::default())
    }

    /// Cấp phát toàn bộ bộ đệm với `SessionOptions` chỉ định.
    pub fn with_options(
        model: &'m Model<'g>,
        max_ctx: usize,
        opts: SessionOptions,
    ) -> Result<Self> {
        let cfg = &model.cfg;
        if max_ctx == 0 {
            return Err(AppError::InvalidInput("ctx phải lớn hơn 0".into()));
        }
        if max_ctx > cfg.n_ctx {
            return Err(AppError::ContextOverflow {
                pos: max_ctx,
                ctx: cfg.n_ctx,
            });
        }
        if let Some(0) = opts.threads {
            return Err(AppError::InvalidInput("threads phải lớn hơn 0".into()));
        }
        if opts.prefill_batch == 0 || opts.prefill_batch > MAX_PREFILL_BATCH {
            return Err(AppError::InvalidInput(format!(
                "prefill_batch phải nằm trong 1..={MAX_PREFILL_BATCH} (nhận {})",
                opts.prefill_batch
            )));
        }
        if opts.gpu_prefill_chunk == 0 || opts.gpu_prefill_chunk > MAX_GPU_PREFILL_CHUNK {
            return Err(AppError::InvalidInput(format!(
                "gpu_prefill_chunk phải nằm trong 1..={MAX_GPU_PREFILL_CHUNK} (nhận {})",
                opts.gpu_prefill_chunk
            )));
        }

        check_backend_compile_support(opts.device, opts.gpu_backend)?;

        let cli_kernel = match opts.kernel {
            KernelKind::Auto => None,
            other => Some(other),
        };
        let kernels = KernelTable::resolve(cli_kernel)?;
        let n_threads = opts.threads.unwrap_or_else(default_threads);
        let pool = ThreadPool::with_options(n_threads, opts.pin_threads);
        let kvbits = if let Some(ref arc) = opts.kvbits {
            Some(std::sync::Arc::clone(arc))
        } else if let Some(ref path) = opts.kvbits_path {
            Some(std::sync::Arc::new(KvBitsWeights::load(path, cfg)?))
        } else {
            None
        };
        let eff_kv_type = if kvbits.is_some() {
            KvType::KvBits
        } else {
            opts.kv_type
        };
        let kv = if let Some(ref kb) = kvbits {
            KvCache::with_kvbits(cfg, max_ctx, kb.rank, opts.kv_mode, opts.large_pages)?
        } else {
            KvCache::with_options(cfg, max_ctx, eff_kv_type, opts.kv_mode, opts.large_pages)?
        };
        let mut opts_eff = opts;
        opts_eff.kv_type = eff_kv_type;
        opts_eff.kvbits = kvbits.clone();

        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        let (gpu, gpu_fallback_reason) = if opts_eff.device == DeviceMode::Cpu {
            (None, None)
        } else {
            match init_gpu_runtime(model, max_ctx, &opts_eff) {
                Ok(rt) => (Some(rt), None),
                Err(e) => {
                    if opts_eff.device == DeviceMode::Gpu {
                        return Err(e);
                    }
                    (None, Some(e.to_string()))
                }
            }
        };
        #[cfg(not(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda")))]
        let gpu_fallback_reason: Option<String> = None;

        Ok(Self {
            model,
            kv,
            cpu_paged: None,
            paged_max_slot_ctx: None,
            pos: 0,
            scratch: Scratch::new(cfg, max_ctx),
            batch_scratch: None,
            kernels,
            pool,
            rope_layout: opts_eff.rope_layout,
            prefill_batch: opts_eff.prefill_batch,
            total_tokens_processed: 0,
            shift_count: 0,
            #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
            gpu,
            #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
            gpu_cand_buf: Vec::with_capacity(GPU_TOPK_MAX),
            gpu_synced_pos: 0,
            gpu_synced_shifts: 0,
            gpu_fallback_reason,
            device_mode: opts_eff.device,
            no_repack: opts_eff.no_repack,
            kvbits,
        })
    }

    /// Tạo thêm 1 `Session` dùng chung trọng số GPU với `base` (nếu backend hỗ trợ, ví dụ CUDA `Arc<CudaShared>`).
    /// Tự fallback về `with_options` trên CPU / Vulkan / `wgpu` hoặc khi offload không khớp.
    pub fn with_shared_slot(
        base: &Session<'m, 'g>,
        model: &'m Model<'g>,
        max_ctx: usize,
        opts: SessionOptions,
    ) -> Result<Self> {
        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if opts.device != DeviceMode::Cpu {
            let cfg = &model.cfg;
            if max_ctx == 0 {
                return Err(AppError::InvalidInput("ctx phải lớn hơn 0".into()));
            }
            if max_ctx > cfg.n_ctx {
                return Err(AppError::ContextOverflow {
                    pos: max_ctx,
                    ctx: cfg.n_ctx,
                });
            }
            if let Some(0) = opts.threads {
                return Err(AppError::InvalidInput("threads phải lớn hơn 0".into()));
            }
            if opts.prefill_batch == 0 || opts.prefill_batch > MAX_PREFILL_BATCH {
                return Err(AppError::InvalidInput(format!(
                    "prefill_batch phải nằm trong 1..={MAX_PREFILL_BATCH} (nhận {})",
                    opts.prefill_batch
                )));
            }
            if opts.gpu_prefill_chunk == 0 || opts.gpu_prefill_chunk > MAX_GPU_PREFILL_CHUNK {
                return Err(AppError::InvalidInput(format!(
                    "gpu_prefill_chunk phải nằm trong 1..={MAX_GPU_PREFILL_CHUNK} (nhận {})",
                    opts.gpu_prefill_chunk
                )));
            }
            check_backend_compile_support(opts.device, opts.gpu_backend)?;

            if let Some(ref base_gpu) = base.gpu {
                let backend_compatible = opts.gpu_backend == GpuBackend::Auto
                    || (opts.gpu_backend == GpuBackend::Cuda && base_gpu.session.is_cuda());
                if backend_compatible && base_gpu.offload == opts.gpu_offload {
                    let kvbits = if let Some(ref arc) = opts.kvbits {
                        Some(std::sync::Arc::clone(arc))
                    } else if let Some(ref path) = opts.kvbits_path {
                        Some(std::sync::Arc::new(KvBitsWeights::load(path, cfg)?))
                    } else {
                        None
                    };
                    let eff_kv_type = if kvbits.is_some() {
                        KvType::KvBits
                    } else {
                        opts.kv_type
                    };
                    let mut opts_eff = opts.clone();
                    opts_eff.kv_type = eff_kv_type;
                    opts_eff.kvbits = kvbits.clone();
                    if let Some(cloned) = base_gpu.session.clone_slot(max_ctx, &opts_eff)? {
                        let cli_kernel = match opts_eff.kernel {
                            KernelKind::Auto => None,
                            other => Some(other),
                        };
                        let kernels = KernelTable::resolve(cli_kernel)?;
                        let n_threads = opts_eff.threads.unwrap_or_else(default_threads);
                        let pool = ThreadPool::with_options(n_threads, opts_eff.pin_threads);
                        let kv = if let Some(ref kb) = kvbits {
                            KvCache::with_kvbits(
                                cfg,
                                max_ctx,
                                kb.rank,
                                opts_eff.kv_mode,
                                opts_eff.large_pages,
                            )?
                        } else {
                            KvCache::with_options(
                                cfg,
                                max_ctx,
                                eff_kv_type,
                                opts_eff.kv_mode,
                                opts_eff.large_pages,
                            )?
                        };
                        return Ok(Self {
                            model,
                            kv,
                            cpu_paged: None,
                            paged_max_slot_ctx: None,
                            pos: 0,
                            scratch: Scratch::new(cfg, max_ctx),
                            batch_scratch: None,
                            kernels,
                            pool,
                            rope_layout: opts_eff.rope_layout,
                            prefill_batch: opts_eff.prefill_batch,
                            total_tokens_processed: 0,
                            shift_count: 0,
                            gpu: Some(GpuRuntime {
                                session: cloned,
                                offload: base_gpu.offload,
                                min_prompt: base_gpu.min_prompt,
                                chunk_size: base_gpu.chunk_size,
                            }),
                            gpu_cand_buf: Vec::with_capacity(GPU_TOPK_MAX),
                            gpu_synced_pos: 0,
                            gpu_synced_shifts: 0,
                            gpu_fallback_reason: None,
                            device_mode: opts_eff.device,
                            no_repack: opts_eff.no_repack,
                            kvbits,
                        });
                    }
                }
            }
        }
        let _ = base;
        Self::with_options(model, max_ctx, opts)
    }

    /// Tạo `Session` CPU dùng chung một `CpuPagedKvPool` (`PagedAttention`).
    pub fn with_paged_cpu_pool(
        model: &'m Model<'g>,
        pool: CpuPagedKvPool,
        max_slot_ctx: usize,
        opts: SessionOptions,
    ) -> Result<Self> {
        let cfg = &model.cfg;
        if max_slot_ctx == 0 {
            return Err(AppError::InvalidInput("ctx phải lớn hơn 0".into()));
        }
        if max_slot_ctx > cfg.n_ctx {
            return Err(AppError::ContextOverflow {
                pos: max_slot_ctx,
                ctx: cfg.n_ctx,
            });
        }
        if let Some(0) = opts.threads {
            return Err(AppError::InvalidInput("threads phải lớn hơn 0".into()));
        }
        if opts.prefill_batch == 0 || opts.prefill_batch > MAX_PREFILL_BATCH {
            return Err(AppError::InvalidInput(format!(
                "prefill_batch phải nằm trong 1..={MAX_PREFILL_BATCH} (nhận {})",
                opts.prefill_batch
            )));
        }
        let cli_kernel = match opts.kernel {
            KernelKind::Auto => None,
            other => Some(other),
        };
        let kernels = KernelTable::resolve(cli_kernel)?;
        let n_threads = opts.threads.unwrap_or_else(default_threads);
        let thread_pool = ThreadPool::with_options(n_threads, opts.pin_threads);
        let kv = KvCache::with_options(cfg, 1, pool.kv_type(), KvMode::Strict, false)?;
        Ok(Self {
            model,
            kv,
            cpu_paged: Some(CpuPagedState {
                pool,
                block_table: Vec::new(),
            }),
            paged_max_slot_ctx: Some(max_slot_ctx),
            pos: 0,
            scratch: Scratch::new(cfg, max_slot_ctx),
            batch_scratch: None,
            kernels,
            pool: thread_pool,
            rope_layout: opts.rope_layout,
            prefill_batch: opts.prefill_batch,
            total_tokens_processed: 0,
            shift_count: 0,
            #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
            gpu: None,
            #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
            gpu_cand_buf: Vec::with_capacity(GPU_TOPK_MAX),
            gpu_synced_pos: 0,
            gpu_synced_shifts: 0,
            gpu_fallback_reason: None,
            device_mode: DeviceMode::Cpu,
            no_repack: opts.no_repack,
            kvbits: None,
        })
    }

    /// Tạo `Session` gốc sở hữu shared KV block pool (`CudaKvPool` hoặc `CpuPagedKvPool`).
    /// Tự fallback về `Session::with_options` nếu backend/tùy chọn không tương thích PagedAttention.
    pub fn with_paged_pool(
        model: &'m Model<'g>,
        pool_tokens: usize,
        max_slot_ctx: usize,
        opts: SessionOptions,
    ) -> Result<Self> {
        let cfg = &model.cfg;
        if opts.kv_type == KvType::KvBits || opts.kv_mode != KvMode::Strict || pool_tokens == 0 {
            return Self::with_options(model, max_slot_ctx, opts);
        }
        if max_slot_ctx == 0 {
            return Err(AppError::InvalidInput("ctx phải lớn hơn 0".into()));
        }
        if max_slot_ctx > cfg.n_ctx {
            return Err(AppError::ContextOverflow {
                pos: max_slot_ctx,
                ctx: cfg.n_ctx,
            });
        }
        if let Some(0) = opts.threads {
            return Err(AppError::InvalidInput("threads phải lớn hơn 0".into()));
        }
        if opts.prefill_batch == 0 || opts.prefill_batch > MAX_PREFILL_BATCH {
            return Err(AppError::InvalidInput(format!(
                "prefill_batch phải nằm trong 1..={MAX_PREFILL_BATCH} (nhận {})",
                opts.prefill_batch
            )));
        }
        if opts.gpu_prefill_chunk == 0 || opts.gpu_prefill_chunk > MAX_GPU_PREFILL_CHUNK {
            return Err(AppError::InvalidInput(format!(
                "gpu_prefill_chunk phải nằm trong 1..={MAX_GPU_PREFILL_CHUNK} (nhận {})",
                opts.gpu_prefill_chunk
            )));
        }
        check_backend_compile_support(opts.device, opts.gpu_backend)?;

        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if opts.device != DeviceMode::Cpu && matches!(opts.gpu_offload, GpuOffload::All) {
            let try_cuda_paged = matches!(opts.gpu_backend, GpuBackend::Auto | GpuBackend::Cuda);
            if try_cuda_paged {
                match BackendSession::init_paged_cuda(model, pool_tokens, max_slot_ctx, &opts) {
                    Ok(Some(cuda_sess)) => {
                        let cli_kernel = match opts.kernel {
                            KernelKind::Auto => None,
                            other => Some(other),
                        };
                        let kernels = KernelTable::resolve(cli_kernel)?;
                        let n_threads = opts.threads.unwrap_or_else(default_threads);
                        let thread_pool = ThreadPool::with_options(n_threads, opts.pin_threads);
                        let chunk_size = cuda_sess.effective_prefill_chunk(opts.gpu_prefill_chunk);
                        let kv =
                            KvCache::with_options(cfg, 1, opts.kv_type, KvMode::Strict, false)?;
                        return Ok(Self {
                            model,
                            kv,
                            cpu_paged: None,
                            paged_max_slot_ctx: Some(max_slot_ctx),
                            pos: 0,
                            scratch: Scratch::new(cfg, max_slot_ctx),
                            batch_scratch: None,
                            kernels,
                            pool: thread_pool,
                            rope_layout: opts.rope_layout,
                            prefill_batch: opts.prefill_batch,
                            total_tokens_processed: 0,
                            shift_count: 0,
                            gpu: Some(GpuRuntime {
                                session: cuda_sess,
                                offload: opts.gpu_offload,
                                min_prompt: opts.gpu_min_prompt,
                                chunk_size,
                            }),
                            gpu_cand_buf: Vec::with_capacity(GPU_TOPK_MAX),
                            gpu_synced_pos: 0,
                            gpu_synced_shifts: 0,
                            gpu_fallback_reason: None,
                            device_mode: opts.device,
                            no_repack: opts.no_repack,
                            kvbits: None,
                        });
                    }
                    Ok(None) => {
                        // Non-CUDA or unavailable GPU in Auto mode: fall through.
                        if opts.gpu_backend == GpuBackend::Vulkan
                            || opts.gpu_backend == GpuBackend::Wgpu
                        {
                            return Self::with_options(model, max_slot_ctx, opts);
                        }
                    }
                    Err(e) => {
                        if opts.device == DeviceMode::Gpu {
                            return Err(e);
                        }
                    }
                }
            } else {
                return Self::with_options(model, max_slot_ctx, opts);
            }
        }

        if opts.device == DeviceMode::Gpu {
            return Self::with_options(model, max_slot_ctx, opts);
        }

        // CPU paged pool (when DeviceMode::Cpu or Auto fell back to CPU with no GPU backend)
        let num_blocks = pool_tokens.div_ceil(crate::kv_paged::KV_BLOCK_SIZE).max(1);
        let cpu_pool = CpuPagedKvPool::new(cfg, num_blocks, opts.kv_type, opts.large_pages)?;
        Self::with_paged_cpu_pool(model, cpu_pool, max_slot_ctx, opts)
    }

    /// Tạo slot tiếp theo dùng chung shared KV block pool (`CudaKvPool` hoặc `CpuPagedKvPool`) với `base`.
    pub fn with_shared_paged_slot(
        base: &Session<'m, 'g>,
        model: &'m Model<'g>,
        max_slot_ctx: usize,
        opts: SessionOptions,
    ) -> Result<Self> {
        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if let Some(ref base_gpu) = base.gpu {
            if base_gpu.session.is_paged_kv() {
                if let Some(cloned) = base_gpu.session.clone_paged_slot(max_slot_ctx)? {
                    let cfg = &model.cfg;
                    let cli_kernel = match opts.kernel {
                        KernelKind::Auto => None,
                        other => Some(other),
                    };
                    let kernels = KernelTable::resolve(cli_kernel)?;
                    let n_threads = opts.threads.unwrap_or_else(default_threads);
                    let thread_pool = ThreadPool::with_options(n_threads, opts.pin_threads);
                    let kv = KvCache::with_options(cfg, 1, opts.kv_type, KvMode::Strict, false)?;
                    return Ok(Self {
                        model,
                        kv,
                        cpu_paged: None,
                        paged_max_slot_ctx: Some(max_slot_ctx),
                        pos: 0,
                        scratch: Scratch::new(cfg, max_slot_ctx),
                        batch_scratch: None,
                        kernels,
                        pool: thread_pool,
                        rope_layout: opts.rope_layout,
                        prefill_batch: opts.prefill_batch,
                        total_tokens_processed: 0,
                        shift_count: 0,
                        gpu: Some(GpuRuntime {
                            session: cloned,
                            offload: base_gpu.offload,
                            min_prompt: base_gpu.min_prompt,
                            chunk_size: base_gpu.chunk_size,
                        }),
                        gpu_cand_buf: Vec::with_capacity(GPU_TOPK_MAX),
                        gpu_synced_pos: 0,
                        gpu_synced_shifts: 0,
                        gpu_fallback_reason: None,
                        device_mode: opts.device,
                        no_repack: opts.no_repack,
                        kvbits: None,
                    });
                }
            }
        }
        if let Some(ref cp) = base.cpu_paged {
            return Self::with_paged_cpu_pool(model, cp.pool.clone(), max_slot_ctx, opts);
        }
        Self::with_shared_slot(base, model, max_slot_ctx, opts)
    }

    pub fn is_paged_kv(&self) -> bool {
        if self.cpu_paged.is_some() {
            return true;
        }
        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if let Some(ref g) = self.gpu {
            return g.session.is_paged_kv();
        }
        false
    }

    pub fn paged_pool_blocks(&self) -> Option<usize> {
        if let Some(ref cp) = self.cpu_paged {
            return Some(cp.pool.num_blocks());
        }
        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if let Some(ref g) = self.gpu {
            return g.session.paged_pool_blocks();
        }
        None
    }

    pub fn set_paged_block_table(&mut self, blocks: &[u32]) -> Result<()> {
        if let Some(ref mut cp) = self.cpu_paged {
            let num_blocks = cp.pool.num_blocks();
            for &b in blocks {
                if (b as usize) >= num_blocks {
                    return Err(AppError::InvalidInput(format!(
                        "physical block id {b} vượt num_blocks {num_blocks}"
                    )));
                }
            }
            cp.block_table.clear();
            cp.block_table.extend_from_slice(blocks);
            return Ok(());
        }
        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if let Some(ref mut g) = self.gpu {
            if g.session.is_paged_kv() {
                return g.session.set_paged_block_table(blocks);
            }
        }
        Err(AppError::InvalidInput(
            "Session hiện tại không bật PagedAttention".into(),
        ))
    }

    pub fn set_paged_pos(&mut self, pos: usize) -> Result<()> {
        let cap = self.slot_capacity();
        if pos > cap {
            return Err(AppError::ContextOverflow { pos, ctx: cap });
        }
        if !self.is_paged_kv() {
            return Err(AppError::InvalidInput(
                "Session hiện tại không bật PagedAttention".into(),
            ));
        }
        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if let Some(ref mut g) = self.gpu {
            g.session.truncate_kv(pos)?;
        }
        self.pos = pos;
        self.gpu_synced_pos = self.gpu_synced_pos.min(pos);
        Ok(())
    }

    #[inline]
    fn slot_capacity(&self) -> usize {
        self.paged_max_slot_ctx
            .unwrap_or_else(|| self.kv.capacity())
    }

    pub fn kernel_kind(&self) -> KernelKind {
        self.kernels.kind
    }

    /// Nhãn backend dùng để báo cáo hiệu năng & CSV (giữ nguyên 14 cột).
    pub fn backend_label(&self) -> String {
        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if let Some(ref gpu) = self.gpu {
            return match gpu.offload {
                GpuOffload::All => gpu.session.backend_tag(),
                GpuOffload::Prefill | GpuOffload::Layers(_) => {
                    format!(
                        "hybrid-{}+{}",
                        gpu.session.sub_backend_name(),
                        self.kernels.kind.name()
                    )
                }
            };
        }
        self.kernels.kind.name().to_string()
    }

    pub fn is_gpu_active(&self) -> bool {
        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if self.gpu.is_some() {
            return true;
        }
        false
    }

    pub fn is_full_gpu(&self) -> bool {
        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if let Some(ref g) = self.gpu {
            return matches!(g.offload, GpuOffload::All);
        }
        false
    }

    #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
    fn is_cuda_full_gpu(&self) -> bool {
        if let Some(ref g) = self.gpu {
            return matches!(g.offload, GpuOffload::All) && g.session.is_cuda();
        }
        false
    }

    pub fn gpu_fallback_reason(&self) -> Option<&str> {
        self.gpu_fallback_reason.as_deref()
    }

    pub fn gpu_decode_allocs(&self) -> usize {
        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if let Some(ref g) = self.gpu {
            return g.session.decode_gpu_allocs();
        }
        0
    }

    pub fn device_mode(&self) -> DeviceMode {
        self.device_mode
    }

    pub fn threads(&self) -> usize {
        self.pool.num_threads()
    }

    pub fn rope_layout(&self) -> RopeLayout {
        self.rope_layout
    }

    pub fn kv_type(&self) -> KvType {
        self.kv.kv_type()
    }

    pub fn kv_mode(&self) -> KvMode {
        self.kv.kv_mode()
    }

    pub fn prefill_batch(&self) -> usize {
        self.prefill_batch
    }

    pub fn large_pages_applied(&self) -> bool {
        self.kv.large_pages_applied()
    }

    pub fn shift_count(&self) -> usize {
        self.shift_count
    }

    pub fn total_tokens_processed(&self) -> usize {
        self.total_tokens_processed
    }

    pub fn cfg(&self) -> &ModelConfig {
        &self.model.cfg
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn model(&self) -> &Model<'m> {
        self.model
    }

    /// Số vị trí còn dùng được.
    pub fn remaining(&self) -> usize {
        self.slot_capacity() - self.pos
    }

    pub fn logits(&self) -> &[f32] {
        &self.scratch.logits
    }

    pub fn logits_mut(&mut self) -> &mut [f32] {
        &mut self.scratch.logits
    }

    pub fn kv_bytes(&self) -> usize {
        if let Some(ref cp) = self.cpu_paged {
            return cp.pool.bytes();
        }
        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if let Some(ref g) = self.gpu {
            if g.session.is_paged_kv() {
                return g.session.kv_bytes_used() as usize;
            }
        }
        self.kv.bytes()
    }

    /// Xoá trạng thái nhưng giữ nguyên bộ đệm đã cấp phát.
    pub fn reset(&mut self) {
        if !self.is_paged_kv() {
            self.kv.reset();
        }
        self.pos = 0;
        self.total_tokens_processed = 0;
        self.shift_count = 0;
        self.gpu_synced_pos = 0;
        self.gpu_synced_shifts = 0;
    }

    fn ensure_slot(&mut self) -> Result<()> {
        let cap = self.slot_capacity();
        if self.pos < cap {
            return Ok(());
        }
        match self.kv.kv_mode() {
            KvMode::Strict => Err(AppError::ContextOverflow {
                pos: self.pos,
                ctx: cap,
            }),
            KvMode::Shift { .. } => {
                let cfg = &self.model.cfg;
                let dropped =
                    self.kv
                        .shift_if_full(cfg.rope_dim, cfg.rope_theta, self.rope_layout)?;
                if dropped > 0 {
                    self.shift_count += 1;
                    self.pos = self.kv.len();
                }
                Ok(())
            }
        }
    }

    #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
    fn ensure_slot_full_gpu(&mut self) -> Result<()> {
        let cap = self.slot_capacity();
        if self.pos < cap {
            return Ok(());
        }
        match self.kv.kv_mode() {
            KvMode::Strict => Err(AppError::ContextOverflow {
                pos: self.pos,
                ctx: cap,
            }),
            KvMode::Shift { .. } => {
                if let Some(ref mut gpu) = self.gpu {
                    let dropped = gpu.session.shift_kv_if_full(self.pos)?;
                    if dropped > 0 {
                        self.shift_count += 1;
                        self.pos = cap - dropped;
                    }
                }
                Ok(())
            }
        }
    }

    /// Nạp `token` tại `pos`, chạy đủ forward, ghi logits vào `self.scratch.logits`.
    ///
    /// Không cấp phát bộ nhớ heap (trừ trường hợp shift với `head_dim > 512`).
    pub fn step(&mut self, token: u32) -> Result<&mut [f32]> {
        let model = self.model;
        let cfg = &model.cfg;
        let w = &model.w;

        if token as usize >= cfg.vocab {
            return Err(AppError::Tokenizer(format!(
                "token id {token} vượt bảng từ (V={})",
                cfg.vocab
            )));
        }

        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if matches!(self.gpu.as_ref().map(|g| g.offload), Some(GpuOffload::All)) {
            self.ensure_slot_full_gpu()?;
            let pos = self.pos;
            let use_gpu_embed = self
                .gpu
                .as_ref()
                .is_some_and(|g| g.session.supports_gpu_embed());
            if use_gpu_embed {
                let gpu = self
                    .gpu
                    .as_mut()
                    .ok_or_else(|| AppError::Gpu("GPU runtime bị thiếu".into()))?;
                gpu.session
                    .step_token_gpu(token, pos, &mut self.scratch.logits)?;
            } else {
                w.token_embd.row_into(token as usize, &mut self.scratch.x)?;
                let gpu = self
                    .gpu
                    .as_mut()
                    .ok_or_else(|| AppError::Gpu("GPU runtime bị thiếu".into()))?;
                gpu.session
                    .step_gpu(&self.scratch.x, pos, &mut self.scratch.logits)?;
            }
            self.pos = pos + 1;
            self.total_tokens_processed += 1;
            return Ok(&mut self.scratch.logits);
        }

        self.ensure_slot()?;

        let pos = self.pos;
        let s = &mut self.scratch;

        // ---- embedding ----
        w.token_embd.row_into(token as usize, &mut s.x)?;

        // Tính bảng cos/sin RoPE 1 lần duy nhất cho mọi layer của vị trí `pos`.
        fill_rope_tables(
            pos,
            cfg.rope_dim,
            cfg.rope_theta,
            &mut s.rope_cos,
            &mut s.rope_sin,
        );

        let repacked = if self.no_repack {
            None
        } else {
            self.model.repacked.as_ref()
        };
        let exec = ExecContext {
            kernels: &self.kernels,
            pool: &self.pool,
            rope_layout: self.rope_layout,
            kvbits: self.kvbits.as_deref(),
        };
        for (layer, lw) in w.layers.iter().enumerate() {
            let rl = repacked.map(|r| &r.layers[layer]);
            if let Some(ref cp) = self.cpu_paged {
                forward_layer_paged(cfg, lw, rl, &cp.pool, &cp.block_table, layer, pos, s, &exec)?;
            } else {
                forward_layer(cfg, lw, rl, &mut self.kv, layer, pos, s, &exec)?;
            }
        }

        // ---- đầu ra ----
        if let Some(ro) = repacked.and_then(|r| r.output.as_ref()) {
            let nb_q8 = if ro.ty.is_legacy_quant() {
                rmsnorm_quantize_q8_0(&s.x, &w.output_norm, cfg.rms_eps, &mut s.x_q8)?
            } else {
                0
            };
            let nb_q8k = if ro.ty.is_kquant() {
                rmsnorm_quantize_q8_k(&s.x, &w.output_norm, cfg.rms_eps, &mut s.x_q8k)?
            } else {
                0
            };
            matvec_repacked_prequant_with(
                ro,
                &s.x_q8[..nb_q8],
                &s.x_q8k[..nb_q8k],
                &mut s.logits,
                &self.kernels,
                &self.pool,
            )?;
        } else {
            rmsnorm(&s.x, &w.output_norm, cfg.rms_eps, &mut s.h);
            let mut qs = QuantScratch {
                q8: &mut s.x_q8,
                q8k: &mut s.x_q8k,
            };
            matvec_with(
                &w.output,
                &s.h,
                &mut qs,
                &mut s.logits,
                &self.kernels,
                &self.pool,
            )?;
        }

        self.pos = pos + 1;
        self.total_tokens_processed += 1;
        Ok(&mut self.scratch.logits)
    }

    /// Chạy 1 bước decode + lấy mẫu token kế tiếp (tự bật GPU Argmax/Top-K khi đủ điều kiện, 0 heap alloc).
    pub fn step_sample(
        &mut self,
        token: u32,
        sampler: &mut Sampler,
        recent: &[u32],
        allowed_mask: Option<&[u64]>,
        need_full_logits: bool,
    ) -> Result<u32> {
        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        {
            let top_k = if sampler.is_greedy() {
                1usize
            } else {
                sampler.config().top_k
            };
            let penalty_inactive = sampler.config().repeat_penalty <= 1.0
                || sampler.config().repeat_last_n == 0
                || recent.is_empty();
            let topk_eligible =
                sampler.is_greedy() || (penalty_inactive && (1..=GPU_TOPK_MAX).contains(&top_k));

            let mask_ok = allowed_mask.is_none()
                || self
                    .gpu
                    .as_ref()
                    .is_some_and(|g| g.session.supports_gpu_masked_topk());

            if !need_full_logits
                && mask_ok
                && topk_eligible
                && matches!(self.gpu.as_ref().map(|g| g.offload), Some(GpuOffload::All))
                && self
                    .gpu
                    .as_ref()
                    .is_some_and(|g| g.session.supports_gpu_topk())
            {
                let cfg = &self.model.cfg;
                if token as usize >= cfg.vocab {
                    return Err(AppError::Tokenizer(format!(
                        "token id {token} vượt bảng từ (V={})",
                        cfg.vocab
                    )));
                }
                self.ensure_slot_full_gpu()?;
                let pos = self.pos;
                let use_gpu_embed = self
                    .gpu
                    .as_ref()
                    .is_some_and(|g| g.session.supports_gpu_embed());
                if use_gpu_embed {
                    let gpu = self
                        .gpu
                        .as_mut()
                        .ok_or_else(|| AppError::Gpu("GPU runtime bị thiếu".into()))?;
                    gpu.session.step_token_gpu_topk(
                        token,
                        pos,
                        top_k,
                        allowed_mask,
                        &mut self.gpu_cand_buf,
                    )?;
                } else {
                    self.model
                        .w
                        .token_embd
                        .row_into(token as usize, &mut self.scratch.x)?;
                    let gpu = self
                        .gpu
                        .as_mut()
                        .ok_or_else(|| AppError::Gpu("GPU runtime bị thiếu".into()))?;
                    gpu.session.step_gpu_topk(
                        &self.scratch.x,
                        pos,
                        top_k,
                        allowed_mask,
                        &mut self.gpu_cand_buf,
                    )?;
                }
                self.pos = pos + 1;
                self.total_tokens_processed += 1;
                return Ok(sampler.sample_top_candidates(&self.gpu_cand_buf));
            }
        }
        #[cfg(not(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda")))]
        let _ = GPU_TOPK_MAX;

        let _ = need_full_logits;
        let logits = self.step(token)?;
        sampler.sample_with_mask(logits, recent, allowed_mask)
    }

    /// Chẩn đoán NumericBridge: chạy 1 bước decode và chụp `(embed, layers, logits)`.
    pub fn trace_step(&mut self, token: u32) -> Result<crate::parity::ForwardTrace> {
        let model = self.model;
        let cfg = &model.cfg;
        let w = &model.w;
        if token as usize >= cfg.vocab {
            return Err(AppError::Tokenizer(format!(
                "token id {token} vượt bảng từ (V={})",
                cfg.vocab
            )));
        }
        let label = self.backend_label();

        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if matches!(self.gpu.as_ref().map(|g| g.offload), Some(GpuOffload::All)) {
            self.ensure_slot_full_gpu()?;
            let pos = self.pos;
            let vocab = cfg.vocab;
            let use_gpu_embed = self
                .gpu
                .as_ref()
                .is_some_and(|g| g.session.supports_gpu_embed());
            let trace = if use_gpu_embed {
                let gpu = self
                    .gpu
                    .as_mut()
                    .ok_or_else(|| AppError::Gpu("GPU runtime bị thiếu".into()))?;
                gpu.session.trace_step_token_gpu(token, pos, &label)?
            } else {
                w.token_embd.row_into(token as usize, &mut self.scratch.x)?;
                let gpu = self
                    .gpu
                    .as_mut()
                    .ok_or_else(|| AppError::Gpu("GPU runtime bị thiếu".into()))?;
                gpu.session
                    .trace_step_gpu(&self.scratch.x, pos, vocab, &label)?
            };
            self.scratch.logits.copy_from_slice(&trace.logits);
            self.pos = pos + 1;
            self.total_tokens_processed += 1;
            return Ok(trace);
        }

        self.ensure_slot()?;
        let pos = self.pos;
        let d = cfg.d_model;
        let s = &mut self.scratch;
        w.token_embd.row_into(token as usize, &mut s.x)?;
        let embed = s.x[..d].to_vec();

        fill_rope_tables(
            pos,
            cfg.rope_dim,
            cfg.rope_theta,
            &mut s.rope_cos,
            &mut s.rope_sin,
        );

        let repacked = if self.no_repack {
            None
        } else {
            self.model.repacked.as_ref()
        };
        let exec = ExecContext {
            kernels: &self.kernels,
            pool: &self.pool,
            rope_layout: self.rope_layout,
            kvbits: self.kvbits.as_deref(),
        };
        let mut layers = Vec::with_capacity(w.layers.len());
        let mut post_attn = vec![0.0f32; d];
        for (layer, lw) in w.layers.iter().enumerate() {
            let rl = repacked.map(|r| &r.layers[layer]);
            forward_layer_traced(
                cfg,
                lw,
                rl,
                &mut self.kv,
                layer,
                pos,
                s,
                &exec,
                Some(&mut post_attn),
            )?;
            layers.push(crate::parity::LayerTrace {
                layer,
                post_attn: post_attn.clone(),
                post_ffn: s.x[..d].to_vec(),
            });
        }

        self.compute_logits_from_x()?;
        self.pos = pos + 1;
        self.total_tokens_processed += 1;
        Ok(crate::parity::ForwardTrace {
            embed,
            layers,
            logits: self.scratch.logits.clone(),
            backend_label: label,
        })
    }

    /// Chẩn đoán NumericBridge: chạy `prefill` và chụp `(embed, layers, logits)` tại token cuối.
    pub fn trace_prefill(&mut self, tokens: &[u32]) -> Result<crate::parity::ForwardTrace> {
        if tokens.is_empty() {
            return Err(AppError::InvalidInput(
                "trace_prefill cần ít nhất 1 token".into(),
            ));
        }
        let cfg = &self.model.cfg;
        let w = &self.model.w;
        for &t in tokens {
            if t as usize >= cfg.vocab {
                return Err(AppError::Tokenizer(format!(
                    "token id {t} vượt bảng từ (V={})",
                    cfg.vocab
                )));
            }
        }
        let label = self.backend_label();
        let d = cfg.d_model;

        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if let Some(ref gpu) = self.gpu {
            if matches!(gpu.offload, GpuOffload::All) {
                let chunk_cap = gpu.chunk_size.max(1);
                let mut offset = 0usize;
                while tokens.len() - offset > chunk_cap {
                    let end = offset + chunk_cap;
                    self.prefill_gpu(&tokens[offset..end])?;
                    offset = end;
                }
                let tail = &tokens[offset..];
                let start_pos = self.pos;
                let vocab = cfg.vocab;
                let use_gpu_embed = self
                    .gpu
                    .as_ref()
                    .is_some_and(|g| g.session.supports_gpu_embed());
                let trace = if use_gpu_embed {
                    let g = self
                        .gpu
                        .as_mut()
                        .ok_or_else(|| AppError::Gpu("GPU runtime bị thiếu".into()))?;
                    g.session
                        .trace_prefill_tokens_gpu(tail, start_pos, &label)?
                } else {
                    let mut x_in = vec![0.0f32; tail.len() * d];
                    for (i, &tok) in tail.iter().enumerate() {
                        w.token_embd
                            .row_into(tok as usize, &mut x_in[i * d..(i + 1) * d])?;
                    }
                    let g = self
                        .gpu
                        .as_mut()
                        .ok_or_else(|| AppError::Gpu("GPU runtime bị thiếu".into()))?;
                    g.session
                        .trace_prefill_gpu(&x_in, start_pos, tail.len(), d, vocab, &label)?
                };
                self.scratch.logits.copy_from_slice(&trace.logits);
                self.pos = start_pos + tail.len();
                self.total_tokens_processed += tail.len();
                return Ok(trace);
            }
        }

        if tokens.len() < PREFILL_BATCH_MIN_TOKENS || self.prefill_batch <= 1 {
            if tokens.len() > 1 {
                for &t in &tokens[..tokens.len() - 1] {
                    self.step(t)?;
                }
            }
            return self.trace_step(tokens[tokens.len() - 1]);
        }

        // Xử lý các chunk đầu bằng prefill bình thường, chỉ trace chunk cuối cùng.
        let mut offset = 0usize;
        while tokens.len() - offset > self.prefill_batch {
            let end = offset + self.prefill_batch;
            self.prefill(&tokens[offset..end])?;
            offset = end;
        }
        let tail = &tokens[offset..];
        if tail.len() < PREFILL_BATCH_MIN_TOKENS {
            if tail.len() > 1 {
                for &t in &tail[..tail.len() - 1] {
                    self.step(t)?;
                }
            }
            return self.trace_step(tail[tail.len() - 1]);
        }

        self.ensure_slot()?;
        let chunk_len = tail.len();
        let avail = self.kv.capacity() - self.pos;
        if chunk_len > avail {
            return Err(AppError::ContextOverflow {
                pos: self.pos + chunk_len,
                ctx: self.kv.capacity(),
            });
        }
        let start_pos = self.pos;
        let bs = ensure_batch_scratch(&mut self.batch_scratch, cfg, self.prefill_batch)?;
        let half_rope = cfg.rope_dim / 2;
        for (t_idx, &tok) in tail.iter().enumerate() {
            w.token_embd
                .row_into(tok as usize, &mut bs.x[t_idx * d..(t_idx + 1) * d])?;
            fill_rope_tables(
                start_pos + t_idx,
                cfg.rope_dim,
                cfg.rope_theta,
                &mut bs.rope_cos[t_idx * half_rope..(t_idx + 1) * half_rope],
                &mut bs.rope_sin[t_idx * half_rope..(t_idx + 1) * half_rope],
            );
        }
        let embed = bs.x[(chunk_len - 1) * d..chunk_len * d].to_vec();

        let repacked = if self.no_repack {
            None
        } else {
            self.model.repacked.as_ref()
        };
        let exec = ExecContext {
            kernels: &self.kernels,
            pool: &self.pool,
            rope_layout: self.rope_layout,
            kvbits: self.kvbits.as_deref(),
        };
        let mut layers = Vec::with_capacity(w.layers.len());
        let mut post_attn = vec![0.0f32; d];
        for (layer, lw) in w.layers.iter().enumerate() {
            let rl = repacked.map(|r| &r.layers[layer]);
            forward_layer_batch_traced(
                cfg,
                lw,
                rl,
                &mut self.kv,
                layer,
                start_pos,
                chunk_len,
                bs,
                &exec,
                Some(&mut post_attn),
            )?;
            layers.push(crate::parity::LayerTrace {
                layer,
                post_attn: post_attn.clone(),
                post_ffn: bs.x[(chunk_len - 1) * d..chunk_len * d].to_vec(),
            });
        }

        self.scratch
            .x
            .copy_from_slice(&bs.x[(chunk_len - 1) * d..chunk_len * d]);
        self.compute_logits_from_x()?;
        self.pos = start_pos + chunk_len;
        self.total_tokens_processed += chunk_len;
        Ok(crate::parity::ForwardTrace {
            embed,
            layers,
            logits: self.scratch.logits.clone(),
            backend_label: label,
        })
    }

    /// Nạp nhiều token liên tiếp; chỉ tính `lm_head` cho token cuối cùng.
    ///
    /// Khi `tokens.len() >= 5` và `prefill_batch > 1`, dùng GEMM tiling theo batch + Flash-Attention.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<&mut [f32]> {
        if tokens.is_empty() {
            return Err(AppError::InvalidInput("prefill cần ít nhất 1 token".into()));
        }
        let cfg = &self.model.cfg;
        let w = &self.model.w;
        for &t in tokens {
            if t as usize >= cfg.vocab {
                return Err(AppError::Tokenizer(format!(
                    "token id {t} vượt bảng từ (V={})",
                    cfg.vocab
                )));
            }
        }

        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if let Some(ref gpu) = self.gpu {
            let use_gpu = match gpu.offload {
                GpuOffload::All => true,
                GpuOffload::Prefill | GpuOffload::Layers(_) => {
                    tokens.len() >= gpu.min_prompt || self.device_mode == DeviceMode::Gpu
                }
            };
            if use_gpu {
                return self.prefill_gpu(tokens);
            }
        }

        if tokens.len() < PREFILL_BATCH_MIN_TOKENS || self.prefill_batch <= 1 {
            for &t in tokens {
                self.step(t)?;
            }
            return Ok(&mut self.scratch.logits);
        }

        let mut offset = 0usize;
        while offset < tokens.len() {
            self.ensure_slot()?;
            let avail = self.slot_capacity() - self.pos;
            let rem = tokens.len() - offset;
            let chunk_len = rem.min(avail).min(self.prefill_batch);

            if chunk_len < PREFILL_BATCH_MIN_TOKENS {
                for &t in &tokens[offset..offset + chunk_len] {
                    self.step(t)?;
                }
                offset += chunk_len;
                continue;
            }

            let start_pos = self.pos;
            let d = cfg.d_model;
            let cap_b = self.prefill_batch;
            let bs = ensure_batch_scratch(&mut self.batch_scratch, cfg, cap_b)?;
            let half_rope = cfg.rope_dim / 2;
            for (t_idx, &tok) in tokens[offset..offset + chunk_len].iter().enumerate() {
                w.token_embd
                    .row_into(tok as usize, &mut bs.x[t_idx * d..(t_idx + 1) * d])?;
                fill_rope_tables(
                    start_pos + t_idx,
                    cfg.rope_dim,
                    cfg.rope_theta,
                    &mut bs.rope_cos[t_idx * half_rope..(t_idx + 1) * half_rope],
                    &mut bs.rope_sin[t_idx * half_rope..(t_idx + 1) * half_rope],
                );
            }

            let repacked = if self.no_repack {
                None
            } else {
                self.model.repacked.as_ref()
            };
            let exec = ExecContext {
                kernels: &self.kernels,
                pool: &self.pool,
                rope_layout: self.rope_layout,
                kvbits: self.kvbits.as_deref(),
            };
            for (layer, lw) in w.layers.iter().enumerate() {
                let rl = repacked.map(|r| &r.layers[layer]);
                if let Some(ref cp) = self.cpu_paged {
                    forward_layer_batch_paged(
                        cfg,
                        lw,
                        rl,
                        &cp.pool,
                        &cp.block_table,
                        layer,
                        start_pos,
                        chunk_len,
                        bs,
                        &exec,
                    )?;
                } else {
                    forward_layer_batch(
                        cfg,
                        lw,
                        rl,
                        &mut self.kv,
                        layer,
                        start_pos,
                        chunk_len,
                        bs,
                        &exec,
                    )?;
                }
            }

            offset += chunk_len;
            self.pos = start_pos + chunk_len;
            self.total_tokens_processed += chunk_len;

            if offset == tokens.len() {
                let last_x = &bs.x[(chunk_len - 1) * d..chunk_len * d];
                self.scratch.x.copy_from_slice(last_x);
                self.compute_logits_from_x()?;
            }
        }

        Ok(&mut self.scratch.logits)
    }

    /// Cắt lùi vị trí session và KV cache về `new_len` (0 copy, 0 cấp phát; phục vụ Speculative & Prefix Cache).
    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        if new_len > self.pos {
            return Err(AppError::KvPosMismatch {
                expected: self.pos,
                got: new_len,
            });
        }
        if !self.is_full_gpu() && !self.is_paged_kv() {
            self.kv.truncate(new_len)?;
        }
        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if let Some(ref mut gpu) = self.gpu {
            gpu.session.truncate_kv(new_len)?;
        }
        self.pos = new_len;
        self.gpu_synced_pos = self.gpu_synced_pos.min(new_len);
        Ok(())
    }

    pub(crate) fn ensure_slot_pub(&mut self) -> Result<()> {
        self.ensure_slot()
    }

    pub(crate) fn kv_mut(&mut self) -> &mut KvCache {
        &mut self.kv
    }

    /// Nạp nhiều token liên tiếp và trả về logits tại **mọi** vị trí (dùng cho golden test).
    pub fn forward_all(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        if tokens.is_empty() {
            return Err(AppError::InvalidInput(
                "forward_all cần ít nhất 1 token".into(),
            ));
        }
        let mut all = Vec::with_capacity(tokens.len());
        for &t in tokens {
            let logits = self.step(t)?;
            all.push(logits.to_vec());
        }
        Ok(all)
    }

    /// Kiểm chứng theo lô nhiều token cùng lúc (`Speculative verify`): đọc trọng số mỗi ma trận 1 lần cho cả batch.
    pub fn forward_all_batched(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        if tokens.is_empty() {
            return Err(AppError::InvalidInput(
                "forward_all_batched cần ít nhất 1 token".into(),
            ));
        }
        let cfg = &self.model.cfg;
        let w = &self.model.w;
        for &t in tokens {
            if t as usize >= cfg.vocab {
                return Err(AppError::Tokenizer(format!(
                    "token id {t} vượt bảng từ (V={})",
                    cfg.vocab
                )));
            }
        }
        if tokens.len() == 1 {
            return self.forward_all(tokens);
        }
        if self.is_full_gpu() {
            #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
            {
                let verify_cap = self
                    .gpu
                    .as_ref()
                    .filter(|g| g.session.supports_gpu_batched_verify())
                    .map(|g| g.session.max_verify_batch());
                if let Some(v_cap) = verify_cap {
                    let d = cfg.d_model;
                    let vocab = cfg.vocab;
                    let mut all = Vec::with_capacity(tokens.len());
                    let mut offset = 0usize;
                    while offset < tokens.len() {
                        self.ensure_slot_full_gpu()?;
                        let avail = self.kv.capacity() - self.pos;
                        let rem = tokens.len() - offset;
                        let chunk_len = rem.min(avail).min(v_cap);
                        if chunk_len == 1 {
                            let logits = self.step(tokens[offset])?;
                            all.push(logits.to_vec());
                            offset += 1;
                            continue;
                        }
                        let start_pos = self.pos;
                        let chunk_toks = &tokens[offset..offset + chunk_len];
                        let use_gpu_embed = self
                            .gpu
                            .as_ref()
                            .is_some_and(|g| g.session.supports_gpu_embed());
                        let bs = ensure_batch_scratch(&mut self.batch_scratch, cfg, chunk_len)?;
                        bs.ensure_vocab_buffers(chunk_len, vocab);
                        if use_gpu_embed {
                            let g = self
                                .gpu
                                .as_mut()
                                .ok_or_else(|| AppError::Gpu("GPU runtime bị thiếu".into()))?;
                            g.session.verify_tokens_batch(
                                chunk_toks,
                                start_pos,
                                &mut bs.vocab_logits[..chunk_len * vocab],
                            )?;
                        } else {
                            for (t_idx, &tok) in chunk_toks.iter().enumerate() {
                                w.token_embd.row_into(
                                    tok as usize,
                                    &mut bs.x[t_idx * d..(t_idx + 1) * d],
                                )?;
                            }
                            let g = self
                                .gpu
                                .as_mut()
                                .ok_or_else(|| AppError::Gpu("GPU runtime bị thiếu".into()))?;
                            g.session.verify_embd_batch(
                                &bs.x[..chunk_len * d],
                                start_pos,
                                chunk_len,
                                &mut bs.vocab_logits[..chunk_len * vocab],
                            )?;
                        }
                        for t_idx in 0..chunk_len {
                            all.push(bs.vocab_logits[t_idx * vocab..(t_idx + 1) * vocab].to_vec());
                        }
                        self.scratch.logits.copy_from_slice(
                            &bs.vocab_logits[(chunk_len - 1) * vocab..chunk_len * vocab],
                        );
                        offset += chunk_len;
                        self.pos = start_pos + chunk_len;
                        self.total_tokens_processed += chunk_len;
                    }
                    return Ok(all);
                }
            }
            return self.forward_all(tokens);
        }
        if self.prefill_batch <= 1 {
            return self.forward_all(tokens);
        }

        let mut all = Vec::with_capacity(tokens.len());
        let d = cfg.d_model;
        let vocab = cfg.vocab;
        let half_rope = cfg.rope_dim / 2;
        let cap_b = self.prefill_batch;
        let mut offset = 0usize;

        while offset < tokens.len() {
            self.ensure_slot()?;
            let avail = self.kv.capacity() - self.pos;
            let rem = tokens.len() - offset;
            let chunk_len = rem.min(avail).min(cap_b);
            if chunk_len == 1 {
                let logits = self.step(tokens[offset])?;
                all.push(logits.to_vec());
                offset += 1;
                continue;
            }

            let start_pos = self.pos;
            let bs = ensure_batch_scratch(&mut self.batch_scratch, cfg, cap_b)?;
            for (t_idx, &tok) in tokens[offset..offset + chunk_len].iter().enumerate() {
                w.token_embd
                    .row_into(tok as usize, &mut bs.x[t_idx * d..(t_idx + 1) * d])?;
                fill_rope_tables(
                    start_pos + t_idx,
                    cfg.rope_dim,
                    cfg.rope_theta,
                    &mut bs.rope_cos[t_idx * half_rope..(t_idx + 1) * half_rope],
                    &mut bs.rope_sin[t_idx * half_rope..(t_idx + 1) * half_rope],
                );
            }

            let repacked = if self.no_repack {
                None
            } else {
                self.model.repacked.as_ref()
            };
            let exec = ExecContext {
                kernels: &self.kernels,
                pool: &self.pool,
                rope_layout: self.rope_layout,
                kvbits: self.kvbits.as_deref(),
            };
            for (layer, lw) in w.layers.iter().enumerate() {
                let rl = repacked.map(|r| &r.layers[layer]);
                if let Some(ref cp) = self.cpu_paged {
                    forward_layer_batch_paged(
                        cfg,
                        lw,
                        rl,
                        &cp.pool,
                        &cp.block_table,
                        layer,
                        start_pos,
                        chunk_len,
                        bs,
                        &exec,
                    )?;
                } else {
                    forward_layer_batch(
                        cfg,
                        lw,
                        rl,
                        &mut self.kv,
                        layer,
                        start_pos,
                        chunk_len,
                        bs,
                        &exec,
                    )?;
                }
            }

            for t_idx in 0..chunk_len {
                rmsnorm(
                    &bs.x[t_idx * d..(t_idx + 1) * d],
                    &w.output_norm,
                    cfg.rms_eps,
                    &mut bs.proj[t_idx * d..(t_idx + 1) * d],
                );
            }

            bs.ensure_vocab_buffers(chunk_len, vocab);
            {
                let mut ms = crate::ops::MatmulScratch {
                    q8: &mut bs.x_q8,
                    q8k: &mut bs.x_q8k,
                    panel_i32: &mut bs.x_panel_i32,
                    panel_d: &mut bs.x_panel_d,
                    panel_bsum: &mut bs.x_panel_bsum,
                    tmp0: &mut bs.vocab_tmp,
                    tmp1: &mut bs.mm_tmp1,
                    tmp2: &mut bs.mm_tmp2,
                };
                if let Some(ro) = repacked.and_then(|r| r.output.as_ref()) {
                    matmul_repacked_with(
                        ro,
                        chunk_len,
                        d,
                        &bs.proj[..chunk_len * d],
                        &mut ms,
                        &mut bs.vocab_logits[..chunk_len * vocab],
                        &self.kernels,
                        &self.pool,
                    )?;
                } else {
                    crate::ops::matmul_with(
                        &w.output,
                        chunk_len,
                        d,
                        &bs.proj[..chunk_len * d],
                        &mut ms,
                        &mut bs.vocab_logits[..chunk_len * vocab],
                        &self.kernels,
                        &self.pool,
                    )?;
                }
            }

            for t_idx in 0..chunk_len {
                all.push(bs.vocab_logits[t_idx * vocab..(t_idx + 1) * vocab].to_vec());
            }
            self.scratch
                .x
                .copy_from_slice(&bs.x[(chunk_len - 1) * d..chunk_len * d]);
            self.scratch
                .logits
                .copy_from_slice(&bs.vocab_logits[(chunk_len - 1) * vocab..chunk_len * vocab]);

            offset += chunk_len;
            self.pos = start_pos + chunk_len;
            self.total_tokens_processed += chunk_len;
        }
        Ok(all)
    }

    fn validate_feature_tap(&self, tokens: &[u32], tap_layers: [usize; 3]) -> Result<()> {
        if tokens.is_empty() {
            return Err(AppError::InvalidInput(
                "feature tap cần ít nhất 1 token".into(),
            ));
        }
        let cfg = &self.model.cfg;
        for &t in tokens {
            if t as usize >= cfg.vocab {
                return Err(AppError::Tokenizer(format!(
                    "token id {t} vượt bảng từ (V={})",
                    cfg.vocab
                )));
            }
        }
        for &l in &tap_layers {
            if l >= cfg.n_layers {
                return Err(AppError::InvalidInput(format!(
                    "tap_layer {l} vượt quá số tầng của model ({})",
                    cfg.n_layers
                )));
            }
        }
        Ok(())
    }

    /// Prefill `tokens` và thu thêm 3 hidden states `post_ffn` tại `tap_layers` cho mỗi token (EAGLE-3).
    pub fn prefill_with_features(
        &mut self,
        tokens: &[u32],
        tap_layers: [usize; 3],
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        self.validate_feature_tap(tokens, tap_layers)?;
        let d = self.model.cfg.d_model;
        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        let vocab = self.model.cfg.vocab;
        let mut feats = Vec::with_capacity(tokens.len());

        if self.is_full_gpu() {
            #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
            {
                let tap_cap = self
                    .gpu
                    .as_ref()
                    .filter(|g| g.session.supports_gpu_feature_tap())
                    .map(|g| g.session.max_verify_batch());
                if let Some(cap) = tap_cap {
                    let mut offset = 0usize;
                    let mut flat_feats = vec![0.0f32; cap * 3 * d];
                    let mut emb_buf = vec![0.0f32; cap * d];
                    let mut last_logits = vec![0.0f32; vocab];
                    while offset < tokens.len() {
                        self.ensure_slot_full_gpu()?;
                        let avail = self.kv.capacity() - self.pos;
                        let chunk_len = (tokens.len() - offset).min(avail).min(cap);
                        let is_last = offset + chunk_len == tokens.len();
                        let start_pos = self.pos;
                        let chunk_toks = &tokens[offset..offset + chunk_len];
                        let use_gpu_embed = self
                            .gpu
                            .as_ref()
                            .is_some_and(|g| g.session.supports_gpu_embed());
                        if !use_gpu_embed {
                            for (t_idx, &tok) in chunk_toks.iter().enumerate() {
                                self.model.w.token_embd.row_into(
                                    tok as usize,
                                    &mut emb_buf[t_idx * d..(t_idx + 1) * d],
                                )?;
                            }
                        }
                        let g = self
                            .gpu
                            .as_mut()
                            .ok_or_else(|| AppError::Gpu("GPU runtime bị thiếu".into()))?;
                        if use_gpu_embed {
                            g.session.prefill_tokens_with_features(
                                chunk_toks,
                                start_pos,
                                tap_layers,
                                &mut last_logits,
                                &mut flat_feats[..chunk_len * 3 * d],
                            )?;
                        } else {
                            g.session.prefill_embd_with_features(
                                &emb_buf[..chunk_len * d],
                                start_pos,
                                chunk_len,
                                tap_layers,
                                &mut last_logits,
                                &mut flat_feats[..chunk_len * 3 * d],
                            )?;
                        }
                        for t_idx in 0..chunk_len {
                            let off = t_idx * 3 * d;
                            feats.push(flat_feats[off..off + 3 * d].to_vec());
                        }
                        if is_last {
                            self.scratch.logits.copy_from_slice(&last_logits);
                        }
                        offset += chunk_len;
                        self.pos = start_pos + chunk_len;
                        self.total_tokens_processed += chunk_len;
                    }
                    return Ok((last_logits, feats));
                }
            }
        }

        // Đường CPU (và fallback khi GPU chưa hỗ trợ feature tap): chạy theo batch/step và sao chép `x` sau mỗi tầng trong `tap_layers`.
        let cfg = &self.model.cfg;
        let w = &self.model.w;
        let half_rope = cfg.rope_dim / 2;
        let cap_b = self.prefill_batch.max(1);
        let mut offset = 0usize;
        let mut flat_chunk_feats = vec![0.0f32; cap_b * 3 * d];

        while offset < tokens.len() {
            self.ensure_slot()?;
            let avail = self.kv.capacity() - self.pos;
            let chunk_len = (tokens.len() - offset).min(avail).min(cap_b);
            let start_pos = self.pos;
            let is_last = offset + chunk_len == tokens.len();

            if chunk_len == 1 || self.prefill_batch <= 1 {
                let mut tok_feat = vec![0.0f32; 3 * d];
                self.step_with_features(tokens[offset], tap_layers, &mut tok_feat)?;
                feats.push(tok_feat);
                offset += 1;
                continue;
            }

            let bs = ensure_batch_scratch(&mut self.batch_scratch, cfg, cap_b)?;
            for (t_idx, &tok) in tokens[offset..offset + chunk_len].iter().enumerate() {
                w.token_embd
                    .row_into(tok as usize, &mut bs.x[t_idx * d..(t_idx + 1) * d])?;
                fill_rope_tables(
                    start_pos + t_idx,
                    cfg.rope_dim,
                    cfg.rope_theta,
                    &mut bs.rope_cos[t_idx * half_rope..(t_idx + 1) * half_rope],
                    &mut bs.rope_sin[t_idx * half_rope..(t_idx + 1) * half_rope],
                );
            }
            let repacked = if self.no_repack {
                None
            } else {
                self.model.repacked.as_ref()
            };
            let exec = ExecContext {
                kernels: &self.kernels,
                pool: &self.pool,
                rope_layout: self.rope_layout,
                kvbits: self.kvbits.as_deref(),
            };
            for (layer, lw) in w.layers.iter().enumerate() {
                let rl = repacked.map(|r| &r.layers[layer]);
                forward_layer_batch(
                    cfg,
                    lw,
                    rl,
                    &mut self.kv,
                    layer,
                    start_pos,
                    chunk_len,
                    bs,
                    &exec,
                )?;
                for (s, &tl) in tap_layers.iter().enumerate() {
                    if tl == layer {
                        for t_idx in 0..chunk_len {
                            let src = &bs.x[t_idx * d..(t_idx + 1) * d];
                            let dst_off = t_idx * 3 * d + s * d;
                            flat_chunk_feats[dst_off..dst_off + d].copy_from_slice(src);
                        }
                    }
                }
            }
            for t_idx in 0..chunk_len {
                let off = t_idx * 3 * d;
                feats.push(flat_chunk_feats[off..off + 3 * d].to_vec());
            }
            if is_last {
                self.scratch
                    .x
                    .copy_from_slice(&bs.x[(chunk_len - 1) * d..chunk_len * d]);
                self.compute_logits_from_x()?;
            }
            offset += chunk_len;
            self.pos = start_pos + chunk_len;
            self.total_tokens_processed += chunk_len;
        }
        Ok((self.scratch.logits.clone(), feats))
    }

    fn step_with_features(
        &mut self,
        token: u32,
        tap_layers: [usize; 3],
        out_feat_3d: &mut [f32],
    ) -> Result<()> {
        let cfg = &self.model.cfg;
        let w = &self.model.w;
        let d = cfg.d_model;
        self.ensure_slot()?;
        let pos = self.pos;
        w.token_embd.row_into(token as usize, &mut self.scratch.x)?;
        fill_rope_tables(
            pos,
            cfg.rope_dim,
            cfg.rope_theta,
            &mut self.scratch.rope_cos,
            &mut self.scratch.rope_sin,
        );
        let repacked = if self.no_repack {
            None
        } else {
            self.model.repacked.as_ref()
        };
        let exec = ExecContext {
            kernels: &self.kernels,
            pool: &self.pool,
            rope_layout: self.rope_layout,
            kvbits: self.kvbits.as_deref(),
        };
        for (layer, lw) in w.layers.iter().enumerate() {
            let rl = repacked.map(|r| &r.layers[layer]);
            forward_layer(
                cfg,
                lw,
                rl,
                &mut self.kv,
                layer,
                pos,
                &mut self.scratch,
                &exec,
            )?;
            for (s, &tl) in tap_layers.iter().enumerate() {
                if tl == layer {
                    out_feat_3d[s * d..(s + 1) * d].copy_from_slice(&self.scratch.x);
                }
            }
        }
        self.compute_logits_from_x()?;
        self.pos += 1;
        self.total_tokens_processed += 1;
        Ok(())
    }

    /// Kiểm chứng theo lô nhiều token cùng lúc kèm trích 3 tầng hidden states (`EAGLE-3 verify`).
    #[allow(clippy::type_complexity)]
    pub fn forward_all_batched_with_features(
        &mut self,
        tokens: &[u32],
        tap_layers: [usize; 3],
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        self.validate_feature_tap(tokens, tap_layers)?;
        let cfg = &self.model.cfg;
        let w = &self.model.w;
        let d = cfg.d_model;
        let vocab = cfg.vocab;
        let mut all_logits = Vec::with_capacity(tokens.len());
        let mut all_feats = Vec::with_capacity(tokens.len());

        if self.is_full_gpu() {
            #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
            {
                let tap_cap = self
                    .gpu
                    .as_ref()
                    .filter(|g| g.session.supports_gpu_feature_tap())
                    .map(|g| g.session.max_verify_batch());
                if let Some(cap) = tap_cap {
                    let mut offset = 0usize;
                    let mut flat_feats = vec![0.0f32; cap * 3 * d];
                    while offset < tokens.len() {
                        self.ensure_slot_full_gpu()?;
                        let avail = self.kv.capacity() - self.pos;
                        let chunk_len = (tokens.len() - offset).min(avail).min(cap);
                        let start_pos = self.pos;
                        let chunk_toks = &tokens[offset..offset + chunk_len];
                        let use_gpu_embed = self
                            .gpu
                            .as_ref()
                            .is_some_and(|g| g.session.supports_gpu_embed());
                        let bs = ensure_batch_scratch(&mut self.batch_scratch, cfg, chunk_len)?;
                        bs.ensure_vocab_buffers(chunk_len, vocab);
                        if !use_gpu_embed {
                            for (t_idx, &tok) in chunk_toks.iter().enumerate() {
                                w.token_embd.row_into(
                                    tok as usize,
                                    &mut bs.x[t_idx * d..(t_idx + 1) * d],
                                )?;
                            }
                        }
                        let g = self
                            .gpu
                            .as_mut()
                            .ok_or_else(|| AppError::Gpu("GPU runtime bị thiếu".into()))?;
                        if use_gpu_embed {
                            g.session.verify_tokens_batch_with_features(
                                chunk_toks,
                                start_pos,
                                tap_layers,
                                &mut bs.vocab_logits[..chunk_len * vocab],
                                &mut flat_feats[..chunk_len * 3 * d],
                            )?;
                        } else {
                            g.session.verify_embd_batch_with_features(
                                &bs.x[..chunk_len * d],
                                start_pos,
                                chunk_len,
                                tap_layers,
                                &mut bs.vocab_logits[..chunk_len * vocab],
                                &mut flat_feats[..chunk_len * 3 * d],
                            )?;
                        }
                        for t_idx in 0..chunk_len {
                            all_logits
                                .push(bs.vocab_logits[t_idx * vocab..(t_idx + 1) * vocab].to_vec());
                            let off = t_idx * 3 * d;
                            all_feats.push(flat_feats[off..off + 3 * d].to_vec());
                        }
                        self.scratch.logits.copy_from_slice(
                            &bs.vocab_logits[(chunk_len - 1) * vocab..chunk_len * vocab],
                        );
                        offset += chunk_len;
                        self.pos = start_pos + chunk_len;
                        self.total_tokens_processed += chunk_len;
                    }
                    return Ok((all_logits, all_feats));
                }
            }
        }

        // Đường CPU (batched khi prefill_batch > 1, step khi prefill_batch == 1).
        let half_rope = cfg.rope_dim / 2;
        let cap_b = self.prefill_batch.max(1);
        let mut offset = 0usize;
        let mut flat_chunk_feats = vec![0.0f32; cap_b * 3 * d];

        while offset < tokens.len() {
            self.ensure_slot()?;
            let avail = self.kv.capacity() - self.pos;
            let chunk_len = (tokens.len() - offset).min(avail).min(cap_b);
            if chunk_len == 1 || self.prefill_batch <= 1 {
                let mut tok_feat = vec![0.0f32; 3 * d];
                self.step_with_features(tokens[offset], tap_layers, &mut tok_feat)?;
                all_logits.push(self.scratch.logits.clone());
                all_feats.push(tok_feat);
                offset += 1;
                continue;
            }
            let start_pos = self.pos;
            let bs = ensure_batch_scratch(&mut self.batch_scratch, cfg, cap_b)?;
            for (t_idx, &tok) in tokens[offset..offset + chunk_len].iter().enumerate() {
                w.token_embd
                    .row_into(tok as usize, &mut bs.x[t_idx * d..(t_idx + 1) * d])?;
                fill_rope_tables(
                    start_pos + t_idx,
                    cfg.rope_dim,
                    cfg.rope_theta,
                    &mut bs.rope_cos[t_idx * half_rope..(t_idx + 1) * half_rope],
                    &mut bs.rope_sin[t_idx * half_rope..(t_idx + 1) * half_rope],
                );
            }
            let repacked = if self.no_repack {
                None
            } else {
                self.model.repacked.as_ref()
            };
            let exec = ExecContext {
                kernels: &self.kernels,
                pool: &self.pool,
                rope_layout: self.rope_layout,
                kvbits: self.kvbits.as_deref(),
            };
            for (layer, lw) in w.layers.iter().enumerate() {
                let rl = repacked.map(|r| &r.layers[layer]);
                forward_layer_batch(
                    cfg,
                    lw,
                    rl,
                    &mut self.kv,
                    layer,
                    start_pos,
                    chunk_len,
                    bs,
                    &exec,
                )?;
                for (s, &tl) in tap_layers.iter().enumerate() {
                    if tl == layer {
                        for t_idx in 0..chunk_len {
                            let src = &bs.x[t_idx * d..(t_idx + 1) * d];
                            let dst_off = t_idx * 3 * d + s * d;
                            flat_chunk_feats[dst_off..dst_off + d].copy_from_slice(src);
                        }
                    }
                }
            }
            for t_idx in 0..chunk_len {
                rmsnorm(
                    &bs.x[t_idx * d..(t_idx + 1) * d],
                    &w.output_norm,
                    cfg.rms_eps,
                    &mut bs.proj[t_idx * d..(t_idx + 1) * d],
                );
            }
            bs.ensure_vocab_buffers(chunk_len, vocab);
            {
                let mut ms = crate::ops::MatmulScratch {
                    q8: &mut bs.x_q8,
                    q8k: &mut bs.x_q8k,
                    panel_i32: &mut bs.x_panel_i32,
                    panel_d: &mut bs.x_panel_d,
                    panel_bsum: &mut bs.x_panel_bsum,
                    tmp0: &mut bs.vocab_tmp,
                    tmp1: &mut bs.mm_tmp1,
                    tmp2: &mut bs.mm_tmp2,
                };
                if let Some(ro) = repacked.and_then(|r| r.output.as_ref()) {
                    matmul_repacked_with(
                        ro,
                        chunk_len,
                        d,
                        &bs.proj[..chunk_len * d],
                        &mut ms,
                        &mut bs.vocab_logits[..chunk_len * vocab],
                        &self.kernels,
                        &self.pool,
                    )?;
                } else {
                    crate::ops::matmul_with(
                        &w.output,
                        chunk_len,
                        d,
                        &bs.proj[..chunk_len * d],
                        &mut ms,
                        &mut bs.vocab_logits[..chunk_len * vocab],
                        &self.kernels,
                        &self.pool,
                    )?;
                }
            }
            for t_idx in 0..chunk_len {
                all_logits.push(bs.vocab_logits[t_idx * vocab..(t_idx + 1) * vocab].to_vec());
                let off = t_idx * 3 * d;
                all_feats.push(flat_chunk_feats[off..off + 3 * d].to_vec());
            }
            self.scratch
                .x
                .copy_from_slice(&bs.x[(chunk_len - 1) * d..chunk_len * d]);
            self.scratch
                .logits
                .copy_from_slice(&bs.vocab_logits[(chunk_len - 1) * vocab..chunk_len * vocab]);
            offset += chunk_len;
            self.pos = start_pos + chunk_len;
            self.total_tokens_processed += chunk_len;
        }
        Ok((all_logits, all_feats))
    }

    /// Kiểm tra backend hiện tại có hỗ trợ EAGLE-3 1-layer draft trực tiếp trên GPU hay không.
    pub fn supports_gpu_eagle_draft(&self) -> bool {
        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if self.is_full_gpu() {
            return self
                .gpu
                .as_ref()
                .is_some_and(|g| g.session.supports_gpu_eagle_draft());
        }
        false
    }

    /// Kiểm tra backend hiện tại có hỗ trợ GPU Verify Batch Argmax hay không.
    pub fn supports_gpu_batch_argmax(&self) -> bool {
        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if self.is_full_gpu() {
            return self
                .gpu
                .as_ref()
                .is_some_and(|g| g.session.supports_gpu_batch_argmax());
        }
        false
    }

    pub fn init_gpu_eagle_draft(
        &mut self,
        weights: &crate::eagle3::Eagle3Weights,
        max_ctx: usize,
        quant: crate::eagle3::EagleGpuQuant,
    ) -> Result<()> {
        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if let Some(ref mut g) = self.gpu {
            return g.session.init_eagle_draft(weights, max_ctx, quant);
        }
        let _ = (weights, max_ctx, quant);
        Err(AppError::Gpu("GPU EAGLE-3 draft không khả dụng".into()))
    }

    pub fn gpu_eagle_draft_pos(&self) -> usize {
        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if let Some(ref g) = self.gpu {
            return g.session.eagle_draft_pos();
        }
        0
    }

    pub fn gpu_eagle_draft_reset(&mut self) {
        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if let Some(ref mut g) = self.gpu {
            g.session.eagle_draft_reset();
        }
    }

    pub fn gpu_eagle_draft_truncate(&mut self, new_len: usize) -> Result<()> {
        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if let Some(ref mut g) = self.gpu {
            return g.session.eagle_draft_truncate(new_len);
        }
        let _ = new_len;
        Err(AppError::Gpu("GPU EAGLE-3 draft không khả dụng".into()))
    }

    pub fn gpu_eagle_draft_step(
        &mut self,
        feat: crate::eagle3::EagleGpuFeatSource<'_>,
        tok: u32,
        out: crate::eagle3::EagleGpuStepOut<'_>,
    ) -> Result<()> {
        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if let Some(ref mut g) = self.gpu {
            let need_emb = g.session.eagle_draft_needs_cpu_embed();
            if need_emb {
                let d = self.model.cfg.d_model;
                let mut emb = vec![0.0f32; d];
                self.model.w.token_embd.row_into(tok as usize, &mut emb)?;
                return g.session.eagle_draft_step_token(feat, tok, Some(&emb), out);
            }
            return g.session.eagle_draft_step_token(feat, tok, None, out);
        }
        let _ = (feat, tok, out);
        Err(AppError::Gpu("GPU EAGLE-3 draft không khả dụng".into()))
    }

    /// Kiểm chứng theo lô trên GPU kèm rút gọn argmax trực tiếp trên GPU (chỉ đọc về `B * 8` byte).
    #[allow(clippy::type_complexity)]
    pub fn forward_all_batched_argmax_with_features(
        &mut self,
        tokens: &[u32],
        tap_layers: [usize; 3],
        read_feats_to_cpu: bool,
    ) -> Result<(Vec<u32>, Option<Vec<Vec<f32>>>)> {
        self.validate_feature_tap(tokens, tap_layers)?;
        let cfg = &self.model.cfg;
        let w = &self.model.w;
        let d = cfg.d_model;
        let mut all_argmax: Vec<u32> = Vec::with_capacity(tokens.len());
        let mut all_feats: Option<Vec<Vec<f32>>> =
            read_feats_to_cpu.then(|| Vec::with_capacity(tokens.len()));

        #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
        if self.is_full_gpu() {
            let cap = self
                .gpu
                .as_ref()
                .filter(|g| g.session.supports_gpu_batch_argmax())
                .map(|g| g.session.max_verify_batch());
            if let Some(cap) = cap {
                let mut offset = 0usize;
                let mut flat_feats = if read_feats_to_cpu {
                    vec![0.0f32; cap * 3 * d]
                } else {
                    Vec::new()
                };
                let mut arg_chunk = vec![0u32; cap];
                while offset < tokens.len() {
                    self.ensure_slot_full_gpu()?;
                    let avail = self.kv.capacity() - self.pos;
                    let chunk_len = (tokens.len() - offset).min(avail).min(cap);
                    let start_pos = self.pos;
                    let chunk_toks = &tokens[offset..offset + chunk_len];
                    let use_gpu_embed = self
                        .gpu
                        .as_ref()
                        .is_some_and(|g| g.session.supports_gpu_embed());
                    let emb_buf = if !use_gpu_embed {
                        let mut b = vec![0.0f32; chunk_len * d];
                        for (t_idx, &tok) in chunk_toks.iter().enumerate() {
                            w.token_embd
                                .row_into(tok as usize, &mut b[t_idx * d..(t_idx + 1) * d])?;
                        }
                        b
                    } else {
                        Vec::new()
                    };
                    let g = self
                        .gpu
                        .as_mut()
                        .ok_or_else(|| AppError::Gpu("GPU runtime bị thiếu".into()))?;
                    let feat_opt = if read_feats_to_cpu {
                        Some(&mut flat_feats[..chunk_len * 3 * d])
                    } else {
                        None
                    };
                    if use_gpu_embed {
                        g.session.verify_tokens_batch_argmax_with_features(
                            chunk_toks,
                            start_pos,
                            tap_layers,
                            &mut arg_chunk[..chunk_len],
                            feat_opt,
                        )?;
                    } else {
                        g.session.verify_embd_batch_argmax_with_features(
                            &emb_buf,
                            start_pos,
                            chunk_len,
                            tap_layers,
                            &mut arg_chunk[..chunk_len],
                            feat_opt,
                        )?;
                    }
                    all_argmax.extend_from_slice(&arg_chunk[..chunk_len]);
                    if let Some(ref mut af) = all_feats {
                        for t_idx in 0..chunk_len {
                            let off = t_idx * 3 * d;
                            af.push(flat_feats[off..off + 3 * d].to_vec());
                        }
                    }
                    offset += chunk_len;
                    self.pos = start_pos + chunk_len;
                    self.total_tokens_processed += chunk_len;
                }
                return Ok((all_argmax, all_feats));
            }
        }

        let _ = (w, d, &mut all_argmax, &mut all_feats);
        Err(AppError::Gpu(
            "GPU batch argmax không khả dụng cho cấu hình hiện tại".into(),
        ))
    }

    #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
    fn prefill_gpu(&mut self, tokens: &[u32]) -> Result<&mut [f32]> {
        let cfg = &self.model.cfg;
        let w = &self.model.w;
        let d = cfg.d_model;
        let (offload, chunk_cap, n_gpu_layers) = {
            let g = self
                .gpu
                .as_ref()
                .ok_or_else(|| AppError::Gpu("GPU runtime bị thiếu".into()))?;
            (g.offload, g.chunk_size, g.session.n_gpu_layers())
        };

        // Đồng bộ lại các lượt decode CPU trước đó sang GPU trong chế độ Hybrid/Layers.
        if !matches!(offload, GpuOffload::All) {
            if self.shift_count != self.gpu_synced_shifts {
                if let Some(ref mut g) = self.gpu {
                    g.session.upload_kv_range(&self.kv, 0, self.pos)?;
                }
                self.gpu_synced_pos = self.pos;
                self.gpu_synced_shifts = self.shift_count;
            } else if self.pos > self.gpu_synced_pos {
                let delta = self.pos - self.gpu_synced_pos;
                if let Some(ref mut g) = self.gpu {
                    g.session
                        .upload_kv_range(&self.kv, self.gpu_synced_pos, delta)?;
                }
                self.gpu_synced_pos = self.pos;
            }
        }

        let cap_b = self.prefill_batch.max(chunk_cap);
        let mut offset = 0usize;
        while offset < tokens.len() {
            if matches!(offload, GpuOffload::All) {
                self.ensure_slot_full_gpu()?;
            } else {
                let prev_shifts = self.shift_count;
                self.ensure_slot()?;
                if self.shift_count != prev_shifts {
                    if let Some(ref mut g) = self.gpu {
                        g.session.upload_kv_range(&self.kv, 0, self.pos)?;
                    }
                    self.gpu_synced_pos = self.pos;
                    self.gpu_synced_shifts = self.shift_count;
                }
            }

            let avail = self.slot_capacity() - self.pos;
            let rem = tokens.len() - offset;
            let chunk_len = rem.min(avail).min(chunk_cap);
            let start_pos = self.pos;
            let is_last = offset + chunk_len == tokens.len();

            if matches!(offload, GpuOffload::All)
                && self
                    .gpu
                    .as_ref()
                    .is_some_and(|g| g.session.supports_gpu_embed())
            {
                let chunk_toks = &tokens[offset..offset + chunk_len];
                let g = self
                    .gpu
                    .as_mut()
                    .ok_or_else(|| AppError::Gpu("GPU runtime bị thiếu".into()))?;
                if is_last {
                    g.session.prefill_tokens_and_read_logits(
                        chunk_toks,
                        start_pos,
                        &mut self.scratch.logits,
                    )?;
                } else {
                    g.session
                        .run_forward_tokens_chunk(chunk_toks, start_pos, false)?;
                }
                offset += chunk_len;
                self.pos = start_pos + chunk_len;
                self.total_tokens_processed += chunk_len;
                continue;
            }

            let bs = ensure_batch_scratch(&mut self.batch_scratch, cfg, cap_b)?;
            for (t_idx, &tok) in tokens[offset..offset + chunk_len].iter().enumerate() {
                w.token_embd
                    .row_into(tok as usize, &mut bs.x[t_idx * d..(t_idx + 1) * d])?;
            }

            match offload {
                GpuOffload::All => {
                    let g = self
                        .gpu
                        .as_mut()
                        .ok_or_else(|| AppError::Gpu("GPU runtime bị thiếu".into()))?;
                    if is_last {
                        g.session.prefill_and_read_logits(
                            &bs.x[..chunk_len * d],
                            start_pos,
                            chunk_len,
                            &mut self.scratch.logits,
                        )?;
                    } else {
                        g.session.run_forward_chunk(
                            &bs.x[..chunk_len * d],
                            start_pos,
                            chunk_len,
                            false,
                        )?;
                    }
                }
                GpuOffload::Prefill => {
                    let g = self
                        .gpu
                        .as_mut()
                        .ok_or_else(|| AppError::Gpu("GPU runtime bị thiếu".into()))?;
                    g.session.run_forward_chunk(
                        &bs.x[..chunk_len * d],
                        start_pos,
                        chunk_len,
                        false,
                    )?;
                    g.session
                        .download_kv_range(&mut self.kv, start_pos, chunk_len)?;
                    if is_last {
                        g.session
                            .read_hidden_range(chunk_len - 1, 1, &mut self.scratch.x)?;
                    }
                }
                GpuOffload::Layers(_) => {
                    {
                        let g = self
                            .gpu
                            .as_mut()
                            .ok_or_else(|| AppError::Gpu("GPU runtime bị thiếu".into()))?;
                        g.session.run_forward_chunk(
                            &bs.x[..chunk_len * d],
                            start_pos,
                            chunk_len,
                            false,
                        )?;
                        g.session
                            .download_kv_range(&mut self.kv, start_pos, chunk_len)?;
                        g.session
                            .read_hidden_range(0, chunk_len, &mut bs.x[..chunk_len * d])?;
                    }
                    let half_rope = cfg.rope_dim / 2;
                    for t_idx in 0..chunk_len {
                        fill_rope_tables(
                            start_pos + t_idx,
                            cfg.rope_dim,
                            cfg.rope_theta,
                            &mut bs.rope_cos[t_idx * half_rope..(t_idx + 1) * half_rope],
                            &mut bs.rope_sin[t_idx * half_rope..(t_idx + 1) * half_rope],
                        );
                    }
                    let repacked = if self.no_repack {
                        None
                    } else {
                        self.model.repacked.as_ref()
                    };
                    let exec = ExecContext {
                        kernels: &self.kernels,
                        pool: &self.pool,
                        rope_layout: self.rope_layout,
                        kvbits: self.kvbits.as_deref(),
                    };
                    for (layer, lw) in w.layers.iter().enumerate().skip(n_gpu_layers) {
                        let rl = repacked.map(|r| &r.layers[layer]);
                        forward_layer_batch(
                            cfg,
                            lw,
                            rl,
                            &mut self.kv,
                            layer,
                            start_pos,
                            chunk_len,
                            bs,
                            &exec,
                        )?;
                    }
                    if is_last {
                        self.scratch
                            .x
                            .copy_from_slice(&bs.x[(chunk_len - 1) * d..chunk_len * d]);
                    }
                }
            }

            offset += chunk_len;
            self.pos = start_pos + chunk_len;
            self.total_tokens_processed += chunk_len;
            if !matches!(offload, GpuOffload::All) {
                self.gpu_synced_pos = self.pos;
                self.gpu_synced_shifts = self.shift_count;
                if is_last {
                    self.compute_logits_from_x()?;
                }
            }
        }

        Ok(&mut self.scratch.logits)
    }

    fn compute_logits_from_x(&mut self) -> Result<()> {
        let cfg = &self.model.cfg;
        let w = &self.model.w;
        rmsnorm(
            &self.scratch.x,
            &w.output_norm,
            cfg.rms_eps,
            &mut self.scratch.h,
        );
        let mut qs = QuantScratch {
            q8: &mut self.scratch.x_q8,
            q8k: &mut self.scratch.x_q8k,
        };
        let repacked_out = if self.no_repack {
            None
        } else {
            self.model.repacked.as_ref().and_then(|r| r.output.as_ref())
        };
        if let Some(ro) = repacked_out {
            matvec_repacked_with(
                ro,
                &self.scratch.h,
                &mut qs,
                &mut self.scratch.logits,
                &self.kernels,
                &self.pool,
            )
        } else {
            matvec_with(
                &w.output,
                &self.scratch.h,
                &mut qs,
                &mut self.scratch.logits,
                &self.kernels,
                &self.pool,
            )
        }
    }
}

fn ensure_batch_scratch<'a>(
    slot: &'a mut Option<BatchScratch>,
    cfg: &ModelConfig,
    cap_b: usize,
) -> Result<&'a mut BatchScratch> {
    let need = cap_b * cfg.d_model;
    if slot.as_ref().is_none_or(|b| b.x.len() < need) {
        *slot = Some(BatchScratch::new(cfg, cap_b));
    }
    slot.as_mut()
        .ok_or_else(|| AppError::InvalidInput("thiếu BatchScratch".into()))
}

/// Gộp 1 bước decode cho nhiều `Session` đang chạy song song (`Continuous Batching`):
/// dùng chung 1 lượt đọc trọng số cho mỗi ma trận tuyến tính qua `matmul`.
pub fn batched_decode_step(
    model: &Model<'_>,
    sessions: &mut [&mut Session<'_, '_>],
    tokens: &[u32],
    bs: &mut BatchScratch,
    pool: &ThreadPool,
) -> Result<()> {
    if sessions.len() != tokens.len() || sessions.is_empty() {
        return Err(AppError::InvalidInput(
            "batched_decode_step: số sessions và tokens không khớp".into(),
        ));
    }

    #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
    if sessions.len() >= 2 && sessions.iter().all(|s| s.is_cuda_full_gpu()) {
        const MAX_GPU_BATCH: usize = 16;
        let vocab = model.cfg.vocab;
        let mut offset = 0usize;
        while offset < sessions.len() {
            let end = (offset + MAX_GPU_BATCH).min(sessions.len());
            let chunk = &mut sessions[offset..end];
            let tok_chunk = &tokens[offset..end];
            if chunk.len() == 1 {
                chunk[0].step(tok_chunk[0])?;
                offset = end;
                continue;
            }
            let mut positions = Vec::with_capacity(chunk.len());
            for (sess, &tok) in chunk.iter_mut().zip(tok_chunk.iter()) {
                if tok as usize >= vocab {
                    return Err(AppError::Tokenizer(format!(
                        "token id {tok} vượt bảng từ (V={vocab})"
                    )));
                }
                sess.ensure_slot_full_gpu()?;
                positions.push(sess.pos);
            }
            let mut backends: Vec<&mut BackendSession> = Vec::with_capacity(chunk.len());
            let mut out_logits: Vec<&mut [f32]> = Vec::with_capacity(chunk.len());
            for sess in chunk.iter_mut() {
                let gpu = sess
                    .gpu
                    .as_mut()
                    .ok_or_else(|| AppError::Gpu("GPU runtime bị thiếu".into()))?;
                backends.push(&mut gpu.session);
                out_logits.push(sess.scratch.logits.as_mut_slice());
            }
            let ran = BackendSession::batch_step_tokens_gpu(
                &mut backends,
                tok_chunk,
                &positions,
                &mut out_logits,
            )?;
            drop(backends);
            drop(out_logits);
            if ran {
                for (sess, &pos) in chunk.iter_mut().zip(positions.iter()) {
                    sess.pos = pos + 1;
                    sess.total_tokens_processed += 1;
                }
            } else {
                for (sess, &tok) in chunk.iter_mut().zip(tok_chunk.iter()) {
                    sess.step(tok)?;
                }
            }
            offset = end;
        }
        return Ok(());
    }

    if sessions.len() == 1 || sessions.iter().any(|s| s.is_full_gpu()) {
        for (sess, &tok) in sessions.iter_mut().zip(tokens.iter()) {
            sess.step(tok)?;
        }
        return Ok(());
    }

    let cfg = &model.cfg;
    let w = &model.w;
    let d = cfg.d_model;
    let vocab = cfg.vocab;
    let half_rope = cfg.rope_dim / 2;
    let b = sessions.len();

    if bs.cap_b < b {
        *bs = BatchScratch::new(cfg, b.max(16));
    }

    let mut positions = Vec::with_capacity(b);
    for (s_idx, (sess, &tok)) in sessions.iter_mut().zip(tokens.iter()).enumerate() {
        if tok as usize >= vocab {
            return Err(AppError::Tokenizer(format!(
                "token id {tok} vượt bảng từ (V={vocab})"
            )));
        }
        sess.ensure_slot_pub()?;
        let pos = sess.pos;
        positions.push(pos);
        w.token_embd
            .row_into(tok as usize, &mut bs.x[s_idx * d..(s_idx + 1) * d])?;
        fill_rope_tables(
            pos,
            cfg.rope_dim,
            cfg.rope_theta,
            &mut bs.rope_cos[s_idx * half_rope..(s_idx + 1) * half_rope],
            &mut bs.rope_sin[s_idx * half_rope..(s_idx + 1) * half_rope],
        );
    }

    let kernels = sessions[0].kernels;
    let rope_layout = sessions[0].rope_layout;
    let kvbits_arc = sessions[0].kvbits.clone();
    let exec = ExecContext {
        kernels: &kernels,
        pool,
        rope_layout,
        kvbits: kvbits_arc.as_deref(),
    };

    let repacked = if sessions[0].no_repack {
        None
    } else {
        model.repacked.as_ref()
    };
    if sessions.iter().all(|s| s.cpu_paged.is_some()) {
        let pool_kv = sessions[0]
            .cpu_paged
            .as_ref()
            .expect("cpu_paged checked")
            .pool
            .clone();
        let block_tables: Vec<&[u32]> = sessions
            .iter()
            .map(|s| {
                s.cpu_paged
                    .as_ref()
                    .expect("cpu_paged checked")
                    .block_table
                    .as_slice()
            })
            .collect();
        for (layer, lw) in w.layers.iter().enumerate() {
            let rl = repacked.map(|r| &r.layers[layer]);
            forward_layer_decode_multi_paged(
                cfg,
                lw,
                rl,
                &pool_kv,
                &block_tables,
                layer,
                &positions,
                bs,
                &exec,
            )?;
        }
    } else {
        let mut kvs: Vec<&mut KvCache> = sessions.iter_mut().map(|s| s.kv_mut()).collect();
        for (layer, lw) in w.layers.iter().enumerate() {
            let rl = repacked.map(|r| &r.layers[layer]);
            forward_layer_decode_multi(cfg, lw, rl, &mut kvs, layer, &positions, bs, &exec)?;
        }
        drop(kvs);
    }

    for s_idx in 0..b {
        rmsnorm(
            &bs.x[s_idx * d..(s_idx + 1) * d],
            &w.output_norm,
            cfg.rms_eps,
            &mut bs.proj[s_idx * d..(s_idx + 1) * d],
        );
    }

    bs.ensure_vocab_buffers(b, vocab);
    {
        let mut ms = crate::ops::MatmulScratch {
            q8: &mut bs.x_q8,
            q8k: &mut bs.x_q8k,
            panel_i32: &mut bs.x_panel_i32,
            panel_d: &mut bs.x_panel_d,
            panel_bsum: &mut bs.x_panel_bsum,
            tmp0: &mut bs.vocab_tmp,
            tmp1: &mut bs.mm_tmp1,
            tmp2: &mut bs.mm_tmp2,
        };
        if let Some(ro) = repacked.and_then(|r| r.output.as_ref()) {
            matmul_repacked_with(
                ro,
                b,
                d,
                &bs.proj[..b * d],
                &mut ms,
                &mut bs.vocab_logits[..b * vocab],
                exec.kernels,
                exec.pool,
            )?;
        } else {
            crate::ops::matmul_with(
                &w.output,
                b,
                d,
                &bs.proj[..b * d],
                &mut ms,
                &mut bs.vocab_logits[..b * vocab],
                exec.kernels,
                exec.pool,
            )?;
        }
    }

    for (s_idx, sess) in sessions.iter_mut().enumerate() {
        sess.scratch
            .x
            .copy_from_slice(&bs.x[s_idx * d..(s_idx + 1) * d]);
        sess.scratch
            .logits
            .copy_from_slice(&bs.vocab_logits[s_idx * vocab..(s_idx + 1) * vocab]);
        sess.pos += 1;
        sess.total_tokens_processed += 1;
    }

    Ok(())
}

/// Gộp 1 bước decode greedy trên GPU cho `B >= 2` slot CUDA dùng chung trọng số,
/// chỉ tải `B × 4` byte token id (`acme_batch_argmax`) thay vì `B × vocab × 4` byte logits.
/// Trả về `Ok(false)` nếu backend không hỗ trợ để caller fallback sang `batched_decode_step`.
pub fn batched_decode_step_argmax(
    model: &Model<'_>,
    sessions: &mut [&mut Session<'_, '_>],
    tokens: &[u32],
    out_argmax: &mut [u32],
) -> Result<bool> {
    if sessions.len() != tokens.len() || sessions.len() != out_argmax.len() || sessions.is_empty() {
        return Err(AppError::InvalidInput(
            "batched_decode_step_argmax: kích thước sessions/tokens/out_argmax không khớp".into(),
        ));
    }

    #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
    if sessions.len() >= 2 && sessions.iter().all(|s| s.is_cuda_full_gpu()) {
        const MAX_GPU_BATCH: usize = 16;
        let vocab = model.cfg.vocab;
        let mut offset = 0usize;
        while offset < sessions.len() {
            let end = (offset + MAX_GPU_BATCH).min(sessions.len());
            let chunk = &mut sessions[offset..end];
            let tok_chunk = &tokens[offset..end];
            let arg_chunk = &mut out_argmax[offset..end];
            if chunk.len() == 1 {
                let mut greedy = Sampler::new(vocab, crate::sampler::SamplerConfig::greedy());
                let next_tok = chunk[0].step_sample(tok_chunk[0], &mut greedy, &[], None, false)?;
                arg_chunk[0] = next_tok;
                offset = end;
                continue;
            }
            let mut positions = Vec::with_capacity(chunk.len());
            for (sess, &tok) in chunk.iter_mut().zip(tok_chunk.iter()) {
                if tok as usize >= vocab {
                    return Err(AppError::Tokenizer(format!(
                        "token id {tok} vượt bảng từ (V={vocab})"
                    )));
                }
                sess.ensure_slot_full_gpu()?;
                positions.push(sess.pos);
            }
            let mut backends: Vec<&mut BackendSession> = Vec::with_capacity(chunk.len());
            for sess in chunk.iter_mut() {
                let gpu = sess
                    .gpu
                    .as_mut()
                    .ok_or_else(|| AppError::Gpu("GPU runtime bị thiếu".into()))?;
                backends.push(&mut gpu.session);
            }
            let ran = BackendSession::batch_step_tokens_gpu_argmax(
                &mut backends,
                tok_chunk,
                &positions,
                arg_chunk,
            )?;
            drop(backends);
            if !ran {
                if offset == 0 {
                    return Ok(false);
                }
                for ((sess, &tok), out_slot) in chunk
                    .iter_mut()
                    .zip(tok_chunk.iter())
                    .zip(arg_chunk.iter_mut())
                {
                    let mut greedy = Sampler::new(vocab, crate::sampler::SamplerConfig::greedy());
                    *out_slot = sess.step_sample(tok, &mut greedy, &[], None, false)?;
                }
            } else {
                for (sess, &pos) in chunk.iter_mut().zip(positions.iter()) {
                    sess.pos = pos + 1;
                    sess.total_tokens_processed += 1;
                }
            }
            offset = end;
        }
        return Ok(true);
    }

    let _ = (model, sessions, tokens, out_argmax);
    Ok(false)
}

/// Captures và instantiate trước Batched CUDA Graphs (`B = 2..=sessions.len().min(9)`)
/// khi khởi động server để loại bỏ spike độ trễ ở Wave 1.
/// Không chạy kernel nào trên GPU nên KV cache của từng slot vẫn nguyên vẹn (`kv_len == 0`).
pub fn warm_batched_cuda_graphs(sessions: &mut [&mut Session<'_, '_>]) -> Result<usize> {
    #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
    if sessions.len() >= 2 && sessions.iter().all(|s| s.is_cuda_full_gpu()) {
        let mut backends: Vec<&mut BackendSession> = Vec::with_capacity(sessions.len());
        for sess in sessions.iter_mut() {
            if let Some(gpu) = sess.gpu.as_mut() {
                backends.push(&mut gpu.session);
            }
        }
        if backends.len() >= 2 {
            return BackendSession::warm_batched_cuda_graphs(&mut backends);
        }
    }
    let _ = sessions;
    Ok(0)
}

#[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
fn init_gpu_runtime(
    model: &Model<'_>,
    max_ctx: usize,
    opts: &SessionOptions,
) -> Result<GpuRuntime> {
    let session = BackendSession::init(model, max_ctx, opts)?;
    let chunk_size = session.effective_prefill_chunk(opts.gpu_prefill_chunk);
    Ok(GpuRuntime {
        session,
        offload: opts.gpu_offload,
        min_prompt: opts.gpu_min_prompt,
        chunk_size,
    })
}

impl std::fmt::Debug for Session<'_, '_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Session")
            .field("pos", &self.pos)
            .field("ctx", &self.slot_capacity())
            .field("kv_bytes", &self.kv.bytes())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::write_selftest_gguf;

    struct Fixture {
        path: std::path::PathBuf,
        g: Option<GgufFile>,
    }

    impl Fixture {
        fn new(name: &str) -> Self {
            let mut path = std::env::temp_dir();
            path.push(format!("mmq_fwd_{}_{}.gguf", name, std::process::id()));
            write_selftest_gguf(&path).unwrap();
            let g = GgufFile::open(&path).unwrap();
            Self { path, g: Some(g) }
        }

        fn file(&self) -> &GgufFile {
            self.g.as_ref().expect("chưa đóng")
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            self.g = None;
            std::fs::remove_file(&self.path).ok();
        }
    }

    fn session<'m, 'g>(model: &'m Model<'g>, ctx: usize) -> Session<'m, 'g> {
        Session::new(model, ctx).unwrap()
    }

    #[test]
    fn logits_have_vocab_length_and_are_finite() {
        let f = Fixture::new("basic");
        let model = Model::load(f.file()).unwrap();
        let mut s = session(&model, 16);
        let logits = s.step(1).unwrap();
        assert_eq!(logits.len(), model.cfg.vocab);
        assert!(logits.iter().all(|v| v.is_finite()), "logits có NaN/inf");
        assert!(logits.iter().any(|v| *v != 0.0), "logits toàn 0");
        assert_eq!(s.pos(), 1);
    }

    #[test]
    fn same_input_gives_same_logits() {
        let f = Fixture::new("determinism");
        let model = Model::load(f.file()).unwrap();

        let mut a = session(&model, 16);
        let la = a.prefill(&[5, 6, 7]).unwrap().to_vec();

        let mut b = session(&model, 16);
        let lb = b.prefill(&[5, 6, 7]).unwrap().to_vec();

        assert_eq!(la, lb);
    }

    #[test]
    fn reset_clears_state() {
        let f = Fixture::new("reset");
        let model = Model::load(f.file()).unwrap();
        let mut s = session(&model, 16);
        let first = s.prefill(&[2, 3, 4]).unwrap().to_vec();
        s.reset();
        assert_eq!(s.pos(), 0);
        let second = s.prefill(&[2, 3, 4]).unwrap().to_vec();
        assert_eq!(first, second);
    }

    #[test]
    fn future_tokens_do_not_change_past_logits() {
        let f = Fixture::new("causal");
        let model = Model::load(f.file()).unwrap();

        let mut short = session(&model, 16);
        let l_short = short.forward_all(&[10, 11, 12]).unwrap();

        let mut long = session(&model, 16);
        let l_long = long.forward_all(&[10, 11, 12, 13, 14]).unwrap();

        // Logits tại cả 3 vị trí đầu tiên của phiên dài phải trùng hệt phiên ngắn.
        for pos in 0..3 {
            for (a, b) in l_short[pos].iter().zip(&l_long[pos]) {
                assert!((a - b).abs() < 1e-5, "pos {pos}: {a} vs {b}");
            }
        }
        assert_eq!(long.pos(), 5);

        // Ngược lại, đổi token quá khứ phải làm thay đổi logits tại vị trí 2.
        let mut altered_past = session(&model, 16);
        let l_alt = altered_past.forward_all(&[99, 11, 12]).unwrap();
        let max_diff = l_short[2]
            .iter()
            .zip(&l_alt[2])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff > 1e-6, "đổi token quá khứ nhưng logits không đổi");
    }

    #[test]
    fn incremental_matches_batch() {
        let f = Fixture::new("incremental");
        let model = Model::load(f.file()).unwrap();

        let tokens = [20u32, 21, 22, 23];
        let mut batch = session(&model, 16);
        let lb = batch.prefill(&tokens).unwrap().to_vec();

        let mut one = session(&model, 16);
        let mut last = Vec::new();
        for &t in &tokens {
            last = one.step(t).unwrap().to_vec();
        }
        assert_eq!(lb, last);
    }

    #[test]
    fn rejects_token_out_of_vocab() {
        let f = Fixture::new("oov");
        let model = Model::load(f.file()).unwrap();
        let mut s = session(&model, 8);
        let v = model.cfg.vocab as u32;
        assert!(s.step(v).is_err());
    }

    #[test]
    fn rejects_context_overflow() {
        let f = Fixture::new("overflow");
        let model = Model::load(f.file()).unwrap();
        let mut s = session(&model, 2);
        s.step(1).unwrap();
        s.step(2).unwrap();
        let err = s.step(3).unwrap_err();
        assert!(matches!(err, AppError::ContextOverflow { pos: 2, ctx: 2 }));
    }

    #[test]
    fn rejects_ctx_beyond_model_limit() {
        let f = Fixture::new("ctxlimit");
        let model = Model::load(f.file()).unwrap();
        let limit = model.cfg.n_ctx;
        assert!(Session::new(&model, limit + 1).is_err());
    }

    #[test]
    fn weights_match_estimated_parameters() {
        let f = Fixture::new("params");
        let model = Model::load(f.file()).unwrap();
        let got = model.w.total_elements();
        let est = model.cfg.est_params();
        // Ước lượng bỏ qua khác biệt nhỏ; sai lệch dưới 1% là chấp nhận được.
        let diff = (got as f64 - est as f64).abs() / est as f64;
        assert!(diff < 0.01, "got {got} vs est {est}");
    }

    #[test]
    fn test_batched_prefill_matches_step() {
        let f = Fixture::new("batched_prefill");
        let model = Model::load(f.file()).unwrap();

        let tokens: Vec<u32> = (0..48)
            .map(|i| ((i * 7) % model.cfg.vocab) as u32)
            .collect();
        let mut s_step = Session::with_options(
            &model,
            64,
            SessionOptions {
                prefill_batch: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let mut exp = Vec::new();
        for &t in &tokens {
            exp = s_step.step(t).unwrap().to_vec();
        }

        let mut s_batch = Session::with_options(
            &model,
            64,
            SessionOptions {
                threads: Some(4),
                prefill_batch: 32,
                ..Default::default()
            },
        )
        .unwrap();
        let got = s_batch.prefill(&tokens).unwrap().to_vec();
        assert_eq!(s_batch.pos(), 48);
        for (i, (a, b)) in got.iter().zip(&exp).enumerate() {
            assert!((a - b).abs() < 1e-4, "vocab={i}: {a} vs {b}");
        }

        // Kiểm tra nối tiếp decode `step()` sau batched prefill khớp step tuần tự.
        let next_step = s_step.step(3).unwrap().to_vec();
        let next_batch = s_batch.step(3).unwrap().to_vec();
        for (i, (a, b)) in next_batch.iter().zip(&next_step).enumerate() {
            assert!((a - b).abs() < 1e-4, "after_step vocab={i}: {a} vs {b}");
        }
    }
}
