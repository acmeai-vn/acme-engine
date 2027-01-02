//! Tầng trừu tượng chung cho GPU backend (`gpu-vulkan` và `gpu-wgpu`) (`0 unsafe`).
//!
//! Chứa hằng số layout 4-byte, hàm đóng gói tensor lượng tử hoá, ước lượng VRAM,
//! helper chuyển đổi byte và `BackendSession` thống nhất dùng bởi `model/forward.rs`,
//! `bench.rs`, `main.rs` và cả hai backend `gpu/` (`wgpu`) + `gpu_vk/` (`ash`).

use crate::error::{AppError, Result};
use crate::gguf::{GgmlType, TensorView};
use crate::gpu_config::{DeviceMode, GpuBackend};
use crate::kv_cache::{kv_q8_groups_per_head, KvType};
use crate::model::Model;

#[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
use crate::kv_cache::KvCache;
#[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
use crate::model::SessionOptions;

/// Mapping from row-major `D[m, n] = X[m, k] * W[n, k]^T` to column-major `cuBLASLt`
/// layout `D^T[n, m] = W_col^T[n, k] * X_col[k, m]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColMajorGemmMapping {
    pub cm_m: usize,
    pub cm_n: usize,
    pub cm_k: usize,
    pub cm_ld: usize,
}

#[inline]
pub fn row_major_gemm_to_col_major(m: usize, n: usize, k: usize) -> ColMajorGemmMapping {
    row_major_gemm_to_col_major_strided(m, n, k, n)
}

#[inline]
pub fn row_major_gemm_to_col_major_strided(
    m: usize,
    n: usize,
    k: usize,
    ld_d: usize,
) -> ColMajorGemmMapping {
    ColMajorGemmMapping {
        cm_m: n,
        cm_n: m,
        cm_k: k,
        cm_ld: ld_d.max(n),
    }
}

/// Minimum FP16 weight-dequant scratch buffer for CUDA `cuBLASLt` prefill (`32 MiB`).
pub const CUDA_W_F16_SCRATCH_MIN_BYTES: usize = 32 * 1024 * 1024;
/// Maximum FP16 weight-dequant scratch buffer for CUDA `cuBLASLt` prefill (`128 MiB`).
pub const CUDA_W_F16_SCRATCH_MAX_BYTES: usize = 128 * 1024 * 1024;

/// Sizes the CUDA FP16 weight-dequant scratch buffer dynamically so fused
/// `QKV` and `Gate+Up` projections fit in one `cuBLASLt` call on 0.6B–4B+ models
/// while capping VRAM overhead at `128 MiB` for 14B+ models.
#[inline]
pub fn cuda_w_f16_scratch_bytes(
    d_model: usize,
    q_width: usize,
    kv_width: usize,
    ffn_len: usize,
) -> usize {
    let qkv_out = q_width.saturating_add(kv_width.saturating_mul(2));
    let gu_out = ffn_len.saturating_mul(2);
    let need = qkv_out
        .max(gu_out)
        .saturating_mul(d_model)
        .saturating_mul(2);
    need.clamp(CUDA_W_F16_SCRATCH_MIN_BYTES, CUDA_W_F16_SCRATCH_MAX_BYTES)
}

/// Căn lề chuẩn 4 byte cho buffer lưu trữ trên WGSL (`array<u32>`) và SPIR-V.
pub const GPU_ALIGN: usize = 4;

/// Kích thước mỗi khối kích hoạt `Q8_1` (`f32 d_x` + `i16×2 bsum` + `32 × i8`).
pub const Q8_1_BLOCK_WORDS: usize = 10;
pub const Q8_1_BLOCK_BYTES: usize = Q8_1_BLOCK_WORDS * std::mem::size_of::<u32>();

const F32_BYTES: usize = std::mem::size_of::<f32>();
const F16_BYTES: usize = std::mem::size_of::<u16>();

/// Số ứng viên Top-K tối đa rút gọn trực tiếp trên GPU.
pub const GPU_TOPK_MAX: usize = 128;

/// Số workgroup tối đa cho pha 1 của kernel rút gọn `argmax_topk`.
pub const GPU_ARGMAX_MAX_WGS: usize = 128;

/// Kích thước từ vựng tối đa hỗ trợ `step_gpu_topk` 2-pass trên GPU.
pub const GPU_ARGMAX_MAX_VOCAB: usize = GPU_ARGMAX_MAX_WGS * 256 * 32;

/// Chuyển `&[f32]` sang byte little-endian vào `dst` (không dùng `unsafe`).
#[inline]
pub fn f32_slice_to_bytes(src: &[f32], dst: &mut Vec<u8>) {
    dst.clear();
    dst.reserve(std::mem::size_of_val(src));
    for &v in src {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

/// Chuyển `&[u32]` sang byte little-endian vào `dst` (không dùng `unsafe`).
#[inline]
pub fn u32_slice_to_bytes(src: &[u32], dst: &mut Vec<u8>) {
    dst.clear();
    dst.reserve(std::mem::size_of_val(src));
    for &v in src {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

/// Giải mã lát cắt byte little-endian thành `dst: &mut [f32]` (không dùng `unsafe`).
#[inline]
pub fn bytes_to_f32_slice(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let want = std::mem::size_of_val(dst);
    if src.len() != want {
        return Err(AppError::Gpu(format!(
            "bytes_to_f32_slice: kích thước byte không khớp (nhận {}, cần {want})",
            src.len()
        )));
    }
    for (chunk, slot) in src.chunks_exact(4).zip(dst.iter_mut()) {
        *slot = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok(())
}

/// Kích thước mỗi khối lượng tử sau khi đệm căn lề 4 byte cho WGSL/SPIR-V `array<u32>`.
/// Trả về `(elems_per_block, cpu_bytes_per_block, gpu_bytes_per_block)`.
pub fn quant_block_layout(ty: GgmlType) -> Result<(usize, usize, usize)> {
    match ty {
        GgmlType::F32 => Ok((1, 4, 4)),
        GgmlType::F16 => Ok((1, 2, 2)),
        GgmlType::Q4_0 => Ok((32, 18, 20)),
        GgmlType::Iq4Nl => Ok((32, 18, 20)),
        GgmlType::Q5_0 => Ok((32, 22, 24)),
        GgmlType::Q8_0 => Ok((32, 34, 36)),
        GgmlType::Q4_K => Ok((256, 144, 144)),
        GgmlType::Q6_K => Ok((256, 210, 212)),
        GgmlType::Other(code) => Err(AppError::UnsupportedTensorType(code)),
    }
}

/// Số byte CPU và số byte GPU căn lề 4 byte cho một hàng độ dài `in_dim`.
pub fn row_byte_strides(ty: GgmlType, in_dim: usize) -> Result<(usize, usize)> {
    let (blk_elems, cpu_blk, gpu_blk) = quant_block_layout(ty)?;
    if in_dim == 0 || !in_dim.is_multiple_of(blk_elems) {
        return Err(AppError::bad_gguf(format!(
            "tensor kiểu {}: in_dim={in_dim} không chia hết cho kích thước khối {blk_elems}",
            ty.label()
        )));
    }
    let nb = in_dim / blk_elems;
    let cpu_row = nb * cpu_blk;
    let gpu_row = (nb * gpu_blk).div_ceil(GPU_ALIGN) * GPU_ALIGN;
    Ok((cpu_row, gpu_row))
}

/// Đóng gói `n_rows` hàng thô từ GGUF/CPU sang buffer căn lề 4 byte (0 `unsafe`).
///
/// - `Q4_K` (144 B) và `F32` giữ nguyên 0 byte đệm.
/// - `Q8_0` (34 → 36 B), `Q4_0` (18 → 20 B), `Q6_K` (210 → 212 B) nối thêm 2 byte `0` cuối mỗi khối.
pub fn pack_rows_for_gpu(
    ty: GgmlType,
    in_dim: usize,
    src: &[u8],
    n_rows: usize,
) -> Result<Vec<u8>> {
    let (blk_elems, cpu_blk, gpu_blk) = quant_block_layout(ty)?;
    let (cpu_row, gpu_row) = row_byte_strides(ty, in_dim)?;
    let want_src = n_rows
        .checked_mul(cpu_row)
        .ok_or_else(|| AppError::bad_gguf("tràn kích thước buffer trọng số"))?;
    if src.len() != want_src {
        return Err(AppError::Gpu(format!(
            "pack_rows_for_gpu ({}): nhận {} byte, cần {want_src} byte ({n_rows}×{cpu_row})",
            ty.label(),
            src.len()
        )));
    }
    if cpu_blk == gpu_blk && cpu_row == gpu_row {
        return Ok(src.to_vec());
    }

    let mut dst = vec![0u8; n_rows * gpu_row];
    if ty == GgmlType::F16 {
        for (src_r, dst_r) in src.chunks_exact(cpu_row).zip(dst.chunks_exact_mut(gpu_row)) {
            dst_r[..cpu_row].copy_from_slice(src_r);
        }
        return Ok(dst);
    }

    let n_blocks_per_row = in_dim / blk_elems;
    debug_assert_eq!(n_blocks_per_row * gpu_blk, gpu_row);
    for (src_r, dst_r) in src.chunks_exact(cpu_row).zip(dst.chunks_exact_mut(gpu_row)) {
        for (sb, db) in src_r
            .chunks_exact(cpu_blk)
            .zip(dst_r.chunks_exact_mut(gpu_blk))
        {
            db[..cpu_blk].copy_from_slice(sb);
        }
    }
    Ok(dst)
}

/// Ước lượng VRAM cần thiết cho trọng số + KV cache (dùng cho `engine inspect --gpu` ở cả `vulkan` lẫn `wgpu`).
pub fn estimate_vram_bytes(
    model: &Model<'_>,
    n_gpu_layers: usize,
    upload_output: bool,
    kv_type: KvType,
    max_ctx: usize,
) -> Result<u64> {
    let mut total = 0u64;
    let matrix_gpu_bytes = |v: &TensorView<'_>| -> Result<u64> {
        let (_, gpu_row) = row_byte_strides(v.ty, v.row_elems())?;
        Ok((gpu_row * v.rows()) as u64)
    };
    let take_layers = n_gpu_layers.min(model.w.layers.len());
    for lw in model.w.layers.iter().take(take_layers) {
        total += ((lw.attn_norm.len() + lw.ffn_norm.len()) * F32_BYTES) as u64;
        if let Some(q) = &lw.attn_q_norm {
            total += (q.len() * F32_BYTES) as u64;
        }
        if let Some(k) = &lw.attn_k_norm {
            total += (k.len() * F32_BYTES) as u64;
        }
        total += matrix_gpu_bytes(&lw.attn_q)?
            + matrix_gpu_bytes(&lw.attn_k)?
            + matrix_gpu_bytes(&lw.attn_v)?
            + matrix_gpu_bytes(&lw.attn_out)?
            + matrix_gpu_bytes(&lw.ffn_gate)?
            + matrix_gpu_bytes(&lw.ffn_up)?
            + matrix_gpu_bytes(&lw.ffn_down)?;
    }
    if upload_output {
        total += (model.w.output_norm.len() * F32_BYTES) as u64;
        total += matrix_gpu_bytes(&model.w.output)?;
    }
    let kv_per_layer_pos = model.cfg.kv_width();
    let kv_bytes = match kv_type {
        KvType::F32 => 2 * take_layers * max_ctx * kv_per_layer_pos * F32_BYTES,
        KvType::F16 => 2 * take_layers * max_ctx * kv_per_layer_pos * F16_BYTES,
        KvType::Q8 => {
            let n_grp = kv_q8_groups_per_head(model.cfg.head_dim);
            2 * take_layers * max_ctx * kv_per_layer_pos
                + 2 * take_layers * max_ctx * model.cfg.n_kv_heads * n_grp * F32_BYTES
        }
        KvType::KvBits => {
            // Ước lượng mặc định theo rank=64 (~2 KB/token trên Qwen3-0.6B).
            take_layers * max_ctx * 2 * (32 + 2 * 2)
        }
    };
    Ok(total + kv_bytes as u64)
}

/// Kiểm tra nhanh yêu cầu compile-time feature cho cặp `(DeviceMode, GpuBackend)`.
pub fn check_backend_compile_support(device: DeviceMode, backend: GpuBackend) -> Result<()> {
    let has_cuda = cfg!(feature = "gpu-cuda");
    let has_vulkan = cfg!(feature = "gpu-vulkan");
    let has_wgpu = cfg!(feature = "gpu-wgpu");
    if device == DeviceMode::Cpu {
        return Ok(());
    }
    match backend {
        GpuBackend::Cuda if !has_cuda => Err(AppError::Gpu(
            "binary hiện tại chưa bật `gpu-cuda` (biên dịch lại với `--features gpu-cuda`)".into(),
        )),
        GpuBackend::Vulkan if !has_vulkan => Err(AppError::Gpu(
            "binary hiện tại chưa bật `gpu-vulkan` (biên dịch lại với `--features gpu-vulkan`)"
                .into(),
        )),
        GpuBackend::Wgpu if !has_wgpu => Err(AppError::Gpu(
            "binary hiện tại chưa bật `gpu-wgpu` (biên dịch lại với `--features gpu-wgpu`)".into(),
        )),
        GpuBackend::Auto if device == DeviceMode::Gpu && !has_cuda && !has_vulkan && !has_wgpu => {
            Err(AppError::Gpu(
                "binary hiện tại chưa bật GPU backend (cần `--features gpu-cuda`, `--features gpu-vulkan` hoặc `--features gpu-wgpu`)"
                    .into(),
            ))
        }
        _ => Ok(()),
    }
}

/// Phiên thực thi GPU thống nhất (Native CUDA `libcuda`, Native Vulkan `ash`, hoặc WebGPU `wgpu`).
#[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
pub(crate) enum BackendSession {
    #[cfg(feature = "gpu-cuda")]
    Cuda(Box<crate::gpu_cuda::CudaSession>),
    #[cfg(feature = "gpu-vulkan")]
    Vulkan(Box<crate::gpu_vk::VkSession>),
    #[cfg(feature = "gpu-wgpu")]
    Wgpu(Box<crate::gpu::GpuSession>),
}

#[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
impl BackendSession {
    pub fn init(model: &Model<'_>, max_ctx: usize, opts: &SessionOptions) -> Result<Self> {
        let upload_output = matches!(opts.gpu_offload, crate::gpu_config::GpuOffload::All);
        let max_batch = opts.gpu_prefill_chunk.max(1);
        let n_layers = model.cfg.n_layers;
        let n_gpu_layers = match opts.gpu_offload {
            crate::gpu_config::GpuOffload::Prefill | crate::gpu_config::GpuOffload::All => n_layers,
            crate::gpu_config::GpuOffload::Layers(k) => {
                if k > n_layers {
                    return Err(AppError::InvalidInput(format!(
                        "--gpu-offload layers:{k} vượt quá số lớp của model ({n_layers})"
                    )));
                }
                k
            }
        };

        let mut last_err: Option<AppError> = None;
        let try_cuda = matches!(opts.gpu_backend, GpuBackend::Auto | GpuBackend::Cuda);
        let try_vulkan = matches!(opts.gpu_backend, GpuBackend::Auto | GpuBackend::Vulkan);
        let try_wgpu = matches!(opts.gpu_backend, GpuBackend::Auto | GpuBackend::Wgpu);

        if try_cuda {
            #[cfg(feature = "gpu-cuda")]
            {
                match crate::gpu_cuda::CudaSession::from_model_with_kvbits(
                    model,
                    n_gpu_layers,
                    upload_output,
                    max_ctx,
                    opts.kv_type,
                    opts.kv_mode,
                    max_batch,
                    opts.rope_layout,
                    opts.gpu_adapter.as_deref(),
                    opts.kvbits.as_deref(),
                ) {
                    Ok(sess) => return Ok(Self::Cuda(Box::new(sess))),
                    Err(e) => {
                        if opts.gpu_backend == GpuBackend::Cuda {
                            return Err(e);
                        }
                        last_err = Some(e);
                    }
                }
            }
            #[cfg(not(feature = "gpu-cuda"))]
            if opts.gpu_backend == GpuBackend::Cuda {
                return Err(AppError::Gpu(
                    "binary chưa biên dịch với `--features gpu-cuda`".into(),
                ));
            }
        }

        if try_vulkan {
            #[cfg(feature = "gpu-vulkan")]
            {
                match crate::gpu_vk::VkSession::from_model_with_kvbits(
                    model,
                    n_gpu_layers,
                    upload_output,
                    max_ctx,
                    opts.kv_type,
                    opts.kv_mode,
                    max_batch,
                    opts.rope_layout,
                    opts.gpu_adapter.as_deref(),
                    opts.kvbits.as_deref(),
                ) {
                    Ok(sess) => return Ok(Self::Vulkan(Box::new(sess))),
                    Err(e) => {
                        if opts.gpu_backend == GpuBackend::Vulkan {
                            return Err(e);
                        }
                        last_err = Some(e);
                    }
                }
            }
            #[cfg(not(feature = "gpu-vulkan"))]
            if opts.gpu_backend == GpuBackend::Vulkan {
                return Err(AppError::Gpu(
                    "binary chưa biên dịch với `--features gpu-vulkan`".into(),
                ));
            }
        }

        if try_wgpu {
            #[cfg(feature = "gpu-wgpu")]
            {
                match crate::gpu::GpuSession::from_model(
                    model,
                    n_gpu_layers,
                    upload_output,
                    max_ctx,
                    opts.kv_type,
                    opts.kv_mode,
                    max_batch,
                    opts.rope_layout,
                    opts.gpu_adapter.as_deref(),
                ) {
                    Ok(sess) => return Ok(Self::Wgpu(Box::new(sess))),
                    Err(e) => {
                        if opts.gpu_backend == GpuBackend::Wgpu {
                            return Err(e);
                        }
                        last_err = Some(e);
                    }
                }
            }
            #[cfg(not(feature = "gpu-wgpu"))]
            if opts.gpu_backend == GpuBackend::Wgpu {
                return Err(AppError::Gpu(
                    "binary chưa biên dịch với `--features gpu-wgpu`".into(),
                ));
            }
        }

        Err(last_err.unwrap_or_else(|| AppError::Gpu("không có GPU backend khả dụng".into())))
    }

    pub fn backend_tag(&self) -> String {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(_) => "cuda".to_string(),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(_) => "vulkan".to_string(),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(s) => format!("wgpu-{}", s.ctx.info.backend),
        }
    }

    pub fn sub_backend_name(&self) -> &str {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(_) => "cuda",
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(_) => "vulkan",
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(s) => s.ctx.info.backend,
        }
    }

    pub fn n_gpu_layers(&self) -> usize {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.n_gpu_layers(),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.n_gpu_layers(),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(s) => s.model.layers.len(),
        }
    }

    pub fn decode_gpu_allocs(&self) -> usize {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.decode_gpu_allocs(),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.decode_gpu_allocs(),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(s) => s.decode_gpu_allocs(),
        }
    }

    pub fn supports_gpu_topk(&self) -> bool {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.supports_gpu_topk(),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.supports_gpu_topk(),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(s) => s.supports_gpu_topk(),
        }
    }

    pub fn supports_gpu_masked_topk(&self) -> bool {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.supports_gpu_masked_topk(),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.supports_gpu_masked_topk(),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => false,
        }
    }

    pub fn supports_gpu_embed(&self) -> bool {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.supports_gpu_embed(),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.supports_gpu_embed(),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => false,
        }
    }

    pub fn supports_gpu_batched_verify(&self) -> bool {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.supports_gpu_batched_verify(),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.supports_gpu_batched_verify(),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => false,
        }
    }

    pub fn max_verify_batch(&self) -> usize {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.max_verify_batch(),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.max_verify_batch(),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => 1,
        }
    }

    pub fn effective_prefill_chunk(&self, requested: usize) -> usize {
        let _ = requested;
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.max_prefill_batch(),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(_) => requested,
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => requested,
        }
    }

    pub fn verify_tokens_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        out_logits: &mut [f32],
    ) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.verify_tokens_batch(tokens, start_pos, out_logits),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.verify_tokens_batch(tokens, start_pos, out_logits),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => {
                let _ = (tokens, start_pos, out_logits);
                Err(AppError::Gpu("wgpu chưa hỗ trợ verify_tokens_batch".into()))
            }
        }
    }

    pub fn verify_embd_batch(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        out_logits: &mut [f32],
    ) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.verify_embd_batch(x_in, start_pos, batch, out_logits),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.verify_embd_batch(x_in, start_pos, batch, out_logits),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => {
                let _ = (x_in, start_pos, batch, out_logits);
                Err(AppError::Gpu("wgpu chưa hỗ trợ verify_embd_batch".into()))
            }
        }
    }

    pub fn supports_gpu_feature_tap(&self) -> bool {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.supports_gpu_feature_tap(),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.supports_gpu_feature_tap(),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => false,
        }
    }

    pub fn supports_gpu_batch_argmax(&self) -> bool {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.supports_gpu_batch_argmax(),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.supports_gpu_batch_argmax(),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => false,
        }
    }

    pub fn supports_gpu_eagle_draft(&self) -> bool {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.supports_gpu_eagle_draft(),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.supports_gpu_eagle_draft(),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => false,
        }
    }

    pub fn verify_tokens_batch_argmax_with_features(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        tap_layers: [usize; 3],
        out_argmax: &mut [u32],
        out_feats: Option<&mut [f32]>,
    ) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.verify_tokens_batch_argmax_with_features(
                tokens, start_pos, tap_layers, out_argmax, out_feats,
            ),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.verify_tokens_batch_argmax_with_features(
                tokens, start_pos, tap_layers, out_argmax, out_feats,
            ),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => {
                let _ = (tokens, start_pos, tap_layers, out_argmax, out_feats);
                Err(AppError::Gpu("wgpu chưa hỗ trợ GPU batch argmax".into()))
            }
        }
    }

    pub fn verify_embd_batch_argmax_with_features(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        tap_layers: [usize; 3],
        out_argmax: &mut [u32],
        out_feats: Option<&mut [f32]>,
    ) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.verify_embd_batch_argmax_with_features(
                x_in, start_pos, batch, tap_layers, out_argmax, out_feats,
            ),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.verify_embd_batch_argmax_with_features(
                x_in, start_pos, batch, tap_layers, out_argmax, out_feats,
            ),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => {
                let _ = (x_in, start_pos, batch, tap_layers, out_argmax, out_feats);
                Err(AppError::Gpu("wgpu chưa hỗ trợ GPU batch argmax".into()))
            }
        }
    }

    pub fn init_eagle_draft(
        &mut self,
        weights: &crate::eagle3::Eagle3Weights,
        max_ctx: usize,
        quant: crate::eagle3::EagleGpuQuant,
    ) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.init_eagle_draft(weights, max_ctx, quant),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.init_eagle_draft(weights, max_ctx, quant),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => {
                let _ = (weights, max_ctx, quant);
                Err(AppError::Gpu("wgpu chưa hỗ trợ GPU EAGLE-3 draft".into()))
            }
        }
    }

    pub fn eagle_draft_pos(&self) -> usize {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.eagle_draft_pos(),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.eagle_draft_pos(),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => 0,
        }
    }

    pub fn eagle_draft_reset(&mut self) {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.eagle_draft_reset(),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.eagle_draft_reset(),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => {}
        }
    }

    pub fn eagle_draft_truncate(&mut self, new_len: usize) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.eagle_draft_truncate(new_len),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.eagle_draft_truncate(new_len),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => {
                let _ = new_len;
                Err(AppError::Gpu("wgpu chưa hỗ trợ GPU EAGLE-3 draft".into()))
            }
        }
    }

    pub fn eagle_draft_needs_cpu_embed(&self) -> bool {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.eagle_draft_needs_cpu_embed(),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.eagle_draft_needs_cpu_embed(),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => true,
        }
    }

    pub fn eagle_draft_step_token(
        &mut self,
        feat: crate::eagle3::EagleGpuFeatSource<'_>,
        tok: u32,
        embd_if_untied: Option<&[f32]>,
        out: crate::eagle3::EagleGpuStepOut<'_>,
    ) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.eagle_draft_step_token(feat, tok, embd_if_untied, out),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.eagle_draft_step_token(feat, tok, embd_if_untied, out),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => {
                let _ = (feat, tok, embd_if_untied, out);
                Err(AppError::Gpu("wgpu chưa hỗ trợ GPU EAGLE-3 draft".into()))
            }
        }
    }

    pub fn prefill_tokens_with_features(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        tap_layers: [usize; 3],
        out_logits: &mut [f32],
        out_feats: &mut [f32],
    ) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => {
                s.prefill_tokens_with_features(tokens, start_pos, tap_layers, out_logits, out_feats)
            }
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => {
                s.prefill_tokens_with_features(tokens, start_pos, tap_layers, out_logits, out_feats)
            }
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => {
                let _ = (tokens, start_pos, tap_layers, out_logits, out_feats);
                Err(AppError::Gpu("wgpu chưa hỗ trợ EAGLE-3 feature tap".into()))
            }
        }
    }

    pub fn prefill_embd_with_features(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        tap_layers: [usize; 3],
        out_logits: &mut [f32],
        out_feats: &mut [f32],
    ) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.prefill_embd_with_features(
                x_in, start_pos, batch, tap_layers, out_logits, out_feats,
            ),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.prefill_embd_with_features(
                x_in, start_pos, batch, tap_layers, out_logits, out_feats,
            ),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => {
                let _ = (x_in, start_pos, batch, tap_layers, out_logits, out_feats);
                Err(AppError::Gpu("wgpu chưa hỗ trợ EAGLE-3 feature tap".into()))
            }
        }
    }

    pub fn verify_tokens_batch_with_features(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        tap_layers: [usize; 3],
        out_logits: &mut [f32],
        out_feats: &mut [f32],
    ) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.verify_tokens_batch_with_features(
                tokens, start_pos, tap_layers, out_logits, out_feats,
            ),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.verify_tokens_batch_with_features(
                tokens, start_pos, tap_layers, out_logits, out_feats,
            ),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => {
                let _ = (tokens, start_pos, tap_layers, out_logits, out_feats);
                Err(AppError::Gpu("wgpu chưa hỗ trợ EAGLE-3 feature tap".into()))
            }
        }
    }

    pub fn verify_embd_batch_with_features(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        tap_layers: [usize; 3],
        out_logits: &mut [f32],
        out_feats: &mut [f32],
    ) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.verify_embd_batch_with_features(
                x_in, start_pos, batch, tap_layers, out_logits, out_feats,
            ),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.verify_embd_batch_with_features(
                x_in, start_pos, batch, tap_layers, out_logits, out_feats,
            ),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => {
                let _ = (x_in, start_pos, batch, tap_layers, out_logits, out_feats);
                Err(AppError::Gpu("wgpu chưa hỗ trợ EAGLE-3 feature tap".into()))
            }
        }
    }

    pub fn shift_kv_if_full(&mut self, current_len: usize) -> Result<usize> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.shift_kv_if_full(current_len),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.shift_kv_if_full(current_len),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(s) => s.shift_kv_if_full(current_len),
        }
    }

    pub fn truncate_kv(&mut self, new_len: usize) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.kv.truncate(new_len),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.kv.truncate(new_len),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(s) => s.kv.truncate(new_len),
        }
    }

    pub fn step_gpu(&mut self, embd_row: &[f32], pos: usize, out_logits: &mut [f32]) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.step_gpu(embd_row, pos, out_logits),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.step_gpu(embd_row, pos, out_logits),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(s) => s.step_gpu(embd_row, pos, out_logits),
        }
    }

    pub fn step_token_gpu(&mut self, token: u32, pos: usize, out_logits: &mut [f32]) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.step_token_gpu(token, pos, out_logits),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.step_token_gpu(token, pos, out_logits),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => {
                let _ = (token, pos, out_logits);
                Err(AppError::Gpu("wgpu chưa hỗ trợ step_token_gpu".into()))
            }
        }
    }

    pub fn step_gpu_topk(
        &mut self,
        embd_row: &[f32],
        pos: usize,
        top_k: usize,
        mask: Option<&[u64]>,
        out_cands: &mut Vec<(u32, f32)>,
    ) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.step_gpu_topk(embd_row, pos, top_k, mask, out_cands),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.step_gpu_topk(embd_row, pos, top_k, mask, out_cands),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(s) => {
                if mask.is_some() {
                    return Err(AppError::Gpu(
                        "wgpu chưa hỗ trợ masked step_gpu_topk".into(),
                    ));
                }
                s.step_gpu_topk(embd_row, pos, top_k, out_cands)
            }
        }
    }

    #[cfg_attr(
        not(any(feature = "gpu-vulkan", feature = "gpu-cuda")),
        allow(clippy::ptr_arg)
    )]
    pub fn step_token_gpu_topk(
        &mut self,
        token: u32,
        pos: usize,
        top_k: usize,
        mask: Option<&[u64]>,
        out_cands: &mut Vec<(u32, f32)>,
    ) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.step_token_gpu_topk(token, pos, top_k, mask, out_cands),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.step_token_gpu_topk(token, pos, top_k, mask, out_cands),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => {
                let _ = (token, pos, top_k, mask, out_cands);
                Err(AppError::Gpu("wgpu chưa hỗ trợ step_token_gpu_topk".into()))
            }
        }
    }

    pub fn prefill_and_read_logits(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        out_logits: &mut [f32],
    ) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.prefill_and_read_logits(x_in, start_pos, batch, out_logits),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.prefill_and_read_logits(x_in, start_pos, batch, out_logits),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(s) => s.prefill_and_read_logits(x_in, start_pos, batch, out_logits),
        }
    }

    pub fn prefill_tokens_and_read_logits(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        out_logits: &mut [f32],
    ) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.prefill_tokens_and_read_logits(tokens, start_pos, out_logits),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.prefill_tokens_and_read_logits(tokens, start_pos, out_logits),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => {
                let _ = (tokens, start_pos, out_logits);
                Err(AppError::Gpu(
                    "wgpu chưa hỗ trợ prefill_tokens_and_read_logits".into(),
                ))
            }
        }
    }

    pub fn run_forward_chunk(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        compute_lm_head: bool,
    ) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.run_forward_chunk(x_in, start_pos, batch, compute_lm_head),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.run_forward_chunk(x_in, start_pos, batch, compute_lm_head),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(s) => s.run_forward_chunk(x_in, start_pos, batch, compute_lm_head),
        }
    }

    pub fn run_forward_tokens_chunk(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        compute_lm_head: bool,
    ) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.run_forward_tokens_chunk(tokens, start_pos, compute_lm_head),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.run_forward_tokens_chunk(tokens, start_pos, compute_lm_head),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => {
                let _ = (tokens, start_pos, compute_lm_head);
                Err(AppError::Gpu(
                    "wgpu chưa hỗ trợ run_forward_tokens_chunk".into(),
                ))
            }
        }
    }

    pub fn trace_step_gpu(
        &mut self,
        embd_row: &[f32],
        pos: usize,
        vocab: usize,
        backend_label: &str,
    ) -> Result<crate::parity::ForwardTrace> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => {
                let _ = vocab;
                s.trace_step_gpu(embd_row, pos, backend_label)
            }
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => {
                let _ = vocab;
                s.trace_step_gpu(embd_row, pos, backend_label)
            }
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(s) => {
                let mut logits = vec![0.0f32; vocab];
                s.step_gpu(embd_row, pos, &mut logits)?;
                Ok(crate::parity::ForwardTrace {
                    embed: embd_row.to_vec(),
                    layers: Vec::new(),
                    logits,
                    backend_label: backend_label.to_string(),
                })
            }
        }
    }

    pub fn trace_step_token_gpu(
        &mut self,
        token: u32,
        pos: usize,
        backend_label: &str,
    ) -> Result<crate::parity::ForwardTrace> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.trace_step_token_gpu(token, pos, backend_label),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.trace_step_token_gpu(token, pos, backend_label),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => {
                let _ = (token, pos, backend_label);
                Err(AppError::Gpu(
                    "wgpu chưa hỗ trợ trace_step_token_gpu".into(),
                ))
            }
        }
    }

    pub fn trace_prefill_gpu(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        d_model: usize,
        vocab: usize,
        backend_label: &str,
    ) -> Result<crate::parity::ForwardTrace> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => {
                let _ = (batch, d_model, vocab);
                s.trace_prefill_gpu(x_in, start_pos, backend_label)
            }
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => {
                let _ = (batch, d_model, vocab);
                s.trace_prefill_gpu(x_in, start_pos, backend_label)
            }
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(s) => {
                let mut logits = vec![0.0f32; vocab];
                s.prefill_and_read_logits(x_in, start_pos, batch, &mut logits)?;
                let embed = x_in[(batch - 1) * d_model..batch * d_model].to_vec();
                Ok(crate::parity::ForwardTrace {
                    embed,
                    layers: Vec::new(),
                    logits,
                    backend_label: backend_label.to_string(),
                })
            }
        }
    }

    pub fn trace_prefill_tokens_gpu(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        backend_label: &str,
    ) -> Result<crate::parity::ForwardTrace> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.trace_prefill_tokens_gpu(tokens, start_pos, backend_label),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.trace_prefill_tokens_gpu(tokens, start_pos, backend_label),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => {
                let _ = (tokens, start_pos, backend_label);
                Err(AppError::Gpu(
                    "wgpu chưa hỗ trợ trace_prefill_tokens_gpu".into(),
                ))
            }
        }
    }

    pub fn download_kv_range(
        &mut self,
        cpu_kv: &mut KvCache,
        start_pos: usize,
        count: usize,
    ) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.download_kv_range(cpu_kv, start_pos, count),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.download_kv_range(cpu_kv, start_pos, count),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(s) => s.download_kv_range(cpu_kv, start_pos, count),
        }
    }

    pub fn upload_kv_range(
        &mut self,
        cpu_kv: &KvCache,
        start_pos: usize,
        count: usize,
    ) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.upload_kv_range(cpu_kv, start_pos, count),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.upload_kv_range(cpu_kv, start_pos, count),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(s) => s.upload_kv_range(cpu_kv, start_pos, count),
        }
    }

    pub fn read_hidden_range(
        &mut self,
        start_tok: usize,
        count: usize,
        out: &mut [f32],
    ) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.read_hidden_range(start_tok, count, out),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(s) => s.read_hidden_range(start_tok, count, out),
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(s) => s.read_hidden_range(start_tok, count, out),
        }
    }

    pub fn is_cuda(&self) -> bool {
        #[cfg(feature = "gpu-cuda")]
        {
            matches!(self, Self::Cuda(_))
        }
        #[cfg(not(feature = "gpu-cuda"))]
        false
    }

    pub fn init_paged_cuda(
        model: &Model<'_>,
        pool_tokens: usize,
        max_slot_ctx: usize,
        opts: &SessionOptions,
    ) -> Result<Option<Self>> {
        #[cfg(feature = "gpu-cuda")]
        {
            let upload_output = matches!(opts.gpu_offload, crate::gpu_config::GpuOffload::All);
            let max_batch = opts.gpu_prefill_chunk.max(1);
            let n_layers = model.cfg.n_layers;
            let n_gpu_layers = match opts.gpu_offload {
                crate::gpu_config::GpuOffload::Prefill | crate::gpu_config::GpuOffload::All => {
                    n_layers
                }
                crate::gpu_config::GpuOffload::Layers(k) => {
                    if k > n_layers {
                        return Err(AppError::InvalidInput(format!(
                            "--gpu-offload layers:{k} vượt quá số lớp của model ({n_layers})"
                        )));
                    }
                    k
                }
            };
            let try_cuda = matches!(opts.gpu_backend, GpuBackend::Auto | GpuBackend::Cuda);
            if try_cuda
                && opts.kv_type != KvType::KvBits
                && opts.kv_mode == crate::kv_cache::KvMode::Strict
            {
                match crate::gpu_cuda::CudaSession::from_model_paged(
                    model,
                    n_gpu_layers,
                    upload_output,
                    pool_tokens,
                    max_slot_ctx,
                    opts.kv_type,
                    opts.kv_mode,
                    max_batch,
                    opts.rope_layout,
                    opts.gpu_adapter.as_deref(),
                ) {
                    Ok(sess) => return Ok(Some(Self::Cuda(Box::new(sess)))),
                    Err(e) => {
                        if opts.gpu_backend == GpuBackend::Cuda {
                            return Err(e);
                        }
                    }
                }
            }
        }
        let _ = (model, pool_tokens, max_slot_ctx, opts);
        Ok(None)
    }

    pub fn is_paged_kv(&self) -> bool {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.is_paged(),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(_) => false,
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => false,
        }
    }

    pub fn paged_pool_blocks(&self) -> Option<usize> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.paged_pool_blocks(),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(_) => None,
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => None,
        }
    }

    pub fn kv_bytes_used(&self) -> u64 {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.kv_bytes_used(),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(_) => 0,
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => 0,
        }
    }

    pub fn set_paged_block_table(&mut self, blocks: &[u32]) -> Result<()> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => s.set_paged_block_table(blocks),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(_) => {
                let _ = blocks;
                Err(AppError::Gpu("vulkan chưa hỗ trợ paged KV".into()))
            }
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => {
                let _ = blocks;
                Err(AppError::Gpu("wgpu chưa hỗ trợ paged KV".into()))
            }
        }
    }

    pub fn clone_paged_slot(&self, max_slot_ctx: usize) -> Result<Option<Self>> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) if s.is_paged() => Ok(Some(Self::Cuda(Box::new(
                s.clone_paged_slot(max_slot_ctx)?,
            )))),
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(_) => Ok(None),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(_) => {
                let _ = max_slot_ctx;
                Ok(None)
            }
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => {
                let _ = max_slot_ctx;
                Ok(None)
            }
        }
    }

    /// Creates a shared-weight concurrent slot when supported by the backend (`CUDA`).
    /// Returns `Ok(None)` for backends that do not yet support shared-weight cloning.
    pub fn clone_slot(&self, max_ctx: usize, opts: &SessionOptions) -> Result<Option<Self>> {
        match self {
            #[cfg(feature = "gpu-cuda")]
            Self::Cuda(s) => Ok(Some(Self::Cuda(Box::new(s.clone_slot(
                max_ctx,
                opts.kv_type,
                opts.kv_mode,
            )?)))),
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(_) => {
                let _ = (max_ctx, opts);
                Ok(None)
            }
            #[cfg(feature = "gpu-wgpu")]
            Self::Wgpu(_) => {
                let _ = (max_ctx, opts);
                Ok(None)
            }
        }
    }

    /// Runs a true GPU batched decode step across `B = 2..=16` cloned CUDA sessions.
    /// Returns `Ok(false)` when any session is non-CUDA or does not share weights.
    pub fn batch_step_tokens_gpu(
        backends: &mut [&mut Self],
        tokens: &[u32],
        positions: &[usize],
        out_logits: &mut [&mut [f32]],
    ) -> Result<bool> {
        #[cfg(feature = "gpu-cuda")]
        {
            if backends.iter().all(|b| matches!(b, Self::Cuda(_))) {
                let mut cuda_sessions: Vec<&mut crate::gpu_cuda::CudaSession> =
                    Vec::with_capacity(backends.len());
                for b in backends.iter_mut() {
                    #[allow(irrefutable_let_patterns)]
                    if let Self::Cuda(s) = b {
                        cuda_sessions.push(s.as_mut());
                    }
                }
                return crate::gpu_cuda::CudaSession::batch_step_tokens_gpu(
                    &mut cuda_sessions,
                    tokens,
                    positions,
                    out_logits,
                );
            }
        }
        let _ = (backends, tokens, positions, out_logits);
        Ok(false)
    }

    /// Runs a greedy GPU batched decode step across `B = 2..=16` cloned CUDA sessions,
    /// downloading only `B × 4` bytes of argmax token IDs.
    pub fn batch_step_tokens_gpu_argmax(
        backends: &mut [&mut Self],
        tokens: &[u32],
        positions: &[usize],
        out_argmax: &mut [u32],
    ) -> Result<bool> {
        #[cfg(feature = "gpu-cuda")]
        {
            if backends.iter().all(|b| matches!(b, Self::Cuda(_))) {
                let mut cuda_sessions: Vec<&mut crate::gpu_cuda::CudaSession> =
                    Vec::with_capacity(backends.len());
                for b in backends.iter_mut() {
                    #[allow(irrefutable_let_patterns)]
                    if let Self::Cuda(s) = b {
                        cuda_sessions.push(s.as_mut());
                    }
                }
                return crate::gpu_cuda::CudaSession::batch_step_tokens_gpu_argmax(
                    &mut cuda_sessions,
                    tokens,
                    positions,
                    out_argmax,
                );
            }
        }
        let _ = (backends, tokens, positions, out_argmax);
        Ok(false)
    }

    /// Pre-captures and instantiates Batched CUDA Graphs for `B = 2..=backends.len().min(9)`
    /// without executing any kernel on GPU. Returns the number of newly captured graphs.
    pub fn warm_batched_cuda_graphs(backends: &mut [&mut Self]) -> Result<usize> {
        #[cfg(feature = "gpu-cuda")]
        {
            if backends.iter().all(|b| matches!(b, Self::Cuda(_))) {
                let mut cuda_sessions: Vec<&mut crate::gpu_cuda::CudaSession> =
                    Vec::with_capacity(backends.len());
                for b in backends.iter_mut() {
                    #[allow(irrefutable_let_patterns)]
                    if let Self::Cuda(s) = b {
                        cuda_sessions.push(s.as_mut());
                    }
                }
                return crate::gpu_cuda::CudaSession::warm_batched_graphs(&mut cuda_sessions);
            }
        }
        let _ = backends;
        Ok(0)
    }
}
