//! Quản lý buffer trọng số GPU (`wgpu`): căn lề 4 byte cho WGSL và cắt slab theo giới hạn binding (`docs/B-v3-spec.md §5`).

use crate::error::{AppError, Result};
use crate::gguf::{GgmlType, TensorView};
use crate::gpu::device::{f32_slice_to_bytes, GpuContext};
use crate::kv_cache::KvType;
use crate::model::Model;

pub use crate::gpu_backend::{pack_rows_for_gpu, quant_block_layout, row_byte_strides, GPU_ALIGN};

/// Một dải hàng liên tiếp của ma trận trên GPU nằm trọn trong giới hạn `max_storage_buffer_binding_size`.
#[derive(Debug)]
pub struct GpuMatrixSlab {
    pub row_start: usize,
    pub row_count: usize,
    pub buffer: wgpu::Buffer,
}

/// Ma trận trọng số `[out_dim, in_dim]` đã upload lên GPU (tự chia slab nếu lớn).
#[derive(Debug)]
pub struct GpuMatrix {
    pub ty: GgmlType,
    pub in_dim: usize,
    pub out_dim: usize,
    pub row_stride_bytes: usize,
    pub slabs: Vec<GpuMatrixSlab>,
    pub total_bytes: u64,
}

impl GpuMatrix {
    /// Upload `TensorView` lên GPU theo giới hạn binding của `ctx`.
    pub fn upload(ctx: &GpuContext, label: &str, view: &TensorView<'_>) -> Result<Self> {
        Self::upload_with_limit(ctx, label, view, ctx.info.max_binding_size as usize)
    }

    /// Upload `TensorView` với trần `max_binding_bytes` chỉ định (dùng được cho test cắt slab).
    pub fn upload_with_limit(
        ctx: &GpuContext,
        label: &str,
        view: &TensorView<'_>,
        max_binding_bytes: usize,
    ) -> Result<Self> {
        let in_dim = view.row_elems();
        let out_dim = view.rows();
        let (cpu_row, gpu_row) = row_byte_strides(view.ty, in_dim)?;

        if max_binding_bytes < gpu_row {
            return Err(AppError::Gpu(format!(
                "{label}: 1 hàng trọng số ({gpu_row} B) vượt quá max_storage_buffer_binding_size ({max_binding_bytes} B)"
            )));
        }

        let max_rows_per_slab = (max_binding_bytes / gpu_row).max(1);
        let raw_all = view.data;
        let expected_cpu = out_dim * cpu_row;
        if raw_all.len() < expected_cpu {
            return Err(AppError::bad_gguf(format!(
                "{label}: dữ liệu thiếu ({} < {expected_cpu})",
                raw_all.len()
            )));
        }

        let mut slabs = Vec::new();
        let mut total_bytes = 0u64;
        let mut row_start = 0usize;
        while row_start < out_dim {
            let row_count = (out_dim - row_start).min(max_rows_per_slab);
            let src_off = row_start * cpu_row;
            let src_end = src_off + row_count * cpu_row;
            let packed = pack_rows_for_gpu(view.ty, in_dim, &raw_all[src_off..src_end], row_count)?;

            let buf_label = format!("{label}[{row_start}..{}]", row_start + row_count);
            let buffer = create_storage_buffer_from_bytes(ctx, &buf_label, &packed);
            total_bytes += packed.len() as u64;
            slabs.push(GpuMatrixSlab {
                row_start,
                row_count,
                buffer,
            });
            row_start += row_count;
        }

        Ok(Self {
            ty: view.ty,
            in_dim,
            out_dim,
            row_stride_bytes: gpu_row,
            slabs,
            total_bytes,
        })
    }

    /// Upload nhiều `TensorView` nối tiếp theo chiều hàng (cùng `ty` và `in_dim`) thành 1 `GpuMatrix`.
    pub fn upload_fused(ctx: &GpuContext, label: &str, views: &[&TensorView<'_>]) -> Result<Self> {
        Self::upload_fused_with_limit(ctx, label, views, ctx.info.max_binding_size as usize)
    }

    /// Upload nối tiếp nhiều `TensorView` với trần `max_binding_bytes` chỉ định (0 `unsafe`).
    pub fn upload_fused_with_limit(
        ctx: &GpuContext,
        label: &str,
        views: &[&TensorView<'_>],
        max_binding_bytes: usize,
    ) -> Result<Self> {
        if views.is_empty() {
            return Err(AppError::Gpu(format!(
                "{label}: upload_fused cần ít nhất 1 tensor"
            )));
        }
        let ty = views[0].ty;
        let in_dim = views[0].row_elems();
        let (cpu_row, gpu_row) = row_byte_strides(ty, in_dim)?;
        let mut out_dim = 0usize;
        for v in views {
            if v.ty != ty {
                return Err(AppError::Gpu(format!(
                    "{label}: upload_fused không hỗ trợ trộn kiểu {} và {}",
                    ty.label(),
                    v.ty.label()
                )));
            }
            if v.row_elems() != in_dim {
                return Err(AppError::ShapeMismatch {
                    tensor: format!("{label}.fused"),
                    expected: vec![in_dim],
                    got: vec![v.row_elems()],
                });
            }
            let want = v
                .rows()
                .checked_mul(cpu_row)
                .ok_or_else(|| AppError::bad_gguf(format!("{label}: tràn kích thước")))?;
            if v.data.len() < want {
                return Err(AppError::bad_gguf(format!(
                    "{label}: {} thiếu dữ liệu ({} < {want})",
                    v.name,
                    v.data.len()
                )));
            }
            out_dim += v.rows();
        }
        if max_binding_bytes < gpu_row {
            return Err(AppError::Gpu(format!(
                "{label}: 1 hàng trọng số ({gpu_row} B) vượt quá max_storage_buffer_binding_size ({max_binding_bytes} B)"
            )));
        }

        let max_rows_per_slab = (max_binding_bytes / gpu_row).max(1);
        let mut slabs = Vec::new();
        let mut total_bytes = 0u64;
        let mut slab_bytes = Vec::<u8>::new();
        let mut cur_slab_start = 0usize;
        let mut cur_slab_rows = 0usize;
        let mut global_row = 0usize;

        for v in views {
            let mut v_row = 0usize;
            while v_row < v.rows() {
                let space = max_rows_per_slab - cur_slab_rows;
                let take = (v.rows() - v_row).min(space);
                let src_off = v_row * cpu_row;
                let src_end = src_off + take * cpu_row;
                let chunk = pack_rows_for_gpu(ty, in_dim, &v.data[src_off..src_end], take)?;
                slab_bytes.extend_from_slice(&chunk);
                cur_slab_rows += take;
                v_row += take;
                global_row += take;

                if cur_slab_rows == max_rows_per_slab {
                    let buf_label = format!("{label}[{cur_slab_start}..{}]", global_row);
                    let buffer = create_storage_buffer_from_bytes(ctx, &buf_label, &slab_bytes);
                    total_bytes += slab_bytes.len() as u64;
                    slabs.push(GpuMatrixSlab {
                        row_start: cur_slab_start,
                        row_count: cur_slab_rows,
                        buffer,
                    });
                    slab_bytes.clear();
                    cur_slab_start = global_row;
                    cur_slab_rows = 0;
                }
            }
        }
        if cur_slab_rows > 0 {
            let buf_label = format!("{label}[{cur_slab_start}..{global_row}]");
            let buffer = create_storage_buffer_from_bytes(ctx, &buf_label, &slab_bytes);
            total_bytes += slab_bytes.len() as u64;
            slabs.push(GpuMatrixSlab {
                row_start: cur_slab_start,
                row_count: cur_slab_rows,
                buffer,
            });
        }

        Ok(Self {
            ty,
            in_dim,
            out_dim,
            row_stride_bytes: gpu_row,
            slabs,
            total_bytes,
        })
    }
}

/// Tạo buffer GPU với cờ `STORAGE | COPY_DST` và chép byte qua hàng đợi (không `unsafe`).
pub fn create_storage_buffer_from_bytes(
    ctx: &GpuContext,
    label: &str,
    bytes: &[u8],
) -> wgpu::Buffer {
    let padded_len = (bytes.len().max(GPU_ALIGN)).div_ceil(GPU_ALIGN) * GPU_ALIGN;
    let buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: padded_len as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    if bytes.len() == padded_len {
        ctx.queue.write_buffer(&buf, 0, bytes);
    } else {
        let mut tmp = vec![0u8; padded_len];
        tmp[..bytes.len()].copy_from_slice(bytes);
        ctx.queue.write_buffer(&buf, 0, &tmp);
    }
    buf
}

/// Upload vector `f32` lên GPU storage buffer.
pub fn upload_f32_vector(ctx: &GpuContext, label: &str, vals: &[f32]) -> wgpu::Buffer {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(vals));
    f32_slice_to_bytes(vals, &mut bytes);
    create_storage_buffer_from_bytes(ctx, label, &bytes)
}

/// Nhóm ma trận Q/K/V trên GPU (gộp khi cùng `GgmlType` để giảm kernel dispatch).
#[derive(Debug)]
pub enum GpuQkvWeights {
    FusedQkv(GpuMatrix),
    FusedQkSplitV {
        qk: GpuMatrix,
        v: GpuMatrix,
    },
    Split {
        q: GpuMatrix,
        k: GpuMatrix,
        v: GpuMatrix,
    },
}

impl GpuQkvWeights {
    pub fn total_bytes(&self) -> u64 {
        match self {
            Self::FusedQkv(m) => m.total_bytes,
            Self::FusedQkSplitV { qk, v } => qk.total_bytes + v.total_bytes,
            Self::Split { q, k, v } => q.total_bytes + k.total_bytes + v.total_bytes,
        }
    }

    pub fn slab_count(&self) -> usize {
        match self {
            Self::FusedQkv(m) => m.slabs.len(),
            Self::FusedQkSplitV { qk, v } => qk.slabs.len() + v.slabs.len(),
            Self::Split { q, k, v } => q.slabs.len() + k.slabs.len() + v.slabs.len(),
        }
    }
}

/// Nhóm ma trận FFN Gate + Up trên GPU (gộp thành `ffn_gate_up` khi cùng `GgmlType`).
#[derive(Debug)]
pub enum GpuFfnUpWeights {
    Fused(GpuMatrix),
    Split { gate: GpuMatrix, up: GpuMatrix },
}

impl GpuFfnUpWeights {
    pub fn total_bytes(&self) -> u64 {
        match self {
            Self::Fused(m) => m.total_bytes,
            Self::Split { gate, up } => gate.total_bytes + up.total_bytes,
        }
    }

    pub fn slab_count(&self) -> usize {
        match self {
            Self::Fused(m) => m.slabs.len(),
            Self::Split { gate, up } => gate.slabs.len() + up.slabs.len(),
        }
    }
}

/// Trọng số một lớp decoder trên GPU.
#[derive(Debug)]
pub struct GpuLayerWeights {
    pub attn_norm: wgpu::Buffer,
    pub q_norm: Option<wgpu::Buffer>,
    pub k_norm: Option<wgpu::Buffer>,
    pub ffn_norm: wgpu::Buffer,
    pub qkv: GpuQkvWeights,
    pub attn_out: GpuMatrix,
    pub ffn_gate_up: GpuFfnUpWeights,
    pub ffn_down: GpuMatrix,
}

/// Tập trọng số mô hình đã đưa lên VRAM (`n_gpu_layers` lớp đầu, cộng `output` nếu Full-GPU).
#[derive(Debug)]
pub struct GpuModel {
    pub layers: Vec<GpuLayerWeights>,
    pub output_norm: Option<wgpu::Buffer>,
    pub output: Option<GpuMatrix>,
    pub total_vram_bytes: u64,
}

impl GpuModel {
    /// Upload `n_gpu_layers` lớp đầu (từ 0) lên GPU. Trong Hybrid mode (`Prefill`), `upload_output = false`
    /// để tránh tốn VRAM cho bảng logits lớn khi `lm_head` chạy 1 lần trên CPU.
    pub fn upload(
        ctx: &GpuContext,
        model: &Model<'_>,
        n_gpu_layers: usize,
        upload_output: bool,
    ) -> Result<Self> {
        let take_layers = n_gpu_layers.min(model.w.layers.len());
        let mut layers = Vec::with_capacity(take_layers);
        let mut total_vram_bytes = 0u64;

        for (i, lw) in model.w.layers.iter().take(take_layers).enumerate() {
            let attn_norm = upload_f32_vector(ctx, &format!("blk.{i}.attn_norm"), &lw.attn_norm);
            total_vram_bytes += (lw.attn_norm.len() * std::mem::size_of::<f32>()) as u64;

            let q_norm = lw.attn_q_norm.as_ref().map(|v| {
                total_vram_bytes += (v.len() * std::mem::size_of::<f32>()) as u64;
                upload_f32_vector(ctx, &format!("blk.{i}.attn_q_norm"), v)
            });
            let k_norm = lw.attn_k_norm.as_ref().map(|v| {
                total_vram_bytes += (v.len() * std::mem::size_of::<f32>()) as u64;
                upload_f32_vector(ctx, &format!("blk.{i}.attn_k_norm"), v)
            });

            let ffn_norm = upload_f32_vector(ctx, &format!("blk.{i}.ffn_norm"), &lw.ffn_norm);
            total_vram_bytes += (lw.ffn_norm.len() * std::mem::size_of::<f32>()) as u64;

            let qkv_total_rows = lw.attn_q.rows() + 2 * lw.attn_k.rows();
            let fits_qkv_stride =
                qkv_total_rows < (u16::MAX as usize) && model.cfg.head_dim < 65536;
            let qkv = if fits_qkv_stride
                && lw.attn_q.ty == lw.attn_k.ty
                && lw.attn_q.ty == lw.attn_v.ty
            {
                GpuQkvWeights::FusedQkv(GpuMatrix::upload_fused(
                    ctx,
                    &format!("blk.{i}.attn_qkv"),
                    &[&lw.attn_q, &lw.attn_k, &lw.attn_v],
                )?)
            } else if fits_qkv_stride && lw.attn_q.ty == lw.attn_k.ty {
                GpuQkvWeights::FusedQkSplitV {
                    qk: GpuMatrix::upload_fused(
                        ctx,
                        &format!("blk.{i}.attn_qk"),
                        &[&lw.attn_q, &lw.attn_k],
                    )?,
                    v: GpuMatrix::upload(ctx, &format!("blk.{i}.attn_v"), &lw.attn_v)?,
                }
            } else {
                GpuQkvWeights::Split {
                    q: GpuMatrix::upload(ctx, &format!("blk.{i}.attn_q"), &lw.attn_q)?,
                    k: GpuMatrix::upload(ctx, &format!("blk.{i}.attn_k"), &lw.attn_k)?,
                    v: GpuMatrix::upload(ctx, &format!("blk.{i}.attn_v"), &lw.attn_v)?,
                }
            };
            let attn_out = GpuMatrix::upload(ctx, &format!("blk.{i}.attn_output"), &lw.attn_out)?;
            let ffn_gate_up = if lw.ffn_gate.ty == lw.ffn_up.ty {
                GpuFfnUpWeights::Fused(GpuMatrix::upload_fused(
                    ctx,
                    &format!("blk.{i}.ffn_gate_up"),
                    &[&lw.ffn_gate, &lw.ffn_up],
                )?)
            } else {
                GpuFfnUpWeights::Split {
                    gate: GpuMatrix::upload(ctx, &format!("blk.{i}.ffn_gate"), &lw.ffn_gate)?,
                    up: GpuMatrix::upload(ctx, &format!("blk.{i}.ffn_up"), &lw.ffn_up)?,
                }
            };
            let ffn_down = GpuMatrix::upload(ctx, &format!("blk.{i}.ffn_down"), &lw.ffn_down)?;

            total_vram_bytes += qkv.total_bytes()
                + attn_out.total_bytes
                + ffn_gate_up.total_bytes()
                + ffn_down.total_bytes;

            layers.push(GpuLayerWeights {
                attn_norm,
                q_norm,
                k_norm,
                ffn_norm,
                qkv,
                attn_out,
                ffn_gate_up,
                ffn_down,
            });
        }

        let (output_norm, output) = if upload_output {
            let onorm = upload_f32_vector(ctx, "output_norm", &model.w.output_norm);
            total_vram_bytes += (model.w.output_norm.len() * std::mem::size_of::<f32>()) as u64;
            let omat = GpuMatrix::upload(ctx, "output", &model.w.output)?;
            total_vram_bytes += omat.total_bytes;
            (Some(onorm), Some(omat))
        } else {
            (None, None)
        };

        ctx.poll_wait()?;
        Ok(Self {
            layers,
            output_norm,
            output,
            total_vram_bytes,
        })
    }

    /// Ước lượng VRAM cần thiết cho trọng số + KV cache (dùng cho `engine inspect --gpu`).
    pub fn estimate_vram_bytes(
        model: &Model<'_>,
        n_gpu_layers: usize,
        upload_output: bool,
        kv_type: KvType,
        max_ctx: usize,
    ) -> Result<u64> {
        crate::gpu_backend::estimate_vram_bytes(
            model,
            n_gpu_layers,
            upload_output,
            kv_type,
            max_ctx,
        )
    }
}
