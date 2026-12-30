//! Đóng gói & upload trọng số model từ GGUF/CPU sang `VkArenaAllocator` (`docs/B-v7-spec.md`).

use std::sync::Arc;

use ash::vk;

use crate::error::{AppError, Result};
use crate::gguf::{GgmlType, TensorView};
use crate::gpu_backend::{
    f32_slice_to_bytes, pack_rows_for_gpu, quant_block_layout, row_byte_strides, GPU_ALIGN,
};
use crate::gpu_vk::memory::{VkAllocatedBuffer, VkArenaAllocator};
use crate::model::Model;

const U32_BYTES: usize = std::mem::size_of::<u32>();

fn pack_uvec4_group8_blocks(
    src: &[u8],
    n_rows: usize,
    cpu_row: usize,
    gpu_row: usize,
    cpu_blk: usize,
    n_blocks_per_row: usize,
) -> Vec<u8> {
    let q_bytes = cpu_blk - 2;
    let group_header_bytes = 16; // 8 × f16 scales (0-padded cho phần dư)
    let group_bytes = group_header_bytes + 8 * q_bytes;
    let n_groups = n_blocks_per_row / 8;
    let rem = n_blocks_per_row % 8;
    let mut dst = vec![0u8; n_rows * gpu_row];

    for (src_r, dst_r) in src.chunks_exact(cpu_row).zip(dst.chunks_exact_mut(gpu_row)) {
        for g in 0..n_groups {
            let g_dst = &mut dst_r[g * group_bytes..(g + 1) * group_bytes];
            for s in 0..8 {
                let s_blk = &src_r[(g * 8 + s) * cpu_blk..(g * 8 + s + 1) * cpu_blk];
                g_dst[s * 2..s * 2 + 2].copy_from_slice(&s_blk[0..2]);
                let q_off = group_header_bytes + s * q_bytes;
                g_dst[q_off..q_off + q_bytes].copy_from_slice(&s_blk[2..]);
            }
        }
        if rem > 0 {
            let t_dst = &mut dst_r[n_groups * group_bytes..];
            for s in 0..rem {
                let s_blk = &src_r[(n_groups * 8 + s) * cpu_blk..(n_groups * 8 + s + 1) * cpu_blk];
                t_dst[s * 2..s * 2 + 2].copy_from_slice(&s_blk[0..2]);
                let q_off = group_header_bytes + s * q_bytes;
                t_dst[q_off..q_off + q_bytes].copy_from_slice(&s_blk[2..]);
            }
        }
    }
    dst
}

fn pack_uvec4_group8_q5_0(
    src: &[u8],
    n_rows: usize,
    cpu_row: usize,
    gpu_row: usize,
    n_blocks_per_row: usize,
) -> Vec<u8> {
    const CPU_BLK: usize = 22;
    const HDR_D_BYTES: usize = 16; // 8 × f16 scales
    const HDR_QH_BYTES: usize = 32; // 8 × u32 qh
    const HDR_BYTES: usize = HDR_D_BYTES + HDR_QH_BYTES; // 48 B = 3 uvec4
    const Q_BYTES: usize = 16; // 1 uvec4 qs/block
    const GROUP_BYTES: usize = HDR_BYTES + 8 * Q_BYTES; // 176 B = 11 uvec4
    let n_groups = n_blocks_per_row / 8;
    let rem = n_blocks_per_row % 8;
    let mut dst = vec![0u8; n_rows * gpu_row];

    for (src_r, dst_r) in src.chunks_exact(cpu_row).zip(dst.chunks_exact_mut(gpu_row)) {
        for g in 0..n_groups {
            let g_dst = &mut dst_r[g * GROUP_BYTES..(g + 1) * GROUP_BYTES];
            for s in 0..8 {
                let s_blk = &src_r[(g * 8 + s) * CPU_BLK..(g * 8 + s + 1) * CPU_BLK];
                g_dst[s * 2..s * 2 + 2].copy_from_slice(&s_blk[0..2]);
                g_dst[HDR_D_BYTES + s * 4..HDR_D_BYTES + s * 4 + 4].copy_from_slice(&s_blk[2..6]);
                let q_off = HDR_BYTES + s * Q_BYTES;
                g_dst[q_off..q_off + Q_BYTES].copy_from_slice(&s_blk[6..22]);
            }
        }
        if rem > 0 {
            let t_dst = &mut dst_r[n_groups * GROUP_BYTES..];
            for s in 0..rem {
                let s_blk = &src_r[(n_groups * 8 + s) * CPU_BLK..(n_groups * 8 + s + 1) * CPU_BLK];
                t_dst[s * 2..s * 2 + 2].copy_from_slice(&s_blk[0..2]);
                t_dst[HDR_D_BYTES + s * 4..HDR_D_BYTES + s * 4 + 4].copy_from_slice(&s_blk[2..6]);
                let q_off = HDR_BYTES + s * Q_BYTES;
                t_dst[q_off..q_off + Q_BYTES].copy_from_slice(&s_blk[6..22]);
            }
        }
    }
    dst
}

fn pack_uvec4_q6_k(
    src: &[u8],
    n_rows: usize,
    cpu_row: usize,
    gpu_row: usize,
    n_blocks_per_row: usize,
) -> Vec<u8> {
    const CPU_BLK: usize = 210;
    const BODY_BYTES: usize = 208; // ql 128B + qh 64B + sc 16B = 13 × uvec4
    const HDR_BYTES: usize = 16; // 8 × f16 d scales (0-padded cho phần dư)
    const GROUP_BYTES: usize = HDR_BYTES + 8 * BODY_BYTES; // 105 × uvec4 = 1680 B (0 byte rác)
    let n_groups = n_blocks_per_row / 8;
    let rem = n_blocks_per_row % 8;
    let mut dst = vec![0u8; n_rows * gpu_row];

    for (src_r, dst_r) in src.chunks_exact(cpu_row).zip(dst.chunks_exact_mut(gpu_row)) {
        for g in 0..n_groups {
            let g_dst = &mut dst_r[g * GROUP_BYTES..(g + 1) * GROUP_BYTES];
            for s in 0..8 {
                let s_blk = &src_r[(g * 8 + s) * CPU_BLK..(g * 8 + s + 1) * CPU_BLK];
                g_dst[s * 2..s * 2 + 2].copy_from_slice(&s_blk[208..210]);
                let b_off = HDR_BYTES + s * BODY_BYTES;
                g_dst[b_off..b_off + BODY_BYTES].copy_from_slice(&s_blk[0..BODY_BYTES]);
            }
        }
        if rem > 0 {
            let t_dst = &mut dst_r[n_groups * GROUP_BYTES..];
            for s in 0..rem {
                let s_blk = &src_r[(n_groups * 8 + s) * CPU_BLK..(n_groups * 8 + s + 1) * CPU_BLK];
                t_dst[s * 2..s * 2 + 2].copy_from_slice(&s_blk[208..210]);
                let b_off = HDR_BYTES + s * BODY_BYTES;
                t_dst[b_off..b_off + BODY_BYTES].copy_from_slice(&s_blk[0..BODY_BYTES]);
            }
        }
    }
    dst
}

/// Kích thước hàng (CPU, Vulkan VRAM) với đóng gói căn lề 16-byte (`uvec4`):
/// - `Q8_0` (`272 B / 256 pt`), `Q4_0`/`IQ4_NL` (`144 B / 256 pt`), `Q5_0` (`176 B / 256 pt`)
/// - `Q6_K` (`105 × uvec4 = 1680 B / 8 blocks`, tail `1 + rem × 13` `uvec4`, 0 byte rác)
pub fn vk_row_byte_strides(ty: GgmlType, in_dim: usize) -> Result<(usize, usize)> {
    match ty {
        GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Iq4Nl => {
            let (blk_elems, cpu_blk, _) = quant_block_layout(ty)?;
            if in_dim == 0 || !in_dim.is_multiple_of(blk_elems) {
                return Err(AppError::bad_gguf(format!(
                    "tensor kiểu {}: in_dim={in_dim} không chia hết cho kích thước khối {blk_elems}",
                    ty.label()
                )));
            }
            let n_blocks = in_dim / blk_elems;
            let n_groups = n_blocks / 8;
            let rem = n_blocks % 8;
            let blk_q_words = if ty == GgmlType::Q8_0 { 8usize } else { 4usize };
            let group_words = 4 + 8 * blk_q_words;
            let tail_words = if rem > 0 { 4 + rem * blk_q_words } else { 0 };
            let cpu_row = n_blocks * cpu_blk;
            let gpu_row =
                ((n_groups * group_words + tail_words) * U32_BYTES).div_ceil(GPU_ALIGN) * GPU_ALIGN;
            Ok((cpu_row, gpu_row))
        }
        GgmlType::Q5_0 => {
            let (blk_elems, cpu_blk, _) = quant_block_layout(ty)?;
            if in_dim == 0 || !in_dim.is_multiple_of(blk_elems) {
                return Err(AppError::bad_gguf(format!(
                    "tensor kiểu {}: in_dim={in_dim} không chia hết cho kích thước khối {blk_elems}",
                    ty.label()
                )));
            }
            let n_blocks = in_dim / blk_elems;
            let n_groups = n_blocks / 8;
            let rem = n_blocks % 8;
            let tail_v4 = if rem > 0 { 3 + rem } else { 0 };
            let cpu_row = n_blocks * cpu_blk;
            let gpu_row = (n_groups * 11 + tail_v4) * 16;
            Ok((cpu_row, gpu_row))
        }
        GgmlType::Q6_K => {
            let (blk_elems, cpu_blk, _) = quant_block_layout(ty)?;
            if in_dim == 0 || !in_dim.is_multiple_of(blk_elems) {
                return Err(AppError::bad_gguf(format!(
                    "tensor kiểu {}: in_dim={in_dim} không chia hết cho kích thước khối {blk_elems}",
                    ty.label()
                )));
            }
            let n_blocks = in_dim / blk_elems;
            let n_groups = n_blocks / 8;
            let rem = n_blocks % 8;
            let tail_v4 = if rem > 0 { 1 + rem * 13 } else { 0 };
            let gpu_row = (n_groups * 105 + tail_v4) * 16;
            Ok((n_blocks * cpu_blk, gpu_row))
        }
        _ => row_byte_strides(ty, in_dim),
    }
}

/// Đóng gói `n_rows` hàng từ GGUF/CPU sang layout Vulkan (`uvec4`-aligned nhóm 8 khối cho `Q8_0`/`Q4_0`/`IQ4_NL`/`Q5_0`, 0 `unsafe`).
pub fn pack_rows_for_vk(ty: GgmlType, in_dim: usize, src: &[u8], n_rows: usize) -> Result<Vec<u8>> {
    match ty {
        GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Iq4Nl => {
            let (blk_elems, cpu_blk, _) = quant_block_layout(ty)?;
            let (cpu_row, gpu_row) = vk_row_byte_strides(ty, in_dim)?;
            let want_src = n_rows
                .checked_mul(cpu_row)
                .ok_or_else(|| AppError::bad_gguf("tràn kích thước buffer trọng số"))?;
            if src.len() != want_src {
                return Err(AppError::Gpu(format!(
                    "pack_rows_for_vk ({}): nhận {} byte, cần {want_src} byte ({n_rows}×{cpu_row})",
                    ty.label(),
                    src.len()
                )));
            }
            Ok(pack_uvec4_group8_blocks(
                src,
                n_rows,
                cpu_row,
                gpu_row,
                cpu_blk,
                in_dim / blk_elems,
            ))
        }
        GgmlType::Q5_0 => {
            let (blk_elems, _, _) = quant_block_layout(ty)?;
            let (cpu_row, gpu_row) = vk_row_byte_strides(ty, in_dim)?;
            let want_src = n_rows
                .checked_mul(cpu_row)
                .ok_or_else(|| AppError::bad_gguf("tràn kích thước buffer trọng số"))?;
            if src.len() != want_src {
                return Err(AppError::Gpu(format!(
                    "pack_rows_for_vk ({}): nhận {} byte, cần {want_src} byte ({n_rows}×{cpu_row})",
                    ty.label(),
                    src.len()
                )));
            }
            Ok(pack_uvec4_group8_q5_0(
                src,
                n_rows,
                cpu_row,
                gpu_row,
                in_dim / blk_elems,
            ))
        }
        GgmlType::Q6_K => {
            let (blk_elems, _, _) = quant_block_layout(ty)?;
            let (cpu_row, gpu_row) = vk_row_byte_strides(ty, in_dim)?;
            let want_src = n_rows
                .checked_mul(cpu_row)
                .ok_or_else(|| AppError::bad_gguf("tràn kích thước buffer trọng số"))?;
            if src.len() != want_src {
                return Err(AppError::Gpu(format!(
                    "pack_rows_for_vk ({}): nhận {} byte, cần {want_src} byte ({n_rows}×{cpu_row})",
                    ty.label(),
                    src.len()
                )));
            }
            Ok(pack_uvec4_q6_k(
                src,
                n_rows,
                cpu_row,
                gpu_row,
                in_dim / blk_elems,
            ))
        }
        _ => pack_rows_for_gpu(ty, in_dim, src, n_rows),
    }
}

/// Một lát hàng của ma trận trọng số nằm gọn trong `max_storage_buffer_range`.
#[derive(Debug)]
pub struct VkMatrixSlab {
    pub row_start: usize,
    pub row_count: usize,
    pub buffer: VkAllocatedBuffer,
}

/// Ma trận trọng số `[out_dim, in_dim]` đã upload lên Vulkan VRAM.
#[derive(Debug)]
pub struct VkMatrix {
    pub ty: GgmlType,
    pub in_dim: usize,
    pub out_dim: usize,
    pub row_stride_bytes: usize,
    pub slabs: Vec<VkMatrixSlab>,
    pub total_bytes: u64,
}

impl VkMatrix {
    /// Upload 1 `TensorView` lên VRAM theo trần binding `max_storage_buffer_range`.
    pub fn upload(
        arena: &Arc<VkArenaAllocator>,
        view: &TensorView<'_>,
        max_range: usize,
    ) -> Result<Self> {
        let in_dim = view.row_elems();
        let out_dim = view.rows();
        let (cpu_row, gpu_row) = vk_row_byte_strides(view.ty, in_dim)?;
        if max_range < gpu_row {
            return Err(AppError::Gpu(format!(
                "{}: 1 hàng ({gpu_row} B) vượt quá max_storage_buffer_range ({max_range} B)",
                view.name
            )));
        }
        let max_rows_per_slab = (max_range / gpu_row).max(1);
        let raw_all = view.data;
        let expected_cpu = out_dim * cpu_row;
        if raw_all.len() < expected_cpu {
            return Err(AppError::bad_gguf(format!(
                "{}: dữ liệu thiếu ({} < {expected_cpu})",
                view.name,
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
            let packed = pack_rows_for_vk(view.ty, in_dim, &raw_all[src_off..src_end], row_count)?;
            let buffer = arena.create_storage_from_bytes(&packed, vk::BufferUsageFlags::empty())?;
            total_bytes += packed.len() as u64;
            slabs.push(VkMatrixSlab {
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

    /// Upload nối tiếp nhiều `TensorView` cùng `(ty, in_dim)` thành 1 `VkMatrix`.
    pub fn upload_fused(
        arena: &Arc<VkArenaAllocator>,
        label: &str,
        views: &[&TensorView<'_>],
        max_range: usize,
    ) -> Result<Self> {
        if views.is_empty() {
            return Err(AppError::Gpu(format!(
                "{label}: upload_fused cần ít nhất 1 tensor"
            )));
        }
        let ty = views[0].ty;
        let in_dim = views[0].row_elems();
        let (cpu_row, gpu_row) = vk_row_byte_strides(ty, in_dim)?;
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
        if max_range < gpu_row {
            return Err(AppError::Gpu(format!(
                "{label}: 1 hàng ({gpu_row} B) vượt quá max_storage_buffer_range ({max_range} B)"
            )));
        }

        let max_rows_per_slab = (max_range / gpu_row).max(1);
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
                let chunk = pack_rows_for_vk(ty, in_dim, &v.data[src_off..src_end], take)?;
                slab_bytes.extend_from_slice(&chunk);
                cur_slab_rows += take;
                v_row += take;
                global_row += take;

                if cur_slab_rows == max_rows_per_slab {
                    let buffer = arena
                        .create_storage_from_bytes(&slab_bytes, vk::BufferUsageFlags::empty())?;
                    total_bytes += slab_bytes.len() as u64;
                    slabs.push(VkMatrixSlab {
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
            let buffer =
                arena.create_storage_from_bytes(&slab_bytes, vk::BufferUsageFlags::empty())?;
            total_bytes += slab_bytes.len() as u64;
            slabs.push(VkMatrixSlab {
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

pub fn upload_f32_vector(arena: &Arc<VkArenaAllocator>, vals: &[f32]) -> Result<VkAllocatedBuffer> {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(vals));
    f32_slice_to_bytes(vals, &mut bytes);
    arena.create_storage_from_bytes(&bytes, vk::BufferUsageFlags::empty())
}

/// Nhóm ma trận Q/K/V của 1 lớp trên Vulkan.
#[derive(Debug)]
pub enum VkQkvWeights {
    FusedQkv(VkMatrix),
    FusedQkSplitV {
        qk: VkMatrix,
        v: VkMatrix,
    },
    Split {
        q: VkMatrix,
        k: VkMatrix,
        v: VkMatrix,
    },
}

impl VkQkvWeights {
    pub fn total_bytes(&self) -> u64 {
        match self {
            Self::FusedQkv(m) => m.total_bytes,
            Self::FusedQkSplitV { qk, v } => qk.total_bytes + v.total_bytes,
            Self::Split { q, k, v } => q.total_bytes + k.total_bytes + v.total_bytes,
        }
    }
}

/// Nhóm ma trận Gate + Up của 1 lớp trên Vulkan.
#[derive(Debug)]
pub enum VkFfnUpWeights {
    Fused(VkMatrix),
    Split { gate: VkMatrix, up: VkMatrix },
}

impl VkFfnUpWeights {
    pub fn total_bytes(&self) -> u64 {
        match self {
            Self::Fused(m) => m.total_bytes,
            Self::Split { gate, up } => gate.total_bytes + up.total_bytes,
        }
    }
}

/// Trọng số 1 tầng transformer trên Vulkan.
#[derive(Debug)]
pub struct VkLayerWeights {
    pub attn_norm: VkAllocatedBuffer,
    pub q_norm: Option<VkAllocatedBuffer>,
    pub k_norm: Option<VkAllocatedBuffer>,
    pub ffn_norm: VkAllocatedBuffer,
    pub qkv: VkQkvWeights,
    pub attn_out: VkMatrix,
    pub ffn_gate_up: VkFfnUpWeights,
    pub ffn_down: VkMatrix,
}

/// Tập trọng số model đã đưa lên Vulkan VRAM (`n_gpu_layers` lớp đầu + `output` tuỳ chọn).
#[derive(Debug)]
pub struct VkModel {
    pub layers: Vec<VkLayerWeights>,
    pub output_norm: Option<VkAllocatedBuffer>,
    pub output: Option<VkMatrix>,
    pub token_embd_tied_to_output: bool,
    pub total_vram_bytes: u64,
}

impl VkModel {
    pub fn upload(
        arena: &Arc<VkArenaAllocator>,
        model: &Model<'_>,
        n_gpu_layers: usize,
        upload_output: bool,
        max_storage_range: u64,
    ) -> Result<Self> {
        let max_range = max_storage_range.min(1024 * 1024 * 1024) as usize;
        let take_layers = n_gpu_layers.min(model.w.layers.len());
        let mut layers = Vec::with_capacity(take_layers);
        let mut total_vram_bytes = 0u64;

        let f32_bytes = std::mem::size_of::<f32>();
        for (i, lw) in model.w.layers.iter().take(take_layers).enumerate() {
            let attn_norm = upload_f32_vector(arena, &lw.attn_norm)?;
            total_vram_bytes += (lw.attn_norm.len() * f32_bytes) as u64;

            let q_norm = match &lw.attn_q_norm {
                Some(v) => {
                    total_vram_bytes += (v.len() * f32_bytes) as u64;
                    Some(upload_f32_vector(arena, v)?)
                }
                None => None,
            };
            let k_norm = match &lw.attn_k_norm {
                Some(v) => {
                    total_vram_bytes += (v.len() * f32_bytes) as u64;
                    Some(upload_f32_vector(arena, v)?)
                }
                None => None,
            };

            let ffn_norm = upload_f32_vector(arena, &lw.ffn_norm)?;
            total_vram_bytes += (lw.ffn_norm.len() * f32_bytes) as u64;

            let qkv_total_rows = lw.attn_q.rows() + 2 * lw.attn_k.rows();
            let fits_qkv_stride =
                qkv_total_rows < (u16::MAX as usize) && model.cfg.head_dim < 65536;
            let qkv = if fits_qkv_stride
                && lw.attn_q.ty == lw.attn_k.ty
                && lw.attn_q.ty == lw.attn_v.ty
            {
                VkQkvWeights::FusedQkv(VkMatrix::upload_fused(
                    arena,
                    &format!("blk.{i}.attn_qkv"),
                    &[&lw.attn_q, &lw.attn_k, &lw.attn_v],
                    max_range,
                )?)
            } else if fits_qkv_stride && lw.attn_q.ty == lw.attn_k.ty {
                VkQkvWeights::FusedQkSplitV {
                    qk: VkMatrix::upload_fused(
                        arena,
                        &format!("blk.{i}.attn_qk"),
                        &[&lw.attn_q, &lw.attn_k],
                        max_range,
                    )?,
                    v: VkMatrix::upload(arena, &lw.attn_v, max_range)?,
                }
            } else {
                VkQkvWeights::Split {
                    q: VkMatrix::upload(arena, &lw.attn_q, max_range)?,
                    k: VkMatrix::upload(arena, &lw.attn_k, max_range)?,
                    v: VkMatrix::upload(arena, &lw.attn_v, max_range)?,
                }
            };
            let attn_out = VkMatrix::upload(arena, &lw.attn_out, max_range)?;
            let ffn_gate_up = if lw.ffn_gate.ty == lw.ffn_up.ty {
                VkFfnUpWeights::Fused(VkMatrix::upload_fused(
                    arena,
                    &format!("blk.{i}.ffn_gate_up"),
                    &[&lw.ffn_gate, &lw.ffn_up],
                    max_range,
                )?)
            } else {
                VkFfnUpWeights::Split {
                    gate: VkMatrix::upload(arena, &lw.ffn_gate, max_range)?,
                    up: VkMatrix::upload(arena, &lw.ffn_up, max_range)?,
                }
            };
            let ffn_down = VkMatrix::upload(arena, &lw.ffn_down, max_range)?;

            total_vram_bytes += qkv.total_bytes()
                + attn_out.total_bytes
                + ffn_gate_up.total_bytes()
                + ffn_down.total_bytes;

            layers.push(VkLayerWeights {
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

        let (output_norm, output, token_embd_tied_to_output) = if upload_output {
            let onorm = upload_f32_vector(arena, &model.w.output_norm)?;
            total_vram_bytes += (model.w.output_norm.len() * f32_bytes) as u64;
            let omat = VkMatrix::upload(arena, &model.w.output, max_range)?;
            total_vram_bytes += omat.total_bytes;
            let tied = std::ptr::eq(
                model.w.token_embd.data.as_ptr(),
                model.w.output.data.as_ptr(),
            ) && model.w.token_embd.ty == model.w.output.ty
                && model.w.token_embd.row_elems() == model.w.output.row_elems()
                && model.w.token_embd.rows() == model.w.output.rows()
                && omat.slabs.len() == 1;
            (Some(onorm), Some(omat), tied)
        } else {
            (None, None, false)
        };

        Ok(Self {
            layers,
            output_norm,
            output,
            token_embd_tied_to_output,
            total_vram_bytes,
        })
    }
}
