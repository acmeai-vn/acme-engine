//! Nhân ma trận × ma trận theo batch cho pha prefill (`Y[b, out] = X[b, in] · Wᵀ[in, out]`).
//!
//! Đọc mỗi hàng trọng số `W[o, :]` một lần qua các token trong batch `b` (`b <= MAX_PREFILL_BATCH`),
//! lượng tử hoá kích hoạt động `X[0..b]` 1 lần cho mỗi họ khối (`Q8_0`/`Q8_K`), song song theo hàng
//! trên `ThreadPool` vào buffer trung gian `[out, b]` rồi transpose sang `[b, out]` (`§7`).

use crate::error::{AppError, Result};
use crate::gguf::{GgmlType, TensorView};
use crate::model::repack::{
    RepackedData, RepackedMatrix, RepackedQkv, REPACK_TILE8_ROWS, REPACK_TILE_ROWS,
};
use crate::ops::kquants::{quantize_block_q8_k, quantize_row_q8_k, BlockQ8_K, QK_K};
use crate::ops::quant::{quantize_block_q8_0, quantize_row_q8_0, BlockQ8_0, QK};
use crate::ops::simd::{GemmMultiTile4Fn, GemmTile8Fn, KernelTable};
use crate::thread_pool::{ThreadPool, MIN_CHUNK_ROWS};

/// Kích thước batch prefill mặc định.
pub const DEFAULT_PREFILL_BATCH: usize = 512;

/// Kích thước batch prefill tối đa cho phép qua CLI `--prefill-batch`.
pub const MAX_PREFILL_BATCH: usize = 512;

/// Ngưỡng số token tối thiểu mới chuyển sang batched GEMM (`tokens.len() <= 4` chạy `step`).
pub const PREFILL_BATCH_MIN_TOKENS: usize = 5;

/// Bộ đệm tạm dùng chung cho `matmul_with` / `matmul_qkv_with` / `matmul_pair_with` (0 cấp phát sau init).
pub struct MatmulScratch<'a> {
    pub q8: &'a mut [BlockQ8_0],
    pub q8k: &'a mut [BlockQ8_K],
    pub panel_i32: &'a mut [i32],
    pub panel_d: &'a mut [f32],
    pub panel_bsum: &'a mut [i32],
    /// Buffer tạm `[out0, b]` (đủ lớn cho mọi ma trận đơn hoặc `q`/`gate`).
    pub tmp0: &'a mut [f32],
    /// Buffer tạm `[out1, b]` (cho `k`/`up`).
    pub tmp1: &'a mut [f32],
    /// Buffer tạm `[out2, b]` (cho `v`).
    pub tmp2: &'a mut [f32],
}

struct ValidatedBatchMat<'a> {
    w: &'a TensorView<'a>,
    row_bytes: usize,
    out_dim: usize,
}

fn validate_batch_mat<'a>(
    w: &'a TensorView<'a>,
    in_dim: usize,
    b: usize,
    out_len: usize,
    tmp_len: usize,
) -> Result<ValidatedBatchMat<'a>> {
    if w.row_elems() != in_dim {
        return Err(AppError::ShapeMismatch {
            tensor: format!("{}.input", w.name),
            expected: vec![w.row_elems()],
            got: vec![in_dim],
        });
    }
    let out_dim = w.rows();
    let want_out = b * out_dim;
    if out_len != want_out {
        return Err(AppError::ShapeMismatch {
            tensor: format!("{}.batch_output", w.name),
            expected: vec![want_out],
            got: vec![out_len],
        });
    }
    if tmp_len < want_out {
        return Err(AppError::ShapeMismatch {
            tensor: format!("{}.batch_tmp", w.name),
            expected: vec![want_out],
            got: vec![tmp_len],
        });
    }
    w.ensure_compute_supported()?;
    let row_bytes = w.row_bytes()?;
    let total_bytes = out_dim
        .checked_mul(row_bytes)
        .ok_or_else(|| AppError::bad_gguf(format!("{}: kích thước ma trận tràn", w.name)))?;
    if w.data.len() < total_bytes {
        return Err(AppError::bad_gguf(format!(
            "{}: thiếu dữ liệu tensor (cần {total_bytes} byte, có {})",
            w.name,
            w.data.len()
        )));
    }
    Ok(ValidatedBatchMat {
        w,
        row_bytes,
        out_dim,
    })
}

fn quantize_batch_q8(
    x_batch: &[f32],
    in_dim: usize,
    b: usize,
    dst: &mut [BlockQ8_0],
    tensor_name: &str,
    pool: &ThreadPool,
) -> Result<usize> {
    if !in_dim.is_multiple_of(QK) {
        return Err(AppError::bad_gguf(format!(
            "{tensor_name}: in_dim={in_dim} không chia hết cho {QK}"
        )));
    }
    let nb = in_dim / QK;
    let total_blocks = b * nb;
    if dst.len() < total_blocks {
        return Err(AppError::ShapeMismatch {
            tensor: format!("{tensor_name}.batch_q8"),
            expected: vec![total_blocks],
            got: vec![dst.len()],
        });
    }
    if b >= 16 && pool.num_threads() > 1 {
        pool.parallel_for_slice(&mut dst[..total_blocks], nb * 4, |elem_start, slice| {
            let t0 = elem_start / nb;
            let count = slice.len() / nb;
            for i in 0..count {
                let t = t0 + i;
                let _ = quantize_row_q8_0(
                    &x_batch[t * in_dim..(t + 1) * in_dim],
                    &mut slice[i * nb..(i + 1) * nb],
                );
            }
        });
    } else {
        for t in 0..b {
            quantize_row_q8_0(
                &x_batch[t * in_dim..(t + 1) * in_dim],
                &mut dst[t * nb..(t + 1) * nb],
            )?;
        }
    }
    Ok(nb)
}

fn quantize_batch_q8k(
    x_batch: &[f32],
    in_dim: usize,
    b: usize,
    dst: &mut [BlockQ8_K],
    tensor_name: &str,
    pool: &ThreadPool,
) -> Result<usize> {
    if !in_dim.is_multiple_of(QK_K) {
        return Err(AppError::bad_gguf(format!(
            "{tensor_name}: in_dim={in_dim} không chia hết cho {QK_K}"
        )));
    }
    let nb = in_dim / QK_K;
    let total_blocks = b * nb;
    if dst.len() < total_blocks {
        return Err(AppError::ShapeMismatch {
            tensor: format!("{tensor_name}.batch_q8k"),
            expected: vec![total_blocks],
            got: vec![dst.len()],
        });
    }
    if b >= 16 && pool.num_threads() > 1 {
        pool.parallel_for_slice(&mut dst[..total_blocks], nb * 4, |elem_start, slice| {
            let t0 = elem_start / nb;
            let count = slice.len() / nb;
            for i in 0..count {
                let t = t0 + i;
                let _ = quantize_row_q8_k(
                    &x_batch[t * in_dim..(t + 1) * in_dim],
                    &mut slice[i * nb..(i + 1) * nb],
                );
            }
        });
    } else {
        for t in 0..b {
            quantize_row_q8_k(
                &x_batch[t * in_dim..(t + 1) * in_dim],
                &mut dst[t * nb..(t + 1) * nb],
            )?;
        }
    }
    Ok(nb)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn compute_batch_rows(
    mat: &ValidatedBatchMat<'_>,
    b: usize,
    in_dim: usize,
    x_batch: &[f32],
    q8_batch: &[BlockQ8_0],
    nb_q8: usize,
    q8k_batch: &[BlockQ8_K],
    nb_q8k: usize,
    elem_start: usize,
    tmp_slice: &mut [f32],
    kernels: &KernelTable,
) {
    debug_assert_eq!(elem_start % b, 0);
    debug_assert_eq!(tmp_slice.len() % b, 0);
    let o_start = elem_start / b;
    let rb = mat.row_bytes;
    let byte_start = o_start * rb;
    let n_rows = tmp_slice.len() / b;
    let rows_bytes = &mat.w.data[byte_start..byte_start + n_rows * rb];

    match mat.w.ty {
        GgmlType::F32 => {
            let f = kernels.dot_f32_bytes;
            for (row, dst) in rows_bytes
                .chunks_exact(rb)
                .zip(tmp_slice.chunks_exact_mut(b))
            {
                let mut t = 0usize;
                while t + 4 <= b {
                    let x0 = &x_batch[t * in_dim..(t + 1) * in_dim];
                    let x1 = &x_batch[(t + 1) * in_dim..(t + 2) * in_dim];
                    let x2 = &x_batch[(t + 2) * in_dim..(t + 3) * in_dim];
                    let x3 = &x_batch[(t + 3) * in_dim..(t + 4) * in_dim];
                    dst[t] = f(row, x0);
                    dst[t + 1] = f(row, x1);
                    dst[t + 2] = f(row, x2);
                    dst[t + 3] = f(row, x3);
                    t += 4;
                }
                while t < b {
                    dst[t] = f(row, &x_batch[t * in_dim..(t + 1) * in_dim]);
                    t += 1;
                }
            }
        }
        GgmlType::F16 => {
            dot_row_across_cols_x4(
                kernels.dot_f16,
                kernels.dot_f16_x4,
                rows_bytes,
                rb,
                x_batch,
                in_dim,
                b,
                tmp_slice,
            );
        }
        GgmlType::Q8_0 => {
            dot_row_across_cols_x4(
                kernels.dot_q8_q8,
                kernels.dot_q8_q8_x4,
                rows_bytes,
                rb,
                q8_batch,
                nb_q8,
                b,
                tmp_slice,
            );
        }
        GgmlType::Q4_0 => {
            dot_row_across_cols_x4(
                kernels.dot_q4_q8,
                kernels.dot_q4_q8_x4,
                rows_bytes,
                rb,
                q8_batch,
                nb_q8,
                b,
                tmp_slice,
            );
        }
        GgmlType::Q5_0 => {
            dot_row_across_cols_x4(
                kernels.dot_q5_0_q8,
                kernels.dot_q5_0_q8_x4,
                rows_bytes,
                rb,
                q8_batch,
                nb_q8,
                b,
                tmp_slice,
            );
        }
        GgmlType::Iq4Nl => {
            dot_row_across_cols_x4(
                kernels.dot_iq4_nl_q8,
                kernels.dot_iq4_nl_q8_x4,
                rows_bytes,
                rb,
                q8_batch,
                nb_q8,
                b,
                tmp_slice,
            );
        }
        GgmlType::Q4_K => {
            dot_row_across_cols_x4(
                kernels.dot_q4_k_q8_k,
                kernels.dot_q4_k_q8_k_x4,
                rows_bytes,
                rb,
                q8k_batch,
                nb_q8k,
                b,
                tmp_slice,
            );
        }
        GgmlType::Q6_K => {
            dot_row_across_cols_x4(
                kernels.dot_q6_k_q8_k,
                kernels.dot_q6_k_q8_k_x4,
                rows_bytes,
                rb,
                q8k_batch,
                nb_q8k,
                b,
                tmp_slice,
            );
        }
        GgmlType::Other(_) => {}
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn dot_row_across_cols_x4<B>(
    f1: fn(&[u8], &[B]) -> f32,
    f4: fn(&[u8], [&[B]; 4]) -> [f32; 4],
    rows_bytes: &[u8],
    rb: usize,
    q_batch: &[B],
    stride: usize,
    b: usize,
    tmp_slice: &mut [f32],
) {
    for (row, dst) in rows_bytes
        .chunks_exact(rb)
        .zip(tmp_slice.chunks_exact_mut(b))
    {
        let mut t = 0usize;
        while t + 4 <= b {
            let cols = [
                &q_batch[t * stride..(t + 1) * stride],
                &q_batch[(t + 1) * stride..(t + 2) * stride],
                &q_batch[(t + 2) * stride..(t + 3) * stride],
                &q_batch[(t + 3) * stride..(t + 4) * stride],
            ];
            let res = f4(row, cols);
            dst[t..t + 4].copy_from_slice(&res);
            t += 4;
        }
        while t < b {
            dst[t] = f1(row, &q_batch[t * stride..(t + 1) * stride]);
            t += 1;
        }
    }
}

#[inline]
fn transpose_out_b_to_b_out(
    tmp: &[f32],
    out_dim: usize,
    b: usize,
    dst: &mut [f32],
    pool: &ThreadPool,
) {
    debug_assert_eq!(tmp.len(), out_dim * b);
    debug_assert_eq!(dst.len(), b * out_dim);
    if b >= 16 && pool.num_threads() > 1 {
        pool.parallel_for_mut(dst, 8 * out_dim, |elem_start, slice| {
            let t_start = elem_start / out_dim;
            let t_cnt = slice.len() / out_dim;
            let mut o0 = 0usize;
            while o0 < out_dim {
                let o1 = (o0 + 32).min(out_dim);
                for o in o0..o1 {
                    let row = &tmp[o * b + t_start..o * b + t_start + t_cnt];
                    for (t, &val) in row.iter().enumerate() {
                        slice[t * out_dim + o] = val;
                    }
                }
                o0 = o1;
            }
        });
    } else {
        for (o, row_b) in tmp.chunks_exact(b).enumerate() {
            for (t, &val) in row_b.iter().enumerate() {
                dst[t * out_dim + o] = val;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn matmul_group_with(
    mats_in: &[&TensorView<'_>],
    b: usize,
    in_dim: usize,
    x_batch: &[f32],
    ms: &mut MatmulScratch<'_>,
    outs: &mut [&mut [f32]],
    kernels: &KernelTable,
    pool: &ThreadPool,
) -> Result<()> {
    if b == 0 {
        return Ok(());
    }
    if x_batch.len() != b * in_dim {
        return Err(AppError::ShapeMismatch {
            tensor: "matmul.x_batch".into(),
            expected: vec![b * in_dim],
            got: vec![x_batch.len()],
        });
    }

    let tmp_lens = [ms.tmp0.len(), ms.tmp1.len(), ms.tmp2.len()];
    let mut validated: [Option<ValidatedBatchMat<'_>>; 3] = [None, None, None];
    for (idx, (&w, out)) in mats_in.iter().zip(outs.iter()).enumerate() {
        validated[idx] = Some(validate_batch_mat(w, in_dim, b, out.len(), tmp_lens[idx])?);
    }

    let mut nb_q8 = 0usize;
    let q8_slice: &[BlockQ8_0] =
        if let Some(first_q8) = mats_in.iter().copied().find(|w| w.ty.is_legacy_quant()) {
            nb_q8 = quantize_batch_q8(x_batch, in_dim, b, ms.q8, first_q8.name, pool)?;
            &ms.q8[..b * nb_q8]
        } else {
            &[]
        };

    let mut nb_q8k = 0usize;
    let q8k_slice: &[BlockQ8_K] =
        if let Some(first_q8k) = mats_in.iter().copied().find(|w| w.ty.is_kquant()) {
            nb_q8k = quantize_batch_q8k(x_batch, in_dim, b, ms.q8k, first_q8k.name, pool)?;
            &ms.q8k[..b * nb_q8k]
        } else {
            &[]
        };

    let out_dims: [usize; 3] = [
        validated[0].as_ref().map_or(0, |m| m.out_dim),
        validated[1].as_ref().map_or(0, |m| m.out_dim),
        validated[2].as_ref().map_or(0, |m| m.out_dim),
    ];

    let n = mats_in.len();
    if !(1..=3).contains(&n) {
        return Err(AppError::InvalidInput(
            "matmul_group_with chỉ hỗ trợ 1..=3 ma trận".into(),
        ));
    }

    let s0 = &mut ms.tmp0[..out_dims[0] * b];
    let s1 = &mut ms.tmp1[..out_dims[1] * b];
    let s2 = &mut ms.tmp2[..out_dims[2] * b];
    let min_chunk = MIN_CHUNK_ROWS * b;
    let mut tmps = [s0, s1, s2];
    pool.parallel_for_batch(&mut tmps[..n], min_chunk, |m, elem_start, slice| {
        if let Some(ref mat) = validated[m] {
            compute_batch_rows(
                mat, b, in_dim, x_batch, q8_slice, nb_q8, q8k_slice, nb_q8k, elem_start, slice,
                kernels,
            );
        }
    });
    let tmp_refs: [&[f32]; 3] = [
        &ms.tmp0[..out_dims[0] * b],
        &ms.tmp1[..out_dims[1] * b],
        &ms.tmp2[..out_dims[2] * b],
    ];
    for (i, out) in outs.iter_mut().take(n).enumerate() {
        transpose_out_b_to_b_out(tmp_refs[i], out_dims[i], b, out, pool);
    }

    Ok(())
}

/// Nhân ma trận theo batch `out[b, out_dim] = X[b, in_dim] · Wᵀ`.
#[allow(clippy::too_many_arguments)]
pub fn matmul_with(
    w: &TensorView<'_>,
    b: usize,
    in_dim: usize,
    x_batch: &[f32],
    ms: &mut MatmulScratch<'_>,
    out_batch: &mut [f32],
    kernels: &KernelTable,
    pool: &ThreadPool,
) -> Result<()> {
    let mats = [w];
    let mut outs = [out_batch];
    matmul_group_with(&mats, b, in_dim, x_batch, ms, &mut outs, kernels, pool)
}

/// Nhân đồng thời `Q, K, V` theo batch trên cùng `X[b, in_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn matmul_qkv_with(
    wq: &TensorView<'_>,
    wk: &TensorView<'_>,
    wv: &TensorView<'_>,
    b: usize,
    in_dim: usize,
    x_batch: &[f32],
    ms: &mut MatmulScratch<'_>,
    out_q: &mut [f32],
    out_k: &mut [f32],
    out_v: &mut [f32],
    kernels: &KernelTable,
    pool: &ThreadPool,
) -> Result<()> {
    let mats = [wq, wk, wv];
    let mut outs = [out_q, out_k, out_v];
    matmul_group_with(&mats, b, in_dim, x_batch, ms, &mut outs, kernels, pool)
}

/// Nhân đồng thời cặp `ffn_gate` + `ffn_up` theo batch trên cùng `X[b, in_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn matmul_pair_with(
    w1: &TensorView<'_>,
    w2: &TensorView<'_>,
    b: usize,
    in_dim: usize,
    x_batch: &[f32],
    ms: &mut MatmulScratch<'_>,
    out1: &mut [f32],
    out2: &mut [f32],
    kernels: &KernelTable,
    pool: &ThreadPool,
) -> Result<()> {
    let mats = [w1, w2];
    let mut outs = [out1, out2];
    matmul_group_with(&mats, b, in_dim, x_batch, ms, &mut outs, kernels, pool)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn validate_repacked_batch(
    mat: &RepackedMatrix,
    in_dim: usize,
    b: usize,
    out_elems: usize,
    tmp_len: usize,
    name: &str,
) -> Result<()> {
    if mat.in_dim != in_dim {
        return Err(AppError::ShapeMismatch {
            tensor: name.into(),
            expected: vec![mat.out_dim, in_dim],
            got: vec![mat.out_dim, mat.in_dim],
        });
    }
    let expected_out = b * mat.out_dim;
    if out_elems != expected_out {
        return Err(AppError::ShapeMismatch {
            tensor: format!("{name}.out_batch"),
            expected: vec![expected_out],
            got: vec![out_elems],
        });
    }
    if tmp_len < expected_out {
        return Err(AppError::ShapeMismatch {
            tensor: format!("{name}.tmp_batch"),
            expected: vec![expected_out],
            got: vec![tmp_len],
        });
    }
    Ok(())
}

/// Đóng gói `x_batch` (`[b, nb]` khối `BlockQ8_K`) thành panel 16-token liên tiếp cho K-quant GEMM.
pub fn pack_q8k_panel_16(
    x_batch: &[BlockQ8_K],
    nb: usize,
    b: usize,
    panel_i32: &mut [i32],
    panel_d: &mut [f32],
    panel_bsum: &mut [i32],
    pool: &ThreadPool,
) {
    if nb == 0 || b == 0 {
        return;
    }
    let n_panels = b.div_ceil(16);
    let i32_per_blk = 64 * 16;
    let i32_per_panel = nb * i32_per_blk;
    let bsum_per_blk = 256;
    let bsum_per_panel = nb * bsum_per_blk;
    let d_per_panel = nb * 16;
    assert!(
        x_batch.len() >= b * nb
            && panel_i32.len() >= n_panels * i32_per_panel
            && panel_d.len() >= n_panels * d_per_panel
            && panel_bsum.len() >= n_panels * bsum_per_panel
    );

    let pack_i32_panel = |p: usize, dst: &mut [i32]| {
        let t0 = p * 16;
        for blk in 0..nb {
            let blk_off = blk * i32_per_blk;
            for k4 in 0..64 {
                let row = &mut dst[blk_off + k4 * 16..blk_off + (k4 + 1) * 16];
                let q_off = k4 * 4;
                for (lane, out_w) in row.iter_mut().enumerate() {
                    let t = t0 + lane;
                    if t < b {
                        let qs = &x_batch[t * nb + blk].qs;
                        *out_w = i32::from_le_bytes([
                            qs[q_off] as u8,
                            qs[q_off + 1] as u8,
                            qs[q_off + 2] as u8,
                            qs[q_off + 3] as u8,
                        ]);
                    } else {
                        *out_w = 0;
                    }
                }
            }
        }
    };
    if n_panels >= 2 && pool.num_threads() > 1 {
        pool.parallel_for_slice(
            &mut panel_i32[..n_panels * i32_per_panel],
            i32_per_panel,
            |elem_start, slice| {
                let p0 = elem_start / i32_per_panel;
                for (dp, chunk) in slice.chunks_exact_mut(i32_per_panel).enumerate() {
                    pack_i32_panel(p0 + dp, chunk);
                }
            },
        );
    } else {
        for p in 0..n_panels {
            pack_i32_panel(
                p,
                &mut panel_i32[p * i32_per_panel..(p + 1) * i32_per_panel],
            );
        }
    }

    let pack_bsum_panel = |p: usize, dst: &mut [i32]| {
        let t0 = p * 16;
        for blk in 0..nb {
            let blk_off = blk * bsum_per_blk;
            for sb in 0..16 {
                let row = &mut dst[blk_off + sb * 16..blk_off + (sb + 1) * 16];
                for (lane, out_b) in row.iter_mut().enumerate() {
                    let t = t0 + lane;
                    *out_b = if t < b {
                        x_batch[t * nb + blk].bsums[sb] as i32
                    } else {
                        0
                    };
                }
            }
        }
    };
    if n_panels >= 2 && pool.num_threads() > 1 {
        pool.parallel_for_slice(
            &mut panel_bsum[..n_panels * bsum_per_panel],
            bsum_per_panel,
            |elem_start, slice| {
                let p0 = elem_start / bsum_per_panel;
                for (dp, chunk) in slice.chunks_exact_mut(bsum_per_panel).enumerate() {
                    pack_bsum_panel(p0 + dp, chunk);
                }
            },
        );
    } else {
        for p in 0..n_panels {
            pack_bsum_panel(
                p,
                &mut panel_bsum[p * bsum_per_panel..(p + 1) * bsum_per_panel],
            );
        }
    }

    for p in 0..n_panels {
        let t0 = p * 16;
        for blk in 0..nb {
            let off = (p * nb + blk) * 16;
            for (lane, out_d) in panel_d[off..off + 16].iter_mut().enumerate() {
                let t = t0 + lane;
                *out_d = if t < b { x_batch[t * nb + blk].d } else { 0.0 };
            }
        }
    }
}

/// Đóng gói `x_batch` (`[b, nb]` khối `BlockQ8_0`) thành panel 16-token liên tiếp cho `Q8_0`/`Q4_0`.
pub fn pack_q8_panel_16(
    x_batch: &[BlockQ8_0],
    nb: usize,
    b: usize,
    panel_i32: &mut [i32],
    panel_d: &mut [f32],
    panel_bsum: &mut [i32],
    pool: &ThreadPool,
) {
    if nb == 0 || b == 0 {
        return;
    }
    let n_panels = b.div_ceil(16);
    let i32_per_blk = 8 * 16;
    let i32_per_panel = nb * i32_per_blk;
    let d_per_panel = nb * 16;
    assert!(
        x_batch.len() >= b * nb
            && panel_i32.len() >= n_panels * i32_per_panel
            && panel_d.len() >= n_panels * d_per_panel
            && panel_bsum.len() >= n_panels * d_per_panel
    );

    let pack_i32_panel = |p: usize, dst: &mut [i32]| {
        let t0 = p * 16;
        for blk in 0..nb {
            let blk_off = blk * i32_per_blk;
            for k4 in 0..8 {
                let row = &mut dst[blk_off + k4 * 16..blk_off + (k4 + 1) * 16];
                let q_off = k4 * 4;
                for (lane, out_w) in row.iter_mut().enumerate() {
                    let t = t0 + lane;
                    if t < b {
                        let qs = &x_batch[t * nb + blk].qs;
                        *out_w = i32::from_le_bytes([
                            qs[q_off] as u8,
                            qs[q_off + 1] as u8,
                            qs[q_off + 2] as u8,
                            qs[q_off + 3] as u8,
                        ]);
                    } else {
                        *out_w = 0;
                    }
                }
            }
        }
    };
    if n_panels >= 2 && pool.num_threads() > 1 {
        pool.parallel_for_slice(
            &mut panel_i32[..n_panels * i32_per_panel],
            i32_per_panel,
            |elem_start, slice| {
                let p0 = elem_start / i32_per_panel;
                for (dp, chunk) in slice.chunks_exact_mut(i32_per_panel).enumerate() {
                    pack_i32_panel(p0 + dp, chunk);
                }
            },
        );
    } else {
        for p in 0..n_panels {
            pack_i32_panel(
                p,
                &mut panel_i32[p * i32_per_panel..(p + 1) * i32_per_panel],
            );
        }
    }

    for p in 0..n_panels {
        let t0 = p * 16;
        for blk in 0..nb {
            let off = (p * nb + blk) * 16;
            for lane in 0..16 {
                let t = t0 + lane;
                if t < b {
                    let xb = &x_batch[t * nb + blk];
                    panel_d[off + lane] = xb.d;
                    panel_bsum[off + lane] = xb.qs.iter().map(|&q| q as i32).sum();
                } else {
                    panel_d[off + lane] = 0.0;
                    panel_bsum[off + lane] = 0;
                }
            }
        }
    }
}

fn prepare_repacked_panel(
    ty: GgmlType,
    in_dim: usize,
    b: usize,
    x_batch: &[f32],
    ms: &mut MatmulScratch<'_>,
    name: &str,
    pool: &ThreadPool,
) -> Result<()> {
    if b == 0 {
        return Ok(());
    }
    let n_panels = b.div_ceil(16);
    if ty.is_legacy_quant() {
        if !in_dim.is_multiple_of(QK) {
            return Err(AppError::ShapeMismatch {
                tensor: format!("{name}.in_dim"),
                expected: vec![QK],
                got: vec![in_dim],
            });
        }
        let nb = in_dim / QK;
        let i32_per_blk = 8 * 16;
        let i32_per_panel = nb * i32_per_blk;
        let d_per_panel = nb * 16;
        pool.parallel_for_panels(
            n_panels,
            ms.panel_i32,
            i32_per_panel,
            ms.panel_d,
            d_per_panel,
            ms.panel_bsum,
            d_per_panel,
            |p, pi, pd, pb| {
                let t0 = p * 16;
                let mut qbs = [BlockQ8_0::default(); 16];
                for blk in 0..nb {
                    let pd_row = &mut pd[blk * 16..(blk + 1) * 16];
                    let pb_row = &mut pb[blk * 16..(blk + 1) * 16];
                    for lane in 0..16 {
                        let t = t0 + lane;
                        if t < b {
                            let src: &[f32; QK] = &x_batch[t * in_dim + blk * QK..][..QK]
                                .try_into()
                                .unwrap_or_else(|_| unreachable!());
                            let qb = quantize_block_q8_0(src);
                            pd_row[lane] = qb.d;
                            pb_row[lane] = qb.qs.iter().map(|&q| q as i32).sum();
                            qbs[lane] = qb;
                        } else {
                            pd_row[lane] = 0.0;
                            pb_row[lane] = 0;
                            qbs[lane] = BlockQ8_0::default();
                        }
                    }
                    let blk_off = blk * i32_per_blk;
                    for k4 in 0..8 {
                        let q_off = k4 * 4;
                        let out_row = &mut pi[blk_off + k4 * 16..blk_off + (k4 + 1) * 16];
                        for lane in 0..16 {
                            let qs = &qbs[lane].qs;
                            out_row[lane] = i32::from_le_bytes([
                                qs[q_off] as u8,
                                qs[q_off + 1] as u8,
                                qs[q_off + 2] as u8,
                                qs[q_off + 3] as u8,
                            ]);
                        }
                    }
                }
            },
        );
    } else if ty.is_kquant() {
        if !in_dim.is_multiple_of(QK_K) {
            return Err(AppError::ShapeMismatch {
                tensor: format!("{name}.in_dim"),
                expected: vec![QK_K],
                got: vec![in_dim],
            });
        }
        let nb = in_dim / QK_K;
        let i32_per_blk = 64 * 16;
        let i32_per_panel = nb * i32_per_blk;
        let bsum_per_blk = 256;
        let bsum_per_panel = nb * bsum_per_blk;
        let d_per_panel = nb * 16;
        pool.parallel_for_panels(
            n_panels,
            ms.panel_i32,
            i32_per_panel,
            ms.panel_d,
            d_per_panel,
            ms.panel_bsum,
            bsum_per_panel,
            |p, pi, pd, pb| {
                let t0 = p * 16;
                let mut qbs = [BlockQ8_K::default(); 16];
                for blk in 0..nb {
                    let pd_row = &mut pd[blk * 16..(blk + 1) * 16];
                    for lane in 0..16 {
                        let t = t0 + lane;
                        if t < b {
                            let src: &[f32; QK_K] = &x_batch[t * in_dim + blk * QK_K..][..QK_K]
                                .try_into()
                                .unwrap_or_else(|_| unreachable!());
                            let qb = quantize_block_q8_k(src);
                            pd_row[lane] = qb.d;
                            qbs[lane] = qb;
                        } else {
                            pd_row[lane] = 0.0;
                            qbs[lane] = BlockQ8_K::default();
                        }
                    }
                    let b_off = blk * bsum_per_blk;
                    for sb in 0..16 {
                        let brow = &mut pb[b_off + sb * 16..b_off + (sb + 1) * 16];
                        for lane in 0..16 {
                            brow[lane] = qbs[lane].bsums[sb] as i32;
                        }
                    }
                    let blk_off = blk * i32_per_blk;
                    for k4 in 0..64 {
                        let q_off = k4 * 4;
                        let prow = &mut pi[blk_off + k4 * 16..blk_off + (k4 + 1) * 16];
                        for lane in 0..16 {
                            let qs = &qbs[lane].qs;
                            prow[lane] = i32::from_le_bytes([
                                qs[q_off] as u8,
                                qs[q_off + 1] as u8,
                                qs[q_off + 2] as u8,
                                qs[q_off + 3] as u8,
                            ]);
                        }
                    }
                }
            },
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn dispatch_repacked_tile<B>(
    blocks: &[B],
    panel_i32: &[i32],
    panel_d: &[f32],
    panel_bsum: &[i32],
    k4_words: usize,
    bsum_words: usize,
    nb: usize,
    b: usize,
    start_tile: usize,
    slice: &mut [f32],
    gemm_mtile: GemmMultiTile4Fn<B>,
) {
    let stride = REPACK_TILE_ROWS * b;
    let total = slice.len();
    let full_tiles = total / stride;
    if full_tiles > 0 {
        let end_elems = full_tiles * stride;
        gemm_mtile(
            &blocks[start_tile * nb..(start_tile + full_tiles) * nb],
            panel_i32,
            panel_d,
            panel_bsum,
            nb,
            b,
            full_tiles,
            &mut slice[..end_elems],
        );
    }
    let off = full_tiles * stride;
    if off < total {
        let tile = start_tile + full_tiles;
        let rem_rows = (total - off) / b;
        let rem_tail = (total - off) % b;
        let tb = &blocks[tile * nb..(tile + 1) * nb];
        let mut stack_buf = [0.0f32; REPACK_TILE_ROWS * 64];
        let mut t0 = 0usize;
        while t0 < b {
            let cb = (b - t0).min(64);
            let p_off = t0 / 16;
            let pi = &panel_i32[p_off * nb * k4_words * 16..];
            let pd = &panel_d[p_off * nb * 16..];
            let pb = &panel_bsum[p_off * nb * bsum_words..];
            gemm_mtile(
                tb,
                pi,
                pd,
                pb,
                nb,
                cb,
                1,
                &mut stack_buf[..REPACK_TILE_ROWS * cb],
            );
            for r in 0..rem_rows {
                slice[off + r * b + t0..off + r * b + t0 + cb]
                    .copy_from_slice(&stack_buf[r * cb..(r + 1) * cb]);
            }
            if rem_tail > 0 {
                let row_off = off + rem_rows * b;
                let end = (t0 + cb).min(rem_tail);
                if t0 < end {
                    let count = end - t0;
                    slice[row_off + t0..row_off + end]
                        .copy_from_slice(&stack_buf[rem_rows * cb..rem_rows * cb + count]);
                }
            }
            t0 += cb;
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn dispatch_repacked_tile8<B>(
    blocks: &[B],
    panel_i32: &[i32],
    panel_d: &[f32],
    panel_bsum: &[i32],
    k4_words: usize,
    bsum_words: usize,
    nb: usize,
    b: usize,
    start_tile: usize,
    slice: &mut [f32],
    gemm: GemmTile8Fn<B>,
) {
    let stride = REPACK_TILE8_ROWS * b;
    let total = slice.len();
    let mut tile = start_tile;
    let mut off = 0usize;
    while off + stride <= total {
        gemm(
            &blocks[tile * nb..(tile + 1) * nb],
            panel_i32,
            panel_d,
            panel_bsum,
            nb,
            b,
            REPACK_TILE8_ROWS,
            &mut slice[off..off + stride],
        );
        off += stride;
        tile += 1;
    }
    if off < total {
        let rem_rows = (total - off) / b;
        let rem_tail = (total - off) % b;
        let tb = &blocks[tile * nb..(tile + 1) * nb];
        if rem_tail == 0 && rem_rows > 0 {
            gemm(
                tb,
                panel_i32,
                panel_d,
                panel_bsum,
                nb,
                b,
                rem_rows,
                &mut slice[off..total],
            );
        } else {
            let valid = (rem_rows + usize::from(rem_tail > 0)).min(REPACK_TILE8_ROWS);
            let mut stack_buf = [0.0f32; REPACK_TILE8_ROWS * 64];
            let mut t0 = 0usize;
            while t0 < b {
                let cb = (b - t0).min(64);
                let p_off = t0 / 16;
                let pi = &panel_i32[p_off * nb * k4_words * 16..];
                let pd = &panel_d[p_off * nb * 16..];
                let pb = &panel_bsum[p_off * nb * bsum_words..];
                gemm(tb, pi, pd, pb, nb, cb, valid, &mut stack_buf[..valid * cb]);
                for r in 0..rem_rows {
                    slice[off + r * b + t0..off + r * b + t0 + cb]
                        .copy_from_slice(&stack_buf[r * cb..(r + 1) * cb]);
                }
                if rem_tail > 0 {
                    let row_off = off + rem_rows * b;
                    let end = (t0 + cb).min(rem_tail);
                    if t0 < end {
                        let count = end - t0;
                        slice[row_off + t0..row_off + end]
                            .copy_from_slice(&stack_buf[rem_rows * cb..rem_rows * cb + count]);
                    }
                }
                t0 += cb;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn compute_repacked_batch_rows(
    mat: &RepackedMatrix,
    b: usize,
    panel_i32: &[i32],
    panel_d: &[f32],
    panel_bsum: &[i32],
    elem_start: usize,
    slice: &mut [f32],
    kernels: &KernelTable,
) {
    let tile_rows = mat.tile_rows();
    debug_assert!(elem_start.is_multiple_of(tile_rows * b));
    let start_tile = elem_start / (tile_rows * b);
    let nb = mat.nb;
    match &mat.data {
        RepackedData::Q4K(blocks) => dispatch_repacked_tile(
            blocks,
            panel_i32,
            panel_d,
            panel_bsum,
            64,
            256,
            nb,
            b,
            start_tile,
            slice,
            kernels.gemm_mtile4_q4k,
        ),
        RepackedData::Q6K(blocks) => dispatch_repacked_tile(
            blocks,
            panel_i32,
            panel_d,
            panel_bsum,
            64,
            256,
            nb,
            b,
            start_tile,
            slice,
            kernels.gemm_mtile4_q6k,
        ),
        RepackedData::Q8_0(blocks) => dispatch_repacked_tile(
            blocks,
            panel_i32,
            panel_d,
            panel_bsum,
            8,
            16,
            nb,
            b,
            start_tile,
            slice,
            kernels.gemm_mtile4_q8_0,
        ),
        RepackedData::Q4_0(blocks) => dispatch_repacked_tile(
            blocks,
            panel_i32,
            panel_d,
            panel_bsum,
            8,
            16,
            nb,
            b,
            start_tile,
            slice,
            kernels.gemm_mtile4_q4_0,
        ),
        RepackedData::Q5_0(blocks) => dispatch_repacked_tile(
            blocks,
            panel_i32,
            panel_d,
            panel_bsum,
            8,
            16,
            nb,
            b,
            start_tile,
            slice,
            kernels.gemm_mtile4_q5_0,
        ),
        RepackedData::Iq4Nl(blocks) => dispatch_repacked_tile(
            blocks,
            panel_i32,
            panel_d,
            panel_bsum,
            8,
            16,
            nb,
            b,
            start_tile,
            slice,
            kernels.gemm_mtile4_iq4_nl,
        ),
        RepackedData::Q4K8(blocks) => dispatch_repacked_tile8(
            blocks,
            panel_i32,
            panel_d,
            panel_bsum,
            64,
            256,
            nb,
            b,
            start_tile,
            slice,
            kernels.gemm_tile8_q4k,
        ),
        RepackedData::Q6K8(blocks) => dispatch_repacked_tile8(
            blocks,
            panel_i32,
            panel_d,
            panel_bsum,
            64,
            256,
            nb,
            b,
            start_tile,
            slice,
            kernels.gemm_tile8_q6k,
        ),
        RepackedData::Q8_0_8(blocks) => dispatch_repacked_tile8(
            blocks,
            panel_i32,
            panel_d,
            panel_bsum,
            8,
            16,
            nb,
            b,
            start_tile,
            slice,
            kernels.gemm_tile8_q8_0,
        ),
        RepackedData::Q4_0_8(blocks) => dispatch_repacked_tile8(
            blocks,
            panel_i32,
            panel_d,
            panel_bsum,
            8,
            16,
            nb,
            b,
            start_tile,
            slice,
            kernels.gemm_tile8_q4_0,
        ),
        RepackedData::Q5_0_8(blocks) => dispatch_repacked_tile8(
            blocks,
            panel_i32,
            panel_d,
            panel_bsum,
            8,
            16,
            nb,
            b,
            start_tile,
            slice,
            kernels.gemm_tile8_q5_0,
        ),
        RepackedData::Iq4Nl8(blocks) => dispatch_repacked_tile8(
            blocks,
            panel_i32,
            panel_d,
            panel_bsum,
            8,
            16,
            nb,
            b,
            start_tile,
            slice,
            kernels.gemm_tile8_iq4_nl,
        ),
    }
}

/// Nhân ma trận repacked theo batch `out[b, out_dim] = X[b, in_dim] · Wᵀ`.
#[allow(clippy::too_many_arguments)]
pub fn matmul_repacked_with(
    mat: &RepackedMatrix,
    b: usize,
    in_dim: usize,
    x_batch: &[f32],
    ms: &mut MatmulScratch<'_>,
    out_batch: &mut [f32],
    kernels: &KernelTable,
    pool: &ThreadPool,
) -> Result<()> {
    if b == 0 {
        return Ok(());
    }
    if x_batch.len() != b * in_dim {
        return Err(AppError::ShapeMismatch {
            tensor: "repacked.x_batch".into(),
            expected: vec![b * in_dim],
            got: vec![x_batch.len()],
        });
    }
    validate_repacked_batch(mat, in_dim, b, out_batch.len(), ms.tmp0.len(), "repacked")?;
    prepare_repacked_panel(mat.ty, in_dim, b, x_batch, ms, "repacked", pool)?;

    let panel_i32: &[i32] = ms.panel_i32;
    let panel_d: &[f32] = ms.panel_d;
    let panel_bsum: &[i32] = ms.panel_bsum;
    let tmp_len = mat.out_dim * b;
    let tmp = &mut ms.tmp0[..tmp_len];
    let min_chunk = MIN_CHUNK_ROWS * b;
    pool.parallel_for_mut(tmp, min_chunk, |elem_start, slice| {
        compute_repacked_batch_rows(
            mat, b, panel_i32, panel_d, panel_bsum, elem_start, slice, kernels,
        );
    });
    transpose_out_b_to_b_out(&ms.tmp0[..tmp_len], mat.out_dim, b, out_batch, pool);
    Ok(())
}

/// Nhân đồng thời `Q, K, V` theo batch bằng `RepackedQkv` (hỗ trợ gộp QKV, gộp QK + tách V, và tách rời).
#[allow(clippy::too_many_arguments)]
pub fn matmul_repacked_qkv_with(
    qkv: &RepackedQkv,
    raw_q: &TensorView<'_>,
    raw_k: &TensorView<'_>,
    raw_v: &TensorView<'_>,
    b: usize,
    in_dim: usize,
    x_batch: &[f32],
    ms: &mut MatmulScratch<'_>,
    out_q: &mut [f32],
    out_k: &mut [f32],
    out_v: &mut [f32],
    kernels: &KernelTable,
    pool: &ThreadPool,
) -> Result<()> {
    if b == 0 {
        return Ok(());
    }
    if x_batch.len() != b * in_dim {
        return Err(AppError::ShapeMismatch {
            tensor: "repacked.qkv.x_batch".into(),
            expected: vec![b * in_dim],
            got: vec![x_batch.len()],
        });
    }
    let qw = out_q.len() / b;
    let kvw = out_k.len() / b;
    let vw = out_v.len() / b;
    let min_chunk = MIN_CHUNK_ROWS * b;

    match qkv {
        RepackedQkv::FusedQkv(fused) => {
            let total = qw + kvw + vw;
            if fused.out_dim != total
                || out_q.len() != b * qw
                || out_k.len() != b * kvw
                || out_v.len() != b * vw
            {
                return Err(AppError::ShapeMismatch {
                    tensor: "repacked.fused_qkv".into(),
                    expected: vec![total],
                    got: vec![fused.out_dim],
                });
            }
            validate_repacked_batch(fused, in_dim, b, total * b, ms.tmp0.len(), "fused_qkv")?;
            prepare_repacked_panel(fused.ty, in_dim, b, x_batch, ms, "fused_qkv", pool)?;
            let panel_i32: &[i32] = ms.panel_i32;
            let panel_d: &[f32] = ms.panel_d;
            let panel_bsum: &[i32] = ms.panel_bsum;
            let tmp = &mut ms.tmp0[..total * b];
            pool.parallel_for_mut(tmp, min_chunk, |elem_start, slice| {
                compute_repacked_batch_rows(
                    fused, b, panel_i32, panel_d, panel_bsum, elem_start, slice, kernels,
                );
            });
            transpose_out_b_to_b_out(&ms.tmp0[..qw * b], qw, b, out_q, pool);
            transpose_out_b_to_b_out(&ms.tmp0[qw * b..(qw + kvw) * b], kvw, b, out_k, pool);
            transpose_out_b_to_b_out(&ms.tmp0[(qw + kvw) * b..total * b], vw, b, out_v, pool);
            Ok(())
        }
        RepackedQkv::FusedQkSplitV { qk, v } => {
            let qk_total = qw + kvw;
            validate_repacked_batch(qk, in_dim, b, qk_total * b, ms.tmp0.len(), "fused_qk")?;
            validate_repacked_batch(v, in_dim, b, out_v.len(), ms.tmp2.len(), "split_v")?;
            let same_family = (qk.ty.is_kquant() && v.ty.is_kquant())
                || (qk.ty.is_legacy_quant() && v.ty.is_legacy_quant());
            if same_family {
                prepare_repacked_panel(qk.ty, in_dim, b, x_batch, ms, "fused_qk_v", pool)?;
                let panel_i32: &[i32] = ms.panel_i32;
                let panel_d: &[f32] = ms.panel_d;
                let panel_bsum: &[i32] = ms.panel_bsum;
                let s0 = &mut ms.tmp0[..qk_total * b];
                let s1 = &mut ms.tmp2[..vw * b];
                let mut tmps = [s0, s1];
                pool.parallel_for_batch(&mut tmps, min_chunk, |m, elem_start, slice| {
                    let mat = if m == 0 { qk } else { v };
                    compute_repacked_batch_rows(
                        mat, b, panel_i32, panel_d, panel_bsum, elem_start, slice, kernels,
                    );
                });
                transpose_out_b_to_b_out(&ms.tmp0[..qw * b], qw, b, out_q, pool);
                transpose_out_b_to_b_out(&ms.tmp0[qw * b..qk_total * b], kvw, b, out_k, pool);
                transpose_out_b_to_b_out(&ms.tmp2[..vw * b], vw, b, out_v, pool);
            } else {
                prepare_repacked_panel(qk.ty, in_dim, b, x_batch, ms, "fused_qk", pool)?;
                let panel_i32: &[i32] = ms.panel_i32;
                let panel_d: &[f32] = ms.panel_d;
                let panel_bsum: &[i32] = ms.panel_bsum;
                pool.parallel_for_mut(
                    &mut ms.tmp0[..qk_total * b],
                    min_chunk,
                    |elem_start, slice| {
                        compute_repacked_batch_rows(
                            qk, b, panel_i32, panel_d, panel_bsum, elem_start, slice, kernels,
                        );
                    },
                );
                transpose_out_b_to_b_out(&ms.tmp0[..qw * b], qw, b, out_q, pool);
                transpose_out_b_to_b_out(&ms.tmp0[qw * b..qk_total * b], kvw, b, out_k, pool);
                matmul_repacked_with(v, b, in_dim, x_batch, ms, out_v, kernels, pool)?;
            }
            Ok(())
        }
        RepackedQkv::Split { q, k, v } => {
            if q.is_none() && k.is_none() && v.is_none() {
                return matmul_qkv_with(
                    raw_q, raw_k, raw_v, b, in_dim, x_batch, ms, out_q, out_k, out_v, kernels, pool,
                );
            }
            if let Some(rq) = q {
                matmul_repacked_with(rq, b, in_dim, x_batch, ms, out_q, kernels, pool)?;
            } else {
                matmul_with(raw_q, b, in_dim, x_batch, ms, out_q, kernels, pool)?;
            }
            if let Some(rk) = k {
                matmul_repacked_with(rk, b, in_dim, x_batch, ms, out_k, kernels, pool)?;
            } else {
                matmul_with(raw_k, b, in_dim, x_batch, ms, out_k, kernels, pool)?;
            }
            if let Some(rv) = v {
                matmul_repacked_with(rv, b, in_dim, x_batch, ms, out_v, kernels, pool)?;
            } else {
                matmul_with(raw_v, b, in_dim, x_batch, ms, out_v, kernels, pool)?;
            }
            Ok(())
        }
    }
}

/// Nhân đồng thời cặp `ffn_gate` + `ffn_up` bằng `RepackedMatrix` gộp nếu có.
#[allow(clippy::too_many_arguments)]
pub fn matmul_repacked_pair_with(
    fused: Option<&RepackedMatrix>,
    r1: Option<&RepackedMatrix>,
    r2: Option<&RepackedMatrix>,
    raw1: &TensorView<'_>,
    raw2: &TensorView<'_>,
    b: usize,
    in_dim: usize,
    x_batch: &[f32],
    ms: &mut MatmulScratch<'_>,
    out1: &mut [f32],
    out2: &mut [f32],
    kernels: &KernelTable,
    pool: &ThreadPool,
) -> Result<()> {
    if b == 0 {
        return Ok(());
    }
    if let Some(mat) = fused {
        if x_batch.len() != b * in_dim {
            return Err(AppError::ShapeMismatch {
                tensor: "repacked.pair.x_batch".into(),
                expected: vec![b * in_dim],
                got: vec![x_batch.len()],
            });
        }
        let o1 = out1.len() / b;
        let o2 = out2.len() / b;
        let total = o1 + o2;
        if mat.out_dim != total || out1.len() != b * o1 || out2.len() != b * o2 {
            return Err(AppError::ShapeMismatch {
                tensor: "repacked.fused_pair".into(),
                expected: vec![total],
                got: vec![mat.out_dim],
            });
        }
        validate_repacked_batch(mat, in_dim, b, total * b, ms.tmp0.len(), "fused_pair")?;
        prepare_repacked_panel(mat.ty, in_dim, b, x_batch, ms, "fused_pair", pool)?;
        let panel_i32: &[i32] = ms.panel_i32;
        let panel_d: &[f32] = ms.panel_d;
        let panel_bsum: &[i32] = ms.panel_bsum;
        let min_chunk = MIN_CHUNK_ROWS * b;
        let tmp = &mut ms.tmp0[..total * b];
        pool.parallel_for_mut(tmp, min_chunk, |elem_start, slice| {
            compute_repacked_batch_rows(
                mat, b, panel_i32, panel_d, panel_bsum, elem_start, slice, kernels,
            );
        });
        transpose_out_b_to_b_out(&ms.tmp0[..o1 * b], o1, b, out1, pool);
        transpose_out_b_to_b_out(&ms.tmp0[o1 * b..total * b], o2, b, out2, pool);
        return Ok(());
    }
    if r1.is_none() && r2.is_none() {
        return matmul_pair_with(
            raw1, raw2, b, in_dim, x_batch, ms, out1, out2, kernels, pool,
        );
    }
    if let Some(m1) = r1 {
        matmul_repacked_with(m1, b, in_dim, x_batch, ms, out1, kernels, pool)?;
    } else {
        matmul_with(raw1, b, in_dim, x_batch, ms, out1, kernels, pool)?;
    }
    if let Some(m2) = r2 {
        matmul_repacked_with(m2, b, in_dim, x_batch, ms, out2, kernels, pool)?;
    } else {
        matmul_with(raw2, b, in_dim, x_batch, ms, out2, kernels, pool)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::matvec;

    #[test]
    fn matmul_f16_and_f32_match_matvec() {
        let out_dim = 48usize;
        let in_dim = 64usize;
        let b = 12usize;

        let mut f16_bytes = Vec::with_capacity(out_dim * in_dim * 2);
        for i in 0..out_dim * in_dim {
            f16_bytes.extend_from_slice(
                &half::f16::from_f32(((i as f32) * 0.037).sin())
                    .to_bits()
                    .to_le_bytes(),
            );
        }
        let dims = [out_dim, in_dim];
        let w = TensorView::new(&f16_bytes, &dims, GgmlType::F16);

        let x_batch: Vec<f32> = (0..b * in_dim)
            .map(|i| ((i as f32) * 0.13).cos() * 0.9)
            .collect();
        let mut got = vec![0.0f32; b * out_dim];
        let mut tmp0 = vec![0.0f32; b * out_dim];
        let mut ms = MatmulScratch {
            q8: &mut [],
            q8k: &mut [],
            panel_i32: &mut [],
            panel_d: &mut [],
            panel_bsum: &mut [],
            tmp0: &mut tmp0,
            tmp1: &mut [],
            tmp2: &mut [],
        };

        let kernels = KernelTable::auto_detect();
        let pool = ThreadPool::new(4);
        matmul_with(&w, b, in_dim, &x_batch, &mut ms, &mut got, &kernels, &pool).unwrap();

        let mut single = vec![0.0f32; out_dim];
        for t in 0..b {
            matvec(&w, &x_batch[t * in_dim..(t + 1) * in_dim], &mut single).unwrap();
            for (a, &exp) in got[t * out_dim..(t + 1) * out_dim].iter().zip(&single) {
                assert!((a - exp).abs() < 1e-4, "t={t}: {a} vs {exp}");
            }
        }
    }
}
