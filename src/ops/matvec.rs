//! Nhân ma trận × vector trên trọng số GGUF, không cấp phát trong đường nóng.
//!
//! Hỗ trợ `F32`, `F16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K` thông qua `KernelTable`
//! (`scalar` / `AVX2` / `AVX-512` / `NEON`) và chia theo hàng trên `ThreadPool` cố định
//! (`docs/B-v1-spec.md §4.1, §7, §8`, `B-v2-spec.md §5, §9.2`).
//!
//! Hợp đồng bố cục: trọng số `W` có shape `[out, in]` row-major, nên
//! `out[o] = Σ_i W[o, i] · x[i]`.

use crate::error::{AppError, Result};
use crate::gguf::{GgmlType, TensorView};
use crate::model::repack::{
    RepackedData, RepackedMatrix, RepackedQkv, REPACK_TILE8_ROWS, REPACK_TILE_ROWS,
};
use crate::ops::kquants::{quantize_row_q8_k, BlockQ8_K, QK_K};
use crate::ops::quant::{quantize_row_q8_0, BlockQ8_0, QK};
use crate::ops::simd::KernelTable;
use crate::thread_pool::{ThreadPool, MIN_CHUNK_ROWS};

/// Bộ đệm kích hoạt lượng tử hoá tái dùng (0 cấp phát) cho đường nóng `matvec`.
pub struct QuantScratch<'a> {
    pub q8: &'a mut [BlockQ8_0],
    pub q8k: &'a mut [BlockQ8_K],
}

/// Kiểm tra biên chung của `W`, `x`, `out` trước khi chạy song song.
struct ValidatedMat<'a> {
    w: &'a TensorView<'a>,
    row_bytes: usize,
}

fn validate_mat<'a>(
    w: &'a TensorView<'a>,
    x_len: usize,
    out_len: usize,
) -> Result<ValidatedMat<'a>> {
    let in_dim = w.row_elems();
    if x_len != in_dim {
        return Err(AppError::ShapeMismatch {
            tensor: format!("{}.input", w.name),
            expected: vec![in_dim],
            got: vec![x_len],
        });
    }
    if out_len != w.rows() {
        return Err(AppError::ShapeMismatch {
            tensor: format!("{}.output", w.name),
            expected: vec![w.rows()],
            got: vec![out_len],
        });
    }
    w.ensure_compute_supported()?;
    let row_bytes = w.row_bytes()?;
    let total_bytes = w
        .rows()
        .checked_mul(row_bytes)
        .ok_or_else(|| AppError::bad_gguf(format!("{}: kích thước ma trận tràn", w.name)))?;
    if w.data.len() < total_bytes {
        return Err(AppError::bad_gguf(format!(
            "{}: thiếu dữ liệu tensor (cần {total_bytes} byte, có {})",
            w.name,
            w.data.len()
        )));
    }
    Ok(ValidatedMat { w, row_bytes })
}

#[inline]
pub(crate) fn ensure_x_q8<'a>(
    w: &TensorView<'_>,
    x: &[f32],
    x_q8: &'a mut [BlockQ8_0],
) -> Result<&'a [BlockQ8_0]> {
    let in_dim = w.row_elems();
    let nb = in_dim.div_ceil(QK);
    if !in_dim.is_multiple_of(QK) {
        return Err(AppError::bad_gguf(format!(
            "{}: độ dài hàng {in_dim} không chia hết cho {QK}",
            w.name,
        )));
    }
    if x_q8.len() < nb {
        return Err(AppError::ShapeMismatch {
            tensor: format!("{}.x_q8", w.name),
            expected: vec![nb],
            got: vec![x_q8.len()],
        });
    }
    quantize_row_q8_0(x, &mut x_q8[..nb])?;
    Ok(&x_q8[..nb])
}

#[inline]
pub(crate) fn ensure_x_q8k<'a>(
    w: &TensorView<'_>,
    x: &[f32],
    x_q8k: &'a mut [BlockQ8_K],
) -> Result<&'a [BlockQ8_K]> {
    let in_dim = w.row_elems();
    let nb = in_dim.div_ceil(QK_K);
    if !in_dim.is_multiple_of(QK_K) {
        return Err(AppError::bad_gguf(format!(
            "{}: độ dài hàng {in_dim} không chia hết cho {QK_K}",
            w.name,
        )));
    }
    if x_q8k.len() < nb {
        return Err(AppError::ShapeMismatch {
            tensor: format!("{}.x_q8k", w.name),
            expected: vec![nb],
            got: vec![x_q8k.len()],
        });
    }
    quantize_row_q8_k(x, &mut x_q8k[..nb])?;
    Ok(&x_q8k[..nb])
}

#[inline]
fn compute_rows(
    mat: &ValidatedMat<'_>,
    x: &[f32],
    x_q8: &[BlockQ8_0],
    x_q8k: &[BlockQ8_K],
    row_start: usize,
    out_slice: &mut [f32],
    kernels: &KernelTable,
) {
    let rb = mat.row_bytes;
    let byte_start = row_start * rb;
    let byte_end = byte_start + out_slice.len() * rb;
    let rows_bytes = &mat.w.data[byte_start..byte_end];

    match mat.w.ty {
        GgmlType::F32 => {
            let f = kernels.dot_f32_bytes;
            for (slot, row) in out_slice.iter_mut().zip(rows_bytes.chunks_exact(rb)) {
                *slot = f(row, x);
            }
        }
        GgmlType::F16 => {
            let f4 = kernels.gemv_4rows_f16;
            let f1 = kernels.dot_f16;
            let n = out_slice.len();
            let mut idx = 0usize;
            while idx + 4 <= n {
                let off = idx * rb;
                let vals = f4(
                    [
                        &rows_bytes[off..off + rb],
                        &rows_bytes[off + rb..off + 2 * rb],
                        &rows_bytes[off + 2 * rb..off + 3 * rb],
                        &rows_bytes[off + 3 * rb..off + 4 * rb],
                    ],
                    x,
                );
                out_slice[idx..idx + 4].copy_from_slice(&vals);
                idx += 4;
            }
            while idx < n {
                let off = idx * rb;
                out_slice[idx] = f1(&rows_bytes[off..off + rb], x);
                idx += 1;
            }
        }
        GgmlType::Q8_0 => {
            let f = kernels.dot_q8_q8;
            for (slot, row) in out_slice.iter_mut().zip(rows_bytes.chunks_exact(rb)) {
                *slot = f(row, x_q8);
            }
        }
        GgmlType::Q4_0 => {
            let f = kernels.dot_q4_q8;
            for (slot, row) in out_slice.iter_mut().zip(rows_bytes.chunks_exact(rb)) {
                *slot = f(row, x_q8);
            }
        }
        GgmlType::Q5_0 => {
            let f = kernels.dot_q5_0_q8;
            for (slot, row) in out_slice.iter_mut().zip(rows_bytes.chunks_exact(rb)) {
                *slot = f(row, x_q8);
            }
        }
        GgmlType::Iq4Nl => {
            let f = kernels.dot_iq4_nl_q8;
            for (slot, row) in out_slice.iter_mut().zip(rows_bytes.chunks_exact(rb)) {
                *slot = f(row, x_q8);
            }
        }
        GgmlType::Q4_K => {
            let f = kernels.dot_q4_k_q8_k;
            for (slot, row) in out_slice.iter_mut().zip(rows_bytes.chunks_exact(rb)) {
                *slot = f(row, x_q8k);
            }
        }
        GgmlType::Q6_K => {
            let f = kernels.dot_q6_k_q8_k;
            for (slot, row) in out_slice.iter_mut().zip(rows_bytes.chunks_exact(rb)) {
                *slot = f(row, x_q8k);
            }
        }
        GgmlType::Other(_) => {}
    }
}

/// `out = W · x` dùng `KernelTable` + `ThreadPool` và `QuantScratch` có sẵn (0 cấp phát).
pub fn matvec_with(
    w: &TensorView<'_>,
    x: &[f32],
    qs: &mut QuantScratch<'_>,
    out: &mut [f32],
    kernels: &KernelTable,
    pool: &ThreadPool,
) -> Result<()> {
    let mat = validate_mat(w, x.len(), out.len())?;
    let x_q8_slice: &[BlockQ8_0] = if w.ty.is_legacy_quant() {
        ensure_x_q8(w, x, qs.q8)?
    } else {
        &[]
    };
    let x_q8k_slice: &[BlockQ8_K] = if w.ty.is_kquant() {
        ensure_x_q8k(w, x, qs.q8k)?
    } else {
        &[]
    };
    pool.parallel_for_mut(out, MIN_CHUNK_ROWS, |row_start, slice| {
        compute_rows(&mat, x, x_q8_slice, x_q8k_slice, row_start, slice, kernels);
    });
    Ok(())
}

/// Gộp đồng thời nhiều ma trận có chung vector đầu vào `x` vào 1 lần dispatch trên `ThreadPool`.
fn matvec_batch_with(
    mats_in: &[&TensorView<'_>],
    x: &[f32],
    qs: &mut QuantScratch<'_>,
    outs: &mut [&mut [f32]],
    kernels: &KernelTable,
    pool: &ThreadPool,
) -> Result<()> {
    debug_assert_eq!(mats_in.len(), outs.len());
    let mut validated: [Option<ValidatedMat<'_>>; 3] = [None, None, None];
    for (idx, (&w, out)) in mats_in.iter().zip(outs.iter()).enumerate() {
        validated[idx] = Some(validate_mat(w, x.len(), out.len())?);
    }

    let x_q8_slice: &[BlockQ8_0] =
        if let Some(first_q8) = mats_in.iter().copied().find(|w| w.ty.is_legacy_quant()) {
            ensure_x_q8(first_q8, x, qs.q8)?
        } else {
            &[]
        };
    let x_q8k_slice: &[BlockQ8_K] =
        if let Some(first_q8k) = mats_in.iter().copied().find(|w| w.ty.is_kquant()) {
            ensure_x_q8k(first_q8k, x, qs.q8k)?
        } else {
            &[]
        };

    pool.parallel_for_batch(outs, MIN_CHUNK_ROWS, |m, row_start, slice| {
        if let Some(ref mat) = validated[m] {
            compute_rows(mat, x, x_q8_slice, x_q8k_slice, row_start, slice, kernels);
        }
    });
    Ok(())
}

/// Tính đồng thời `Q, K, V` trên cùng đầu vào `x` — lượng tử hoá `x` **1 lần**
/// cho mỗi họ khối và gộp thành 1 lần dispatch trên `ThreadPool`.
#[allow(clippy::too_many_arguments)]
pub fn matvec_qkv_with(
    wq: &TensorView<'_>,
    wk: &TensorView<'_>,
    wv: &TensorView<'_>,
    x: &[f32],
    qs: &mut QuantScratch<'_>,
    out_q: &mut [f32],
    out_k: &mut [f32],
    out_v: &mut [f32],
    kernels: &KernelTable,
    pool: &ThreadPool,
) -> Result<()> {
    let mats = [wq, wk, wv];
    let mut outs = [out_q, out_k, out_v];
    matvec_batch_with(&mats, x, qs, &mut outs, kernels, pool)
}

/// Tính đồng thời cặp ma trận có cùng đầu vào `x` (`ffn_gate` và `ffn_up`).
#[allow(clippy::too_many_arguments)]
pub fn matvec_pair_with(
    w1: &TensorView<'_>,
    w2: &TensorView<'_>,
    x: &[f32],
    qs: &mut QuantScratch<'_>,
    out1: &mut [f32],
    out2: &mut [f32],
    kernels: &KernelTable,
    pool: &ThreadPool,
) -> Result<()> {
    let mats = [w1, w2];
    let mut outs = [out1, out2];
    matvec_batch_with(&mats, x, qs, &mut outs, kernels, pool)
}

#[inline]
fn quantize_for_repacked(
    in_dim: usize,
    need_q8: bool,
    need_q8k: bool,
    x: &[f32],
    qs: &mut QuantScratch<'_>,
) -> Result<(usize, usize)> {
    if x.len() != in_dim {
        return Err(AppError::ShapeMismatch {
            tensor: "repacked.x".into(),
            expected: vec![in_dim],
            got: vec![x.len()],
        });
    }
    let nb_q8 = if need_q8 {
        if !in_dim.is_multiple_of(QK) {
            return Err(AppError::InvalidInput(format!(
                "repacked Q8/Q4: in_dim={in_dim} không chia hết cho {QK}"
            )));
        }
        let nb = in_dim / QK;
        if qs.q8.len() < nb {
            return Err(AppError::ShapeMismatch {
                tensor: "repacked.x_q8".into(),
                expected: vec![nb],
                got: vec![qs.q8.len()],
            });
        }
        quantize_row_q8_0(x, &mut qs.q8[..nb])?;
        nb
    } else {
        0
    };
    let nb_q8k = if need_q8k {
        if !in_dim.is_multiple_of(QK_K) {
            return Err(AppError::InvalidInput(format!(
                "repacked Q4K/Q6K: in_dim={in_dim} không chia hết cho {QK_K}"
            )));
        }
        let nb = in_dim / QK_K;
        if qs.q8k.len() < nb {
            return Err(AppError::ShapeMismatch {
                tensor: "repacked.x_q8k".into(),
                expected: vec![nb],
                got: vec![qs.q8k.len()],
            });
        }
        quantize_row_q8_k(x, &mut qs.q8k[..nb])?;
        nb
    } else {
        0
    };
    Ok((nb_q8, nb_q8k))
}

#[inline]
fn compute_repacked_rows(
    mat: &RepackedMatrix,
    x_q8: &[BlockQ8_0],
    x_q8k: &[BlockQ8_K],
    row_start: usize,
    out_slice: &mut [f32],
    kernels: &KernelTable,
) {
    let tile_rows = mat.tile_rows();
    debug_assert!(row_start.is_multiple_of(tile_rows));
    let nb = mat.nb;
    let start_tile = row_start / tile_rows;
    let n = out_slice.len();
    let mut idx = 0usize;
    let mut tile = start_tile;

    match &mat.data {
        RepackedData::Q4K(blocks) => {
            let f = kernels.gemv_4rows_q4k;
            while idx < n {
                let vals = f(&blocks[tile * nb..(tile + 1) * nb], x_q8k);
                let rem = (n - idx).min(REPACK_TILE_ROWS);
                out_slice[idx..idx + rem].copy_from_slice(&vals[..rem]);
                idx += REPACK_TILE_ROWS;
                tile += 1;
            }
        }
        RepackedData::Q6K(blocks) => {
            let f = kernels.gemv_4rows_q6k;
            while idx < n {
                let vals = f(&blocks[tile * nb..(tile + 1) * nb], x_q8k);
                let rem = (n - idx).min(REPACK_TILE_ROWS);
                out_slice[idx..idx + rem].copy_from_slice(&vals[..rem]);
                idx += REPACK_TILE_ROWS;
                tile += 1;
            }
        }
        RepackedData::Q8_0(blocks) => {
            let f = kernels.gemv_4rows_q8_0;
            while idx < n {
                let vals = f(&blocks[tile * nb..(tile + 1) * nb], x_q8);
                let rem = (n - idx).min(REPACK_TILE_ROWS);
                out_slice[idx..idx + rem].copy_from_slice(&vals[..rem]);
                idx += REPACK_TILE_ROWS;
                tile += 1;
            }
        }
        RepackedData::Q4_0(blocks) => {
            let f = kernels.gemv_4rows_q4_0;
            while idx < n {
                let vals = f(&blocks[tile * nb..(tile + 1) * nb], x_q8);
                let rem = (n - idx).min(REPACK_TILE_ROWS);
                out_slice[idx..idx + rem].copy_from_slice(&vals[..rem]);
                idx += REPACK_TILE_ROWS;
                tile += 1;
            }
        }
        RepackedData::Q5_0(blocks) => {
            let f = kernels.gemv_4rows_q5_0;
            while idx < n {
                let vals = f(&blocks[tile * nb..(tile + 1) * nb], x_q8);
                let rem = (n - idx).min(REPACK_TILE_ROWS);
                out_slice[idx..idx + rem].copy_from_slice(&vals[..rem]);
                idx += REPACK_TILE_ROWS;
                tile += 1;
            }
        }
        RepackedData::Iq4Nl(blocks) => {
            let f = kernels.gemv_4rows_iq4_nl;
            while idx < n {
                let vals = f(&blocks[tile * nb..(tile + 1) * nb], x_q8);
                let rem = (n - idx).min(REPACK_TILE_ROWS);
                out_slice[idx..idx + rem].copy_from_slice(&vals[..rem]);
                idx += REPACK_TILE_ROWS;
                tile += 1;
            }
        }
        RepackedData::Q4K8(blocks) => {
            let f = kernels.gemv_8rows_q4k;
            while idx < n {
                let vals = f(&blocks[tile * nb..(tile + 1) * nb], x_q8k);
                let rem = (n - idx).min(REPACK_TILE8_ROWS);
                out_slice[idx..idx + rem].copy_from_slice(&vals[..rem]);
                idx += REPACK_TILE8_ROWS;
                tile += 1;
            }
        }
        RepackedData::Q6K8(blocks) => {
            let f = kernels.gemv_8rows_q6k;
            while idx < n {
                let vals = f(&blocks[tile * nb..(tile + 1) * nb], x_q8k);
                let rem = (n - idx).min(REPACK_TILE8_ROWS);
                out_slice[idx..idx + rem].copy_from_slice(&vals[..rem]);
                idx += REPACK_TILE8_ROWS;
                tile += 1;
            }
        }
        RepackedData::Q8_0_8(blocks) => {
            let f = kernels.gemv_8rows_q8_0;
            while idx < n {
                let vals = f(&blocks[tile * nb..(tile + 1) * nb], x_q8);
                let rem = (n - idx).min(REPACK_TILE8_ROWS);
                out_slice[idx..idx + rem].copy_from_slice(&vals[..rem]);
                idx += REPACK_TILE8_ROWS;
                tile += 1;
            }
        }
        RepackedData::Q4_0_8(blocks) => {
            let f = kernels.gemv_8rows_q4_0;
            while idx < n {
                let vals = f(&blocks[tile * nb..(tile + 1) * nb], x_q8);
                let rem = (n - idx).min(REPACK_TILE8_ROWS);
                out_slice[idx..idx + rem].copy_from_slice(&vals[..rem]);
                idx += REPACK_TILE8_ROWS;
                tile += 1;
            }
        }
        RepackedData::Q5_0_8(blocks) => {
            let f = kernels.gemv_8rows_q5_0;
            while idx < n {
                let vals = f(&blocks[tile * nb..(tile + 1) * nb], x_q8);
                let rem = (n - idx).min(REPACK_TILE8_ROWS);
                out_slice[idx..idx + rem].copy_from_slice(&vals[..rem]);
                idx += REPACK_TILE8_ROWS;
                tile += 1;
            }
        }
        RepackedData::Iq4Nl8(blocks) => {
            let f = kernels.gemv_8rows_iq4_nl;
            while idx < n {
                let vals = f(&blocks[tile * nb..(tile + 1) * nb], x_q8);
                let rem = (n - idx).min(REPACK_TILE8_ROWS);
                out_slice[idx..idx + rem].copy_from_slice(&vals[..rem]);
                idx += REPACK_TILE8_ROWS;
                tile += 1;
            }
        }
    }
}

/// `out = W_repacked · x_prequant` trên `ThreadPool` (0 cấp phát, dùng sau fused norm/swiglu+quant).
pub fn matvec_repacked_prequant_with(
    mat: &RepackedMatrix,
    x_q8: &[BlockQ8_0],
    x_q8k: &[BlockQ8_K],
    out: &mut [f32],
    kernels: &KernelTable,
    pool: &ThreadPool,
) -> Result<()> {
    if out.len() != mat.out_dim {
        return Err(AppError::ShapeMismatch {
            tensor: "repacked.out".into(),
            expected: vec![mat.out_dim],
            got: vec![out.len()],
        });
    }
    if mat.ty.is_legacy_quant() {
        let need = mat.in_dim / QK;
        if x_q8.len() < need {
            return Err(AppError::ShapeMismatch {
                tensor: "repacked.x_q8".into(),
                expected: vec![need],
                got: vec![x_q8.len()],
            });
        }
    } else if mat.ty.is_kquant() {
        let need = mat.in_dim / QK_K;
        if x_q8k.len() < need {
            return Err(AppError::ShapeMismatch {
                tensor: "repacked.x_q8k".into(),
                expected: vec![need],
                got: vec![x_q8k.len()],
            });
        }
    }
    pool.parallel_for_mut(out, MIN_CHUNK_ROWS, |row_start, slice| {
        compute_repacked_rows(mat, x_q8, x_q8k, row_start, slice, kernels);
    });
    Ok(())
}

/// Chiếu QKV bằng `RepackedQkv` khi kích hoạt đã được lượng tử hoá sẵn (`rmsnorm_quantize_*`).
#[allow(clippy::too_many_arguments)]
pub fn matvec_repacked_qkv_prequant_with(
    qkv: &RepackedQkv,
    x_q8: &[BlockQ8_0],
    x_q8k: &[BlockQ8_K],
    fused_tmp: &mut [f32],
    out_q: &mut [f32],
    out_k: &mut [f32],
    out_v: &mut [f32],
    kernels: &KernelTable,
    pool: &ThreadPool,
) -> Result<()> {
    let qw = out_q.len();
    let kvw = out_k.len();
    let vw = out_v.len();
    match qkv {
        RepackedQkv::FusedQkv(fused) => {
            let total = qw + kvw + vw;
            if fused.out_dim != total {
                return Err(AppError::ShapeMismatch {
                    tensor: "repacked.fused_qkv".into(),
                    expected: vec![total],
                    got: vec![fused.out_dim],
                });
            }
            let tr = fused.tile_rows();
            if qw.is_multiple_of(tr) && kvw.is_multiple_of(tr) {
                let offs = [0usize, qw, qw + kvw];
                let mut outs = [out_q, out_k, out_v];
                pool.parallel_for_batch(&mut outs, MIN_CHUNK_ROWS, |m, local_row, slice| {
                    compute_repacked_rows(fused, x_q8, x_q8k, offs[m] + local_row, slice, kernels);
                });
            } else {
                let tmp = &mut fused_tmp[..total];
                matvec_repacked_prequant_with(fused, x_q8, x_q8k, tmp, kernels, pool)?;
                out_q.copy_from_slice(&tmp[..qw]);
                out_k.copy_from_slice(&tmp[qw..qw + kvw]);
                out_v.copy_from_slice(&tmp[qw + kvw..total]);
            }
            Ok(())
        }
        RepackedQkv::FusedQkSplitV { qk, v } => {
            let qk_total = qw + kvw;
            if qk.out_dim != qk_total || v.out_dim != vw {
                return Err(AppError::ShapeMismatch {
                    tensor: "repacked.fused_qk_v".into(),
                    expected: vec![qk_total, vw],
                    got: vec![qk.out_dim, v.out_dim],
                });
            }
            if qw.is_multiple_of(qk.tile_rows()) {
                let mut outs = [out_q, out_k, out_v];
                pool.parallel_for_batch(&mut outs, MIN_CHUNK_ROWS, |m, local_row, slice| match m {
                    0 => compute_repacked_rows(qk, x_q8, x_q8k, local_row, slice, kernels),
                    1 => compute_repacked_rows(qk, x_q8, x_q8k, qw + local_row, slice, kernels),
                    _ => compute_repacked_rows(v, x_q8, x_q8k, local_row, slice, kernels),
                });
            } else {
                let tmp = &mut fused_tmp[..qk_total];
                matvec_repacked_prequant_with(qk, x_q8, x_q8k, tmp, kernels, pool)?;
                out_q.copy_from_slice(&tmp[..qw]);
                out_k.copy_from_slice(&tmp[qw..qk_total]);
                matvec_repacked_prequant_with(v, x_q8, x_q8k, out_v, kernels, pool)?;
            }
            Ok(())
        }
        RepackedQkv::Split { q, k, v } => {
            let (Some(rq), Some(rk), Some(rv)) = (q, k, v) else {
                return Err(AppError::InvalidInput(
                    "matvec_repacked_qkv_prequant_with yêu cầu đủ Q/K/V đã repack".into(),
                ));
            };
            matvec_repacked_prequant_with(rq, x_q8, x_q8k, out_q, kernels, pool)?;
            matvec_repacked_prequant_with(rk, x_q8, x_q8k, out_k, kernels, pool)?;
            matvec_repacked_prequant_with(rv, x_q8, x_q8k, out_v, kernels, pool)
        }
    }
}

/// Chiếu cặp `gate` + `up` khi kích hoạt đã được lượng tử hoá sẵn.
#[allow(clippy::too_many_arguments)]
pub fn matvec_repacked_pair_prequant_with(
    fused: Option<&RepackedMatrix>,
    r1: Option<&RepackedMatrix>,
    r2: Option<&RepackedMatrix>,
    x_q8: &[BlockQ8_0],
    x_q8k: &[BlockQ8_K],
    fused_tmp: &mut [f32],
    out1: &mut [f32],
    out2: &mut [f32],
    kernels: &KernelTable,
    pool: &ThreadPool,
) -> Result<()> {
    let o1 = out1.len();
    let o2 = out2.len();
    if let Some(mat) = fused {
        let total = o1 + o2;
        if mat.out_dim != total {
            return Err(AppError::ShapeMismatch {
                tensor: "repacked.fused_pair".into(),
                expected: vec![total],
                got: vec![mat.out_dim],
            });
        }
        if o1.is_multiple_of(mat.tile_rows()) {
            let mut outs = [out1, out2];
            pool.parallel_for_batch(&mut outs, MIN_CHUNK_ROWS, |m, local_row, slice| {
                let off = if m == 0 { 0 } else { o1 };
                compute_repacked_rows(mat, x_q8, x_q8k, off + local_row, slice, kernels);
            });
        } else {
            let tmp = &mut fused_tmp[..total];
            matvec_repacked_prequant_with(mat, x_q8, x_q8k, tmp, kernels, pool)?;
            out1.copy_from_slice(&tmp[..o1]);
            out2.copy_from_slice(&tmp[o1..total]);
        }
        return Ok(());
    }
    let (Some(m1), Some(m2)) = (r1, r2) else {
        return Err(AppError::InvalidInput(
            "matvec_repacked_pair_prequant_with yêu cầu đủ cặp ma trận đã repack".into(),
        ));
    };
    matvec_repacked_prequant_with(m1, x_q8, x_q8k, out1, kernels, pool)?;
    matvec_repacked_prequant_with(m2, x_q8, x_q8k, out2, kernels, pool)
}

/// `out = W_repacked · x` trên `ThreadPool` (0 cấp phát).
pub fn matvec_repacked_with(
    mat: &RepackedMatrix,
    x: &[f32],
    qs: &mut QuantScratch<'_>,
    out: &mut [f32],
    kernels: &KernelTable,
    pool: &ThreadPool,
) -> Result<()> {
    if out.len() != mat.out_dim {
        return Err(AppError::ShapeMismatch {
            tensor: "repacked.out".into(),
            expected: vec![mat.out_dim],
            got: vec![out.len()],
        });
    }
    let need_q8 = mat.ty.is_legacy_quant();
    let need_q8k = mat.ty.is_kquant();
    let (nb_q8, nb_q8k) = quantize_for_repacked(mat.in_dim, need_q8, need_q8k, x, qs)?;
    matvec_repacked_prequant_with(mat, &qs.q8[..nb_q8], &qs.q8k[..nb_q8k], out, kernels, pool)
}

/// Chiếu QKV bằng `RepackedQkv` (hỗ trợ gộp QKV, gộp QK + tách V cho `Q4_K_M`, và tách rời).
#[allow(clippy::too_many_arguments)]
pub fn matvec_repacked_qkv_with(
    qkv: &RepackedQkv,
    raw_q: &TensorView<'_>,
    raw_k: &TensorView<'_>,
    raw_v: &TensorView<'_>,
    x: &[f32],
    qs: &mut QuantScratch<'_>,
    fused_tmp: &mut [f32],
    out_q: &mut [f32],
    out_k: &mut [f32],
    out_v: &mut [f32],
    kernels: &KernelTable,
    pool: &ThreadPool,
) -> Result<()> {
    let qw = out_q.len();
    let kvw = out_k.len();
    let vw = out_v.len();
    match qkv {
        RepackedQkv::FusedQkv(fused) => {
            let total = qw + kvw + vw;
            if fused.out_dim != total || fused.in_dim != x.len() {
                return Err(AppError::ShapeMismatch {
                    tensor: "repacked.fused_qkv".into(),
                    expected: vec![total, x.len()],
                    got: vec![fused.out_dim, fused.in_dim],
                });
            }
            let tr = fused.tile_rows();
            if qw.is_multiple_of(tr) && kvw.is_multiple_of(tr) {
                let (nb_q8, nb_q8k) = quantize_for_repacked(
                    fused.in_dim,
                    fused.ty.is_legacy_quant(),
                    fused.ty.is_kquant(),
                    x,
                    qs,
                )?;
                let x_q8 = &qs.q8[..nb_q8];
                let x_q8k = &qs.q8k[..nb_q8k];
                let offs = [0usize, qw, qw + kvw];
                let mut outs = [out_q, out_k, out_v];
                pool.parallel_for_batch(&mut outs, MIN_CHUNK_ROWS, |m, local_row, slice| {
                    compute_repacked_rows(fused, x_q8, x_q8k, offs[m] + local_row, slice, kernels);
                });
            } else {
                let tmp = &mut fused_tmp[..total];
                matvec_repacked_with(fused, x, qs, tmp, kernels, pool)?;
                out_q.copy_from_slice(&tmp[..qw]);
                out_k.copy_from_slice(&tmp[qw..qw + kvw]);
                out_v.copy_from_slice(&tmp[qw + kvw..total]);
            }
            Ok(())
        }
        RepackedQkv::FusedQkSplitV { qk, v } => {
            let qk_total = qw + kvw;
            if qk.out_dim != qk_total || v.out_dim != vw || qk.in_dim != x.len() {
                return Err(AppError::ShapeMismatch {
                    tensor: "repacked.fused_qk_v".into(),
                    expected: vec![qk_total, vw, x.len()],
                    got: vec![qk.out_dim, v.out_dim, qk.in_dim],
                });
            }
            if qw.is_multiple_of(qk.tile_rows()) {
                let need_q8 = qk.ty.is_legacy_quant() || v.ty.is_legacy_quant();
                let need_q8k = qk.ty.is_kquant() || v.ty.is_kquant();
                let (nb_q8, nb_q8k) = quantize_for_repacked(qk.in_dim, need_q8, need_q8k, x, qs)?;
                let x_q8 = &qs.q8[..nb_q8];
                let x_q8k = &qs.q8k[..nb_q8k];
                let mut outs = [out_q, out_k, out_v];
                pool.parallel_for_batch(&mut outs, MIN_CHUNK_ROWS, |m, local_row, slice| match m {
                    0 => compute_repacked_rows(qk, x_q8, x_q8k, local_row, slice, kernels),
                    1 => compute_repacked_rows(qk, x_q8, x_q8k, qw + local_row, slice, kernels),
                    _ => compute_repacked_rows(v, x_q8, x_q8k, local_row, slice, kernels),
                });
            } else {
                let tmp = &mut fused_tmp[..qk_total];
                matvec_repacked_with(qk, x, qs, tmp, kernels, pool)?;
                out_q.copy_from_slice(&tmp[..qw]);
                out_k.copy_from_slice(&tmp[qw..qk_total]);
                matvec_repacked_with(v, x, qs, out_v, kernels, pool)?;
            }
            Ok(())
        }
        RepackedQkv::Split { q, k, v } => {
            if q.is_none() && k.is_none() && v.is_none() {
                return matvec_qkv_with(
                    raw_q, raw_k, raw_v, x, qs, out_q, out_k, out_v, kernels, pool,
                );
            }
            if let Some(rq) = q {
                matvec_repacked_with(rq, x, qs, out_q, kernels, pool)?;
            } else {
                matvec_with(raw_q, x, qs, out_q, kernels, pool)?;
            }
            if let Some(rk) = k {
                matvec_repacked_with(rk, x, qs, out_k, kernels, pool)?;
            } else {
                matvec_with(raw_k, x, qs, out_k, kernels, pool)?;
            }
            if let Some(rv) = v {
                matvec_repacked_with(rv, x, qs, out_v, kernels, pool)?;
            } else {
                matvec_with(raw_v, x, qs, out_v, kernels, pool)?;
            }
            Ok(())
        }
    }
}

/// Chiếu cặp `gate` + `up` bằng `RepackedMatrix` gộp nếu có.
#[allow(clippy::too_many_arguments)]
pub fn matvec_repacked_pair_with(
    fused: Option<&RepackedMatrix>,
    r1: Option<&RepackedMatrix>,
    r2: Option<&RepackedMatrix>,
    raw1: &TensorView<'_>,
    raw2: &TensorView<'_>,
    x: &[f32],
    qs: &mut QuantScratch<'_>,
    fused_tmp: &mut [f32],
    out1: &mut [f32],
    out2: &mut [f32],
    kernels: &KernelTable,
    pool: &ThreadPool,
) -> Result<()> {
    let o1 = out1.len();
    let o2 = out2.len();
    if let Some(mat) = fused {
        let total = o1 + o2;
        if mat.out_dim != total || mat.in_dim != x.len() {
            return Err(AppError::ShapeMismatch {
                tensor: "repacked.fused_pair".into(),
                expected: vec![total, x.len()],
                got: vec![mat.out_dim, mat.in_dim],
            });
        }
        if o1.is_multiple_of(mat.tile_rows()) {
            let (nb_q8, nb_q8k) = quantize_for_repacked(
                mat.in_dim,
                mat.ty.is_legacy_quant(),
                mat.ty.is_kquant(),
                x,
                qs,
            )?;
            let x_q8 = &qs.q8[..nb_q8];
            let x_q8k = &qs.q8k[..nb_q8k];
            let mut outs = [out1, out2];
            pool.parallel_for_batch(&mut outs, MIN_CHUNK_ROWS, |m, local_row, slice| {
                let off = if m == 0 { 0 } else { o1 };
                compute_repacked_rows(mat, x_q8, x_q8k, off + local_row, slice, kernels);
            });
        } else {
            let tmp = &mut fused_tmp[..total];
            matvec_repacked_with(mat, x, qs, tmp, kernels, pool)?;
            out1.copy_from_slice(&tmp[..o1]);
            out2.copy_from_slice(&tmp[o1..total]);
        }
        return Ok(());
    }
    if r1.is_none() && r2.is_none() {
        return matvec_pair_with(raw1, raw2, x, qs, out1, out2, kernels, pool);
    }
    if let Some(m1) = r1 {
        matvec_repacked_with(m1, x, qs, out1, kernels, pool)?;
    } else {
        matvec_with(raw1, x, qs, out1, kernels, pool)?;
    }
    if let Some(m2) = r2 {
        matvec_repacked_with(m2, x, qs, out2, kernels, pool)?;
    } else {
        matvec_with(raw2, x, qs, out2, kernels, pool)?;
    }
    Ok(())
}

/// `out = W · x` với `W: [out_dim, in_dim]` (API đơn giản dùng `KernelTable::auto_detect()`, 1 luồng).
pub fn matvec(w: &TensorView<'_>, x: &[f32], out: &mut [f32]) -> Result<()> {
    let kernels = KernelTable::auto_detect();
    let pool = ThreadPool::new(1);
    if w.ty.is_legacy_quant() {
        let nb = w.row_elems().div_ceil(QK);
        if nb <= 128 {
            let mut stack_q8 = [BlockQ8_0::default(); 128];
            let mut qs = QuantScratch {
                q8: &mut stack_q8[..nb],
                q8k: &mut [],
            };
            return matvec_with(w, x, &mut qs, out, &kernels, &pool);
        }
        let mut heap_q8 = vec![BlockQ8_0::default(); nb];
        let mut qs = QuantScratch {
            q8: &mut heap_q8,
            q8k: &mut [],
        };
        return matvec_with(w, x, &mut qs, out, &kernels, &pool);
    }
    if w.ty.is_kquant() {
        let nb = w.row_elems().div_ceil(QK_K);
        if nb <= 16 {
            let mut stack_q8k = [BlockQ8_K::default(); 16];
            let mut qs = QuantScratch {
                q8: &mut [],
                q8k: &mut stack_q8k[..nb],
            };
            return matvec_with(w, x, &mut qs, out, &kernels, &pool);
        }
        let mut heap_q8k = vec![BlockQ8_K::default(); nb];
        let mut qs = QuantScratch {
            q8: &mut [],
            q8k: &mut heap_q8k,
        };
        return matvec_with(w, x, &mut qs, out, &kernels, &pool);
    }
    let mut qs = QuantScratch {
        q8: &mut [],
        q8k: &mut [],
    };
    matvec_with(w, x, &mut qs, out, &kernels, &pool)
}

/// Tích vô hướng của hàng `row` với `x`, cộng dồn bằng f32.
pub fn dot_row(w: &TensorView<'_>, row: usize, x: &[f32]) -> Result<f32> {
    let row_elems = w.row_elems();
    if x.len() != row_elems {
        return Err(AppError::ShapeMismatch {
            tensor: format!("{}.input", w.name),
            expected: vec![row_elems],
            got: vec![x.len()],
        });
    }
    w.ensure_compute_supported()?;
    let row_bytes = w.row_bytes()?;
    let start = row
        .checked_mul(row_bytes)
        .ok_or_else(|| AppError::bad_gguf(format!("{}: dot_row offset tràn", w.name)))?;
    let end = start
        .checked_add(row_bytes)
        .ok_or_else(|| AppError::bad_gguf(format!("{}: dot_row offset tràn", w.name)))?;
    let bytes = w
        .data
        .get(start..end)
        .ok_or_else(|| AppError::bad_gguf(format!("{}: hàng {row} vượt dữ liệu", w.name)))?;

    let kernels = KernelTable::auto_detect();
    match w.ty {
        GgmlType::F32 => Ok((kernels.dot_f32_bytes)(bytes, x)),
        GgmlType::F16 => Ok((kernels.dot_f16)(bytes, x)),
        GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Iq4Nl => {
            let nb = row_elems / QK;
            let mut x_q8 = vec![BlockQ8_0::default(); nb];
            quantize_row_q8_0(x, &mut x_q8)?;
            let f = match w.ty {
                GgmlType::Q8_0 => kernels.dot_q8_q8,
                GgmlType::Q5_0 => kernels.dot_q5_0_q8,
                GgmlType::Iq4Nl => kernels.dot_iq4_nl_q8,
                _ => kernels.dot_q4_q8,
            };
            Ok(f(bytes, &x_q8))
        }
        GgmlType::Q4_K | GgmlType::Q6_K => {
            let nb = row_elems / QK_K;
            let mut x_q8k = vec![BlockQ8_K::default(); nb];
            quantize_row_q8_k(x, &mut x_q8k)?;
            let f = if w.ty == GgmlType::Q4_K {
                kernels.dot_q4_k_q8_k
            } else {
                kernels.dot_q6_k_q8_k
            };
            Ok(f(bytes, &x_q8k))
        }
        GgmlType::Other(other) => Err(AppError::UnsupportedTensorType(other)),
    }
}

/// `y = W · x` trả về vector mới. Tiện cho test; đường nóng dùng `matvec_with`.
pub fn matvec_alloc(w: &TensorView<'_>, x: &[f32]) -> Result<Vec<f32>> {
    let mut out = vec![0f32; w.rows()];
    matvec(w, x, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linear(values: &[f32], dims: Vec<usize>) -> (Vec<u8>, Vec<usize>) {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        (bytes, dims)
    }

    #[test]
    fn matvec_matches_manual_product() {
        let (bytes, dims) = linear(&[1., 2., 3., 4., 5., 6.], vec![2, 3]);
        let view = TensorView::new(&bytes, &dims, GgmlType::F32);
        let out = matvec_alloc(&view, &[1., 1., 1.]).unwrap();
        assert_eq!(out, vec![6., 15.]);
    }

    #[test]
    fn matvec_identity() {
        let (bytes, dims) = linear(&[1., 0., 0., 1.], vec![2, 2]);
        let view = TensorView::new(&bytes, &dims, GgmlType::F32);
        let out = matvec_alloc(&view, &[3., -4.]).unwrap();
        assert_eq!(out, vec![3., -4.]);
    }

    #[test]
    fn rejects_wrong_x_length() {
        let (bytes, dims) = linear(&[1., 0., 0., 1.], vec![2, 2]);
        let view = TensorView::new(&bytes, &dims, GgmlType::F32);
        let mut out = [0f32; 2];
        assert!(matvec(&view, &[1.], &mut out).is_err());
    }

    #[test]
    fn rejects_wrong_out_length() {
        let (bytes, dims) = linear(&[1., 0., 0., 1.], vec![2, 2]);
        let view = TensorView::new(&bytes, &dims, GgmlType::F32);
        let mut out = [0f32; 3];
        assert!(matvec(&view, &[1., 2.], &mut out).is_err());
    }

    #[test]
    fn f16_row_matches_f32() {
        let mut bytes = Vec::new();
        for v in [0.5f32, 1.5, -2.0, 4.0] {
            bytes.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
        }
        let dims = vec![2, 2];
        let view = TensorView::new(&bytes, &dims, GgmlType::F16);
        let out = matvec_alloc(&view, &[2., 1.]).unwrap();
        assert_eq!(out, vec![2.5, 0.0]);
    }
}
