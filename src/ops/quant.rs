//! Lượng tử hoá và giải nén khối `Q8_0` (34 byte) và `Q4_0` (18 byte).
//!
//! Kích thước khối cố định `QK = 32` phần tử (theo `docs/B-v1-spec.md §5`).
//! - `BlockQ8_0`: bộ đệm kích hoạt trong RAM (`#[repr(C, align(32))]`), giữ `d: f32`.
//! - `Q8_0` trên đĩa: 2 byte `d` (`f16` LE) + 32 × `i8` trong `[-127, 127]`.
//! - `Q4_0` trên đĩa: 2 byte `d` (`f16` LE) + 16 byte `qs` (nibble thấp `0..16`, nibble cao `16..32`, offset `8`).

use crate::error::{AppError, Result};

/// Số phần tử trên mỗi khối lượng tử hoá.
pub const QK: usize = 32;

/// Số byte của một khối `Q8_0` trên đĩa (`f16` scale + 32 × `i8`).
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// Số byte của một khối `Q4_0` trên đĩa (`f16` scale + 16 × `u8` nibble).
pub const Q4_0_BLOCK_BYTES: usize = 18;

/// Số byte của một khối `Q5_0` trên đĩa (`f16` scale + `u32` high-bits + 16 × `u8` nibble).
pub const Q5_0_BLOCK_BYTES: usize = 22;

/// Số byte của một khối `IQ4_NL` trên đĩa (`f16` scale + 16 × `u8` nibble).
pub const IQ4_NL_BLOCK_BYTES: usize = 18;

/// Bảng 16 tâm lượng tử phi tuyến chuẩn GGML cho `IQ4_NL`.
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Khối `Q8_0` trong RAM cho vector kích hoạt (`Scratch.x_q8`), căn lề 32-byte.
///
/// Đặt `qs` ở offset 0 để `_mm256_load_si256` / `_mm256_loadu_si256` truy cập trực tiếp.
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BlockQ8_0 {
    pub qs: [i8; QK],
    pub d: f32,
}

#[inline]
fn validate_row_len(len: usize, what: &str) -> Result<usize> {
    if !len.is_multiple_of(QK) {
        return Err(AppError::InvalidInput(format!(
            "{what}: độ dài {len} không chia hết cho {QK}"
        )));
    }
    Ok(len / QK)
}

/// Kiểm tra kích thước chung cho các hàm fused norm/swiglu + quantize.
pub(crate) fn check_fused_quant_dims(
    what: &str,
    secondary_field: &str,
    primary_len: usize,
    secondary_len: usize,
    dst_len: usize,
    block_elems: usize,
) -> Result<usize> {
    if secondary_len != primary_len {
        return Err(AppError::ShapeMismatch {
            tensor: format!("{what}.{secondary_field}"),
            expected: vec![primary_len],
            got: vec![secondary_len],
        });
    }
    if !primary_len.is_multiple_of(block_elems) {
        return Err(AppError::InvalidInput(format!(
            "{what}: độ dài {primary_len} không chia hết cho {block_elems}"
        )));
    }
    let nb = primary_len / block_elems;
    if dst_len < nb {
        return Err(AppError::ShapeMismatch {
            tensor: format!("{what}.dst"),
            expected: vec![nb],
            got: vec![dst_len],
        });
    }
    Ok(nb)
}

/// Lượng tử hoá một khối 32 phần tử `f32` sang `BlockQ8_0` (giữ `d: f32`, clamp `[-127, 127]`).
#[inline]
pub fn quantize_block_q8_0(src: &[f32; QK]) -> BlockQ8_0 {
    crate::ops::simd::quantize_block_q8_0_fast(src)
}

/// Lượng tử hoá cả hàng `src` sang `dst` (`BlockQ8_0`) mà không cấp phát.
pub fn quantize_row_q8_0(src: &[f32], dst: &mut [BlockQ8_0]) -> Result<()> {
    let n_blocks = validate_row_len(src.len(), "quantize_row_q8_0")?;
    if dst.len() < n_blocks {
        return Err(AppError::ShapeMismatch {
            tensor: "quantize_row_q8_0.dst".into(),
            expected: vec![n_blocks],
            got: vec![dst.len()],
        });
    }
    for (chunk, out) in src.chunks_exact(QK).zip(dst.iter_mut().take(n_blocks)) {
        let mut blk = [0f32; QK];
        blk.copy_from_slice(chunk);
        *out = quantize_block_q8_0(&blk);
    }
    Ok(())
}

/// Lượng tử hoá một khối 32 phần tử sang định dạng đĩa `Q8_0` (34 byte).
#[inline]
pub fn quantize_block_q8_0_disk(src: &[f32; QK], dst: &mut [u8; Q8_0_BLOCK_BYTES]) {
    let mut amax = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let d_f16 = half::f16::from_f32(amax / 127.0);
    let d = d_f16.to_f32();
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    dst[0..2].copy_from_slice(&d_f16.to_bits().to_le_bytes());
    for i in 0..QK {
        let q = (src[i] * id).round().clamp(-127.0, 127.0) as i8;
        dst[2 + i] = q as u8;
    }
}

/// Lượng tử hoá cả hàng `src` sang byte đĩa `Q8_0`.
pub fn quantize_row_q8_0_disk(src: &[f32], dst: &mut [u8]) -> Result<()> {
    let n_blocks = validate_row_len(src.len(), "quantize_row_q8_0_disk")?;
    let want_bytes = n_blocks * Q8_0_BLOCK_BYTES;
    if dst.len() != want_bytes {
        return Err(AppError::ShapeMismatch {
            tensor: "q8_0_disk".into(),
            expected: vec![want_bytes],
            got: vec![dst.len()],
        });
    }
    for (chunk, out) in src
        .chunks_exact(QK)
        .zip(dst.chunks_exact_mut(Q8_0_BLOCK_BYTES))
    {
        let mut blk = [0f32; QK];
        blk.copy_from_slice(chunk);
        let mut out_blk = [0u8; Q8_0_BLOCK_BYTES];
        quantize_block_q8_0_disk(&blk, &mut out_blk);
        out.copy_from_slice(&out_blk);
    }
    Ok(())
}

/// Giải nén một khối `Q8_0` (34 byte) ra 32 phần tử `f32`.
#[inline]
pub fn dequantize_block_q8_0(src: &[u8; Q8_0_BLOCK_BYTES], dst: &mut [f32; QK]) {
    let d = half::f16::from_bits(u16::from_le_bytes([src[0], src[1]])).to_f32();
    for i in 0..QK {
        dst[i] = d * (src[2 + i] as i8 as f32);
    }
}

/// Giải nén hàng byte `Q8_0` ra `dst` (`f32`) mà không cấp phát.
pub fn dequantize_row_q8_0(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let n_blocks = validate_row_len(dst.len(), "dequantize_row_q8_0")?;
    let want_bytes = n_blocks * Q8_0_BLOCK_BYTES;
    if src.len() != want_bytes {
        return Err(AppError::bad_gguf(format!(
            "q8_0: {} byte cho {} phần tử (cần {want_bytes})",
            src.len(),
            dst.len()
        )));
    }
    for (wb, out) in src
        .chunks_exact(Q8_0_BLOCK_BYTES)
        .zip(dst.chunks_exact_mut(QK))
    {
        let mut in_blk = [0u8; Q8_0_BLOCK_BYTES];
        in_blk.copy_from_slice(wb);
        let mut out_blk = [0f32; QK];
        dequantize_block_q8_0(&in_blk, &mut out_blk);
        out.copy_from_slice(&out_blk);
    }
    Ok(())
}

/// Lượng tử hoá một khối 32 phần tử sang định dạng đĩa `Q4_0` (18 byte) chuẩn GGML.
///
/// Nibble thấp (`& 0x0F`) chứa phần tử `0..16`; nibble cao (`>> 4`) chứa phần tử `16..32`.
#[inline]
pub fn quantize_block_q4_0(src: &[f32; QK], dst: &mut [u8; Q4_0_BLOCK_BYTES]) {
    let mut amax = 0.0f32;
    let mut max_val = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > amax {
            amax = a;
            max_val = v;
        }
    }
    let d_f16 = half::f16::from_f32(if max_val == 0.0 { 0.0 } else { max_val / -8.0 });
    let d = d_f16.to_f32();
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };

    dst[0..2].copy_from_slice(&d_f16.to_bits().to_le_bytes());
    for j in 0..16 {
        let q0 = ((src[j] * id + 8.5).floor() as i32).clamp(0, 15) as u8;
        let q1 = ((src[j + 16] * id + 8.5).floor() as i32).clamp(0, 15) as u8;
        dst[2 + j] = q0 | (q1 << 4);
    }
}

/// Lượng tử hoá cả hàng `src` sang byte đĩa `Q4_0`.
pub fn quantize_row_q4_0(src: &[f32], dst: &mut [u8]) -> Result<()> {
    let n_blocks = validate_row_len(src.len(), "quantize_row_q4_0")?;
    let want_bytes = n_blocks * Q4_0_BLOCK_BYTES;
    if dst.len() != want_bytes {
        return Err(AppError::ShapeMismatch {
            tensor: "q4_0".into(),
            expected: vec![want_bytes],
            got: vec![dst.len()],
        });
    }
    for (chunk, out) in src
        .chunks_exact(QK)
        .zip(dst.chunks_exact_mut(Q4_0_BLOCK_BYTES))
    {
        let mut blk = [0f32; QK];
        blk.copy_from_slice(chunk);
        let mut out_blk = [0u8; Q4_0_BLOCK_BYTES];
        quantize_block_q4_0(&blk, &mut out_blk);
        out.copy_from_slice(&out_blk);
    }
    Ok(())
}

/// Giải nén một khối `Q4_0` (18 byte) ra 32 phần tử `f32`.
#[inline]
pub fn dequantize_block_q4_0(src: &[u8; Q4_0_BLOCK_BYTES], dst: &mut [f32; QK]) {
    let d = half::f16::from_bits(u16::from_le_bytes([src[0], src[1]])).to_f32();
    for j in 0..16 {
        let b = src[2 + j];
        let v_lo = ((b & 0x0F) as i32 - 8) as f32;
        let v_hi = ((b >> 4) as i32 - 8) as f32;
        dst[j] = d * v_lo;
        dst[j + 16] = d * v_hi;
    }
}

/// Giải nén hàng byte `Q4_0` ra `dst` (`f32`) mà không cấp phát.
pub fn dequantize_row_q4_0(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let n_blocks = validate_row_len(dst.len(), "dequantize_row_q4_0")?;
    let want_bytes = n_blocks * Q4_0_BLOCK_BYTES;
    if src.len() != want_bytes {
        return Err(AppError::bad_gguf(format!(
            "q4_0: {} byte cho {} phần tử (cần {want_bytes})",
            src.len(),
            dst.len()
        )));
    }
    for (wb, out) in src
        .chunks_exact(Q4_0_BLOCK_BYTES)
        .zip(dst.chunks_exact_mut(QK))
    {
        let mut in_blk = [0u8; Q4_0_BLOCK_BYTES];
        in_blk.copy_from_slice(wb);
        let mut out_blk = [0f32; QK];
        dequantize_block_q4_0(&in_blk, &mut out_blk);
        out.copy_from_slice(&out_blk);
    }
    Ok(())
}

/// Lượng tử hoá một khối 32 phần tử sang định dạng đĩa `Q5_0` (22 byte) chuẩn GGML.
///
/// Bố cục: `d: f16 (2 B)` + `qh: u32 (4 B)` + `qs: [u8; 16]` (nibble thấp `0..16`, cao `16..32`, offset `16`).
#[inline]
pub fn quantize_block_q5_0(src: &[f32; QK], dst: &mut [u8; Q5_0_BLOCK_BYTES]) {
    let mut amax = 0.0f32;
    let mut max_val = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > amax {
            amax = a;
            max_val = v;
        }
    }
    let d_f16 = half::f16::from_f32(if max_val == 0.0 { 0.0 } else { max_val / -16.0 });
    let d = d_f16.to_f32();
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };

    dst[0..2].copy_from_slice(&d_f16.to_bits().to_le_bytes());
    let mut qh = 0u32;
    for j in 0..16 {
        let q0 = ((src[j] * id + 16.5).floor() as i32).clamp(0, 31) as u8;
        let q1 = ((src[j + 16] * id + 16.5).floor() as i32).clamp(0, 31) as u8;
        qh |= ((u32::from(q0) >> 4) << j) | ((u32::from(q1) >> 4) << (j + 16));
        dst[6 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
    }
    dst[2..6].copy_from_slice(&qh.to_le_bytes());
}

/// Lượng tử hoá cả hàng `src` sang byte đĩa `Q5_0`.
pub fn quantize_row_q5_0(src: &[f32], dst: &mut [u8]) -> Result<()> {
    let n_blocks = validate_row_len(src.len(), "quantize_row_q5_0")?;
    let want_bytes = n_blocks * Q5_0_BLOCK_BYTES;
    if dst.len() != want_bytes {
        return Err(AppError::ShapeMismatch {
            tensor: "q5_0".into(),
            expected: vec![want_bytes],
            got: vec![dst.len()],
        });
    }
    for (chunk, out) in src
        .chunks_exact(QK)
        .zip(dst.chunks_exact_mut(Q5_0_BLOCK_BYTES))
    {
        let mut blk = [0f32; QK];
        blk.copy_from_slice(chunk);
        let mut out_blk = [0u8; Q5_0_BLOCK_BYTES];
        quantize_block_q5_0(&blk, &mut out_blk);
        out.copy_from_slice(&out_blk);
    }
    Ok(())
}

/// Giải nén một khối `Q5_0` (22 byte) ra 32 phần tử `f32`.
#[inline]
pub fn dequantize_block_q5_0(src: &[u8; Q5_0_BLOCK_BYTES], dst: &mut [f32; QK]) {
    let d = half::f16::from_bits(u16::from_le_bytes([src[0], src[1]])).to_f32();
    let qh = u32::from_le_bytes([src[2], src[3], src[4], src[5]]);
    for j in 0..16 {
        let b = src[6 + j];
        let xh_0 = ((qh >> j) & 1) << 4;
        let xh_1 = ((qh >> (j + 16)) & 1) << 4;
        let q0 = (u32::from(b & 0x0F) | xh_0) as i32 - 16;
        let q1 = (u32::from(b >> 4) | xh_1) as i32 - 16;
        dst[j] = d * (q0 as f32);
        dst[j + 16] = d * (q1 as f32);
    }
}

/// Giải nén hàng byte `Q5_0` ra `dst` (`f32`) mà không cấp phát.
pub fn dequantize_row_q5_0(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let n_blocks = validate_row_len(dst.len(), "dequantize_row_q5_0")?;
    let want_bytes = n_blocks * Q5_0_BLOCK_BYTES;
    if src.len() != want_bytes {
        return Err(AppError::bad_gguf(format!(
            "q5_0: {} byte cho {} phần tử (cần {want_bytes})",
            src.len(),
            dst.len()
        )));
    }
    for (wb, out) in src
        .chunks_exact(Q5_0_BLOCK_BYTES)
        .zip(dst.chunks_exact_mut(QK))
    {
        let mut in_blk = [0u8; Q5_0_BLOCK_BYTES];
        in_blk.copy_from_slice(wb);
        let mut out_blk = [0f32; QK];
        dequantize_block_q5_0(&in_blk, &mut out_blk);
        out.copy_from_slice(&out_blk);
    }
    Ok(())
}

/// Tìm chỉ số `k ∈ 0..16` nhỏ nhất cực tiểu hoá `|x - d * KVALUES_IQ4NL[k]|`.
#[inline]
fn nearest_iq4_nl_idx(x: f32, d: f32) -> u8 {
    let mut best_k = 0u8;
    let mut best_err = (x - d * (KVALUES_IQ4NL[0] as f32)).abs();
    for (k, &lv) in KVALUES_IQ4NL.iter().enumerate().skip(1) {
        let err = (x - d * (lv as f32)).abs();
        if err < best_err {
            best_err = err;
            best_k = k as u8;
        }
    }
    best_k
}

/// Lượng tử hoá một khối 32 phần tử sang định dạng đĩa `IQ4_NL` (18 byte) chuẩn GGML
/// (khởi tạo `d0 = max_val / -127.0`, tinh chỉnh LS 1 bước rồi gán lại với `d: f16`).
#[inline]
pub fn quantize_block_iq4_nl(src: &[f32; QK], dst: &mut [u8; IQ4_NL_BLOCK_BYTES]) {
    let mut amax = 0.0f32;
    let mut max_val = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > amax {
            amax = a;
            max_val = v;
        }
    }
    if max_val == 0.0 {
        dst.fill(0);
        return;
    }

    let d0 = max_val / -127.0;
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for &v in src {
        let k = nearest_iq4_nl_idx(v, d0);
        let lv = KVALUES_IQ4NL[k as usize] as f32;
        num += v * lv;
        den += lv * lv;
    }
    let d_f16 = half::f16::from_f32(if den > 0.0 { num / den } else { d0 });
    let d = d_f16.to_f32();
    dst[0..2].copy_from_slice(&d_f16.to_bits().to_le_bytes());
    if d == 0.0 {
        dst[2..18].fill(0);
        return;
    }
    for j in 0..16 {
        let q0 = nearest_iq4_nl_idx(src[j], d);
        let q1 = nearest_iq4_nl_idx(src[j + 16], d);
        dst[2 + j] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
    }
}

/// Lượng tử hoá cả hàng `src` sang byte đĩa `IQ4_NL`.
pub fn quantize_row_iq4_nl(src: &[f32], dst: &mut [u8]) -> Result<()> {
    let n_blocks = validate_row_len(src.len(), "quantize_row_iq4_nl")?;
    let want_bytes = n_blocks * IQ4_NL_BLOCK_BYTES;
    if dst.len() != want_bytes {
        return Err(AppError::ShapeMismatch {
            tensor: "iq4_nl".into(),
            expected: vec![want_bytes],
            got: vec![dst.len()],
        });
    }
    for (chunk, out) in src
        .chunks_exact(QK)
        .zip(dst.chunks_exact_mut(IQ4_NL_BLOCK_BYTES))
    {
        let mut blk = [0f32; QK];
        blk.copy_from_slice(chunk);
        let mut out_blk = [0u8; IQ4_NL_BLOCK_BYTES];
        quantize_block_iq4_nl(&blk, &mut out_blk);
        out.copy_from_slice(&out_blk);
    }
    Ok(())
}

/// Giải nén một khối `IQ4_NL` (18 byte) ra 32 phần tử `f32`.
#[inline]
pub fn dequantize_block_iq4_nl(src: &[u8; IQ4_NL_BLOCK_BYTES], dst: &mut [f32; QK]) {
    let d = half::f16::from_bits(u16::from_le_bytes([src[0], src[1]])).to_f32();
    for j in 0..16 {
        let b = src[2 + j];
        dst[j] = d * (KVALUES_IQ4NL[(b & 0x0F) as usize] as f32);
        dst[j + 16] = d * (KVALUES_IQ4NL[(b >> 4) as usize] as f32);
    }
}

/// Giải nén hàng byte `IQ4_NL` ra `dst` (`f32`) mà không cấp phát.
pub fn dequantize_row_iq4_nl(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let n_blocks = validate_row_len(dst.len(), "dequantize_row_iq4_nl")?;
    let want_bytes = n_blocks * IQ4_NL_BLOCK_BYTES;
    if src.len() != want_bytes {
        return Err(AppError::bad_gguf(format!(
            "iq4_nl: {} byte cho {} phần tử (cần {want_bytes})",
            src.len(),
            dst.len()
        )));
    }
    for (wb, out) in src
        .chunks_exact(IQ4_NL_BLOCK_BYTES)
        .zip(dst.chunks_exact_mut(QK))
    {
        let mut in_blk = [0u8; IQ4_NL_BLOCK_BYTES];
        in_blk.copy_from_slice(wb);
        let mut out_blk = [0f32; QK];
        dequantize_block_iq4_nl(&in_blk, &mut out_blk);
        out.copy_from_slice(&out_blk);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_q8_0_roundtrip() {
        for seed in [1u32, 7, 42, 99] {
            let mut x = [0f32; 64];
            for (i, slot) in x.iter_mut().enumerate() {
                let s = ((i as f32 + seed as f32) * 0.37).sin();
                *slot = s * 3.5;
            }
            let mut bytes = [0u8; 2 * Q8_0_BLOCK_BYTES];
            quantize_row_q8_0_disk(&x, &mut bytes).unwrap();
            let mut out = [0f32; 64];
            dequantize_row_q8_0(&bytes, &mut out).unwrap();

            for (b_idx, (orig_blk, dec_blk)) in
                x.chunks_exact(QK).zip(out.chunks_exact(QK)).enumerate()
            {
                let d_bits = u16::from_le_bytes([
                    bytes[b_idx * Q8_0_BLOCK_BYTES],
                    bytes[b_idx * Q8_0_BLOCK_BYTES + 1],
                ]);
                let d = half::f16::from_bits(d_bits).to_f32();
                for (a, b) in orig_blk.iter().zip(dec_blk.iter()) {
                    assert!(
                        (a - b).abs() <= 0.5 * d + 1e-4,
                        "seed={seed}: {a} vs {b} (d={d})"
                    );
                }
            }
        }
    }

    #[test]
    fn test_q8_0_activation_clamps_to_127() {
        let mut x = [0f32; QK];
        x[0] = -10.0;
        x[1] = 10.0;
        let mut blocks = [BlockQ8_0::default(); 1];
        quantize_row_q8_0(&x, &mut blocks).unwrap();
        assert_eq!(blocks[0].qs[0], -127);
        assert_eq!(blocks[0].qs[1], 127);
        assert!(blocks[0].qs.iter().all(|&q| (-127..=127).contains(&q)));
    }

    #[test]
    fn test_q4_0_roundtrip() {
        // Bao quát cả biên -8..+7 và khối toàn 0
        let mut x = [0f32; 64];
        for (i, slot) in x.iter_mut().enumerate().take(16) {
            *slot = (i as i32 - 8) as f32 * 0.25; // [-2.0, 1.75]
        }
        x[16] = -2.0;
        // khối thứ hai toàn 0

        let mut bytes = [0u8; 2 * Q4_0_BLOCK_BYTES];
        quantize_row_q4_0(&x, &mut bytes).unwrap();
        let mut out = [0f32; 64];
        dequantize_row_q4_0(&bytes, &mut out).unwrap();

        let d0 = half::f16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32();
        for i in 0..QK {
            assert!(
                (x[i] - out[i]).abs() <= 0.5 * d0.abs() + 1e-4,
                "idx={i}: {} vs {} (d={d0})",
                x[i],
                out[i]
            );
        }
        assert!(out[QK..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_q4_0_nibble_layout() {
        // Chỉ phần tử 0 và phần tử 16 khác 0 → phải nằm ở nibble thấp và nibble cao của byte qs[0]
        let mut x = [0.0f32; QK];
        x[0] = -8.0; // min (d = -8/-8 = 1.0 → q0 = (-8*1 + 8.5) = 0 → -8)
        x[16] = 7.0; // q1 = (7*1 + 8.5) = 15 → +7

        let mut bytes = [0u8; Q4_0_BLOCK_BYTES];
        quantize_block_q4_0(&x, &mut bytes);

        // Byte 2 là qs[0]: nibble thấp = q0 (0), nibble cao = q1 (15) => 0xF0
        assert_eq!(bytes[2] & 0x0F, 0, "phần tử 0 phải nằm ở nibble thấp");
        assert_eq!(bytes[2] >> 4, 15, "phần tử 16 phải nằm ở nibble cao");
        // Các byte khác phải ứng với 0 -> nibble = 8 => 0x88
        for &b in &bytes[3..] {
            assert_eq!(b, 0x88);
        }

        let mut dec = [0.0f32; QK];
        dequantize_block_q4_0(&bytes, &mut dec);
        assert!((dec[0] - (-8.0)).abs() < 1e-3);
        assert!((dec[16] - 7.0).abs() < 1e-3);
        for (i, &v) in dec.iter().enumerate() {
            if i != 0 && i != 16 {
                assert_eq!(v, 0.0, "phần tử {i} phải bằng 0");
            }
        }
    }

    #[test]
    fn test_q5_0_roundtrip() {
        let mut x = [0.0f32; QK];
        for (i, s) in x.iter_mut().enumerate() {
            *s = ((i as f32) - 15.5) * 0.125;
        }
        x[0] = -16.0;
        x[16] = 15.0;
        let mut bytes = [0u8; Q5_0_BLOCK_BYTES];
        quantize_block_q5_0(&x, &mut bytes);
        let mut dec = [0.0f32; QK];
        dequantize_block_q5_0(&bytes, &mut dec);
        assert!((dec[0] - (-16.0)).abs() < 1e-3);
        assert!((dec[16] - 15.0).abs() < 1e-3);
        for (a, b) in x.iter().zip(dec.iter()) {
            assert!((a - b).abs() <= 0.55, "{a} vs {b}");
        }
    }

    #[test]
    fn test_iq4_nl_roundtrip() {
        let mut x = [0.0f32; QK];
        for (i, s) in x.iter_mut().enumerate() {
            *s = KVALUES_IQ4NL[i % 16] as f32 * 0.01;
        }
        let mut bytes = [0u8; IQ4_NL_BLOCK_BYTES];
        quantize_block_iq4_nl(&x, &mut bytes);
        let mut dec = [0.0f32; QK];
        dequantize_block_iq4_nl(&bytes, &mut dec);
        for (a, b) in x.iter().zip(dec.iter()) {
            assert!((a - b).abs() <= 0.02, "{a} vs {b}");
        }
        // Zero block
        let zeros = [0.0f32; QK];
        quantize_block_iq4_nl(&zeros, &mut bytes);
        dequantize_block_iq4_nl(&bytes, &mut dec);
        assert!(dec.iter().all(|&v| v == 0.0));
    }
}
