//! Lượng tử hoá và giải nén K-quants: `Q4_K` (144 byte), `Q6_K` (210 byte), và `BlockQ8_K`.
//!
//! Kích thước super-block cố định `QK_K = 256` phần tử theo chuẩn GGML (`docs/B-v2-spec.md §5.1`).
//! - `Q4_K`: 2B `d` (`f16`) + 2B `dmin` (`f16`) + 12B `scales` (6-bit packed) + 128B `qs` (4 nhóm × 32B).
//! - `Q6_K`: 128B `ql` + 64B `qh` + 16B `scales` (`i8`) + 2B `d` (`f16` nằm CUỐI khối).
//! - `BlockQ8_K`: bộ đệm kích hoạt trong RAM (`#[repr(C, align(32))]`), giữ `qs: [i8; 256]`, `bsums: [i16; 16]`, `d: f32`.

use crate::error::{AppError, Result};

/// Số phần tử mỗi super-block K-quant.
pub const QK_K: usize = 256;

/// Số byte mảng scales đóng gói 6-bit trong `Q4_K`.
pub const K_SCALE_SIZE: usize = 12;

/// Số byte của một khối `Q4_K` trên đĩa.
pub const Q4_K_BLOCK_BYTES: usize = 144;

/// Số byte của một khối `Q6_K` trên đĩa.
pub const Q6_K_BLOCK_BYTES: usize = 210;

/// Khối `Q8_K` trong RAM cho vector kích hoạt (`Scratch.x_q8k`), căn lề 32-byte.
///
/// Đặt `qs` ở offset 0 để `_mm256_load_si256` / `_mm512_loadu_si512` truy cập trực tiếp.
#[repr(C, align(32))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockQ8_K {
    pub qs: [i8; QK_K],
    pub bsums: [i16; QK_K / 16],
    pub d: f32,
}

impl Default for BlockQ8_K {
    fn default() -> Self {
        Self {
            qs: [0i8; QK_K],
            bsums: [0i16; QK_K / 16],
            d: 0.0,
        }
    }
}

#[inline]
fn validate_k_len(len: usize, what: &str) -> Result<usize> {
    if !len.is_multiple_of(QK_K) {
        return Err(AppError::InvalidInput(format!(
            "{what}: độ dài {len} không chia hết cho {QK_K}"
        )));
    }
    Ok(len / QK_K)
}

#[inline]
pub(crate) fn copy_arr<const N: usize>(slice: &[u8]) -> [u8; N] {
    let mut out = [0u8; N];
    out.copy_from_slice(&slice[..N]);
    out
}

/// Giải mã 12 byte `scales` của `Q4_K` thành `([sc; 8], [m; 8])` đúng từng bit theo `get_scale_min_k4` GGML.
#[inline]
pub fn unpack_q4_k_scales(scales: &[u8; K_SCALE_SIZE]) -> ([u8; 8], [u8; 8]) {
    let mut sc = [0u8; 8];
    let mut m = [0u8; 8];
    for j in 0..4 {
        sc[j] = scales[j] & 63;
        m[j] = scales[j + 4] & 63;
    }
    for j in 4..8 {
        sc[j] = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        m[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }
    (sc, m)
}

/// Đóng gói 8 scale 6-bit (`0..=63`) và 8 min 6-bit (`0..=63`) thành 12 byte chuẩn `Q4_K`.
#[inline]
pub fn pack_q4_k_scales(sc: &[u8; 8], m: &[u8; 8]) -> [u8; K_SCALE_SIZE] {
    let mut out = [0u8; K_SCALE_SIZE];
    for j in 0..4 {
        out[j] = (sc[j] & 0x3F) | ((sc[j + 4] & 0x30) << 2);
        out[j + 4] = (m[j] & 0x3F) | ((m[j + 4] & 0x30) << 2);
        out[j + 8] = (sc[j + 4] & 0x0F) | ((m[j + 4] & 0x0F) << 4);
    }
    out
}

/// Lượng tử hoá một super-block 256 phần tử `f32` sang `BlockQ8_K` (clamp `[-127, 127]` + `bsums`).
#[inline]
pub fn quantize_block_q8_k(src: &[f32; QK_K]) -> BlockQ8_K {
    crate::ops::simd::quantize_block_q8_k_fast(src)
}

/// Lượng tử hoá cả hàng `src` sang `dst` (`BlockQ8_K`) mà không cấp phát.
pub fn quantize_row_q8_k(src: &[f32], dst: &mut [BlockQ8_K]) -> Result<()> {
    let n_blocks = validate_k_len(src.len(), "quantize_row_q8_k")?;
    if dst.len() < n_blocks {
        return Err(AppError::ShapeMismatch {
            tensor: "quantize_row_q8_k.dst".into(),
            expected: vec![n_blocks],
            got: vec![dst.len()],
        });
    }
    for (chunk, out) in src.chunks_exact(QK_K).zip(dst.iter_mut().take(n_blocks)) {
        let mut blk = [0f32; QK_K];
        blk.copy_from_slice(chunk);
        *out = quantize_block_q8_k(&blk);
    }
    Ok(())
}

/// Lượng tử hoá một super-block 256 phần tử `f32` sang `Q4_K` (144 byte).
pub fn quantize_block_q4_k(src: &[f32; QK_K], dst: &mut [u8; Q4_K_BLOCK_BYTES]) {
    let mut sub_scales = [0.0f32; 8];
    let mut sub_mins = [0.0f32; 8];
    let mut max_scale = 0.0f32;
    let mut max_min = 0.0f32;

    for (j, sub) in src.chunks_exact(32).enumerate() {
        let mut min_v = 0.0f32;
        let mut max_v = sub[0];
        for &v in sub {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        let scale = ((max_v - min_v) / 15.0).max(0.0);
        let the_min = (-min_v).max(0.0);
        sub_scales[j] = scale;
        sub_mins[j] = the_min;
        if scale > max_scale {
            max_scale = scale;
        }
        if the_min > max_min {
            max_min = the_min;
        }
    }

    let d_f16 = half::f16::from_f32(max_scale / 63.0);
    let dmin_f16 = half::f16::from_f32(max_min / 63.0);
    let d = d_f16.to_f32();
    let dmin = dmin_f16.to_f32();

    dst[0..2].copy_from_slice(&d_f16.to_bits().to_le_bytes());
    dst[2..4].copy_from_slice(&dmin_f16.to_bits().to_le_bytes());

    let mut sc_q = [0u8; 8];
    let mut m_q = [0u8; 8];
    for j in 0..8 {
        sc_q[j] = if d != 0.0 {
            (sub_scales[j] / d).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
        m_q[j] = if dmin != 0.0 {
            (sub_mins[j] / dmin).round().clamp(0.0, 63.0) as u8
        } else {
            0
        };
    }

    let packed_scales = pack_q4_k_scales(&sc_q, &m_q);
    dst[4..16].copy_from_slice(&packed_scales);

    for c in 0..4 {
        let eff_d0 = d * (sc_q[2 * c] as f32);
        let eff_m0 = dmin * (m_q[2 * c] as f32);
        let eff_d1 = d * (sc_q[2 * c + 1] as f32);
        let eff_m1 = dmin * (m_q[2 * c + 1] as f32);

        let inv0 = if eff_d0 != 0.0 { 1.0 / eff_d0 } else { 0.0 };
        let inv1 = if eff_d1 != 0.0 { 1.0 / eff_d1 } else { 0.0 };

        let x0 = &src[c * 64..c * 64 + 32];
        let x1 = &src[c * 64 + 32..c * 64 + 64];
        for l in 0..32 {
            let q0 = ((x0[l] + eff_m0) * inv0).round().clamp(0.0, 15.0) as u8;
            let q1 = ((x1[l] + eff_m1) * inv1).round().clamp(0.0, 15.0) as u8;
            dst[16 + c * 32 + l] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
    }
}

/// Lượng tử hoá hàng `src` sang đĩa `Q4_K` (144 byte / 256 phần tử).
pub fn quantize_row_q4_k(src: &[f32], dst: &mut [u8]) -> Result<()> {
    let n_blocks = validate_k_len(src.len(), "quantize_row_q4_k")?;
    let want_bytes = n_blocks * Q4_K_BLOCK_BYTES;
    if dst.len() != want_bytes {
        return Err(AppError::ShapeMismatch {
            tensor: "q4_k".into(),
            expected: vec![want_bytes],
            got: vec![dst.len()],
        });
    }
    for (chunk, out) in src
        .chunks_exact(QK_K)
        .zip(dst.chunks_exact_mut(Q4_K_BLOCK_BYTES))
    {
        let mut blk = [0f32; QK_K];
        blk.copy_from_slice(chunk);
        let mut out_blk = [0u8; Q4_K_BLOCK_BYTES];
        quantize_block_q4_k(&blk, &mut out_blk);
        out.copy_from_slice(&out_blk);
    }
    Ok(())
}

/// Giải nén một super-block `Q4_K` (144 byte) ra 256 phần tử `f32`.
pub fn dequantize_block_q4_k(src: &[u8; Q4_K_BLOCK_BYTES], dst: &mut [f32; QK_K]) {
    let d = half::f16::from_bits(u16::from_le_bytes([src[0], src[1]])).to_f32();
    let dmin = half::f16::from_bits(u16::from_le_bytes([src[2], src[3]])).to_f32();
    let scales_arr = copy_arr::<K_SCALE_SIZE>(&src[4..16]);
    let (sc, m) = unpack_q4_k_scales(&scales_arr);

    for c in 0..4 {
        let d0 = d * (sc[2 * c] as f32);
        let m0 = dmin * (m[2 * c] as f32);
        let d1 = d * (sc[2 * c + 1] as f32);
        let m1 = dmin * (m[2 * c + 1] as f32);

        let base_y = c * 64;
        let base_q = 16 + c * 32;
        for l in 0..32 {
            let b = src[base_q + l];
            dst[base_y + l] = d0 * ((b & 0x0F) as f32) - m0;
            dst[base_y + 32 + l] = d1 * ((b >> 4) as f32) - m1;
        }
    }
}

/// Giải nén hàng byte `Q4_K` ra `dst` (`f32`) mà không cấp phát.
pub fn dequantize_row_q4_k(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let n_blocks = validate_k_len(dst.len(), "dequantize_row_q4_k")?;
    let want_bytes = n_blocks * Q4_K_BLOCK_BYTES;
    if src.len() != want_bytes {
        return Err(AppError::bad_gguf(format!(
            "q4_k: {} byte cho {} phần tử (cần {want_bytes})",
            src.len(),
            dst.len()
        )));
    }
    for (wb, out) in src
        .chunks_exact(Q4_K_BLOCK_BYTES)
        .zip(dst.chunks_exact_mut(QK_K))
    {
        let in_blk = copy_arr::<Q4_K_BLOCK_BYTES>(wb);
        let mut out_blk = [0f32; QK_K];
        dequantize_block_q4_k(&in_blk, &mut out_blk);
        out.copy_from_slice(&out_blk);
    }
    Ok(())
}

/// Lượng tử hoá một super-block 256 phần tử `f32` sang `Q6_K` (210 byte).
pub fn quantize_block_q6_k(src: &[f32; QK_K], dst: &mut [u8; Q6_K_BLOCK_BYTES]) {
    let mut ideal_scales = [0.0f32; 16];
    let mut max_sb_scale = 0.0f32;

    for (sb, sub) in src.chunks_exact(16).enumerate() {
        let mut amax = 0.0f32;
        for &v in sub {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        // Phạm vi lượng tử [-32, 31]; chia 31.0 tránh tràn ở cực dương lớn nhất.
        let s = amax / 31.0;
        ideal_scales[sb] = s;
        if s > max_sb_scale {
            max_sb_scale = s;
        }
    }

    let d_f16 = half::f16::from_f32(max_sb_scale / 127.0);
    let d = d_f16.to_f32();
    let mut q_u6 = [32u8; QK_K];
    let mut scales_i8 = [0i8; 16];

    for sb in 0..16 {
        let isc = if d != 0.0 {
            (ideal_scales[sb] / d).round().clamp(-127.0, 127.0) as i8
        } else {
            0
        };
        scales_i8[sb] = isc;
        dst[192 + sb] = isc as u8;
        let eff_d = d * (isc as f32);
        let inv = if eff_d != 0.0 { 1.0 / eff_d } else { 0.0 };
        let base = sb * 16;
        for j in 0..16 {
            q_u6[base + j] = (src[base + j] * inv + 32.0).round().clamp(0.0, 63.0) as u8;
        }
    }

    dst[208..210].copy_from_slice(&d_f16.to_bits().to_le_bytes());

    for n_idx in 0..2 {
        let y_base = n_idx * 128;
        let ql_base = n_idx * 64;
        let qh_base = 128 + n_idx * 32;
        for l in 0..32 {
            let u1 = q_u6[y_base + l];
            let u2 = q_u6[y_base + l + 32];
            let u3 = q_u6[y_base + l + 64];
            let u4 = q_u6[y_base + l + 96];

            dst[ql_base + l] = (u1 & 0x0F) | ((u3 & 0x0F) << 4);
            dst[ql_base + l + 32] = (u2 & 0x0F) | ((u4 & 0x0F) << 4);
            dst[qh_base + l] = ((u1 >> 4) & 3)
                | (((u2 >> 4) & 3) << 2)
                | (((u3 >> 4) & 3) << 4)
                | (((u4 >> 4) & 3) << 6);
        }
    }
}

/// Lượng tử hoá hàng `src` sang đĩa `Q6_K` (210 byte / 256 phần tử).
pub fn quantize_row_q6_k(src: &[f32], dst: &mut [u8]) -> Result<()> {
    let n_blocks = validate_k_len(src.len(), "quantize_row_q6_k")?;
    let want_bytes = n_blocks * Q6_K_BLOCK_BYTES;
    if dst.len() != want_bytes {
        return Err(AppError::ShapeMismatch {
            tensor: "q6_k".into(),
            expected: vec![want_bytes],
            got: vec![dst.len()],
        });
    }
    for (chunk, out) in src
        .chunks_exact(QK_K)
        .zip(dst.chunks_exact_mut(Q6_K_BLOCK_BYTES))
    {
        let mut blk = [0f32; QK_K];
        blk.copy_from_slice(chunk);
        let mut out_blk = [0u8; Q6_K_BLOCK_BYTES];
        quantize_block_q6_k(&blk, &mut out_blk);
        out.copy_from_slice(&out_blk);
    }
    Ok(())
}

/// Giải nén một super-block `Q6_K` (210 byte) ra 256 phần tử `f32`.
pub fn dequantize_block_q6_k(src: &[u8; Q6_K_BLOCK_BYTES], dst: &mut [f32; QK_K]) {
    let ql = &src[0..128];
    let qh = &src[128..192];
    let scales = &src[192..208];
    let d = half::f16::from_bits(u16::from_le_bytes([src[208], src[209]])).to_f32();

    for n_idx in 0..2 {
        let y_base = n_idx * 128;
        let ql_off = n_idx * 64;
        let qh_off = n_idx * 32;
        let sc_off = n_idx * 8;
        for l in 0..32 {
            let is = l / 16;
            let qh_b = qh[qh_off + l];
            let ql_lo = ql[ql_off + l];
            let ql_hi = ql[ql_off + l + 32];

            let q1 = ((ql_lo & 0x0F) | ((qh_b & 3) << 4)) as i32 - 32;
            let q2 = ((ql_hi & 0x0F) | (((qh_b >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql_lo >> 4) | (((qh_b >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql_hi >> 4) | (((qh_b >> 6) & 3) << 4)) as i32 - 32;

            dst[y_base + l] = d * (scales[sc_off + is] as i8 as f32) * (q1 as f32);
            dst[y_base + l + 32] = d * (scales[sc_off + is + 2] as i8 as f32) * (q2 as f32);
            dst[y_base + l + 64] = d * (scales[sc_off + is + 4] as i8 as f32) * (q3 as f32);
            dst[y_base + l + 96] = d * (scales[sc_off + is + 6] as i8 as f32) * (q4 as f32);
        }
    }
}

/// Giải nén hàng byte `Q6_K` ra `dst` (`f32`) mà không cấp phát.
pub fn dequantize_row_q6_k(src: &[u8], dst: &mut [f32]) -> Result<()> {
    let n_blocks = validate_k_len(dst.len(), "dequantize_row_q6_k")?;
    let want_bytes = n_blocks * Q6_K_BLOCK_BYTES;
    if src.len() != want_bytes {
        return Err(AppError::bad_gguf(format!(
            "q6_k: {} byte cho {} phần tử (cần {want_bytes})",
            src.len(),
            dst.len()
        )));
    }
    for (wb, out) in src
        .chunks_exact(Q6_K_BLOCK_BYTES)
        .zip(dst.chunks_exact_mut(QK_K))
    {
        let in_blk = copy_arr::<Q6_K_BLOCK_BYTES>(wb);
        let mut out_blk = [0f32; QK_K];
        dequantize_block_q6_k(&in_blk, &mut out_blk);
        out.copy_from_slice(&out_blk);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    #[test]
    fn test_q4_k_layout_and_roundtrip() {
        assert_eq!(Q4_K_BLOCK_BYTES, 144);
        assert_eq!(std::mem::offset_of!(BlockQ8_K, bsums), QK_K);
        assert_eq!(std::mem::align_of::<BlockQ8_K>(), 32);

        let sc = [1u8, 17, 33, 63, 2, 19, 44, 58];
        let m = [0u8, 12, 31, 60, 7, 25, 49, 63];
        let packed = pack_q4_k_scales(&sc, &m);
        let (u_sc, u_m) = unpack_q4_k_scales(&packed);
        assert_eq!(u_sc, sc);
        assert_eq!(u_m, m);

        let mut x = [0.0f32; 512];
        for (i, slot) in x.iter_mut().enumerate() {
            *slot = ((i as f32) * 0.173).sin() * 2.5 + ((i as f32) * 0.071).cos() * 0.8;
        }
        let mut bytes = vec![0u8; 2 * Q4_K_BLOCK_BYTES];
        quantize_row_q4_k(&x, &mut bytes).unwrap();
        let mut dec = vec![0.0f32; 512];
        dequantize_row_q4_k(&bytes, &mut dec).unwrap();

        let cos = cosine(&x, &dec);
        assert!(cos > 0.99, "Q4_K cosine quá thấp: {cos}");

        // Vector đối chiếu GGML 144-byte dựng tay kiểm tra cả nhánh j<4 và j>=4 của scales 6-bit.
        let expected_sc: [u8; 8] = [1, 2, 3, 4, 21, 37, 50, 63];
        let expected_m: [u8; 8] = [2, 4, 6, 8, 17, 35, 52, 61];
        let mut ggml_block = [0u8; Q4_K_BLOCK_BYTES];
        ggml_block[0..2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        ggml_block[2..4].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
        ggml_block[4..16].copy_from_slice(&[65, 130, 195, 196, 66, 132, 198, 200, 21, 53, 66, 223]);
        for (i, b) in ggml_block[16..144].iter_mut().enumerate() {
            let lo = ((i * 3 + 1) % 16) as u8;
            let hi = ((i * 5 + 7) % 16) as u8;
            *b = lo | (hi << 4);
        }
        let mut ggml_dec = vec![0.0f32; QK_K];
        dequantize_row_q4_k(&ggml_block, &mut ggml_dec).unwrap();
        for g in 0..4 {
            let sc0 = expected_sc[g * 2] as f32;
            let m0 = expected_m[g * 2] as f32;
            let sc1 = expected_sc[g * 2 + 1] as f32;
            let m1 = expected_m[g * 2 + 1] as f32;
            for l in 0..32 {
                let raw = ggml_block[16 + g * 32 + l];
                let want_lo = 1.0 * sc0 * ((raw & 0x0F) as f32) - 0.5 * m0;
                let want_hi = 1.0 * sc1 * ((raw >> 4) as f32) - 0.5 * m1;
                assert!(
                    (ggml_dec[g * 64 + l] - want_lo).abs() < 1e-5,
                    "ggml q4_k lo g={g} l={l}"
                );
                assert!(
                    (ggml_dec[g * 64 + 32 + l] - want_hi).abs() < 1e-5,
                    "ggml q4_k hi g={g} l={l}"
                );
            }
        }
    }

    #[test]
    fn test_q6_k_layout_and_roundtrip() {
        assert_eq!(Q6_K_BLOCK_BYTES, 210);
        let mut x = [0.0f32; 512];
        for (i, slot) in x.iter_mut().enumerate() {
            *slot = ((i as f32) * 0.213).sin() * 3.0 - ((i as f32) * 0.047).cos() * 1.1;
        }
        let mut bytes = vec![0u8; 2 * Q6_K_BLOCK_BYTES];
        quantize_row_q6_k(&x, &mut bytes).unwrap();
        let mut dec = vec![0.0f32; 512];
        dequantize_row_q6_k(&bytes, &mut dec).unwrap();

        let cos = cosine(&x, &dec);
        assert!(cos > 0.999, "Q6_K cosine quá thấp: {cos}");
    }

    #[test]
    fn test_q8_k_bsums() {
        let mut x = [0.0f32; QK_K];
        for (i, slot) in x.iter_mut().enumerate() {
            *slot = if i < 16 {
                10.0
            } else if i < 32 {
                -10.0
            } else {
                ((i as f32) * 0.31).sin() * 5.0
            };
        }
        let mut blocks = [BlockQ8_K::default(); 1];
        quantize_row_q8_k(&x, &mut blocks).unwrap();

        assert_eq!(blocks[0].qs[0], 127);
        assert_eq!(blocks[0].qs[16], -127);
        assert!(blocks[0].qs.iter().all(|&q| (-127..=127).contains(&q)));
        assert_eq!(blocks[0].bsums[0], 16 * 127);
        assert_eq!(blocks[0].bsums[1], -16 * 127);

        for j in 0..16 {
            let expected: i16 = blocks[0].qs[j * 16..(j + 1) * 16]
                .iter()
                .map(|&q| q as i16)
                .sum();
            assert_eq!(blocks[0].bsums[j], expected);
        }
    }
}
