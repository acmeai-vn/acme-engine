//! Chuẩn hoá RMSNorm, phép cộng vector tại chỗ và fused RMSNorm+Quantize (`0 unsafe`).
//!
//! `rmsnorm(x, w) = w ⊙ x / sqrt(mean(x²) + eps)`

use crate::error::Result;
use crate::ops::kquants::{quantize_block_q8_k, BlockQ8_K, QK_K};
use crate::ops::quant::{check_fused_quant_dims, quantize_block_q8_0, BlockQ8_0, QK};

/// RMSNorm tại chỗ từ `x` sang `out`. `w` phải cùng độ dài với `x`.
///
/// `out` và `x` được phép trùng nhau (in-place).
pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len().min(w.len()).min(out.len());
    debug_assert_eq!(n, x.len(), "rmsnorm: w hoặc out ngắn hơn x");

    let mut sum_sq = 0f64;
    for &v in &x[..n] {
        sum_sq += (v as f64) * (v as f64);
    }
    let mean = sum_sq / n.max(1) as f64;
    let inv = 1.0 / (mean + eps as f64).sqrt();
    crate::ops::simd::rmsnorm_scale_slice(&x[..n], &w[..n], inv, &mut out[..n]);
}

/// `a += b`
pub fn add_inplace(a: &mut [f32], b: &[f32]) {
    for (x, &y) in a.iter_mut().zip(b) {
        *x += y;
    }
}

#[inline]
fn rms_inv(x: &[f32], eps: f32) -> f64 {
    let mut sum_sq = 0f64;
    for &v in x {
        sum_sq += (v as f64) * (v as f64);
    }
    let mean = sum_sq / x.len().max(1) as f64;
    1.0 / (mean + eps as f64).sqrt()
}

/// Fused `rmsnorm(x, w, eps)` lượng tử hoá trực tiếp sang `BlockQ8_K` (0 heap alloc, 0 `unsafe`).
pub fn rmsnorm_quantize_q8_k(
    x: &[f32],
    w: &[f32],
    eps: f32,
    dst: &mut [BlockQ8_K],
) -> Result<usize> {
    let nb = check_fused_quant_dims(
        "rmsnorm_quantize_q8_k",
        "weight",
        x.len(),
        w.len(),
        dst.len(),
        QK_K,
    )?;
    let inv = rms_inv(x, eps);
    let mut buf = [0.0f32; QK_K];
    for ((xc, wc), out) in x
        .chunks_exact(QK_K)
        .zip(w.chunks_exact(QK_K))
        .zip(dst.iter_mut().take(nb))
    {
        crate::ops::simd::rmsnorm_scale_slice(xc, wc, inv, &mut buf);
        *out = quantize_block_q8_k(&buf);
    }
    Ok(nb)
}

/// Fused `rmsnorm(x, w, eps)` lượng tử hoá trực tiếp sang `BlockQ8_0` (0 heap alloc, 0 `unsafe`).
pub fn rmsnorm_quantize_q8_0(
    x: &[f32],
    w: &[f32],
    eps: f32,
    dst: &mut [BlockQ8_0],
) -> Result<usize> {
    let nb = check_fused_quant_dims(
        "rmsnorm_quantize_q8_0",
        "weight",
        x.len(),
        w.len(),
        dst.len(),
        QK,
    )?;
    let inv = rms_inv(x, eps);
    let mut buf = [0.0f32; QK];
    for ((xc, wc), out) in x
        .chunks_exact(QK)
        .zip(w.chunks_exact(QK))
        .zip(dst.iter_mut().take(nb))
    {
        crate::ops::simd::rmsnorm_scale_slice(xc, wc, inv, &mut buf);
        *out = quantize_block_q8_0(&buf);
    }
    Ok(nb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_unit_weights_scales_to_rms_one() {
        let x = [3.0f32, 4.0];
        let w = [1.0f32, 1.0];
        let mut out = [0f32; 2];
        rmsnorm(&x, &w, 0.0, &mut out);
        // rms = sqrt((9+16)/2) = sqrt(12.5)
        let rms = (12.5f64).sqrt() as f32;
        assert!((out[0] - 3.0 / rms).abs() < 1e-6);
        assert!((out[1] - 4.0 / rms).abs() < 1e-6);
        // RMS của đầu ra phải bằng 1
        let m = ((out[0] * out[0] + out[1] * out[1]) / 2.0).sqrt();
        assert!((m - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rmsnorm_applies_weight() {
        let x = [1.0f32, 1.0];
        let w = [2.0f32, 0.5];
        let mut out = [0f32; 2];
        rmsnorm(&x, &w, 1e-6, &mut out);
        assert!((out[0] - 2.0).abs() < 1e-4);
        assert!((out[1] - 0.5).abs() < 1e-4);
    }

    #[test]
    fn rmsnorm_in_place_is_safe() {
        let mut buf = [3.0f32, 4.0];
        let w = [1.0f32, 1.0];
        let expect = {
            let mut o = [0f32; 2];
            rmsnorm(&buf, &w, 0.0, &mut o);
            o
        };
        // Mượn tạm: copy ra slice khác rồi ghi lại, mô phỏng in-place.
        let x = buf;
        rmsnorm(&x, &w, 0.0, &mut buf);
        assert_eq!(buf, expect);
    }
}
