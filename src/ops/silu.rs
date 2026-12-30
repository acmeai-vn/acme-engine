//! Hàm kích hoạt SiLU, SwiGLU và fused SwiGLU+Quantize (`0 unsafe`).

use crate::error::Result;
use crate::ops::kquants::{quantize_block_q8_k, BlockQ8_K, QK_K};
use crate::ops::quant::{check_fused_quant_dims, quantize_block_q8_0, BlockQ8_0, QK};

/// SiLU: `x · sigmoid(x)`.
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `out[i] = silu(gate[i]) * up[i]` (SwiGLU).
pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    crate::ops::simd::swiglu_slice(gate, up, out);
}

/// Fused `silu(gate) * up` lượng tử hoá trực tiếp sang `BlockQ8_K` (0 heap alloc, 0 `unsafe`).
pub fn swiglu_quantize_q8_k(gate: &[f32], up: &[f32], dst: &mut [BlockQ8_K]) -> Result<usize> {
    let nb = check_fused_quant_dims(
        "swiglu_quantize_q8_k",
        "up",
        gate.len(),
        up.len(),
        dst.len(),
        QK_K,
    )?;
    let mut buf = [0.0f32; QK_K];
    for ((gc, uc), out) in gate
        .chunks_exact(QK_K)
        .zip(up.chunks_exact(QK_K))
        .zip(dst.iter_mut().take(nb))
    {
        crate::ops::simd::swiglu_slice(gc, uc, &mut buf);
        *out = quantize_block_q8_k(&buf);
    }
    Ok(nb)
}

/// Fused `silu(gate) * up` lượng tử hoá trực tiếp sang `BlockQ8_0` (0 heap alloc, 0 `unsafe`).
pub fn swiglu_quantize_q8_0(gate: &[f32], up: &[f32], dst: &mut [BlockQ8_0]) -> Result<usize> {
    let nb = check_fused_quant_dims(
        "swiglu_quantize_q8_0",
        "up",
        gate.len(),
        up.len(),
        dst.len(),
        QK,
    )?;
    let mut buf = [0.0f32; QK];
    for ((gc, uc), out) in gate
        .chunks_exact(QK)
        .zip(up.chunks_exact(QK))
        .zip(dst.iter_mut().take(nb))
    {
        crate::ops::simd::swiglu_slice(gc, uc, &mut buf);
        *out = quantize_block_q8_0(&buf);
    }
    Ok(nb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silu_values() {
        assert!((silu(0.0) - 0.0).abs() < 1e-7);
        assert!((silu(1.0) - 0.731_058_6).abs() < 1e-6);
        assert!((silu(-1.0) + 0.268_941_4).abs() < 1e-6);
    }

    #[test]
    fn swiglu_multiplies() {
        let gate = [0.0f32, 1.0];
        let up = [5.0f32, 2.0];
        let mut out = [0f32; 2];
        swiglu(&gate, &up, &mut out);
        assert_eq!(out[0], 0.0);
        assert!((out[1] - 2.0 * silu(1.0)).abs() < 1e-6);
    }
}
