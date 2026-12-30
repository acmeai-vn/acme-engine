//! RoPE — hỗ trợ cả quy ước **half-split** (mặc định, HuggingFace) và **interleaved**
//! (`--llamacpp-layout`, cặp liền kề `(2i, 2i+1)`).
//!
//! Phần `[rope_dim, head_dim)` (nếu có) được giữ nguyên.

/// Quy ước ghép cặp chiều cho RoPE.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RopeLayout {
    /// Ghép `(i, i + rope_dim/2)` theo chuẩn HuggingFace LLaMA/Qwen.
    #[default]
    HalfSplit,
    /// Ghép `(2i, 2i + 1)` theo chuẩn `llama.cpp` (`--llamacpp-layout`).
    Interleaved,
}

/// Tính cos/sin cho vị trí nguyên có dấu (hỗ trợ RoPE delta âm khi KV shift), không cấp phát.
pub fn fill_rope_tables_signed(
    pos: isize,
    rope_dim: usize,
    theta: f32,
    cos: &mut [f32],
    sin: &mut [f32],
) {
    let half = (rope_dim / 2).min(cos.len()).min(sin.len());
    if half == 0 {
        return;
    }
    let ln_theta = (theta as f64).ln();
    for i in 0..half {
        // theta^(-2i/rope_dim) = exp(-2i/rope_dim · ln(theta))
        let inv_freq = (-(2.0 * i as f64) / rope_dim as f64 * ln_theta).exp();
        let ang = (pos as f64) * inv_freq;
        cos[i] = ang.cos() as f32;
        sin[i] = ang.sin() as f32;
    }
}

/// Tính cos/sin vào hai slice `cos`, `sin` độ dài tối thiểu `rope_dim / 2` (không cấp phát).
pub fn fill_rope_tables(pos: usize, rope_dim: usize, theta: f32, cos: &mut [f32], sin: &mut [f32]) {
    fill_rope_tables_signed(pos as isize, rope_dim, theta, cos, sin);
}

/// Tính cos/sin cho một vị trí. Trả về hai vector độ dài `rope_dim/2`.
pub fn rope_tables(pos: usize, rope_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = rope_dim / 2;
    let mut cos = vec![0.0f32; half];
    let mut sin = vec![0.0f32; half];
    fill_rope_tables(pos, rope_dim, theta, &mut cos, &mut sin);
    (cos, sin)
}

/// Áp RoPE tại chỗ theo `layout` chỉ định (không cấp phát).
pub fn apply_rope_cached_with_layout(
    v: &mut [f32],
    head_dim: usize,
    cos: &[f32],
    sin: &[f32],
    layout: RopeLayout,
) {
    let half = cos.len().min(sin.len());
    if head_dim == 0 || half == 0 || half * 2 > head_dim || !v.len().is_multiple_of(head_dim) {
        return;
    }
    for head in v.chunks_exact_mut(head_dim) {
        match layout {
            RopeLayout::HalfSplit => {
                for i in 0..half {
                    let a = head[i];
                    let b = head[i + half];
                    let (s, c) = (sin[i], cos[i]);
                    head[i] = a * c - b * s;
                    head[i + half] = b * c + a * s;
                }
            }
            RopeLayout::Interleaved => {
                for i in 0..half {
                    let a = head[2 * i];
                    let b = head[2 * i + 1];
                    let (s, c) = (sin[i], cos[i]);
                    head[2 * i] = a * c - b * s;
                    head[2 * i + 1] = b * c + a * s;
                }
            }
        }
    }
}

/// Áp RoPE tại chỗ (half-split) bằng bảng `cos`/`sin` đã tính sẵn (không cấp phát).
pub fn apply_rope_cached(v: &mut [f32], head_dim: usize, cos: &[f32], sin: &[f32]) {
    apply_rope_cached_with_layout(v, head_dim, cos, sin, RopeLayout::HalfSplit);
}

/// Áp RoPE tại chỗ theo `layout` cho vector chứa nhiều đầu liên tiếp.
pub fn rope_inplace_with_layout(
    v: &mut [f32],
    pos: usize,
    head_dim: usize,
    theta: f32,
    rope_dim: usize,
    layout: RopeLayout,
) {
    if head_dim == 0 || rope_dim == 0 || !v.len().is_multiple_of(head_dim) {
        return;
    }
    let rope_dim = rope_dim.min(head_dim);
    let half = rope_dim / 2;
    if half == 0 {
        return;
    }
    if half <= 256 {
        let mut cos = [0.0f32; 256];
        let mut sin = [0.0f32; 256];
        fill_rope_tables(pos, rope_dim, theta, &mut cos[..half], &mut sin[..half]);
        apply_rope_cached_with_layout(v, head_dim, &cos[..half], &sin[..half], layout);
    } else {
        let (cos, sin) = rope_tables(pos, rope_dim, theta);
        apply_rope_cached_with_layout(v, head_dim, &cos, &sin, layout);
    }
}

/// Áp RoPE tại chỗ (half-split) cho **một** vector chứa nhiều đầu liên tiếp.
///
/// Dùng bộ đệm stack cho `head_dim <= 512` để **không cấp phát** trong vòng decode.
/// `v.len()` phải là bội số của `head_dim`.
pub fn rope_inplace(v: &mut [f32], pos: usize, head_dim: usize, theta: f32, rope_dim: usize) {
    rope_inplace_with_layout(v, pos, head_dim, theta, rope_dim, RopeLayout::HalfSplit);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pos_zero_is_identity() {
        let mut v = [0.1f32, 0.2, 0.3, 0.4];
        let orig = v;
        rope_inplace(&mut v, 0, 4, 10_000.0, 4);
        for (a, b) in v.iter().zip(orig) {
            assert!((a - b).abs() < 1e-7, "{a} vs {b}");
        }
    }

    #[test]
    fn preserves_norm() {
        let mut v = [1.0f32, 2.0, 3.0, 4.0];
        let before: f32 = v.iter().map(|x| x * x).sum();
        rope_inplace(&mut v, 137, 4, 1e6, 4);
        let after: f32 = v.iter().map(|x| x * x).sum();
        assert!((before - after).abs() < 1e-4, "{before} vs {after}");
    }

    #[test]
    fn matches_reference_formula() {
        // Tính tay tại pos = 1, rope_dim = 4, theta = 10000.
        let pos = 1usize;
        let theta = 10_000f32;
        let inv0: f32 = 1.0; // theta^(-0/4)
        let inv1: f32 = theta.powf(-2.0 / 4.0);
        let (cos, sin) = rope_tables(pos, 4, theta);
        assert!((cos[0] - (inv0).cos()).abs() < 1e-6);
        assert!((sin[0] - (inv0).sin()).abs() < 1e-6);
        assert!((cos[1] - (inv1).cos()).abs() < 1e-6);

        let mut v = [1.0f32, 0.0, 0.0, 0.0];
        rope_inplace(&mut v, pos, 4, theta, 4);
        assert!((v[0] - cos[0]).abs() < 1e-6);
        assert!((v[2] - sin[0]).abs() < 1e-6);
    }

    #[test]
    fn handles_multiple_heads() {
        let mut v = [1.0f32, 0.0, 1.0, 0.0]; // 2 đầu, head_dim = 2
        rope_inplace(&mut v, 5, 2, 10_000.0, 2);
        // Hai đầu giống nhau phải cho kết quả giống nhau
        assert!((v[0] - v[2]).abs() < 1e-6);
        assert!((v[1] - v[3]).abs() < 1e-6);
    }

    #[test]
    fn partial_rope_keeps_tail() {
        // head_dim = 6, rope_dim = 4 → hai phần tử cuối không đổi
        let mut v = [1.0f32, 0.0, 0.0, 0.0, 7.0, 8.0];
        rope_inplace(&mut v, 3, 6, 10_000.0, 4);
        assert_eq!(&v[4..], &[7.0, 8.0]);
    }

    #[test]
    fn theta_one_million_is_used() {
        let (c1, _) = rope_tables(1000, 128, 1e6);
        let (c2, _) = rope_tables(1000, 128, 10_000.0);
        // theta khác nhau phải cho bảng khác nhau
        assert!((c1[10] - c2[10]).abs() > 1e-4);
    }

    #[test]
    fn negative_delta_recovers_shifted_rope_position() {
        for layout in [RopeLayout::HalfSplit, RopeLayout::Interleaved] {
            let orig = [1.2f32, -0.5, 0.8, 2.1, -1.4, 0.3, 9.0, 11.0];
            let mut at_25 = orig;
            let mut at_18 = orig;
            rope_inplace_with_layout(&mut at_25, 25, 8, 1e6, 6, layout);
            rope_inplace_with_layout(&mut at_18, 18, 8, 1e6, 6, layout);

            let mut cos_d = [0.0f32; 3];
            let mut sin_d = [0.0f32; 3];
            fill_rope_tables_signed(-7, 6, 1e6, &mut cos_d, &mut sin_d);
            apply_rope_cached_with_layout(&mut at_25, 8, &cos_d, &sin_d, layout);

            for (a, b) in at_25.iter().zip(at_18.iter()) {
                assert!((a - b).abs() < 1e-5, "{layout:?}: {a} vs {b}");
            }
        }
    }
}
