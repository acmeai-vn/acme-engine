//! Softmax ổn định số học, thao tác tại chỗ.

/// `x = softmax(x)`. Trừ max trước khi `exp` để không tràn.
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut max = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max {
            max = v;
        }
    }
    if !max.is_finite() {
        // Toàn -inf (bị mask hết) → phân phối đều để không sinh NaN.
        let u = 1.0 / x.len() as f32;
        x.fill(u);
        return;
    }

    let mut sum = 0f32;
    for v in x.iter_mut() {
        let e = (*v - max).exp();
        *v = e;
        sum += e;
    }
    if sum <= 0.0 || !sum.is_finite() {
        let u = 1.0 / x.len() as f32;
        x.fill(u);
        return;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_to_one() {
        let mut x = [1.0f32, 2.0, 3.0];
        softmax_inplace(&mut x);
        let s: f32 = x.iter().sum();
        assert!((s - 1.0).abs() < 1e-6);
    }

    #[test]
    fn preserves_order() {
        let mut x = [0.5f32, 3.0, -1.0];
        softmax_inplace(&mut x);
        assert!(x[1] > x[0] && x[0] > x[2]);
    }

    #[test]
    fn stable_with_huge_values() {
        let mut x = [1e30f32, 1e30 - 1.0, -1e30];
        softmax_inplace(&mut x);
        assert!(x[0].is_finite() && x[1].is_finite());
        assert!((x.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn all_masked_gives_uniform() {
        let mut x = [f32::NEG_INFINITY; 4];
        softmax_inplace(&mut x);
        for v in x {
            assert!((v - 0.25).abs() < 1e-6);
        }
    }

    #[test]
    fn single_element() {
        let mut x = [42.0f32];
        softmax_inplace(&mut x);
        assert_eq!(x[0], 1.0);
    }
}
