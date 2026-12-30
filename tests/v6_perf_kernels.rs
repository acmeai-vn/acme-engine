//! Integration test cho các kernel hiệu năng v6 (`docs/B-v6-spec.md §7.3`):
//! - `dot_i8_i8` bit-exact `i32` qua mọi `KernelKind` (gồm biên `-128` và độ dài lẻ).
//! - `rmsnorm_quantize_{q8_k,q8_0}` & `swiglu_quantize_{q8_k,q8_0}` khớp tuyệt đối với tách rời.
//! - `gemv_4rows_{q6k,q8_0}`, `gemv_8rows_{q4k,q6k,q8_0,q4_0}`, và `gemm_tile8_*` khớp `scalar`.
//! - `matvec_repacked_with` & `matmul_repacked_with` trên `out_dim` không chia hết 8 (`37`, `109`).
//! - `RepackWidth::W8` + `parallel_for_batch_static` khớp `1T == 4T` bit-exact và `W4`/`--no-repack`.

use acme_engine::gguf::{GgmlType, GgufFile, TensorView};
use acme_engine::kv_cache::KvType;
use acme_engine::model::repack::{
    RepackWidth, RepackedData, RepackedMatrix, RepackedQ4KBlock8, RepackedQ4_0Block8,
    RepackedQ6KBlock8, RepackedQ8_0Block4, RepackedQ8_0Block8,
};
use acme_engine::ops::kquants::{
    quantize_block_q8_k, quantize_row_q4_k, quantize_row_q6_k, quantize_row_q8_k, BlockQ8_K,
    Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, QK_K,
};
use acme_engine::ops::matmul::{matmul_repacked_with, matmul_with, MatmulScratch};
use acme_engine::ops::matvec::{matvec_repacked_with, matvec_with, QuantScratch};
use acme_engine::ops::norm::{rmsnorm, rmsnorm_quantize_q8_0, rmsnorm_quantize_q8_k};
use acme_engine::ops::quant::{
    quantize_block_q8_0, quantize_row_q4_0, quantize_row_q8_0, quantize_row_q8_0_disk, BlockQ8_0,
    Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK,
};
use acme_engine::ops::silu::{swiglu, swiglu_quantize_q8_0, swiglu_quantize_q8_k};
use acme_engine::ops::simd::{scalar, KernelKind, KernelTable};
use acme_engine::ops::{pack_q8_panel_16, pack_q8k_panel_16};
use acme_engine::testkit::Builder;
use acme_engine::{Model, Session, SessionOptions, ThreadPool};

fn available_kernels() -> Vec<KernelTable> {
    let mut out = vec![KernelTable::scalar()];
    #[cfg(target_arch = "x86_64")]
    {
        if KernelTable::has_avx2_fma_f16c() {
            out.push(KernelTable::new(KernelKind::Avx2).unwrap());
        }
        if KernelTable::has_avx512() {
            out.push(KernelTable::new(KernelKind::Avx512).unwrap());
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        out.push(KernelTable::new(KernelKind::Neon).unwrap());
    }
    out
}

fn encode_f32_mat(rows: usize, cols: usize, ty: GgmlType) -> Vec<u8> {
    let mut src = vec![0.0f32; rows * cols];
    for (idx, slot) in src.iter_mut().enumerate() {
        let r = idx / cols;
        let c = idx % cols;
        *slot = (((r * 19 + c * 37) % 211) as f32 - 105.0) * 0.013;
    }
    match ty {
        GgmlType::Q8_0 => {
            let rb = (cols / QK) * Q8_0_BLOCK_BYTES;
            let mut out = vec![0u8; rows * rb];
            for r in 0..rows {
                quantize_row_q8_0_disk(
                    &src[r * cols..(r + 1) * cols],
                    &mut out[r * rb..(r + 1) * rb],
                )
                .unwrap();
            }
            out
        }
        GgmlType::Q4_0 => {
            let rb = (cols / QK) * Q4_0_BLOCK_BYTES;
            let mut out = vec![0u8; rows * rb];
            for r in 0..rows {
                quantize_row_q4_0(
                    &src[r * cols..(r + 1) * cols],
                    &mut out[r * rb..(r + 1) * rb],
                )
                .unwrap();
            }
            out
        }
        GgmlType::Q4_K => {
            let rb = (cols / QK_K) * Q4_K_BLOCK_BYTES;
            let mut out = vec![0u8; rows * rb];
            for r in 0..rows {
                quantize_row_q4_k(
                    &src[r * cols..(r + 1) * cols],
                    &mut out[r * rb..(r + 1) * rb],
                )
                .unwrap();
            }
            out
        }
        GgmlType::Q6_K => {
            let rb = (cols / QK_K) * Q6_K_BLOCK_BYTES;
            let mut out = vec![0u8; rows * rb];
            for r in 0..rows {
                quantize_row_q6_k(
                    &src[r * cols..(r + 1) * cols],
                    &mut out[r * rb..(r + 1) * rb],
                )
                .unwrap();
            }
            out
        }
        _ => unreachable!(),
    }
}

fn as_q4k8(m: &RepackedMatrix) -> &[RepackedQ4KBlock8] {
    match &m.data {
        RepackedData::Q4K8(v) => v,
        _ => unreachable!(),
    }
}
fn as_q6k8(m: &RepackedMatrix) -> &[RepackedQ6KBlock8] {
    match &m.data {
        RepackedData::Q6K8(v) => v,
        _ => unreachable!(),
    }
}
fn as_q8_0_8(m: &RepackedMatrix) -> &[RepackedQ8_0Block8] {
    match &m.data {
        RepackedData::Q8_0_8(v) => v,
        _ => unreachable!(),
    }
}
fn as_q4_0_8(m: &RepackedMatrix) -> &[RepackedQ4_0Block8] {
    match &m.data {
        RepackedData::Q4_0_8(v) => v,
        _ => unreachable!(),
    }
}

#[test]
fn test_dot_i8_i8_vnni_bit_exact_all_lengths() {
    let tables = available_kernels();
    for len in [1usize, 7, 31, 32, 63, 64, 96, 128, 193, 256] {
        let mut a = vec![0i8; len];
        let mut b = vec![0i8; len];
        for i in 0..len {
            a[i] = match i % 11 {
                0 => -128,
                1 => 127,
                _ => (((i * 29) % 255) as i32 - 127) as i8,
            };
            b[i] = match i % 7 {
                0 => -128,
                _ => (((i * 43 + 17) % 255) as i32 - 127) as i8,
            };
        }
        let expected = scalar::dot_i8_i8(&a, &b);
        for kt in &tables {
            let got = (kt.dot_i8_i8)(&a, &b);
            assert_eq!(
                got,
                expected,
                "dot_i8_i8 mismatch kernel={} len={len}",
                kt.kind.name()
            );
        }
    }
}

#[test]
fn test_fused_rmsnorm_and_swiglu_quantize_match_split() {
    let n = 512usize;
    let eps = 1e-6f32;
    let x: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.031).sin() * 2.3).collect();
    let w: Vec<f32> = (0..n)
        .map(|i| 0.5 + ((i as f32) * 0.017).cos() * 0.4)
        .collect();
    let up: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.043).cos() * 1.9).collect();

    let mut norm_tmp = vec![0.0f32; n];
    rmsnorm(&x, &w, eps, &mut norm_tmp);
    let mut ref_q8k = vec![BlockQ8_K::default(); n / QK_K];
    quantize_row_q8_k(&norm_tmp, &mut ref_q8k).unwrap();
    let mut fused_q8k = vec![BlockQ8_K::default(); n / QK_K];
    rmsnorm_quantize_q8_k(&x, &w, eps, &mut fused_q8k).unwrap();
    for (a, b) in ref_q8k.iter().zip(fused_q8k.iter()) {
        assert!((a.d - b.d).abs() <= 1e-6);
        assert_eq!(a.qs, b.qs);
        assert_eq!(a.bsums, b.bsums);
    }

    let mut ref_q8 = vec![BlockQ8_0::default(); n / QK];
    quantize_row_q8_0(&norm_tmp, &mut ref_q8).unwrap();
    let mut fused_q8 = vec![BlockQ8_0::default(); n / QK];
    rmsnorm_quantize_q8_0(&x, &w, eps, &mut fused_q8).unwrap();
    for (a, b) in ref_q8.iter().zip(fused_q8.iter()) {
        assert!((a.d - b.d).abs() <= 1e-6);
        assert_eq!(a.qs, b.qs);
    }

    let mut act_tmp = vec![0.0f32; n];
    swiglu(&x, &up, &mut act_tmp);
    quantize_row_q8_k(&act_tmp, &mut ref_q8k).unwrap();
    swiglu_quantize_q8_k(&x, &up, &mut fused_q8k).unwrap();
    for (a, b) in ref_q8k.iter().zip(fused_q8k.iter()) {
        assert!((a.d - b.d).abs() <= 1e-6);
        assert_eq!(a.qs, b.qs);
        assert_eq!(a.bsums, b.bsums);
    }

    quantize_row_q8_0(&act_tmp, &mut ref_q8).unwrap();
    swiglu_quantize_q8_0(&x, &up, &mut fused_q8).unwrap();
    for (a, b) in ref_q8.iter().zip(fused_q8.iter()) {
        assert!((a.d - b.d).abs() <= 1e-6);
        assert_eq!(a.qs, b.qs);
    }
}

#[test]
fn test_gemv_4rows_q8_0_matches_scalar_odd_and_even_nb() {
    let tables = available_kernels();
    for nb in [1usize, 3, 8] {
        let in_dim = nb * QK;
        let out_dim = 8usize;
        let dims = [out_dim, in_dim];
        let raw = encode_f32_mat(out_dim, in_dim, GgmlType::Q8_0);
        let view = TensorView::with_name(&raw, &dims, GgmlType::Q8_0, "q8_4rows");
        let rep4 = RepackedMatrix::from_view_with_width(&view, RepackWidth::W4)
            .unwrap()
            .unwrap();
        let b4: &[RepackedQ8_0Block4] = match &rep4.data {
            RepackedData::Q8_0(v) => v,
            _ => unreachable!(),
        };

        let x_f32: Vec<f32> = (0..in_dim)
            .map(|i| ((i as f32) * 0.037 + 0.2).sin() * 1.3)
            .collect();
        let mut x_q8 = vec![BlockQ8_0::default(); nb];
        quantize_row_q8_0(&x_f32, &mut x_q8).unwrap();

        let exp = scalar::gemv_4rows_q8_0(&b4[..nb], &x_q8);
        for kt in &tables {
            let got = (kt.gemv_4rows_q8_0)(&b4[..nb], &x_q8);
            for r in 0..4 {
                assert!(
                    (got[r] - exp[r]).abs() <= 1e-4,
                    "gemv_4rows_q8_0 kernel={} nb={nb} r={r} got={} exp={}",
                    kt.kind.name(),
                    got[r],
                    exp[r]
                );
            }
        }
    }
}

#[test]
fn test_gemv_8rows_and_tile8_match_scalar() {
    let tables = available_kernels();
    let in_dim = 512usize;
    let out_dim = 16usize;
    let dims = [out_dim, in_dim];

    let x_f32: Vec<f32> = (0..in_dim)
        .map(|i| ((i as f32) * 0.029).cos() * 1.4)
        .collect();
    let mut x_q8k = vec![BlockQ8_K::default(); in_dim / QK_K];
    quantize_row_q8_k(&x_f32, &mut x_q8k).unwrap();
    let mut x_q8 = vec![BlockQ8_0::default(); in_dim / QK];
    quantize_row_q8_0(&x_f32, &mut x_q8).unwrap();

    for ty in [
        GgmlType::Q4_K,
        GgmlType::Q6_K,
        GgmlType::Q8_0,
        GgmlType::Q4_0,
    ] {
        let raw = encode_f32_mat(out_dim, in_dim, ty);
        let view = TensorView::with_name(&raw, &dims, ty, "w8_test");
        let rep = RepackedMatrix::from_view_with_width(&view, RepackWidth::W8)
            .unwrap()
            .unwrap();
        let nb = rep.nb;

        for kt in &tables {
            match ty {
                GgmlType::Q4_K => {
                    let b8 = as_q4k8(&rep);
                    let got = (kt.gemv_8rows_q4k)(&b8[..nb], &x_q8k);
                    let exp = scalar::gemv_8rows_q4k(&b8[..nb], &x_q8k);
                    for r in 0..8 {
                        assert!(
                            (got[r] - exp[r]).abs() <= 1e-4,
                            "gemv_8rows_q4k kernel={} r={r} got={} exp={}",
                            kt.kind.name(),
                            got[r],
                            exp[r]
                        );
                    }
                }
                GgmlType::Q6_K => {
                    let b8 = as_q6k8(&rep);
                    let got = (kt.gemv_8rows_q6k)(&b8[..nb], &x_q8k);
                    let exp = scalar::gemv_8rows_q6k(&b8[..nb], &x_q8k);
                    for r in 0..8 {
                        assert!(
                            (got[r] - exp[r]).abs() <= 1e-4,
                            "gemv_8rows_q6k kernel={} r={r} got={} exp={}",
                            kt.kind.name(),
                            got[r],
                            exp[r]
                        );
                    }
                }
                GgmlType::Q8_0 => {
                    let b8 = as_q8_0_8(&rep);
                    let got = (kt.gemv_8rows_q8_0)(&b8[..nb], &x_q8);
                    let exp = scalar::gemv_8rows_q8_0(&b8[..nb], &x_q8);
                    for r in 0..8 {
                        assert!(
                            (got[r] - exp[r]).abs() <= 1e-4,
                            "gemv_8rows_q8_0 kernel={} r={r} got={} exp={}",
                            kt.kind.name(),
                            got[r],
                            exp[r]
                        );
                    }
                }
                GgmlType::Q4_0 => {
                    let b8 = as_q4_0_8(&rep);
                    let got = (kt.gemv_8rows_q4_0)(&b8[..nb], &x_q8);
                    let exp = scalar::gemv_8rows_q4_0(&b8[..nb], &x_q8);
                    for r in 0..8 {
                        assert!(
                            (got[r] - exp[r]).abs() <= 1e-4,
                            "gemv_8rows_q4_0 kernel={} r={r} got={} exp={}",
                            kt.kind.name(),
                            got[r],
                            exp[r]
                        );
                    }
                }
                _ => unreachable!(),
            }
        }

        let pool = ThreadPool::new(2);
        for b in [1usize, 5, 16, 17, 33, 65] {
            let n_panels = b.div_ceil(16);
            let mut batch_f32 = vec![0.0f32; b * in_dim];
            for (idx, slot) in batch_f32.iter_mut().enumerate() {
                *slot = (((idx * 13 + 5) % 103) as f32 - 51.0) * 0.021;
            }
            if ty.is_kquant() {
                let mut qb = vec![BlockQ8_K::default(); b * nb];
                for t in 0..b {
                    quantize_row_q8_k(
                        &batch_f32[t * in_dim..(t + 1) * in_dim],
                        &mut qb[t * nb..(t + 1) * nb],
                    )
                    .unwrap();
                }
                let mut p_i32 = vec![0i32; n_panels * nb * 64 * 16];
                let mut p_d = vec![0.0f32; n_panels * nb * 16];
                let mut p_bsum = vec![0i32; n_panels * nb * 256];
                pack_q8k_panel_16(&qb, nb, b, &mut p_i32, &mut p_d, &mut p_bsum, &pool);

                for valid_rows in [1usize, 5, 8] {
                    let mut exp = vec![0.0f32; valid_rows * b];
                    for kt in &tables {
                        let mut got = vec![0.0f32; valid_rows * b];
                        match ty {
                            GgmlType::Q4_K => {
                                let b8 = as_q4k8(&rep);
                                scalar::gemm_tile8_q4k(
                                    &b8[nb..2 * nb],
                                    &p_i32,
                                    &p_d,
                                    &p_bsum,
                                    nb,
                                    b,
                                    valid_rows,
                                    &mut exp,
                                );
                                (kt.gemm_tile8_q4k)(
                                    &b8[nb..2 * nb],
                                    &p_i32,
                                    &p_d,
                                    &p_bsum,
                                    nb,
                                    b,
                                    valid_rows,
                                    &mut got,
                                );
                            }
                            GgmlType::Q6_K => {
                                let b8 = as_q6k8(&rep);
                                scalar::gemm_tile8_q6k(
                                    &b8[nb..2 * nb],
                                    &p_i32,
                                    &p_d,
                                    &p_bsum,
                                    nb,
                                    b,
                                    valid_rows,
                                    &mut exp,
                                );
                                (kt.gemm_tile8_q6k)(
                                    &b8[nb..2 * nb],
                                    &p_i32,
                                    &p_d,
                                    &p_bsum,
                                    nb,
                                    b,
                                    valid_rows,
                                    &mut got,
                                );
                            }
                            _ => unreachable!(),
                        }
                        let diff = got
                            .iter()
                            .zip(exp.iter())
                            .map(|(a, c)| (a - c).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            diff <= 1e-4,
                            "gemm_tile8 {:?} kernel={} b={b} vr={valid_rows} diff={diff}",
                            ty,
                            kt.kind.name()
                        );
                    }
                }
            } else {
                let mut qb = vec![BlockQ8_0::default(); b * nb];
                for t in 0..b {
                    quantize_row_q8_0(
                        &batch_f32[t * in_dim..(t + 1) * in_dim],
                        &mut qb[t * nb..(t + 1) * nb],
                    )
                    .unwrap();
                }
                let mut p_i32 = vec![0i32; n_panels * nb * 8 * 16];
                let mut p_d = vec![0.0f32; n_panels * nb * 16];
                let mut p_bsum = vec![0i32; n_panels * nb * 16];
                pack_q8_panel_16(&qb, nb, b, &mut p_i32, &mut p_d, &mut p_bsum, &pool);

                for valid_rows in [1usize, 5, 8] {
                    let mut exp = vec![0.0f32; valid_rows * b];
                    for kt in &tables {
                        let mut got = vec![0.0f32; valid_rows * b];
                        match ty {
                            GgmlType::Q8_0 => {
                                let b8 = as_q8_0_8(&rep);
                                scalar::gemm_tile8_q8_0(
                                    &b8[nb..2 * nb],
                                    &p_i32,
                                    &p_d,
                                    &p_bsum,
                                    nb,
                                    b,
                                    valid_rows,
                                    &mut exp,
                                );
                                (kt.gemm_tile8_q8_0)(
                                    &b8[nb..2 * nb],
                                    &p_i32,
                                    &p_d,
                                    &p_bsum,
                                    nb,
                                    b,
                                    valid_rows,
                                    &mut got,
                                );
                            }
                            GgmlType::Q4_0 => {
                                let b8 = as_q4_0_8(&rep);
                                scalar::gemm_tile8_q4_0(
                                    &b8[nb..2 * nb],
                                    &p_i32,
                                    &p_d,
                                    &p_bsum,
                                    nb,
                                    b,
                                    valid_rows,
                                    &mut exp,
                                );
                                (kt.gemm_tile8_q4_0)(
                                    &b8[nb..2 * nb],
                                    &p_i32,
                                    &p_d,
                                    &p_bsum,
                                    nb,
                                    b,
                                    valid_rows,
                                    &mut got,
                                );
                            }
                            _ => unreachable!(),
                        }
                        let diff = got
                            .iter()
                            .zip(exp.iter())
                            .map(|(a, c)| (a - c).abs())
                            .fold(0.0f32, f32::max);
                        assert!(
                            diff <= 1e-4,
                            "gemm_tile8 {:?} kernel={} b={b} vr={valid_rows} diff={diff}",
                            ty,
                            kt.kind.name()
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_repack8_non_multiple_of_8_out_dim_matches_w4() {
    let in_dim = 512usize;
    let kt_auto = KernelTable::auto_detect();
    let pool_1 = ThreadPool::new(1);
    let pool_4 = ThreadPool::new(4);
    let pool_8 = ThreadPool::new(8);

    for out_dim in [37usize, 109] {
        for ty in [
            GgmlType::Q4_K,
            GgmlType::Q6_K,
            GgmlType::Q8_0,
            GgmlType::Q4_0,
        ] {
            let raw = encode_f32_mat(out_dim, in_dim, ty);
            let dims = [out_dim, in_dim];
            let view = TensorView::with_name(&raw, &dims, ty, "non_mult8");
            let r4 = RepackedMatrix::from_view_with_width(&view, RepackWidth::W4)
                .unwrap()
                .unwrap();
            let r8 = RepackedMatrix::from_view_with_width(&view, RepackWidth::W8)
                .unwrap()
                .unwrap();
            assert_eq!(r4.tile_rows(), 4);
            assert_eq!(r8.tile_rows(), 8);

            // GEMV parity
            let x: Vec<f32> = (0..in_dim)
                .map(|i| ((i as f32) * 0.019 + 0.3).sin())
                .collect();
            let mut q8 = vec![BlockQ8_0::default(); in_dim / QK];
            let mut q8k = vec![BlockQ8_K::default(); in_dim / QK_K];
            let mut qs = QuantScratch {
                q8: &mut q8,
                q8k: &mut q8k,
            };
            let mut o_raw = vec![0.0f32; out_dim];
            let mut o4 = vec![0.0f32; out_dim];
            let mut o8_1t = vec![0.0f32; out_dim];
            let mut o8_4t = vec![0.0f32; out_dim];
            let mut o8_8t = vec![0.0f32; out_dim];
            matvec_with(&view, &x, &mut qs, &mut o_raw, &kt_auto, &pool_8).unwrap();
            matvec_repacked_with(&r4, &x, &mut qs, &mut o4, &kt_auto, &pool_4).unwrap();
            matvec_repacked_with(&r8, &x, &mut qs, &mut o8_1t, &kt_auto, &pool_1).unwrap();
            matvec_repacked_with(&r8, &x, &mut qs, &mut o8_4t, &kt_auto, &pool_4).unwrap();
            matvec_repacked_with(&r8, &x, &mut qs, &mut o8_8t, &kt_auto, &pool_8).unwrap();
            assert_eq!(o8_1t, o8_4t, "W8 matvec 1T != 4T ({ty:?}, out={out_dim})");
            assert_eq!(o8_1t, o8_8t, "W8 matvec 1T != 8T ({ty:?}, out={out_dim})");
            let diff_gemv = o4
                .iter()
                .zip(o8_4t.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let diff_gemv_raw = o_raw
                .iter()
                .zip(o8_8t.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                diff_gemv <= 1e-4 && diff_gemv_raw <= 1e-4,
                "W8 vs W4/raw matvec ({ty:?}, out={out_dim}): w4={diff_gemv} raw={diff_gemv_raw}"
            );

            // GEMM parity (b = 17 và b = 65)
            for b in [17usize, 65] {
                let n_panels = b.div_ceil(16);
                let xb: Vec<f32> = (0..b * in_dim)
                    .map(|i| ((i as f32) * 0.023).cos() * 1.1)
                    .collect();
                let nb_k = in_dim / QK_K;
                let nb_l = in_dim / QK;
                let nb_max = nb_k.max(nb_l);
                let mut mq8 = vec![BlockQ8_0::default(); b * nb_l];
                let mut mq8k = vec![BlockQ8_K::default(); b * nb_k];
                let mut pi = vec![0i32; n_panels * nb_k * 64 * 16];
                let mut pd = vec![0.0f32; n_panels * nb_max * 16];
                let mut pb = vec![0i32; n_panels * (nb_k * 256).max(nb_l * 16)];
                let mut tmp0 = vec![0.0f32; out_dim * b];
                let mut tmp1 = vec![0.0f32; out_dim * b];
                let mut tmp2 = vec![0.0f32; out_dim * b];
                let mut ms = MatmulScratch {
                    q8: &mut mq8,
                    q8k: &mut mq8k,
                    panel_i32: &mut pi,
                    panel_d: &mut pd,
                    panel_bsum: &mut pb,
                    tmp0: &mut tmp0,
                    tmp1: &mut tmp1,
                    tmp2: &mut tmp2,
                };
                let mut g_raw = vec![0.0f32; b * out_dim];
                let mut g4 = vec![0.0f32; b * out_dim];
                let mut g8_1t = vec![0.0f32; b * out_dim];
                let mut g8_4t = vec![0.0f32; b * out_dim];
                let mut g8_8t = vec![0.0f32; b * out_dim];
                matmul_with(
                    &view, b, in_dim, &xb, &mut ms, &mut g_raw, &kt_auto, &pool_8,
                )
                .unwrap();
                matmul_repacked_with(&r4, b, in_dim, &xb, &mut ms, &mut g4, &kt_auto, &pool_4)
                    .unwrap();
                matmul_repacked_with(&r8, b, in_dim, &xb, &mut ms, &mut g8_1t, &kt_auto, &pool_1)
                    .unwrap();
                matmul_repacked_with(&r8, b, in_dim, &xb, &mut ms, &mut g8_4t, &kt_auto, &pool_4)
                    .unwrap();
                matmul_repacked_with(&r8, b, in_dim, &xb, &mut ms, &mut g8_8t, &kt_auto, &pool_8)
                    .unwrap();
                assert_eq!(
                    g8_1t, g8_4t,
                    "W8 matmul 1T != 4T ({ty:?}, out={out_dim}, b={b})"
                );
                assert_eq!(
                    g8_1t, g8_8t,
                    "W8 matmul 1T != 8T ({ty:?}, out={out_dim}, b={b})"
                );
                let diff_gemm = g4
                    .iter()
                    .zip(g8_4t.iter())
                    .map(|(a, c)| (a - c).abs())
                    .fold(0.0f32, f32::max);
                let diff_gemm_raw = g_raw
                    .iter()
                    .zip(g8_8t.iter())
                    .map(|(a, c)| (a - c).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    diff_gemm <= 1e-4 && diff_gemm_raw <= 1e-4,
                    "W8 vs W4/raw matmul ({ty:?}, out={out_dim}, b={b}): w4={diff_gemm} raw={diff_gemm_raw}"
                );
            }
        }
    }
}

fn build_mixed_q4_k_m_test_gguf() -> Vec<u8> {
    let d = 256usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let hd = 64usize;
    let kvw = kv_heads * hd;
    let ffn = 512usize;
    let v = 32usize;

    let mut b = Builder::new()
        .kv_str("general.architecture", "minimind")
        .kv_str("general.name", "v6-w8-test")
        .kv_u32("minimind.block_count", 2)
        .kv_u32("minimind.embedding_length", d as u32)
        .kv_u32("minimind.feed_forward_length", ffn as u32)
        .kv_u32("minimind.attention.head_count", heads as u32)
        .kv_u32("minimind.attention.head_count_kv", kv_heads as u32)
        .kv_u32("minimind.attention.key_length", hd as u32)
        .kv_u32("minimind.attention.value_length", hd as u32)
        .kv_f32("minimind.attention.layer_norm_rms_epsilon", 1e-6)
        .kv_f32("minimind.rope.freq_base", 1e6)
        .kv_u32("minimind.rope.dimension_count", hd as u32)
        .kv_u32("minimind.context_length", 64)
        .kv_u32("minimind.vocab_size", v as u32)
        .kv_bool("minimind.attention.qk_norm", true)
        .kv_bool("minimind.tie_word_embeddings", false)
        .f16_tensor("token_embd.weight", vec![v, d], |i| {
            ((i % 19) as f32 - 9.0) * 0.02
        })
        .f32_tensor("output_norm.weight", vec![d], |_| 1.0)
        .raw_tensor(
            "output.weight",
            vec![v, d],
            GgmlType::Q6_K.as_u32(),
            encode_f32_mat(v, d, GgmlType::Q6_K),
        );

    for l in 0..2 {
        let qk_ty = if l == 0 {
            GgmlType::Q4_K
        } else {
            GgmlType::Q8_0
        };
        let v_ty = if l == 0 {
            GgmlType::Q6_K
        } else {
            GgmlType::Q8_0
        };
        b = b
            .f32_tensor(&format!("blk.{l}.attn_norm.weight"), vec![d], |_| 1.0)
            .raw_tensor(
                &format!("blk.{l}.attn_q.weight"),
                vec![d, d],
                qk_ty.as_u32(),
                encode_f32_mat(d, d, qk_ty),
            )
            .raw_tensor(
                &format!("blk.{l}.attn_k.weight"),
                vec![kvw, d],
                qk_ty.as_u32(),
                encode_f32_mat(kvw, d, qk_ty),
            )
            .raw_tensor(
                &format!("blk.{l}.attn_v.weight"),
                vec![kvw, d],
                v_ty.as_u32(),
                encode_f32_mat(kvw, d, v_ty),
            )
            .f32_tensor(&format!("blk.{l}.attn_q_norm.weight"), vec![hd], |_| 1.0)
            .f32_tensor(&format!("blk.{l}.attn_k_norm.weight"), vec![hd], |_| 1.0)
            .raw_tensor(
                &format!("blk.{l}.attn_output.weight"),
                vec![d, d],
                GgmlType::Q4_K.as_u32(),
                encode_f32_mat(d, d, GgmlType::Q4_K),
            )
            .f32_tensor(&format!("blk.{l}.ffn_norm.weight"), vec![d], |_| 1.0)
            .raw_tensor(
                &format!("blk.{l}.ffn_gate.weight"),
                vec![ffn, d],
                GgmlType::Q4_K.as_u32(),
                encode_f32_mat(ffn, d, GgmlType::Q4_K),
            )
            .raw_tensor(
                &format!("blk.{l}.ffn_up.weight"),
                vec![ffn, d],
                GgmlType::Q4_K.as_u32(),
                encode_f32_mat(ffn, d, GgmlType::Q4_K),
            )
            .raw_tensor(
                &format!("blk.{l}.ffn_down.weight"),
                vec![d, ffn],
                GgmlType::Q6_K.as_u32(),
                encode_f32_mat(d, ffn, GgmlType::Q6_K),
            );
    }
    b.build(32)
}

#[test]
fn test_repack8_end_to_end_1t_4t_bit_exact_and_matches_raw() {
    let bytes = build_mixed_q4_k_m_test_gguf();
    let p = std::env::temp_dir().join(format!("mm_v6_w8_{}.gguf", std::process::id()));
    std::fs::write(&p, &bytes).unwrap();
    let g = GgufFile::open(&p).unwrap();

    let m_w8 = Model::load_with_repack(&g, Some(RepackWidth::W8)).unwrap();
    let m_w4 = Model::load_with_repack(&g, Some(RepackWidth::W4)).unwrap();
    let m_raw = Model::load_with_repack(&g, None).unwrap();

    let mut s_1t = Session::with_options(
        &m_w8,
        64,
        SessionOptions {
            threads: Some(1),
            kv_type: KvType::Q8,
            ..Default::default()
        },
    )
    .unwrap();
    let mut s_4t = Session::with_options(
        &m_w8,
        64,
        SessionOptions {
            threads: Some(4),
            kv_type: KvType::Q8,
            ..Default::default()
        },
    )
    .unwrap();
    let mut s_8t = Session::with_options(
        &m_w8,
        64,
        SessionOptions {
            threads: Some(8),
            kv_type: KvType::Q8,
            ..Default::default()
        },
    )
    .unwrap();
    let mut s_w4 = Session::with_options(
        &m_w4,
        64,
        SessionOptions {
            threads: Some(4),
            kv_type: KvType::Q8,
            ..Default::default()
        },
    )
    .unwrap();
    let mut s_raw = Session::with_options(
        &m_raw,
        64,
        SessionOptions {
            threads: Some(4),
            kv_type: KvType::Q8,
            no_repack: true,
            ..Default::default()
        },
    )
    .unwrap();

    let prompt: Vec<u32> = (1..=10u32).collect();
    let p1 = s_1t.prefill(&prompt).unwrap().to_vec();
    let p4 = s_4t.prefill(&prompt).unwrap().to_vec();
    let p8 = s_8t.prefill(&prompt).unwrap().to_vec();
    let pw4 = s_w4.prefill(&prompt).unwrap().to_vec();
    let praw = s_raw.prefill(&prompt).unwrap().to_vec();
    assert_eq!(p1, p4, "W8 prefill 1T != 4T");
    assert_eq!(p1, p8, "W8 prefill 1T != 8T");
    let d_w4 = p4
        .iter()
        .zip(pw4.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let d_raw = p4
        .iter()
        .zip(praw.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(d_w4 <= 1e-4, "W8 vs W4 prefill diff={d_w4}");
    assert!(d_raw <= 1e-4, "W8 vs raw prefill diff={d_raw}");

    for tok in [11u32, 12, 13, 14] {
        let d1 = s_1t.step(tok).unwrap().to_vec();
        let d4 = s_4t.step(tok).unwrap().to_vec();
        let d8 = s_8t.step(tok).unwrap().to_vec();
        let dw4 = s_w4.step(tok).unwrap().to_vec();
        let draw = s_raw.step(tok).unwrap().to_vec();
        assert_eq!(d1, d4, "W8 step tok={tok} 1T != 4T");
        assert_eq!(d1, d8, "W8 step tok={tok} 1T != 8T");
        let e1 = d4
            .iter()
            .zip(dw4.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let e2 = d4
            .iter()
            .zip(draw.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(e1 <= 1e-4, "W8 vs W4 step tok={tok} diff={e1}");
        assert!(e2 <= 1e-4, "W8 vs raw step tok={tok} diff={e2}");
    }

    std::fs::remove_file(&p).ok();
}

#[test]
fn test_simd_quantize_q8_k_and_q8_0_bit_exact_edge_cases() {
    let patterns: Vec<[f32; QK_K]> = vec![
        [0.0f32; QK_K],
        [-0.0f32; QK_K],
        std::array::from_fn(|i| match i % 15 {
            0 => 127.0,
            1 => -127.0,
            2 => 0.499_999_97,
            3 => -0.499_999_97,
            4 => 0.5,
            5 => -0.5,
            6 => 1.5,
            7 => -1.5,
            8 => 2.5,
            9 => -2.5,
            10 => 63.5,
            11 => -63.5,
            12 => 126.5,
            13 => -126.5,
            _ => -0.0,
        }),
        std::array::from_fn(|i| ((i as f32) * 0.137).sin() * 3.7 - ((i as f32) * 0.041).cos()),
        std::array::from_fn(|i| {
            let s = (i as f32) - 127.5;
            if i == 19 {
                f32::INFINITY
            } else {
                s * 0.25
            }
        }),
    ];

    for (idx, src) in patterns.iter().enumerate() {
        let exp = scalar::quantize_block_q8_k(src);
        let got = quantize_block_q8_k(src);
        assert_eq!(got.d.to_bits(), exp.d.to_bits(), "q8_k d idx={idx}");
        assert_eq!(got.qs, exp.qs, "q8_k qs idx={idx}");
        assert_eq!(got.bsums, exp.bsums, "q8_k bsums idx={idx}");

        #[cfg(target_arch = "x86_64")]
        if KernelTable::has_avx2_fma_f16c() {
            let got2 = acme_engine::ops::simd::avx2::quantize_block_q8_k(src);
            assert_eq!(got2.d.to_bits(), exp.d.to_bits(), "q8_k avx2 d idx={idx}");
            assert_eq!(got2.qs, exp.qs, "q8_k avx2 qs idx={idx}");
            assert_eq!(got2.bsums, exp.bsums, "q8_k avx2 bsums idx={idx}");
        }

        let mut sub = [0.0f32; QK];
        sub.copy_from_slice(&src[..QK]);
        let exp0 = scalar::quantize_block_q8_0(&sub);
        let got0 = quantize_block_q8_0(&sub);
        assert_eq!(got0.d.to_bits(), exp0.d.to_bits(), "q8_0 d idx={idx}");
        assert_eq!(got0.qs, exp0.qs, "q8_0 qs idx={idx}");

        #[cfg(target_arch = "x86_64")]
        if KernelTable::has_avx2_fma_f16c() {
            let got0_2 = acme_engine::ops::simd::avx2::quantize_block_q8_0(&sub);
            assert_eq!(
                got0_2.d.to_bits(),
                exp0.d.to_bits(),
                "q8_0 avx2 d idx={idx}"
            );
            assert_eq!(got0_2.qs, exp0.qs, "q8_0 avx2 qs idx={idx}");
        }
    }
}

#[test]
fn test_simd_swiglu_accuracy_and_extremes() {
    let mut gate = Vec::with_capacity(1024);
    let mut up = Vec::with_capacity(1024);
    let extremes = [
        -120.0f32, -88.5, -88.0, -87.0, -20.0, -5.0, -1.0, -0.0, 0.0, 1.0, 5.0, 20.0, 87.0, 88.0,
        88.5, 120.0,
    ];
    for i in 0..1024usize {
        let g = if i < extremes.len() {
            extremes[i]
        } else {
            ((i as f32) * 0.047).sin() * 14.0
        };
        let u = ((i as f32) * 0.083).cos() * 2.5;
        gate.push(g);
        up.push(u);
    }

    let mut exp = vec![0.0f32; 1024];
    scalar::swiglu_slice(&gate, &up, &mut exp);
    let mut got = vec![0.0f32; 1024];
    swiglu(&gate, &up, &mut got);

    for (i, (&a, &b)) in got.iter().zip(exp.iter()).enumerate() {
        assert!(a.is_finite(), "swiglu non-finite at i={i}: {a}");
        let diff = (a - b).abs();
        assert!(
            diff <= 2e-6,
            "swiglu diff at i={i} (g={}): got={a} exp={b} diff={diff}",
            gate[i]
        );
    }

    #[cfg(target_arch = "x86_64")]
    if KernelTable::has_avx2_fma_f16c() {
        let mut got2 = vec![0.0f32; 1024];
        acme_engine::ops::simd::avx2::swiglu_slice(&gate, &up, &mut got2);
        for (i, (&a, &b)) in got2.iter().zip(exp.iter()).enumerate() {
            assert!(
                a.is_finite() && (a - b).abs() <= 2e-6,
                "avx2 swiglu i={i}: {a} vs {b}"
            );
        }
    }

    let mut ref_q8k = vec![BlockQ8_K::default(); 1024 / QK_K];
    let mut fused_q8k = vec![BlockQ8_K::default(); 1024 / QK_K];
    quantize_row_q8_k(&got, &mut ref_q8k).unwrap();
    swiglu_quantize_q8_k(&gate, &up, &mut fused_q8k).unwrap();
    for (a, b) in ref_q8k.iter().zip(fused_q8k.iter()) {
        assert_eq!(a.d.to_bits(), b.d.to_bits());
        assert_eq!(a.qs, b.qs);
        assert_eq!(a.bsums, b.bsums);
    }
}

#[test]
fn test_mtile4_l1d_blocking_and_parallel_repack_exact() {
    let kt = KernelTable::auto_detect();
    let pool_1 = ThreadPool::new(1);
    let pool_8 = ThreadPool::new(8);
    let in_dim = 512usize;

    for out_dim in [4usize, 28, 32, 36, 109] {
        for ty in [
            GgmlType::Q4_K,
            GgmlType::Q6_K,
            GgmlType::Q8_0,
            GgmlType::Q4_0,
        ] {
            let raw = encode_f32_mat(out_dim, in_dim, ty);
            let dims = [out_dim, in_dim];
            let view = TensorView::with_name(&raw, &dims, ty, "mtile4");
            let rep = RepackedMatrix::from_view_with_width(&view, RepackWidth::W4)
                .unwrap()
                .unwrap();

            for b in [1usize, 17, 64, 65, 129, 257] {
                let n_panels = b.div_ceil(16);
                let xb: Vec<f32> = (0..b * in_dim)
                    .map(|i| ((i as f32) * 0.017).sin() * 1.2)
                    .collect();
                let nb_k = in_dim / QK_K;
                let nb_l = in_dim / QK;
                let nb_max = nb_k.max(nb_l);
                let mut mq8 = vec![BlockQ8_0::default(); b * nb_l];
                let mut mq8k = vec![BlockQ8_K::default(); b * nb_k];
                let mut pi = vec![0i32; n_panels * nb_k * 64 * 16];
                let mut pd = vec![0.0f32; n_panels * nb_max * 16];
                let mut pb = vec![0i32; n_panels * (nb_k * 256).max(nb_l * 16)];
                let mut tmp0 = vec![0.0f32; out_dim * b];
                let mut tmp1 = vec![0.0f32; out_dim * b];
                let mut tmp2 = vec![0.0f32; out_dim * b];
                let mut ms = MatmulScratch {
                    q8: &mut mq8,
                    q8k: &mut mq8k,
                    panel_i32: &mut pi,
                    panel_d: &mut pd,
                    panel_bsum: &mut pb,
                    tmp0: &mut tmp0,
                    tmp1: &mut tmp1,
                    tmp2: &mut tmp2,
                };

                let mut g1 = vec![0.0f32; b * out_dim];
                let mut g8 = vec![0.0f32; b * out_dim];
                let mut g_raw = vec![0.0f32; b * out_dim];
                matmul_repacked_with(&rep, b, in_dim, &xb, &mut ms, &mut g1, &kt, &pool_1).unwrap();
                matmul_repacked_with(&rep, b, in_dim, &xb, &mut ms, &mut g8, &kt, &pool_8).unwrap();
                matmul_with(&view, b, in_dim, &xb, &mut ms, &mut g_raw, &kt, &pool_8).unwrap();

                assert_eq!(g1, g8, "mtile4 1T != 8T ({ty:?} out={out_dim} b={b})");
                let max_diff = g8
                    .iter()
                    .zip(g_raw.iter())
                    .map(|(a, c)| (a - c).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff <= 1e-4,
                    "mtile4 vs raw ({ty:?} out={out_dim} b={b}) max_diff={max_diff}"
                );
            }
        }
    }

    // Xác minh nhánh song song `pack_tiles` (>= 32_768 block) tạo dữ liệu khớp tuyệt đối với raw.
    let big_out = 16_400usize; // 4_100 tiles * 8 blocks/row = 32_800 blocks >= 32_768
    let big_in = 256usize;
    let raw_big = encode_f32_mat(big_out, big_in, GgmlType::Q8_0);
    let big_dims = [big_out, big_in];
    let big_view = TensorView::with_name(&raw_big, &big_dims, GgmlType::Q8_0, "big_q8");
    let big_rep = RepackedMatrix::from_view_with_width(&big_view, RepackWidth::W4)
        .unwrap()
        .unwrap();
    let x: Vec<f32> = (0..big_in).map(|i| ((i as f32) * 0.03).cos()).collect();
    let mut q8 = vec![BlockQ8_0::default(); big_in / QK];
    let mut qs = QuantScratch {
        q8: &mut q8,
        q8k: &mut [],
    };
    let mut o_rep = vec![0.0f32; big_out];
    let mut o_raw = vec![0.0f32; big_out];
    matvec_repacked_with(&big_rep, &x, &mut qs, &mut o_rep, &kt, &pool_8).unwrap();
    matvec_with(&big_view, &x, &mut qs, &mut o_raw, &kt, &pool_8).unwrap();
    let big_diff = o_rep
        .iter()
        .zip(o_raw.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(big_diff <= 1e-4, "parallel pack_tiles diff={big_diff}");
}
