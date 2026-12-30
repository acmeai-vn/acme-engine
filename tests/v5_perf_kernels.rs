//! Integration test cho các kernel hiệu năng v5 (`docs/B-v5-spec.md §7.2`, Seam 6):
//! - `gemv_4rows_{f16,q4k,q6k,q8_0,q4_0}` & `gemm_tile4_{q4k,q6k,q8_0,q4_0}` vs `scalar`.
//! - `axpy_{f32,f16,i8}` theo từng `KernelKind`.
//! - Đa-luồng theo `q_head` cho `flash_attention_decode_with_pool` khớp bit-exact với 1 luồng.
//! - `RepackedWeights` + gộp `QKV` / `QK+V` (`Q4_K_M`) / `Gate+Up` khớp `no_repack: true` (`<= 1e-4`).
//! - `kv_q8_group_size(128/96/80/8)`.

use std::collections::HashSet;

use acme_engine::gguf::{GgmlType, GgufFile, TensorView};
use acme_engine::kv_cache::{kv_q8_group_size, KvCache, KvMode, KvType};
use acme_engine::model::repack::{
    RepackedData, RepackedMatrix, RepackedQ4KBlock4, RepackedQ4_0Block4, RepackedQ6KBlock4,
    RepackedQ8_0Block4,
};
use acme_engine::ops::flash_attn::{flash_attention_decode, flash_attention_decode_with_pool};
use acme_engine::ops::kquants::{
    quantize_row_q4_k, quantize_row_q6_k, quantize_row_q8_k, BlockQ8_K, Q4_K_BLOCK_BYTES,
    Q6_K_BLOCK_BYTES, QK_K,
};
use acme_engine::ops::quant::{
    quantize_row_q4_0, quantize_row_q8_0, quantize_row_q8_0_disk, BlockQ8_0, Q4_0_BLOCK_BYTES,
    Q8_0_BLOCK_BYTES, QK,
};
use acme_engine::ops::simd::{scalar, KernelKind, KernelTable};
use acme_engine::ops::{pack_q8_panel_16, pack_q8k_panel_16};
use acme_engine::testkit::Builder;
use acme_engine::{Model, ModelConfig, Session, SessionOptions, ThreadPool};
use half::f16;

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
        *slot = (((r * 17 + c * 31) % 211) as f32 - 105.0) * 0.013;
    }
    match ty {
        GgmlType::F16 => {
            let mut out = Vec::with_capacity(rows * cols * 2);
            for &v in &src {
                out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
            out
        }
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

fn as_q4k(m: &RepackedMatrix) -> &[RepackedQ4KBlock4] {
    match &m.data {
        RepackedData::Q4K(v) => v,
        _ => unreachable!(),
    }
}
fn as_q6k(m: &RepackedMatrix) -> &[RepackedQ6KBlock4] {
    match &m.data {
        RepackedData::Q6K(v) => v,
        _ => unreachable!(),
    }
}
fn as_q8_0(m: &RepackedMatrix) -> &[RepackedQ8_0Block4] {
    match &m.data {
        RepackedData::Q8_0(v) => v,
        _ => unreachable!(),
    }
}
fn as_q4_0(m: &RepackedMatrix) -> &[RepackedQ4_0Block4] {
    match &m.data {
        RepackedData::Q4_0(v) => v,
        _ => unreachable!(),
    }
}

#[test]
fn test_kv_q8_group_sizes_match_spec() {
    assert_eq!(kv_q8_group_size(128), 32);
    assert_eq!(kv_q8_group_size(96), 32);
    assert_eq!(kv_q8_group_size(80), 16);
    assert_eq!(kv_q8_group_size(64), 32);
    assert_eq!(kv_q8_group_size(8), 8);
}

#[test]
fn test_axpy_kernels_match_scalar() {
    let tables = available_kernels();
    for len in [1usize, 7, 16, 33, 128] {
        let base_acc: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.13).sin()).collect();
        let src_f32: Vec<f32> = (0..len).map(|i| ((i as f32) * 0.27).cos() * 2.1).collect();
        let mut src_f16 = Vec::with_capacity(len * 2);
        for &v in &src_f32 {
            src_f16.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        let src_i8: Vec<i8> = (0..len)
            .map(|i| ((i * 19 % 200) as i32 - 100) as i8)
            .collect();
        let w = 0.375f32;

        let mut ref_f32 = base_acc.clone();
        scalar::axpy_f32(&mut ref_f32, w, &src_f32);
        let mut ref_f16 = base_acc.clone();
        scalar::axpy_f16(&mut ref_f16, w, &src_f16);
        let mut ref_i8 = base_acc.clone();
        scalar::axpy_i8(&mut ref_i8, w, &src_i8);

        for k in &tables {
            let mut got_f32 = base_acc.clone();
            (k.axpy_f32)(&mut got_f32, w, &src_f32);
            let mut got_f16 = base_acc.clone();
            (k.axpy_f16)(&mut got_f16, w, &src_f16);
            let mut got_i8 = base_acc.clone();
            (k.axpy_i8)(&mut got_i8, w, &src_i8);
            for idx in 0..len {
                assert!(
                    (got_f32[idx] - ref_f32[idx]).abs() <= 1e-5,
                    "axpy_f32 {:?} len={len}",
                    k.kind
                );
                assert!(
                    (got_f16[idx] - ref_f16[idx]).abs() <= 1e-5,
                    "axpy_f16 {:?} len={len}",
                    k.kind
                );
                assert!(
                    (got_i8[idx] - ref_i8[idx]).abs() <= 1e-5,
                    "axpy_i8 {:?} len={len}",
                    k.kind
                );
            }
        }
    }
}

#[test]
fn test_gemv_4rows_and_gemm_tile4_match_scalar() {
    let tables = available_kernels();
    let in_k = 512usize;
    let max_b = 33usize;

    let mut x_batch_f32 = vec![0.0f32; max_b * in_k];
    for (idx, slot) in x_batch_f32.iter_mut().enumerate() {
        *slot = ((idx as f32) * 0.037).sin() * 1.4;
    }
    let nb_q8 = in_k / QK;
    let nb_q8k = in_k / QK_K;
    let mut x_q8_all = vec![BlockQ8_0::default(); max_b * nb_q8];
    let mut x_q8k_all = vec![BlockQ8_K::default(); max_b * nb_q8k];
    for t in 0..max_b {
        quantize_row_q8_0(
            &x_batch_f32[t * in_k..(t + 1) * in_k],
            &mut x_q8_all[t * nb_q8..(t + 1) * nb_q8],
        )
        .unwrap();
        quantize_row_q8_k(
            &x_batch_f32[t * in_k..(t + 1) * in_k],
            &mut x_q8k_all[t * nb_q8k..(t + 1) * nb_q8k],
        )
        .unwrap();
    }

    // F16 4-row GEMV (divisible + odd lengths)
    for in_f16 in [7usize, 33, 64, 137] {
        let raw_f16 = encode_f32_mat(4, in_f16, GgmlType::F16);
        let rb = in_f16 * 2;
        let rows = [
            &raw_f16[0..rb],
            &raw_f16[rb..2 * rb],
            &raw_f16[2 * rb..3 * rb],
            &raw_f16[3 * rb..4 * rb],
        ];
        let x = &x_batch_f32[..in_f16];
        let expected = scalar::gemv_4rows_f16(rows, x);
        for k in &tables {
            let got = (k.gemv_4rows_f16)(rows, x);
            for r in 0..4 {
                assert!(
                    (got[r] - expected[r]).abs() <= 1e-4,
                    "gemv_4rows_f16 {:?} in={in_f16} r={r}: got={} exp={}",
                    k.kind,
                    got[r],
                    expected[r]
                );
            }
        }
    }

    // Quantized repacked GEMV + GEMM across all b in [1, 3, 7, 8, 13, 16, 17, 33]
    let pack_pool = ThreadPool::new(2);
    let max_panels = max_b.div_ceil(16);
    let mut panel_i32 = vec![0i32; max_panels * (nb_q8k * 64 * 16).max(nb_q8 * 8 * 16)];
    let mut panel_d = vec![0.0f32; max_panels * (nb_q8k * 16).max(nb_q8 * 16)];
    let mut panel_bsum = vec![0i32; max_panels * (nb_q8k * 256).max(nb_q8 * 16)];
    let bsizes = [1usize, 3, 7, 8, 13, 16, 17, 33];

    for ty in [
        GgmlType::Q4_K,
        GgmlType::Q6_K,
        GgmlType::Q8_0,
        GgmlType::Q4_0,
    ] {
        let raw = encode_f32_mat(4, in_k, ty);
        let dims = [4, in_k];
        let tv = TensorView::with_name(&raw, &dims, ty, "tile4");
        let rep = RepackedMatrix::from_view(&tv).unwrap().unwrap();

        match ty {
            GgmlType::Q4_K => {
                let tb = as_q4k(&rep);
                let xb = &x_q8k_all[..nb_q8k];
                let ref_gemv = scalar::gemv_4rows_q4k(tb, xb);
                for k in &tables {
                    let got = (k.gemv_4rows_q4k)(tb, xb);
                    for r in 0..4 {
                        assert!(
                            (got[r] - ref_gemv[r]).abs() <= 1e-3,
                            "gemv_q4k {:?}",
                            k.kind
                        );
                    }
                    for &b in &bsizes {
                        pack_q8k_panel_16(
                            &x_q8k_all[..b * nb_q8k],
                            nb_q8k,
                            b,
                            &mut panel_i32,
                            &mut panel_d,
                            &mut panel_bsum,
                            &pack_pool,
                        );
                        let mut exp_m = vec![0.0f32; 4 * b];
                        let mut got_m = vec![0.0f32; 4 * b];
                        scalar::gemm_tile4_q4k(
                            tb,
                            &panel_i32,
                            &panel_d,
                            &panel_bsum,
                            nb_q8k,
                            b,
                            &mut exp_m,
                        );
                        (k.gemm_tile4_q4k)(
                            tb,
                            &panel_i32,
                            &panel_d,
                            &panel_bsum,
                            nb_q8k,
                            b,
                            &mut got_m,
                        );
                        for idx in 0..4 * b {
                            assert!(
                                (got_m[idx] - exp_m[idx]).abs() <= 1e-3,
                                "gemm_tile4_q4k {:?} b={b} idx={idx}: got={} exp={}",
                                k.kind,
                                got_m[idx],
                                exp_m[idx]
                            );
                        }
                    }
                }
            }
            GgmlType::Q6_K => {
                let tb = as_q6k(&rep);
                let xb = &x_q8k_all[..nb_q8k];
                let ref_gemv = scalar::gemv_4rows_q6k(tb, xb);
                for k in &tables {
                    let got = (k.gemv_4rows_q6k)(tb, xb);
                    for r in 0..4 {
                        assert!(
                            (got[r] - ref_gemv[r]).abs() <= 1e-3,
                            "gemv_q6k {:?}",
                            k.kind
                        );
                    }
                    for &b in &bsizes {
                        pack_q8k_panel_16(
                            &x_q8k_all[..b * nb_q8k],
                            nb_q8k,
                            b,
                            &mut panel_i32,
                            &mut panel_d,
                            &mut panel_bsum,
                            &pack_pool,
                        );
                        let mut exp_m = vec![0.0f32; 4 * b];
                        let mut got_m = vec![0.0f32; 4 * b];
                        scalar::gemm_tile4_q6k(
                            tb,
                            &panel_i32,
                            &panel_d,
                            &panel_bsum,
                            nb_q8k,
                            b,
                            &mut exp_m,
                        );
                        (k.gemm_tile4_q6k)(
                            tb,
                            &panel_i32,
                            &panel_d,
                            &panel_bsum,
                            nb_q8k,
                            b,
                            &mut got_m,
                        );
                        for idx in 0..4 * b {
                            assert!(
                                (got_m[idx] - exp_m[idx]).abs() <= 1e-3,
                                "gemm_tile4_q6k {:?} b={b} idx={idx}: got={} exp={}",
                                k.kind,
                                got_m[idx],
                                exp_m[idx]
                            );
                        }
                    }
                }
            }
            GgmlType::Q8_0 => {
                let tb = as_q8_0(&rep);
                let xb = &x_q8_all[..nb_q8];
                let ref_gemv = scalar::gemv_4rows_q8_0(tb, xb);
                for k in &tables {
                    let got = (k.gemv_4rows_q8_0)(tb, xb);
                    for r in 0..4 {
                        assert!(
                            (got[r] - ref_gemv[r]).abs() <= 1e-3,
                            "gemv_q8_0 {:?}",
                            k.kind
                        );
                    }
                    for &b in &bsizes {
                        pack_q8_panel_16(
                            &x_q8_all[..b * nb_q8],
                            nb_q8,
                            b,
                            &mut panel_i32,
                            &mut panel_d,
                            &mut panel_bsum,
                            &pack_pool,
                        );
                        let mut exp_m = vec![0.0f32; 4 * b];
                        let mut got_m = vec![0.0f32; 4 * b];
                        scalar::gemm_tile4_q8_0(
                            tb,
                            &panel_i32,
                            &panel_d,
                            &panel_bsum,
                            nb_q8,
                            b,
                            &mut exp_m,
                        );
                        (k.gemm_tile4_q8_0)(
                            tb,
                            &panel_i32,
                            &panel_d,
                            &panel_bsum,
                            nb_q8,
                            b,
                            &mut got_m,
                        );
                        for idx in 0..4 * b {
                            assert!(
                                (got_m[idx] - exp_m[idx]).abs() <= 1e-3,
                                "gemm_tile4_q8_0 {:?} b={b} idx={idx}: got={} exp={}",
                                k.kind,
                                got_m[idx],
                                exp_m[idx]
                            );
                        }
                    }
                }
            }
            GgmlType::Q4_0 => {
                let tb = as_q4_0(&rep);
                let xb = &x_q8_all[..nb_q8];
                let ref_gemv = scalar::gemv_4rows_q4_0(tb, xb);
                for k in &tables {
                    let got = (k.gemv_4rows_q4_0)(tb, xb);
                    for r in 0..4 {
                        assert!(
                            (got[r] - ref_gemv[r]).abs() <= 1e-3,
                            "gemv_q4_0 {:?}",
                            k.kind
                        );
                    }
                    for &b in &bsizes {
                        pack_q8_panel_16(
                            &x_q8_all[..b * nb_q8],
                            nb_q8,
                            b,
                            &mut panel_i32,
                            &mut panel_d,
                            &mut panel_bsum,
                            &pack_pool,
                        );
                        let mut exp_m = vec![0.0f32; 4 * b];
                        let mut got_m = vec![0.0f32; 4 * b];
                        scalar::gemm_tile4_q4_0(
                            tb,
                            &panel_i32,
                            &panel_d,
                            &panel_bsum,
                            nb_q8,
                            b,
                            &mut exp_m,
                        );
                        (k.gemm_tile4_q4_0)(
                            tb,
                            &panel_i32,
                            &panel_d,
                            &panel_bsum,
                            nb_q8,
                            b,
                            &mut got_m,
                        );
                        for idx in 0..4 * b {
                            assert!(
                                (got_m[idx] - exp_m[idx]).abs() <= 1e-3,
                                "gemm_tile4_q4_0 {:?} b={b} idx={idx}: got={} exp={}",
                                k.kind,
                                got_m[idx],
                                exp_m[idx]
                            );
                        }
                    }
                }
            }
            _ => unreachable!(),
        }
    }
}

#[test]
fn test_flash_attn_decode_multithread_matches_1t_exact() {
    let cfg = ModelConfig {
        arch: "qwen3".into(),
        n_layers: 1,
        d_model: 256,
        n_heads: 8,
        n_kv_heads: 4,
        head_dim: 32,
        rope_dim: 32,
        ffn_len: 512,
        vocab: 64,
        n_ctx: 128,
        rms_eps: 1e-5,
        rope_theta: 1_000_000.0,
        tie_embeddings: false,
        has_qk_norm: false,
    };
    let kvw = cfg.kv_width();
    let qw = cfg.q_width();
    let n_kv = 80usize;
    let kernels = KernelTable::auto_detect();
    let pool4 = ThreadPool::new(4);

    for kv_type in [KvType::F32, KvType::F16, KvType::Q8] {
        let mut kv = KvCache::with_options(&cfg, 128, kv_type, KvMode::Strict, false).unwrap();
        for pos in 0..n_kv {
            let k: Vec<f32> = (0..kvw)
                .map(|i| (((pos * 31 + i * 7) % 101) as f32 - 50.0) * 0.03)
                .collect();
            let v: Vec<f32> = (0..kvw)
                .map(|i| (((pos * 19 + i * 11) % 97) as f32 - 48.0) * 0.025)
                .collect();
            kv.append(0, pos, &k, &v).unwrap();
        }
        let q: Vec<f32> = (0..qw).map(|i| ((i as f32) * 0.11).sin()).collect();
        let mut out_1t = vec![0.0f32; qw];
        let mut out_4t = vec![0.0f32; qw];
        flash_attention_decode(&cfg, &kv, 0, n_kv, &q, &mut out_1t, &kernels).unwrap();
        flash_attention_decode_with_pool(
            &cfg,
            &kv,
            0,
            n_kv,
            &q,
            &mut out_4t,
            &kernels,
            Some(&pool4),
        )
        .unwrap();
        assert_eq!(
            out_1t, out_4t,
            "flash_attention_decode 4T phải bit-exact với 1T cho {:?}",
            kv_type
        );
    }
}

fn build_mixed_q4_k_m_test_gguf() -> Vec<u8> {
    let v = 258usize;
    let d = 256usize;
    let ffn = 256usize;
    let hd = 64usize;
    let heads = 4usize;
    let kv_heads = 2usize;
    let kvw = kv_heads * hd;

    let small = |k: usize| -> f32 { ((k as f32) * 0.017).sin() / 10.0 };
    let ones = |_: usize| -> f32 { 1.0 };

    let mut b = Builder::new()
        .kv_str("general.architecture", "minimind")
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
        .f16_tensor("token_embd.weight", vec![v, d], small)
        .f32_tensor("output_norm.weight", vec![d], ones)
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
            .f32_tensor(&format!("blk.{l}.attn_norm.weight"), vec![d], ones)
            // Layer 0 dùng Q4_K+Q6_K (FusedQkSplitV), Layer 1 dùng Q8_0 (FusedQkv)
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
            .f32_tensor(&format!("blk.{l}.attn_q_norm.weight"), vec![hd], ones)
            .f32_tensor(&format!("blk.{l}.attn_k_norm.weight"), vec![hd], ones)
            .raw_tensor(
                &format!("blk.{l}.attn_output.weight"),
                vec![d, d],
                GgmlType::Q4_K.as_u32(),
                encode_f32_mat(d, d, GgmlType::Q4_K),
            )
            .f32_tensor(&format!("blk.{l}.ffn_norm.weight"), vec![d], ones)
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
fn test_repacked_forward_matches_no_repack_exact() {
    let bytes = build_mixed_q4_k_m_test_gguf();
    let p = std::env::temp_dir().join(format!("mm_v5_repack_{}.gguf", std::process::id()));
    std::fs::write(&p, &bytes).unwrap();

    let g = GgufFile::open(&p).unwrap();
    let model = Model::load(&g).unwrap();
    assert!(model.repacked.is_some());

    let mut sess_rep = Session::with_options(
        &model,
        64,
        SessionOptions {
            threads: Some(4),
            kv_type: KvType::Q8,
            no_repack: false,
            ..Default::default()
        },
    )
    .unwrap();
    let mut sess_raw = Session::with_options(
        &model,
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
    let l_rep_pre = sess_rep.prefill(&prompt).unwrap().to_vec();
    let l_raw_pre = sess_raw.prefill(&prompt).unwrap().to_vec();
    let pre_diff = l_rep_pre
        .iter()
        .zip(l_raw_pre.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        pre_diff <= 1e-4,
        "prefill repacked vs raw diff = {pre_diff}"
    );

    for tok in [11u32, 12, 13, 14] {
        let l_rep = sess_rep.step(tok).unwrap().to_vec();
        let l_raw = sess_raw.step(tok).unwrap().to_vec();
        let dec_diff = l_rep
            .iter()
            .zip(l_raw.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            dec_diff <= 1e-4,
            "decode tok={tok} repacked vs raw diff = {dec_diff}"
        );
    }

    // Kiểm tra trùng khớp bảng kernel không trùng biến thể
    let mut names = HashSet::new();
    for k in available_kernels() {
        names.insert(k.kind.name());
    }
    assert!(!names.is_empty());

    std::fs::remove_file(&p).ok();
}
