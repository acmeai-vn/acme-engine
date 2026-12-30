//! Kiểm thử đối chiếu kernel SIMD với `scalar` (`docs/B-v1-spec.md §11.1`).

use acme_engine::ops::quant::{
    quantize_row_q4_0, quantize_row_q8_0, quantize_row_q8_0_disk, BlockQ8_0, Q4_0_BLOCK_BYTES,
    Q8_0_BLOCK_BYTES, QK,
};
use acme_engine::ops::simd::{KernelKind, KernelTable};

fn deterministic_vec(len: usize, seed: usize) -> Vec<f32> {
    let freq = 0.173 + (seed as f32) * 0.618_034;
    (0..len)
        .map(|i| {
            let t = (i + 1) as f32;
            (t * freq + seed as f32).sin() * 0.35 + (t * (freq * 0.43)).cos() * 0.15
        })
        .collect()
}

fn active_simd_table() -> KernelTable {
    let kt = KernelTable::auto_detect();
    if cfg!(target_arch = "x86_64") && KernelTable::has_avx512() {
        assert_eq!(kt.kind, KernelKind::Avx512);
    } else if cfg!(target_arch = "x86_64") && KernelTable::has_avx2_fma_f16c() {
        assert_eq!(kt.kind, KernelKind::Avx2);
    } else if cfg!(target_arch = "aarch64") {
        assert_eq!(kt.kind, KernelKind::Neon);
    }
    kt
}

#[test]
fn test_dot_q8_simd_matches_scalar() {
    let scalar = KernelTable::scalar();
    let simd = active_simd_table();

    for &len in &[32usize, 64, 1024, 3072] {
        let w = deterministic_vec(len, 1);
        let x = deterministic_vec(len, 2);
        let nb = len / QK;
        let mut w_bytes = vec![0u8; nb * Q8_0_BLOCK_BYTES];
        quantize_row_q8_0_disk(&w, &mut w_bytes).unwrap();
        let mut x_blocks = vec![BlockQ8_0::default(); nb];
        quantize_row_q8_0(&x, &mut x_blocks).unwrap();

        let ref_val = (scalar.dot_q8_q8)(&w_bytes, &x_blocks);
        let got_val = (simd.dot_q8_q8)(&w_bytes, &x_blocks);
        let diff = (ref_val - got_val).abs();
        assert!(
            diff < 1e-5,
            "len={len}: scalar={ref_val} vs simd={got_val} (diff={diff})"
        );
    }
}

#[test]
fn test_dot_q8_no_i16_overflow_with_extreme_disk_weights() {
    // Ngay cả khi trọng số trên đĩa chứa -128, quantize_row_q8_0 clamp [-127, 127]
    // nên _mm256_maddubs_epi16 tuyệt đối không tràn i16.
    let scalar = KernelTable::scalar();
    let simd = active_simd_table();

    let mut w_bytes = vec![0u8; 2 * Q8_0_BLOCK_BYTES];
    for blk in w_bytes.chunks_exact_mut(Q8_0_BLOCK_BYTES) {
        let d_bits = half::f16::from_f32(0.5).to_bits().to_le_bytes();
        blk[0] = d_bits[0];
        blk[1] = d_bits[1];
        for q in &mut blk[2..] {
            *q = (-128i8) as u8;
        }
    }
    let x = vec![-1.0f32; 64];
    let mut x_blocks = vec![BlockQ8_0::default(); 2];
    quantize_row_q8_0(&x, &mut x_blocks).unwrap();

    let ref_val = (scalar.dot_q8_q8)(&w_bytes, &x_blocks);
    let got_val = (simd.dot_q8_q8)(&w_bytes, &x_blocks);
    assert!((ref_val - got_val).abs() < 1e-5, "{ref_val} vs {got_val}");
}

#[test]
fn test_dot_q4_simd_matches_scalar() {
    let scalar = KernelTable::scalar();
    let simd = active_simd_table();

    for &len in &[32usize, 64, 1024, 3072] {
        let w = deterministic_vec(len, 3);
        let x = deterministic_vec(len, 4);
        let nb = len / QK;
        let mut w_bytes = vec![0u8; nb * Q4_0_BLOCK_BYTES];
        quantize_row_q4_0(&w, &mut w_bytes).unwrap();
        let mut x_blocks = vec![BlockQ8_0::default(); nb];
        quantize_row_q8_0(&x, &mut x_blocks).unwrap();

        let ref_val = (scalar.dot_q4_q8)(&w_bytes, &x_blocks);
        let got_val = (simd.dot_q4_q8)(&w_bytes, &x_blocks);
        let diff = (ref_val - got_val).abs();
        assert!(
            diff < 1e-5,
            "len={len}: scalar={ref_val} vs simd={got_val} (diff={diff})"
        );
    }
}

#[test]
fn test_dot_f16_simd_matches_scalar() {
    let scalar = KernelTable::scalar();
    let simd = active_simd_table();

    for &len in &[1usize, 7, 8, 13, 16, 32, 97, 1024, 1025] {
        let w = deterministic_vec(len, 5);
        let x = deterministic_vec(len, 6);
        let mut w_bytes = Vec::with_capacity(len * 2);
        for &v in &w {
            w_bytes.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
        }

        let ref_val = (scalar.dot_f16)(&w_bytes, &x);
        let got_val = (simd.dot_f16)(&w_bytes, &x);
        let diff = (ref_val - got_val).abs();
        assert!(
            diff < 1e-4,
            "len={len}: scalar={ref_val} vs simd={got_val} (diff={diff})"
        );
    }
}

#[test]
fn test_dot_f32_simd_matches_scalar() {
    let scalar = KernelTable::scalar();
    let simd = active_simd_table();

    for &len in &[1usize, 7, 8, 13, 16, 32, 97, 1024, 1025] {
        let a = deterministic_vec(len, 7);
        let b = deterministic_vec(len, 8);

        let ref_val = (scalar.dot_f32)(&a, &b);
        let got_val = (simd.dot_f32)(&a, &b);
        let diff = (ref_val - got_val).abs();
        assert!(
            diff < 1e-5,
            "len={len}: scalar={ref_val} vs simd={got_val} (diff={diff})"
        );

        let mut a_bytes = Vec::with_capacity(len * 4);
        for &v in &a {
            a_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let got_bytes = (simd.dot_f32_bytes)(&a_bytes, &b);
        assert!(
            (ref_val - got_bytes).abs() < 1e-5,
            "bytes len={len}: {ref_val} vs {got_bytes}"
        );
    }
}

#[test]
fn kernel_table_rejects_unsupported_arch() {
    if !cfg!(target_arch = "aarch64") {
        assert!(KernelTable::new(KernelKind::Neon).is_err());
    }
    if !cfg!(target_arch = "x86_64") {
        assert!(KernelTable::new(KernelKind::Avx2).is_err());
    }
}

#[test]
fn test_matvec_multithread_bit_exact() {
    use acme_engine::gguf::{GgmlType, TensorView};
    use acme_engine::ops::matvec::{matvec_with, QuantScratch};
    use acme_engine::ThreadPool;

    let rows = 257usize;
    let cols = 128usize;
    let w_f32: Vec<f32> = deterministic_vec(rows * cols, 11);
    let x = deterministic_vec(cols, 12);

    // F32
    let mut f32_bytes = Vec::with_capacity(w_f32.len() * 4);
    for &v in &w_f32 {
        f32_bytes.extend_from_slice(&v.to_le_bytes());
    }
    // F16
    let mut f16_bytes = Vec::with_capacity(w_f32.len() * 2);
    for &v in &w_f32 {
        f16_bytes.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
    }
    // Q8_0
    let nb = cols / QK;
    let mut q8_bytes = vec![0u8; rows * nb * Q8_0_BLOCK_BYTES];
    for r in 0..rows {
        quantize_row_q8_0_disk(
            &w_f32[r * cols..(r + 1) * cols],
            &mut q8_bytes[r * nb * Q8_0_BLOCK_BYTES..(r + 1) * nb * Q8_0_BLOCK_BYTES],
        )
        .unwrap();
    }
    // Q4_0
    let mut q4_bytes = vec![0u8; rows * nb * Q4_0_BLOCK_BYTES];
    for r in 0..rows {
        quantize_row_q4_0(
            &w_f32[r * cols..(r + 1) * cols],
            &mut q4_bytes[r * nb * Q4_0_BLOCK_BYTES..(r + 1) * nb * Q4_0_BLOCK_BYTES],
        )
        .unwrap();
    }

    let dims = [rows, cols];
    let kt = KernelTable::auto_detect();
    let pool1 = ThreadPool::new(1);
    let pool4 = ThreadPool::new(4);
    let mut x_q8_1 = vec![BlockQ8_0::default(); nb];
    let mut x_q8_4 = vec![BlockQ8_0::default(); nb];

    for (label, ty, data) in [
        ("f32", GgmlType::F32, f32_bytes.as_slice()),
        ("f16", GgmlType::F16, f16_bytes.as_slice()),
        ("q8_0", GgmlType::Q8_0, q8_bytes.as_slice()),
        ("q4_0", GgmlType::Q4_0, q4_bytes.as_slice()),
    ] {
        let view = TensorView::with_name(data, &dims, ty, label);
        let mut out1 = vec![0.0f32; rows];
        let mut out4 = vec![0.0f32; rows];
        let mut qs1 = QuantScratch {
            q8: &mut x_q8_1,
            q8k: &mut [],
        };
        let mut qs4 = QuantScratch {
            q8: &mut x_q8_4,
            q8k: &mut [],
        };
        matvec_with(&view, &x, &mut qs1, &mut out1, &kt, &pool1).unwrap();
        matvec_with(&view, &x, &mut qs4, &mut out4, &kt, &pool4).unwrap();
        let bits1: Vec<u32> = out1.iter().map(|v| v.to_bits()).collect();
        let bits4: Vec<u32> = out4.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            bits1, bits4,
            "{label}: threads=1 vs threads=4 phải bit-exact"
        );
    }
}

#[test]
fn test_session_multithread_bit_exact() {
    use acme_engine::gguf::GgufFile;
    use acme_engine::testkit::selftest_builder;
    use acme_engine::{Model, Session, SessionOptions};

    let mut p = std::env::temp_dir();
    p.push(format!("mmq_mt_session_{}.gguf", std::process::id()));
    std::fs::write(&p, selftest_builder().build(32)).unwrap();

    let g = GgufFile::open_with_options(&p, true).unwrap();
    let model = Model::load(&g).unwrap();

    let mut s1 = Session::with_options(
        &model,
        16,
        SessionOptions {
            threads: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    let mut s4 = Session::with_options(
        &model,
        16,
        SessionOptions {
            threads: Some(4),
            ..Default::default()
        },
    )
    .unwrap();

    let l1: Vec<u32> = s1
        .prefill(&[1, 2, 3, 4])
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect();
    let l4: Vec<u32> = s4
        .prefill(&[1, 2, 3, 4])
        .unwrap()
        .iter()
        .map(|v| v.to_bits())
        .collect();
    assert_eq!(l1, l4);

    std::fs::remove_file(&p).ok();
}

#[test]
fn test_rope_interleaved_llamacpp() {
    use acme_engine::ops::rope::{rope_inplace_with_layout, rope_tables, RopeLayout};

    let pos = 3usize;
    let theta = 10_000.0f32;
    let (cos, sin) = rope_tables(pos, 4, theta);

    // Interleaved ghép cặp (0, 1) với (cos[0], sin[0]) và (2, 3) với (cos[1], sin[1]).
    let mut v = [1.0f32, 2.0, 3.0, 4.0];
    rope_inplace_with_layout(&mut v, pos, 4, theta, 4, RopeLayout::Interleaved);

    let want = [
        1.0 * cos[0] - 2.0 * sin[0],
        2.0 * cos[0] + 1.0 * sin[0],
        3.0 * cos[1] - 4.0 * sin[1],
        4.0 * cos[1] + 3.0 * sin[1],
    ];
    for (g, w) in v.iter().zip(want.iter()) {
        assert!((g - w).abs() < 1e-6, "{g} vs {w}");
    }
}

#[test]
fn test_quantize_cli_verify() {
    use acme_engine::gguf::{GgmlType, GgufFile};
    use acme_engine::testkit::write_selftest_gguf;
    use acme_engine::{quantize_gguf, EmbedType, Model, QuantType, QuantizeOptions, Session};

    let pid = std::process::id();
    let src = std::env::temp_dir().join(format!("mmq_qsrc_{pid}.gguf"));
    write_selftest_gguf(&src).unwrap();

    for (qt, suffix) in [(QuantType::Q8_0, "q8"), (QuantType::Q4_0, "q4")] {
        let dst = std::env::temp_dir().join(format!("mmq_qdst_{suffix}_{pid}.gguf"));
        let stats = quantize_gguf(&QuantizeOptions {
            in_path: src.clone(),
            out_path: dst.clone(),
            target: qt,
            embed_type: Some(EmbedType::F16),
            plan_path: None,
            verify: true,
        })
        .unwrap();
        assert!(stats.quantized_tensors > 0);
        assert!(stats.verify.as_ref().unwrap().checked_tensors > 0);

        let g = GgufFile::open(&dst).unwrap();
        assert_eq!(
            g.tensor_info("blk.0.attn_q.weight").unwrap().ty,
            qt.base_ggml_type()
        );
        assert_eq!(
            g.tensor_info("blk.0.attn_norm.weight").unwrap().ty,
            GgmlType::F32
        );
        assert_eq!(
            g.tensor_info("token_embd.weight").unwrap().ty,
            GgmlType::F16
        );

        let model = Model::load(&g).unwrap();
        let mut s = Session::new(&model, 16).unwrap();
        let logits = s.prefill(&[1, 2, 3]).unwrap();
        assert_eq!(logits.len(), model.cfg.vocab);
        assert!(logits.iter().all(|v| v.is_finite()));
        drop(s);
        drop(model);
        drop(g);
        std::fs::remove_file(&dst).ok();
    }

    std::fs::remove_file(&src).ok();
}
