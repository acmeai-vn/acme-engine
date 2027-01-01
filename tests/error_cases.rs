//! 20 trường hợp đầu vào hỏng — đảm bảo không bao giờ `panic!` (spec §14.4).

use std::path::PathBuf;

use acme_engine::error::AppError;
use acme_engine::gguf::GgufFile;
use acme_engine::model::{Model, ModelConfig, Session};
use acme_engine::testkit::{selftest_builder, Builder};
use acme_engine::tokenizer::bytes::byte_to_char;
use acme_engine::tokenizer::Bpe;
use acme_engine::KvCache;

fn write_tmp(name: &str, bytes: &[u8]) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("mmq_err_{name}_{}.gguf", std::process::id()));
    std::fs::write(&p, bytes).expect("ghi file tạm");
    p
}

fn minimal_bpe_builder() -> Builder {
    let tokens: Vec<String> = (0..256u32)
        .map(|b| byte_to_char(b as u8).to_string())
        .collect();
    Builder::new()
        .kv_str("general.architecture", "minimind")
        .kv_strs("tokenizer.ggml.tokens", tokens)
        .kv_strs("tokenizer.ggml.merges", Vec::new())
}

#[test]
fn case_01_missing_file_returns_io() {
    let err = GgufFile::open("khong_ton_tai_xyz_12345.gguf").unwrap_err();
    assert_eq!(err.exit_code(), 3);
    assert!(matches!(err, AppError::Io { .. }));
}

#[test]
fn case_02_empty_and_truncated_file() {
    let p_empty = write_tmp("empty", &[]);
    let err1 = GgufFile::open(&p_empty).unwrap_err();
    assert_eq!(err1.exit_code(), 3);
    std::fs::remove_file(&p_empty).ok();

    let full = selftest_builder().build(32);
    let p_trunc = write_tmp("trunc", &full[..full.len() / 3]);
    let err2 = GgufFile::open(&p_trunc).unwrap_err();
    assert_eq!(err2.exit_code(), 3);
    std::fs::remove_file(&p_trunc).ok();
}

#[test]
fn case_03_bad_magic() {
    let p = write_tmp(
        "magic",
        b"NOPE\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00",
    );
    let err = GgufFile::open(&p).unwrap_err();
    assert_eq!(err.exit_code(), 3);
    assert!(matches!(err, AppError::BadGguf(_)));
    std::fs::remove_file(&p).ok();
}

#[test]
fn case_04_unsupported_version() {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    let p = write_tmp("ver1", &bytes);
    let err = GgufFile::open(&p).unwrap_err();
    assert_eq!(err.exit_code(), 3);
    assert!(matches!(err, AppError::UnsupportedVersion(1)));
    std::fs::remove_file(&p).ok();
}

#[test]
fn case_05_non_utf8_metadata_string() {
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes()); // tensors
    b.extend_from_slice(&1u64.to_le_bytes()); // kv = 1
    b.extend_from_slice(&3u64.to_le_bytes()); // key len = 3
    b.extend_from_slice(&[0xFF, 0xFE, 0xFD]); // invalid UTF-8
    let p = write_tmp("utf8", &b);
    let err = GgufFile::open(&p).unwrap_err();
    assert!(matches!(err, AppError::BadGguf(_)));
    std::fs::remove_file(&p).ok();
}

#[test]
fn case_06_oversized_metadata_array_length_no_oom() {
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.push(b'a');
    b.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
    b.extend_from_slice(&4u32.to_le_bytes()); // U32
    b.extend_from_slice(&u64::MAX.to_le_bytes()); // huge len
    let p = write_tmp("huge_arr", &b);
    let err = GgufFile::open(&p).unwrap_err();
    assert!(matches!(err, AppError::BadGguf(_)));
    std::fs::remove_file(&p).ok();
}

#[test]
fn case_07_deeply_nested_array_rejected() {
    let mut b = b"GGUF".to_vec();
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&0u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes());
    b.push(b'x');
    b.extend_from_slice(&9u32.to_le_bytes()); // outer ARRAY
    for _ in 0..9 {
        b.extend_from_slice(&9u32.to_le_bytes()); // elem_type = ARRAY
        b.extend_from_slice(&1u64.to_le_bytes()); // len = 1
    }
    let p = write_tmp("deep_arr", &b);
    let err = GgufFile::open(&p).unwrap_err();
    assert!(matches!(err, AppError::BadGguf(_)));
    std::fs::remove_file(&p).ok();
}

#[test]
fn case_08_missing_architecture_metadata() {
    let bytes = Builder::new().kv_u32("foo.bar", 1).build(32);
    let p = write_tmp("no_arch", &bytes);
    let g = GgufFile::open(&p).unwrap();
    let err = ModelConfig::from_metadata(g.metadata()).unwrap_err();
    assert_eq!(err.exit_code(), 4);
    assert!(matches!(err, AppError::MissingMetadata(_)));
    std::fs::remove_file(&p).ok();
}

#[test]
fn case_09_bad_metadata_type() {
    let bytes = Builder::new()
        .kv_str("general.architecture", "minimind")
        .kv_str("minimind.block_count", "khong_phai_so")
        .build(32);
    let p = write_tmp("bad_type", &bytes);
    let g = GgufFile::open(&p).unwrap();
    let err = ModelConfig::from_metadata(g.metadata()).unwrap_err();
    assert_eq!(err.exit_code(), 4);
    assert!(matches!(err, AppError::BadMetadataType(_)));
    std::fs::remove_file(&p).ok();
}

#[test]
fn case_10_indivisible_gqa_heads() {
    let bytes = Builder::new()
        .kv_str("general.architecture", "minimind")
        .kv_u32("minimind.block_count", 1)
        .kv_u32("minimind.embedding_length", 8)
        .kv_u32("minimind.feed_forward_length", 16)
        .kv_u32("minimind.attention.head_count", 8)
        .kv_u32("minimind.attention.head_count_kv", 3)
        .kv_u32("minimind.vocab_size", 10)
        .build(32);
    let p = write_tmp("bad_gqa", &bytes);
    let g = GgufFile::open(&p).unwrap();
    let err = ModelConfig::from_metadata(g.metadata()).unwrap_err();
    assert!(matches!(err, AppError::BadGguf(_)));
    std::fs::remove_file(&p).ok();
}

#[test]
fn case_11_odd_rope_dim() {
    let bytes = Builder::new()
        .kv_str("general.architecture", "minimind")
        .kv_u32("minimind.block_count", 1)
        .kv_u32("minimind.embedding_length", 12)
        .kv_u32("minimind.feed_forward_length", 16)
        .kv_u32("minimind.attention.head_count", 2)
        .kv_u32("minimind.attention.head_count_kv", 2)
        .kv_u32("minimind.attention.key_length", 6)
        .kv_u32("minimind.rope.dimension_count", 5)
        .kv_u32("minimind.vocab_size", 10)
        .build(32);
    let p = write_tmp("odd_rope", &bytes);
    let g = GgufFile::open(&p).unwrap();
    let err = ModelConfig::from_metadata(g.metadata()).unwrap_err();
    assert!(matches!(err, AppError::BadGguf(_)));
    std::fs::remove_file(&p).ok();
}

#[test]
fn case_12_missing_required_tensor() {
    let bytes = Builder::new()
        .kv_str("general.architecture", "minimind")
        .kv_u32("minimind.block_count", 1)
        .kv_u32("minimind.embedding_length", 4)
        .kv_u32("minimind.feed_forward_length", 8)
        .kv_u32("minimind.attention.head_count", 2)
        .kv_u32("minimind.attention.head_count_kv", 1)
        .kv_u32("minimind.attention.key_length", 2)
        .kv_u32("minimind.vocab_size", 4)
        .build(32);
    let p = write_tmp("miss_tensor", &bytes);
    let g = GgufFile::open(&p).unwrap();
    let err = Model::load(&g).unwrap_err();
    assert_eq!(err.exit_code(), 5);
    assert!(matches!(err, AppError::MissingTensor(_)));
    std::fs::remove_file(&p).ok();
}

#[test]
fn case_13_untied_without_output_weight_fails() {
    let bytes = Builder::new()
        .kv_str("general.architecture", "minimind")
        .kv_u32("minimind.block_count", 1)
        .kv_u32("minimind.embedding_length", 4)
        .kv_u32("minimind.feed_forward_length", 8)
        .kv_u32("minimind.attention.head_count", 2)
        .kv_u32("minimind.attention.head_count_kv", 1)
        .kv_u32("minimind.attention.key_length", 2)
        .kv_u32("minimind.vocab_size", 4)
        .kv_bool("minimind.tie_word_embeddings", false)
        .f32_tensor("token_embd.weight", vec![4, 4], |_| 0.1)
        .f32_tensor("output_norm.weight", vec![4], |_| 1.0)
        .build(32);
    let p = write_tmp("untied", &bytes);
    let g = GgufFile::open(&p).unwrap();
    let err = Model::load(&g).unwrap_err();
    assert_eq!(err.exit_code(), 5);
    assert!(matches!(err, AppError::MissingTensor(ref n) if n == "output.weight"));
    std::fs::remove_file(&p).ok();
}

#[test]
fn case_14_shape_mismatch() {
    let bytes = Builder::new()
        .kv_str("general.architecture", "minimind")
        .kv_u32("minimind.block_count", 1)
        .kv_u32("minimind.embedding_length", 4)
        .kv_u32("minimind.feed_forward_length", 8)
        .kv_u32("minimind.attention.head_count", 2)
        .kv_u32("minimind.attention.head_count_kv", 1)
        .kv_u32("minimind.attention.key_length", 2)
        .kv_u32("minimind.vocab_size", 4)
        .kv_bool("minimind.tie_word_embeddings", true)
        .f32_tensor("token_embd.weight", vec![2, 4], |_| 0.1) // sai shape
        .build(32);
    let p = write_tmp("shape", &bytes);
    let g = GgufFile::open(&p).unwrap();
    let err = Model::load(&g).unwrap_err();
    assert_eq!(err.exit_code(), 5);
    assert!(matches!(err, AppError::ShapeMismatch { .. }));
    std::fs::remove_file(&p).ok();
}

#[test]
fn case_15_unsupported_tensor_type_q2_k() {
    let bytes = Builder::new()
        .kv_str("general.architecture", "minimind")
        .kv_u32("minimind.block_count", 1)
        .kv_u32("minimind.embedding_length", 256)
        .kv_u32("minimind.feed_forward_length", 256)
        .kv_u32("minimind.attention.head_count", 4)
        .kv_u32("minimind.attention.head_count_kv", 4)
        .kv_u32("minimind.attention.key_length", 64)
        .kv_u32("minimind.vocab_size", 4)
        .kv_bool("minimind.tie_word_embeddings", true)
        .raw_tensor("token_embd.weight", vec![4, 256], 10, vec![0u8; 4 * 84]) // Q2_K = 10
        .build(32);
    let p = write_tmp("q2_k", &bytes);
    let g = GgufFile::open(&p).unwrap();
    let err = Model::load(&g).unwrap_err();
    assert!(matches!(err, AppError::UnsupportedTensorType(10)));
    std::fs::remove_file(&p).ok();
}

#[test]
fn case_16_tokenizer_rejects_non_gpt2_model() {
    let bytes = minimal_bpe_builder()
        .kv_str("tokenizer.ggml.model", "unsupported_tok")
        .build(32);
    let p = write_tmp("tok_model", &bytes);
    let g = GgufFile::open(&p).unwrap();
    let err = Bpe::from_gguf(&g).unwrap_err();
    assert!(matches!(err, AppError::Tokenizer(_)));
    std::fs::remove_file(&p).ok();
}

#[test]
fn case_17_session_zero_or_overflow_ctx() {
    let bytes = selftest_builder().build(32);
    let p = write_tmp("sess_ctx", &bytes);
    let g = GgufFile::open(&p).unwrap();
    let model = Model::load(&g).unwrap();

    let err_zero = Session::new(&model, 0).unwrap_err();
    assert!(matches!(err_zero, AppError::InvalidInput(_)));

    let err_over = Session::new(&model, model.cfg.n_ctx + 1).unwrap_err();
    assert_eq!(err_over.exit_code(), 6);
    assert!(matches!(err_over, AppError::ContextOverflow { .. }));
    std::fs::remove_file(&p).ok();
}

#[test]
fn case_18_step_oov_token_and_context_overflow() {
    let bytes = selftest_builder().build(32);
    let p = write_tmp("step_err", &bytes);
    let g = GgufFile::open(&p).unwrap();
    let model = Model::load(&g).unwrap();
    let mut s = Session::new(&model, 2).unwrap();

    let oov = model.cfg.vocab as u32;
    assert!(matches!(s.step(oov).unwrap_err(), AppError::Tokenizer(_)));

    s.step(0).unwrap();
    s.step(1).unwrap();
    let over = s.step(2).unwrap_err();
    assert_eq!(over.exit_code(), 6);
    assert!(matches!(over, AppError::ContextOverflow { pos: 2, ctx: 2 }));
    std::fs::remove_file(&p).ok();
}

#[test]
fn case_19_kv_pos_mismatch() {
    let bytes = selftest_builder().build(32);
    let p = write_tmp("kv_pos", &bytes);
    let g = GgufFile::open(&p).unwrap();
    let model = Model::load(&g).unwrap();
    let mut kv = KvCache::new(&model.cfg, 4);
    let buf = vec![0.0f32; model.cfg.kv_width()];
    kv.append(0, 0, &buf, &buf).unwrap();
    let err = kv.append(0, 2, &buf, &buf).unwrap_err();
    assert!(matches!(
        err,
        AppError::KvPosMismatch {
            expected: 1,
            got: 2
        }
    ));
    std::fs::remove_file(&p).ok();
}

#[test]
fn case_20_empty_prefill_and_broken_utf8_stream() {
    let bytes = selftest_builder().build(32);
    let p = write_tmp("empty_prefill", &bytes);
    let g = GgufFile::open(&p).unwrap();
    let model = Model::load(&g).unwrap();
    let bpe = Bpe::from_gguf(&g).unwrap();

    let mut s = Session::new(&model, 8).unwrap();
    assert!(matches!(
        s.prefill(&[]).unwrap_err(),
        AppError::InvalidInput(_)
    ));

    // Byte 0xFF (id=255 trong selftest) là byte UTF-8 không hợp lệ → không panic.
    let mut pending = Vec::new();
    let _ = bpe.decode_one(255, &mut pending);
    let _ = bpe.flush_pending(&mut pending);
    std::fs::remove_file(&p).ok();
}

#[cfg(not(any(feature = "gpu-wgpu", feature = "gpu-vulkan")))]
#[test]
fn case_21_forced_gpu_without_feature_returns_gpu_error() {
    use acme_engine::gpu_config::GpuBackend;
    use acme_engine::{DeviceMode, SessionOptions};
    let bytes = selftest_builder().build(32);
    let p = write_tmp("forced_gpu_no_feat", &bytes);
    let g = GgufFile::open(&p).unwrap();
    let model = Model::load(&g).unwrap();
    for backend in [GpuBackend::Auto, GpuBackend::Vulkan, GpuBackend::Wgpu] {
        let err = Session::with_options(
            &model,
            8,
            SessionOptions {
                device: DeviceMode::Gpu,
                gpu_backend: backend,
                ..Default::default()
            },
        )
        .unwrap_err();
        assert_eq!(err.exit_code(), 7);
        assert!(matches!(err, AppError::Gpu(_)));
    }
    std::fs::remove_file(&p).ok();
}

#[test]
fn case_22_autodetects_tied_embeddings_and_qk_norm_when_metadata_omitted() {
    let bytes = Builder::new()
        .kv_str("general.architecture", "qwen3")
        .kv_u32("qwen3.block_count", 1)
        .kv_u32("qwen3.embedding_length", 4)
        .kv_u32("qwen3.feed_forward_length", 8)
        .kv_u32("qwen3.attention.head_count", 2)
        .kv_u32("qwen3.attention.head_count_kv", 1)
        .kv_u32("qwen3.attention.key_length", 2)
        .kv_u32("qwen3.vocab_size", 4)
        // Intentionally omit `qwen3.tie_word_embeddings` and `qwen3.attention.qk_norm`
        // (matching standard llama.cpp / Unsloth Qwen3 GGUF exports).
        .f32_tensor("token_embd.weight", vec![4, 4], |_| 0.1)
        .f32_tensor("output_norm.weight", vec![4], |_| 1.0)
        .f32_tensor("blk.0.attn_norm.weight", vec![4], |_| 1.0)
        .f32_tensor("blk.0.attn_q.weight", vec![4, 4], |_| 0.05)
        .f32_tensor("blk.0.attn_k.weight", vec![2, 4], |_| 0.05)
        .f32_tensor("blk.0.attn_v.weight", vec![2, 4], |_| 0.05)
        .f32_tensor("blk.0.attn_output.weight", vec![4, 4], |_| 0.05)
        .f32_tensor("blk.0.attn_q_norm.weight", vec![2], |_| 1.0)
        .f32_tensor("blk.0.attn_k_norm.weight", vec![2], |_| 1.0)
        .f32_tensor("blk.0.ffn_norm.weight", vec![4], |_| 1.0)
        .f32_tensor("blk.0.ffn_gate.weight", vec![8, 4], |_| 0.05)
        .f32_tensor("blk.0.ffn_up.weight", vec![8, 4], |_| 0.05)
        .f32_tensor("blk.0.ffn_down.weight", vec![4, 8], |_| 0.05)
        .build(32);
    let p = write_tmp("autodetect_tied_qknorm", &bytes);
    let g = GgufFile::open(&p).unwrap();
    let model = Model::load(&g).unwrap();
    assert!(model.cfg.tie_embeddings);
    assert!(model.cfg.has_qk_norm);
    assert!(model.w.layers[0].attn_q_norm.is_some());
    assert!(model.w.layers[0].attn_k_norm.is_some());
    std::fs::remove_file(&p).ok();
}
