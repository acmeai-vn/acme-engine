//! Test tích hợp: dựng file GGUF tổng hợp rồi đọc lại bằng engine.
//!
//! Không cần model thật — mục tiêu là khoá chặt định dạng đọc/ghi để converter
//! và engine không lệch nhau.

use acme_engine::gguf::{GgmlType, GgufFile};
use acme_engine::model::ModelConfig;
use acme_engine::testkit::Builder;
use acme_engine::tokenizer::Bpe;

fn tmp_path(name: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("mmq_test_{}_{}.gguf", name, std::process::id()));
    p
}

fn write_tmp(name: &str, bytes: &[u8]) -> std::path::PathBuf {
    let p = tmp_path(name);
    std::fs::write(&p, bytes).expect("ghi file tạm");
    p
}

fn mini_model_builder() -> Builder {
    let emb = [
        0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15.,
    ];
    let q = [0.5f32; 16];
    let k = [0.25f32; 8];
    let v = [0.125f32; 8];
    let o = [1.0f32; 16];

    Builder::new()
        .kv_str("general.architecture", "minimind")
        .kv_u32("minimind.block_count", 1)
        .kv_u32("minimind.embedding_length", 4)
        .kv_u32("minimind.feed_forward_length", 8)
        .kv_u32("minimind.attention.head_count", 2)
        .kv_u32("minimind.attention.head_count_kv", 1)
        .kv_u32("minimind.attention.key_length", 2)
        .kv_u32("minimind.vocab_size", 4)
        .kv_f32("minimind.rope.freq_base", 1e6)
        .kv_bool("minimind.attention.qk_norm", true)
        .kv_bool("minimind.tie_word_embeddings", true)
        .f32_tensor("token_embd.weight", vec![4, 4], move |i| emb[i])
        .f32_tensor("output_norm.weight", vec![4], |_| 1.0)
        .f16_tensor("blk.0.attn_q.weight", vec![4, 4], move |i| q[i])
        .f16_tensor("blk.0.attn_k.weight", vec![2, 4], move |i| k[i])
        .f16_tensor("blk.0.attn_v.weight", vec![2, 4], move |i| v[i])
        .f16_tensor("blk.0.attn_output.weight", vec![4, 4], move |i| o[i])
        .f32_tensor("blk.0.attn_q_norm.weight", vec![2], |_| 1.0)
        .f32_tensor("blk.0.attn_k_norm.weight", vec![2], |_| 1.0)
}

#[test]
fn parses_header_and_metadata() {
    let bytes = mini_model_builder().build(32);
    let path = write_tmp("header", &bytes);
    let g = GgufFile::open(&path).unwrap();

    assert_eq!(g.version(), 3);
    assert_eq!(
        g.metadata().require_usize("minimind.block_count").unwrap(),
        1
    );
    assert_eq!(
        g.metadata().require_str("general.architecture").unwrap(),
        "minimind"
    );
    assert!(g
        .metadata()
        .require_bool("minimind.attention.qk_norm")
        .unwrap());
    assert_eq!(g.tensors().len(), 8);
    assert_eq!(g.unsupported_tensor_count(), 0);
    assert_eq!(g.total_elements(), 16 + 4 + 16 + 8 + 8 + 16 + 2 + 2);

    std::fs::remove_file(&path).ok();
}

#[test]
fn dims_are_reversed_to_pytorch_order() {
    let bytes = mini_model_builder().build(32);
    let path = write_tmp("dims", &bytes);
    let g = GgufFile::open(&path).unwrap();

    let q = g.tensor_info("blk.0.attn_q.weight").unwrap();
    assert_eq!(q.dims, vec![4, 4]);
    let k = g.tensor_info("blk.0.attn_k.weight").unwrap();
    assert_eq!(k.dims, vec![2, 4], "k phải là [kv_width, d]");
    let emb = g.tensor_info("token_embd.weight").unwrap();
    assert_eq!(emb.dims, vec![4, 4]);
    assert_eq!(emb.ty, GgmlType::F32);

    std::fs::remove_file(&path).ok();
}

#[test]
fn reads_tensor_values_without_copy() {
    let bytes = mini_model_builder().build(32);
    let path = write_tmp("values", &bytes);
    let g = GgufFile::open(&path).unwrap();

    let emb = g.tensor("token_embd.weight").unwrap();
    assert_eq!(emb.shape(), &[4, 4]);
    assert_eq!(emb.row_f32(0).unwrap(), vec![0., 1., 2., 3.]);
    assert_eq!(emb.row_f32(3).unwrap(), vec![12., 13., 14., 15.]);

    let q = g.tensor("blk.0.attn_q.weight").unwrap();
    assert_eq!(q.ty, GgmlType::F16);
    assert_eq!(q.row_f32(0).unwrap(), vec![0.5; 4]);

    std::fs::remove_file(&path).ok();
}

#[test]
fn builds_model_config_from_metadata() {
    let bytes = mini_model_builder().build(32);
    let path = write_tmp("config", &bytes);
    let g = GgufFile::open(&path).unwrap();

    let cfg = ModelConfig::from_metadata(g.metadata()).unwrap();
    assert_eq!(cfg.n_layers, 1);
    assert_eq!(cfg.d_model, 4);
    assert_eq!(cfg.n_heads, 2);
    assert_eq!(cfg.n_kv_heads, 1);
    assert_eq!(cfg.head_dim, 2);
    assert_eq!(cfg.group_size(), 2);
    assert_eq!(cfg.rope_theta, 1e6);
    assert!(cfg.has_qk_norm);

    std::fs::remove_file(&path).ok();
}

#[test]
fn honours_custom_alignment() {
    let bytes = mini_model_builder().build(64);
    let path = write_tmp("align", &bytes);
    let g = GgufFile::open(&path).unwrap();
    assert_eq!(g.alignment(), 64);
    assert_eq!(g.data_start() % 64, 0);
    assert_eq!(
        g.tensor("token_embd.weight").unwrap().row_f32(1).unwrap(),
        vec![4., 5., 6., 7.]
    );
    std::fs::remove_file(&path).ok();
}

#[test]
fn rejects_bad_magic() {
    let path = write_tmp("magic", b"GGUX\x03\x00\x00\x00");
    let err = GgufFile::open(&path).unwrap_err();
    assert!(err.to_string().contains("magic"), "{err}");
    std::fs::remove_file(&path).ok();
}

#[test]
fn rejects_unsupported_version() {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    let path = write_tmp("version", &bytes);
    let err = GgufFile::open(&path).unwrap_err();
    assert!(err.to_string().contains("không hỗ trợ"), "{err}");
    std::fs::remove_file(&path).ok();
}

#[test]
fn rejects_truncated_file() {
    let bytes = mini_model_builder().build(32);
    let cut = &bytes[..bytes.len() / 2];
    let path = write_tmp("truncated", cut);
    let err = GgufFile::open(&path).unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("vượt") || msg.contains("dài"), "{msg}");
    std::fs::remove_file(&path).ok();
}

#[test]
fn missing_tensor_is_reported_by_name() {
    let bytes = mini_model_builder().build(32);
    let path = write_tmp("missing", &bytes);
    let g = GgufFile::open(&path).unwrap();
    assert!(!g.has_tensor("blk.9.attn_q.weight"));
    let err = g.tensor("blk.9.attn_q.weight").unwrap_err();
    assert!(err.to_string().contains("blk.9.attn_q.weight"), "{err}");
    std::fs::remove_file(&path).ok();
}

#[test]
fn tokenizer_roundtrip_from_gguf() {
    use acme_engine::tokenizer::bytes::byte_to_char;

    let mut tokens: Vec<String> = (0..256u32)
        .map(|b| byte_to_char(b as u8).to_string())
        .collect();
    tokens.push("ch".into()); // id 256
    tokens.push("<|im_end|>".into()); // id 257

    let mut types: Vec<i32> = vec![1; 256];
    types.push(1);
    types.push(3);

    let bytes = Builder::new()
        .kv_str("general.architecture", "minimind")
        .kv_str("tokenizer.ggml.model", "gpt2")
        .kv_strs("tokenizer.ggml.tokens", tokens)
        .kv_strs("tokenizer.ggml.merges", vec!["c h".into()])
        .kv_i32s("tokenizer.ggml.token_type", types)
        .kv_u32("tokenizer.ggml.bos_token_id", 0)
        .kv_u32("tokenizer.ggml.eos_token_id", 257)
        .build(32);
    let path = write_tmp("tokenizer", &bytes);
    let g = GgufFile::open(&path).unwrap();

    let bpe = Bpe::from_gguf(&g).unwrap();
    assert_eq!(bpe.vocab_len(), 258);
    assert_eq!(bpe.eos, 257);

    let text = "chào bạn<|im_end|>hẹn gặp lại";
    let ids = bpe.encode(text);
    assert!(ids.contains(&257), "phải có token đặc biệt: {ids:?}");
    assert_eq!(bpe.decode(&ids), text);

    std::fs::remove_file(&path).ok();
}

#[test]
fn gguf_loads_sentencepiece_llama_and_unigram_models() {
    use acme_engine::grammar::VocabTrie;
    use acme_engine::tokenizer::spm::{
        TOKEN_TYPE_BYTE, TOKEN_TYPE_CONTROL, TOKEN_TYPE_NORMAL, TOKEN_TYPE_UNKNOWN,
    };

    for (model_name, expected_kind) in [("llama", "llama"), ("t5", "unigram")] {
        let mut tokens = vec!["<unk>".to_string(), "<s>".to_string(), "</s>".to_string()];
        let mut scores = vec![0.0f32, 0.0, 0.0];
        let mut types = vec![TOKEN_TYPE_UNKNOWN, TOKEN_TYPE_CONTROL, TOKEN_TYPE_CONTROL];
        for b in 0u8..=255 {
            tokens.push(format!("<0x{b:02X}>"));
            scores.push(-100.0);
            types.push(TOKEN_TYPE_BYTE);
        }
        for (tok, sc) in [
            ("▁", -5.0f32),
            ("▁xin", -0.2),
            ("▁chào", -0.2),
            ("▁a", -0.5),
            ("bc", -0.5),
            ("▁ab", -2.0),
            ("c", -2.0),
            ("<end_of_turn>", 0.0),
        ] {
            tokens.push(tok.to_string());
            scores.push(sc);
            types.push(if tok == "<end_of_turn>" {
                TOKEN_TYPE_CONTROL
            } else {
                TOKEN_TYPE_NORMAL
            });
        }

        let bytes = Builder::new()
            .kv_str("general.architecture", "llama")
            .kv_str("tokenizer.ggml.model", model_name)
            .kv_strs("tokenizer.ggml.tokens", tokens)
            .kv_f32s("tokenizer.ggml.scores", scores)
            .kv_i32s("tokenizer.ggml.token_type", types)
            .kv_u32("tokenizer.ggml.bos_token_id", 1)
            .kv_u32("tokenizer.ggml.eos_token_id", 2)
            .kv_u32("tokenizer.ggml.unknown_token_id", 0)
            .kv_bool("tokenizer.ggml.add_space_prefix", true)
            .build(32);

        let path = write_tmp(&format!("spm_{model_name}"), &bytes);
        let g = GgufFile::open(&path).unwrap();
        let bpe = Bpe::from_gguf(&g).unwrap();
        assert_eq!(bpe.model_kind(), expected_kind);
        assert!(bpe.is_stop(bpe.token_id("<end_of_turn>").unwrap()));

        let text = "xin chào Việt Nam!";
        let ids = bpe.encode(text);
        assert_eq!(bpe.decode(&ids), text, "roundtrip failed for {model_name}");

        let trie = VocabTrie::from_bpe(&bpe);
        assert!(
            trie.token_bytes(0).is_empty(),
            "<unk> must be excluded from VocabTrie"
        );
        assert!(!trie.token_bytes(bpe.token_id("▁xin").unwrap()).is_empty());

        std::fs::remove_file(&path).ok();
    }
}

#[test]
fn gguf_detects_chat_templates_accurately() {
    use acme_engine::tokenizer::spm::{
        TOKEN_TYPE_BYTE, TOKEN_TYPE_CONTROL, TOKEN_TYPE_NORMAL, TOKEN_TYPE_UNKNOWN,
    };
    use acme_engine::tokenizer::Template;

    let make_spm_tokens = |extra: &[&str]| {
        let mut tokens = vec!["<unk>".to_string(), "<s>".to_string(), "</s>".to_string()];
        let mut scores = vec![0.0f32, 0.0, 0.0];
        let mut types = vec![TOKEN_TYPE_UNKNOWN, TOKEN_TYPE_CONTROL, TOKEN_TYPE_CONTROL];
        for b in 0u8..=255 {
            tokens.push(format!("<0x{b:02X}>"));
            scores.push(-100.0);
            types.push(TOKEN_TYPE_BYTE);
        }
        for tok in extra {
            tokens.push((*tok).to_string());
            scores.push(0.0);
            types.push(TOKEN_TYPE_NORMAL);
        }
        (tokens, scores, types)
    };

    // 1. Mistral via [INST] chat_template
    let (toks, scores, types) = make_spm_tokens(&["▁hi"]);
    let b1 = Builder::new()
        .kv_str("general.architecture", "llama")
        .kv_str("general.name", "Mistral-7B-Instruct-v0.3")
        .kv_str("tokenizer.ggml.model", "llama")
        .kv_str(
            "tokenizer.chat_template",
            "{{ bos_token }}[INST] {{ content }} [/INST]",
        )
        .kv_strs("tokenizer.ggml.tokens", toks)
        .kv_f32s("tokenizer.ggml.scores", scores)
        .kv_i32s("tokenizer.ggml.token_type", types)
        .kv_u32("tokenizer.ggml.bos_token_id", 1)
        .kv_u32("tokenizer.ggml.eos_token_id", 2)
        .build(32);
    let p1 = write_tmp("tpl_mistral", &b1);
    let g1 = GgufFile::open(&p1).unwrap();
    assert_eq!(Template::detect_from_gguf(&g1), Template::Mistral);
    assert_eq!(
        Bpe::from_gguf(&g1).unwrap().detected_template(),
        Template::Mistral
    );
    std::fs::remove_file(&p1).ok();

    // 2. Llama-2 via <<SYS>> chat_template
    let (toks, scores, types) = make_spm_tokens(&["▁hi"]);
    let b2 = Builder::new()
        .kv_str("general.architecture", "llama")
        .kv_str("tokenizer.ggml.model", "llama")
        .kv_str(
            "tokenizer.chat_template",
            "[INST] <<SYS>>\n{{ sys }}\n<</SYS>>\n\n{{ msg }} [/INST]",
        )
        .kv_strs("tokenizer.ggml.tokens", toks)
        .kv_f32s("tokenizer.ggml.scores", scores)
        .kv_i32s("tokenizer.ggml.token_type", types)
        .kv_u32("tokenizer.ggml.bos_token_id", 1)
        .kv_u32("tokenizer.ggml.eos_token_id", 2)
        .build(32);
    let p2 = write_tmp("tpl_llama2", &b2);
    let g2 = GgufFile::open(&p2).unwrap();
    assert_eq!(Template::detect_from_gguf(&g2), Template::Llama2);
    assert_eq!(
        Bpe::from_gguf(&g2).unwrap().detected_template(),
        Template::Llama2
    );
    std::fs::remove_file(&p2).ok();

    // 3. Gemma via architecture + <start_of_turn>
    let (toks, scores, types) = make_spm_tokens(&["<start_of_turn>", "<end_of_turn>"]);
    let b3 = Builder::new()
        .kv_str("general.architecture", "gemma2")
        .kv_str("tokenizer.ggml.model", "llama")
        .kv_strs("tokenizer.ggml.tokens", toks)
        .kv_f32s("tokenizer.ggml.scores", scores)
        .kv_i32s("tokenizer.ggml.token_type", types)
        .kv_u32("tokenizer.ggml.bos_token_id", 1)
        .kv_u32("tokenizer.ggml.eos_token_id", 2)
        .build(32);
    let p3 = write_tmp("tpl_gemma", &b3);
    let g3 = GgufFile::open(&p3).unwrap();
    assert_eq!(Template::detect_from_gguf(&g3), Template::Gemma);
    assert_eq!(
        Bpe::from_gguf(&g3).unwrap().detected_template(),
        Template::Gemma
    );
    std::fs::remove_file(&p3).ok();

    // 4. ChatML explicit
    let (toks, scores, types) = make_spm_tokens(&["<|im_start|>", "<|im_end|>"]);
    let b4 = Builder::new()
        .kv_str("general.architecture", "qwen3")
        .kv_str("tokenizer.chat_template", "chatml")
        .kv_str("tokenizer.ggml.model", "llama")
        .kv_strs("tokenizer.ggml.tokens", toks)
        .kv_f32s("tokenizer.ggml.scores", scores)
        .kv_i32s("tokenizer.ggml.token_type", types)
        .kv_u32("tokenizer.ggml.bos_token_id", 1)
        .kv_u32("tokenizer.ggml.eos_token_id", 2)
        .build(32);
    let p4 = write_tmp("tpl_chatml", &b4);
    let g4 = GgufFile::open(&p4).unwrap();
    assert_eq!(Template::detect_from_gguf(&g4), Template::ChatMl);
    assert_eq!(
        Bpe::from_gguf(&g4).unwrap().detected_template(),
        Template::ChatMl
    );
    std::fs::remove_file(&p4).ok();
}
