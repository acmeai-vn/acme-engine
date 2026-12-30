//! Kiểm thử tích hợp cho các tính năng v2 (`docs/B-v2-spec.md §11.1`):
//! - Batched prefill khớp sequential `step` trên F32 và F16 (`< 1e-4`).
//! - Fallback tự động khi `in_dim % 256 != 0` (`in_dim = 640`, `ffn = 2048`) chạy end-to-end.
//! - Phiên `chat --kv-mode shift` > 50 lượt vượt `n_ctx` không crash và không tràn bộ nhớ.

use std::io::Write;
use std::process::{Command, Stdio};

use acme_engine::gguf::{GgmlType, GgufFile};
use acme_engine::kv_cache::{KvMode, KvType};
use acme_engine::testkit::{write_selftest_gguf, Builder};
use acme_engine::{quantize_gguf, Model, QuantType, QuantizeOptions, Session, SessionOptions};

fn build_synthetic_model(d: usize, i: usize, use_f16: bool) -> Vec<u8> {
    let h = 8usize;
    let kvh = 4usize;
    let hd = d / h;
    let kvw = kvh * hd;
    let v = 32usize;
    let val = |k: usize| ((k as f32) * 0.019).sin() * 0.25;
    let ones = |_: usize| 1.0f32;

    let mut b = Builder::new()
        .kv_str("general.architecture", "llama")
        .kv_u32("llama.block_count", 2)
        .kv_u32("llama.embedding_length", d as u32)
        .kv_u32("llama.feed_forward_length", i as u32)
        .kv_u32("llama.attention.head_count", h as u32)
        .kv_u32("llama.attention.head_count_kv", kvh as u32)
        .kv_u32("llama.attention.key_length", hd as u32)
        .kv_u32("llama.attention.value_length", hd as u32)
        .kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5)
        .kv_f32("llama.rope.freq_base", 10_000.0)
        .kv_u32("llama.rope.dimension_count", hd as u32)
        .kv_u32("llama.context_length", 256)
        .kv_u32("llama.vocab_size", v as u32)
        .kv_bool("llama.tie_word_embeddings", true);

    if use_f16 {
        b = b.f16_tensor("token_embd.weight", vec![v, d], val);
    } else {
        b = b.f32_tensor("token_embd.weight", vec![v, d], val);
    }
    b = b.f32_tensor("output_norm.weight", vec![d], ones);

    for layer in 0..2 {
        let p = |s: &str| format!("blk.{layer}.{s}");
        b = b.f32_tensor(&p("attn_norm.weight"), vec![d], ones);
        for (tname, dims) in [
            ("attn_q.weight", vec![d, d]),
            ("attn_k.weight", vec![kvw, d]),
            ("attn_v.weight", vec![kvw, d]),
            ("attn_output.weight", vec![d, d]),
            ("ffn_gate.weight", vec![i, d]),
            ("ffn_up.weight", vec![i, d]),
            ("ffn_down.weight", vec![d, i]),
        ] {
            if use_f16 {
                b = b.f16_tensor(&p(tname), dims, val);
            } else {
                b = b.f32_tensor(&p(tname), dims, val);
            }
        }
        b = b.f32_tensor(&p("ffn_norm.weight"), vec![d], ones);
    }
    b.build(32)
}

#[test]
fn batched_prefill_matches_step_for_f32_and_f16() {
    let pid = std::process::id();
    for (label, use_f16) in [("f32", false), ("f16", true)] {
        let path = std::env::temp_dir().join(format!("mmq_v2_bp_{label}_{pid}.gguf"));
        std::fs::write(&path, build_synthetic_model(64, 128, use_f16)).unwrap();

        let g = GgufFile::open(&path).unwrap();
        let model = Model::load(&g).unwrap();
        let tokens: Vec<u32> = (0..45)
            .map(|k| ((k * 5 + 1) % model.cfg.vocab) as u32)
            .collect();

        let mut s_step = Session::with_options(
            &model,
            64,
            SessionOptions {
                prefill_batch: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let mut want = Vec::new();
        for &t in &tokens {
            want = s_step.step(t).unwrap().to_vec();
        }

        let mut s_batch = Session::with_options(
            &model,
            64,
            SessionOptions {
                threads: Some(4),
                prefill_batch: 32,
                ..Default::default()
            },
        )
        .unwrap();
        let got = s_batch.prefill(&tokens).unwrap().to_vec();
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!((a - b).abs() < 1e-4, "{label} vocab={i}: {a} vs {b}");
        }

        drop(s_step);
        drop(s_batch);
        drop(model);
        drop(g);
        std::fs::remove_file(&path).ok();
    }
}

#[test]
fn non_256_fallback_end_to_end_forward_works() {
    let pid = std::process::id();
    let src = std::env::temp_dir().join(format!("mmq_v2_78like_src_{pid}.gguf"));
    std::fs::write(&src, build_synthetic_model(640, 2048, true)).unwrap();

    for (qt, name) in [(QuantType::Q4_K_M, "q4km"), (QuantType::Q6_K, "q6k")] {
        let dst = std::env::temp_dir().join(format!("mmq_v2_78like_{name}_{pid}.gguf"));
        let stats = quantize_gguf(&QuantizeOptions {
            in_path: src.clone(),
            out_path: dst.clone(),
            target: qt,
            embed_type: None,
            plan_path: None,
            verify: true,
        })
        .unwrap();
        assert!(stats.fallback_tensors > 0, "{name} phải ghi nhận fallback");

        let g = GgufFile::open(&dst).unwrap();
        assert_eq!(
            g.tensor("blk.0.ffn_down.weight").unwrap().ty,
            GgmlType::Q6_K
        );
        assert_ne!(
            g.tensor("blk.0.attn_q.weight").unwrap().ty,
            GgmlType::Q4_K,
            "in_dim=640 phải fallback khỏi Q4_K"
        );

        let model = Model::load(&g).unwrap();
        let mut s = Session::with_options(
            &model,
            64,
            SessionOptions {
                threads: Some(4),
                kv_type: KvType::Q8,
                kv_mode: KvMode::Shift { sink_tokens: 4 },
                prefill_batch: 16,
                ..Default::default()
            },
        )
        .unwrap();
        let prompt: Vec<u32> = (0..18).map(|k| (k % model.cfg.vocab) as u32).collect();
        let l_prefill = s.prefill(&prompt).unwrap().to_vec();
        assert!(l_prefill.iter().all(|v| v.is_finite()));
        let l_step = s.step(1).unwrap();
        assert!(l_step.iter().all(|v| v.is_finite()));

        drop(s);
        drop(model);
        drop(g);
        std::fs::remove_file(&dst).ok();
    }

    std::fs::remove_file(&src).ok();
}

#[test]
fn chat_kv_shift_survives_over_50_turns_past_ctx() {
    let pid = std::process::id();
    let model_path = std::env::temp_dir().join(format!("mmq_v2_shift_chat_{pid}.gguf"));
    write_selftest_gguf(&model_path).unwrap();

    // 1. Kiểm thử qua API Session (> 55 lượt, tổng token >> ctx = 64)
    {
        let g = GgufFile::open(&model_path).unwrap();
        let model = Model::load(&g).unwrap();
        let mut s = Session::with_options(
            &model,
            64,
            SessionOptions {
                threads: Some(2),
                kv_type: KvType::Q8,
                kv_mode: KvMode::Shift { sink_tokens: 4 },
                ..Default::default()
            },
        )
        .unwrap();

        for turn in 0..55usize {
            let turn_tokens = [10u32 + (turn % 5) as u32, 15, 20, 25, 30];
            let logits = s.prefill(&turn_tokens).unwrap();
            assert!(
                logits.iter().all(|v| v.is_finite()),
                "turn={turn} prefill NaN"
            );
            for step_i in 0..3 {
                let l = s.step(((turn + step_i) % 20 + 1) as u32).unwrap();
                assert!(l.iter().all(|v| v.is_finite()), "turn={turn} step NaN");
            }
        }
        assert!(s.shift_count() > 5, "shifts={}", s.shift_count());
        assert!(s.total_tokens_processed() >= 55 * 8);
    }

    // 2. Kiểm thử trực tiếp binary CLI `engine chat --kv-mode shift --ctx-size 64` qua pipe stdin
    let exe = env!("CARGO_BIN_EXE_acme-engine");
    let mut child = Command::new(exe)
        .args([
            "chat",
            "--model",
            &model_path.display().to_string(),
            "--kv-mode",
            "shift",
            "--kv-type",
            "q8",
            "--sink-tokens",
            "4",
            "--ctx-size",
            "64",
            "--max-new-tokens",
            "4",
            "--no-stream",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn engine chat");

    {
        let stdin = child.stdin.as_mut().expect("stdin");
        for t in 0..52 {
            writeln!(stdin, "turn {t}").unwrap();
        }
        writeln!(stdin, "/exit").unwrap();
    }

    let out = child.wait_with_output().expect("wait engine chat");
    std::fs::remove_file(&model_path).ok();
    assert!(
        out.status.success(),
        "chat thất bại: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
}
