//! Kiểm thử `MMEG` v1 sidecar, `Eagle3State` và `Eagle3Runner` lossless (`arXiv:2503.01840`).

use acme_engine::gguf::GgufFile;
use acme_engine::grammar::{compile_json_schema, GrammarMatcher, VocabTrie};
use acme_engine::testkit::write_selftest_gguf;
use acme_engine::tokenizer::Bpe;
use acme_engine::{
    parse_json, AppError, DeviceMode, Eagle3Config, Eagle3Runner, Eagle3Weights, Model, Sampler,
    SamplerConfig, Session, SessionOptions,
};

#[test]
fn mmeg_v1_roundtrip_and_validation() {
    let tmp = std::env::temp_dir().join(format!("mm_v91_e3_rt_{}.gguf", std::process::id()));
    write_selftest_gguf(&tmp).unwrap();
    let gf = GgufFile::open(&tmp).unwrap();
    let m = Model::load(&gf).unwrap();

    let w = Eagle3Weights::synthetic_for_test(&m.cfg, m.cfg.vocab.min(64), 32).unwrap();
    let bytes = w.to_bytes().unwrap();
    let w2 = Eagle3Weights::from_bytes(&bytes, &m.cfg, "mem.eagle3").unwrap();
    assert_eq!(w2.d_model, w.d_model);
    assert_eq!(w2.draft_vocab, w.draft_vocab);
    assert_eq!(w2.tap_layers, w.tap_layers);
    assert_eq!(w2.d2t, w.d2t);

    // Reject bad magic
    let mut bad_magic = bytes.clone();
    bad_magic[0] = b'X';
    assert!(matches!(
        Eagle3Weights::from_bytes(&bad_magic, &m.cfg, "bad"),
        Err(AppError::InvalidInput(_))
    ));

    // Reject bad version
    let mut bad_ver = bytes.clone();
    bad_ver[4] = 9;
    assert!(matches!(
        Eagle3Weights::from_bytes(&bad_ver, &m.cfg, "bad"),
        Err(AppError::InvalidInput(_))
    ));

    // Reject truncated payload
    let trunc = &bytes[..bytes.len() - 16];
    assert!(matches!(
        Eagle3Weights::from_bytes(trunc, &m.cfg, "trunc"),
        Err(AppError::InvalidInput(_))
    ));

    // Reject mismatched model config
    let mut wrong_cfg = m.cfg.clone();
    wrong_cfg.d_model += 16;
    assert!(matches!(
        Eagle3Weights::from_bytes(&bytes, &wrong_cfg, "wrong"),
        Err(AppError::InvalidInput(_))
    ));

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn eagle3_greedy_matches_standalone_100_percent() {
    let tmp = std::env::temp_dir().join(format!("mm_v91_e3_g_{}.gguf", std::process::id()));
    write_selftest_gguf(&tmp).unwrap();
    let gf = GgufFile::open(&tmp).unwrap();
    let m = Model::load(&gf).unwrap();
    let bpe = Bpe::from_gguf(&gf).unwrap();
    let w = Eagle3Weights::synthetic_for_test(&m.cfg, m.cfg.vocab.min(128), 32).unwrap();

    let prompt = [10u32, 20, 30, 40, 50];
    let max_new = 24usize;
    let stop_ids = bpe.stop_token_ids();

    let mut standalone = Session::with_options(
        &m,
        128,
        SessionOptions {
            device: DeviceMode::Cpu,
            prefill_batch: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let mut s_sampler = Sampler::new(m.cfg.vocab, SamplerConfig::greedy());
    let mut logits = standalone.prefill(&prompt).unwrap().to_vec();
    let mut expected = Vec::new();
    let mut recent = prompt.to_vec();
    for _ in 0..max_new {
        let tok = s_sampler.sample(&logits, &recent);
        expected.push(tok);
        recent.push(tok);
        if stop_ids.contains(&tok) {
            break;
        }
        logits = standalone.step(tok).unwrap().to_vec();
    }

    for adaptive in [false, true] {
        let mut target = Session::with_options(
            &m,
            128,
            SessionOptions {
                device: DeviceMode::Cpu,
                prefill_batch: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let mut sd = Sampler::new(w.draft_vocab, SamplerConfig::greedy());
        let mut st = Sampler::new(m.cfg.vocab, SamplerConfig::greedy());
        let mut runner = Eagle3Runner::new(
            Eagle3Config {
                k_draft: 4,
                adaptive,
            },
            stop_ids.clone(),
            m.cfg.vocab,
            w.draft_vocab,
        )
        .unwrap();
        let got = runner
            .generate(
                &mut target,
                &w,
                &bpe,
                &prompt,
                max_new,
                &mut sd,
                &mut st,
                None,
            )
            .unwrap();
        assert_eq!(got, expected, "eagle3 greedy adaptive={adaptive} mismatch");
        assert!(runner.stats.drafted > 0, "phải chạy ít nhất 1 bước draft");
    }

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn eagle3_stochastic_d2t_residual_is_distribution_lossless() {
    // Kiểm định thống kê: draft chỉ có tập con d2t = {0, 1}, token 2 nằm NGOÀI d2t (q[2] = 0).
    let d2t = [0usize, 1];
    let q_sub = [0.75f32, 0.25];
    let p = [0.20f32, 0.50, 0.30];
    let mut full_q = [0.0f32; 3];
    for (i, &tid) in d2t.iter().enumerate() {
        full_q[tid] = q_sub[i];
    }

    let mut sd = Sampler::new(
        2,
        SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 313,
        },
    );
    let mut st = Sampler::new(
        3,
        SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 414,
        },
    );

    let trials = 60_000usize;
    let mut counts = [0usize; 3];
    for _ in 0..trials {
        let d_idx = sd.sample_from_probs(&q_sub) as usize;
        let t = d2t[d_idx];
        let ratio = (p[t] / full_q[t].max(1e-12)).min(1.0);
        let out = if st.next_f32() < ratio {
            t
        } else {
            st.sample_residual(&p, &full_q) as usize
        };
        counts[out] += 1;
    }

    for i in 0..3 {
        let emp = counts[i] as f32 / trials as f32;
        assert!(
            (emp - p[i]).abs() < 0.01,
            "d2t residual token {i} lệch: emp={emp:.4} vs p={:.4}",
            p[i]
        );
    }
}

#[test]
fn eagle3_with_json_schema_produces_valid_json() {
    let tmp = std::env::temp_dir().join(format!("mm_v91_e3_gram_{}.gguf", std::process::id()));
    write_selftest_gguf(&tmp).unwrap();
    let gf = GgufFile::open(&tmp).unwrap();
    let m = Model::load(&gf).unwrap();
    let bpe = Bpe::from_gguf(&gf).unwrap();
    let trie = VocabTrie::from_bpe(&bpe);
    // Dùng draft_vocab nhỏ hơn target_vocab để kiểm chứng luôn đường fallback khi grammar lọc hết d2t.
    let w = Eagle3Weights::synthetic_for_test(&m.cfg, m.cfg.vocab.min(64), 32).unwrap();

    let schema = parse_json(
        r#"{"type":"object","properties":{"ok":{"type":"boolean"},"n":{"type":"integer"}},"required":["ok","n"],"additionalProperties":false}"#,
    )
    .unwrap();
    let g = compile_json_schema(&schema).unwrap();
    let mut matcher = GrammarMatcher::new(g, &trie).unwrap();

    let mut target = Session::with_options(
        &m,
        128,
        SessionOptions {
            device: DeviceMode::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let cfg = SamplerConfig {
        temperature: 0.7,
        top_k: 20,
        seed: 21,
        ..Default::default()
    };
    let mut sd = Sampler::new(w.draft_vocab, cfg.clone());
    let mut st = Sampler::new(m.cfg.vocab, cfg);
    let mut runner = Eagle3Runner::new(
        Eagle3Config {
            k_draft: 4,
            adaptive: true,
        },
        bpe.stop_token_ids(),
        m.cfg.vocab,
        w.draft_vocab,
    )
    .unwrap();

    let toks = runner
        .generate(
            &mut target,
            &w,
            &bpe,
            &[1, 2, 3],
            96,
            &mut sd,
            &mut st,
            Some((&mut matcher, &trie)),
        )
        .unwrap();

    let mut pending = Vec::new();
    let mut text = String::new();
    for tok in toks {
        if trie.eos_ids.contains(&tok) {
            break;
        }
        text.push_str(&bpe.decode_one(tok, &mut pending));
    }
    text.push_str(&bpe.flush_pending(&mut pending));
    let parsed = parse_json(&text).unwrap_or_else(|e| panic!("JSON hỏng: {text} ({e})"));
    assert!(parsed.get_bool("ok").is_some());
    assert!(parsed.get_i64("n").is_some());

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn eagle3_adaptive_auto_bypass_stays_lossless() {
    let tmp = std::env::temp_dir().join(format!("mm_v92_e3_bp_{}.gguf", std::process::id()));
    write_selftest_gguf(&tmp).unwrap();
    let gf = GgufFile::open(&tmp).unwrap();
    let m = Model::load(&gf).unwrap();
    let bpe = Bpe::from_gguf(&gf).unwrap();
    let w = Eagle3Weights::synthetic_for_test(&m.cfg, m.cfg.vocab.min(64), 32).unwrap();

    let prompt = [10u32, 20, 30, 40, 50];
    let max_new = 48usize;
    let stop_ids = bpe.stop_token_ids();

    let mut standalone = Session::with_options(
        &m,
        128,
        SessionOptions {
            device: DeviceMode::Cpu,
            prefill_batch: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let mut s_sampler = Sampler::new(m.cfg.vocab, SamplerConfig::greedy());
    let mut logits = standalone.prefill(&prompt).unwrap().to_vec();
    let mut expected = Vec::new();
    let mut recent = prompt.to_vec();
    for _ in 0..max_new {
        let tok = s_sampler.sample(&logits, &recent);
        expected.push(tok);
        recent.push(tok);
        if stop_ids.contains(&tok) {
            break;
        }
        logits = standalone.step(tok).unwrap().to_vec();
    }

    let mut target = Session::with_options(
        &m,
        128,
        SessionOptions {
            device: DeviceMode::Cpu,
            prefill_batch: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let mut sd = Sampler::new(w.draft_vocab, SamplerConfig::greedy());
    let mut st = Sampler::new(m.cfg.vocab, SamplerConfig::greedy());
    let mut runner = Eagle3Runner::new(
        Eagle3Config {
            k_draft: 4,
            adaptive: true,
        },
        stop_ids,
        m.cfg.vocab,
        w.draft_vocab,
    )
    .unwrap();
    let got = runner
        .generate(
            &mut target,
            &w,
            &bpe,
            &prompt,
            max_new,
            &mut sd,
            &mut st,
            None,
        )
        .unwrap();
    assert_eq!(got, expected, "eagle3 auto-bypass greedy mismatch");
    assert!(
        runner.bypass_tokens > 0,
        "trọng số synthetic tỷ lệ trúng thấp phải kích hoạt auto-bypass (got {})",
        runner.bypass_tokens
    );

    let _ = std::fs::remove_file(&tmp);
}
