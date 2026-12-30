//! Kiểm thử `KvCache::truncate`, `Session::truncate` và Speculative Decoding lossless (`docs/B-v4-spec.md §11.1`).

use acme_engine::gguf::GgufFile;
use acme_engine::grammar::{compile_json_schema, GrammarMatcher, VocabTrie};
use acme_engine::kv_cache::KvType;
use acme_engine::testkit::write_selftest_gguf;
use acme_engine::tokenizer::Bpe;
use acme_engine::{
    check_vocab_compatibility, lookup_ngram_draft, parse_json, AppError, DeviceMode, Model,
    PromptLookupConfig, PromptLookupRunner, Sampler, SamplerConfig, Session, SessionOptions,
    SpeculativeConfig, SpeculativeRunner,
};

#[test]
fn truncate_matches_fresh_prefill_for_f32_and_q8_kv() {
    let tmp = std::env::temp_dir().join(format!("mm_v4_trunc_{}.gguf", std::process::id()));
    write_selftest_gguf(&tmp).unwrap();
    let gf = GgufFile::open(&tmp).unwrap();
    let m = Model::load(&gf).unwrap();

    for kv_type in [KvType::F32, KvType::Q8] {
        // 1) Cùng đường thực thi step -> bit-exact 100%
        let mut s_ref = Session::with_options(
            &m,
            64,
            SessionOptions {
                device: DeviceMode::Cpu,
                kv_type,
                prefill_batch: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let ref_logits = s_ref.prefill(&[10, 20, 30, 40]).unwrap().to_vec();

        let mut s_trunc = Session::with_options(
            &m,
            64,
            SessionOptions {
                device: DeviceMode::Cpu,
                kv_type,
                prefill_batch: 1,
                ..Default::default()
            },
        )
        .unwrap();
        s_trunc.prefill(&[10, 20, 30, 99, 100, 101]).unwrap();
        assert_eq!(s_trunc.pos(), 6);
        s_trunc.truncate(3).unwrap();
        assert_eq!(s_trunc.pos(), 3);
        let got_logits = s_trunc.step(40).unwrap().to_vec();
        assert_eq!(
            got_logits, ref_logits,
            "kv_type={kv_type:?} step truncate phải bit-exact"
        );

        // 2) Batched prefill -> truncate -> step khớp sequential < 1e-5
        let mut s_batched = Session::with_options(
            &m,
            64,
            SessionOptions {
                device: DeviceMode::Cpu,
                kv_type,
                ..Default::default()
            },
        )
        .unwrap();
        s_batched.prefill(&[10, 20, 30, 99, 100, 101]).unwrap();
        s_batched.truncate(3).unwrap();
        let b_logits = s_batched.step(40).unwrap().to_vec();
        let max_err = b_logits
            .iter()
            .zip(&ref_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-5,
            "kv_type={kv_type:?} batched truncate max_err={max_err}"
        );
    }
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn rejects_draft_model_with_different_vocab() {
    let tmp_a = std::env::temp_dir().join(format!("mm_v4_va_{}.gguf", std::process::id()));
    let tmp_b = std::env::temp_dir().join(format!("mm_v4_vb_{}.gguf", std::process::id()));
    write_selftest_gguf(&tmp_a).unwrap();
    write_selftest_gguf(&tmp_b).unwrap();

    let ga = GgufFile::open(&tmp_a).unwrap();
    let bpe_a = Bpe::from_gguf(&ga).unwrap();
    assert!(check_vocab_compatibility(&bpe_a, &bpe_a).is_ok());

    // Tạo Bpe nhỏ khác vocab từ Bpe::new
    let mut vocab = vec!["<unk>".into(), "<s>".into(), "</s>".into()];
    for b in 0..=255u8 {
        vocab.push(acme_engine::tokenizer::bytes::byte_to_char(b).to_string());
    }
    let bpe_diff = Bpe::new(vocab, &[], None, 1, 2).unwrap();
    let err = check_vocab_compatibility(&bpe_diff, &bpe_a).unwrap_err();
    assert!(matches!(err, AppError::Tokenizer(_)), "got {err:?}");

    let _ = std::fs::remove_file(&tmp_a);
    let _ = std::fs::remove_file(&tmp_b);
}

#[test]
fn speculative_greedy_matches_standalone_target_100_percent() {
    let tmp = std::env::temp_dir().join(format!("mm_v4_spec_g_{}.gguf", std::process::id()));
    write_selftest_gguf(&tmp).unwrap();
    let gf = GgufFile::open(&tmp).unwrap();
    let m = Model::load(&gf).unwrap();
    let bpe = Bpe::from_gguf(&gf).unwrap();

    let prompt = [10u32, 20, 30, 40, 50];
    let max_new = 24usize;

    // 1) Standalone target greedy
    let mut standalone = Session::with_options(
        &m,
        128,
        SessionOptions {
            device: DeviceMode::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let mut s_sampler = Sampler::new(m.cfg.vocab, SamplerConfig::greedy());
    let mut logits = standalone.prefill(&prompt).unwrap().to_vec();
    let mut expected = Vec::new();
    let stop_ids = bpe.stop_token_ids();
    for _ in 0..max_new {
        let tok = s_sampler.sample(&logits, &expected);
        expected.push(tok);
        if stop_ids.contains(&tok) {
            break;
        }
        logits = standalone.step(tok).unwrap().to_vec();
    }

    // 2) Speculative draft + target (greedy) — cả chế độ K cố định lẫn adaptive
    for adaptive in [false, true] {
        let mut draft = Session::with_options(
            &m,
            128,
            SessionOptions {
                device: DeviceMode::Cpu,
                ..Default::default()
            },
        )
        .unwrap();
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
        let mut sd = Sampler::new(m.cfg.vocab, SamplerConfig::greedy());
        let mut st = Sampler::new(m.cfg.vocab, SamplerConfig::greedy());
        let mut runner = SpeculativeRunner::new(
            SpeculativeConfig {
                k_draft: 4,
                adaptive,
            },
            stop_ids.clone(),
            m.cfg.vocab,
        )
        .unwrap();
        let got = runner
            .generate(
                &mut draft,
                &mut target,
                &bpe,
                &prompt,
                max_new,
                &mut sd,
                &mut st,
                None,
            )
            .unwrap();
        assert_eq!(got, expected, "greedy adaptive={adaptive} phải trùng 100%");
        assert!(runner.stats.acceptance_rate() > 0.99);
    }

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn speculative_residual_sampling_is_distribution_lossless() {
    // Kiểm định thống kê: q != p trên 3 token, chứng minh acceptance min(1, p/q) + residual max(0, p-q) khớp p.
    let q = [0.70f32, 0.20, 0.10];
    let p = [0.25f32, 0.50, 0.25];
    let mut s_draft = Sampler::new(
        3,
        SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 101,
        },
    );
    let mut s_verify = Sampler::new(
        3,
        SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 202,
        },
    );

    let trials = 60_000usize;
    let mut counts = [0usize; 3];
    for _ in 0..trials {
        let t = s_draft.sample_from_probs(&q) as usize;
        let ratio = (p[t] / q[t]).min(1.0);
        let out = if s_verify.next_f32() < ratio {
            t
        } else {
            s_verify.sample_residual(&p, &q) as usize
        };
        counts[out] += 1;
    }

    for i in 0..3 {
        let emp = counts[i] as f32 / trials as f32;
        assert!(
            (emp - p[i]).abs() < 0.01,
            "phân phối token {i} lệch: emp={emp:.4} vs p={:.4}",
            p[i]
        );
    }
}

#[test]
fn speculative_with_json_schema_produces_valid_json() {
    let tmp = std::env::temp_dir().join(format!("mm_v4_spec_gram_{}.gguf", std::process::id()));
    write_selftest_gguf(&tmp).unwrap();
    let gf = GgufFile::open(&tmp).unwrap();
    let m = Model::load(&gf).unwrap();
    let bpe = Bpe::from_gguf(&gf).unwrap();
    let trie = VocabTrie::from_bpe(&bpe);

    let schema = parse_json(
        r#"{"type":"object","properties":{"ok":{"type":"boolean"},"n":{"type":"integer"}},"required":["ok","n"],"additionalProperties":false}"#,
    )
    .unwrap();
    let g = compile_json_schema(&schema).unwrap();
    let mut matcher = GrammarMatcher::new(g, &trie).unwrap();

    let mut draft = Session::with_options(
        &m,
        128,
        SessionOptions {
            device: DeviceMode::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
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
        seed: 7,
        ..Default::default()
    };
    let mut sd = Sampler::new(m.cfg.vocab, cfg.clone());
    let mut st = Sampler::new(m.cfg.vocab, cfg);
    let mut runner = SpeculativeRunner::new(
        SpeculativeConfig {
            k_draft: 4,
            adaptive: false,
        },
        bpe.stop_token_ids(),
        m.cfg.vocab,
    )
    .unwrap();

    let toks = runner
        .generate(
            &mut draft,
            &mut target,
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
fn prompt_lookup_finds_most_recent_longest_ngram() {
    let history = [1u32, 2, 3, 10, 11, 12, 2, 3, 20, 21, 22, 1, 2, 3];
    let mut out = Vec::new();
    // 3-gram [1,2,3] matches at index 0 -> continuation [10, 11, 12, 2]
    let n = lookup_ngram_draft(&history, 2, 4, 4, &mut out);
    assert_eq!(n, 4);
    assert_eq!(out, vec![10, 11, 12, 2]);

    // 2-gram only: [2,3] matches most recently at index 6 -> [20, 21, 22]
    let n2 = lookup_ngram_draft(&history, 2, 2, 3, &mut out);
    assert_eq!(n2, 3);
    assert_eq!(out, vec![20, 21, 22]);

    // No match
    let n0 = lookup_ngram_draft(&[1, 2, 3, 4, 5], 2, 3, 4, &mut out);
    assert_eq!(n0, 0);
    assert!(out.is_empty());

    // Self-overlap repetition: needle=[6,5,6] matches at index 1 -> continuation [5, 6] (len 2)
    let rep = [5u32, 6, 5, 6, 5, 6];
    let nr = lookup_ngram_draft(&rep, 2, 3, 3, &mut out);
    assert_eq!(nr, 2);
    assert_eq!(out, vec![5, 6]);
}

#[test]
fn prompt_lookup_greedy_matches_standalone_100_percent() {
    let tmp = std::env::temp_dir().join(format!("mm_v90_pld_g_{}.gguf", std::process::id()));
    write_selftest_gguf(&tmp).unwrap();
    let gf = GgufFile::open(&tmp).unwrap();
    let m = Model::load(&gf).unwrap();
    let bpe = Bpe::from_gguf(&gf).unwrap();

    // First run standalone greedy to capture natural sequence, then craft a prompt containing repeated 3-grams from it.
    let base_prompt = [10u32, 20, 30, 40, 50];
    let max_new = 24usize;
    let stop_ids = bpe.stop_token_ids();

    let mut standalone0 = Session::with_options(
        &m,
        128,
        SessionOptions {
            device: DeviceMode::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let mut s0 = Sampler::new(m.cfg.vocab, SamplerConfig::greedy());
    let mut logits0 = standalone0.prefill(&base_prompt).unwrap().to_vec();
    let mut seed_gen = Vec::new();
    for _ in 0..16 {
        let tok = s0.sample(&logits0, &seed_gen);
        seed_gen.push(tok);
        if stop_ids.contains(&tok) {
            break;
        }
        logits0 = standalone0.step(tok).unwrap().to_vec();
    }

    // Build prompt that contains `seed_gen` earlier and ends with its first 3 tokens to guarantee hits.
    let mut prompt = vec![10u32, 20, 30];
    prompt.extend_from_slice(&seed_gen);
    prompt.extend_from_slice(&base_prompt);

    let mut standalone = Session::with_options(
        &m,
        128,
        SessionOptions {
            device: DeviceMode::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let mut s_sampler = Sampler::new(m.cfg.vocab, SamplerConfig::greedy());
    let mut logits = standalone.prefill(&prompt).unwrap().to_vec();
    let mut expected = Vec::new();
    for _ in 0..max_new {
        let tok = s_sampler.sample(&logits, &expected);
        expected.push(tok);
        if stop_ids.contains(&tok) {
            break;
        }
        logits = standalone.step(tok).unwrap().to_vec();
    }

    // Make sure a prompt containing an exact repeated suffix from `prompt` triggers lookup hits.
    let mut pld_prompt = expected.clone();
    pld_prompt.extend_from_slice(&prompt);
    let mut standalone_p = Session::with_options(
        &m,
        128,
        SessionOptions {
            device: DeviceMode::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let mut sp = Sampler::new(m.cfg.vocab, SamplerConfig::greedy());
    let mut lp = standalone_p.prefill(&pld_prompt).unwrap().to_vec();
    let mut expected_p = Vec::new();
    let mut recent_p = pld_prompt.clone();
    for _ in 0..max_new {
        let tok = sp.sample(&lp, &recent_p);
        expected_p.push(tok);
        recent_p.push(tok);
        if stop_ids.contains(&tok) {
            break;
        }
        lp = standalone_p.step(tok).unwrap().to_vec();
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
        let mut st = Sampler::new(m.cfg.vocab, SamplerConfig::greedy());
        let mut runner = PromptLookupRunner::new(
            PromptLookupConfig {
                max_ngram: 3,
                min_ngram: 2,
                k_draft: 4,
                adaptive,
            },
            stop_ids.clone(),
            m.cfg.vocab,
        )
        .unwrap();
        let got = runner
            .generate(&mut target, &bpe, &pld_prompt, max_new, &mut st, None)
            .unwrap();
        assert_eq!(
            got, expected_p,
            "prompt lookup greedy adaptive={adaptive} phải trùng 100%"
        );
        assert!(
            runner.stats.lookup_hits + runner.stats.lookup_misses > 0,
            "phải chạy ít nhất 1 bước"
        );
    }

    // Force deterministic lookup hits on a repeating suffix prompt.
    let repeat_prompt = [5u32, 6, 7, 8, 9, 5, 6, 7];
    let mut st_r = Sampler::new(m.cfg.vocab, SamplerConfig::greedy());
    let mut s_ref = Session::with_options(
        &m,
        128,
        SessionOptions {
            device: DeviceMode::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let mut lr = s_ref.prefill(&repeat_prompt).unwrap().to_vec();
    let mut exp_r = Vec::new();
    let mut rec_r = repeat_prompt.to_vec();
    for _ in 0..max_new {
        let tok = st_r.sample(&lr, &rec_r);
        exp_r.push(tok);
        rec_r.push(tok);
        if stop_ids.contains(&tok) {
            break;
        }
        lr = s_ref.step(tok).unwrap().to_vec();
    }

    let mut target_r = Session::with_options(
        &m,
        128,
        SessionOptions {
            device: DeviceMode::Cpu,
            ..Default::default()
        },
    )
    .unwrap();
    let mut st_pld = Sampler::new(m.cfg.vocab, SamplerConfig::greedy());
    let mut runner_r = PromptLookupRunner::new(
        PromptLookupConfig {
            max_ngram: 3,
            min_ngram: 2,
            k_draft: 4,
            adaptive: false,
        },
        stop_ids,
        m.cfg.vocab,
    )
    .unwrap();
    let got_r = runner_r
        .generate(
            &mut target_r,
            &bpe,
            &repeat_prompt,
            max_new,
            &mut st_pld,
            None,
        )
        .unwrap();
    assert_eq!(
        got_r, exp_r,
        "repeating suffix prompt lookup greedy mismatch"
    );
    assert!(
        runner_r.stats.lookup_hits >= 1,
        "repeating suffix phải tạo ít nhất 1 lookup hit"
    );

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn prompt_lookup_stochastic_dirac_residual_is_distribution_lossless() {
    // Dirac-delta draft q(x) = 1[x == t]: accept with prob p[t], else sample from p with p[t]=0 renormalized.
    let p = [0.25f32, 0.50, 0.25];
    let draft_tok = 0usize;
    let mut rng = Sampler::new(
        3,
        SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 909,
        },
    );
    let trials = 60_000usize;
    let mut counts = [0usize; 3];
    for _ in 0..trials {
        let p_t = p[draft_tok];
        let out = if rng.next_f32() < p_t {
            draft_tok
        } else {
            let mut rem = p;
            rem[draft_tok] = 0.0;
            let inv = 1.0 / rem.iter().sum::<f32>();
            for x in &mut rem {
                *x *= inv;
            }
            rng.sample_from_probs(&rem) as usize
        };
        counts[out] += 1;
    }
    for i in 0..3 {
        let emp = counts[i] as f32 / trials as f32;
        assert!(
            (emp - p[i]).abs() < 0.01,
            "Dirac residual token {i} lệch: emp={emp:.4} vs p={:.4}",
            p[i]
        );
    }
}

#[test]
fn prompt_lookup_with_json_schema_produces_valid_json() {
    let tmp = std::env::temp_dir().join(format!("mm_v90_pld_gram_{}.gguf", std::process::id()));
    write_selftest_gguf(&tmp).unwrap();
    let gf = GgufFile::open(&tmp).unwrap();
    let m = Model::load(&gf).unwrap();
    let bpe = Bpe::from_gguf(&gf).unwrap();
    let trie = VocabTrie::from_bpe(&bpe);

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
    let mut st = Sampler::new(
        m.cfg.vocab,
        SamplerConfig {
            temperature: 0.7,
            top_k: 20,
            seed: 13,
            ..Default::default()
        },
    );
    let mut runner = PromptLookupRunner::new(
        PromptLookupConfig {
            max_ngram: 3,
            min_ngram: 2,
            k_draft: 4,
            adaptive: true,
        },
        bpe.stop_token_ids(),
        m.cfg.vocab,
    )
    .unwrap();

    let toks = runner
        .generate(
            &mut target,
            &bpe,
            &[1, 2, 3, 1, 2, 3],
            96,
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
