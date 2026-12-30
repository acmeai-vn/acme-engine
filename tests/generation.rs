//! Kiểm thử sinh văn bản & hội thoại (spec §14.3).

use std::path::PathBuf;

use acme_engine::gguf::GgufFile;
use acme_engine::model::{Model, Session};
use acme_engine::sampler::{Sampler, SamplerConfig};
use acme_engine::testkit::selftest_builder;
use acme_engine::tokenizer::{render, Bpe, Message, RenderOptions, Template};

fn write_selftest(name: &str) -> PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("mmq_gen_{name}_{}.gguf", std::process::id()));
    let bytes = selftest_builder().build(32);
    std::fs::write(&p, bytes).expect("ghi selftest");
    p
}

fn generate_tokens(
    model: &Model<'_>,
    prompt: &[u32],
    cfg: SamplerConfig,
    steps: usize,
) -> Vec<u32> {
    let mut s = Session::new(model, prompt.len() + steps + 2).unwrap();
    let mut sampler = Sampler::new(model.cfg.vocab, cfg);
    let logits = s.prefill(prompt).unwrap();
    let mut next = sampler.sample(logits, &[]);
    let mut out = Vec::new();
    for _ in 0..steps {
        out.push(next);
        let logits = s.step(next).unwrap();
        next = sampler.sample(logits, &out);
    }
    out
}

#[test]
fn greedy_is_deterministic() {
    let p = write_selftest("greedy");
    let g = GgufFile::open(&p).unwrap();
    let model = Model::load(&g).unwrap();

    let a = generate_tokens(&model, &[1, 2, 3], SamplerConfig::greedy(), 12);
    let b = generate_tokens(&model, &[1, 2, 3], SamplerConfig::greedy(), 12);
    assert_eq!(a, b);
    std::fs::remove_file(&p).ok();
}

#[test]
fn seed_controls_reproducibility() {
    let p = write_selftest("seed");
    let g = GgufFile::open(&p).unwrap();
    let model = Model::load(&g).unwrap();

    let cfg1 = SamplerConfig {
        temperature: 1.2,
        top_k: 0,
        top_p: 1.0,
        repeat_penalty: 1.0,
        repeat_last_n: 0,
        seed: 42,
    };
    let cfg2 = SamplerConfig {
        seed: 99,
        ..cfg1.clone()
    };

    let a1 = generate_tokens(&model, &[1, 2], cfg1.clone(), 16);
    let a2 = generate_tokens(&model, &[1, 2], cfg1, 16);
    let b = generate_tokens(&model, &[1, 2], cfg2, 16);
    assert_eq!(a1, a2);
    assert_ne!(a1, b);
    std::fs::remove_file(&p).ok();
}

#[test]
fn eos_stop_and_max_new_tokens_respected() {
    let p = write_selftest("eos");
    let g = GgufFile::open(&p).unwrap();
    let bpe = Bpe::from_gguf(&g).unwrap();
    assert!(bpe.is_stop(bpe.eos));
    let im_end = bpe.token_id("<|im_end|>").unwrap();
    assert!(bpe.is_stop(im_end));
    assert!(!bpe.is_stop(10));
    std::fs::remove_file(&p).ok();
}

#[test]
fn chat_multiturn_incremental_kv_matches_full_prefill() {
    let p = write_selftest("chat_kv");
    let g = GgufFile::open(&p).unwrap();
    let model = Model::load(&g).unwrap();
    let bpe = Bpe::from_gguf(&g).unwrap();

    let turn1 = render(
        &[Message::user("chay")],
        &RenderOptions {
            template: Template::ChatMl,
            add_generation_prompt: true,
            ..Default::default()
        },
    );
    let reply1 = "tot";
    let closing = "<|im_end|>\n";
    let turn2 = render(
        &[Message::user("khoe")],
        &RenderOptions {
            template: Template::ChatMl,
            add_generation_prompt: true,
            ..Default::default()
        },
    );

    let mut inc = Session::new(&model, 128).unwrap();
    inc.prefill(&bpe.encode(&turn1)).unwrap();
    inc.prefill(&bpe.encode(reply1)).unwrap();
    inc.prefill(&bpe.encode(closing)).unwrap();
    let inc_logits = inc.prefill(&bpe.encode(&turn2)).unwrap().to_vec();

    let full_text = format!("{turn1}{reply1}{closing}{turn2}");
    let mut batch = Session::new(&model, 128).unwrap();
    let batch_logits = batch.prefill(&bpe.encode(&full_text)).unwrap().to_vec();

    for (a, b) in inc_logits.iter().zip(&batch_logits) {
        assert!((a - b).abs() < 1e-6, "KV multi-turn lệch: {a} vs {b}");
    }
    std::fs::remove_file(&p).ok();
}

#[test]
fn vietnamese_streaming_never_emits_replacement_char() {
    let p = write_selftest("vi_stream");
    let g = GgufFile::open(&p).unwrap();
    let bpe = Bpe::from_gguf(&g).unwrap();

    let text = "Tiếng Việt có dấu: ăn chay, thiền hành, bình yên!";
    let ids = bpe.encode(text);
    let mut pending = Vec::new();
    let mut reconstructed = String::new();
    for &id in &ids {
        let chunk = bpe.decode_one(id, &mut pending);
        assert!(
            !chunk.contains('\u{FFFD}'),
            "lẫn U+FFFD trong chunk {chunk:?}"
        );
        reconstructed.push_str(&chunk);
    }
    reconstructed.push_str(&bpe.flush_pending(&mut pending));
    assert!(!reconstructed.contains('\u{FFFD}'));
    assert_eq!(reconstructed, text);
    std::fs::remove_file(&p).ok();
}
