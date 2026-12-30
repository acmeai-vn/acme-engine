//! Kiểm thử Grammar-Constrained Sampling (JSON Schema, GBNF, VocabTrie, Triggered, 0-alloc) (`docs/B-v4-spec.md §11.1`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use acme_engine::gguf::GgufFile;
use acme_engine::grammar::{
    compile_json_schema, compile_tool_call_grammar, parse_gbnf, CompiledGrammar, Grammar,
    GrammarMatcher, ToolSchemaRef, VocabTrie,
};
use acme_engine::testkit::write_selftest_gguf;
use acme_engine::tokenizer::Bpe;
use acme_engine::{parse_json, DeviceMode, Model, Sampler, SamplerConfig, Session, SessionOptions};

struct CountingAlloc;
thread_local! {
    static IN_HOT: Cell<bool> = const { Cell::new(false) };
}
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Uỷ quyền nguyên trạng tới System allocator và chỉ tăng bộ đếm atomic trên luồng đang đo.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if IN_HOT.try_with(|c| c.get()).unwrap_or(false) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if IN_HOT.try_with(|c| c.get()).unwrap_or(false) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn json_schema_validation_matches_brute_force_trie() {
    let tmp = std::env::temp_dir().join(format!("mm_v4_gram_bf_{}.gguf", std::process::id()));
    write_selftest_gguf(&tmp).unwrap();
    let gf = GgufFile::open(&tmp).unwrap();
    let bpe = Bpe::from_gguf(&gf).unwrap();
    let trie = VocabTrie::from_bpe(&bpe);

    let schema = parse_json(
        r#"{
        "type": "object",
        "properties": {
            "dish": {"type": "string", "minLength": 1},
            "minutes": {"type": "integer", "minimum": 1},
            "tags": {"type": "array", "items": {"enum": ["chay", "nhanh"]}, "minItems": 1}
        },
        "required": ["dish", "minutes"],
        "additionalProperties": false
    }"#,
    )
    .unwrap();
    let g = compile_json_schema(&schema).unwrap();
    let mut matcher = GrammarMatcher::new(g.clone(), &trie).unwrap();

    // Kiểm tra bitset tại bước đầu khớp duyệt vét cạn 100%
    let mask = matcher.compute_mask(&trie).unwrap().unwrap().to_vec();
    for id in 0..bpe.vocab_len() as u32 {
        let mut probe = GrammarMatcher::new(g.clone(), &trie).unwrap();
        let expected_ok = if trie.eos_ids.contains(&id) {
            probe.is_accepting()
        } else if let Some(bytes) = bpe.grammar_token_bytes(id) {
            probe.advance_bytes(&bytes).is_ok()
        } else {
            false
        };
        let word = (id as usize) >> 6;
        let bit = (id as usize) & 63;
        let got_ok = ((mask[word] >> bit) & 1) != 0;
        assert_eq!(got_ok, expected_ok, "lệch mask tại token id={id}");
    }
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn selftest_generations_under_json_schema_always_parse() {
    let tmp = std::env::temp_dir().join(format!("mm_v4_gram_gen_{}.gguf", std::process::id()));
    write_selftest_gguf(&tmp).unwrap();
    let gf = GgufFile::open(&tmp).unwrap();
    let m = Model::load(&gf).unwrap();
    let bpe = Bpe::from_gguf(&gf).unwrap();
    let trie = VocabTrie::from_bpe(&bpe);

    let schema = parse_json(
        r##"{
        "$defs": {
            "Ing": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "maxLength": 6},
                    "qty": {"type": "integer", "minimum": 0}
                },
                "required": ["name"],
                "additionalProperties": false
            }
        },
        "type": "object",
        "properties": {
            "mode": {"enum": ["vegan", "simple"]},
            "version": {"const": 4},
            "item": {"$ref": "#/$defs/Ing"},
            "note": {"anyOf": [{"type": "string", "maxLength": 6}, {"type": "null"}]}
        },
        "required": ["mode", "version", "item"],
        "additionalProperties": false
    }"##,
    )
    .unwrap();

    for seed in 1..=5u64 {
        let g = compile_json_schema(&schema).unwrap();
        let mut matcher = GrammarMatcher::new(g, &trie).unwrap();
        let mut sess = Session::with_options(
            &m,
            256,
            SessionOptions {
                device: DeviceMode::Cpu,
                ..Default::default()
            },
        )
        .unwrap();
        let mut sampler = Sampler::new(
            m.cfg.vocab,
            SamplerConfig {
                temperature: 0.7,
                top_k: 20,
                seed,
                ..Default::default()
            },
        );
        let mut logits = sess.prefill(&[1, 2, 3]).unwrap().to_vec();
        let mut pending = Vec::new();
        let mut generated = Vec::new();
        let mut text = String::new();

        for _ in 0..160 {
            let tok = {
                let mask = matcher.compute_mask(&trie).unwrap();
                sampler.sample_with_mask(&logits, &generated, mask).unwrap()
            };
            matcher.advance_token(&bpe, tok).unwrap();
            if trie.eos_ids.contains(&tok) {
                break;
            }
            generated.push(tok);
            text.push_str(&bpe.decode_one(tok, &mut pending));
            logits = sess.step(tok).unwrap().to_vec();
        }
        text.push_str(&bpe.flush_pending(&mut pending));
        assert!(
            matcher.is_accepting(),
            "seed={seed} chưa hoàn tất JSON sau 160 tok: {text}"
        );
        let parsed =
            parse_json(&text).unwrap_or_else(|e| panic!("JSON hỏng (seed={seed}): {text} ({e})"));
        assert_eq!(parsed.get_i64("version"), Some(4));
        let mode = parsed.get_str("mode").unwrap();
        assert!(mode == "vegan" || mode == "simple");
    }
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn gbnf_vietnamese_and_triggered_tool_call_with_zero_alloc_mask() {
    let tmp = std::env::temp_dir().join(format!("mm_v4_gram_trig_{}.gguf", std::process::id()));
    write_selftest_gguf(&tmp).unwrap();
    let gf = GgufFile::open(&tmp).unwrap();
    let bpe = Bpe::from_gguf(&gf).unwrap();
    let trie = VocabTrie::from_bpe(&bpe);

    // 1) GBNF tiếng Việt đa byte
    let gbnf = parse_gbnf(r#"root ::= "món: " [^"\n]+ "\n""#).unwrap();
    let mut gm = GrammarMatcher::new(gbnf, &trie).unwrap();
    gm.advance_bytes("món: đậu hũ sốt cà\n".as_bytes()).unwrap();
    assert!(gm.is_accepting());

    // 2) Snapshot / restore parity
    let mut gm_snap_test = GrammarMatcher::new(
        parse_gbnf(r#"root ::= "{" "\"ok\":" ("true" | "false") "}""#).unwrap(),
        &trie,
    )
    .unwrap();
    gm_snap_test.advance_bytes(b"{\"ok\":").unwrap();
    let snap = gm_snap_test.snapshot();
    gm_snap_test.advance_bytes(b"true}").unwrap();
    assert!(gm_snap_test.is_accepting());
    gm_snap_test.restore(&snap);
    gm_snap_test.advance_bytes(b"false}").unwrap();
    assert!(gm_snap_test.is_accepting());

    // 3) Triggered <tool_call>
    let params = parse_json(
        r#"{"type":"object","properties":{"q":{"type":"string"}},"required":["q"],"additionalProperties":false}"#,
    )
    .unwrap();
    let tg = compile_tool_call_grammar(
        &[ToolSchemaRef {
            name: "search_recipe",
            parameters: &params,
        }],
        false,
    )
    .unwrap();
    let mut trig = GrammarMatcher::new_triggered(tg, b"<tool_call>".to_vec(), &trie).unwrap();
    assert!(!trig.is_active());
    trig.advance_bytes(b"De toi tra cuu nhe ").unwrap();
    assert!(!trig.is_active());
    trig.advance_bytes(b"<tool_call>").unwrap();
    assert!(trig.is_active());
    trig.advance_bytes(br#"{"name":"search_recipe","arguments":{"q":"canh chua"}}"#)
        .unwrap();
    assert!(trig.advance_bytes(b"bad}").is_err());
    trig.advance_bytes(b"</tool_call>").unwrap();
    assert!(trig.is_finished());

    // 4) Zero heap alloc trong compute_mask / sample_with_mask sau khởi tạo
    let simple_schema = parse_json(
        r#"{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"integer"}},"required":["a","b"],"additionalProperties":false}"#,
    )
    .unwrap();
    let sg = compile_json_schema(&simple_schema).unwrap();
    let mut z_matcher = GrammarMatcher::new(sg, &trie).unwrap();
    z_matcher.advance_bytes(br#"{"a":"xin chao"#).unwrap();
    let logits = vec![0.1f32; bpe.vocab_len()];
    let mut sampler = Sampler::new(bpe.vocab_len(), SamplerConfig::greedy());

    // Warm-up 1 lần rồi đo 0 alloc trên riêng luồng hiện tại (cả compute_mask, sample_with_mask, advance_token)
    let _ = z_matcher.compute_mask(&trie).unwrap();
    let _ = IN_HOT.with(|c| c.get());
    let tok_q = bpe.encode("\"")[0];
    let tok_comma = bpe.encode(",")[0];

    ALLOC_COUNT.store(0, Ordering::SeqCst);
    IN_HOT.with(|c| c.set(true));
    for i in 0..8 {
        let mask = z_matcher.compute_mask(&trie).unwrap();
        let _tok = sampler.sample_with_mask(&logits, &[], mask).unwrap();
        if i == 0 {
            let _ = z_matcher.advance_token(&bpe, tok_q);
            let _ = z_matcher.advance_token(&bpe, tok_comma);
        }
    }
    IN_HOT.with(|c| c.set(false));
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    assert_eq!(
        allocs, 0,
        "mask/sample hot loop không được cấp phát heap, nhận {allocs}"
    );

    let _ = std::fs::remove_file(&tmp);
}

fn assert_mask_matches_brute_force(
    label: &str,
    g: &Grammar,
    bpe: &Bpe,
    trie: &VocabTrie,
    steps: &[&[u8]],
    triggered: Option<&[u8]>,
) {
    let compiled = std::sync::Arc::new(CompiledGrammar::compile(g.clone(), trie).unwrap());
    let mut matcher = match triggered {
        Some(trig) => {
            GrammarMatcher::from_compiled_triggered(compiled, trig.to_vec(), trie).unwrap()
        }
        None => GrammarMatcher::from_compiled(compiled, trie).unwrap(),
    };
    let mut ref_matcher = match triggered {
        Some(trig) => GrammarMatcher::new_triggered(g.clone(), trig.to_vec(), trie).unwrap(),
        None => GrammarMatcher::new(g.clone(), trie).unwrap(),
    };

    for (step_idx, chunk) in std::iter::once(&[][..])
        .chain(steps.iter().copied())
        .enumerate()
    {
        if !chunk.is_empty() {
            matcher
                .advance_bytes(chunk)
                .unwrap_or_else(|e| panic!("{label} step={step_idx}: matcher advance failed: {e}"));
            ref_matcher
                .advance_bytes(chunk)
                .unwrap_or_else(|e| panic!("{label} step={step_idx}: ref advance failed: {e}"));
        }
        let mask_opt = matcher
            .compute_mask(trie)
            .unwrap_or_else(|e| panic!("{label} step={step_idx}: compute_mask failed: {e}"));
        let Some(mask) = mask_opt else {
            continue;
        };
        let mask_owned = mask.to_vec();
        for id in 0..bpe.vocab_len() as u32 {
            let mut probe = match triggered {
                Some(trig) => {
                    GrammarMatcher::new_triggered(g.clone(), trig.to_vec(), trie).unwrap()
                }
                None => GrammarMatcher::new(g.clone(), trie).unwrap(),
            };
            for prev in &steps[..step_idx] {
                probe.advance_bytes(prev).unwrap();
            }
            let expected_ok = if trie.eos_ids.contains(&id) {
                probe.is_accepting()
            } else if probe.is_finished() {
                false
            } else if let Some(bytes) = bpe.grammar_token_bytes(id) {
                probe.advance_bytes(&bytes).is_ok()
            } else {
                false
            };
            let word = (id as usize) >> 6;
            let bit = (id as usize) & 63;
            let got_ok = ((mask_owned[word] >> bit) & 1) != 0;
            assert_eq!(
                got_ok,
                expected_ok,
                "{label} step={step_idx}: lệch mask tại token id={id} bytes={:?}",
                bpe.grammar_token_bytes(id)
            );
        }
    }
}

#[test]
fn multi_step_brute_force_parity_schema_and_gbnf() {
    let tmp = std::env::temp_dir().join(format!("mm_v83_gram_ms_{}.gguf", std::process::id()));
    write_selftest_gguf(&tmp).unwrap();
    let gf = GgufFile::open(&tmp).unwrap();
    let bpe = Bpe::from_gguf(&gf).unwrap();
    let trie = VocabTrie::from_bpe(&bpe);

    // 1) JSON Schema phong phú ($defs, anyOf, enum, const, minLength/maxLength, integer, number, array, UTF-8)
    let schema = parse_json(
        r##"{
        "$defs": {
            "Tag": {"enum": ["chay", "nhanh"]}
        },
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 1, "maxLength": 6},
            "cnt": {"type": "integer", "minimum": 0},
            "score": {"type": "number"},
            "ver": {"const": 8},
            "tags": {"type": "array", "items": {"$ref": "#/$defs/Tag"}, "minItems": 1},
            "note": {"anyOf": [{"type": "string", "maxLength": 4}, {"type": "null"}]}
        },
        "required": ["name", "cnt", "score", "ver", "tags"],
        "additionalProperties": false
    }"##,
    )
    .unwrap();
    let sg = compile_json_schema(&schema).unwrap();
    assert_mask_matches_brute_force(
        "rich_schema",
        &sg,
        &bpe,
        &trie,
        &[
            br#"{"name":""#,
            "đ".as_bytes(),
            br#"","cnt":12,"score":-3.5e+1,"ver":8,"tags":["chay"],"note":null}"#,
        ],
        None,
    );

    // 2) Nullable rules & star/plus
    let g_star = parse_gbnf(r#"root ::= [a-z]* "!" ("?" | "")"#).unwrap();
    assert_mask_matches_brute_force(
        "gbnf_star",
        &g_star,
        &bpe,
        &trie,
        &[b"a", b"bc", b"!", b"?"],
        None,
    );

    // 3) Ambiguous prefix branching
    let g_amb = parse_gbnf(r#"root ::= ("ab" "c" | "a" "bc") [0-9]*"#).unwrap();
    assert_mask_matches_brute_force(
        "gbnf_ambig",
        &g_amb,
        &bpe,
        &trie,
        &[b"a", b"b", b"c", b"4"],
        None,
    );

    // 4) Triggered <tool_call>
    let params = parse_json(
        r#"{"type":"object","properties":{"q":{"type":"string"}},"required":["q"],"additionalProperties":false}"#,
    )
    .unwrap();
    let tg = compile_tool_call_grammar(
        &[ToolSchemaRef {
            name: "lookup",
            parameters: &params,
        }],
        false,
    )
    .unwrap();
    assert_mask_matches_brute_force(
        "triggered_tool",
        &tg,
        &bpe,
        &trie,
        &[
            b"ok ",
            b"<tool_call>",
            br#"{"name":"lookup","arguments":{"q":"pho"}}"#,
            b"</tool_call>",
        ],
        Some(b"<tool_call>"),
    );

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn vocab_trie_latency_on_real_models_if_present() {
    let schema = parse_json(
        r#"{"type":"object","properties":{"title":{"type":"string"},"steps":{"type":"array","items":{"type":"string"}},"minutes":{"type":"integer"},"ok":{"type":"boolean"}},"required":["title","steps","minutes","ok"],"additionalProperties":false}"#,
    )
    .unwrap();
    let sample_bytes =
        r#"{"title":"Đậu hũ sốt cà chua","steps":["Chiên đậu","Kho sốt"],"minutes":15,"ok":true}"#
            .as_bytes();

    let candidates = [
        ("parta-78m-q4_k_m", "models/parta-78m-q4_k_m.gguf"),
        ("qwen3-0.6b-q4_k_m", "models/qwen3-0.6b-q4_k_m.gguf"),
    ];
    for (label, rel) in candidates {
        let p_up = std::path::PathBuf::from("..").join(rel);
        let path = if p_up.exists() {
            p_up
        } else {
            std::path::PathBuf::from(rel)
        };
        if !path.exists() {
            eprintln!("[SKIP] Không tìm thấy {} để đo VocabTrie", path.display());
            continue;
        }
        let gf = GgufFile::open(&path).unwrap();
        let bpe = Bpe::from_gguf(&gf).unwrap();

        let t_build = std::time::Instant::now();
        let trie = VocabTrie::from_bpe(&bpe);
        let build_ms = t_build.elapsed().as_secs_f64() * 1e3;

        let grammar = compile_json_schema(&schema).unwrap();
        let t_compile = std::time::Instant::now();
        let compiled = std::sync::Arc::new(CompiledGrammar::compile(grammar, &trie).unwrap());
        let compile_ms = t_compile.elapsed().as_secs_f64() * 1e3;
        let mut matcher = GrammarMatcher::from_compiled(compiled, &trie).unwrap();
        // Warm-up 1 bước trước khi đo 32 bước.
        let _ = matcher.compute_mask(&trie).unwrap();

        let mut total_ns = 0u128;
        let mut max_ns = 0u128;
        let steps = 32usize;
        for &b in &sample_bytes[..steps] {
            let t0 = std::time::Instant::now();
            let mask = matcher.compute_mask(&trie).unwrap();
            let dt = t0.elapsed().as_nanos();
            assert!(mask.is_some());
            total_ns += dt;
            max_ns = max_ns.max(dt);
            matcher.advance_bytes(&[b]).unwrap();
        }
        let mean_ms = (total_ns as f64 / steps as f64) / 1e6;
        let max_ms = max_ns as f64 / 1e6;
        eprintln!(
            "[BENCH] XGrammar {label} (vocab={}): build={build_ms:.2} ms, compile={compile_ms:.2} ms, compute_mask mean={mean_ms:.3} ms/tok, max={max_ms:.3} ms/tok",
            bpe.vocab_len()
        );
        assert!(
            mean_ms < 0.5,
            "compute_mask quá chậm trên {label}: {mean_ms:.3} ms/tok (>= 0.5 ms/tok)"
        );
    }
}
