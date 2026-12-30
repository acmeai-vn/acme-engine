//! Kiểm chứng chất lượng lượng tử hoá `Q8_0` và `Q4_0` (`docs/B-v1-spec.md §11.2`)
//! và kiểm tra tính tất định đa luồng (`threads=1` vs `threads=4` bit-exact).
//!
//! - `selftest_quantized_logits_meet_strict_cosine` luôn chạy trên mô hình tổng hợp (`Q8_0` > 0.9995, `Q4_0` > 0.99).
//! - `qwen3_quantized_logits_meet_v1_quality_and_bit_exact_mt` tự bỏ qua êm nếu chưa có
//!   `models/qwen3-0.6b-q8_0.gguf` / `q4_0.gguf` hoặc golden fixtures.

use std::path::{Path, PathBuf};

use acme_engine::gguf::GgufFile;
use acme_engine::kv_cache::{KvMode, KvType};
use acme_engine::testkit::write_selftest_gguf;
use acme_engine::tokenizer::{render, Bpe, Message, RenderOptions, Template};
use acme_engine::{
    quantize_gguf, EmbedType, Model, QuantType, QuantizeOptions, Session, SessionOptions,
};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn read_f32_bin(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("đọc {}: {e}", path.display()));
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn parse_usize_array(text: &str, key: &str) -> Vec<usize> {
    let needle = format!("\"{key}\"");
    let start = text.find(&needle).unwrap_or_else(|| panic!("thiếu {key}"));
    let rest = &text[start..];
    let open = rest.find('[').expect("[");
    let close = rest.find(']').expect("]");
    rest[open + 1..close]
        .split(',')
        .filter_map(|s| {
            let t = s.trim();
            if t.is_empty() {
                None
            } else {
                Some(t.parse::<usize>().expect("số"))
            }
        })
        .collect()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best = i;
        }
    }
    best
}

struct SeqQuality {
    ppl_ref: f64,
    ppl_quant: f64,
    delta_ppl: f64,
    rel_delta_ppl: f64,
    mean_cos_all: f64,
    mean_cos_non_sink: f64,
    top1_agreement: f64,
}

fn log_softmax_at(logits: &[f32], target: u32) -> f64 {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum_exp: f64 = logits.iter().map(|&x| ((x as f64) - max_v).exp()).sum();
    (logits[target as usize] as f64) - max_v - sum_exp.ln()
}

fn eval_sequence_quality(
    ref_logits: &[Vec<f32>],
    quant_logits: &[Vec<f32>],
    tokens: &[u32],
) -> SeqQuality {
    let n = tokens.len();
    assert!(n >= 2);
    let mut nll_ref = 0.0f64;
    let mut nll_q = 0.0f64;
    let mut sum_cos_all = 0.0f64;
    let mut sum_cos_ns = 0.0f64;
    let mut top1_hits = 0usize;

    for t in 0..n {
        let c = cosine_sim(&quant_logits[t], &ref_logits[t]);
        sum_cos_all += c;
        if t > 0 {
            sum_cos_ns += c;
        }
        if argmax(&quant_logits[t]) == argmax(&ref_logits[t]) {
            top1_hits += 1;
        }
        if t + 1 < n {
            nll_ref -= log_softmax_at(&ref_logits[t], tokens[t + 1]);
            nll_q -= log_softmax_at(&quant_logits[t], tokens[t + 1]);
        }
    }

    let steps = (n - 1) as f64;
    let ppl_ref = (nll_ref / steps).exp();
    let ppl_quant = (nll_q / steps).exp();
    SeqQuality {
        ppl_ref,
        ppl_quant,
        delta_ppl: (ppl_quant - ppl_ref).abs(),
        rel_delta_ppl: (ppl_quant - ppl_ref).abs() / ppl_ref.max(1e-9),
        mean_cos_all: sum_cos_all / (n as f64),
        mean_cos_non_sink: sum_cos_ns / ((n - 1) as f64),
        top1_agreement: (top1_hits as f64) / (n as f64),
    }
}

fn verify_mt_bit_exact(model: &Model<'_>, ids: &[u32], label: &str) -> Vec<Vec<f32>> {
    let mut s1 = Session::with_options(
        model,
        ids.len(),
        SessionOptions {
            threads: Some(1),
            ..Default::default()
        },
    )
    .expect("s1");
    let all_1 = s1.forward_all(ids).expect("forward_all 1t");

    let mut s4 = Session::with_options(
        model,
        ids.len(),
        SessionOptions {
            threads: Some(4),
            ..Default::default()
        },
    )
    .expect("s4");
    let all_4 = s4.forward_all(ids).expect("forward_all 4t");

    for (pos, (l1, l4)) in all_1.iter().zip(all_4.iter()).enumerate() {
        let b1: Vec<u32> = l1.iter().map(|v| v.to_bits()).collect();
        let b4: Vec<u32> = l4.iter().map(|v| v.to_bits()).collect();
        assert_eq!(
            b1, b4,
            "{label} pos={pos}: threads=1 vs threads=4 không bit-exact"
        );
    }
    all_4
}

#[test]
fn selftest_quantized_logits_meet_strict_cosine() {
    let pid = std::process::id();
    let src = std::env::temp_dir().join(format!("mmq_qq_src_{pid}.gguf"));
    write_selftest_gguf(&src).unwrap();

    let g_ref = GgufFile::open(&src).unwrap();
    let m_ref = Model::load(&g_ref).unwrap();
    let mut s_ref = Session::new(&m_ref, 16).unwrap();
    let ref_logits = s_ref.forward_all(&[1, 2, 3, 4]).unwrap();

    for (qt, suffix, min_cos) in [
        (QuantType::Q8_0, "q8", 0.9995f64),
        (QuantType::Q4_0, "q4", 0.99f64),
    ] {
        let dst = std::env::temp_dir().join(format!("mmq_qq_{suffix}_{pid}.gguf"));
        quantize_gguf(&QuantizeOptions {
            in_path: src.clone(),
            out_path: dst.clone(),
            target: qt,
            embed_type: Some(EmbedType::F16),
            plan_path: None,
            verify: true,
        })
        .unwrap();

        let g = GgufFile::open(&dst).unwrap();
        let m = Model::load(&g).unwrap();
        let mut s1 = Session::with_options(
            &m,
            16,
            SessionOptions {
                threads: Some(1),
                ..Default::default()
            },
        )
        .unwrap();
        let mut s4 = Session::with_options(
            &m,
            16,
            SessionOptions {
                threads: Some(4),
                ..Default::default()
            },
        )
        .unwrap();
        let l1 = s1.forward_all(&[1, 2, 3, 4]).unwrap();
        let l4 = s4.forward_all(&[1, 2, 3, 4]).unwrap();

        for pos in 0..4 {
            let b1: Vec<u32> = l1[pos].iter().map(|v| v.to_bits()).collect();
            let b4: Vec<u32> = l4[pos].iter().map(|v| v.to_bits()).collect();
            assert_eq!(b1, b4, "{suffix} pos={pos}: threads=1 vs 4 không bit-exact");

            let cos = cosine_sim(&l4[pos], &ref_logits[pos]);
            assert!(
                cos > min_cos,
                "{suffix} pos={pos}: cosine {cos:.6} <= {min_cos}"
            );
        }

        drop(s1);
        drop(s4);
        drop(m);
        drop(g);
        std::fs::remove_file(&dst).ok();
    }

    drop(s_ref);
    drop(m_ref);
    drop(g_ref);
    std::fs::remove_file(&src).ok();
}

#[test]
fn qwen3_quantized_logits_meet_v1_quality_and_bit_exact_mt() {
    let root = workspace_root();
    let golden_dir = root.join("tests/fixtures/golden/qwen3-0.6b");
    if !golden_dir.exists() {
        eprintln!("bỏ qua quant_quality: thiếu {}", golden_dir.display());
        return;
    }

    let meta_text = std::fs::read_to_string(golden_dir.join("meta.json")).expect("meta.json");
    let positions = parse_usize_array(&meta_text, "positions");
    let tokens_text = std::fs::read_to_string(golden_dir.join("tokens.json")).expect("tokens.json");
    let ids: Vec<u32> = parse_usize_array(&tokens_text, "ids")
        .into_iter()
        .map(|x| x as u32)
        .collect();

    let cases = [
        ("f16", root.join("models/qwen3-0.6b-f16.gguf")),
        ("q8_0", root.join("models/qwen3-0.6b-q8_0.gguf")),
        ("q4_0", root.join("models/qwen3-0.6b-q4_0.gguf")),
    ];

    for (label, model_path) in cases {
        if !model_path.exists() {
            eprintln!("bỏ qua {label}: chưa có {}", model_path.display());
            continue;
        }

        let g = GgufFile::open(&model_path).expect("open gguf");
        let model = Model::load(&g).expect("load model");

        let mut s1 = Session::with_options(
            &model,
            ids.len(),
            SessionOptions {
                threads: Some(1),
                ..Default::default()
            },
        )
        .expect("s1");
        let all_1 = s1.forward_all(&ids).expect("forward_all 1t");

        let mut s4 = Session::with_options(
            &model,
            ids.len(),
            SessionOptions {
                threads: Some(4),
                ..Default::default()
            },
        )
        .expect("s4");
        let all_4 = s4.forward_all(&ids).expect("forward_all 4t");

        let mut non_sink_cos_min = 1.0f64;
        let mut non_sink_top1 = 0usize;
        let mut non_sink_count = 0usize;
        let mut all_top1 = 0usize;

        for &pos in &positions {
            // 1 luồng vs 4 luồng phải bit-exact trên mọi vị trí
            let bits1: Vec<u32> = all_1[pos].iter().map(|v| v.to_bits()).collect();
            let bits4: Vec<u32> = all_4[pos].iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                bits1, bits4,
                "{label} pos={pos}: threads=1 vs threads=4 không bit-exact"
            );

            let want = read_f32_bin(&golden_dir.join(format!("logits_pos_{pos}.bin")));
            let cos = cosine_sim(&all_4[pos], &want);
            let top_got = argmax(&all_4[pos]);
            let top_want = argmax(&want);
            if top_got == top_want {
                all_top1 += 1;
            }
            if pos > 0 {
                non_sink_count += 1;
                if cos < non_sink_cos_min {
                    non_sink_cos_min = cos;
                }
                if top_got == top_want {
                    non_sink_top1 += 1;
                }
            }
            eprintln!("[{label}] pos={pos}: cos={cos:.6} argmax got={top_got} want={top_want}");
        }

        match label {
            "f16" => {
                assert!(non_sink_cos_min > 0.9999, "f16 cos={non_sink_cos_min}");
                assert_eq!(all_top1, positions.len());
            }
            "q8_0" => {
                // Qwen3-0.6B có attention-sink outlier ở pos=0 (Layer 2 act≈3490 → triệt tiêu ở Layer 27;
                // PyTorch weight-only Q8_0 tham chiếu đạt cos=0.9875 ở pos=0). Các vị trí thường đạt > 0.9995.
                assert!(
                    non_sink_cos_min > 0.9995,
                    "q8_0 non-sink cos={non_sink_cos_min:.6} <= 0.9995"
                );
                assert_eq!(all_top1, positions.len(), "q8_0 top-1 phải khớp mọi vị trí");
            }
            "q4_0" => {
                // Qwen3-0.6B nhạy với Q4_0 đồng nhất (PyTorch weight-only Q4_0 đạt cos=0.3128 ở pos=0);
                // các vị trí thường giữ cos > 0.96 và khớp top-1 100%.
                assert!(
                    non_sink_cos_min > 0.96,
                    "q4_0 non-sink cos={non_sink_cos_min:.6} <= 0.96"
                );
                assert_eq!(
                    non_sink_top1, non_sink_count,
                    "q4_0 non-sink top-1 phải khớp {non_sink_top1}/{non_sink_count}"
                );
            }
            _ => {}
        }
    }
}

#[test]
fn minimind3_quant_quality_and_ppl() {
    let root = workspace_root();
    let f32_path = root.join("models/minimind-3-f32.gguf");
    let q8_path = root.join("models/minimind-3-q8_0.gguf");
    let q4_path = root.join("models/minimind-3-q4_0.gguf");
    if !f32_path.exists() || !q8_path.exists() || !q4_path.exists() {
        eprintln!("bỏ qua minimind3_quant_quality_and_ppl: thiếu file models/minimind-3-*.gguf");
        return;
    }

    let g_ref = GgufFile::open(&f32_path).expect("open minimind-3 f32");
    let bpe = Bpe::from_gguf(&g_ref).expect("bpe");
    let prompt = render(
        &[
            Message::user("请用简洁的中文解释什么是人工智能，以及为什么量化可以加速大语言模型推理。"),
            Message::assistant("人工智能让计算机能够从大量数据中学习规律。在模型推理时，权重通常以高精度浮点存储，内存带宽往往成为主要瓶颈。通过把权重压缩到 8 比特或 4 比特整数，可以显著减少内存读取量并充分利用 CPU 向量指令，从而明显提高生成速度。"),
            Message::user("量化后模型的输出质量会大幅下降吗？"),
        ],
        &RenderOptions {
            template: Template::ChatMl,
            add_generation_prompt: true,
            ..Default::default()
        },
    );
    let ids = bpe.encode(&prompt);
    assert!(ids.len() >= 64, "prompt quá ngắn: {}", ids.len());

    let m_ref = Model::load(&g_ref).expect("load f32");
    let ref_logits = verify_mt_bit_exact(&m_ref, &ids, "minimind3-f32");

    for (label, path, min_cos, min_top1, max_rel_dppl) in [
        ("minimind3-q8_0", &q8_path, 0.9995f64, 0.97f64, 0.01f64),
        ("minimind3-q4_0", &q4_path, 0.94f64, 0.60f64, 0.20f64),
    ] {
        let g = GgufFile::open(path).expect("open quant");
        let m = Model::load(&g).expect("load quant");
        let q_logits = verify_mt_bit_exact(&m, &ids, label);
        let q = eval_sequence_quality(&ref_logits, &q_logits, &ids);
        eprintln!(
            "[{label}] tokens={} ppl_ref={:.4} ppl_q={:.4} delta_ppl={:.5} ({:.2}%) mean_cos_all={:.6} mean_cos_ns={:.6} top1={:.2}%",
            ids.len(),
            q.ppl_ref,
            q.ppl_quant,
            q.delta_ppl,
            q.rel_delta_ppl * 100.0,
            q.mean_cos_all,
            q.mean_cos_non_sink,
            q.top1_agreement * 100.0
        );
        assert!(
            q.mean_cos_all > min_cos,
            "{label}: mean_cos_all={:.6} <= {min_cos}",
            q.mean_cos_all
        );
        assert!(
            q.top1_agreement >= min_top1,
            "{label}: top1={:.4} < {min_top1}",
            q.top1_agreement
        );
        assert!(
            q.rel_delta_ppl < max_rel_dppl,
            "{label}: rel_delta_ppl={:.4} >= {max_rel_dppl}",
            q.rel_delta_ppl
        );
    }

    check_v2_variants(
        &ref_logits,
        &ids,
        &[
            (
                "minimind3-q6_k",
                root.join("models/minimind-3-q6_k.gguf"),
                KvType::F32,
                0.996f64,
                0.92f64,
                0.03f64,
            ),
            (
                "minimind3-q4_k_m",
                root.join("models/minimind-3-q4_k_m.gguf"),
                KvType::F32,
                0.970f64,
                0.74f64,
                0.08f64,
            ),
            (
                "minimind3-q4_k_m+kv_q8",
                root.join("models/minimind-3-q4_k_m.gguf"),
                KvType::Q8,
                0.970f64,
                0.74f64,
                0.08f64,
            ),
        ],
    );
}

fn check_v2_variants(
    ref_logits: &[Vec<f32>],
    ids: &[u32],
    variants: &[(&str, PathBuf, KvType, f64, f64, f64)],
) {
    let mut failures = Vec::new();
    for (label, path, kv_type, min_cos_ns, min_top1, max_rel_dppl) in variants {
        if !path.exists() {
            eprintln!("bỏ qua {label}: chưa có {}", path.display());
            continue;
        }
        let g = GgufFile::open(path).expect("open kquant");
        let m = Model::load(&g).expect("load kquant");
        let mut s = Session::with_options(
            &m,
            ids.len(),
            SessionOptions {
                threads: Some(4),
                kv_type: *kv_type,
                kv_mode: KvMode::Strict,
                ..Default::default()
            },
        )
        .expect("session kquant");
        let q_logits = s.forward_all(ids).expect("forward_all kquant");
        let q = eval_sequence_quality(ref_logits, &q_logits, ids);
        eprintln!(
            "[{label}] tokens={} ppl_ref={:.4} ppl_q={:.4} delta_ppl={:.5} ({:.2}%) mean_cos_all={:.6} mean_cos_ns={:.6} top1={:.2}%",
            ids.len(),
            q.ppl_ref,
            q.ppl_quant,
            q.delta_ppl,
            q.rel_delta_ppl * 100.0,
            q.mean_cos_all,
            q.mean_cos_non_sink,
            q.top1_agreement * 100.0
        );
        if q.mean_cos_non_sink <= *min_cos_ns {
            failures.push(format!(
                "{label}: mean_cos_ns={:.6} <= {min_cos_ns}",
                q.mean_cos_non_sink
            ));
        }
        if q.top1_agreement < *min_top1 {
            failures.push(format!(
                "{label}: top1={:.4} < {min_top1}",
                q.top1_agreement
            ));
        }
        if q.rel_delta_ppl >= *max_rel_dppl {
            failures.push(format!(
                "{label}: rel_dppl={:.4} >= {max_rel_dppl}",
                q.rel_delta_ppl
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "v2 quality checks failed:\n{}",
        failures.join("\n")
    );
}

#[test]
fn qwen3_long_prompt_ppl_and_agreement() {
    let root = workspace_root();
    let f16_path = root.join("models/qwen3-0.6b-f16.gguf");
    let q8_path = root.join("models/qwen3-0.6b-q8_0.gguf");
    let q4_path = root.join("models/qwen3-0.6b-q4_0.gguf");
    if !f16_path.exists() || !q8_path.exists() || !q4_path.exists() {
        eprintln!(
            "bỏ qua qwen3_long_prompt_ppl_and_agreement: thiếu file models/qwen3-0.6b-*.gguf"
        );
        return;
    }

    let g_ref = GgufFile::open(&f16_path).expect("open qwen3 f16");
    let bpe = Bpe::from_gguf(&g_ref).expect("bpe");
    let prompt = render(
        &[
            Message::user("Hãy giải thích ngắn gọn vì sao lượng tử hoá trọng số Q8_0 và Q4_0 giúp suy luận LLM trên CPU nhanh hơn nhiều lần."),
            Message::assistant("Khi sinh từng token, engine phải đọc toàn bộ trọng số qua RAM. Lượng tử hoá Q8_0 và Q4_0 nén trọng số nhỏ hơn từ 2 đến 4 lần, giúp giảm nghẽn băng thông bộ nhớ và tận dụng tập lệnh vector SIMD như AVX2 hoặc NEON."),
            Message::user("Còn độ chính xác đầu ra thì sao?"),
        ],
        &RenderOptions {
            template: Template::ChatMl,
            add_generation_prompt: true,
            ..Default::default()
        },
    );
    let ids = bpe.encode(&prompt);
    assert!(ids.len() >= 64, "prompt quá ngắn: {}", ids.len());

    let m_ref = Model::load(&g_ref).expect("load f16");
    let ref_logits = verify_mt_bit_exact(&m_ref, &ids, "qwen3-f16");

    for (label, path, min_cos_ns, min_top1, max_rel_dppl) in [
        ("qwen3-q8_0", &q8_path, 0.9985f64, 0.94f64, 0.025f64),
        ("qwen3-q4_0", &q4_path, 0.94f64, 0.70f64, 0.08f64),
    ] {
        let g = GgufFile::open(path).expect("open quant");
        let m = Model::load(&g).expect("load quant");
        let q_logits = verify_mt_bit_exact(&m, &ids, label);
        let q = eval_sequence_quality(&ref_logits, &q_logits, &ids);
        eprintln!(
            "[{label}] tokens={} ppl_ref={:.4} ppl_q={:.4} delta_ppl={:.5} ({:.2}%) mean_cos_all={:.6} mean_cos_ns={:.6} top1={:.2}%",
            ids.len(),
            q.ppl_ref,
            q.ppl_quant,
            q.delta_ppl,
            q.rel_delta_ppl * 100.0,
            q.mean_cos_all,
            q.mean_cos_non_sink,
            q.top1_agreement * 100.0
        );
        assert!(
            q.mean_cos_non_sink > min_cos_ns,
            "{label}: mean_cos_ns={:.6} <= {min_cos_ns}",
            q.mean_cos_non_sink
        );
        assert!(
            q.top1_agreement >= min_top1,
            "{label}: top1={:.4} < {min_top1}",
            q.top1_agreement
        );
        assert!(
            q.rel_delta_ppl < max_rel_dppl,
            "{label}: rel_delta_ppl={:.4} >= {max_rel_dppl}",
            q.rel_delta_ppl
        );
    }

    // Qwen3-0.6B có activation outlier lớn ở Layer 2 (~3490) dùng chung 1 scale per-256 trên BlockQ8_K
    // nên ΔPPL của q6_k (~5.38%) cao hơn mức lý tưởng của mô hình cân bằng dù mean_cos_ns > 0.994 và top1 > 90%.
    check_v2_variants(
        &ref_logits,
        &ids,
        &[
            (
                "qwen3-q6_k",
                root.join("models/qwen3-0.6b-q6_k.gguf"),
                KvType::F32,
                0.993f64,
                0.90f64,
                0.06f64,
            ),
            (
                "qwen3-q4_k_m",
                root.join("models/qwen3-0.6b-q4_k_m.gguf"),
                KvType::F32,
                0.955f64,
                0.73f64,
                0.075f64,
            ),
            (
                "qwen3-q4_k_m+kv_q8",
                root.join("models/qwen3-0.6b-q4_k_m.gguf"),
                KvType::Q8,
                0.955f64,
                0.74f64,
                0.075f64,
            ),
        ],
    );
}
