//! Kiểm thử benchmark lặp nhiều lượt (`--runs N`, `TTFT/TPOT/P95/P99`, JSON không BOM).

use acme_engine::bench::{run_bench_multi, write_bench_json, BenchConfig};
use acme_engine::gguf::GgufFile;
use acme_engine::gpu_config::DeviceMode;
use acme_engine::model::Model;
use acme_engine::parse_json;
use acme_engine::testkit::write_selftest_gguf;
use acme_engine::tokenizer::Bpe;

#[test]
fn bench_multi_run_computes_stats_and_writes_valid_json() {
    let tmp = std::env::temp_dir().join(format!("acme_bench_repro_{}.gguf", std::process::id()));
    let json_out =
        std::env::temp_dir().join(format!("acme_bench_repro_{}.json", std::process::id()));
    write_selftest_gguf(&tmp).unwrap();

    let gguf = GgufFile::open_with_options(&tmp, false).unwrap();
    let model = Model::load(&gguf).unwrap();
    let bpe = Bpe::from_gguf(&gguf).unwrap();

    let cfg = BenchConfig {
        n_prompt: 16,
        n_gen: 8,
        runs: 3,
        warmup_runs: Some(1),
        device: DeviceMode::Cpu,
        ..Default::default()
    };
    let summary = run_bench_multi(&model, &bpe, &cfg).unwrap();
    assert_eq!(summary.runs.len(), 3);
    assert!(summary.prefill_tok_s.mean > 0.0);
    assert!(summary.decode_tok_s.mean > 0.0);
    assert!(summary.ttft_ms.p95 >= summary.ttft_ms.p50);
    assert!(summary.tpot_ms.p99 >= summary.tpot_ms.p50);
    assert!(summary.tpot_ms.max >= summary.tpot_ms.min);

    write_bench_json(&json_out, "selftest.gguf", &summary).unwrap();
    let raw = std::fs::read(&json_out).unwrap();
    assert!(
        !raw.starts_with(&[0xEF, 0xBB, 0xBF]),
        "JSON must have no BOM"
    );
    let text = String::from_utf8(raw).unwrap();
    let parsed = parse_json(&text).unwrap();
    assert_eq!(parsed.get_str("model"), Some("selftest.gguf"));
    assert_eq!(parsed.get_f64("runs"), Some(3.0));
    assert_eq!(
        parsed
            .get("raw_runs")
            .and_then(|v| v.as_array())
            .map(|a| a.len()),
        Some(3)
    );
    for key in ["prefill_tok_s", "decode_tok_s", "ttft_ms", "tpot_ms"] {
        let obj = parsed.get(key).unwrap_or_else(|| panic!("missing `{key}`"));
        assert!(obj.get_f64("mean").is_some());
        assert!(obj.get_f64("std").is_some());
        assert!(obj.get_f64("p50").is_some());
        assert!(obj.get_f64("p95").is_some());
        assert!(obj.get_f64("p99").is_some());
    }

    let _ = std::fs::remove_file(&tmp);
    let _ = std::fs::remove_file(&json_out);
}
