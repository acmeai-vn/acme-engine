//! Integration tests for Phase 3A PagedAttention (`KV_BLOCK_SIZE = 16`),
//! cross-slot prefix sharing, dynamic long-context pooling, and preemption recovery.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::thread;
use std::time::Duration;

use acme_engine::gguf::GgufFile;
use acme_engine::gpu_config::DeviceMode;
use acme_engine::kv_cache::KvType;
use acme_engine::kv_paged::KV_BLOCK_SIZE;
use acme_engine::ops::KernelKind;
use acme_engine::server::{start_server, ServerConfig};
use acme_engine::testkit::write_selftest_gguf_sized;
use acme_engine::{CpuPagedKvPool, Model, Session, SessionOptions};

fn temp_model(tag: &str, n_ctx: usize) -> PathBuf {
    let p = std::env::temp_dir().join(format!("acme_paged_{tag}_{}.gguf", std::process::id()));
    write_selftest_gguf_sized(&p, 2, 32, 64, 4, 2, n_ctx).unwrap();
    p
}

fn http_send_json(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let mut s = TcpStream::connect(addr).expect("connect test server");
    s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    let req = match body {
        Some(b) => format!(
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        ),
        None => format!(
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"
        ),
    };
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();

    let mut raw = Vec::new();
    let _ = s.read_to_end(&mut raw);
    let txt = String::from_utf8_lossy(&raw).into_owned();
    let (head, resp_body) = txt.split_once("\r\n\r\n").unwrap_or((&txt, ""));
    let status: u16 = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    (status, resp_body.to_string())
}

fn parse_metric(metrics_text: &str, name: &str) -> u64 {
    for line in metrics_text.lines() {
        if let Some(rest) = line.strip_prefix(name) {
            if let Some(val_str) = rest.strip_prefix(' ') {
                return val_str.trim().parse::<u64>().unwrap_or(0);
            }
        }
    }
    0
}

#[test]
fn cpu_paged_matches_contiguous_bit_exact_f32_f16_q8() {
    let tmp = temp_model("parity", 256);
    let gguf = GgufFile::open(&tmp).unwrap();
    let model = Model::load(&gguf).unwrap();

    let prompt: Vec<u32> = (1..=40).map(|i| (i % 100) + 1).collect();
    let decode_toks: [u32; 12] = [7, 13, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59];
    // Shuffled non-contiguous physical blocks covering 80 tokens (5 * 16).
    let block_table: [u32; 5] = [3, 1, 4, 0, 2];

    for kv_type in [KvType::F32, KvType::F16, KvType::Q8] {
        let opts = SessionOptions {
            device: DeviceMode::Cpu,
            threads: Some(1),
            kernel: KernelKind::Scalar,
            kv_type,
            ..Default::default()
        };
        let mut contig = Session::with_options(&model, 128, opts.clone()).unwrap();
        let pool = CpuPagedKvPool::new(&model.cfg, 6, kv_type, false).unwrap();
        let mut paged = Session::with_paged_cpu_pool(&model, pool, 128, opts).unwrap();
        paged.set_paged_block_table(&block_table).unwrap();

        let exp_prefill = contig.prefill(&prompt).unwrap().to_vec();
        let got_prefill = paged.prefill(&prompt).unwrap().to_vec();
        let max_prefill_diff = exp_prefill
            .iter()
            .zip(got_prefill.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_prefill_diff <= 1e-6,
            "kv={kv_type:?} prefill mismatch: max_diff={max_prefill_diff}"
        );

        for (step, &tok) in decode_toks.iter().enumerate() {
            let exp = contig.step(tok).unwrap().to_vec();
            let got = paged.step(tok).unwrap().to_vec();
            let max_diff = exp
                .iter()
                .zip(got.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff <= 1e-6,
                "kv={kv_type:?} decode step={step} mismatch: max_diff={max_diff}"
            );
        }
    }

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn server_paged_cross_slot_prefix_sharing_and_metrics() {
    let tmp = temp_model("prefix", 256);
    let mut cfg = ServerConfig::with_defaults(tmp.clone(), "selftest-paged".into());
    cfg.port = 0;
    cfg.parallel = 2;
    cfg.total_ctx = 256;
    cfg.prefill_chunk = 16;
    cfg.max_queue = 8;
    cfg.enable_metrics = true;
    cfg.kv_paged = true;
    cfg.session_opts = SessionOptions {
        device: DeviceMode::Cpu,
        threads: Some(1),
        kernel: KernelKind::Scalar,
        ..Default::default()
    };

    let mut srv = start_server(cfg).unwrap();
    let addr = srv.addr;
    assert!(srv.summary.paged_kv);
    assert_eq!(srv.summary.kv_blocks_total, 256 / KV_BLOCK_SIZE);

    let shared_prefix = "This is a shared system instruction repeated cleanly across requests. ";
    let p1 = format!(
        r#"{{"model":"selftest-paged","prompt":"{shared_prefix}First question","max_tokens":4,"temperature":0}}"#
    );
    let p2 = format!(
        r#"{{"model":"selftest-paged","prompt":"{shared_prefix}Second question","max_tokens":4,"temperature":0}}"#
    );

    let (st1, body1) = http_send_json(addr, "POST", "/v1/completions", Some(&p1));
    assert_eq!(st1, 200, "req1 failed: {body1}");
    let (st2, body2) = http_send_json(addr, "POST", "/v1/completions", Some(&p2));
    assert_eq!(st2, 200, "req2 failed: {body2}");

    let (mst, mbody) = http_send_json(addr, "GET", "/metrics", None);
    assert_eq!(mst, 200);
    assert!(parse_metric(&mbody, "acme_kv_blocks_total") >= 16);
    assert!(
        parse_metric(&mbody, "acme_prefix_cache_hits_total") >= 1,
        "expected cross-slot prefix hit in metrics:\n{mbody}"
    );
    assert!(
        parse_metric(&mbody, "acme_prefix_cached_tokens_total") >= KV_BLOCK_SIZE as u64,
        "expected >=16 cached prefix tokens in metrics:\n{mbody}"
    );

    let deadline = std::time::Instant::now() + Duration::from_millis(500);
    while parse_metric(
        &http_send_json(addr, "GET", "/metrics", None).1,
        "acme_kv_blocks_used",
    ) != 0
        && std::time::Instant::now() < deadline
    {
        thread::sleep(Duration::from_millis(10));
    }
    let (_, mbody_after) = http_send_json(addr, "GET", "/metrics", None);
    assert_eq!(parse_metric(&mbody_after, "acme_kv_blocks_used"), 0);

    srv.stop();
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn server_paged_dynamic_long_context_exceeds_fixed_slice() {
    let tmp = temp_model("longctx", 256);
    let mut cfg = ServerConfig::with_defaults(tmp.clone(), "selftest-longctx".into());
    cfg.port = 0;
    cfg.parallel = 4;
    cfg.total_ctx = 256; // Fixed slice would have been 256 / 4 = 64!
    cfg.prefill_chunk = 32;
    cfg.max_queue = 8;
    cfg.enable_metrics = true;
    cfg.kv_paged = true;
    cfg.session_opts = SessionOptions {
        device: DeviceMode::Cpu,
        threads: Some(1),
        kernel: KernelKind::Scalar,
        ..Default::default()
    };

    let mut srv = start_server(cfg).unwrap();
    assert!(srv.summary.paged_kv);
    assert_eq!(srv.summary.slot_ctx, 256);

    // Build a >80-token prompt (well past the legacy fixed 64-token slice).
    let long_prompt = "a b c d e f g h i j k l m n o p q r s t u v w x y z 0 1 2 3 4 5 6 7 8 9 \
                       a b c d e f g h i j k l m n o p q r s t u v w x y z 0 1 2 3 4 5 6 7 8 9";
    let body = format!(
        r#"{{"model":"selftest-longctx","prompt":"{long_prompt}","max_tokens":4,"temperature":0}}"#
    );
    let (st, resp) = http_send_json(srv.addr, "POST", "/v1/completions", Some(&body));
    assert_eq!(st, 200, "long prompt should succeed under paged KV: {resp}");
    let v = acme_engine::parse_json(&resp).unwrap();
    let p_toks = v
        .get("usage")
        .and_then(|u| u.get("prompt_tokens"))
        .and_then(|n| n.as_f64())
        .unwrap_or(0.0) as usize;
    assert!(
        p_toks > 64,
        "expected prompt_tokens > fixed slice 64, got {p_toks}"
    );

    srv.stop();
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn server_paged_preemption_under_tight_block_pool_recovers_cleanly() {
    use acme_engine::sampler::SamplerConfig;
    use acme_engine::server::scheduler::{
        GenerationRequest, RequestGrammar, SchedulerConfig, SchedulerHandle, StreamEvent,
    };
    use acme_engine::speculative::SpeculativeConfig;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{mpsc, Arc};

    let tmp = temp_model("preempt", 256);
    let make_sched = || {
        SchedulerHandle::start(SchedulerConfig {
            model_path: tmp.clone(),
            model_name: "selftest-preempt".into(),
            draft_model_path: None,
            draft_ngram: None,
            eagle3_path: None,
            draft_cfg: SpeculativeConfig::default(),
            parallel: 2,
            total_ctx: 64, // Only 4 physical blocks of 16 tokens!
            prefill_chunk: 8,
            max_queue: 8,
            kv_paged: true,
            session_opts: SessionOptions {
                device: DeviceMode::Cpu,
                threads: Some(1),
                kernel: KernelKind::Scalar,
                ..Default::default()
            },
        })
        .unwrap()
    };

    let collect_stream = |rx: mpsc::Receiver<StreamEvent>| -> (String, usize, usize) {
        let mut streamed = String::new();
        let mut done_raw = None;
        let mut p_toks = 0usize;
        let mut c_toks = 0usize;
        for ev in rx {
            match ev {
                StreamEvent::Delta(d) => streamed.push_str(&d),
                StreamEvent::Done {
                    prompt_tokens,
                    completion_tokens,
                    raw_text,
                    ..
                } => {
                    p_toks = prompt_tokens;
                    c_toks = completion_tokens;
                    done_raw = Some(raw_text);
                    break;
                }
                StreamEvent::Timeout => panic!("unexpected timeout"),
                StreamEvent::Error(e) => panic!("unexpected scheduler error: {e}"),
            }
        }
        assert_eq!(
            Some(streamed.clone()),
            done_raw,
            "streamed vs raw_text mismatch"
        );
        (streamed, p_toks, c_toks)
    };

    let prompt_a: Vec<u32> = (10..30).collect(); // 20 tokens -> 2 blocks initially, grows to 3 at pos 32
    let prompt_b: Vec<u32> = (40..60).collect(); // 20 tokens -> 2 blocks initially, grows to 3 at pos 32

    // Baseline single-request greedy outputs for A and B.
    let base_sched = make_sched();
    let (tx_a0, rx_a0) = mpsc::channel();
    base_sched
        .submit(GenerationRequest {
            prompt_text: None,
            prompt_tokens: Some(prompt_a.clone()),
            max_tokens: 20,
            sampler: SamplerConfig::greedy(),
            stop_sequences: Vec::new(),
            grammar: RequestGrammar::None,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            deadline: None,
            event_tx: tx_a0,
        })
        .unwrap();
    let (exp_a, exp_pa, exp_ca) = collect_stream(rx_a0);

    let (tx_b0, rx_b0) = mpsc::channel();
    base_sched
        .submit(GenerationRequest {
            prompt_text: None,
            prompt_tokens: Some(prompt_b.clone()),
            max_tokens: 20,
            sampler: SamplerConfig::greedy(),
            stop_sequences: Vec::new(),
            grammar: RequestGrammar::None,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            deadline: None,
            event_tx: tx_b0,
        })
        .unwrap();
    let (exp_b, exp_pb, exp_cb) = collect_stream(rx_b0);
    base_sched.shutdown();

    // Concurrent tight-pool run: submit A & B back-to-back directly into SchedulerHandle
    // so both are admitted simultaneously (4/4 blocks pinned) and collide when growing to block #3.
    let sched = make_sched();
    let (tx_a, rx_a) = mpsc::channel();
    let (tx_b, rx_b) = mpsc::channel();
    sched
        .submit(GenerationRequest {
            prompt_text: None,
            prompt_tokens: Some(prompt_a),
            max_tokens: 20,
            sampler: SamplerConfig::greedy(),
            stop_sequences: Vec::new(),
            grammar: RequestGrammar::None,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            deadline: None,
            event_tx: tx_a,
        })
        .unwrap();
    sched
        .submit(GenerationRequest {
            prompt_text: None,
            prompt_tokens: Some(prompt_b),
            max_tokens: 20,
            sampler: SamplerConfig::greedy(),
            stop_sequences: Vec::new(),
            grammar: RequestGrammar::None,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            deadline: None,
            event_tx: tx_b,
        })
        .unwrap();

    let (got_a, got_pa, got_ca) = collect_stream(rx_a);
    let (got_b, got_pb, got_cb) = collect_stream(rx_b);
    assert_eq!((got_pa, got_ca), (exp_pa, exp_ca));
    assert_eq!((got_pb, got_cb), (exp_pb, exp_cb));
    assert_eq!(
        got_a, exp_a,
        "preempted output A diverged from single-request greedy baseline"
    );
    assert_eq!(
        got_b, exp_b,
        "preempted output B diverged from single-request greedy baseline"
    );

    assert!(
        sched.metrics.kv_preemptions_total.load(Ordering::Relaxed) >= 1,
        "expected >=1 preemption under tight 4-block pool"
    );
    let deadline = std::time::Instant::now() + Duration::from_millis(500);
    while sched.metrics.kv_blocks_used.load(Ordering::Relaxed) != 0
        && std::time::Instant::now() < deadline
    {
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        sched.metrics.kv_blocks_used.load(Ordering::Relaxed),
        0,
        "expected all KV blocks released after completion"
    );

    sched.shutdown();
    let _ = std::fs::remove_file(&tmp);
}
