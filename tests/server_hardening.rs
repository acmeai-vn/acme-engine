//! Kiểm thử tăng cường bảo mật, bounded HTTP worker pool, Prometheus histogram và fuzz parser.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};

use acme_engine::gguf::GgufFile;
use acme_engine::gpu_config::DeviceMode;
use acme_engine::ops::KernelKind;
use acme_engine::server::{start_server, RunningServer, ServerConfig};
use acme_engine::testkit::{write_selftest_gguf, write_selftest_gguf_sized};
use acme_engine::{parse_json, JsonValue, SessionOptions};

fn http_send_raw(addr: SocketAddr, req_bytes: &[u8]) -> (u16, String, String) {
    let mut s = TcpStream::connect(addr).expect("connect test server");
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    s.write_all(req_bytes).unwrap();
    s.flush().unwrap();

    let mut raw = Vec::new();
    let _ = s.read_to_end(&mut raw);
    let txt = String::from_utf8_lossy(&raw).into_owned();
    let (head, body) = txt.split_once("\r\n\r\n").unwrap_or((&txt, ""));
    let status: u16 = head
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|c| c.parse().ok())
        .unwrap_or(0);
    (status, head.to_string(), body.to_string())
}

fn spawn_hardened_server(
    model_path: PathBuf,
    max_connections: usize,
    http_workers: usize,
    read_timeout_ms: u64,
) -> RunningServer {
    let mut cfg = ServerConfig::with_defaults(model_path, "selftest-hardening".into());
    cfg.port = 0;
    cfg.parallel = 1;
    cfg.total_ctx = 512;
    cfg.prefill_chunk = 32;
    cfg.max_queue = 8;
    cfg.max_connections = max_connections;
    cfg.http_workers = http_workers;
    cfg.read_timeout_ms = read_timeout_ms;
    cfg.write_timeout_ms = 5_000;
    cfg.enable_metrics = true;
    cfg.session_opts = SessionOptions {
        device: DeviceMode::Cpu,
        ..Default::default()
    };
    start_server(cfg).unwrap()
}

fn temp_gguf(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("acme_hard_{tag}_{}.gguf", std::process::id()));
    write_selftest_gguf(&p).unwrap();
    p
}

fn temp_sized_gguf(tag: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("acme_hard_{tag}_{}.gguf", std::process::id()));
    write_selftest_gguf_sized(&p, 4, 128, 256, 4, 2, 512).unwrap();
    p
}

#[test]
fn bounded_connection_limit_returns_503_and_recovers() {
    let tmp = temp_gguf("connlimit");
    let mut srv = spawn_hardened_server(tmp.clone(), 2, 2, 5_000);
    let addr = srv.addr;

    // Chiếm đủ 2 kết nối đồng thời bằng client giữ socket chưa gửi xong header
    let mut s1 = TcpStream::connect(addr).unwrap();
    let mut s2 = TcpStream::connect(addr).unwrap();
    s1.write_all(b"GET /health").unwrap();
    s2.write_all(b"GET /health").unwrap();
    let _ = s1.flush();
    let _ = s2.flush();
    thread::sleep(Duration::from_millis(80));

    // Kết nối thứ 3 phải bị từ chối ngay với 503 + Retry-After: 1
    let (st, hdr, body) = http_send_raw(
        addr,
        format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes(),
    );
    assert_eq!(
        st, 503,
        "expected 503 when pool full, hdr={hdr}, body={body}"
    );
    assert!(
        hdr.to_ascii_lowercase().contains("retry-after: 1"),
        "missing Retry-After header: {hdr}"
    );
    assert!(
        body.contains("server_overloaded"),
        "unexpected error code body: {body}"
    );

    // Đóng 2 client chiếm chỗ và kiểm tra server tự phục hồi bình thường
    drop(s1);
    drop(s2);
    thread::sleep(Duration::from_millis(120));

    let (st_ok, _, body_ok) = http_send_raw(
        addr,
        format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes(),
    );
    assert_eq!(st_ok, 200, "server did not recover: {body_ok}");

    let (_, _, metrics) = http_send_raw(
        addr,
        format!("GET /metrics HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes(),
    );
    assert!(
        metrics.contains("acme_http_connections_rejected_total 1"),
        "metrics missing rejection count:\n{metrics}"
    );

    srv.stop();
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn slow_client_hits_read_timeout_and_releases_worker() {
    let tmp = temp_gguf("slowclient");
    let mut srv = spawn_hardened_server(tmp.clone(), 1, 1, 200);
    let addr = srv.addr;

    let t0 = Instant::now();
    let mut slow = TcpStream::connect(addr).unwrap();
    slow.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    slow.write_all(b"GET /health").unwrap();
    let _ = slow.flush();
    let mut resp = Vec::new();
    let _ = slow.read_to_end(&mut resp);
    let elapsed = t0.elapsed();
    let resp_txt = String::from_utf8_lossy(&resp);
    assert!(
        resp_txt.starts_with("HTTP/1.1 408"),
        "slow client expected 408 timeout, got: {resp_txt}"
    );
    assert!(
        resp_txt.contains("request_timeout"),
        "slow client expected request_timeout body, got: {resp_txt}"
    );
    assert!(
        elapsed < Duration::from_secs(2),
        "slow client timeout took too long: {elapsed:?}"
    );
    drop(slow);

    let (st_ok, _, _) = http_send_raw(
        addr,
        format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes(),
    );
    assert_eq!(st_ok, 200, "worker was not released after read timeout");

    srv.stop();
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn http_protocol_hardening_rejects_chunked_smuggling_and_malformed() {
    let tmp = temp_gguf("proto");
    let mut srv = spawn_hardened_server(tmp.clone(), 4, 2, 2_000);
    let addr = srv.addr;

    // Transfer-Encoding: chunked -> 501 Not Implemented
    let (st_te, _, body_te) = http_send_raw(
        addr,
        b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
    );
    assert_eq!(st_te, 501, "body={body_te}");
    assert!(body_te.contains("unsupported_transfer_encoding"));

    // Transfer-Encoding + Content-Length -> 400 Request Smuggling defense
    let (st_smug, _, body_smug) = http_send_raw(
        addr,
        b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\nhello",
    );
    assert_eq!(st_smug, 400, "body={body_smug}");
    assert!(body_smug.contains("ambiguous_body_length"));

    // Duplicate Content-Length -> 400
    let (st_dup, _, body_dup) = http_send_raw(
        addr,
        b"POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{}",
    );
    assert_eq!(st_dup, 400, "body={body_dup}");
    assert!(body_dup.contains("duplicate_content_length"));

    // Oversized header (> 32 KiB) -> 400
    let big_hdr = format!(
        "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Pad: {}\r\n\r\n",
        "A".repeat(40 * 1024)
    );
    let (st_big, _, body_big) = http_send_raw(addr, big_hdr.as_bytes());
    assert_eq!(st_big, 400, "body={body_big}");
    assert!(body_big.contains("header_too_large"), "body={body_big}");

    // Garbage request line -> 400
    let (st_g1, _, _) = http_send_raw(addr, b"GARBAGE\r\n\r\n");
    assert_eq!(st_g1, 400);

    // Unsupported HTTP version -> 400
    let (st_g2, _, _) = http_send_raw(addr, b"GET /health HTTP/2.0\r\nHost: localhost\r\n\r\n");
    assert_eq!(st_g2, 400);

    // Invalid UTF-8 bytes -> 400
    let (st_g3, _, _) = http_send_raw(addr, &[0xFF, 0xFE, b'\r', b'\n', b'\r', b'\n']);
    assert_eq!(st_g3, 400);

    srv.stop();
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn prometheus_histograms_observe_ttft_tpot_and_queue_wait() {
    let tmp = temp_gguf("hist");
    let mut srv = spawn_hardened_server(tmp.clone(), 4, 2, 5_000);
    let addr = srv.addr;

    let payload = JsonValue::object([
        ("prompt", JsonValue::String("hello world".into())),
        ("max_tokens", JsonValue::Number(10.0)),
        ("temperature", JsonValue::Number(0.0)),
    ])
    .to_json_string();
    let req = format!(
        "POST /v1/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );

    for _ in 0..2 {
        let (st, _, body) = http_send_raw(addr, req.as_bytes());
        assert_eq!(st, 200, "body={body}");
    }

    let (st_m, _, metrics) = http_send_raw(
        addr,
        format!("GET /metrics HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes(),
    );
    assert_eq!(st_m, 200);
    assert!(
        metrics.contains("# TYPE acme_ttft_ms histogram"),
        "{metrics}"
    );
    assert!(metrics.contains("acme_ttft_ms_count 2"), "{metrics}");
    assert!(
        metrics.contains("acme_ttft_ms_bucket{le=\"+Inf\"} 2"),
        "{metrics}"
    );
    assert!(
        metrics.contains("# TYPE acme_queue_wait_ms histogram"),
        "{metrics}"
    );
    assert!(metrics.contains("acme_queue_wait_ms_count 2"), "{metrics}");
    assert!(
        metrics.contains("acme_queue_wait_ms_bucket{le=\"+Inf\"} 2"),
        "{metrics}"
    );
    assert!(
        metrics.contains("# TYPE acme_tpot_ms histogram"),
        "{metrics}"
    );
    assert!(
        metrics.contains("acme_tpot_ms_bucket{le=\"+Inf\"}"),
        "{metrics}"
    );
    let tpot_count: u64 = metrics
        .lines()
        .find_map(|l| l.strip_prefix("acme_tpot_ms_count "))
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(0);
    assert!(
        tpot_count > 0,
        "expected acme_tpot_ms_count > 0:\n{metrics}"
    );
    assert!(
        !metrics.contains("minimind_"),
        "legacy metric leaked:\n{metrics}"
    );

    srv.stop();
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn malformed_json_and_gguf_fuzz_never_panics() {
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }
    let mut rng = Rng(0xA1B2_C3D4_E5F6_0718);

    // 200 chuỗi JSON đột biến ngẫu nhiên tất định
    let alphabet = b"{}[]:,\"truefalsenull0123456789.-e+\\\n\t\x00 ";
    for _ in 0..200 {
        let len = (rng.next() % 80) as usize;
        let mut buf = Vec::with_capacity(len);
        for _ in 0..len {
            let b = alphabet[(rng.next() as usize) % alphabet.len()];
            buf.push(b);
        }
        if let Ok(s) = std::str::from_utf8(&buf) {
            let _ = parse_json(s);
        }
    }

    // 50 file GGUF đột biến (cắt cụt / hỏng header / sai alignment / sai count)
    let base_path = temp_gguf("fuzzbase");
    let base_bytes = std::fs::read(&base_path).unwrap();
    let fuzz_path =
        std::env::temp_dir().join(format!("acme_hard_fuzz_{}.gguf", std::process::id()));
    for i in 0..50 {
        let mut data = base_bytes.clone();
        if i % 3 == 0 {
            let new_len = (rng.next() as usize) % data.len().max(1);
            data.truncate(new_len);
        } else {
            let n_flips = 1 + (rng.next() % 12) as usize;
            for _ in 0..n_flips {
                let pos = (rng.next() as usize) % data.len().max(1);
                if pos < data.len() {
                    data[pos] ^= (rng.next() & 0xFF) as u8;
                }
            }
        }
        std::fs::write(&fuzz_path, &data).unwrap();
        let _ = GgufFile::open_with_options(&fuzz_path, false);
    }

    let _ = std::fs::remove_file(&base_path);
    let _ = std::fs::remove_file(&fuzz_path);
}

#[test]
fn slowloris_trickle_bytes_hits_total_deadline_and_recovers() {
    let tmp = temp_gguf("slowloris");
    let mut srv = spawn_hardened_server(tmp.clone(), 2, 2, 250);
    let addr = srv.addr;

    let t0 = Instant::now();
    let mut slow = TcpStream::connect(addr).unwrap();
    slow.set_read_timeout(Some(Duration::from_millis(20)))
        .unwrap();
    slow.write_all(b"GET /health HTTP/1.1\r\nHost: x\r\nX-Slow: ")
        .unwrap();
    let _ = slow.flush();
    let mut resp = Vec::new();
    let mut tmp_buf = [0u8; 1024];
    for _ in 0..25 {
        thread::sleep(Duration::from_millis(40));
        let _ = slow.write_all(b"a");
        let _ = slow.flush();
        match slow.read(&mut tmp_buf) {
            Ok(0) => break,
            Ok(n) => {
                resp.extend_from_slice(&tmp_buf[..n]);
                if resp.windows(4).any(|w| w == b"\r\n\r\n") && resp.len() > 128 {
                    break;
                }
            }
            Err(_) => {}
        }
        if t0.elapsed() > Duration::from_millis(1200) {
            break;
        }
    }
    if resp.is_empty() {
        let _ = slow.set_read_timeout(Some(Duration::from_millis(500)));
        let _ = slow.read_to_end(&mut resp);
    }
    let elapsed = t0.elapsed();
    let resp_txt = String::from_utf8_lossy(&resp);
    assert!(
        resp_txt.starts_with("HTTP/1.1 408"),
        "slowloris expected 408 total-deadline timeout, got: {resp_txt:?} after {elapsed:?}"
    );
    assert!(
        elapsed < Duration::from_millis(1500),
        "slowloris bypassed total deadline: {elapsed:?}"
    );
    drop(slow);

    let (st_ok, _, _) = http_send_raw(
        addr,
        format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n").as_bytes(),
    );
    assert_eq!(
        st_ok, 200,
        "server did not recover after slowloris disconnect"
    );

    srv.stop();
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn malicious_block_count_gguf_returns_error_without_abort() {
    let tmp = temp_gguf("evil_blocks");
    let mut data = std::fs::read(&tmp).unwrap();
    let needle = b".block_count";
    let pos = data
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("selftest gguf must contain .block_count metadata");
    let vty_off = pos + needle.len();
    let vty = u32::from_le_bytes(data[vty_off..vty_off + 4].try_into().unwrap());
    let val_off = vty_off + 4;
    match vty {
        4 => data[val_off..val_off + 4].copy_from_slice(&(i32::MAX as u32).to_le_bytes()),
        10 => data[val_off..val_off + 8].copy_from_slice(&(i32::MAX as u64).to_le_bytes()),
        other => panic!("unexpected GGUF value type for block_count: {other}"),
    }
    let evil_path = std::env::temp_dir().join(format!("acme_evil_blk_{}.gguf", std::process::id()));
    std::fs::write(&evil_path, &data).unwrap();

    let file = GgufFile::open(&evil_path).expect("GGUF header itself remains parseable");
    let res = acme_engine::Model::load(&file);
    assert!(
        res.is_err(),
        "expected Model::load to reject malicious block_count=i32::MAX"
    );

    let _ = std::fs::remove_file(&tmp);
    let _ = std::fs::remove_file(&evil_path);
}

#[test]
fn serve_defaults_start_cleanly_on_small_ctx_model() {
    let tmp = temp_gguf("smallctx");
    let mut cfg = ServerConfig::with_defaults(tmp.clone(), "small-ctx".into());
    cfg.port = 0;
    cfg.session_opts = SessionOptions {
        device: DeviceMode::Cpu,
        ..Default::default()
    };
    let mut srv =
        start_server(cfg).expect("default serve config should auto-clamp slot_ctx for ctx=512");
    assert_eq!(srv.summary.slot_ctx, 512);
    let (st_ok, _, body_ok) = http_send_raw(
        srv.addr,
        format!(
            "GET /health HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
            srv.addr
        )
        .as_bytes(),
    );
    assert_eq!(st_ok, 200, "body={body_ok}");
    srv.stop();
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn speculative_ngram_streams_incrementally_and_honors_cancel() {
    use acme_engine::sampler::SamplerConfig;
    use acme_engine::server::scheduler::{
        GenerationRequest, RequestGrammar, SchedulerConfig, SchedulerHandle, StreamEvent,
    };
    use acme_engine::speculative::SpeculativeConfig;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{mpsc, Arc};

    let tmp = temp_sized_gguf("spec_cancel");
    let sched = SchedulerHandle::start(SchedulerConfig {
        model_path: tmp.clone(),
        model_name: "selftest-spec".into(),
        draft_model_path: None,
        draft_ngram: Some(3),
        eagle3_path: None,
        draft_cfg: SpeculativeConfig {
            k_draft: 1,
            adaptive: false,
        },
        parallel: 2,
        total_ctx: 1024,
        prefill_chunk: 32,
        max_queue: 8,
        session_opts: SessionOptions {
            device: DeviceMode::Cpu,
            threads: Some(1),
            kernel: KernelKind::Scalar,
            ..Default::default()
        },
    })
    .expect("start speculative scheduler");

    let (tx, rx) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    sched
        .submit(GenerationRequest {
            prompt_text: None,
            prompt_tokens: Some(vec![65, 66, 67, 68, 69, 70, 71, 72]),
            max_tokens: 480,
            sampler: SamplerConfig::greedy(),
            stop_sequences: Vec::new(),
            grammar: RequestGrammar::None,
            cancel_flag: Arc::clone(&cancel),
            event_tx: tx,
        })
        .unwrap();

    // Nhận Delta đầu tiên rồi huỷ ngay để chứng minh stream theo từng vòng và huỷ sớm.
    let mut deltas = 0usize;
    let mut saw_done = false;
    let mut saw_error = None;
    let first = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("expected first speculative event");
    match first {
        StreamEvent::Delta(d) => {
            assert!(!d.is_empty());
            deltas += 1;
            cancel.store(true, Ordering::SeqCst);
        }
        StreamEvent::Done { .. } => panic!("received Done before any Delta"),
        StreamEvent::Error(e) => panic!("unexpected error: {e}"),
    }

    // Chờ luồng scheduler dừng slot đã huỷ; không được phát Done sau khi đã huỷ giữa chừng.
    while let Ok(ev) = rx.recv_timeout(Duration::from_millis(150)) {
        match ev {
            StreamEvent::Delta(_) => deltas += 1,
            StreamEvent::Done { .. } => saw_done = true,
            StreamEvent::Error(e) => saw_error = Some(e),
        }
    }

    assert!(deltas >= 1, "expected at least 1 streamed delta");
    assert!(
        deltas < 200,
        "expected early cancel well before max_tokens=480 (deltas={deltas})"
    );
    assert!(saw_error.is_none(), "unexpected error: {saw_error:?}");
    assert!(
        !saw_done,
        "expected cancelled speculative request to abort before Done (deltas={deltas})"
    );

    let idle_deadline = Instant::now() + Duration::from_millis(500);
    while sched.metrics.slots_busy.load(Ordering::Relaxed) != 0 && Instant::now() < idle_deadline {
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        sched.metrics.slots_busy.load(Ordering::Relaxed),
        0,
        "cancelled slot must return to Idle"
    );

    sched.shutdown();
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn speculative_ngram_interleaves_concurrent_slots_without_blocking() {
    use acme_engine::sampler::SamplerConfig;
    use acme_engine::server::scheduler::{
        GenerationRequest, RequestGrammar, SchedulerConfig, SchedulerHandle, StreamEvent,
    };
    use acme_engine::speculative::SpeculativeConfig;
    use std::sync::atomic::AtomicBool;
    use std::sync::{mpsc, Arc, Mutex};

    let tmp = temp_sized_gguf("spec_interleave");
    let sched = SchedulerHandle::start(SchedulerConfig {
        model_path: tmp.clone(),
        model_name: "selftest-spec-par".into(),
        draft_model_path: None,
        draft_ngram: Some(3),
        eagle3_path: None,
        draft_cfg: SpeculativeConfig {
            k_draft: 1,
            adaptive: false,
        },
        parallel: 2,
        total_ctx: 1024,
        prefill_chunk: 32,
        max_queue: 8,
        session_opts: SessionOptions {
            device: DeviceMode::Cpu,
            threads: Some(1),
            kernel: KernelKind::Scalar,
            ..Default::default()
        },
    })
    .expect("start speculative parallel scheduler");

    let (tx_a, rx_a) = mpsc::channel();
    let (tx_b, rx_b) = mpsc::channel();
    for (tx, prompt) in [
        (tx_a, vec![65, 66, 67, 68, 69, 70, 71, 72]),
        (tx_b, vec![66, 67, 68, 69, 70, 71, 72, 73]),
    ] {
        sched
            .submit(GenerationRequest {
                prompt_text: None,
                prompt_tokens: Some(prompt),
                max_tokens: 24,
                sampler: SamplerConfig::greedy(),
                stop_sequences: Vec::new(),
                grammar: RequestGrammar::None,
                cancel_flag: Arc::new(AtomicBool::new(false)),
                event_tx: tx,
            })
            .unwrap();
    }

    let timeline = Arc::new(Mutex::new(Vec::<(char, bool)>::new()));
    let spawn_reader = |tag: char, rx: mpsc::Receiver<StreamEvent>| {
        let tl = Arc::clone(&timeline);
        thread::spawn(move || {
            let mut deltas = 0usize;
            let mut done = false;
            let mut completion = 0usize;
            while let Ok(ev) = rx.recv_timeout(Duration::from_secs(10)) {
                match ev {
                    StreamEvent::Delta(_) => {
                        deltas += 1;
                        tl.lock().unwrap().push((tag, false));
                    }
                    StreamEvent::Done {
                        completion_tokens, ..
                    } => {
                        done = true;
                        completion = completion_tokens;
                        tl.lock().unwrap().push((tag, true));
                        break;
                    }
                    StreamEvent::Error(e) => panic!("slot {tag} error: {e}"),
                }
            }
            (deltas, done, completion)
        })
    };

    let ha = spawn_reader('A', rx_a);
    let hb = spawn_reader('B', rx_b);
    let (a_deltas, a_done, a_completion) = ha.join().expect("reader A panicked");
    let (b_deltas, b_done, b_completion) = hb.join().expect("reader B panicked");

    assert!(
        a_done && b_done,
        "both slots must finish (a={a_done}, b={b_done})"
    );
    assert_eq!(a_completion, 24, "slot A completion_tokens={a_completion}");
    assert_eq!(b_completion, 24, "slot B completion_tokens={b_completion}");
    assert!(
        a_deltas >= 2 && b_deltas >= 2,
        "expected multi-round deltas: a={a_deltas}, b={b_deltas}"
    );

    let events = timeline.lock().unwrap();
    let first_a_delta = events
        .iter()
        .position(|&(t, is_done)| t == 'A' && !is_done)
        .expect("missing A delta");
    let first_b_delta = events
        .iter()
        .position(|&(t, is_done)| t == 'B' && !is_done)
        .expect("missing B delta");
    let a_done_idx = events
        .iter()
        .position(|&(t, is_done)| t == 'A' && is_done)
        .expect("missing A done");
    let b_done_idx = events
        .iter()
        .position(|&(t, is_done)| t == 'B' && is_done)
        .expect("missing B done");

    assert!(
        first_b_delta < a_done_idx && first_a_delta < b_done_idx,
        "expected concurrent speculative slots to interleave: first_a={first_a_delta}, first_b={first_b_delta}, a_done={a_done_idx}, b_done={b_done_idx}"
    );

    sched.shutdown();
    let _ = std::fs::remove_file(&tmp);
}
