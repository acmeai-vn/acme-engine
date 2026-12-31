//! Kiểm thử tăng cường bảo mật, bounded HTTP worker pool, Prometheus histogram và fuzz parser.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};

use acme_engine::gguf::GgufFile;
use acme_engine::gpu_config::DeviceMode;
use acme_engine::server::{start_server, RunningServer, ServerConfig};
use acme_engine::testkit::write_selftest_gguf;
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
        resp_txt.starts_with("HTTP/1.1 400"),
        "slow client expected 400 timeout, got: {resp_txt}"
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
