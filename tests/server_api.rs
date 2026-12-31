//! Kiểm thử HTTP/1.1 + SSE Server chuẩn OpenAI (`docs/B-v4-spec.md §11.1`).

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use acme_engine::gpu_config::DeviceMode;
use acme_engine::server::guardrail::Guardrail;
use acme_engine::server::sse::StopStreamBuffer;
use acme_engine::server::tools::extract_tool_calls;
use acme_engine::server::{start_server, RunningServer, ServerConfig};
use acme_engine::testkit::write_selftest_gguf;
use acme_engine::{parse_json, JsonValue, SessionOptions};

fn http_send(addr: SocketAddr, req_str: &str) -> (u16, String, String) {
    let mut s = TcpStream::connect(addr).expect("connect test server");
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    s.write_all(req_str.as_bytes()).unwrap();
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

fn http_post_json(
    addr: SocketAddr,
    path: &str,
    auth: Option<&str>,
    body: &str,
) -> (u16, String, String) {
    let auth_hdr = auth
        .map(|k| format!("Authorization: Bearer {k}\r\n"))
        .unwrap_or_default();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n{auth_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    http_send(addr, &req)
}

fn spawn_test_server(
    model_path: PathBuf,
    api_key: Option<&str>,
    max_body: usize,
    max_queue: usize,
    parallel: usize,
    guardrail_path: Option<PathBuf>,
) -> RunningServer {
    let mut cfg = ServerConfig::with_defaults(model_path, "selftest-v4".into());
    cfg.port = 0;
    cfg.parallel = parallel;
    cfg.total_ctx = parallel * 512;
    cfg.prefill_chunk = 32;
    cfg.max_queue = max_queue;
    cfg.max_body_bytes = max_body;
    cfg.api_key = api_key.map(str::to_string);
    cfg.enable_metrics = true;
    cfg.cors_origin = Some("*".into());
    cfg.guardrail_path = guardrail_path;
    cfg.session_opts = SessionOptions {
        device: DeviceMode::Cpu,
        ..Default::default()
    };
    start_server(cfg).unwrap()
}

fn decode_chunked_body(raw_body: &str) -> String {
    let mut out = String::new();
    let mut rest = raw_body;
    while !rest.is_empty() {
        let Some((len_line, after_len)) = rest.split_once("\r\n") else {
            break;
        };
        let Ok(sz) = usize::from_str_radix(len_line.trim(), 16) else {
            break;
        };
        if sz == 0 {
            break;
        }
        if after_len.len() < sz {
            out.push_str(after_len);
            break;
        }
        out.push_str(&after_len[..sz]);
        rest = after_len[sz..]
            .strip_prefix("\r\n")
            .unwrap_or(&after_len[sz..]);
    }
    out
}

#[test]
fn server_openai_endpoints_sse_tools_schema_auth_and_limits() {
    let tmp = std::env::temp_dir().join(format!("mm_v4_srv_{}.gguf", std::process::id()));
    write_selftest_gguf(&tmp).unwrap();

    let mut srv = spawn_test_server(tmp.clone(), Some("secret-token"), 4096, 8, 2, None);
    let addr = srv.addr;

    // 1) GET /health
    let (st, _, body) = http_send(
        addr,
        &format!("GET /health HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(st, 200);
    let jh = parse_json(&body).unwrap();
    assert_eq!(jh.get_str("status"), Some("ok"));
    assert_eq!(jh.get_str("model"), Some("selftest-v4"));
    assert!(jh.get_f64("connections_max").is_some());

    // 2) GET /v1/models (auth required)
    let (st_noauth, _, _) = http_send(
        addr,
        &format!("GET /v1/models HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(st_noauth, 401);

    let (st_models, _, body_models) = http_send(
        addr,
        &format!("GET /v1/models HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer secret-token\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(st_models, 200);
    assert!(body_models.contains("selftest-v4"));

    // 3) POST /v1/chat/completions (non-streaming + json_schema)
    let schema_req = JsonValue::object([
        ("model", JsonValue::String("selftest-v4".into())),
        (
            "messages",
            JsonValue::Array(vec![JsonValue::object([
                ("role", JsonValue::String("user".into())),
                ("content", JsonValue::String("Xin chao".into())),
            ])]),
        ),
        ("max_tokens", JsonValue::Number(64.0)),
        ("temperature", JsonValue::Number(0.5)),
        (
            "response_format",
            JsonValue::object([
                ("type", JsonValue::String("json_schema".into())),
                (
                    "json_schema",
                    JsonValue::object([
                        ("name", JsonValue::String("reply".into())),
                        ("strict", JsonValue::Bool(true)),
                        (
                            "schema",
                            parse_json(
                                r#"{"type":"object","properties":{"ok":{"type":"boolean"},"msg":{"type":"string","maxLength":5}},"required":["ok","msg"],"additionalProperties":false}"#,
                            )
                            .unwrap(),
                        ),
                    ]),
                ),
            ]),
        ),
    ]);
    let (st_chat, _, body_chat) = http_post_json(
        addr,
        "/v1/chat/completions",
        Some("secret-token"),
        &schema_req.to_json_string(),
    );
    assert_eq!(st_chat, 200, "body={body_chat}");
    let jc = parse_json(&body_chat).unwrap();
    let content = jc.get("choices").unwrap().as_array().unwrap()[0]
        .get("message")
        .unwrap()
        .get_str("content")
        .unwrap();
    let parsed_out =
        parse_json(content).expect("content từ json_schema phải parse thành JSON hợp lệ");
    assert!(parsed_out.get_bool("ok").is_some());

    // 4) POST /v1/chat/completions với stream: true (SSE chunked) + stream_options
    let sse_req = JsonValue::object([
        ("model", JsonValue::String("selftest-v4".into())),
        (
            "messages",
            JsonValue::Array(vec![JsonValue::object([
                ("role", JsonValue::String("user".into())),
                ("content", JsonValue::String("Tieng Viet an chay".into())),
            ])]),
        ),
        ("max_tokens", JsonValue::Number(12.0)),
        ("temperature", JsonValue::Number(0.0)),
        ("stream", JsonValue::Bool(true)),
        (
            "stream_options",
            JsonValue::object([("include_usage", JsonValue::Bool(true))]),
        ),
    ]);
    let (st_sse, hdr_sse, raw_sse) = http_post_json(
        addr,
        "/v1/chat/completions",
        Some("secret-token"),
        &sse_req.to_json_string(),
    );
    assert_eq!(st_sse, 200);
    assert!(hdr_sse.to_lowercase().contains("text/event-stream"));
    let decoded_sse = decode_chunked_body(&raw_sse);
    assert!(decoded_sse.contains("data: [DONE]"), "{decoded_sse}");
    assert!(decoded_sse.contains("\"usage\""), "{decoded_sse}");

    // 4b) Streaming SSE tiếng Việt đa byte + cắt chuỗi stop qua HTTP/1.1 chunked thật
    let sse_vi_req = JsonValue::object([
        ("prompt", JsonValue::String("goi y: ".into())),
        ("max_tokens", JsonValue::Number(40.0)),
        ("temperature", JsonValue::Number(0.0)),
        (
            "grammar",
            JsonValue::String("root ::= \"Đậu hũ sốt cà chua! STOP\"".into()),
        ),
        (
            "stop",
            JsonValue::Array(vec![JsonValue::String(" STOP".into())]),
        ),
        ("stream", JsonValue::Bool(true)),
    ]);
    let (st_vi, _, raw_vi) = http_post_json(
        addr,
        "/v1/completions",
        Some("secret-token"),
        &sse_vi_req.to_json_string(),
    );
    assert_eq!(st_vi, 200);
    let decoded_vi = decode_chunked_body(&raw_vi);
    assert!(
        !decoded_vi.contains('\u{FFFD}'),
        "SSE tiếng Việt không được chứa U+FFFD: {decoded_vi}"
    );
    let mut combined_vi = String::new();
    for line in decoded_vi.lines() {
        let Some(payload) = line.strip_prefix("data: ") else {
            continue;
        };
        if payload == "[DONE]" {
            continue;
        }
        if let Ok(chunk_json) = parse_json(payload) {
            if let Some(txt) = chunk_json
                .get("choices")
                .and_then(|c| c.as_array())
                .and_then(|a| a.first())
                .and_then(|c0| c0.get_str("text"))
            {
                combined_vi.push_str(txt);
            }
        }
    }
    assert_eq!(combined_vi, "Đậu hũ sốt cà chua!");

    // 5) POST /v1/chat/completions với tools + tool_choice: required
    let tool_req = JsonValue::object([
        ("model", JsonValue::String("selftest-v4".into())),
        (
            "messages",
            JsonValue::Array(vec![JsonValue::object([
                ("role", JsonValue::String("user".into())),
                ("content", JsonValue::String("Tim mon dau hu".into())),
            ])]),
        ),
        (
            "tools",
            JsonValue::Array(vec![JsonValue::object([
                ("type", JsonValue::String("function".into())),
                (
                    "function",
                    JsonValue::object([
                        ("name", JsonValue::String("search_recipe".into())),
                        ("description", JsonValue::String("Tim mon chay".into())),
                        (
                            "parameters",
                            parse_json(
                                r#"{"type":"object","properties":{"q":{"type":"string","maxLength":5}},"required":["q"],"additionalProperties":false}"#,
                            )
                            .unwrap(),
                        ),
                    ]),
                ),
            ])]),
        ),
        ("tool_choice", JsonValue::String("required".into())),
        ("max_tokens", JsonValue::Number(80.0)),
        ("temperature", JsonValue::Number(0.5)),
    ]);
    let (st_tool, _, body_tool) = http_post_json(
        addr,
        "/v1/chat/completions",
        Some("secret-token"),
        &tool_req.to_json_string(),
    );
    assert_eq!(st_tool, 200, "body_tool={body_tool}");
    let jt = parse_json(&body_tool).unwrap();
    let ch0 = &jt.get("choices").unwrap().as_array().unwrap()[0];
    assert_eq!(ch0.get_str("finish_reason"), Some("tool_calls"));
    let tcs = ch0
        .get("message")
        .unwrap()
        .get("tool_calls")
        .unwrap()
        .as_array()
        .unwrap();
    assert_eq!(
        tcs[0].get("function").unwrap().get_str("name"),
        Some("search_recipe")
    );

    // 6) POST /v1/completions + raw GBNF grammar
    let comp_req = JsonValue::object([
        ("prompt", JsonValue::String("answer=".into())),
        ("max_tokens", JsonValue::Number(16.0)),
        ("temperature", JsonValue::Number(0.0)),
        (
            "grammar",
            JsonValue::String("root ::= \"YES\" | \"NO\"".into()),
        ),
    ]);
    let (st_comp, _, body_comp) = http_post_json(
        addr,
        "/v1/completions",
        Some("secret-token"),
        &comp_req.to_json_string(),
    );
    assert_eq!(st_comp, 200, "body_comp={body_comp}");
    let jcomp = parse_json(&body_comp).unwrap();
    let ctxt = jcomp.get("choices").unwrap().as_array().unwrap()[0]
        .get_str("text")
        .unwrap();
    assert!(ctxt == "YES" || ctxt == "NO", "got `{ctxt}`");

    // 7) Lỗi 400 / 404 / 413
    let (st_bad, _, _) = http_post_json(addr, "/v1/chat/completions", Some("secret-token"), "{bad");
    assert_eq!(st_bad, 400);
    let (st_nf, _, _) = http_send(
        addr,
        &format!("GET /unknown HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(st_nf, 404);
    let big_body = format!("{{\"prompt\":\"{}\"}}", "a".repeat(5000));
    let (st_big, _, _) = http_post_json(addr, "/v1/completions", Some("secret-token"), &big_body);
    assert_eq!(st_big, 413);

    // 8) GET /metrics (Prometheus)
    let (st_m, _, body_m) = http_send(
        addr,
        &format!("GET /metrics HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"),
    );
    assert_eq!(st_m, 200);
    assert!(body_m.contains("acme_requests_total"));
    assert!(body_m.contains("acme_prefix_cache_hits_total"));
    assert!(body_m.contains("acme_ttft_ms_bucket"));
    assert!(body_m.contains("acme_tpot_ms_bucket"));
    assert!(body_m.contains("acme_queue_wait_ms_bucket"));
    assert!(body_m.contains("acme_http_connections_active"));
    assert!(body_m.contains("acme_http_connections_max"));
    assert!(!body_m.contains("minimind_"));

    srv.stop();

    // 9) Kiểm tra 503 queue_full khi `--max-queue 1`
    let mut srv_q = spawn_test_server(tmp.clone(), None, 65536, 1, 1, None);
    let addr_q = srv_q.addr;
    let payload_q = Arc::new(
        JsonValue::object([
            ("prompt", JsonValue::String("a b c d".into())),
            ("max_tokens", JsonValue::Number(60.0)),
            ("temperature", JsonValue::Number(0.0)),
        ])
        .to_json_string(),
    );
    let mut handles = Vec::new();
    for _ in 0..8 {
        let p = Arc::clone(&payload_q);
        handles.push(thread::spawn(move || {
            http_post_json(addr_q, "/v1/completions", None, &p).0
        }));
    }
    let statuses: Vec<u16> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert!(
        statuses.contains(&503) || statuses.iter().all(|&s| s == 200),
        "queue_full statuses={statuses:?}"
    );
    srv_q.stop();

    // 10) Unit checks bổ sung cho SSE StopStreamBuffer UTF-8 + Guardrail + extract_tool_calls
    let mut ssb = StopStreamBuffer::new(vec!["<|im_end|>".into()]);
    let (a1, h1) = ssb.push_text_chunk("Đậu hũ sốt ");
    let (a2, h2) = ssb.push_text_chunk("cà<|im_end|>thừa");
    assert!(!h1 && h2);
    assert_eq!(format!("{a1}{a2}"), "Đậu hũ sốt cà");

    let g = Guardrail::from_json_str(
        r#"[
        {"pattern": "chữa khỏi ung thư", "mode": "block", "message": "Hãy hỏi bác sĩ chuyên khoa."},
        {"pattern": "nhịn ăn", "mode": "append_disclaimer", "message": "Lưu ý: cần tư vấn y tế."}
    ]"#,
    )
    .unwrap();
    assert!(g.apply("Bài thuốc giúp chữa khỏi ung thư").blocked);
    let d = g.apply("Phương pháp nhịn ăn gián đoạn").text;
    assert!(d.contains("Lưu ý: cần tư vấn y tế."));

    let (vis, tc) = extract_tool_calls(
        "OK <tool_call>{\"name\":\"get_nutrition\",\"arguments\":{\"food\":\"tofu\"}}</tool_call>",
    );
    assert_eq!(vis, "OK");
    assert_eq!(tc.len(), 1);
    assert_eq!(tc[0].name, "get_nutrition");

    let _ = std::fs::remove_file(&tmp);
}
