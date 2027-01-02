//! Các endpoint OpenAI-compatible (`/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/metrics`).
//! (`docs/B-v4-spec.md §5.3–5.5`).

use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::error::Result;
use crate::grammar::{compile_json_schema, parse_gbnf};
use crate::json::{parse_json, JsonValue};
use crate::model::SessionOptions;
use crate::sampler::SamplerConfig;
use crate::server::guardrail::Guardrail;
use crate::server::http::{
    constant_time_eq, spawn_accept_loop, unix_timestamp_secs, HttpRequest, HttpResponse,
    HttpServerOptions, DEFAULT_HOST, DEFAULT_HTTP_WORKERS, DEFAULT_KEEP_ALIVE_MAX_REQUESTS,
    DEFAULT_KEEP_ALIVE_TIMEOUT_MS, DEFAULT_MAX_BODY_BYTES, DEFAULT_MAX_CONNECTIONS, DEFAULT_PORT,
    DEFAULT_READ_TIMEOUT_MS, DEFAULT_WRITE_TIMEOUT_MS,
};
use crate::server::log::{RequestLog, ServerLogger};
use crate::server::metrics::ServerMetrics;
use crate::server::scheduler::{
    GenerationRequest, ModelSummary, RequestGrammar, SchedulerConfig, SchedulerHandle, StreamEvent,
    DEFAULT_MAX_QUEUE, DEFAULT_PARALLEL_SLOTS, DEFAULT_PREFILL_CHUNK, DEFAULT_SERVER_CTX,
};
use crate::server::sse::{write_sse_data, write_sse_done, write_sse_headers};
use crate::server::tools::{
    extract_tool_calls, parse_tools_and_choice, render_tools_instruction, ParsedToolCall,
    ToolChoice,
};
use crate::speculative::SpeculativeConfig;
use crate::tokenizer::{render, Message, RenderOptions, Template};

static REQ_SEQ: AtomicU64 = AtomicU64::new(1);
/// `0` = không giới hạn thời gian suy luận mỗi request.
pub const DEFAULT_REQUEST_TIMEOUT_MS: u64 = 0;

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_path: PathBuf,
    pub model_name: String,
    pub draft_model_path: Option<PathBuf>,
    pub draft_ngram: Option<usize>,
    pub eagle3_path: Option<PathBuf>,
    pub draft_cfg: SpeculativeConfig,
    pub parallel: usize,
    pub total_ctx: usize,
    pub prefill_chunk: usize,
    pub max_queue: usize,
    pub max_body_bytes: usize,
    pub read_timeout_ms: u64,
    pub write_timeout_ms: u64,
    pub max_connections: usize,
    pub http_workers: usize,
    pub keep_alive_timeout_ms: u64,
    pub keep_alive_max_requests: usize,
    pub request_timeout_ms: u64,
    pub log_json: bool,
    pub log_sink: Option<Arc<Mutex<Vec<String>>>>,
    pub api_key: Option<String>,
    pub cors_origin: Option<String>,
    pub enable_metrics: bool,
    pub guardrail_path: Option<PathBuf>,
    pub template: Template,
    pub default_max_tokens: Option<usize>,
    pub kv_paged: bool,
    pub session_opts: SessionOptions,
}

impl ServerConfig {
    pub fn with_defaults(model_path: PathBuf, model_name: String) -> Self {
        Self {
            host: DEFAULT_HOST.into(),
            port: DEFAULT_PORT,
            model_path,
            model_name,
            draft_model_path: None,
            draft_ngram: None,
            eagle3_path: None,
            draft_cfg: SpeculativeConfig::default(),
            parallel: DEFAULT_PARALLEL_SLOTS,
            total_ctx: DEFAULT_SERVER_CTX,
            prefill_chunk: DEFAULT_PREFILL_CHUNK,
            max_queue: DEFAULT_MAX_QUEUE,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            read_timeout_ms: DEFAULT_READ_TIMEOUT_MS,
            write_timeout_ms: DEFAULT_WRITE_TIMEOUT_MS,
            max_connections: DEFAULT_MAX_CONNECTIONS,
            http_workers: DEFAULT_HTTP_WORKERS,
            keep_alive_timeout_ms: DEFAULT_KEEP_ALIVE_TIMEOUT_MS,
            keep_alive_max_requests: DEFAULT_KEEP_ALIVE_MAX_REQUESTS,
            request_timeout_ms: DEFAULT_REQUEST_TIMEOUT_MS,
            log_json: false,
            log_sink: None,
            api_key: None,
            cors_origin: None,
            enable_metrics: false,
            guardrail_path: None,
            template: Template::Auto,
            default_max_tokens: None,
            kv_paged: true,
            session_opts: SessionOptions::default(),
        }
    }
}

pub struct RunningServer {
    pub addr: SocketAddr,
    pub summary: ModelSummary,
    pub metrics: Arc<ServerMetrics>,
    pub scheduler: SchedulerHandle,
    shutdown: Arc<AtomicBool>,
    accept_handle: Option<JoinHandle<()>>,
}

impl RunningServer {
    pub fn stop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(h) = self.accept_handle.take() {
            let _ = h.join();
        }
        self.scheduler.shutdown();
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        self.stop();
    }
}

struct SharedRouter {
    sched: SchedulerHandle,
    api_key: Option<String>,
    cors_origin: Option<String>,
    enable_metrics: bool,
    guardrail: Guardrail,
    template: Template,
    default_max_tokens: Option<usize>,
    request_timeout_ms: u64,
    logger: ServerLogger,
}

struct DispatchOutcome {
    status: u16,
    keep_open: bool,
    stream: bool,
    prompt_tokens: Option<usize>,
    completion_tokens: Option<usize>,
    finish_reason: Option<&'static str>,
    error_code: Option<&'static str>,
}

impl DispatchOutcome {
    fn simple(status: u16, keep_open: bool, error_code: Option<&'static str>) -> Self {
        Self {
            status,
            keep_open,
            stream: false,
            prompt_tokens: None,
            completion_tokens: None,
            finish_reason: None,
            error_code,
        }
    }
}

enum RecvErr {
    Timeout,
    Disconnected,
}

fn recv_event_with_deadline(
    ev_rx: &mpsc::Receiver<StreamEvent>,
    deadline: Option<Instant>,
) -> std::result::Result<StreamEvent, RecvErr> {
    match deadline {
        None => ev_rx.recv().map_err(|_| RecvErr::Disconnected),
        Some(dl) => {
            let now = Instant::now();
            if now >= dl {
                return Err(RecvErr::Timeout);
            }
            match ev_rx.recv_timeout(dl.duration_since(now)) {
                Ok(ev) => Ok(ev),
                Err(mpsc::RecvTimeoutError::Timeout) => Err(RecvErr::Timeout),
                Err(mpsc::RecvTimeoutError::Disconnected) => Err(RecvErr::Disconnected),
            }
        }
    }
}

/// Khởi động server nền (non-blocking) trên `host:port` (hỗ trợ `:0` cho test).
pub fn start_server(cfg: ServerConfig) -> Result<RunningServer> {
    let guardrail = match &cfg.guardrail_path {
        Some(p) => Guardrail::from_file(p)?,
        None => Guardrail::default(),
    };
    let sched = SchedulerHandle::start(SchedulerConfig {
        model_path: cfg.model_path,
        model_name: cfg.model_name,
        draft_model_path: cfg.draft_model_path,
        draft_ngram: cfg.draft_ngram,
        eagle3_path: cfg.eagle3_path,
        draft_cfg: cfg.draft_cfg,
        parallel: cfg.parallel,
        total_ctx: cfg.total_ctx,
        prefill_chunk: cfg.prefill_chunk,
        max_queue: cfg.max_queue,
        kv_paged: cfg.kv_paged,
        session_opts: cfg.session_opts,
    })?;

    let summary = sched.summary.clone();
    let resolved_template = cfg.template.resolve(summary.detected_template);
    let metrics = Arc::clone(&sched.metrics);
    let shutdown = Arc::new(AtomicBool::new(false));
    let cors_clone = cfg.cors_origin.clone();
    let logger = ServerLogger::new(cfg.log_json, cfg.log_sink);
    let start_logger = logger.clone();

    let router = Arc::new(SharedRouter {
        sched: sched.clone(),
        api_key: cfg.api_key,
        cors_origin: cfg.cors_origin,
        enable_metrics: cfg.enable_metrics,
        guardrail,
        template: resolved_template,
        default_max_tokens: cfg.default_max_tokens,
        request_timeout_ms: cfg.request_timeout_ms,
        logger,
    });

    let (addr, accept_handle) = spawn_accept_loop(
        HttpServerOptions {
            host: cfg.host,
            port: cfg.port,
            max_body_bytes: cfg.max_body_bytes,
            read_timeout_ms: cfg.read_timeout_ms,
            write_timeout_ms: cfg.write_timeout_ms,
            max_connections: cfg.max_connections,
            http_workers: cfg.http_workers,
            keep_alive_timeout_ms: cfg.keep_alive_timeout_ms,
            keep_alive_max_requests: cfg.keep_alive_max_requests,
            cors_origin: cors_clone,
        },
        Arc::clone(&metrics),
        Arc::clone(&shutdown),
        Arc::new(move |req, stream: &mut TcpStream, ka_hdr| {
            dispatch_request(&router, req, stream, ka_hdr)
        }),
    )?;

    if let Some(raw) = summary.clamped_from_slot_ctx {
        if start_logger.is_enabled() {
            start_logger.log_slot_ctx_clamped(raw, &summary);
        } else {
            eprintln!(
                "[acme-engine serve] cảnh báo: slot_ctx={raw} vượt quá context_length={} của model, tự động hạ xuống {}",
                summary.model_ctx, summary.slot_ctx
            );
        }
    }
    start_logger.log_server_start(
        addr,
        &summary,
        cfg.keep_alive_timeout_ms,
        cfg.request_timeout_ms,
    );

    Ok(RunningServer {
        addr,
        summary,
        metrics,
        scheduler: sched,
        shutdown,
        accept_handle: Some(accept_handle),
    })
}

fn dispatch_request(
    router: &SharedRouter,
    req: HttpRequest,
    stream: &mut TcpStream,
    ka_hdr: Option<(u64, usize)>,
) -> bool {
    let t0 = Instant::now();
    let cors = router.cors_origin.as_deref();
    let seq = REQ_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut request_id = format!("req-{seq}");

    let outcome = if req.method == "OPTIONS" {
        let resp = HttpResponse::text(204, "No Content", "text/plain", String::new());
        let ok = resp.write_to_conn(stream, cors, ka_hdr).is_ok();
        DispatchOutcome::simple(204, ka_hdr.is_some() && ok, None)
    } else if req.path.starts_with("/v1/")
        && router.api_key.as_ref().is_some_and(|secret| {
            let expected = format!("Bearer {secret}");
            !req.header("Authorization")
                .is_some_and(|got| constant_time_eq(got.as_bytes(), expected.as_bytes()))
        })
    {
        let resp = HttpResponse::error_json(
            401,
            "Unauthorized",
            "authentication_error",
            "invalid_api_key",
            "API key không hợp lệ hoặc bị thiếu",
        );
        let ok = resp.write_to_conn(stream, cors, ka_hdr).is_ok();
        DispatchOutcome::simple(401, ka_hdr.is_some() && ok, Some("invalid_api_key"))
    } else {
        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/health") => {
                let m = &router.sched.metrics;
                let body = JsonValue::object([
                    ("status", JsonValue::String("ok".into())),
                    (
                        "model",
                        JsonValue::String(router.sched.summary.model_name.clone()),
                    ),
                    (
                        "device",
                        JsonValue::String(router.sched.summary.device_label.clone()),
                    ),
                    (
                        "slots_total",
                        JsonValue::Number(m.slots_total.load(Ordering::Relaxed) as f64),
                    ),
                    (
                        "slots_busy",
                        JsonValue::Number(m.slots_busy.load(Ordering::Relaxed) as f64),
                    ),
                    (
                        "queue_depth",
                        JsonValue::Number(m.queue_depth.load(Ordering::Relaxed) as f64),
                    ),
                    (
                        "connections_active",
                        JsonValue::Number(m.http_connections_active.load(Ordering::Relaxed) as f64),
                    ),
                    (
                        "connections_max",
                        JsonValue::Number(m.http_connections_max.load(Ordering::Relaxed) as f64),
                    ),
                ]);
                let ok = HttpResponse::json(200, "OK", &body)
                    .write_to_conn(stream, cors, ka_hdr)
                    .is_ok();
                DispatchOutcome::simple(200, ka_hdr.is_some() && ok, None)
            }
            ("GET", "/v1/models") => {
                let body = JsonValue::object([
                    ("object", JsonValue::String("list".into())),
                    (
                        "data",
                        JsonValue::Array(vec![JsonValue::object([
                            (
                                "id",
                                JsonValue::String(router.sched.summary.model_name.clone()),
                            ),
                            ("object", JsonValue::String("model".into())),
                            ("owned_by", JsonValue::String("acme-engine".into())),
                        ])]),
                    ),
                ]);
                let ok = HttpResponse::json(200, "OK", &body)
                    .write_to_conn(stream, cors, ka_hdr)
                    .is_ok();
                DispatchOutcome::simple(200, ka_hdr.is_some() && ok, None)
            }
            ("GET", "/metrics") => {
                if !router.enable_metrics {
                    let resp = HttpResponse::error_json(
                        404,
                        "Not Found",
                        "invalid_request_error",
                        "not_found",
                        "endpoint /metrics đang tắt (bật bằng --metrics)",
                    );
                    let ok = resp.write_to_conn(stream, cors, ka_hdr).is_ok();
                    DispatchOutcome::simple(404, ka_hdr.is_some() && ok, Some("not_found"))
                } else {
                    let txt = router.sched.metrics.render_prometheus();
                    let ok = HttpResponse::text(
                        200,
                        "OK",
                        "text/plain; version=0.0.4; charset=utf-8",
                        txt,
                    )
                    .write_to_conn(stream, cors, ka_hdr)
                    .is_ok();
                    DispatchOutcome::simple(200, ka_hdr.is_some() && ok, None)
                }
            }
            ("POST", "/v1/chat/completions") => {
                request_id = format!("chatcmpl-{seq}");
                handle_chat_completions(router, &req, stream, ka_hdr, &request_id)
            }
            ("POST", "/v1/completions") => {
                request_id = format!("cmpl-{seq}");
                handle_completions(router, &req, stream, ka_hdr, &request_id)
            }
            _ => {
                let resp = HttpResponse::error_json(
                    404,
                    "Not Found",
                    "invalid_request_error",
                    "not_found",
                    &format!("endpoint không tồn tại: {} {}", req.method, req.path),
                );
                let ok = resp.write_to_conn(stream, cors, ka_hdr).is_ok();
                DispatchOutcome::simple(404, ka_hdr.is_some() && ok, Some("not_found"))
            }
        }
    };

    router.logger.log_http_request(&RequestLog {
        request_id: &request_id,
        method: &req.method,
        path: &req.path,
        status: outcome.status,
        stream: outcome.stream,
        keep_alive: outcome.keep_open,
        duration_ms: t0.elapsed().as_millis() as u64,
        prompt_tokens: outcome.prompt_tokens,
        completion_tokens: outcome.completion_tokens,
        finish_reason: outcome.finish_reason,
        error_code: outcome.error_code,
    });
    outcome.keep_open
}

fn parse_body_json(req: &HttpRequest) -> std::result::Result<JsonValue, HttpResponse> {
    let raw_str = std::str::from_utf8(&req.body).map_err(|_| {
        HttpResponse::error_json(
            400,
            "Bad Request",
            "invalid_request_error",
            "invalid_utf8",
            "body không phải UTF-8 hợp lệ",
        )
    })?;
    parse_json(raw_str).map_err(|e| {
        HttpResponse::error_json(
            400,
            "Bad Request",
            "invalid_request_error",
            "invalid_json",
            &e.to_string(),
        )
    })
}

fn check_model_field(
    body: &JsonValue,
    serving_model: &str,
) -> std::result::Result<(), HttpResponse> {
    if let Some(m) = body.get_str("model") {
        if !m.is_empty() && m != "default" && m != serving_model {
            return Err(HttpResponse::error_json(
                404,
                "Not Found",
                "invalid_request_error",
                "model_not_found",
                &format!("model `{m}` không có (đang phục vụ `{serving_model}`)"),
            ));
        }
    }
    Ok(())
}

fn parse_common_sampling(
    body: &JsonValue,
    default_max_tokens: usize,
) -> std::result::Result<(usize, SamplerConfig, Vec<String>, bool, bool), HttpResponse> {
    let bad = |code: &str, msg: String| {
        HttpResponse::error_json(400, "Bad Request", "invalid_request_error", code, &msg)
    };

    let raw_max = body
        .get("max_tokens")
        .filter(|v| !matches!(v, JsonValue::Null))
        .or_else(|| {
            body.get("max_completion_tokens")
                .filter(|v| !matches!(v, JsonValue::Null))
        });
    let max_tokens = match raw_max {
        None => default_max_tokens,
        Some(v) => v
            .as_usize()
            .ok_or_else(|| bad("invalid_max_tokens", "`max_tokens` phải >= 0".into()))?,
    };
    let temperature = match body.get("temperature") {
        None | Some(JsonValue::Null) => 0.8f32,
        Some(v) => {
            let t = v
                .as_f64()
                .ok_or_else(|| bad("invalid_temperature", "`temperature` phải là số".into()))?
                as f32;
            if t < 0.0 || !t.is_finite() {
                return Err(bad("invalid_temperature", "`temperature` phải >= 0".into()));
            }
            t
        }
    };
    let top_k = match body.get("top_k") {
        None | Some(JsonValue::Null) => 40usize,
        Some(v) => v
            .as_usize()
            .ok_or_else(|| bad("invalid_top_k", "`top_k` phải >= 0".into()))?,
    };
    let top_p = match body.get("top_p") {
        None | Some(JsonValue::Null) => 0.9f32,
        Some(v) => v
            .as_f64()
            .ok_or_else(|| bad("invalid_top_p", "`top_p` phải là số".into()))?
            as f32,
    };
    let repeat_penalty = match body.get("repeat_penalty") {
        None | Some(JsonValue::Null) => 1.05f32,
        Some(v) => v.as_f64().ok_or_else(|| {
            bad(
                "invalid_repeat_penalty",
                "`repeat_penalty` phải là số".into(),
            )
        })? as f32,
    };
    let seed = body.get("seed").and_then(JsonValue::as_u64).unwrap_or(42);

    let mut stops = Vec::new();
    match body.get("stop") {
        None | Some(JsonValue::Null) => {}
        Some(JsonValue::String(s)) => {
            if !s.is_empty() {
                stops.push(s.clone());
            }
        }
        Some(JsonValue::Array(arr)) => {
            if arr.len() > 4 {
                return Err(bad("too_many_stops", "`stop` tối đa 4 chuỗi".into()));
            }
            for item in arr {
                let s = item
                    .as_str()
                    .ok_or_else(|| bad("invalid_stop", "phần tử `stop` phải là chuỗi".into()))?;
                if !s.is_empty() {
                    stops.push(s.to_string());
                }
            }
        }
        Some(_) => return Err(bad("invalid_stop", "`stop` phải là chuỗi hoặc mảng".into())),
    }

    let stream = body.get_bool("stream").unwrap_or(false);
    let include_usage = body
        .get("stream_options")
        .and_then(|o| o.get_bool("include_usage"))
        .unwrap_or(false);

    Ok((
        max_tokens,
        SamplerConfig {
            temperature,
            top_k,
            top_p,
            repeat_penalty,
            repeat_last_n: 64,
            seed,
        },
        stops,
        stream,
        include_usage,
    ))
}

fn parse_response_format(body: &JsonValue) -> std::result::Result<RequestGrammar, HttpResponse> {
    let bad = |msg: String| {
        HttpResponse::error_json(
            400,
            "Bad Request",
            "invalid_request_error",
            "invalid_schema",
            &msg,
        )
    };
    let Some(rf) = body.get("response_format") else {
        return Ok(RequestGrammar::None);
    };
    if rf.is_null() {
        return Ok(RequestGrammar::None);
    }
    let kind = rf
        .get_str("type")
        .ok_or_else(|| bad("`response_format` thiếu `type`".into()))?;
    match kind {
        "text" => Ok(RequestGrammar::None),
        "json_object" => Ok(RequestGrammar::JsonObject),
        "json_schema" => {
            let schema_node = rf
                .get("json_schema")
                .and_then(|js| js.get("schema"))
                .ok_or_else(|| bad("`response_format.json_schema` thiếu object `schema`".into()))?;
            let g = compile_json_schema(schema_node).map_err(|e| bad(e.to_string()))?;
            Ok(RequestGrammar::Compiled(g))
        }
        other => Err(bad(format!(
            "`response_format.type` không hỗ trợ: `{other}`"
        ))),
    }
}

fn handle_chat_completions(
    router: &SharedRouter,
    req: &HttpRequest,
    stream_io: &mut TcpStream,
    ka_hdr: Option<(u64, usize)>,
    cmpl_id: &str,
) -> DispatchOutcome {
    let cors = router.cors_origin.as_deref();
    let bad = |code: &str, msg: String| {
        HttpResponse::error_json(400, "Bad Request", "invalid_request_error", code, &msg)
    };

    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(resp) => {
            let st = resp.status;
            let ok = resp.write_to_conn(stream_io, cors, ka_hdr).is_ok();
            return DispatchOutcome::simple(st, ka_hdr.is_some() && ok, Some("invalid_request"));
        }
    };
    if let Err(resp) = check_model_field(&body, &router.sched.summary.model_name) {
        let st = resp.status;
        let ok = resp.write_to_conn(stream_io, cors, ka_hdr).is_ok();
        return DispatchOutcome::simple(st, ka_hdr.is_some() && ok, Some("model_not_found"));
    }

    let raw_msgs = match body.get("messages").and_then(JsonValue::as_array) {
        Some(a) if !a.is_empty() => a,
        _ => {
            let ok = bad(
                "missing_messages",
                "`messages` phải là mảng không rỗng".into(),
            )
            .write_to_conn(stream_io, cors, ka_hdr)
            .is_ok();
            return DispatchOutcome::simple(400, ka_hdr.is_some() && ok, Some("missing_messages"));
        }
    };

    let default_max = router
        .default_max_tokens
        .unwrap_or(router.sched.summary.slot_ctx);
    let (max_tokens, sampler_cfg, stop_sequences, is_stream, include_usage) =
        match parse_common_sampling(&body, default_max) {
            Ok(v) => v,
            Err(resp) => {
                let st = resp.status;
                let ok = resp.write_to_conn(stream_io, cors, ka_hdr).is_ok();
                return DispatchOutcome::simple(
                    st,
                    ka_hdr.is_some() && ok,
                    Some("invalid_sampling"),
                );
            }
        };

    let (tools, tool_choice) = match parse_tools_and_choice(&body) {
        Ok(v) => v,
        Err(e) => {
            let ok = bad("invalid_tools", e.to_string())
                .write_to_conn(stream_io, cors, ka_hdr)
                .is_ok();
            return DispatchOutcome::simple(400, ka_hdr.is_some() && ok, Some("invalid_tools"));
        }
    };

    let mut grammar = match parse_response_format(&body) {
        Ok(g) => g,
        Err(resp) => {
            let st = resp.status;
            let ok = resp.write_to_conn(stream_io, cors, ka_hdr).is_ok();
            return DispatchOutcome::simple(
                st,
                ka_hdr.is_some() && ok,
                Some("invalid_response_format"),
            );
        }
    };

    if matches!(grammar, RequestGrammar::None)
        && !tools.is_empty()
        && !matches!(tool_choice, ToolChoice::None)
    {
        grammar = RequestGrammar::Tools {
            tools: tools.clone(),
            choice: tool_choice.clone(),
        };
    }

    // Dựng ChatML từ messages (+ tool instructions nếu có)
    let mut chat_msgs = Vec::new();
    let tools_doc = if !tools.is_empty() && !matches!(tool_choice, ToolChoice::None) {
        render_tools_instruction(&tools)
    } else {
        String::new()
    };
    let mut injected_tools = false;

    for m in raw_msgs {
        let role = m.get_str("role").unwrap_or("user");
        let content = m.get_str("content").unwrap_or("");
        match role {
            "system" => {
                if !tools_doc.is_empty() && !injected_tools {
                    injected_tools = true;
                    chat_msgs.push(Message::system(format!("{content}\n\n{tools_doc}")));
                } else {
                    chat_msgs.push(Message::system(content));
                }
            }
            "user" => chat_msgs.push(Message::user(content)),
            "assistant" => {
                if let Some(tcs) = m.get("tool_calls").and_then(JsonValue::as_array) {
                    let mut buf = String::from(content);
                    for tc in tcs {
                        if let Some(fn_obj) = tc.get("function") {
                            let name = fn_obj.get_str("name").unwrap_or("");
                            let args_owned;
                            let args = match fn_obj.get("arguments") {
                                Some(JsonValue::String(s)) => s.as_str(),
                                Some(v) => {
                                    args_owned = v.to_json_string();
                                    &args_owned
                                }
                                None => "{}",
                            };
                            buf.push_str("<tool_call>{\"name\":");
                            crate::json::write_json_string(name, &mut buf);
                            buf.push_str(",\"arguments\":");
                            buf.push_str(args);
                            buf.push_str("}</tool_call>");
                        }
                    }
                    chat_msgs.push(Message::assistant(buf));
                } else {
                    chat_msgs.push(Message::assistant(content));
                }
            }
            "tool" => chat_msgs.push(Message::tool(content)),
            other => {
                let ok = bad("invalid_role", format!("role không hợp lệ: `{other}`"))
                    .write_to_conn(stream_io, cors, ka_hdr)
                    .is_ok();
                return DispatchOutcome::simple(400, ka_hdr.is_some() && ok, Some("invalid_role"));
            }
        }
    }
    if !tools_doc.is_empty() && !injected_tools {
        chat_msgs.insert(0, Message::system(tools_doc));
    }

    let prompt_text = render(
        &chat_msgs,
        &RenderOptions {
            template: router.template,
            add_generation_prompt: true,
            bos: router.template.wants_leading_bos(),
            ..Default::default()
        },
    );

    let deadline = (router.request_timeout_ms > 0)
        .then(|| Instant::now() + Duration::from_millis(router.request_timeout_ms));
    let (ev_tx, ev_rx) = mpsc::channel();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    if let Err(e) = router.sched.submit(GenerationRequest {
        prompt_text: Some(prompt_text),
        prompt_tokens: None,
        max_tokens,
        sampler: sampler_cfg,
        stop_sequences,
        grammar,
        cancel_flag: Arc::clone(&cancel_flag),
        deadline,
        event_tx: ev_tx,
    }) {
        let (st, code) = write_submit_error(&e, stream_io, cors);
        return DispatchOutcome::simple(st, false, Some(code));
    }

    let created = unix_timestamp_secs() as f64;
    let model_name = router.sched.summary.model_name.clone();
    let check_tools = !tools.is_empty() && !matches!(tool_choice, ToolChoice::None);

    if is_stream {
        if write_sse_headers(stream_io, cors).is_err() {
            cancel_flag.store(true, Ordering::Relaxed);
            return DispatchOutcome {
                status: 499,
                keep_open: false,
                stream: true,
                prompt_tokens: None,
                completion_tokens: None,
                finish_reason: None,
                error_code: Some("client_disconnected"),
            };
        }
        let first_chunk = make_chat_chunk(
            cmpl_id,
            created,
            &model_name,
            JsonValue::object([("role", JsonValue::String("assistant".into()))]),
            None,
        );
        if write_sse_data(stream_io, &first_chunk.to_json_string()).is_err() {
            cancel_flag.store(true, Ordering::Relaxed);
            return DispatchOutcome {
                status: 499,
                keep_open: false,
                stream: true,
                prompt_tokens: None,
                completion_tokens: None,
                finish_reason: None,
                error_code: Some("client_disconnected"),
            };
        }

        const TRIGGER_TAG: &str = "<tool_call>";
        let mut sse_buf = String::new();
        let mut emitted_bytes = 0usize;
        let mut suppressed_tag = false;
        loop {
            let ev = match recv_event_with_deadline(&ev_rx, deadline) {
                Ok(ev) => ev,
                Err(RecvErr::Timeout) => {
                    cancel_flag.store(true, Ordering::SeqCst);
                    router
                        .sched
                        .metrics
                        .requests_timed_out_total
                        .fetch_add(1, Ordering::Relaxed);
                    write_sse_error(stream_io, "inference_timeout".into());
                    return DispatchOutcome {
                        status: 504,
                        keep_open: false,
                        stream: true,
                        prompt_tokens: None,
                        completion_tokens: None,
                        finish_reason: None,
                        error_code: Some("inference_timeout"),
                    };
                }
                Err(RecvErr::Disconnected) => {
                    return DispatchOutcome {
                        status: 500,
                        keep_open: false,
                        stream: true,
                        prompt_tokens: None,
                        completion_tokens: None,
                        finish_reason: None,
                        error_code: Some("scheduler_disconnected"),
                    };
                }
            };
            match ev {
                StreamEvent::Delta(piece) => {
                    if !check_tools {
                        let chunk = make_chat_chunk(
                            cmpl_id,
                            created,
                            &model_name,
                            JsonValue::object([("content", JsonValue::String(piece))]),
                            None,
                        );
                        if write_sse_data(stream_io, &chunk.to_json_string()).is_err() {
                            cancel_flag.store(true, Ordering::Relaxed);
                            return DispatchOutcome {
                                status: 499,
                                keep_open: false,
                                stream: true,
                                prompt_tokens: None,
                                completion_tokens: None,
                                finish_reason: None,
                                error_code: Some("client_disconnected"),
                            };
                        }
                        continue;
                    }
                    if suppressed_tag {
                        continue;
                    }
                    sse_buf.push_str(&piece);
                    if let Some(pos) = sse_buf[emitted_bytes..].find(TRIGGER_TAG) {
                        let abs = emitted_bytes + pos;
                        if abs > emitted_bytes {
                            let visible = sse_buf[emitted_bytes..abs].to_string();
                            emitted_bytes = abs;
                            let chunk = make_chat_chunk(
                                cmpl_id,
                                created,
                                &model_name,
                                JsonValue::object([("content", JsonValue::String(visible))]),
                                None,
                            );
                            if write_sse_data(stream_io, &chunk.to_json_string()).is_err() {
                                cancel_flag.store(true, Ordering::Relaxed);
                                return DispatchOutcome {
                                    status: 499,
                                    keep_open: false,
                                    stream: true,
                                    prompt_tokens: None,
                                    completion_tokens: None,
                                    finish_reason: None,
                                    error_code: Some("client_disconnected"),
                                };
                            }
                        }
                        suppressed_tag = true;
                        continue;
                    }
                    let safe_end = floor_utf8_boundary(
                        &sse_buf,
                        sse_buf.len().saturating_sub(TRIGGER_TAG.len() - 1),
                    );
                    if safe_end > emitted_bytes {
                        let visible = sse_buf[emitted_bytes..safe_end].to_string();
                        emitted_bytes = safe_end;
                        let chunk = make_chat_chunk(
                            cmpl_id,
                            created,
                            &model_name,
                            JsonValue::object([("content", JsonValue::String(visible))]),
                            None,
                        );
                        if write_sse_data(stream_io, &chunk.to_json_string()).is_err() {
                            cancel_flag.store(true, Ordering::Relaxed);
                            return DispatchOutcome {
                                status: 499,
                                keep_open: false,
                                stream: true,
                                prompt_tokens: None,
                                completion_tokens: None,
                                finish_reason: None,
                                error_code: Some("client_disconnected"),
                            };
                        }
                    }
                }
                StreamEvent::Done {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    raw_text,
                    ..
                } => {
                    if check_tools && !suppressed_tag && emitted_bytes < sse_buf.len() {
                        let tail = sse_buf[emitted_bytes..].to_string();
                        let tail_chunk = make_chat_chunk(
                            cmpl_id,
                            created,
                            &model_name,
                            JsonValue::object([("content", JsonValue::String(tail))]),
                            None,
                        );
                        if write_sse_data(stream_io, &tail_chunk.to_json_string()).is_err() {
                            return DispatchOutcome {
                                status: 499,
                                keep_open: false,
                                stream: true,
                                prompt_tokens: Some(prompt_tokens),
                                completion_tokens: Some(completion_tokens),
                                finish_reason: Some(finish_reason),
                                error_code: Some("client_disconnected"),
                            };
                        }
                    }

                    let guard = router.guardrail.apply(&raw_text);
                    let (final_content, parsed_calls) = if check_tools && !guard.blocked {
                        extract_tool_calls(&guard.text)
                    } else {
                        (guard.text.clone(), Vec::new())
                    };
                    let effective_reason = if !parsed_calls.is_empty() {
                        "tool_calls"
                    } else {
                        finish_reason
                    };

                    let mut delta_entries: Vec<(&str, JsonValue)> = Vec::new();
                    if guard.blocked && !final_content.is_empty() {
                        delta_entries.push(("content", JsonValue::String(final_content)));
                    } else if !parsed_calls.is_empty() {
                        delta_entries
                            .push(("tool_calls", serialize_tool_calls_chunk(&parsed_calls)));
                    } else if guard.text.len() > raw_text.len()
                        && guard.text.is_char_boundary(raw_text.len())
                    {
                        delta_entries.push((
                            "content",
                            JsonValue::String(guard.text[raw_text.len()..].to_string()),
                        ));
                    }

                    let end_chunk = make_chat_chunk(
                        cmpl_id,
                        created,
                        &model_name,
                        JsonValue::object(delta_entries),
                        Some(effective_reason),
                    );
                    if write_sse_data(stream_io, &end_chunk.to_json_string()).is_err() {
                        return DispatchOutcome {
                            status: 499,
                            keep_open: false,
                            stream: true,
                            prompt_tokens: Some(prompt_tokens),
                            completion_tokens: Some(completion_tokens),
                            finish_reason: Some(effective_reason),
                            error_code: Some("client_disconnected"),
                        };
                    }
                    if include_usage {
                        let usage_chunk = JsonValue::object([
                            ("id", JsonValue::String(cmpl_id.to_string())),
                            ("object", JsonValue::String("chat.completion.chunk".into())),
                            ("created", JsonValue::Number(created)),
                            ("model", JsonValue::String(model_name)),
                            ("choices", JsonValue::Array(Vec::new())),
                            ("usage", make_usage_json(prompt_tokens, completion_tokens)),
                        ]);
                        let _ = write_sse_data(stream_io, &usage_chunk.to_json_string());
                    }
                    let _ = write_sse_done(stream_io);
                    return DispatchOutcome {
                        status: 200,
                        keep_open: false,
                        stream: true,
                        prompt_tokens: Some(prompt_tokens),
                        completion_tokens: Some(completion_tokens),
                        finish_reason: Some(effective_reason),
                        error_code: None,
                    };
                }
                StreamEvent::Timeout => {
                    write_sse_error(stream_io, "inference_timeout".into());
                    return DispatchOutcome {
                        status: 504,
                        keep_open: false,
                        stream: true,
                        prompt_tokens: None,
                        completion_tokens: None,
                        finish_reason: None,
                        error_code: Some("inference_timeout"),
                    };
                }
                StreamEvent::Error(msg) => {
                    write_sse_error(stream_io, msg);
                    return DispatchOutcome {
                        status: 500,
                        keep_open: false,
                        stream: true,
                        prompt_tokens: None,
                        completion_tokens: None,
                        finish_reason: None,
                        error_code: Some("generation_error"),
                    };
                }
            }
        }
    }

    // Non-streaming JSON response
    loop {
        let ev = match recv_event_with_deadline(&ev_rx, deadline) {
            Ok(ev) => ev,
            Err(RecvErr::Timeout) => {
                cancel_flag.store(true, Ordering::SeqCst);
                router
                    .sched
                    .metrics
                    .requests_timed_out_total
                    .fetch_add(1, Ordering::Relaxed);
                write_timeout_error(stream_io, cors);
                return DispatchOutcome::simple(504, false, Some("inference_timeout"));
            }
            Err(RecvErr::Disconnected) => {
                return DispatchOutcome::simple(500, false, Some("scheduler_disconnected"));
            }
        };
        match ev {
            StreamEvent::Delta(_) => {}
            StreamEvent::Done {
                finish_reason,
                prompt_tokens,
                completion_tokens,
                raw_text,
                ..
            } => {
                let guard = router.guardrail.apply(&raw_text);
                let (content, calls) = if check_tools && !guard.blocked {
                    extract_tool_calls(&guard.text)
                } else {
                    (guard.text, Vec::new())
                };
                let effective_reason = if !calls.is_empty() {
                    "tool_calls"
                } else {
                    finish_reason
                };

                let mut msg_entries: Vec<(&str, JsonValue)> =
                    vec![("role", JsonValue::String("assistant".into()))];
                if !calls.is_empty() {
                    msg_entries.push((
                        "content",
                        if content.is_empty() {
                            JsonValue::Null
                        } else {
                            JsonValue::String(content)
                        },
                    ));
                    msg_entries.push(("tool_calls", serialize_tool_calls_full(&calls)));
                } else {
                    msg_entries.push(("content", JsonValue::String(content)));
                }

                let resp_val = JsonValue::object([
                    ("id", JsonValue::String(cmpl_id.to_string())),
                    ("object", JsonValue::String("chat.completion".into())),
                    ("created", JsonValue::Number(created)),
                    ("model", JsonValue::String(model_name)),
                    (
                        "choices",
                        JsonValue::Array(vec![JsonValue::object([
                            ("index", JsonValue::Number(0.0)),
                            ("message", JsonValue::object(msg_entries)),
                            ("finish_reason", JsonValue::String(effective_reason.into())),
                        ])]),
                    ),
                    ("usage", make_usage_json(prompt_tokens, completion_tokens)),
                ]);
                let ok = HttpResponse::json(200, "OK", &resp_val)
                    .write_to_conn(stream_io, cors, ka_hdr)
                    .is_ok();
                return DispatchOutcome {
                    status: 200,
                    keep_open: ka_hdr.is_some() && ok,
                    stream: false,
                    prompt_tokens: Some(prompt_tokens),
                    completion_tokens: Some(completion_tokens),
                    finish_reason: Some(effective_reason),
                    error_code: None,
                };
            }
            StreamEvent::Timeout => {
                write_timeout_error(stream_io, cors);
                return DispatchOutcome::simple(504, false, Some("inference_timeout"));
            }
            StreamEvent::Error(msg) => {
                let ok = bad("generation_error", msg)
                    .write_to_conn(stream_io, cors, ka_hdr)
                    .is_ok();
                return DispatchOutcome::simple(
                    400,
                    ka_hdr.is_some() && ok,
                    Some("generation_error"),
                );
            }
        }
    }
}

fn handle_completions(
    router: &SharedRouter,
    req: &HttpRequest,
    stream_io: &mut TcpStream,
    ka_hdr: Option<(u64, usize)>,
    cmpl_id: &str,
) -> DispatchOutcome {
    let cors = router.cors_origin.as_deref();
    let bad = |code: &str, msg: String| {
        HttpResponse::error_json(400, "Bad Request", "invalid_request_error", code, &msg)
    };

    let body = match parse_body_json(req) {
        Ok(b) => b,
        Err(resp) => {
            let st = resp.status;
            let ok = resp.write_to_conn(stream_io, cors, ka_hdr).is_ok();
            return DispatchOutcome::simple(st, ka_hdr.is_some() && ok, Some("invalid_request"));
        }
    };
    if let Err(resp) = check_model_field(&body, &router.sched.summary.model_name) {
        let st = resp.status;
        let ok = resp.write_to_conn(stream_io, cors, ka_hdr).is_ok();
        return DispatchOutcome::simple(st, ka_hdr.is_some() && ok, Some("model_not_found"));
    }

    let prompt_text = match body.get_str("prompt") {
        Some(p) if !p.is_empty() => p.to_string(),
        _ => {
            let ok = bad("missing_prompt", "`prompt` phải là chuỗi không rỗng".into())
                .write_to_conn(stream_io, cors, ka_hdr)
                .is_ok();
            return DispatchOutcome::simple(400, ka_hdr.is_some() && ok, Some("missing_prompt"));
        }
    };

    let default_max = router
        .default_max_tokens
        .unwrap_or(router.sched.summary.slot_ctx);
    let (max_tokens, sampler_cfg, stop_sequences, is_stream, include_usage) =
        match parse_common_sampling(&body, default_max) {
            Ok(v) => v,
            Err(resp) => {
                let st = resp.status;
                let ok = resp.write_to_conn(stream_io, cors, ka_hdr).is_ok();
                return DispatchOutcome::simple(
                    st,
                    ka_hdr.is_some() && ok,
                    Some("invalid_sampling"),
                );
            }
        };

    let grammar = if let Some(g_src) = body.get_str("grammar") {
        match parse_gbnf(g_src) {
            Ok(g) => RequestGrammar::Compiled(g),
            Err(e) => {
                let ok = bad("invalid_grammar", e.to_string())
                    .write_to_conn(stream_io, cors, ka_hdr)
                    .is_ok();
                return DispatchOutcome::simple(
                    400,
                    ka_hdr.is_some() && ok,
                    Some("invalid_grammar"),
                );
            }
        }
    } else {
        match parse_response_format(&body) {
            Ok(g) => g,
            Err(resp) => {
                let st = resp.status;
                let ok = resp.write_to_conn(stream_io, cors, ka_hdr).is_ok();
                return DispatchOutcome::simple(
                    st,
                    ka_hdr.is_some() && ok,
                    Some("invalid_response_format"),
                );
            }
        }
    };

    let deadline = (router.request_timeout_ms > 0)
        .then(|| Instant::now() + Duration::from_millis(router.request_timeout_ms));
    let (ev_tx, ev_rx) = mpsc::channel();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    if let Err(e) = router.sched.submit(GenerationRequest {
        prompt_text: Some(prompt_text),
        prompt_tokens: None,
        max_tokens,
        sampler: sampler_cfg,
        stop_sequences,
        grammar,
        cancel_flag: Arc::clone(&cancel_flag),
        deadline,
        event_tx: ev_tx,
    }) {
        let (st, code) = write_submit_error(&e, stream_io, cors);
        return DispatchOutcome::simple(st, false, Some(code));
    }

    let created = unix_timestamp_secs() as f64;
    let model_name = router.sched.summary.model_name.clone();

    if is_stream {
        if write_sse_headers(stream_io, cors).is_err() {
            cancel_flag.store(true, Ordering::Relaxed);
            return DispatchOutcome {
                status: 499,
                keep_open: false,
                stream: true,
                prompt_tokens: None,
                completion_tokens: None,
                finish_reason: None,
                error_code: Some("client_disconnected"),
            };
        }
        loop {
            let ev = match recv_event_with_deadline(&ev_rx, deadline) {
                Ok(ev) => ev,
                Err(RecvErr::Timeout) => {
                    cancel_flag.store(true, Ordering::SeqCst);
                    router
                        .sched
                        .metrics
                        .requests_timed_out_total
                        .fetch_add(1, Ordering::Relaxed);
                    write_sse_error(stream_io, "inference_timeout".into());
                    return DispatchOutcome {
                        status: 504,
                        keep_open: false,
                        stream: true,
                        prompt_tokens: None,
                        completion_tokens: None,
                        finish_reason: None,
                        error_code: Some("inference_timeout"),
                    };
                }
                Err(RecvErr::Disconnected) => {
                    return DispatchOutcome {
                        status: 500,
                        keep_open: false,
                        stream: true,
                        prompt_tokens: None,
                        completion_tokens: None,
                        finish_reason: None,
                        error_code: Some("scheduler_disconnected"),
                    };
                }
            };
            match ev {
                StreamEvent::Delta(piece) => {
                    let chunk = JsonValue::object([
                        ("id", JsonValue::String(cmpl_id.to_string())),
                        ("object", JsonValue::String("text_completion".into())),
                        ("created", JsonValue::Number(created)),
                        ("model", JsonValue::String(model_name.clone())),
                        (
                            "choices",
                            JsonValue::Array(vec![JsonValue::object([
                                ("index", JsonValue::Number(0.0)),
                                ("text", JsonValue::String(piece)),
                                ("finish_reason", JsonValue::Null),
                            ])]),
                        ),
                    ]);
                    if write_sse_data(stream_io, &chunk.to_json_string()).is_err() {
                        cancel_flag.store(true, Ordering::Relaxed);
                        return DispatchOutcome {
                            status: 499,
                            keep_open: false,
                            stream: true,
                            prompt_tokens: None,
                            completion_tokens: None,
                            finish_reason: None,
                            error_code: Some("client_disconnected"),
                        };
                    }
                }
                StreamEvent::Done {
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                    raw_text,
                    ..
                } => {
                    let guard = router.guardrail.apply(&raw_text);
                    let tail_text = if guard.blocked {
                        guard.text
                    } else if guard.text.len() > raw_text.len()
                        && guard.text.is_char_boundary(raw_text.len())
                    {
                        guard.text[raw_text.len()..].to_string()
                    } else {
                        String::new()
                    };
                    let mut entries: Vec<(&str, JsonValue)> = vec![
                        ("id", JsonValue::String(cmpl_id.to_string())),
                        ("object", JsonValue::String("text_completion".into())),
                        ("created", JsonValue::Number(created)),
                        ("model", JsonValue::String(model_name)),
                        (
                            "choices",
                            JsonValue::Array(vec![JsonValue::object([
                                ("index", JsonValue::Number(0.0)),
                                ("text", JsonValue::String(tail_text)),
                                ("finish_reason", JsonValue::String(finish_reason.into())),
                            ])]),
                        ),
                    ];
                    if include_usage {
                        entries.push(("usage", make_usage_json(prompt_tokens, completion_tokens)));
                    }
                    let _ = write_sse_data(stream_io, &JsonValue::object(entries).to_json_string());
                    let _ = write_sse_done(stream_io);
                    return DispatchOutcome {
                        status: 200,
                        keep_open: false,
                        stream: true,
                        prompt_tokens: Some(prompt_tokens),
                        completion_tokens: Some(completion_tokens),
                        finish_reason: Some(finish_reason),
                        error_code: None,
                    };
                }
                StreamEvent::Timeout => {
                    write_sse_error(stream_io, "inference_timeout".into());
                    return DispatchOutcome {
                        status: 504,
                        keep_open: false,
                        stream: true,
                        prompt_tokens: None,
                        completion_tokens: None,
                        finish_reason: None,
                        error_code: Some("inference_timeout"),
                    };
                }
                StreamEvent::Error(msg) => {
                    write_sse_error(stream_io, msg);
                    return DispatchOutcome {
                        status: 500,
                        keep_open: false,
                        stream: true,
                        prompt_tokens: None,
                        completion_tokens: None,
                        finish_reason: None,
                        error_code: Some("generation_error"),
                    };
                }
            }
        }
    }

    loop {
        let ev = match recv_event_with_deadline(&ev_rx, deadline) {
            Ok(ev) => ev,
            Err(RecvErr::Timeout) => {
                cancel_flag.store(true, Ordering::SeqCst);
                router
                    .sched
                    .metrics
                    .requests_timed_out_total
                    .fetch_add(1, Ordering::Relaxed);
                write_timeout_error(stream_io, cors);
                return DispatchOutcome::simple(504, false, Some("inference_timeout"));
            }
            Err(RecvErr::Disconnected) => {
                return DispatchOutcome::simple(500, false, Some("scheduler_disconnected"));
            }
        };
        match ev {
            StreamEvent::Delta(_) => {}
            StreamEvent::Done {
                finish_reason,
                prompt_tokens,
                completion_tokens,
                raw_text,
                ..
            } => {
                let guard = router.guardrail.apply(&raw_text);
                let resp_val = JsonValue::object([
                    ("id", JsonValue::String(cmpl_id.to_string())),
                    ("object", JsonValue::String("text_completion".into())),
                    ("created", JsonValue::Number(created)),
                    ("model", JsonValue::String(model_name)),
                    (
                        "choices",
                        JsonValue::Array(vec![JsonValue::object([
                            ("index", JsonValue::Number(0.0)),
                            ("text", JsonValue::String(guard.text)),
                            ("finish_reason", JsonValue::String(finish_reason.into())),
                        ])]),
                    ),
                    ("usage", make_usage_json(prompt_tokens, completion_tokens)),
                ]);
                let ok = HttpResponse::json(200, "OK", &resp_val)
                    .write_to_conn(stream_io, cors, ka_hdr)
                    .is_ok();
                return DispatchOutcome {
                    status: 200,
                    keep_open: ka_hdr.is_some() && ok,
                    stream: false,
                    prompt_tokens: Some(prompt_tokens),
                    completion_tokens: Some(completion_tokens),
                    finish_reason: Some(finish_reason),
                    error_code: None,
                };
            }
            StreamEvent::Timeout => {
                write_timeout_error(stream_io, cors);
                return DispatchOutcome::simple(504, false, Some("inference_timeout"));
            }
            StreamEvent::Error(msg) => {
                let ok = bad("generation_error", msg)
                    .write_to_conn(stream_io, cors, ka_hdr)
                    .is_ok();
                return DispatchOutcome::simple(
                    400,
                    ka_hdr.is_some() && ok,
                    Some("generation_error"),
                );
            }
        }
    }
}

fn floor_utf8_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn make_usage_json(prompt_tokens: usize, completion_tokens: usize) -> JsonValue {
    JsonValue::object([
        ("prompt_tokens", JsonValue::Number(prompt_tokens as f64)),
        (
            "completion_tokens",
            JsonValue::Number(completion_tokens as f64),
        ),
        (
            "total_tokens",
            JsonValue::Number((prompt_tokens + completion_tokens) as f64),
        ),
    ])
}

fn make_chat_chunk(
    id: &str,
    created: f64,
    model: &str,
    delta: JsonValue,
    finish_reason: Option<&str>,
) -> JsonValue {
    JsonValue::object([
        ("id", JsonValue::String(id.to_string())),
        ("object", JsonValue::String("chat.completion.chunk".into())),
        ("created", JsonValue::Number(created)),
        ("model", JsonValue::String(model.to_string())),
        (
            "choices",
            JsonValue::Array(vec![JsonValue::object([
                ("index", JsonValue::Number(0.0)),
                ("delta", delta),
                (
                    "finish_reason",
                    finish_reason
                        .map(|r| JsonValue::String(r.to_string()))
                        .unwrap_or(JsonValue::Null),
                ),
            ])]),
        ),
    ])
}

fn write_submit_error(
    e: &crate::error::AppError,
    stream_io: &mut TcpStream,
    cors: Option<&str>,
) -> (u16, &'static str) {
    let (resp, status, code) = if e.to_string().contains("queue_full") {
        (
            HttpResponse::error_json(
                503,
                "Service Unavailable",
                "server_busy",
                "queue_full",
                "hàng đợi yêu cầu đã đầy",
            )
            .with_retry_after(1),
            503,
            "queue_full",
        )
    } else {
        (
            HttpResponse::error_json(
                500,
                "Internal Server Error",
                "server_error",
                "scheduler_error",
                &e.to_string(),
            ),
            500,
            "scheduler_error",
        )
    };
    let _ = resp.write_to(stream_io, cors);
    (status, code)
}

fn write_timeout_error(stream_io: &mut TcpStream, cors: Option<&str>) {
    let resp = HttpResponse::error_json(
        504,
        "Gateway Timeout",
        "timeout_error",
        "inference_timeout",
        "quá thời gian suy luận cho request",
    );
    let _ = resp.write_to(stream_io, cors);
}

fn write_sse_error(stream_io: &mut TcpStream, msg: String) {
    let err_obj = JsonValue::object([(
        "error",
        JsonValue::object([("message", JsonValue::String(msg))]),
    )]);
    let _ = write_sse_data(stream_io, &err_obj.to_json_string());
    let _ = write_sse_done(stream_io);
}

fn serialize_tool_calls_full(calls: &[ParsedToolCall]) -> JsonValue {
    JsonValue::Array(
        calls
            .iter()
            .map(|c| {
                JsonValue::object([
                    ("id", JsonValue::String(c.id.clone())),
                    ("type", JsonValue::String("function".into())),
                    (
                        "function",
                        JsonValue::object([
                            ("name", JsonValue::String(c.name.clone())),
                            ("arguments", JsonValue::String(c.arguments.clone())),
                        ]),
                    ),
                ])
            })
            .collect(),
    )
}

fn serialize_tool_calls_chunk(calls: &[ParsedToolCall]) -> JsonValue {
    JsonValue::Array(
        calls
            .iter()
            .enumerate()
            .map(|(idx, c)| {
                JsonValue::object([
                    ("index", JsonValue::Number(idx as f64)),
                    ("id", JsonValue::String(c.id.clone())),
                    ("type", JsonValue::String("function".into())),
                    (
                        "function",
                        JsonValue::object([
                            ("name", JsonValue::String(c.name.clone())),
                            ("arguments", JsonValue::String(c.arguments.clone())),
                        ]),
                    ),
                ])
            })
            .collect(),
    )
}
