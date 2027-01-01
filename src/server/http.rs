//! Tầng HTTP/1.1 thuần `std::net` với bounded worker pool & admission control (0 `tokio`/`hyper`/`unsafe`).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::error::{AppError, Result};
use crate::json::{write_json_string, JsonValue};
use crate::server::metrics::ServerMetrics;

pub const DEFAULT_HOST: &str = "127.0.0.1";
pub const DEFAULT_PORT: u16 = 8080;
pub const MAX_HEADER_BYTES: usize = 32 * 1024;
pub const DEFAULT_MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
pub const DEFAULT_READ_TIMEOUT_MS: u64 = 10_000;
pub const DEFAULT_WRITE_TIMEOUT_MS: u64 = 30_000;
pub const DEFAULT_MAX_CONNECTIONS: usize = 64;
/// `0` = tự chọn theo `max_connections.clamp(4, 64)`.
pub const DEFAULT_HTTP_WORKERS: usize = 0;

#[derive(Debug, Clone)]
pub struct HttpServerOptions {
    pub host: String,
    pub port: u16,
    pub max_body_bytes: usize,
    pub read_timeout_ms: u64,
    pub write_timeout_ms: u64,
    pub max_connections: usize,
    pub http_workers: usize,
    pub cors_origin: Option<String>,
}

#[derive(Debug)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpRequest {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

pub struct HttpResponse {
    pub status: u16,
    pub reason: &'static str,
    pub content_type: &'static str,
    pub retry_after: Option<u32>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn json(status: u16, reason: &'static str, val: &JsonValue) -> Self {
        Self {
            status,
            reason,
            content_type: "application/json; charset=utf-8",
            retry_after: None,
            body: val.to_json_string().into_bytes(),
        }
    }

    pub fn text(
        status: u16,
        reason: &'static str,
        content_type: &'static str,
        body: String,
    ) -> Self {
        Self {
            status,
            reason,
            content_type,
            retry_after: None,
            body: body.into_bytes(),
        }
    }

    pub fn error_json(
        status: u16,
        reason: &'static str,
        err_type: &str,
        code: &str,
        msg: &str,
    ) -> Self {
        let mut s = String::from("{\"error\":{\"message\":");
        write_json_string(msg, &mut s);
        s.push_str(",\"type\":");
        write_json_string(err_type, &mut s);
        s.push_str(",\"code\":");
        write_json_string(code, &mut s);
        s.push_str("}}");
        Self {
            status,
            reason,
            content_type: "application/json; charset=utf-8",
            retry_after: None,
            body: s.into_bytes(),
        }
    }

    pub fn with_retry_after(mut self, secs: u32) -> Self {
        self.retry_after = Some(secs);
        self
    }

    pub fn write_to<W: Write>(&self, w: &mut W, cors_origin: Option<&str>) -> std::io::Result<()> {
        let mut buf = Vec::with_capacity(256 + self.body.len());
        write!(
            &mut buf,
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n",
            self.status,
            self.reason,
            self.content_type,
            self.body.len()
        )?;
        if let Some(sec) = self.retry_after {
            write!(&mut buf, "Retry-After: {sec}\r\n")?;
        }
        if let Some(origin) = cors_origin {
            write!(&mut buf, "Access-Control-Allow-Origin: {origin}\r\n")?;
            write!(
                &mut buf,
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            )?;
        }
        buf.extend_from_slice(b"\r\n");
        buf.extend_from_slice(&self.body);
        w.write_all(&buf)?;
        w.flush()
    }
}

/// So sánh hằng thời gian để chống side-channel timing attack trên `--api-key`.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

pub fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::ZERO)
        .as_secs()
}

fn timeout_response() -> HttpResponse {
    HttpResponse::error_json(
        408,
        "Request Timeout",
        "invalid_request_error",
        "request_timeout",
        "quá thời gian đọc HTTP request",
    )
}

fn set_remaining_read_timeout(
    stream: &TcpStream,
    deadline: Instant,
) -> std::result::Result<(), HttpResponse> {
    let now = Instant::now();
    if now >= deadline {
        return Err(timeout_response());
    }
    let rem = deadline.duration_since(now).max(Duration::from_millis(1));
    let _ = stream.set_read_timeout(Some(rem));
    Ok(())
}

enum ReadLineErr {
    TooLarge,
    Timeout,
    Io(String),
}

pub fn read_http_request(
    stream: &mut TcpStream,
    max_body_bytes: usize,
    read_timeout_ms: u64,
) -> std::result::Result<HttpRequest, HttpResponse> {
    let deadline = Instant::now() + Duration::from_millis(read_timeout_ms.max(100));
    let _ = stream.set_nonblocking(false);
    set_remaining_read_timeout(stream, deadline)?;

    let cloned = stream.try_clone().map_err(|e| {
        HttpResponse::error_json(
            500,
            "Internal Server Error",
            "server_error",
            "io_error",
            &e.to_string(),
        )
    })?;
    let mut reader = BufReader::new(cloned);
    let mut line_buf: Vec<u8> = Vec::with_capacity(256);
    let mut total_header_bytes = 0usize;

    let n0 =
        read_bounded_line(&mut reader, &mut line_buf, MAX_HEADER_BYTES, deadline).map_err(|e| {
            match e {
                ReadLineErr::Timeout => timeout_response(),
                ReadLineErr::TooLarge => HttpResponse::error_json(
                    400,
                    "Bad Request",
                    "invalid_request_error",
                    "header_too_large",
                    "request line quá dài",
                ),
                ReadLineErr::Io(msg) => HttpResponse::error_json(
                    400,
                    "Bad Request",
                    "invalid_request_error",
                    "read_error",
                    &format!("lỗi đọc request: {msg}"),
                ),
            }
        })?;
    if n0 == 0 {
        return Err(HttpResponse::error_json(
            400,
            "Bad Request",
            "invalid_request_error",
            "empty_request",
            "empty request",
        ));
    }
    total_header_bytes += n0;

    let request_line = std::str::from_utf8(&line_buf).map_err(|_| {
        HttpResponse::error_json(
            400,
            "Bad Request",
            "invalid_request_error",
            "malformed_request_line",
            "request line không phải UTF-8",
        )
    })?;
    let mut parts = request_line
        .trim_end_matches(['\r', '\n'])
        .split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let raw_target = parts.next().unwrap_or("").to_string();
    let version = parts.next().unwrap_or("");
    let path = raw_target.split('?').next().unwrap_or("").to_string();

    if method.is_empty()
        || path.is_empty()
        || !version.starts_with("HTTP/1.")
        || parts.next().is_some()
    {
        return Err(HttpResponse::error_json(
            400,
            "Bad Request",
            "invalid_request_error",
            "malformed_request_line",
            "request line HTTP/1.1 không hợp lệ",
        ));
    }

    let mut headers = Vec::new();
    let mut content_length = 0usize;
    let mut seen_content_length = false;
    let mut seen_transfer_encoding = false;
    loop {
        let remain = MAX_HEADER_BYTES.saturating_sub(total_header_bytes);
        if remain == 0 {
            return Err(HttpResponse::error_json(
                400,
                "Bad Request",
                "invalid_request_error",
                "header_too_large",
                "tổng kích thước HTTP header vượt 32 KiB",
            ));
        }
        let n = read_bounded_line(&mut reader, &mut line_buf, remain, deadline).map_err(
            |e| match e {
                ReadLineErr::Timeout => timeout_response(),
                ReadLineErr::TooLarge => HttpResponse::error_json(
                    400,
                    "Bad Request",
                    "invalid_request_error",
                    "header_too_large",
                    "tổng kích thước HTTP header vượt 32 KiB",
                ),
                ReadLineErr::Io(msg) => HttpResponse::error_json(
                    400,
                    "Bad Request",
                    "invalid_request_error",
                    "read_header_error",
                    &format!("lỗi đọc header: {msg}"),
                ),
            },
        )?;
        if n == 0 {
            break;
        }
        total_header_bytes += n;
        let line = std::str::from_utf8(&line_buf).map_err(|_| {
            HttpResponse::error_json(
                400,
                "Bad Request",
                "invalid_request_error",
                "bad_header_encoding",
                "HTTP header không phải UTF-8",
            )
        })?;
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim().to_string();
            let val = v.trim().to_string();
            if key.eq_ignore_ascii_case("Transfer-Encoding") {
                seen_transfer_encoding = true;
            } else if key.eq_ignore_ascii_case("Content-Length") {
                if seen_content_length {
                    return Err(HttpResponse::error_json(
                        400,
                        "Bad Request",
                        "invalid_request_error",
                        "duplicate_content_length",
                        "trùng lặp Content-Length header",
                    ));
                }
                seen_content_length = true;
                content_length = val.parse::<usize>().map_err(|_| {
                    HttpResponse::error_json(
                        400,
                        "Bad Request",
                        "invalid_request_error",
                        "bad_content_length",
                        "Content-Length không hợp lệ",
                    )
                })?;
                if content_length > max_body_bytes {
                    return Err(HttpResponse::error_json(
                        413,
                        "Payload Too Large",
                        "invalid_request_error",
                        "payload_too_large",
                        &format!("body {content_length} byte vượt giới hạn {max_body_bytes} byte"),
                    ));
                }
            }
            headers.push((key, val));
        }
    }

    if seen_transfer_encoding && seen_content_length {
        return Err(HttpResponse::error_json(
            400,
            "Bad Request",
            "invalid_request_error",
            "ambiguous_body_length",
            "không chấp nhận đồng thời Transfer-Encoding và Content-Length",
        ));
    }
    if seen_transfer_encoding {
        return Err(HttpResponse::error_json(
            501,
            "Not Implemented",
            "invalid_request_error",
            "unsupported_transfer_encoding",
            "chưa hỗ trợ Transfer-Encoding cho request body",
        ));
    }

    let mut body = vec![0u8; content_length];
    let mut read_bytes = 0usize;
    while read_bytes < content_length {
        set_remaining_read_timeout(reader.get_ref(), deadline)?;
        match reader.read(&mut body[read_bytes..]) {
            Ok(0) => {
                return Err(HttpResponse::error_json(
                    400,
                    "Bad Request",
                    "invalid_request_error",
                    "incomplete_body",
                    "không đọc đủ body JSON: unexpected EOF",
                ));
            }
            Ok(n) => read_bytes += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                ) || Instant::now() >= deadline =>
            {
                return Err(timeout_response());
            }
            Err(e) => {
                return Err(HttpResponse::error_json(
                    400,
                    "Bad Request",
                    "invalid_request_error",
                    "incomplete_body",
                    &format!("không đọc đủ body JSON: {e}"),
                ));
            }
        }
    }

    Ok(HttpRequest {
        method,
        path,
        headers,
        body,
    })
}

/// Đọc tối đa 1 dòng kết thúc bởi `\n` hoặc EOF, giới hạn cứng `max_bytes` và tổng `deadline` chống Slowloris.
fn read_bounded_line(
    reader: &mut BufReader<TcpStream>,
    buf: &mut Vec<u8>,
    max_bytes: usize,
    deadline: Instant,
) -> std::result::Result<usize, ReadLineErr> {
    buf.clear();
    loop {
        let now = Instant::now();
        if now >= deadline {
            return Err(ReadLineErr::Timeout);
        }
        let rem = deadline.duration_since(now).max(Duration::from_millis(1));
        let _ = reader.get_ref().set_read_timeout(Some(rem));
        let avail = match reader.fill_buf() {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
                ) || Instant::now() >= deadline =>
            {
                return Err(ReadLineErr::Timeout);
            }
            Err(e) => return Err(ReadLineErr::Io(e.to_string())),
        };
        if avail.is_empty() {
            return Ok(buf.len());
        }
        let consume_len = match avail.iter().position(|&b| b == b'\n') {
            Some(pos) => pos + 1,
            None => avail.len(),
        };
        if buf.len().saturating_add(consume_len) > max_bytes {
            return Err(ReadLineErr::TooLarge);
        }
        buf.extend_from_slice(&avail[..consume_len]);
        let found_nl = consume_len <= avail.len() && avail[consume_len - 1] == b'\n';
        reader.consume(consume_len);
        if found_nl {
            return Ok(buf.len());
        }
    }
}

/// Đóng êm kết nối lỗi sớm theo RFC 7230 §6.6 để tránh Linux gửi TCP `RST` khi còn byte chưa đọc.
fn finish_error_response(stream: &mut TcpStream) {
    let _ = stream.shutdown(std::net::Shutdown::Write);
    let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
    let mut discard = [0u8; 4096];
    let mut drained = 0usize;
    while drained < 64 * 1024 {
        match stream.read(&mut discard) {
            Ok(0) | Err(_) => break,
            Ok(n) => drained += n,
        }
    }
}

struct ConnGuard {
    active: Arc<AtomicUsize>,
    metrics: Arc<ServerMetrics>,
}

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::AcqRel);
        self.metrics
            .http_connections_active
            .fetch_sub(1, Ordering::Relaxed);
    }
}

/// Khởi chạy vòng lặp `TcpListener` trên luồng nền với **bounded worker pool** & admission control.
pub fn spawn_accept_loop<F>(
    opts: HttpServerOptions,
    metrics: Arc<ServerMetrics>,
    shutdown: Arc<AtomicBool>,
    handler: Arc<F>,
) -> Result<(SocketAddr, JoinHandle<()>)>
where
    F: Fn(HttpRequest, TcpStream) + Send + Sync + 'static,
{
    if opts.max_connections == 0 {
        return Err(AppError::Server("--max-connections phải >= 1".into()));
    }
    let max_connections = opts.max_connections;
    let worker_count = if opts.http_workers == 0 {
        max_connections.clamp(4, 64)
    } else {
        opts.http_workers.clamp(1, max_connections)
    };
    metrics
        .http_connections_max
        .store(max_connections as u64, Ordering::Relaxed);

    let bind_addr = format!("{}:{}", opts.host, opts.port);
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| AppError::Server(format!("không bind được `{bind_addr}`: {e}")))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| AppError::Server(format!("local_addr: {e}")))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| AppError::Server(format!("set_nonblocking: {e}")))?;

    let (tx, rx) = mpsc::sync_channel::<(TcpStream, ConnGuard)>(max_connections);
    let shared_rx = Arc::new(Mutex::new(rx));
    let active = Arc::new(AtomicUsize::new(0));
    let write_timeout = Some(Duration::from_millis(opts.write_timeout_ms.max(100)));
    let max_body_bytes = opts.max_body_bytes;
    let read_timeout_ms = opts.read_timeout_ms;
    let cors_origin = opts.cors_origin;

    let mut workers = Vec::with_capacity(worker_count);
    for idx in 0..worker_count {
        let rx_w = Arc::clone(&shared_rx);
        let handler_w = Arc::clone(&handler);
        let cors_w = cors_origin.clone();
        let w = thread::Builder::new()
            .name(format!("acme-http-worker-{idx}"))
            .spawn(move || loop {
                let item = match rx_w.lock() {
                    Ok(guard) => guard.recv().ok(),
                    Err(_) => None,
                };
                let Some((mut stream, _conn_guard)) = item else {
                    break;
                };
                let _ = stream.set_write_timeout(write_timeout);
                match read_http_request(&mut stream, max_body_bytes, read_timeout_ms) {
                    Ok(req) => handler_w(req, stream),
                    Err(resp) => {
                        let _ = resp.write_to(&mut stream, cors_w.as_deref());
                        finish_error_response(&mut stream);
                    }
                }
            })
            .map_err(|e| AppError::Server(format!("không tạo được HTTP worker {idx}: {e}")))?;
        workers.push(w);
    }

    let handle = thread::Builder::new()
        .name("acme-http-accept".into())
        .spawn(move || {
            let reject_overloaded = |mut stream: TcpStream, m: &ServerMetrics| {
                m.http_connections_rejected_total
                    .fetch_add(1, Ordering::Relaxed);
                let _ = stream.set_write_timeout(Some(Duration::from_millis(250)));
                let resp = HttpResponse::error_json(
                    503,
                    "Service Unavailable",
                    "server_busy",
                    "server_overloaded",
                    "đã đạt giới hạn kết nối HTTP đồng thời",
                )
                .with_retry_after(1);
                let _ = resp.write_to(&mut stream, cors_origin.as_deref());
                let _ = stream.shutdown(std::net::Shutdown::Write);
            };

            while !shutdown.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _peer)) => {
                        let reserved =
                            active.fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                                (cur < max_connections).then_some(cur + 1)
                            });
                        if reserved.is_err() {
                            reject_overloaded(stream, &metrics);
                            continue;
                        }
                        metrics
                            .http_connections_active
                            .fetch_add(1, Ordering::Relaxed);
                        let guard = ConnGuard {
                            active: Arc::clone(&active),
                            metrics: Arc::clone(&metrics),
                        };
                        if let Err(mpsc::TrySendError::Full((stream, guard))) =
                            tx.try_send((stream, guard))
                        {
                            drop(guard);
                            reject_overloaded(stream, &metrics);
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => {
                        thread::sleep(Duration::from_millis(20));
                    }
                }
            }
            drop(tx);
            for w in workers {
                let _ = w.join();
            }
        })
        .map_err(|e| AppError::Server(format!("không tạo được HTTP accept thread: {e}")))?;

    Ok((local_addr, handle))
}
