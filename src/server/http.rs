//! Tầng HTTP/1.1 thuần `std::net` (`docs/B-v4-spec.md §5.2`, 0 `tokio`/`hyper`/`unsafe`).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::error::{AppError, Result};
use crate::json::{write_json_string, JsonValue};

pub const DEFAULT_HOST: &str = "127.0.0.1";
pub const DEFAULT_PORT: u16 = 8080;
pub const MAX_HEADER_BYTES: usize = 32 * 1024;
pub const DEFAULT_MAX_BODY_BYTES: usize = 4 * 1024 * 1024;
pub const DEFAULT_READ_TIMEOUT_MS: u64 = 10_000;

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
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn json(status: u16, reason: &'static str, val: &JsonValue) -> Self {
        Self {
            status,
            reason,
            content_type: "application/json; charset=utf-8",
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
            body: s.into_bytes(),
        }
    }

    pub fn write_to<W: Write>(&self, w: &mut W, cors_origin: Option<&str>) -> std::io::Result<()> {
        write!(
            w,
            "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n",
            self.status,
            self.reason,
            self.content_type,
            self.body.len()
        )?;
        if let Some(origin) = cors_origin {
            write!(w, "Access-Control-Allow-Origin: {origin}\r\n")?;
            write!(
                w,
                "Access-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            )?;
        }
        w.write_all(b"\r\n")?;
        w.write_all(&self.body)?;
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

pub fn read_http_request(
    stream: &mut TcpStream,
    max_body_bytes: usize,
    read_timeout_ms: u64,
) -> std::result::Result<HttpRequest, HttpResponse> {
    let timeout = Some(Duration::from_millis(read_timeout_ms.max(100)));
    let _ = stream.set_read_timeout(timeout);
    let _ = stream.set_nonblocking(false);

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

    let n0 = read_bounded_line(&mut reader, &mut line_buf, MAX_HEADER_BYTES).map_err(|e| {
        if e.contains("header_too_large") {
            HttpResponse::error_json(
                400,
                "Bad Request",
                "invalid_request_error",
                "header_too_large",
                "request line quá dài",
            )
        } else {
            HttpResponse::error_json(
                400,
                "Bad Request",
                "invalid_request_error",
                "read_error",
                &format!("lỗi đọc request: {e}"),
            )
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
    let path = raw_target.split('?').next().unwrap_or("").to_string();

    if method.is_empty() || path.is_empty() {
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
        let n = read_bounded_line(&mut reader, &mut line_buf, remain).map_err(|e| {
            if e.contains("header_too_large") {
                HttpResponse::error_json(
                    400,
                    "Bad Request",
                    "invalid_request_error",
                    "header_too_large",
                    "tổng kích thước HTTP header vượt 32 KiB",
                )
            } else {
                HttpResponse::error_json(
                    400,
                    "Bad Request",
                    "invalid_request_error",
                    "read_header_error",
                    &format!("lỗi đọc header: {e}"),
                )
            }
        })?;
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
            if key.eq_ignore_ascii_case("Content-Length") {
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

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body).map_err(|e| {
            HttpResponse::error_json(
                400,
                "Bad Request",
                "invalid_request_error",
                "incomplete_body",
                &format!("không đọc đủ body JSON: {e}"),
            )
        })?;
    }

    Ok(HttpRequest {
        method,
        path,
        headers,
        body,
    })
}

/// Đọc tối đa 1 dòng kết thúc bởi `\n` hoặc EOF, giới hạn cứng `max_bytes` tránh cấp phát vô hạn.
fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> std::result::Result<usize, String> {
    buf.clear();
    loop {
        let avail = reader.fill_buf().map_err(|e| e.to_string())?;
        if avail.is_empty() {
            return Ok(buf.len());
        }
        let consume_len = match avail.iter().position(|&b| b == b'\n') {
            Some(pos) => pos + 1,
            None => avail.len(),
        };
        if buf.len().saturating_add(consume_len) > max_bytes {
            return Err("header_too_large".to_string());
        }
        buf.extend_from_slice(&avail[..consume_len]);
        let found_nl = consume_len <= avail.len() && avail[consume_len - 1] == b'\n';
        reader.consume(consume_len);
        if found_nl {
            return Ok(buf.len());
        }
    }
}

/// Khởi chạy vòng lặp `TcpListener` trên luồng nền, cho phép tắt êm qua `shutdown`.
pub fn spawn_accept_loop<F>(
    host: &str,
    port: u16,
    max_body_bytes: usize,
    read_timeout_ms: u64,
    cors_origin: Option<String>,
    shutdown: Arc<AtomicBool>,
    handler: Arc<F>,
) -> Result<(SocketAddr, JoinHandle<()>)>
where
    F: Fn(HttpRequest, TcpStream) + Send + Sync + 'static,
{
    let bind_addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| AppError::Server(format!("không bind được `{bind_addr}`: {e}")))?;
    let local_addr = listener
        .local_addr()
        .map_err(|e| AppError::Server(format!("local_addr: {e}")))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| AppError::Server(format!("set_nonblocking: {e}")))?;

    let handle = thread::Builder::new()
        .name("acme-http-accept".into())
        .spawn(move || {
            while !shutdown.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _peer)) => {
                        let handler_ref = Arc::clone(&handler);
                        let cors = cors_origin.clone();
                        let _ = thread::spawn(move || {
                            match read_http_request(&mut stream, max_body_bytes, read_timeout_ms) {
                                Ok(req) => handler_ref(req, stream),
                                Err(resp) => {
                                    let _ = resp.write_to(&mut stream, cors.as_deref());
                                }
                            }
                        });
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => {
                        thread::sleep(Duration::from_millis(20));
                    }
                }
            }
        })
        .map_err(|e| AppError::Server(format!("không tạo được HTTP accept thread: {e}")))?;

    Ok((local_addr, handle))
}
