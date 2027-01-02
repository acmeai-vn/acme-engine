//! Logger JSON có cấu trúc (NDJSON) không phụ thuộc crate ngoài cho `acme-engine serve`.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::json::JsonValue;
use crate::server::scheduler::ModelSummary;

pub fn unix_timestamp_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

/// Dữ liệu log một HTTP request hoàn tất.
pub struct RequestLog<'a> {
    pub request_id: &'a str,
    pub method: &'a str,
    pub path: &'a str,
    pub status: u16,
    pub stream: bool,
    pub keep_alive: bool,
    pub duration_ms: u64,
    pub prompt_tokens: Option<usize>,
    pub completion_tokens: Option<usize>,
    pub finish_reason: Option<&'a str>,
    pub error_code: Option<&'a str>,
}

/// Bộ ghi log NDJSON ghi ra `stderr` hoặc `sink` (phục vụ test tự động).
#[derive(Clone, Default)]
pub struct ServerLogger {
    enabled: bool,
    sink: Option<Arc<Mutex<Vec<String>>>>,
}

impl ServerLogger {
    pub fn new(enabled: bool, sink: Option<Arc<Mutex<Vec<String>>>>) -> Self {
        Self { enabled, sink }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn emit(&self, val: &JsonValue) {
        if !self.enabled {
            return;
        }
        let line = val.to_json_string();
        if let Some(ref sink) = self.sink {
            if let Ok(mut guard) = sink.lock() {
                guard.push(line);
            }
        } else {
            eprintln!("{line}");
        }
    }

    pub fn log_server_start(
        &self,
        addr: SocketAddr,
        summary: &ModelSummary,
        keep_alive_timeout_ms: u64,
        request_timeout_ms: u64,
    ) {
        if !self.enabled {
            return;
        }
        let val = JsonValue::object([
            ("ts_ms", JsonValue::Number(unix_timestamp_ms() as f64)),
            ("level", JsonValue::String("info".into())),
            ("event", JsonValue::String("server_start".into())),
            ("addr", JsonValue::String(addr.to_string())),
            ("model", JsonValue::String(summary.model_name.clone())),
            ("backend", JsonValue::String(summary.device_label.clone())),
            ("slots", JsonValue::Number(summary.parallel as f64)),
            ("slot_ctx", JsonValue::Number(summary.slot_ctx as f64)),
            ("paged_kv", JsonValue::Bool(summary.paged_kv)),
            (
                "kv_blocks_total",
                JsonValue::Number(summary.kv_blocks_total as f64),
            ),
            (
                "keep_alive_timeout_ms",
                JsonValue::Number(keep_alive_timeout_ms as f64),
            ),
            (
                "request_timeout_ms",
                JsonValue::Number(request_timeout_ms as f64),
            ),
        ]);
        self.emit(&val);
    }

    pub fn log_slot_ctx_clamped(&self, requested_slot_ctx: usize, summary: &ModelSummary) {
        if !self.enabled {
            return;
        }
        let val = JsonValue::object([
            ("ts_ms", JsonValue::Number(unix_timestamp_ms() as f64)),
            ("level", JsonValue::String("warn".into())),
            ("event", JsonValue::String("slot_ctx_clamped".into())),
            (
                "requested_slot_ctx",
                JsonValue::Number(requested_slot_ctx as f64),
            ),
            ("slot_ctx", JsonValue::Number(summary.slot_ctx as f64)),
            ("model_ctx", JsonValue::Number(summary.model_ctx as f64)),
        ]);
        self.emit(&val);
    }

    pub fn log_http_request(&self, entry: &RequestLog<'_>) {
        if !self.enabled {
            return;
        }
        let level = if entry.status >= 500 {
            "error"
        } else if entry.status >= 400 {
            "warn"
        } else {
            "info"
        };
        let mut fields: Vec<(&str, JsonValue)> = vec![
            ("ts_ms", JsonValue::Number(unix_timestamp_ms() as f64)),
            ("level", JsonValue::String(level.into())),
            ("event", JsonValue::String("http_request".into())),
            ("request_id", JsonValue::String(entry.request_id.into())),
            ("method", JsonValue::String(entry.method.into())),
            ("path", JsonValue::String(entry.path.into())),
            ("status", JsonValue::Number(entry.status as f64)),
            ("stream", JsonValue::Bool(entry.stream)),
            ("keep_alive", JsonValue::Bool(entry.keep_alive)),
            ("duration_ms", JsonValue::Number(entry.duration_ms as f64)),
        ];
        if let Some(pt) = entry.prompt_tokens {
            fields.push(("prompt_tokens", JsonValue::Number(pt as f64)));
        }
        if let Some(ct) = entry.completion_tokens {
            fields.push(("completion_tokens", JsonValue::Number(ct as f64)));
        }
        if let Some(fr) = entry.finish_reason {
            fields.push(("finish_reason", JsonValue::String(fr.into())));
        }
        if let Some(code) = entry.error_code {
            fields.push(("error_code", JsonValue::String(code.into())));
        }
        self.emit(&JsonValue::object(fields));
    }
}
