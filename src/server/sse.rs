//! Đệm streaming SSE an toàn UTF-8 đa byte & giữ cửa sổ chuỗi dừng `stop` (`docs/B-v4-spec.md §5.4`).

use std::io::Write;

use crate::error::{AppError, Result};
use crate::tokenizer::bpe::Bpe;

/// Bộ đệm phát token dần: không bao giờ cắt giữa ký tự UTF-8 tiếng Việt
/// và giữ lại tối đa `max_stop_len - 1` byte cuối để không lỡ phát phần bị cắt của `stop`.
pub struct StopStreamBuffer {
    pending_utf8: Vec<u8>,
    tail: String,
    stop_sequences: Vec<String>,
    max_stop_len: usize,
}

impl StopStreamBuffer {
    pub fn new(stop_sequences: Vec<String>) -> Self {
        let stop_sequences: Vec<String> = stop_sequences
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        let max_stop_len = stop_sequences.iter().map(String::len).max().unwrap_or(0);
        Self {
            pending_utf8: Vec::new(),
            tail: String::new(),
            stop_sequences,
            max_stop_len,
        }
    }

    /// Nạp thêm 1 token, trả về `(phần văn bản an toàn để gửi đi, đã chạm chuỗi stop chưa)`.
    pub fn push_token(&mut self, bpe: &Bpe, tok: u32) -> (String, bool) {
        let chunk = bpe.decode_one(tok, &mut self.pending_utf8);
        self.push_text_chunk(&chunk)
    }

    /// Nạp trực tiếp một mảnh UTF-8 hợp lệ (dùng cho test hoặc text trực tiếp).
    pub fn push_text_chunk(&mut self, chunk: &str) -> (String, bool) {
        self.tail.push_str(chunk);
        if self.stop_sequences.is_empty() {
            let out = std::mem::take(&mut self.tail);
            return (out, false);
        }

        // Tìm vị trí khớp stop sequence sớm nhất trong tail
        let mut earliest: Option<usize> = None;
        for stop in &self.stop_sequences {
            if let Some(idx) = self.tail.find(stop.as_str()) {
                earliest = Some(match earliest {
                    Some(prev) => prev.min(idx),
                    None => idx,
                });
            }
        }
        if let Some(pos) = earliest {
            let prefix = self.tail[..pos].to_string();
            self.tail.clear();
            return (prefix, true);
        }

        let hold = self.max_stop_len.saturating_sub(1);
        if self.tail.len() <= hold {
            return (String::new(), false);
        }
        let mut cut = self.tail.len() - hold;
        while cut > 0 && !self.tail.is_char_boundary(cut) {
            cut -= 1;
        }
        if cut == 0 {
            return (String::new(), false);
        }
        let emit = self.tail[..cut].to_string();
        self.tail.drain(..cut);
        (emit, false)
    }

    /// Xả hết phần byte/text còn sót khi kết thúc bình thường (`length` / `eos`).
    pub fn finish(&mut self, bpe: &Bpe) -> String {
        let rest = bpe.flush_pending(&mut self.pending_utf8);
        self.tail.push_str(&rest);
        if !self.stop_sequences.is_empty() {
            let mut earliest: Option<usize> = None;
            for stop in &self.stop_sequences {
                if let Some(idx) = self.tail.find(stop.as_str()) {
                    earliest = Some(match earliest {
                        Some(prev) => prev.min(idx),
                        None => idx,
                    });
                }
            }
            if let Some(pos) = earliest {
                let prefix = self.tail[..pos].to_string();
                self.tail.clear();
                return prefix;
            }
        }
        std::mem::take(&mut self.tail)
    }
}

/// Ghi header HTTP/1.1 cho luồng SSE dùng `Transfer-Encoding: chunked`.
pub fn write_sse_headers<W: Write>(w: &mut W, cors_origin: Option<&str>) -> Result<()> {
    write!(
        w,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\nTransfer-Encoding: chunked\r\n"
    )
    .and_then(|_| {
        if let Some(origin) = cors_origin {
            write!(w, "Access-Control-Allow-Origin: {origin}\r\n")?;
        }
        write!(w, "\r\n")?;
        w.flush()
    })
    .map_err(|e| AppError::Server(format!("ghi SSE header: {e}")))
}

/// Ghi một frame `data: <json>\n\n` dưới dạng HTTP chunk.
pub fn write_sse_data<W: Write>(w: &mut W, json_payload: &str) -> Result<()> {
    let mut frame = Vec::with_capacity(json_payload.len() + 8);
    frame.extend_from_slice(b"data: ");
    frame.extend_from_slice(json_payload.as_bytes());
    frame.extend_from_slice(b"\n\n");
    write_chunk(w, &frame)
}

/// Ghi frame `data: [DONE]\n\n` và chunk kết thúc `0\r\n\r\n`.
pub fn write_sse_done<W: Write>(w: &mut W) -> Result<()> {
    write_chunk(w, b"data: [DONE]\n\n")?;
    w.write_all(b"0\r\n\r\n")
        .and_then(|_| w.flush())
        .map_err(|e| AppError::Server(format!("đóng SSE stream: {e}")))
}

fn write_chunk<W: Write>(w: &mut W, payload: &[u8]) -> Result<()> {
    if payload.is_empty() {
        return Ok(());
    }
    write!(w, "{:x}\r\n", payload.len())
        .and_then(|_| w.write_all(payload))
        .and_then(|_| w.write_all(b"\r\n"))
        .and_then(|_| w.flush())
        .map_err(|e| AppError::Server(format!("ghi SSE chunk: {e}")))
}
