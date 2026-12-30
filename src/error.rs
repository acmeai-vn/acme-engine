//! Kiểu lỗi dùng chung cho toàn bộ engine.
//!
//! Không dùng crate proc-macro (`thiserror`) để engine giữ số phụ thuộc tối thiểu
//! và `cargo check` được trên mọi máy. `Display` viết tay khoảng 40 dòng, đổi lại
//! v0 không phải kéo thêm `syn`/`quote`.
//!
//! Quy tắc: không `panic!` trên dữ liệu đầu vào. Mọi lỗi đều có ngữ cảnh
//! (tên tensor, key metadata, đường dẫn) để dễ truy.

use std::fmt;

/// Lỗi của engine.
#[derive(Debug)]
pub enum AppError {
    Io {
        path: String,
        source: std::io::Error,
    },
    BadGguf(String),
    UnsupportedVersion(u32),
    MissingMetadata(String),
    BadMetadataType(String),
    MissingTensor(String),
    ShapeMismatch {
        tensor: String,
        expected: Vec<usize>,
        got: Vec<usize>,
    },
    UnsupportedTensorType(u32),
    ContextOverflow {
        pos: usize,
        ctx: usize,
    },
    KvPosMismatch {
        expected: usize,
        got: usize,
    },
    Tokenizer(String),
    Cli(String),
    InvalidInput(String),
    Unsupported(String),
    Gpu(String),
    Grammar(String),
    Server(String),
}

impl AppError {
    /// Mã thoát tương ứng, theo `docs/B-v0-spec.md` mục 12.4.
    pub fn exit_code(&self) -> i32 {
        match self {
            AppError::Cli(_) => 2,
            AppError::Io { .. } | AppError::BadGguf(_) | AppError::UnsupportedVersion(_) => 3,
            AppError::MissingMetadata(_) | AppError::BadMetadataType(_) => 4,
            AppError::MissingTensor(_) | AppError::ShapeMismatch { .. } => 5,
            AppError::ContextOverflow { .. } => 6,
            AppError::Gpu(_) => 7,
            AppError::Grammar(_) => 8,
            AppError::Server(_) => 9,
            _ => 1,
        }
    }

    /// Tiện dụng: tạo lỗi GGUF hỏng với thông điệp tuỳ ý.
    pub fn bad_gguf(msg: impl fmt::Display) -> Self {
        AppError::BadGguf(msg.to_string())
    }
}

impl fmt::Display for AppError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AppError::Io { path, source } => {
                write!(f, "không mở được file: {path} ({source})")
            }
            AppError::BadGguf(msg) => write!(f, "GGUF không hợp lệ: {msg}"),
            AppError::UnsupportedVersion(v) => {
                write!(f, "phiên bản GGUF không hỗ trợ: {v} (chỉ hỗ trợ v2/v3)")
            }
            AppError::MissingMetadata(k) => write!(f, "thiếu metadata: {k}"),
            AppError::BadMetadataType(k) => write!(f, "metadata sai kiểu: {k}"),
            AppError::MissingTensor(k) => write!(f, "thiếu tensor: {k}"),
            AppError::ShapeMismatch {
                tensor,
                expected,
                got,
            } => write!(
                f,
                "shape không khớp: {tensor} mong {expected:?} nhận {got:?}"
            ),
            AppError::UnsupportedTensorType(t) => write!(
                f,
                "kiểu tensor chưa hỗ trợ: mã {t} (hỗ trợ f32/f16/q8_0/q4_0/q5_0/iq4_nl/q4_k/q6_k)"
            ),
            AppError::ContextOverflow { pos, ctx } => {
                write!(f, "vượt ngữ cảnh: pos={pos}, ctx={ctx} (tăng --ctx-size)")
            }
            AppError::KvPosMismatch { expected, got } => {
                write!(f, "vị trí KV cache không khớp: mong {expected}, nhận {got}")
            }
            AppError::Tokenizer(msg) => write!(f, "lỗi tokenizer: {msg}"),
            AppError::Cli(msg) => write!(f, "tham số dòng lệnh không hợp lệ: {msg}"),
            AppError::InvalidInput(msg) => write!(f, "đầu vào không hợp lệ: {msg}"),
            AppError::Unsupported(msg) => write!(f, "{msg}"),
            AppError::Gpu(msg) => write!(f, "lỗi GPU: {msg}"),
            AppError::Grammar(msg) => write!(f, "lỗi grammar: {msg}"),
            AppError::Server(msg) => write!(f, "lỗi server: {msg}"),
        }
    }
}

impl std::error::Error for AppError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            AppError::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

pub type Result<T> = std::result::Result<T, AppError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_codes_follow_spec() {
        assert_eq!(AppError::Cli("x".into()).exit_code(), 2);
        assert_eq!(AppError::BadGguf("x".into()).exit_code(), 3);
        assert_eq!(AppError::MissingTensor("w".into()).exit_code(), 5);
        assert_eq!(AppError::ContextOverflow { pos: 3, ctx: 2 }.exit_code(), 6);
        assert_eq!(AppError::Gpu("x".into()).exit_code(), 7);
        assert_eq!(AppError::Grammar("x".into()).exit_code(), 8);
        assert_eq!(AppError::Server("x".into()).exit_code(), 9);
    }

    #[test]
    fn messages_name_the_culprit() {
        let e = AppError::MissingTensor("blk.3.attn_q.weight".into());
        let s = e.to_string();
        assert!(s.contains("blk.3.attn_q.weight"), "{s}");
    }

    #[test]
    fn io_error_exposes_source() {
        use std::error::Error as _;
        let e = AppError::Io {
            path: "x.gguf".into(),
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "mất"),
        };
        assert!(e.source().is_some());
    }
}
