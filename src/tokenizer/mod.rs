//! Tokenizer: BPE byte-level + khuôn mẫu hội thoại.
//!
//! Không dùng crate ngoài. Ba tầng:
//!
//! 1. `bytes`  — ánh xạ byte ↔ ký tự GPT-2
//! 2. `pretok` — tách sơ bộ theo biểu thức GPT-2
//! 3. `bpe`    — ghép cặp theo bảng merges, cộng token đặc biệt

pub mod bpe;
pub mod bytes;
pub mod pretok;
pub mod template;

pub use bpe::Bpe;
pub use template::{render, Message, RenderOptions, Role, Template};
