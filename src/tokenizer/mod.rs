//! Tokenizer: BPE byte-level (GPT-2), SentencePiece BPE/Unigram + khuôn mẫu hội thoại.
//!
//! Không dùng crate ngoài:
//!
//! 1. `bytes`  — ánh xạ byte ↔ ký tự GPT-2
//! 2. `pretok` — tách sơ bộ theo biểu thức GPT-2
//! 3. `bpe`    — ghép cặp theo bảng merges, cộng token đặc biệt & điều phối SPM
//! 4. `spm`    — SentencePiece BPE (`llama`/`spm`) & Unigram Viterbi (`t5`/`unigram`)

pub mod bpe;
pub mod bytes;
pub mod pretok;
pub mod spm;
pub mod template;

pub use bpe::Bpe;
pub use template::{render, Message, RenderOptions, Role, Template};
