//! Đọc định dạng GGUF (v2/v3) theo `docs/B-v0-spec.md` mục 5.
//!
//! Nguyên tắc: `dims` được đảo về **thứ tự PyTorch** ngay khi parse, nên phần
//! còn lại của engine không bao giờ nhìn thấy thứ tự GGML.

pub mod reader;
pub mod tensor;
pub mod types;
pub mod value;

pub use reader::{align_up, ByteReader, GgufFile};
pub use tensor::{bytes_for, decode_into, TensorInfo, TensorView};
pub use types::GgmlType;
pub use value::{ArrayValue, Metadata, Value};
