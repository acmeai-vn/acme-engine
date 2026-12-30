//! Giá trị metadata và bảng metadata của GGUF.
//!
//! GGUF định nghĩa 13 kiểu giá trị; module này đọc và cung cấp getter có
//! kiểm tra kiểu, kèm thông báo lỗi nêu rõ key nào sai.

use std::collections::BTreeMap;
use std::fmt;

use crate::error::{AppError, Result};

/// Mảng giá trị trong metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct ArrayValue {
    pub elem_type: u32,
    pub items: Vec<Value>,
}

/// Một giá trị metadata.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(ArrayValue),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    /// Ép về `u64` nếu là kiểu số nguyên hoặc bool.
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::U8(v) => Some(*v as u64),
            Value::I8(v) => u64::try_from(*v).ok(),
            Value::U16(v) => Some(*v as u64),
            Value::I16(v) => u64::try_from(*v).ok(),
            Value::U32(v) => Some(*v as u64),
            Value::I32(v) => u64::try_from(*v).ok(),
            Value::U64(v) => Some(*v),
            Value::I64(v) => u64::try_from(*v).ok(),
            Value::Bool(b) => Some(*b as u64),
            _ => None,
        }
    }

    /// Ép về `f64` nếu là kiểu số.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::F32(v) => Some(*v as f64),
            Value::F64(v) => Some(*v),
            Value::U8(v) => Some(*v as f64),
            Value::I8(v) => Some(*v as f64),
            Value::U16(v) => Some(*v as f64),
            Value::I16(v) => Some(*v as f64),
            Value::U32(v) => Some(*v as f64),
            Value::I32(v) => Some(*v as f64),
            Value::U64(v) => Some(*v as f64),
            Value::I64(v) => Some(*v as f64),
            Value::Bool(b) => Some(*b as u8 as f64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            other => other.as_u64().map(|v| v != 0),
        }
    }

    pub fn as_array(&self) -> Option<&ArrayValue> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::U8(v) => write!(f, "{v}"),
            Value::I8(v) => write!(f, "{v}"),
            Value::U16(v) => write!(f, "{v}"),
            Value::I16(v) => write!(f, "{v}"),
            Value::U32(v) => write!(f, "{v}"),
            Value::I32(v) => write!(f, "{v}"),
            Value::U64(v) => write!(f, "{v}"),
            Value::I64(v) => write!(f, "{v}"),
            Value::F32(v) => write!(f, "{v}"),
            Value::F64(v) => write!(f, "{v}"),
            Value::Bool(v) => write!(f, "{v}"),
            Value::String(s) => {
                let preview: String = s.chars().take(48).collect();
                if preview.len() < s.len() {
                    write!(f, "{preview:?}… ({} ký tự)", s.chars().count())
                } else {
                    write!(f, "{s:?}")
                }
            }
            Value::Array(a) => {
                write!(f, "[{} phần tử", a.items.len())?;
                if let Some(first) = a.items.first() {
                    write!(f, ", đầu tiên: {first}")?;
                }
                write!(f, "]")
            }
        }
    }
}

/// Bảng metadata: key → giá trị, giữ thứ tự sắp xếp để in ổn định.
#[derive(Debug, Default, Clone)]
pub struct Metadata {
    map: BTreeMap<String, Value>,
}

impl Metadata {
    pub fn insert(&mut self, key: String, value: Value) {
        self.map.insert(key, value);
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.map.get(key)
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&String, &Value)> {
        self.map.iter()
    }

    // ---- getter nghiêm ngặt ----

    pub fn require(&self, key: &str) -> Result<&Value> {
        self.get(key)
            .ok_or_else(|| AppError::MissingMetadata(key.to_string()))
    }

    fn wrong_type(key: &str, want: &str, got: &Value) -> AppError {
        AppError::BadMetadataType(format!("{key}: mong {want}, gặp {got:?}"))
    }

    pub fn require_u64(&self, key: &str) -> Result<u64> {
        let v = self.require(key)?;
        v.as_u64()
            .ok_or_else(|| Self::wrong_type(key, "số nguyên", v))
    }

    pub fn require_usize(&self, key: &str) -> Result<usize> {
        let v = self.require_u64(key)?;
        usize::try_from(v).map_err(|_| AppError::BadMetadataType(format!("{key}: {v} vượt usize")))
    }

    pub fn require_u32(&self, key: &str) -> Result<u32> {
        let v = self.require_u64(key)?;
        u32::try_from(v).map_err(|_| AppError::BadMetadataType(format!("{key}: {v} vượt u32")))
    }

    pub fn require_f32(&self, key: &str) -> Result<f32> {
        let v = self.require(key)?;
        v.as_f64()
            .map(|x| x as f32)
            .ok_or_else(|| Self::wrong_type(key, "số thực", v))
    }

    pub fn require_str(&self, key: &str) -> Result<&str> {
        let v = self.require(key)?;
        v.as_str().ok_or_else(|| Self::wrong_type(key, "chuỗi", v))
    }

    pub fn require_bool(&self, key: &str) -> Result<bool> {
        let v = self.require(key)?;
        v.as_bool().ok_or_else(|| Self::wrong_type(key, "bool", v))
    }

    // ---- getter tuỳ chọn ----

    pub fn opt_usize(&self, key: &str) -> Option<usize> {
        self.get(key)
            .and_then(Value::as_u64)
            .and_then(|v| usize::try_from(v).ok())
    }

    pub fn opt_u32(&self, key: &str) -> Option<u32> {
        self.get(key)
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
    }

    pub fn opt_f32(&self, key: &str) -> Option<f32> {
        self.get(key).and_then(Value::as_f64).map(|v| v as f32)
    }

    pub fn opt_bool(&self, key: &str) -> Option<bool> {
        self.get(key).and_then(Value::as_bool)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coerces_integer_types() {
        let mut m = Metadata::default();
        m.insert("a".into(), Value::U32(7));
        m.insert("b".into(), Value::I32(9));
        m.insert("c".into(), Value::Bool(true));
        assert_eq!(m.require_usize("a").unwrap(), 7);
        assert_eq!(m.require_usize("b").unwrap(), 9);
        assert!(m.require_bool("c").unwrap());
    }

    #[test]
    fn rejects_wrong_types_with_context() {
        let mut m = Metadata::default();
        m.insert("x".into(), Value::String("chuỗi".into()));
        let err = m.require_usize("x").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains('x'), "thông báo phải nêu key: {msg}");
    }

    #[test]
    fn missing_key_is_reported() {
        let m = Metadata::default();
        match m.require_usize("không_có") {
            Err(AppError::MissingMetadata(k)) => assert_eq!(k, "không_có"),
            other => panic!("mong MissingMetadata, nhận {other:?}"),
        }
    }

    #[test]
    fn negative_int_is_not_silently_cast() {
        let mut m = Metadata::default();
        m.insert("n".into(), Value::I32(-1));
        assert!(m.require_u64("n").is_err());
    }
}
