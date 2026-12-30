//! Guardrail tuỳ chọn kiểm soát an toàn nội dung đầu ra (`docs/B-v4-spec.md §6.4`).

use std::path::Path;

use crate::error::{AppError, Result};
use crate::json::{parse_json, JsonValue};

/// Hành vi khi văn bản khớp quy tắc guardrail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardrailMode {
    Block,
    AppendDisclaimer,
    Warn,
}

/// Một quy tắc guardrail.
#[derive(Debug, Clone)]
pub struct GuardrailRule {
    pub pattern: String,
    pub pattern_lower: String,
    pub mode: GuardrailMode,
    pub message: String,
}

/// Kết quả áp dụng guardrail.
#[derive(Debug, Clone)]
pub struct GuardrailOutcome {
    pub text: String,
    pub blocked: bool,
    pub warnings: Vec<String>,
}

/// Bộ lọc guardrail cấu hình từ file JSON.
#[derive(Debug, Clone, Default)]
pub struct Guardrail {
    pub rules: Vec<GuardrailRule>,
}

impl Guardrail {
    /// Nạp từ chuỗi JSON mảng `[ {pattern, mode, message}, ... ]` hoặc `{rules:[...]}`.
    pub fn from_json_str(raw: &str) -> Result<Self> {
        let root = parse_json(raw)?;
        let items = match &root {
            JsonValue::Array(a) => a.as_slice(),
            JsonValue::Object(_) => {
                root.get("rules")
                    .and_then(JsonValue::as_array)
                    .ok_or_else(|| {
                        AppError::InvalidInput("file guardrail thiếu mảng `rules`".into())
                    })?
            }
            _ => {
                return Err(AppError::InvalidInput(
                    "guardrail JSON phải là mảng hoặc object có `rules`".into(),
                ))
            }
        };

        let mut rules = Vec::with_capacity(items.len());
        for item in items {
            let pattern = item
                .get_str("pattern")
                .filter(|s| !s.is_empty())
                .ok_or_else(|| AppError::InvalidInput("guardrail rule thiếu `pattern`".into()))?
                .to_string();
            let mode = match item.get_str("mode").unwrap_or("block") {
                "block" => GuardrailMode::Block,
                "append_disclaimer" => GuardrailMode::AppendDisclaimer,
                "warn" => GuardrailMode::Warn,
                other => {
                    return Err(AppError::InvalidInput(format!(
                        "guardrail mode không hợp lệ: `{other}`"
                    )))
                }
            };
            let message = item.get_str("message").unwrap_or("").to_string();
            let pattern_lower = pattern.to_lowercase();
            rules.push(GuardrailRule {
                pattern,
                pattern_lower,
                mode,
                message,
            });
        }
        Ok(Self { rules })
    }

    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path).map_err(|source| AppError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_json_str(&raw)
    }

    /// Kiểm tra và áp quy tắc guardrail lên văn bản hoàn chỉnh.
    pub fn apply(&self, text: &str) -> GuardrailOutcome {
        if self.rules.is_empty() {
            return GuardrailOutcome {
                text: text.to_string(),
                blocked: false,
                warnings: Vec::new(),
            };
        }
        let lower = text.to_lowercase();
        let mut out_text = text.to_string();
        let mut warnings = Vec::new();
        let mut disclaimers = Vec::new();

        for rule in &self.rules {
            if !lower.contains(&rule.pattern_lower) {
                continue;
            }
            match rule.mode {
                GuardrailMode::Block => {
                    let msg = if rule.message.is_empty() {
                        "Nội dung này vượt quá phạm vi tư vấn an toàn.".to_string()
                    } else {
                        rule.message.clone()
                    };
                    return GuardrailOutcome {
                        text: msg,
                        blocked: true,
                        warnings,
                    };
                }
                GuardrailMode::AppendDisclaimer => {
                    if !rule.message.is_empty() && !disclaimers.contains(&rule.message) {
                        disclaimers.push(rule.message.clone());
                    }
                }
                GuardrailMode::Warn => {
                    warnings.push(if rule.message.is_empty() {
                        format!("khớp mẫu guardrail `{}`", rule.pattern)
                    } else {
                        rule.message.clone()
                    });
                }
            }
        }

        for d in disclaimers {
            if !out_text.is_empty() && !out_text.ends_with('\n') {
                out_text.push('\n');
            }
            out_text.push_str(&d);
        }

        GuardrailOutcome {
            text: out_text,
            blocked: false,
            warnings,
        }
    }
}
