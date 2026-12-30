//! Hỗ trợ OpenAI `tools` / `tool_choice` và Triggered `<tool_call>` Grammar (`docs/B-v4-spec.md §6.3`).

use crate::error::{AppError, Result};
use crate::grammar::{
    compile_tool_call_grammar, Grammar, GrammarMatcher, ToolSchemaRef, VocabTrie,
};
use crate::json::{parse_json, JsonValue};

/// Khai báo một function tool từ request OpenAI.
#[derive(Debug, Clone)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
    pub parameters: JsonValue,
}

/// Chế độ chọn tool từ trường `tool_choice`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    None,
    Auto,
    Required,
    Function(String),
}

/// Một lời gọi hàm trích xuất từ chuỗi `<tool_call>...</tool_call>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Phân tích `tools` và `tool_choice` trong body `POST /v1/chat/completions`.
pub fn parse_tools_and_choice(body: &JsonValue) -> Result<(Vec<ToolDef>, ToolChoice)> {
    let mut tools = Vec::new();
    if let Some(raw_tools) = body.get("tools").filter(|v| !matches!(v, JsonValue::Null)) {
        let arr = raw_tools
            .as_array()
            .ok_or_else(|| AppError::InvalidInput("`tools` phải là mảng".into()))?;
        for entry in arr {
            if let Some(kind) = entry.get_str("type") {
                if kind != "function" {
                    return Err(AppError::InvalidInput(format!(
                        "chỉ hỗ trợ tool type `function`, nhận `{kind}`"
                    )));
                }
            }
            let func = entry.get("function").ok_or_else(|| {
                AppError::InvalidInput("thiếu object `function` trong tool".into())
            })?;
            let name = func
                .get_str("name")
                .filter(|s| !s.is_empty())
                .ok_or_else(|| AppError::InvalidInput("tool thiếu `function.name`".into()))?
                .to_string();
            let description = func.get_str("description").unwrap_or("").to_string();
            let parameters = func.get("parameters").cloned().unwrap_or_else(|| {
                JsonValue::object([("type", JsonValue::String("object".into()))])
            });
            tools.push(ToolDef {
                name,
                description,
                parameters,
            });
        }
    }

    let choice = match body.get("tool_choice") {
        None | Some(JsonValue::Null) => {
            if tools.is_empty() {
                ToolChoice::None
            } else {
                ToolChoice::Auto
            }
        }
        Some(JsonValue::String(s)) => match s.as_str() {
            "none" => ToolChoice::None,
            "auto" => ToolChoice::Auto,
            "required" => {
                if tools.is_empty() {
                    return Err(AppError::InvalidInput(
                        "`tool_choice: required` nhưng `tools` rỗng".into(),
                    ));
                }
                ToolChoice::Required
            }
            other => {
                return Err(AppError::InvalidInput(format!(
                    "`tool_choice` không hợp lệ: `{other}`"
                )))
            }
        },
        Some(obj @ JsonValue::Object(_)) => {
            let name = obj
                .get("function")
                .and_then(|f| f.get_str("name"))
                .ok_or_else(|| {
                    AppError::InvalidInput("`tool_choice` object thiếu `function.name`".into())
                })?;
            if !tools.iter().any(|t| t.name == name) {
                return Err(AppError::InvalidInput(format!(
                    "tool `{name}` không có trong `tools`"
                )));
            }
            ToolChoice::Function(name.to_string())
        }
        Some(_) => {
            return Err(AppError::InvalidInput(
                "`tool_choice` phải là chuỗi hoặc object".into(),
            ))
        }
    };

    Ok((tools, choice))
}

/// Dựng đoạn hướng dẫn `tools` để chèn vào system prompt ChatML.
pub fn render_tools_instruction(tools: &[ToolDef]) -> String {
    if tools.is_empty() {
        return String::new();
    }
    let mut out = String::from(
        "Bạn có các công cụ sau. Khi cần gọi hàm, trả lời bằng thẻ <tool_call>{\"name\":\"...\",\"arguments\":{...}}</tool_call>:\n",
    );
    for t in tools {
        out.push_str("- ");
        out.push_str(&t.name);
        if !t.description.is_empty() {
            out.push_str(": ");
            out.push_str(&t.description);
        }
        out.push_str(" | parameters=");
        out.push_str(&t.parameters.to_json_string());
        out.push('\n');
    }
    out
}

/// Biên dịch ngữ pháp `<tool_call>` cùng trigger tùy chọn (`Some("<tool_call>")` cho `auto`).
pub fn compile_tool_grammar_spec(
    tools: &[ToolDef],
    choice: &ToolChoice,
) -> Result<Option<(Grammar, Option<Vec<u8>>)>> {
    if tools.is_empty() || matches!(choice, ToolChoice::None) {
        return Ok(None);
    }
    let selected: Vec<ToolSchemaRef<'_>> = match choice {
        ToolChoice::Function(target) => tools
            .iter()
            .filter(|t| &t.name == target)
            .map(|t| ToolSchemaRef {
                name: t.name.as_str(),
                parameters: &t.parameters,
            })
            .collect(),
        ToolChoice::Auto | ToolChoice::Required => tools
            .iter()
            .map(|t| ToolSchemaRef {
                name: t.name.as_str(),
                parameters: &t.parameters,
            })
            .collect(),
        ToolChoice::None => Vec::new(),
    };
    if selected.is_empty() {
        return Ok(None);
    }

    match choice {
        ToolChoice::Auto => {
            let g = compile_tool_call_grammar(&selected, false)?;
            Ok(Some((g, Some(b"<tool_call>".to_vec()))))
        }
        ToolChoice::Required | ToolChoice::Function(_) => {
            let g = compile_tool_call_grammar(&selected, true)?;
            Ok(Some((g, None)))
        }
        ToolChoice::None => Ok(None),
    }
}

/// Dựng `GrammarMatcher` tương ứng với `tools` + `tool_choice`.
pub fn build_tool_matcher(
    tools: &[ToolDef],
    choice: &ToolChoice,
    trie: &VocabTrie,
) -> Result<Option<GrammarMatcher>> {
    let Some((g, trigger)) = compile_tool_grammar_spec(tools, choice)? else {
        return Ok(None);
    };
    match trigger {
        Some(bytes) => Ok(Some(GrammarMatcher::new_triggered(g, bytes, trie)?)),
        None => Ok(Some(GrammarMatcher::new(g, trie)?)),
    }
}

/// Tách văn bản thường và danh sách `<tool_call>{...}</tool_call>` khỏi đầu ra model.
pub fn extract_tool_calls(raw: &str) -> (String, Vec<ParsedToolCall>) {
    let mut visible = String::new();
    let mut calls = Vec::new();
    let mut rest = raw;
    let mut idx = 0usize;

    while let Some(start) = rest.find("<tool_call>") {
        visible.push_str(&rest[..start]);
        let after_open = &rest[start + "<tool_call>".len()..];
        let Some(end_rel) = after_open.find("</tool_call>") else {
            visible.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let payload = after_open[..end_rel].trim();
        if let Ok(val) = parse_json(payload) {
            if let Some(name) = val.get_str("name") {
                let args_str = match val.get("arguments") {
                    Some(JsonValue::String(s)) => s.clone(),
                    Some(other) => other.to_json_string(),
                    None => "{}".to_string(),
                };
                idx += 1;
                calls.push(ParsedToolCall {
                    id: format!("call_{idx}"),
                    name: name.to_string(),
                    arguments: args_str,
                });
            }
        }
        rest = &after_open[end_rel + "</tool_call>".len()..];
    }
    visible.push_str(rest);
    (visible.trim().to_string(), calls)
}
