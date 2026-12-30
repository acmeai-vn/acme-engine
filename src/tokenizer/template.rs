//! Khuôn mẫu hội thoại (chat template) — v0 chỉ hỗ trợ ChatML.
//!
//! Theo `docs/B-v0-spec.md` mục 1.2: không render Jinja, chỉ một khuôn mẫu
//! viết cứng. Model của Phần A dùng ChatML, nên v0 đủ dùng.

/// Khuôn mẫu hội thoại.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Template {
    /// ChatML: `<|im_start|>role\n...<|im_end|>`
    ChatMl,
    /// ChatML có thêm khối suy luận `<thinkprobe>` (kiểu MiniMind).
    ChatMlThink,
    /// Ghép thô, không bọc gì (dùng để test tokenizer).
    None,
}

impl Template {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "chatml" | "chatml-think-free" => Some(Template::ChatMl),
            "chatml-think" | "minimind" => Some(Template::ChatMlThink),
            "none" => Some(Template::None),
            _ => None,
        }
    }
}

/// Một lượt hội thoại.
#[derive(Debug, Clone)]
pub struct Message {
    pub role: Role,
    pub content: String,
    /// Nội dung suy luận (chỉ dùng với `ChatMlThink`).
    pub reasoning: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}

impl Message {
    pub fn system(s: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: s.into(),
            reasoning: None,
        }
    }

    pub fn user(s: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: s.into(),
            reasoning: None,
        }
    }

    pub fn assistant(s: impl Into<String>) -> Self {
        Self {
            role: Role::Assistant,
            content: s.into(),
            reasoning: None,
        }
    }

    pub fn tool(s: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: s.into(),
            reasoning: None,
        }
    }

    pub fn with_reasoning(mut self, r: impl Into<String>) -> Self {
        self.reasoning = Some(r.into());
        self
    }
}

/// Tham số render.
#[derive(Debug, Clone)]
pub struct RenderOptions {
    pub template: Template,
    /// Chèn `<|im_start|>assistant\n` ở cuối để model viết tiếp.
    pub add_generation_prompt: bool,
    /// Chỉ dùng với `ChatMlThink`: `true` → mở thẻ `<thinkprobe>` cho model tự nghĩ.
    pub open_thinking: bool,
    pub bos: bool,
    pub eos: bool,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            template: Template::ChatMl,
            add_generation_prompt: true,
            open_thinking: false,
            bos: false,
            eos: false,
        }
    }
}

/// Render danh sách lượt thành chuỗi đưa vào tokenizer.
pub fn render(messages: &[Message], opts: &RenderOptions) -> String {
    match opts.template {
        Template::None => messages
            .iter()
            .map(|m| m.content.as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        Template::ChatMl => render_chatml(messages, opts, false),
        Template::ChatMlThink => render_chatml(messages, opts, true),
    }
}

fn render_chatml(messages: &[Message], opts: &RenderOptions, think: bool) -> String {
    let mut s = String::new();
    if opts.bos {
        s.push_str("<|endoftext|>");
    }
    for m in messages {
        s.push_str("<|im_start|>");
        s.push_str(m.role.as_str());
        s.push('\n');
        if m.role == Role::Assistant && think {
            s.push_str("<thinkprobe>\n");
            s.push_str(m.reasoning.as_deref().unwrap_or(""));
            s.push_str("\n</thinkprobe>\n\n");
        }
        if m.role == Role::Tool {
            if m.content.trim_start().starts_with("<tool_response>") {
                s.push_str(&m.content);
            } else {
                s.push_str("<tool_response>");
                s.push_str(&m.content);
                s.push_str("</tool_response>");
            }
        } else {
            s.push_str(&m.content);
        }
        s.push_str("<|im_end|>\n");
    }
    if opts.add_generation_prompt {
        s.push_str("<|im_start|>assistant\n");
        if think {
            if opts.open_thinking {
                s.push_str("<thinkprobe>\n");
            } else {
                s.push_str("<thinkprobe>\n\n</thinkprobe>\n\n");
            }
        }
    }
    if opts.eos {
        s.push_str("<|endoftext|>");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chatml_renders_turn_markers() {
        let msgs = vec![Message::system("bạn là trợ lý"), Message::user("xin chào")];
        let out = render(&msgs, &RenderOptions::default());
        assert!(out.starts_with("<|im_start|>system\nbạn là trợ lý<|im_end|>\n"));
        assert!(out.contains("<|im_start|>user\nxin chào<|im_end|>\n"));
        assert!(out.ends_with("<|im_start|>assistant\n"));
    }

    #[test]
    fn thinking_is_embedded_not_separate() {
        let msgs = vec![
            Message::user("2+2?"),
            Message::assistant("4").with_reasoning("hai cộng hai bằng bốn"),
        ];
        let opts = RenderOptions {
            template: Template::ChatMlThink,
            add_generation_prompt: false,
            ..Default::default()
        };
        let out = render(&msgs, &opts);
        assert!(out.contains("<thinkprobe>\nhai cộng hai bằng bốn\n</thinkprobe>\n\n4"));
    }

    #[test]
    fn empty_think_block_when_not_thinking() {
        let msgs = vec![Message::user("chào")];
        let opts = RenderOptions {
            template: Template::ChatMlThink,
            open_thinking: false,
            ..Default::default()
        };
        let out = render(&msgs, &opts);
        assert!(out.ends_with("<thinkprobe>\n\n</thinkprobe>\n\n"), "{out}");
    }

    #[test]
    fn open_thinking_leaves_tag_for_model() {
        let msgs = vec![Message::user("chào")];
        let opts = RenderOptions {
            template: Template::ChatMlThink,
            open_thinking: true,
            ..Default::default()
        };
        let out = render(&msgs, &opts);
        assert!(out.ends_with("<thinkprobe>\n"), "{out}");
    }

    #[test]
    fn none_template_joins_contents() {
        let msgs = vec![Message::user("a"), Message::assistant("b")];
        let opts = RenderOptions {
            template: Template::None,
            ..Default::default()
        };
        assert_eq!(render(&msgs, &opts), "a\nb");
    }

    #[test]
    fn parses_template_names() {
        assert_eq!(Template::parse("chatml"), Some(Template::ChatMl));
        assert_eq!(Template::parse("minimind"), Some(Template::ChatMlThink));
        assert_eq!(Template::parse("xyz"), None);
    }

    #[test]
    fn tool_role_wraps_tool_response() {
        let msgs = vec![
            Message::user("tìm công thức"),
            Message::tool("{\"ok\":true}"),
        ];
        let out = render(&msgs, &RenderOptions::default());
        assert!(
            out.contains(
                "<|im_start|>tool\n<tool_response>{\"ok\":true}</tool_response><|im_end|>\n"
            ),
            "{out}"
        );
    }
}
