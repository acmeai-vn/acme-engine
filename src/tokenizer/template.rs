//! Khuôn mẫu hội thoại (chat template) — không render Jinja, viết cứng
//! các định dạng chuẩn phổ biến: ChatML, ChatML-Think, Llama-2, Mistral, Gemma.

use std::borrow::Cow;

use crate::gguf::{GgufFile, Value};

/// Khuôn mẫu hội thoại.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Template {
    /// Tự động chọn template từ metadata GGUF (`tokenizer.chat_template`, `general.architecture`, vocab).
    Auto,
    /// ChatML: `<|im_start|>role\n...<|im_end|>`
    ChatMl,
    /// ChatML có thêm khối suy luận `<thinkprobe>` (kiểu MiniMind).
    ChatMlThink,
    /// Llama-2 Chat: `<s>[INST] <<SYS>>\n...\n<</SYS>>\n\n... [/INST] ... </s>`
    Llama2,
    /// Mistral / Mixtral Instruct: `<s>[INST] ... [/INST] ...</s>`
    Mistral,
    /// Gemma / Gemma-2 Instruct: `<bos><start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n`
    Gemma,
    /// Ghép thô, không bọc gì (dùng để test tokenizer).
    None,
}

impl Template {
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Template::Auto),
            "chatml" | "chatml-think-free" => Some(Template::ChatMl),
            "chatml-think" | "minimind" => Some(Template::ChatMlThink),
            "llama2" | "llama-2" => Some(Template::Llama2),
            "mistral" | "mixtral" => Some(Template::Mistral),
            "gemma" | "gemma2" | "gemma-2" => Some(Template::Gemma),
            "none" => Some(Template::None),
            _ => Option::None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Template::Auto => "auto",
            Template::ChatMl => "chatml",
            Template::ChatMlThink => "chatml-think",
            Template::Llama2 => "llama2",
            Template::Mistral => "mistral",
            Template::Gemma => "gemma",
            Template::None => "none",
        }
    }

    /// Phân giải `Template::Auto` thành template cụ thể đã phát hiện (mặc định `ChatMl`).
    pub fn resolve(self, detected: Template) -> Template {
        match self {
            Template::Auto => {
                if detected == Template::Auto {
                    Template::ChatMl
                } else {
                    detected
                }
            }
            other => other,
        }
    }

    /// Template này có cần chèn BOS một lần ở đầu prompt hội thoại hay không.
    /// (`Llama2` tự phát `<s>` ở đầu mỗi lượt `[INST]`; `ChatMl`/`None` không chèn BOS.)
    pub fn wants_leading_bos(self) -> bool {
        matches!(self, Template::Mistral | Template::Gemma)
    }

    /// Chuỗi đóng lượt trợ lý trong KV cache khi chat nhiều lượt.
    pub fn closing_suffix(self) -> &'static str {
        match self {
            Template::ChatMl | Template::ChatMlThink | Template::Auto => "<|im_end|>\n",
            Template::Llama2 => " </s>",
            Template::Mistral => "</s>",
            Template::Gemma => "<end_of_turn>\n",
            Template::None => "\n",
        }
    }

    /// Tự động phát hiện template phù hợp từ metadata và dấu hiệu vocab.
    pub fn detect(
        chat_template: Option<&str>,
        arch: Option<&str>,
        tok_model: Option<&str>,
        model_name: Option<&str>,
        has_im_start: bool,
        has_start_of_turn: bool,
    ) -> Template {
        let arch_lc = arch.map(|s| s.trim().to_ascii_lowercase());
        let name_lc = model_name.map(|s| s.trim().to_ascii_lowercase());

        if let Some(raw) = chat_template {
            let ct = raw.trim().to_ascii_lowercase();
            if ct.contains("<start_of_turn>") {
                return Template::Gemma;
            }
            if ct.contains("<thinkprobe>") {
                return Template::ChatMlThink;
            }
            if ct.contains("<|im_start|>") || ct == "chatml" {
                return Template::ChatMl;
            }
            if ct.contains("<<sys>>") {
                return Template::Llama2;
            }
            if ct.contains("[inst]") {
                let is_llama2 = arch_lc
                    .as_deref()
                    .is_some_and(|a| a.contains("llama2") || a.contains("llama-2"))
                    || name_lc
                        .as_deref()
                        .is_some_and(|n| n.contains("llama2") || n.contains("llama-2"));
                return if is_llama2 {
                    Template::Llama2
                } else {
                    Template::Mistral
                };
            }
            if let Some(t) = Template::parse(&ct) {
                if t != Template::Auto {
                    return t;
                }
            }
        }

        if let Some(a) = arch_lc.as_deref() {
            if a.starts_with("gemma") {
                return Template::Gemma;
            }
            if a.starts_with("qwen") || a.starts_with("minimind") {
                return Template::ChatMl;
            }
        }

        if has_start_of_turn {
            return Template::Gemma;
        }
        if has_im_start {
            return Template::ChatMl;
        }
        if name_lc
            .as_deref()
            .is_some_and(|n| n.contains("mistral") || n.contains("mixtral"))
        {
            return Template::Mistral;
        }
        if name_lc
            .as_deref()
            .is_some_and(|n| n.contains("llama-2") || n.contains("llama2"))
        {
            return Template::Llama2;
        }
        if matches!(tok_model, Some("llama" | "spm")) {
            return Template::Llama2;
        }

        Template::ChatMl
    }

    /// Tự động phát hiện template từ metadata file GGUF (không clone toàn bộ mảng vocab).
    pub fn detect_from_gguf(g: &GgufFile) -> Template {
        let m = g.metadata();
        let chat_template = m.get("tokenizer.chat_template").and_then(Value::as_str);
        let arch = m.get("general.architecture").and_then(Value::as_str);
        let tok_model = m.get("tokenizer.ggml.model").and_then(Value::as_str);
        let model_name = m.get("general.name").and_then(Value::as_str);

        let mut has_im_start = false;
        let mut has_start_of_turn = false;
        if let Some(Value::Array(arr)) = m.get("tokenizer.ggml.tokens") {
            for item in &arr.items {
                if let Some(s) = item.as_str() {
                    if s == "<|im_start|>" {
                        has_im_start = true;
                    } else if s == "<start_of_turn>" {
                        has_start_of_turn = true;
                    }
                    if has_im_start && has_start_of_turn {
                        break;
                    }
                }
            }
        }

        Self::detect(
            chat_template,
            arch,
            tok_model,
            model_name,
            has_im_start,
            has_start_of_turn,
        )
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
    /// Chèn tiền tố sinh lượt assistant ở cuối để model viết tiếp.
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
        Template::ChatMl | Template::Auto => render_chatml(messages, opts, false),
        Template::ChatMlThink => render_chatml(messages, opts, true),
        Template::Llama2 => render_llama2(messages, opts),
        Template::Mistral => render_mistral(messages, opts),
        Template::Gemma => render_gemma(messages, opts),
    }
}

fn format_tool_content(content: &str) -> Cow<'_, str> {
    if content.trim_start().starts_with("<tool_response>") {
        Cow::Borrowed(content)
    } else {
        Cow::Owned(format!("<tool_response>{content}</tool_response>"))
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
            s.push_str(&format_tool_content(&m.content));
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

fn push_pending_line(buf: &mut String, text: &str) {
    if !buf.is_empty() {
        buf.push('\n');
    }
    buf.push_str(text);
}

fn flush_inst_turn(
    out: &mut String,
    emit_bos_per_turn: bool,
    wrap_sys: bool,
    pending_sys: &mut String,
    pending_user: &mut String,
) {
    if emit_bos_per_turn {
        out.push_str("<s>");
    }
    out.push_str("[INST] ");
    if !pending_sys.is_empty() {
        if wrap_sys {
            out.push_str("<<SYS>>\n");
            out.push_str(pending_sys);
            out.push_str("\n<</SYS>>\n\n");
        } else {
            out.push_str(pending_sys);
            if !pending_user.is_empty() {
                out.push_str("\n\n");
            }
        }
        pending_sys.clear();
    }
    out.push_str(pending_user);
    pending_user.clear();
    out.push_str(" [/INST]");
}

fn render_llama2(messages: &[Message], opts: &RenderOptions) -> String {
    let mut s = String::new();
    let mut pending_sys = String::new();
    let mut pending_user = String::new();

    for m in messages {
        match m.role {
            Role::System => push_pending_line(&mut pending_sys, &m.content),
            Role::User => push_pending_line(&mut pending_user, &m.content),
            Role::Tool => {
                let wrapped = format_tool_content(&m.content);
                push_pending_line(&mut pending_user, &wrapped);
            }
            Role::Assistant => {
                if !pending_user.is_empty() || !pending_sys.is_empty() {
                    flush_inst_turn(&mut s, true, true, &mut pending_sys, &mut pending_user);
                }
                s.push(' ');
                s.push_str(&m.content);
                s.push_str(" </s>");
            }
        }
    }

    if !pending_user.is_empty() || (!pending_sys.is_empty() && opts.add_generation_prompt) {
        flush_inst_turn(&mut s, true, true, &mut pending_sys, &mut pending_user);
    }

    if opts.eos && !s.ends_with("</s>") {
        s.push_str("</s>");
    }
    s
}

fn render_mistral(messages: &[Message], opts: &RenderOptions) -> String {
    let mut s = String::new();
    if opts.bos {
        s.push_str("<s>");
    }
    let mut pending_sys = String::new();
    let mut pending_user = String::new();

    for m in messages {
        match m.role {
            Role::System => push_pending_line(&mut pending_sys, &m.content),
            Role::User => push_pending_line(&mut pending_user, &m.content),
            Role::Tool => {
                let wrapped = format_tool_content(&m.content);
                push_pending_line(&mut pending_user, &wrapped);
            }
            Role::Assistant => {
                if !pending_user.is_empty() || !pending_sys.is_empty() {
                    flush_inst_turn(&mut s, false, false, &mut pending_sys, &mut pending_user);
                }
                s.push_str(&m.content);
                s.push_str("</s>");
            }
        }
    }

    if !pending_user.is_empty() || (!pending_sys.is_empty() && opts.add_generation_prompt) {
        flush_inst_turn(&mut s, false, false, &mut pending_sys, &mut pending_user);
    }

    if opts.eos && !s.ends_with("</s>") {
        s.push_str("</s>");
    }
    s
}

fn render_gemma(messages: &[Message], opts: &RenderOptions) -> String {
    let mut s = String::new();
    if opts.bos {
        s.push_str("<bos>");
    }
    let mut pending_sys = String::new();

    for m in messages {
        match m.role {
            Role::System => push_pending_line(&mut pending_sys, &m.content),
            Role::User | Role::Tool => {
                s.push_str("<start_of_turn>user\n");
                if !pending_sys.is_empty() {
                    s.push_str(&pending_sys);
                    s.push_str("\n\n");
                    pending_sys.clear();
                }
                if m.role == Role::Tool {
                    s.push_str(&format_tool_content(&m.content));
                } else {
                    s.push_str(&m.content);
                }
                s.push_str("<end_of_turn>\n");
            }
            Role::Assistant => {
                if !pending_sys.is_empty() {
                    s.push_str("<start_of_turn>user\n");
                    s.push_str(&pending_sys);
                    s.push_str("<end_of_turn>\n");
                    pending_sys.clear();
                }
                s.push_str("<start_of_turn>model\n");
                s.push_str(&m.content);
                s.push_str("<end_of_turn>\n");
            }
        }
    }

    if !pending_sys.is_empty() {
        s.push_str("<start_of_turn>user\n");
        s.push_str(&pending_sys);
        s.push_str("<end_of_turn>\n");
    }
    if opts.add_generation_prompt {
        s.push_str("<start_of_turn>model\n");
    }
    if opts.eos {
        s.push_str("<eos>");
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
    fn parses_all_template_aliases_and_resolves_auto() {
        assert_eq!(Template::parse("auto"), Some(Template::Auto));
        assert_eq!(Template::parse("AUTO"), Some(Template::Auto));
        assert_eq!(Template::parse("chatml"), Some(Template::ChatMl));
        assert_eq!(Template::parse("minimind"), Some(Template::ChatMlThink));
        assert_eq!(Template::parse("llama2"), Some(Template::Llama2));
        assert_eq!(Template::parse("llama-2"), Some(Template::Llama2));
        assert_eq!(Template::parse("mistral"), Some(Template::Mistral));
        assert_eq!(Template::parse("mixtral"), Some(Template::Mistral));
        assert_eq!(Template::parse("gemma"), Some(Template::Gemma));
        assert_eq!(Template::parse("gemma2"), Some(Template::Gemma));
        assert_eq!(Template::parse("gemma-2"), Some(Template::Gemma));
        assert_eq!(Template::parse("none"), Some(Template::None));
        assert_eq!(Template::parse("xyz"), Option::None);

        assert_eq!(Template::Auto.resolve(Template::Mistral), Template::Mistral);
        assert_eq!(Template::Auto.resolve(Template::Auto), Template::ChatMl);
        assert_eq!(Template::Llama2.resolve(Template::Gemma), Template::Llama2);
        assert!(Template::Mistral.wants_leading_bos());
        assert!(Template::Gemma.wants_leading_bos());
        assert!(!Template::Llama2.wants_leading_bos());
        assert!(!Template::ChatMl.wants_leading_bos());
    }

    #[test]
    fn tool_role_works_across_all_templates() {
        let msgs = vec![
            Message::user("tìm công thức"),
            Message::tool("{\"ok\":true}"),
        ];
        let chatml = render(&msgs, &RenderOptions::default());
        assert!(
            chatml.contains(
                "<|im_start|>tool\n<tool_response>{\"ok\":true}</tool_response><|im_end|>\n"
            ),
            "{chatml}"
        );
        let llama2 = render(
            &msgs,
            &RenderOptions {
                template: Template::Llama2,
                ..Default::default()
            },
        );
        assert_eq!(
            llama2,
            "<s>[INST] tìm công thức\n<tool_response>{\"ok\":true}</tool_response> [/INST]"
        );
        let mistral = render(
            &msgs,
            &RenderOptions {
                template: Template::Mistral,
                bos: true,
                ..Default::default()
            },
        );
        assert_eq!(
            mistral,
            "<s>[INST] tìm công thức\n<tool_response>{\"ok\":true}</tool_response> [/INST]"
        );
        let gemma = render(
            &msgs,
            &RenderOptions {
                template: Template::Gemma,
                bos: true,
                ..Default::default()
            },
        );
        assert!(
            gemma.contains(
                "<start_of_turn>user\n<tool_response>{\"ok\":true}</tool_response><end_of_turn>\n"
            ),
            "{gemma}"
        );
    }

    #[test]
    fn llama2_single_and_multi_turn_with_system() {
        let msgs = vec![
            Message::system("Bạn là trợ lý ngắn gọn."),
            Message::user("Chào"),
            Message::assistant("Xin chào!"),
            Message::user("1+1?"),
        ];
        let out = render(
            &msgs,
            &RenderOptions {
                template: Template::Llama2,
                add_generation_prompt: true,
                ..Default::default()
            },
        );
        assert_eq!(
            out,
            "<s>[INST] <<SYS>>\nBạn là trợ lý ngắn gọn.\n<</SYS>>\n\nChào [/INST] Xin chào! </s><s>[INST] 1+1? [/INST]"
        );

        let sys_only = render(
            &[Message::system("S")],
            &RenderOptions {
                template: Template::Llama2,
                add_generation_prompt: true,
                ..Default::default()
            },
        );
        assert_eq!(sys_only, "<s>[INST] <<SYS>>\nS\n<</SYS>>\n\n [/INST]");
    }

    #[test]
    fn mistral_single_and_multi_turn_with_system_and_bos() {
        let msgs = vec![
            Message::system("System rule"),
            Message::user("Hi"),
            Message::assistant("Hello"),
            Message::user("Bye"),
        ];
        let out = render(
            &msgs,
            &RenderOptions {
                template: Template::Mistral,
                add_generation_prompt: true,
                bos: true,
                ..Default::default()
            },
        );
        assert_eq!(
            out,
            "<s>[INST] System rule\n\nHi [/INST]Hello</s>[INST] Bye [/INST]"
        );

        let sys_only = render(
            &[Message::system("S")],
            &RenderOptions {
                template: Template::Mistral,
                add_generation_prompt: true,
                bos: false,
                ..Default::default()
            },
        );
        assert_eq!(sys_only, "[INST] S [/INST]");
    }

    #[test]
    fn gemma_single_and_multi_turn_with_system_and_bos() {
        let msgs = vec![
            Message::system("Be concise"),
            Message::user("Hello"),
            Message::assistant("Hi there"),
            Message::user("2+2?"),
        ];
        let out = render(
            &msgs,
            &RenderOptions {
                template: Template::Gemma,
                add_generation_prompt: true,
                bos: true,
                ..Default::default()
            },
        );
        assert_eq!(
            out,
            "<bos><start_of_turn>user\nBe concise\n\nHello<end_of_turn>\n<start_of_turn>model\nHi there<end_of_turn>\n<start_of_turn>user\n2+2?<end_of_turn>\n<start_of_turn>model\n"
        );
    }

    #[test]
    fn detects_templates_from_metadata_and_vocab() {
        assert_eq!(
            Template::detect(
                Some("{{ bos_token }}[INST] {{ content }} [/INST]"),
                Some("llama"),
                Some("llama"),
                Some("Mistral-7B-Instruct-v0.3"),
                false,
                false,
            ),
            Template::Mistral
        );
        assert_eq!(
            Template::detect(
                Some("[INST] <<SYS>>\n{{ sys }}\n<</SYS>>\n\n{{ user }} [/INST]"),
                Some("llama"),
                Some("llama"),
                Some("Llama-2-7b-chat"),
                false,
                false,
            ),
            Template::Llama2
        );
        assert_eq!(
            Template::detect(
                Some("{{ bos_token }}<start_of_turn>user\n{{ msg }}<end_of_turn>\n"),
                Some("gemma2"),
                Some("llama"),
                Some("gemma-2-2b-it"),
                false,
                true,
            ),
            Template::Gemma
        );
        assert_eq!(
            Template::detect(
                Some("chatml"),
                Some("qwen3"),
                Some("gpt2"),
                Some("Qwen3-0.6B"),
                true,
                false,
            ),
            Template::ChatMl
        );
        assert_eq!(
            Template::detect(None, Some("gemma2"), Some("llama"), None, false, false),
            Template::Gemma
        );
        assert_eq!(
            Template::detect(
                None,
                Some("llama"),
                Some("llama"),
                Some("my-mistral"),
                false,
                false
            ),
            Template::Mistral
        );
        assert_eq!(
            Template::detect(None, Some("llama"), Some("llama"), None, false, false),
            Template::Llama2
        );
        assert_eq!(
            Template::detect(None, Some("qwen3"), Some("gpt2"), None, false, false),
            Template::ChatMl
        );
    }
}
