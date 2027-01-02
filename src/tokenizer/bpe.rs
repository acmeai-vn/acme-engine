//! BPE byte-level (GPT-2) đọc từ GGUF.
//!
//! Luồng mã hoá:
//!
//! ```text
//! text → tách token đặc biệt → tách sơ bộ (pretok) → byte UTF-8
//!      → ánh xạ ký tự → ghép cặp theo bảng merges → id
//! ```

use std::collections::HashMap;
use std::sync::Mutex;

use crate::error::{AppError, Result};
use crate::gguf::{GgufFile, Value};

use super::bytes::{byte_table, char_table};
use super::pretok;
use super::spm::{
    self, decode_spm_token_bytes, encode_spm_bpe, encode_spm_unigram, parse_byte_fallback_token,
    SpmData, TOKEN_TYPE_CONTROL, TOKEN_TYPE_UNKNOWN, TOKEN_TYPE_UNUSED, TOKEN_TYPE_USER_DEFINED,
};
use super::template::Template;

/// Giới hạn số mảnh BPE được lưu cache (spec §8.3).
const MAX_CACHE_ENTRIES: usize = 10_000;

enum TokenizerKind {
    Gpt2Bpe,
    SpmBpe(SpmData),
    SpmUnigram(SpmData),
}

/// Bộ mã hoá BPE byte-level (GPT-2) và SentencePiece BPE / Unigram.
pub struct Bpe {
    kind: TokenizerKind,
    vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    /// `(trái, phải) → thứ hạng`; hạng nhỏ được ghép trước.
    ranks: HashMap<(u32, u32), u32>,
    /// Token đặc biệt, sắp xếp dài trước để khớp tham lam.
    specials: Vec<(String, u32)>,
    byte_ids: [u32; 256],
    /// Cache mảnh lặp lại, giới hạn `MAX_CACHE_ENTRIES` phần tử.
    cache: Mutex<HashMap<String, Vec<u32>>>,
    stop_ids: Vec<u32>,
    detected_template: Template,
    pub bos: u32,
    pub eos: u32,
}

impl std::fmt::Debug for Bpe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Không in toàn bộ bảng từ (hàng trăm nghìn phần tử).
        f.debug_struct("Bpe")
            .field("kind", &self.model_kind())
            .field("template", &self.detected_template.as_str())
            .field("vocab_len", &self.vocab.len())
            .field("merges", &self.ranks.len())
            .field("specials", &self.specials.len())
            .field("bos", &self.bos)
            .field("eos", &self.eos)
            .finish()
    }
}

impl Bpe {
    /// Dựng trực tiếp từ bảng từ và bảng merges.
    pub fn new(
        vocab: Vec<String>,
        merges: &[String],
        token_types: Option<&[i32]>,
        bos: u32,
        eos: u32,
    ) -> Result<Self> {
        if vocab.is_empty() {
            return Err(AppError::Tokenizer("bảng từ rỗng".into()));
        }

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (id, tok) in vocab.iter().enumerate() {
            let id =
                u32::try_from(id).map_err(|_| AppError::Tokenizer("bảng từ vượt u32".into()))?;
            token_to_id.entry(tok.clone()).or_insert(id);
        }

        let mut ranks = HashMap::with_capacity(merges.len());
        for (i, m) in merges.iter().enumerate() {
            let (a, b) = m
                .split_once(' ')
                .ok_or_else(|| AppError::Tokenizer(format!("merge sai định dạng: {m:?}")))?;
            let (Some(&ia), Some(&ib)) = (token_to_id.get(a), token_to_id.get(b)) else {
                // Merge trỏ tới token không có trong bảng từ: bỏ qua, không chết.
                continue;
            };
            let rank =
                u32::try_from(i).map_err(|_| AppError::Tokenizer("bảng merges vượt u32".into()))?;
            ranks.entry((ia, ib)).or_insert(rank);
        }

        // Token đặc biệt
        let mut specials: Vec<(String, u32)> = Vec::new();
        for (id, tok) in vocab.iter().enumerate() {
            let is_special = match token_types.and_then(|t| t.get(id)) {
                Some(&ty) => ty == TOKEN_TYPE_CONTROL || ty == TOKEN_TYPE_USER_DEFINED,
                None => looks_special(tok),
            };
            if is_special {
                specials.push((tok.clone(), id as u32));
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));

        // Bảng byte → id: bắt buộc có đủ 256 token byte-level.
        let mut byte_ids = [u32::MAX; 256];
        let table = byte_table();
        for (b, &c) in table.iter().enumerate() {
            let s: String = c.to_string();
            match token_to_id.get(&s) {
                Some(&id) => byte_ids[b] = id,
                None => {
                    return Err(AppError::Tokenizer(format!(
                        "thiếu token byte-level cho byte {b} ({c:?}) — tokenizer không phải byte-level BPE"
                    )))
                }
            }
        }

        let bos = if (bos as usize) < vocab.len() { bos } else { 0 };
        let eos = if (eos as usize) < vocab.len() { eos } else { 0 };
        let mut stop_ids = vec![eos];
        for name in [
            "<|im_end|>",
            "<|endoftext|>",
            "</s>",
            "<|eot_id|>",
            "<end_of_turn>",
        ] {
            if let Some(&id) = token_to_id.get(name) {
                if !stop_ids.contains(&id) {
                    stop_ids.push(id);
                }
            }
        }

        let detected_template = if token_to_id.contains_key("<start_of_turn>") {
            Template::Gemma
        } else {
            Template::ChatMl
        };

        Ok(Self {
            kind: TokenizerKind::Gpt2Bpe,
            vocab,
            token_to_id,
            ranks,
            specials,
            byte_ids,
            cache: Mutex::new(HashMap::new()),
            stop_ids,
            detected_template,
            bos,
            eos,
        })
    }

    /// Dựng tokenizer SentencePiece BPE (`unigram = false`) hoặc Unigram Viterbi (`unigram = true`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_spm(
        vocab: Vec<String>,
        scores: Option<&[f32]>,
        token_types: Option<&[i32]>,
        bos: u32,
        eos: u32,
        unk: u32,
        add_space_prefix: bool,
        unigram: bool,
    ) -> Result<Self> {
        if vocab.is_empty() {
            return Err(AppError::Tokenizer("bảng từ rỗng".into()));
        }

        let mut token_to_id = HashMap::with_capacity(vocab.len());
        for (id, tok) in vocab.iter().enumerate() {
            let id =
                u32::try_from(id).map_err(|_| AppError::Tokenizer("bảng từ vượt u32".into()))?;
            token_to_id.entry(tok.clone()).or_insert(id);
        }

        let spm = SpmData::build(&vocab, scores, token_types, unk, add_space_prefix);
        let mut specials: Vec<(String, u32)> = Vec::new();
        for (id, tok) in vocab.iter().enumerate() {
            let ty = spm.token_type(id as u32);
            let is_special = match token_types.and_then(|t| t.get(id)) {
                Some(_) => {
                    (ty == TOKEN_TYPE_CONTROL || ty == TOKEN_TYPE_USER_DEFINED)
                        && parse_byte_fallback_token(tok).is_none()
                }
                None => looks_special(tok),
            };
            if is_special {
                specials.push((tok.clone(), id as u32));
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));

        let bos = if (bos as usize) < vocab.len() { bos } else { 0 };
        let eos = if (eos as usize) < vocab.len() { eos } else { 0 };
        let mut stop_ids = vec![eos];
        for name in [
            "<|im_end|>",
            "<|endoftext|>",
            "</s>",
            "<|eot_id|>",
            "<end_of_turn>",
        ] {
            if let Some(&id) = token_to_id.get(name) {
                if !stop_ids.contains(&id) {
                    stop_ids.push(id);
                }
            }
        }

        let detected_template = if token_to_id.contains_key("<start_of_turn>") {
            Template::Gemma
        } else if token_to_id.contains_key("<|im_start|>") {
            Template::ChatMl
        } else {
            Template::Llama2
        };

        let byte_ids = spm.byte_ids;
        let kind = if unigram {
            TokenizerKind::SpmUnigram(spm)
        } else {
            TokenizerKind::SpmBpe(spm)
        };

        Ok(Self {
            kind,
            vocab,
            token_to_id,
            ranks: HashMap::new(),
            specials,
            byte_ids,
            cache: Mutex::new(HashMap::new()),
            stop_ids,
            detected_template,
            bos,
            eos,
        })
    }

    pub fn detected_template(&self) -> Template {
        self.detected_template
    }

    pub fn model_kind(&self) -> &'static str {
        match self.kind {
            TokenizerKind::Gpt2Bpe => "gpt2",
            TokenizerKind::SpmBpe(_) => "llama",
            TokenizerKind::SpmUnigram(_) => "unigram",
        }
    }

    /// Đọc tokenizer từ metadata GGUF (`gpt2`, `llama`, `spm`, `t5`, `unigram`).
    pub fn from_gguf(g: &GgufFile) -> Result<Self> {
        let m = g.metadata();
        let model_kind = m.require_str("tokenizer.ggml.model")?;

        let vocab = string_array(m.require("tokenizer.ggml.tokens")?)
            .ok_or_else(|| AppError::MissingMetadata("tokenizer.ggml.tokens".into()))?;

        let token_types = m.get("tokenizer.ggml.token_type").and_then(|v| match v {
            Value::Array(a) => Some(
                a.items
                    .iter()
                    .map(|x| x.as_u64().unwrap_or(0) as i32)
                    .collect::<Vec<_>>(),
            ),
            _ => None,
        });

        let bos = m
            .opt_u32("tokenizer.ggml.bos_token_id")
            .or_else(|| m.opt_u32("tokenizer.ggml.eos_token_id"))
            .unwrap_or(0);
        let eos = m.opt_u32("tokenizer.ggml.eos_token_id").unwrap_or(bos);

        let mut bpe = match model_kind {
            "gpt2" => {
                let merges = match m.get("tokenizer.ggml.merges") {
                    Some(v) => string_array(v).unwrap_or_default(),
                    None => Vec::new(),
                };
                Self::new(vocab, &merges, token_types.as_deref(), bos, eos)?
            }
            "llama" | "spm" | "t5" | "unigram" => {
                let scores = m.get("tokenizer.ggml.scores").and_then(|v| match v {
                    Value::Array(a) => Some(
                        a.items
                            .iter()
                            .map(|x| x.as_f64().unwrap_or(0.0) as f32)
                            .collect::<Vec<_>>(),
                    ),
                    _ => None,
                });
                let unk = m.opt_u32("tokenizer.ggml.unknown_token_id").unwrap_or(0);
                let add_space_prefix = m
                    .opt_bool("tokenizer.ggml.add_space_prefix")
                    .unwrap_or(true);
                let unigram = matches!(model_kind, "t5" | "unigram");
                Self::new_spm(
                    vocab,
                    scores.as_deref(),
                    token_types.as_deref(),
                    bos,
                    eos,
                    unk,
                    add_space_prefix,
                    unigram,
                )?
            }
            other => {
                return Err(AppError::Tokenizer(format!(
                    "tokenizer.ggml.model = `{other}` không hỗ trợ (hỗ trợ: gpt2, llama, spm, t5, unigram)"
                )));
            }
        };
        bpe.detected_template = Template::detect_from_gguf(g);
        Ok(bpe)
    }

    pub fn vocab_len(&self) -> usize {
        self.vocab.len()
    }

    pub fn token(&self, id: u32) -> Option<&str> {
        self.vocab.get(id as usize).map(String::as_str)
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    pub fn specials(&self) -> &[(String, u32)] {
        &self.specials
    }

    /// Mã hoá văn bản thành danh sách id, không thêm BOS/EOS.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut is_first_seg = true;
        for seg in self.split_specials(text) {
            match seg {
                Segment::Special(id) => out.push(id),
                Segment::Plain(s) => match &self.kind {
                    TokenizerKind::Gpt2Bpe => self.encode_plain(&s, &mut out),
                    TokenizerKind::SpmBpe(spm) => {
                        let prepend = spm.add_space_prefix && is_first_seg;
                        encode_spm_bpe(&s, prepend, &self.token_to_id, spm, &mut out);
                    }
                    TokenizerKind::SpmUnigram(spm) => {
                        let prepend = spm.add_space_prefix && is_first_seg;
                        encode_spm_unigram(&s, prepend, &self.token_to_id, spm, &mut out);
                    }
                },
            }
            is_first_seg = false;
        }
        out
    }

    /// Mã hoá và thêm BOS ở đầu (dùng cho `generate`).
    pub fn encode_with_bos(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 1);
        ids.push(self.bos);
        ids.extend(self.encode(text));
        ids
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        // Đúng chuẩn GPT-2: tách sơ bộ trên văn bản gốc, rồi mới ánh xạ byte.
        for piece in pretok::split(text) {
            if let Ok(guard) = self.cache.lock() {
                if let Some(cached) = guard.get(&piece) {
                    out.extend_from_slice(cached);
                    continue;
                }
            }

            let mut ids: Vec<u32> = piece
                .as_bytes()
                .iter()
                .map(|&b| self.byte_ids[b as usize])
                .collect();
            self.bpe_merge(&mut ids);

            if let Ok(mut guard) = self.cache.lock() {
                if guard.len() < MAX_CACHE_ENTRIES {
                    guard.insert(piece, ids.clone());
                }
            }
            out.extend(ids);
        }
    }

    fn bpe_merge(&self, ids: &mut Vec<u32>) {
        while ids.len() > 1 {
            let mut best: Option<(usize, u32)> = None; // (vị trí, hạng)
            for i in 0..ids.len() - 1 {
                if let Some(&rank) = self.ranks.get(&(ids[i], ids[i + 1])) {
                    if best.is_none_or(|(_, r)| rank < r) {
                        best = Some((i, rank));
                    }
                }
            }
            let Some((pos, _)) = best else { break };
            let Some(merged) = self.merge_token_id(ids[pos], ids[pos + 1]) else {
                break;
            };
            ids.splice(pos..pos + 2, [merged]);
        }
    }

    /// Tìm id của token ghép `a‖b` theo bảng từ.
    fn merge_token_id(&self, a: u32, b: u32) -> Option<u32> {
        let sa = self.vocab.get(a as usize)?;
        let sb = self.vocab.get(b as usize)?;
        let joined = format!("{sa}{sb}");
        self.token_to_id.get(&joined).copied()
    }

    /// Giải mã danh sách id thành văn bản UTF-8.
    /// Token kết thúc sinh (EOS hoặc token điều khiển dừng ChatML).
    pub fn is_stop(&self, id: u32) -> bool {
        if id == self.eos {
            return true;
        }
        // ChatML/Qwen/Gemma thường dùng thêm <|im_end|>/<|endoftext|>/<end_of_turn>.
        matches!(
            self.vocab.get(id as usize).map(|s| s.as_str()),
            Some("<|im_end|>")
                | Some("<|endoftext|>")
                | Some("</s>")
                | Some("<|eot_id|>")
                | Some("<end_of_turn>")
        )
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 2);
        for &id in ids {
            self.decode_token_bytes(id, &mut bytes);
        }
        let slice = match &self.kind {
            TokenizerKind::SpmBpe(spm) | TokenizerKind::SpmUnigram(spm)
                if spm.add_space_prefix
                    && !ids.is_empty()
                    && !self.is_special_id(ids[0])
                    && bytes.first() == Some(&b' ') =>
            {
                &bytes[1..]
            }
            _ => &bytes[..],
        };
        String::from_utf8_lossy(slice).into_owned()
    }

    /// Giải mã một token và trả về phần UTF-8 đã hoàn chỉnh.
    ///
    /// Byte chưa tạo thành ký tự UTF-8 hợp lệ được giữ lại trong `pending`
    /// để ghép với token sau (tránh in U+FFFD khi cắt giữa ký tự tiếng Việt).
    pub fn decode_one(&self, id: u32, pending: &mut Vec<u8>) -> String {
        self.decode_token_bytes(id, pending);
        drain_valid_utf8(pending)
    }

    /// Xả phần byte còn đọng sau khi kết thúc sinh.
    pub fn flush_pending(&self, pending: &mut Vec<u8>) -> String {
        if pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(pending).into_owned();
        pending.clear();
        s
    }

    /// Chuỗi token thô theo `id`.
    pub fn token_str(&self, id: u32) -> Option<&str> {
        self.vocab.get(id as usize).map(String::as_str)
    }

    /// Kiểm tra token có phải token đặc biệt / điều khiển không.
    pub fn is_special_id(&self, id: u32) -> bool {
        id == self.bos || id == self.eos || self.specials.iter().any(|(_, sp_id)| *sp_id == id)
    }

    /// Giải mã token thường (không phải token đặc biệt) thành byte UTF-8 thô.
    pub fn token_raw_bytes(&self, id: u32) -> Option<Vec<u8>> {
        if id as usize >= self.vocab.len() || self.is_special_id(id) {
            return None;
        }
        let mut out = Vec::new();
        self.decode_token_bytes(id, &mut out);
        if out.is_empty() {
            None
        } else {
            Some(out)
        }
    }

    /// Ghi byte dùng để khớp ngữ pháp vào buffer `out` (**0 cấp phát heap** nếu `out` đủ dung lượng).
    pub fn grammar_token_bytes_into(&self, id: u32, out: &mut Vec<u8>) -> bool {
        out.clear();
        let Some(tok) = self.vocab.get(id as usize) else {
            return false;
        };
        if id == self.bos || id == self.eos {
            return false;
        }
        if tok.starts_with("<|") && tok.ends_with("|>") {
            return false;
        }
        if tok == "<thinkprobe>" || tok == "</thinkprobe>" {
            return false;
        }
        if self.specials.iter().any(|(_, sp_id)| *sp_id == id) {
            if tok == "<tool_call>" || tok == "</tool_call>" {
                out.extend_from_slice(tok.as_bytes());
                return true;
            }
            return false;
        }
        if let TokenizerKind::SpmBpe(spm) | TokenizerKind::SpmUnigram(spm) = &self.kind {
            let ty = spm.token_type(id);
            if ty == TOKEN_TYPE_UNKNOWN || ty == TOKEN_TYPE_UNUSED || ty == TOKEN_TYPE_CONTROL {
                return false;
            }
        }
        self.decode_token_bytes(id, out);
        !out.is_empty()
    }

    /// Byte dùng để khớp ngữ pháp: loại trừ EOS/ChatML control (`<|...|>`), giữ `<tool_call>`/`</tool_call>`.
    pub fn grammar_token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        if self.grammar_token_bytes_into(id, &mut out) {
            Some(out)
        } else {
            None
        }
    }

    /// Slice tĩnh các token dừng hợp lệ (không cấp phát heap).
    pub fn stop_token_ids_ref(&self) -> &[u32] {
        &self.stop_ids
    }

    /// Danh sách token dừng hợp lệ (bao gồm `eos` và `<|im_end|>`/`<|endoftext|>`/`</s>`/`<|eot_id|>` nếu có).
    pub fn stop_token_ids(&self) -> Vec<u32> {
        self.stop_ids.clone()
    }

    /// Hash FNV-1a 64-bit tất định của toàn bộ bảng từ + `bos`/`eos` (kiểm tra tương thích Speculative).
    pub fn vocab_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        mix(&mut h, &(self.vocab.len() as u64).to_le_bytes());
        mix(&mut h, &self.bos.to_le_bytes());
        mix(&mut h, &self.eos.to_le_bytes());
        for tok in &self.vocab {
            mix(&mut h, tok.as_bytes());
            mix(&mut h, &[0xff]);
        }
        h
    }

    fn decode_token_bytes(&self, id: u32, out: &mut Vec<u8>) {
        let Some(tok) = self.vocab.get(id as usize) else {
            return;
        };
        match &self.kind {
            TokenizerKind::Gpt2Bpe => {
                for c in tok.chars() {
                    match char_table().get(&c) {
                        Some(&b) => out.push(b),
                        None => {
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                }
            }
            TokenizerKind::SpmBpe(spm) | TokenizerKind::SpmUnigram(spm) => {
                decode_spm_token_bytes(tok, spm.token_type(id), out);
            }
        }
    }

    fn split_specials(&self, text: &str) -> Vec<Segment> {
        let mut out = Vec::new();
        if self.specials.is_empty() {
            out.push(Segment::Plain(text.to_string()));
            return out;
        }

        let mut pos = 0usize;
        let mut plain_start = 0usize;
        while pos < text.len() {
            let rest = &text[pos..];
            let mut matched: Option<(usize, u32)> = None;
            for (sp, id) in &self.specials {
                if rest.starts_with(sp.as_str()) {
                    matched = Some((sp.len(), *id));
                    break;
                }
            }
            match matched {
                Some((len, id)) => {
                    if plain_start < pos {
                        out.push(Segment::Plain(text[plain_start..pos].to_string()));
                    }
                    out.push(Segment::Special(id));
                    pos += len;
                    plain_start = pos;
                }
                None => {
                    // Nhảy qua một ký tự nguyên vẹn (không cắt giữa UTF-8).
                    let step = rest.chars().next().map_or(1, |c| c.len_utf8());
                    pos += step;
                }
            }
        }
        if plain_start < text.len() {
            out.push(Segment::Plain(text[plain_start..].to_string()));
        }
        out
    }
}

enum Segment {
    Plain(String),
    Special(u32),
}

fn looks_special(tok: &str) -> bool {
    tok.len() > 3
        && tok.starts_with('<')
        && tok.ends_with('>')
        && spm::parse_byte_fallback_token(tok).is_none()
}

fn string_array(v: &Value) -> Option<Vec<String>> {
    let arr = v.as_array()?;
    let mut out = Vec::with_capacity(arr.items.len());
    for item in &arr.items {
        out.push(item.as_str()?.to_string());
    }
    Some(out)
}

fn drain_valid_utf8(buf: &mut Vec<u8>) -> String {
    // Tìm tiền tố UTF-8 hợp lệ dài nhất.
    let mut valid = 0usize;
    let mut i = 0usize;
    while i < buf.len() {
        let n = match buf[i] {
            0x00..=0x7F => 1,
            0xC2..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF4 => 4,
            _ => {
                // byte không thể bắt đầu chuỗi UTF-8 hợp lệ -> bỏ qua byte này
                let s = String::from_utf8_lossy(&buf[..=i]).into_owned();
                buf.drain(..=i);
                return s;
            }
        };
        if i + n > buf.len() {
            break; // thiếu byte đuôi, chờ token sau
        }
        if std::str::from_utf8(&buf[i..i + n]).is_err() {
            let s = String::from_utf8_lossy(&buf[..=i]).into_owned();
            buf.drain(..=i);
            return s;
        }
        i += n;
        valid = i;
    }
    if valid == 0 {
        return String::new();
    }
    let s = String::from_utf8(buf[..valid].to_vec()).expect("prefix đã kiểm tra UTF-8");
    buf.drain(..valid);
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::bytes::byte_to_char;

    /// Dựng một BPE byte-level tối thiểu: 256 token byte + vài merge.
    fn tiny_bpe() -> Bpe {
        let mut vocab: Vec<String> = (0..256)
            .map(|b| byte_to_char(b as u8).to_string())
            .collect();
        // 256..: token ghép
        let mut merges = Vec::new();
        for (a, b) in [("c", "h"), ("ch", "a"), ("a", "y")] {
            merges.push(format!("{a} {b}"));
            vocab.push(format!("{a}{b}"));
        }
        Bpe::new(vocab, &merges, None, 0, 1).unwrap()
    }

    #[test]
    fn roundtrip_ascii() {
        let bpe = tiny_bpe();
        for s in ["chay", "ch a y", "", "xyz", "a  b", "Chay!"] {
            assert_eq!(bpe.decode(&bpe.encode(s)), s, "lỗi ở {s:?}");
        }
    }

    #[test]
    fn roundtrip_vietnamese() {
        let bpe = tiny_bpe();
        for s in [
            "ăn chay mỗi ngày",
            "Thiền hành và hơi thở",
            "Giá 25.000đ — rẻ quá!",
            "Nhất Hạnh (1926–2022)",
        ] {
            assert_eq!(bpe.decode(&bpe.encode(s)), s, "lỗi ở {s:?}");
        }
    }

    #[test]
    fn merges_are_applied() {
        let bpe = tiny_bpe();
        let ids = bpe.encode("chay");
        // "ch" và "ay"… tuỳ bảng, nhưng phải ngắn hơn 4 ký tự
        assert!(ids.len() <= 2, "ids = {ids:?}");
    }

    #[test]
    fn special_tokens_are_atomic() {
        let mut vocab: Vec<String> = (0..256)
            .map(|b| byte_to_char(b as u8).to_string())
            .collect();
        vocab.push("<|im_end|>".into());
        let special_id = (vocab.len() - 1) as u32;
        let types: Vec<i32> = (0..vocab.len())
            .map(|i| if i as u32 == special_id { 3 } else { 1 })
            .collect();
        let bpe = Bpe::new(vocab, &[], Some(&types), 0, 1).unwrap();

        let ids = bpe.encode("chào<|im_end|>bạn");
        assert!(ids.contains(&special_id), "ids = {ids:?}");
        assert_eq!(
            bpe.decode(&ids),
            "chào<|im_end|>bạn",
            "token đặc biệt phải giải mã đúng"
        );
        assert_eq!(ids.iter().filter(|&&i| i == special_id).count(), 1);
    }

    #[test]
    fn missing_byte_token_is_an_error() {
        // Bảng từ chỉ có 10 token → không đủ 256 byte
        let vocab: Vec<String> = (0..10).map(|i| byte_to_char(i).to_string()).collect();
        let err = Bpe::new(vocab, &[], None, 0, 0).unwrap_err();
        assert!(err.to_string().contains("byte-level"), "{err}");
    }

    #[test]
    fn rejects_malformed_merge() {
        let vocab: Vec<String> = (0..256)
            .map(|b| byte_to_char(b as u8).to_string())
            .collect();
        let err = Bpe::new(vocab, &["thieu-dau-cach".into()], None, 0, 0).unwrap_err();
        assert!(err.to_string().contains("merge"), "{err}");
    }

    #[test]
    fn unknown_merge_targets_are_skipped() {
        let vocab: Vec<String> = (0..256)
            .map(|b| byte_to_char(b as u8).to_string())
            .collect();
        // Merge trỏ tới token không tồn tại → bỏ qua, không lỗi
        let bpe = Bpe::new(vocab, &["a khong_ton_tai".into()], None, 0, 0).unwrap();
        assert_eq!(bpe.ranks.len(), 0);
    }

    #[test]
    fn test_vi_roundtrip() {
        let bpe = tiny_bpe();
        let samples = [
            "Xin chào Việt Nam",
            "Ăn chay mỗi ngày tốt cho sức khoẻ",
            "Đường phố Hà Nội buổi sáng sớm",
            "Trời mưa lất phất bên hiên nhà",
            "Cà phê sữa đá không đường",
            "Chúc mừng năm mới bình an",
            "Tiếng Việt có sáu thanh điệu",
            "Dự án hoàn thành đúng tiến độ",
            "Đọc sách giúp mở rộng tầm nhìn",
            "Mùa thu lá vàng rơi đầy sân",
        ];
        for i in 0..1000 {
            let s = format!("{} — mẫu số {i}.", samples[i % samples.len()]);
            assert_eq!(bpe.decode(&bpe.encode(&s)), s, "lỗi ở câu {i}");
        }
    }

    #[test]
    fn test_special_im_start_assistant() {
        let mut vocab: Vec<String> = (0..256)
            .map(|b| byte_to_char(b as u8).to_string())
            .collect();
        vocab.push("<|im_start|>".into());
        let im_start_id = (vocab.len() - 1) as u32;
        vocab.push("assistant".into());
        let assistant_id = (vocab.len() - 1) as u32;
        let mut types = vec![1i32; 256];
        types.push(3);
        types.push(1);
        let bpe = Bpe::new(vocab, &[], Some(&types), 0, 1).unwrap();
        let ids = bpe.encode("<|im_start|>assistant");
        assert_eq!(ids[0], im_start_id);
        assert!(ids.len() > 1);
        let _ = assistant_id;
    }

    #[test]
    fn piece_cache_is_bounded_at_10000() {
        let bpe = tiny_bpe();
        for i in 0..10_050 {
            let s = format!("tu_{i}");
            let first = bpe.encode(&s);
            let second = bpe.encode(&s);
            assert_eq!(first, second);
        }
        let len = bpe.cache.lock().unwrap().len();
        assert!(len <= MAX_CACHE_ENTRIES, "cache len {len} vượt giới hạn");
    }
}
