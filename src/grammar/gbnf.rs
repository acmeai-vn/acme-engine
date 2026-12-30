//! Parser ngữ pháp GBNF tối giản và biểu diễn pushdown mức byte (`docs/B-v4-spec.md §6.1`).

use std::collections::{HashMap, HashSet};

use crate::error::{AppError, Result};

/// Tập 256 byte dưới dạng bitmask 4 × `u64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ByteSet {
    pub bits: [u64; 4],
}

impl ByteSet {
    pub const fn empty() -> Self {
        Self { bits: [0; 4] }
    }

    pub const fn singleton(b: u8) -> Self {
        let mut bits = [0u64; 4];
        bits[(b as usize) >> 6] |= 1u64 << ((b as usize) & 63);
        Self { bits }
    }

    pub fn insert(&mut self, b: u8) {
        self.bits[(b as usize) >> 6] |= 1u64 << ((b as usize) & 63);
    }

    pub fn remove(&mut self, b: u8) {
        self.bits[(b as usize) >> 6] &= !(1u64 << ((b as usize) & 63));
    }

    pub fn contains(&self, b: u8) -> bool {
        (self.bits[(b as usize) >> 6] >> ((b as usize) & 63)) & 1 != 0
    }

    pub fn union(&self, other: &Self) -> Self {
        Self {
            bits: [
                self.bits[0] | other.bits[0],
                self.bits[1] | other.bits[1],
                self.bits[2] | other.bits[2],
                self.bits[3] | other.bits[3],
            ],
        }
    }

    pub fn intersect(&self, other: &Self) -> Self {
        Self {
            bits: [
                self.bits[0] & other.bits[0],
                self.bits[1] & other.bits[1],
                self.bits[2] & other.bits[2],
                self.bits[3] & other.bits[3],
            ],
        }
    }

    pub fn union_assign(&mut self, other: &Self) {
        for i in 0..4 {
            self.bits[i] |= other.bits[i];
        }
    }

    pub fn range(lo: u8, hi: u8) -> Self {
        let mut s = Self::empty();
        for b in lo..=hi {
            s.insert(b);
        }
        s
    }

    pub fn is_empty(&self) -> bool {
        self.bits == [0; 4]
    }
}

/// Phần tử trong một nhánh chọn của luật ngữ pháp.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Element {
    ByteSet(ByteSet),
    RuleRef(u16),
}

/// Một luật sản xuất: `name ::= alt_0 | alt_1 | ...`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Rule {
    pub name: String,
    pub alts: Vec<Vec<Element>>,
}

/// Ngữ pháp mức byte đã biên dịch.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Grammar {
    pub rules: Vec<Rule>,
    pub root: u16,
}

impl Grammar {
    /// Tạo rule mới (ban đầu rỗng) và trả về chỉ số.
    pub fn alloc_rule(&mut self, name: impl Into<String>) -> Result<u16> {
        let idx = u16::try_from(self.rules.len())
            .map_err(|_| AppError::Grammar("số lượng luật ngữ pháp vượt quá 65535".into()))?;
        self.rules.push(Rule {
            name: name.into(),
            alts: Vec::new(),
        });
        Ok(idx)
    }

    /// Lấy chỉ số luật `"root"`, hoặc lỗi nếu chưa định nghĩa.
    pub fn validate(&self) -> Result<()> {
        if self.rules.is_empty() || (self.root as usize) >= self.rules.len() {
            return Err(AppError::Grammar(
                "ngữ pháp rỗng hoặc thiếu luật root".into(),
            ));
        }
        for r in &self.rules {
            if r.alts.is_empty() {
                return Err(AppError::Grammar(format!(
                    "luật `{}` chưa có nhánh sản xuất",
                    r.name
                )));
            }
            for alt in &r.alts {
                for el in alt {
                    if let Element::RuleRef(id) = el {
                        if (*id as usize) >= self.rules.len() {
                            return Err(AppError::Grammar(format!(
                                "luật `{}` tham chiếu rule id không tồn tại: {id}",
                                r.name
                            )));
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// Thêm rule `__utf8_mb` nhận mọi ký tự UTF-8 nhiều byte (tiếng Việt/Unicode) không nằm trong `excluded_cp`.
pub(crate) fn add_utf8_multibyte_alts(
    g: &mut Grammar,
    target_rule: u16,
    ascii_allowed: ByteSet,
    cont_rule: u16,
) -> Result<()> {
    if !ascii_allowed.is_empty() {
        g.rules[target_rule as usize]
            .alts
            .push(vec![Element::ByteSet(ascii_allowed)]);
    }
    // UTF-8 2 byte: [C2..DF] [80..BF]
    g.rules[target_rule as usize].alts.push(vec![
        Element::ByteSet(ByteSet::range(0xC2, 0xDF)),
        Element::RuleRef(cont_rule),
    ]);
    // UTF-8 3 byte: [E0..EF] [80..BF] [80..BF]
    g.rules[target_rule as usize].alts.push(vec![
        Element::ByteSet(ByteSet::range(0xE0, 0xEF)),
        Element::RuleRef(cont_rule),
        Element::RuleRef(cont_rule),
    ]);
    // UTF-8 4 byte: [F0..F4] [80..BF] [80..BF] [80..BF]
    g.rules[target_rule as usize].alts.push(vec![
        Element::ByteSet(ByteSet::range(0xF0, 0xF4)),
        Element::RuleRef(cont_rule),
        Element::RuleRef(cont_rule),
        Element::RuleRef(cont_rule),
    ]);
    Ok(())
}

/// Biên dịch chuỗi ngữ pháp **GBNF** (`rule ::= alt1 | alt2`) thành [`Grammar`].
pub fn parse_gbnf(src: &str) -> Result<Grammar> {
    let mut builder = GbnfParser::new(src)?;
    builder.parse_all()
}

struct GbnfParser<'a> {
    bytes: &'a [u8],
    src: &'a str,
    pos: usize,
    grammar: Grammar,
    names: HashMap<String, u16>,
    defined: HashSet<u16>,
    utf8_cont_rule: Option<u16>,
    synth_counter: usize,
}

impl<'a> GbnfParser<'a> {
    fn new(src: &'a str) -> Result<Self> {
        let g = Grammar {
            rules: Vec::new(),
            root: 0,
        };
        Ok(Self {
            bytes: src.as_bytes(),
            src,
            pos: 0,
            grammar: g,
            names: HashMap::new(),
            defined: HashSet::new(),
            utf8_cont_rule: None,
            synth_counter: 0,
        })
    }

    fn err(&self, msg: &str) -> AppError {
        AppError::Grammar(format!("GBNF lỗi tại byte {}: {msg}", self.pos))
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws_inline(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r') {
                self.pos += 1;
            } else if b == b'#' {
                while let Some(c) = self.peek() {
                    if c == b'\n' {
                        break;
                    }
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn skip_ws_and_newlines(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else if b == b'#' {
                while let Some(c) = self.peek() {
                    self.pos += 1;
                    if c == b'\n' {
                        break;
                    }
                }
            } else {
                break;
            }
        }
    }

    fn get_or_alloc_rule(&mut self, name: &str) -> Result<u16> {
        if let Some(&id) = self.names.get(name) {
            return Ok(id);
        }
        let id = self.grammar.alloc_rule(name)?;
        self.names.insert(name.to_string(), id);
        Ok(id)
    }

    fn alloc_synth_rule(&mut self, prefix: &str) -> Result<u16> {
        let name = format!("__{prefix}_{}", self.synth_counter);
        self.synth_counter += 1;
        let id = self.grammar.alloc_rule(name)?;
        self.defined.insert(id);
        Ok(id)
    }

    fn ensure_utf8_cont(&mut self) -> Result<u16> {
        if let Some(id) = self.utf8_cont_rule {
            return Ok(id);
        }
        let id = self.alloc_synth_rule("utf8_cont")?;
        self.grammar.rules[id as usize]
            .alts
            .push(vec![Element::ByteSet(ByteSet::range(0x80, 0xBF))]);
        self.utf8_cont_rule = Some(id);
        Ok(id)
    }

    fn parse_ident(&mut self) -> Result<String> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || b == b'_' || b == b'-' {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(self.err("mong đợi tên non-terminal"));
        }
        Ok(self.src[start..self.pos].to_string())
    }

    fn parse_all(&mut self) -> Result<Grammar> {
        let mut first_rule = None;
        loop {
            self.skip_ws_and_newlines();
            if self.pos >= self.bytes.len() {
                break;
            }
            let name = self.parse_ident()?;
            self.skip_ws_inline();
            if !self.bytes[self.pos..].starts_with(b"::=") {
                return Err(self.err(&format!("thiếu `::=` sau tên luật `{name}`")));
            }
            self.pos += 3;
            let rule_id = self.get_or_alloc_rule(&name)?;
            if first_rule.is_none() {
                first_rule = Some(rule_id);
            }
            self.defined.insert(rule_id);

            let alts = self.parse_alts(false)?;
            if alts.is_empty() {
                return Err(self.err(&format!("luật `{name}` rỗng")));
            }
            self.grammar.rules[rule_id as usize].alts.extend(alts);
        }

        let root = if let Some(&id) = self.names.get("root") {
            id
        } else if let Some(first) = first_rule {
            first
        } else {
            return Err(AppError::Grammar("ngữ pháp GBNF rỗng".into()));
        };
        self.grammar.root = root;

        for (name, id) in &self.names {
            if !self.defined.contains(id) {
                return Err(AppError::Grammar(format!(
                    "non-terminal `{name}` được tham chiếu nhưng chưa định nghĩa"
                )));
            }
        }
        self.grammar.validate()?;
        Ok(self.grammar.clone())
    }

    fn parse_alts(&mut self, inside_group: bool) -> Result<Vec<Vec<Element>>> {
        let mut alts = Vec::new();
        loop {
            let seq = self.parse_seq(inside_group)?;
            alts.push(seq);
            if inside_group {
                self.skip_ws_and_newlines();
            } else {
                self.skip_ws_inline();
            }
            if self.peek() == Some(b'|') {
                self.pos += 1;
            } else {
                break;
            }
        }
        Ok(alts)
    }

    fn parse_seq(&mut self, inside_group: bool) -> Result<Vec<Element>> {
        let mut out = Vec::new();
        loop {
            if inside_group {
                self.skip_ws_and_newlines();
            } else {
                self.skip_ws_inline();
            }
            let Some(b) = self.peek() else {
                break;
            };
            if b == b'|' || (inside_group && b == b')') || (!inside_group && b == b'\n') {
                break;
            }
            if !inside_group && self.looks_like_next_rule() {
                break;
            }

            let mut atom = self.parse_atom()?;
            self.skip_ws_inline();
            match self.peek() {
                Some(b'*') => {
                    self.pos += 1;
                    let star = self.alloc_synth_rule("star")?;
                    let mut rec = atom;
                    rec.push(Element::RuleRef(star));
                    self.grammar.rules[star as usize].alts.push(rec);
                    self.grammar.rules[star as usize].alts.push(Vec::new());
                    out.push(Element::RuleRef(star));
                }
                Some(b'+') => {
                    self.pos += 1;
                    let star = self.alloc_synth_rule("star")?;
                    let mut rec = atom.clone();
                    rec.push(Element::RuleRef(star));
                    self.grammar.rules[star as usize].alts.push(rec);
                    self.grammar.rules[star as usize].alts.push(Vec::new());
                    out.extend(atom);
                    out.push(Element::RuleRef(star));
                }
                Some(b'?') => {
                    self.pos += 1;
                    let opt = self.alloc_synth_rule("opt")?;
                    self.grammar.rules[opt as usize].alts.push(atom);
                    self.grammar.rules[opt as usize].alts.push(Vec::new());
                    out.push(Element::RuleRef(opt));
                }
                _ => out.append(&mut atom),
            }
        }
        Ok(out)
    }

    fn looks_like_next_rule(&self) -> bool {
        let mut i = self.pos;
        if i >= self.bytes.len()
            || !(self.bytes[i].is_ascii_alphanumeric() || self.bytes[i] == b'_')
        {
            return false;
        }
        while i < self.bytes.len()
            && (self.bytes[i].is_ascii_alphanumeric()
                || self.bytes[i] == b'_'
                || self.bytes[i] == b'-')
        {
            i += 1;
        }
        while i < self.bytes.len() && matches!(self.bytes[i], b' ' | b'\t') {
            i += 1;
        }
        self.bytes[i..].starts_with(b"::=")
    }

    fn parse_atom(&mut self) -> Result<Vec<Element>> {
        match self.peek() {
            Some(b'"') => self.parse_literal(),
            Some(b'[') => self.parse_char_class(),
            Some(b'(') => {
                self.pos += 1;
                let alts = self.parse_alts(true)?;
                self.skip_ws_and_newlines();
                if self.peek() != Some(b')') {
                    return Err(self.err("thiếu dấu ')' đóng nhóm"));
                }
                self.pos += 1;
                let grp = self.alloc_synth_rule("grp")?;
                self.grammar.rules[grp as usize].alts = alts;
                Ok(vec![Element::RuleRef(grp)])
            }
            Some(b) if b.is_ascii_alphabetic() || b == b'_' => {
                let name = self.parse_ident()?;
                let id = self.get_or_alloc_rule(&name)?;
                Ok(vec![Element::RuleRef(id)])
            }
            Some(b) => Err(self.err(&format!("ký tự không hợp lệ trong rule: '{}'", b as char))),
            None => Err(self.err("kết thúc file bất ngờ")),
        }
    }

    fn parse_literal(&mut self) -> Result<Vec<Element>> {
        self.pos += 1; // '"'
        let mut out = Vec::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                let ch = self.parse_escaped_char()?;
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                for &eb in s.as_bytes() {
                    out.push(Element::ByteSet(ByteSet::singleton(eb)));
                }
            } else {
                self.pos += 1;
                out.push(Element::ByteSet(ByteSet::singleton(b)));
            }
        }
        Err(self.err("chuỗi literal thiếu dấu '\"' đóng"))
    }

    fn parse_char_class(&mut self) -> Result<Vec<Element>> {
        self.pos += 1; // '['
        let negate = self.peek() == Some(b'^');
        if negate {
            self.pos += 1;
        }
        let mut ascii_set = ByteSet::empty();
        let mut unicode_excluded: Vec<char> = Vec::new();
        let mut prev: Option<u32> = None;

        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b']'
                && (prev.is_some() || !ascii_set.is_empty() || !unicode_excluded.is_empty())
            {
                self.pos += 1;
                if negate {
                    let mut allowed = ByteSet::empty();
                    for c in 0x09u8..=0x7Eu8 {
                        if (c == b'\t' || c >= 0x20) && !ascii_set.contains(c) {
                            allowed.insert(c);
                        }
                    }
                    // Hỗ trợ ký tự UTF-8 đa byte (tiếng Việt) nằm trong lớp phủ định [^...]
                    let cont = self.ensure_utf8_cont()?;
                    let cls_rule = self.alloc_synth_rule("negcls")?;
                    add_utf8_multibyte_alts(&mut self.grammar, cls_rule, allowed, cont)?;
                    return Ok(vec![Element::RuleRef(cls_rule)]);
                } else {
                    return Ok(vec![Element::ByteSet(ascii_set)]);
                }
            }
            if b == b'-' && prev.is_some() && self.bytes.get(self.pos + 1) != Some(&b']') {
                self.pos += 1;
                let hi_cp = self.parse_class_char()?;
                let lo_cp = prev.take().unwrap_or(hi_cp);
                if lo_cp <= hi_cp && hi_cp <= 0x7F {
                    for c in (lo_cp as u8)..=(hi_cp as u8) {
                        ascii_set.insert(c);
                    }
                } else {
                    return Err(self.err("khoảng ký tự trong [...] không hợp lệ"));
                }
                continue;
            }
            let cp = self.parse_class_char()?;
            if cp <= 0x7F {
                ascii_set.insert(cp as u8);
            } else if let Some(ch) = char::from_u32(cp) {
                unicode_excluded.push(ch);
            }
            prev = Some(cp);
        }
        Err(self.err("lớp ký tự [...] thiếu ']' đóng"))
    }

    fn parse_class_char(&mut self) -> Result<u32> {
        let Some(b) = self.peek() else {
            return Err(self.err("kết thúc bất ngờ trong [...]"));
        };
        if b == b'\\' {
            Ok(self.parse_escaped_char()? as u32)
        } else {
            let s = &self.src[self.pos..];
            let ch = s
                .chars()
                .next()
                .ok_or_else(|| self.err("UTF-8 hỏng trong [...]"))?;
            self.pos += ch.len_utf8();
            Ok(ch as u32)
        }
    }

    fn parse_escaped_char(&mut self) -> Result<char> {
        self.pos += 1; // '\'
        let b = self
            .peek()
            .ok_or_else(|| self.err("escape chưa hoàn chỉnh"))?;
        self.pos += 1;
        match b {
            b'n' => Ok('\n'),
            b'r' => Ok('\r'),
            b't' => Ok('\t'),
            b'"' => Ok('"'),
            b'\\' => Ok('\\'),
            b'[' => Ok('['),
            b']' => Ok(']'),
            b'-' => Ok('-'),
            b'x' => {
                let v = self.parse_hex(2)?;
                Ok(v as u8 as char)
            }
            b'u' => {
                let v = self.parse_hex(4)?;
                char::from_u32(v).ok_or_else(|| self.err("mã \\uXXXX không hợp lệ"))
            }
            other => Ok(other as char),
        }
    }

    fn parse_hex(&mut self, n: usize) -> Result<u32> {
        if self.pos + n > self.bytes.len() {
            return Err(self.err("thiếu chữ số hex"));
        }
        let mut v = 0u32;
        for &b in &self.bytes[self.pos..self.pos + n] {
            let d = match b {
                b'0'..=b'9' => (b - b'0') as u32,
                b'a'..=b'f' => (b - b'a' + 10) as u32,
                b'A'..=b'F' => (b - b'A' + 10) as u32,
                _ => return Err(self.err("ký tự hex không hợp lệ")),
            };
            v = (v << 4) | d;
        }
        self.pos += n;
        Ok(v)
    }
}
