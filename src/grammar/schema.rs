//! Biên dịch JSON Schema sang [`Grammar`] mức byte (`docs/B-v4-spec.md §6.1`).

use std::collections::{HashMap, HashSet};

use crate::error::{AppError, Result};
use crate::grammar::gbnf::{add_utf8_multibyte_alts, ByteSet, Element, Grammar};
use crate::json::{write_json_string, JsonValue};

/// Tham chiếu một tool dùng để sinh ngữ pháp `<tool_call>`.
pub struct ToolSchemaRef<'a> {
    pub name: &'a str,
    pub parameters: &'a JsonValue,
}

/// Biên dịch JSON Object tuỳ ý (dùng cho `response_format: { "type": "json_object" }`).
pub fn compile_json_object() -> Grammar {
    let mut b = SchemaBuilder::new();
    let obj_rule = b.json_object_generic().unwrap_or(0);
    b.grammar.root = obj_rule;
    b.grammar
}

/// Biên dịch một JSON Schema sang [`Grammar`].
pub fn compile_json_schema(schema: &JsonValue) -> Result<Grammar> {
    let mut b = SchemaBuilder::new();
    b.register_defs(schema)?;
    let root = b.compile_node(schema, 0)?;
    b.grammar.root = root;
    b.grammar.validate()?;
    Ok(b.grammar)
}

/// Biên dịch ngữ pháp `<tool_call>{"name":...,"arguments":...}</tool_call>`.
///
/// Khi `include_open_tag = false` (chế độ Triggered `tool_choice: auto`),
/// ngữ pháp bắt đầu ngay sau chuỗi `<tool_call>`.
pub fn compile_tool_call_grammar(
    tools: &[ToolSchemaRef<'_>],
    include_open_tag: bool,
) -> Result<Grammar> {
    if tools.is_empty() {
        return Err(AppError::Grammar("danh sách tools rỗng".into()));
    }
    let mut b = SchemaBuilder::new();
    let ws = b.ensure_ws_opt()?;
    let root = b.grammar.alloc_rule("tool_call_root")?;

    for (idx, tool) in tools.iter().enumerate() {
        if tool.name.is_empty() {
            return Err(AppError::Grammar("tên tool không được rỗng".into()));
        }
        b.register_defs(tool.parameters)?;
        let args_rule = b.compile_node(tool.parameters, 0)?;
        let call_rule = b.grammar.alloc_rule(format!("call_{idx}"))?;

        let mut escaped_name = String::new();
        write_json_string(tool.name, &mut escaped_name);

        let mut seq = Vec::new();
        if include_open_tag {
            SchemaBuilder::push_literal(&mut seq, "<tool_call>");
        }
        SchemaBuilder::push_literal(&mut seq, "{");
        seq.push(Element::RuleRef(ws));
        SchemaBuilder::push_literal(&mut seq, "\"name\"");
        seq.push(Element::RuleRef(ws));
        SchemaBuilder::push_literal(&mut seq, ":");
        seq.push(Element::RuleRef(ws));
        SchemaBuilder::push_literal(&mut seq, &escaped_name);
        SchemaBuilder::push_literal(&mut seq, ",");
        seq.push(Element::RuleRef(ws));
        SchemaBuilder::push_literal(&mut seq, "\"arguments\"");
        seq.push(Element::RuleRef(ws));
        SchemaBuilder::push_literal(&mut seq, ":");
        seq.push(Element::RuleRef(ws));
        seq.push(Element::RuleRef(args_rule));
        seq.push(Element::RuleRef(ws));
        SchemaBuilder::push_literal(&mut seq, "}</tool_call>");

        b.grammar.rules[call_rule as usize].alts.push(seq);
        b.grammar.rules[root as usize]
            .alts
            .push(vec![Element::RuleRef(call_rule)]);
    }

    b.grammar.root = root;
    b.grammar.validate()?;
    Ok(b.grammar)
}

const MAX_SCHEMA_DEPTH: usize = 24;

struct SchemaBuilder {
    grammar: Grammar,
    synth: usize,
    ws_opt: Option<u16>,
    utf8_cont: Option<u16>,
    json_string: Option<u16>,
    json_number: Option<u16>,
    json_int: Option<u16>,
    json_bool: Option<u16>,
    json_null: Option<u16>,
    json_value: Option<u16>,
    json_object: Option<u16>,
    json_array: Option<u16>,
    defs_rules: HashMap<String, (JsonValue, u16)>,
    compiled_defs: HashSet<String>,
}

impl SchemaBuilder {
    fn new() -> Self {
        Self {
            grammar: Grammar {
                rules: Vec::new(),
                root: 0,
            },
            synth: 0,
            ws_opt: None,
            utf8_cont: None,
            json_string: None,
            json_number: None,
            json_int: None,
            json_bool: None,
            json_null: None,
            json_value: None,
            json_object: None,
            json_array: None,
            defs_rules: HashMap::new(),
            compiled_defs: HashSet::new(),
        }
    }

    fn alloc(&mut self, prefix: &str) -> Result<u16> {
        let name = format!("s_{prefix}_{}", self.synth);
        self.synth += 1;
        self.grammar.alloc_rule(name)
    }

    fn push_literal(seq: &mut Vec<Element>, s: &str) {
        for &b in s.as_bytes() {
            seq.push(Element::ByteSet(ByteSet::singleton(b)));
        }
    }

    fn ensure_ws_opt(&mut self) -> Result<u16> {
        if let Some(id) = self.ws_opt {
            return Ok(id);
        }
        let id = self.alloc("ws")?;
        self.grammar.rules[id as usize]
            .alts
            .push(vec![Element::ByteSet(ByteSet::singleton(b' '))]);
        self.grammar.rules[id as usize].alts.push(Vec::new());
        self.ws_opt = Some(id);
        Ok(id)
    }

    fn ensure_utf8_cont(&mut self) -> Result<u16> {
        if let Some(id) = self.utf8_cont {
            return Ok(id);
        }
        let id = self.alloc("u8c")?;
        self.grammar.rules[id as usize]
            .alts
            .push(vec![Element::ByteSet(ByteSet::range(0x80, 0xBF))]);
        self.utf8_cont = Some(id);
        Ok(id)
    }

    fn ensure_str_char(&mut self) -> Result<u16> {
        let ch = self.alloc("str_ch")?;
        let cont = self.ensure_utf8_cont()?;

        let mut safe = ByteSet::range(0x20, 0x7E);
        safe.remove(b'"');
        safe.remove(b'\\');
        add_utf8_multibyte_alts(&mut self.grammar, ch, safe, cont)?;

        // Escape JSON hợp lệ: \", \\, \/, \b, \f, \n, \r, \t, \uXXXX
        let mut esc1 = ByteSet::empty();
        for &b in b"\"\\/bfnrt" {
            esc1.insert(b);
        }
        self.grammar.rules[ch as usize].alts.push(vec![
            Element::ByteSet(ByteSet::singleton(b'\\')),
            Element::ByteSet(esc1),
        ]);

        let mut hex = ByteSet::range(b'0', b'9');
        hex.union_assign(&ByteSet::range(b'a', b'f'));
        hex.union_assign(&ByteSet::range(b'A', b'F'));
        self.grammar.rules[ch as usize].alts.push(vec![
            Element::ByteSet(ByteSet::singleton(b'\\')),
            Element::ByteSet(ByteSet::singleton(b'u')),
            Element::ByteSet(hex),
            Element::ByteSet(hex),
            Element::ByteSet(hex),
            Element::ByteSet(hex),
        ]);
        Ok(ch)
    }

    fn ensure_string(&mut self, min_len: Option<usize>, max_len: Option<usize>) -> Result<u16> {
        if min_len.is_none() && max_len.is_none() {
            if let Some(id) = self.json_string {
                return Ok(id);
            }
        }
        let ch = self.ensure_str_char()?;
        let body = self.alloc("str_body")?;
        let rule = self.alloc("string")?;

        let min_l = min_len.unwrap_or(0).min(32);
        let max_l = max_len.map(|m| m.max(min_l).min(32));

        let mut seq = vec![Element::ByteSet(ByteSet::singleton(b'"'))];
        for _ in 0..min_l {
            seq.push(Element::RuleRef(ch));
        }
        match max_l {
            None => {
                // Tail recursion cho chuỗi có độ dài bất kỳ: str_body ::= str_ch str_body | "\""
                self.grammar.rules[body as usize]
                    .alts
                    .push(vec![Element::RuleRef(ch), Element::RuleRef(body)]);
                self.grammar.rules[body as usize]
                    .alts
                    .push(vec![Element::ByteSet(ByteSet::singleton(b'"'))]);
                seq.push(Element::RuleRef(body));
            }
            Some(mx) => {
                let extra = mx - min_l;
                if extra == 0 {
                    seq.push(Element::ByteSet(ByteSet::singleton(b'"')));
                } else {
                    let mut cur = body;
                    for _ in 0..extra {
                        let next = self.alloc("str_opt")?;
                        self.grammar.rules[cur as usize]
                            .alts
                            .push(vec![Element::RuleRef(ch), Element::RuleRef(next)]);
                        self.grammar.rules[cur as usize]
                            .alts
                            .push(vec![Element::ByteSet(ByteSet::singleton(b'"'))]);
                        cur = next;
                    }
                    self.grammar.rules[cur as usize]
                        .alts
                        .push(vec![Element::ByteSet(ByteSet::singleton(b'"'))]);
                    seq.push(Element::RuleRef(body));
                }
            }
        }
        self.grammar.rules[rule as usize].alts.push(seq);
        if min_len.is_none() && max_len.is_none() {
            self.json_string = Some(rule);
        }
        Ok(rule)
    }

    fn ensure_digits_plus(&mut self) -> Result<u16> {
        let digits = ByteSet::range(b'0', b'9');
        let star = self.alloc("dig_s")?;
        self.grammar.rules[star as usize]
            .alts
            .push(vec![Element::ByteSet(digits), Element::RuleRef(star)]);
        self.grammar.rules[star as usize].alts.push(Vec::new());
        let plus = self.alloc("dig_p")?;
        self.grammar.rules[plus as usize]
            .alts
            .push(vec![Element::ByteSet(digits), Element::RuleRef(star)]);
        Ok(plus)
    }

    fn ensure_int(&mut self, allow_neg: bool, allow_zero: bool) -> Result<u16> {
        if allow_neg && allow_zero {
            if let Some(id) = self.json_int {
                return Ok(id);
            }
        }
        let digits = ByteSet::range(b'0', b'9');
        let pos19 = ByteSet::range(b'1', b'9');
        let dig_star = self.alloc("int_ds")?;
        self.grammar.rules[dig_star as usize]
            .alts
            .push(vec![Element::ByteSet(digits), Element::RuleRef(dig_star)]);
        self.grammar.rules[dig_star as usize].alts.push(Vec::new());

        let mag = self.alloc("int_mag")?;
        if allow_zero {
            self.grammar.rules[mag as usize]
                .alts
                .push(vec![Element::ByteSet(ByteSet::singleton(b'0'))]);
        }
        self.grammar.rules[mag as usize]
            .alts
            .push(vec![Element::ByteSet(pos19), Element::RuleRef(dig_star)]);

        let rule = self.alloc("int")?;
        self.grammar.rules[rule as usize]
            .alts
            .push(vec![Element::RuleRef(mag)]);
        if allow_neg {
            self.grammar.rules[rule as usize].alts.push(vec![
                Element::ByteSet(ByteSet::singleton(b'-')),
                Element::RuleRef(mag),
            ]);
        }
        if allow_neg && allow_zero {
            self.json_int = Some(rule);
        }
        Ok(rule)
    }

    fn ensure_number(&mut self, allow_neg: bool) -> Result<u16> {
        if allow_neg {
            if let Some(id) = self.json_number {
                return Ok(id);
            }
        }
        let int_r = self.ensure_int(allow_neg, true)?;
        let dig_plus = self.ensure_digits_plus()?;

        let frac_opt = self.alloc("frac_o")?;
        self.grammar.rules[frac_opt as usize].alts.push(vec![
            Element::ByteSet(ByteSet::singleton(b'.')),
            Element::RuleRef(dig_plus),
        ]);
        self.grammar.rules[frac_opt as usize].alts.push(Vec::new());

        let sign_opt = self.alloc("esgn_o")?;
        let mut sgn = ByteSet::empty();
        sgn.insert(b'+');
        sgn.insert(b'-');
        self.grammar.rules[sign_opt as usize]
            .alts
            .push(vec![Element::ByteSet(sgn)]);
        self.grammar.rules[sign_opt as usize].alts.push(Vec::new());

        let exp_opt = self.alloc("exp_o")?;
        let mut ee = ByteSet::empty();
        ee.insert(b'e');
        ee.insert(b'E');
        self.grammar.rules[exp_opt as usize].alts.push(vec![
            Element::ByteSet(ee),
            Element::RuleRef(sign_opt),
            Element::RuleRef(dig_plus),
        ]);
        self.grammar.rules[exp_opt as usize].alts.push(Vec::new());

        let rule = self.alloc("num")?;
        self.grammar.rules[rule as usize].alts.push(vec![
            Element::RuleRef(int_r),
            Element::RuleRef(frac_opt),
            Element::RuleRef(exp_opt),
        ]);
        if allow_neg {
            self.json_number = Some(rule);
        }
        Ok(rule)
    }

    fn ensure_bool(&mut self) -> Result<u16> {
        if let Some(id) = self.json_bool {
            return Ok(id);
        }
        let id = self.alloc("bool")?;
        let mut s_true = Vec::new();
        Self::push_literal(&mut s_true, "true");
        let mut s_false = Vec::new();
        Self::push_literal(&mut s_false, "false");
        self.grammar.rules[id as usize].alts.push(s_true);
        self.grammar.rules[id as usize].alts.push(s_false);
        self.json_bool = Some(id);
        Ok(id)
    }

    fn ensure_null(&mut self) -> Result<u16> {
        if let Some(id) = self.json_null {
            return Ok(id);
        }
        let id = self.alloc("null")?;
        let mut s = Vec::new();
        Self::push_literal(&mut s, "null");
        self.grammar.rules[id as usize].alts.push(s);
        self.json_null = Some(id);
        Ok(id)
    }

    fn ensure_json_value(&mut self) -> Result<u16> {
        if let Some(id) = self.json_value {
            return Ok(id);
        }
        let id = self.alloc("val")?;
        self.json_value = Some(id);

        let s = self.ensure_string(None, None)?;
        let n = self.ensure_number(true)?;
        let b = self.ensure_bool()?;
        let nl = self.ensure_null()?;
        let arr = self.json_array_generic()?;
        let obj = self.json_object_generic()?;

        self.grammar.rules[id as usize].alts = vec![
            vec![Element::RuleRef(s)],
            vec![Element::RuleRef(n)],
            vec![Element::RuleRef(b)],
            vec![Element::RuleRef(nl)],
            vec![Element::RuleRef(arr)],
            vec![Element::RuleRef(obj)],
        ];
        Ok(id)
    }

    fn json_array_generic(&mut self) -> Result<u16> {
        if let Some(id) = self.json_array {
            return Ok(id);
        }
        let id = self.alloc("arr_any")?;
        self.json_array = Some(id);
        let item = self.ensure_json_value()?;
        self.build_array_rules(id, item, 0, None)?;
        Ok(id)
    }

    fn json_object_generic(&mut self) -> Result<u16> {
        if let Some(id) = self.json_object {
            return Ok(id);
        }
        let id = self.alloc("obj_any")?;
        self.json_object = Some(id);
        let k = self.ensure_string(None, None)?;
        let v = self.ensure_json_value()?;
        let ws = self.ensure_ws_opt()?;
        let kv = self.alloc("kv_any")?;
        self.grammar.rules[kv as usize].alts.push(vec![
            Element::RuleRef(k),
            Element::ByteSet(ByteSet::singleton(b':')),
            Element::RuleRef(ws),
            Element::RuleRef(v),
        ]);
        let tail = self.alloc("obj_tail")?;
        self.grammar.rules[tail as usize].alts.push(vec![
            Element::ByteSet(ByteSet::singleton(b',')),
            Element::RuleRef(ws),
            Element::RuleRef(kv),
            Element::RuleRef(tail),
        ]);
        self.grammar.rules[tail as usize]
            .alts
            .push(vec![Element::ByteSet(ByteSet::singleton(b'}'))]);

        self.grammar.rules[id as usize].alts.push(vec![
            Element::ByteSet(ByteSet::singleton(b'{')),
            Element::ByteSet(ByteSet::singleton(b'}')),
        ]);
        self.grammar.rules[id as usize].alts.push(vec![
            Element::ByteSet(ByteSet::singleton(b'{')),
            Element::RuleRef(kv),
            Element::RuleRef(tail),
        ]);
        Ok(id)
    }

    fn register_defs(&mut self, schema: &JsonValue) -> Result<()> {
        for key in ["$defs", "definitions"] {
            if let Some(entries) = schema.get(key).and_then(JsonValue::as_object) {
                for (name, def_val) in entries {
                    let ref_path = format!("#/{key}/{name}");
                    if !self.defs_rules.contains_key(&ref_path) {
                        let r = self.alloc(&format!("def_{name}"))?;
                        self.defs_rules.insert(ref_path, (def_val.clone(), r));
                    }
                }
            }
        }
        Ok(())
    }

    fn compile_node(&mut self, schema: &JsonValue, depth: usize) -> Result<u16> {
        if depth > MAX_SCHEMA_DEPTH {
            return Err(AppError::Grammar(
                "JSON Schema vượt quá độ sâu biên dịch tối đa".into(),
            ));
        }

        if let Some(ref_str) = schema.get_str("$ref") {
            let Some((def_schema, r_id)) = self.defs_rules.get(ref_str).cloned() else {
                return Err(AppError::Grammar(format!(
                    "JSON Schema `$ref` không tìm thấy: `{ref_str}`"
                )));
            };
            if self.compiled_defs.insert(ref_str.to_string()) {
                let target = self.compile_node(&def_schema, depth + 1)?;
                self.grammar.rules[r_id as usize]
                    .alts
                    .push(vec![Element::RuleRef(target)]);
            }
            return Ok(r_id);
        }

        if let Some(const_val) = schema.get("const") {
            let r = self.alloc("const")?;
            let mut lit = Vec::new();
            Self::push_literal(&mut lit, &const_val.to_json_string());
            self.grammar.rules[r as usize].alts.push(lit);
            return Ok(r);
        }

        if let Some(variants) = schema.get("enum").and_then(JsonValue::as_array) {
            if variants.is_empty() {
                return Err(AppError::Grammar("JSON Schema `enum` rỗng".into()));
            }
            let r = self.alloc("enum")?;
            for item in variants {
                let mut lit = Vec::new();
                Self::push_literal(&mut lit, &item.to_json_string());
                self.grammar.rules[r as usize].alts.push(lit);
            }
            return Ok(r);
        }

        for comb in ["anyOf", "oneOf"] {
            if let Some(alts) = schema.get(comb).and_then(JsonValue::as_array) {
                if alts.is_empty() {
                    return Err(AppError::Grammar(format!("JSON Schema `{comb}` rỗng")));
                }
                let r = self.alloc(comb)?;
                for sub in alts {
                    let sub_r = self.compile_node(sub, depth + 1)?;
                    self.grammar.rules[r as usize]
                        .alts
                        .push(vec![Element::RuleRef(sub_r)]);
                }
                return Ok(r);
            }
        }

        match schema.get("type") {
            Some(JsonValue::String(t)) => self.compile_typed(t, schema, depth),
            Some(JsonValue::Array(ts)) => {
                if ts.is_empty() {
                    return Err(AppError::Grammar("JSON Schema `type` mảng rỗng".into()));
                }
                let r = self.alloc("union_type")?;
                for t in ts {
                    let Some(ts_str) = t.as_str() else {
                        return Err(AppError::Grammar(
                            "phần tử trong `type` mảng phải là chuỗi".into(),
                        ));
                    };
                    let sub_r = self.compile_typed(ts_str, schema, depth)?;
                    self.grammar.rules[r as usize]
                        .alts
                        .push(vec![Element::RuleRef(sub_r)]);
                }
                Ok(r)
            }
            Some(_) => Err(AppError::Grammar("JSON Schema `type` không hợp lệ".into())),
            None => {
                if schema.get("properties").is_some() {
                    self.compile_object(schema, depth)
                } else if schema.get("items").is_some() {
                    self.compile_array(schema, depth)
                } else {
                    self.ensure_json_value()
                }
            }
        }
    }

    fn compile_typed(&mut self, ty: &str, schema: &JsonValue, depth: usize) -> Result<u16> {
        match ty {
            "string" => {
                let min_l = schema.get_usize("minLength");
                let max_l = schema.get_usize("maxLength");
                self.ensure_string(min_l, max_l)
            }
            "integer" => {
                let min = schema.get_f64("minimum");
                let allow_neg = min.is_none_or(|v| v < 0.0);
                let allow_zero = min.is_none_or(|v| v <= 0.0);
                self.ensure_int(allow_neg, allow_zero)
            }
            "number" => {
                let min = schema.get_f64("minimum");
                let allow_neg = min.is_none_or(|v| v < 0.0);
                self.ensure_number(allow_neg)
            }
            "boolean" => self.ensure_bool(),
            "null" => self.ensure_null(),
            "array" => self.compile_array(schema, depth),
            "object" => self.compile_object(schema, depth),
            other => Err(AppError::Grammar(format!(
                "JSON Schema không hỗ trợ kiểu `{other}`"
            ))),
        }
    }

    fn compile_array(&mut self, schema: &JsonValue, depth: usize) -> Result<u16> {
        let item_rule = match schema.get("items") {
            Some(sub) => self.compile_node(sub, depth + 1)?,
            None => self.ensure_json_value()?,
        };
        let min_items = schema.get_usize("minItems").unwrap_or(0).min(16);
        let max_items = schema
            .get_usize("maxItems")
            .map(|m| m.max(min_items).min(16));
        let r = self.alloc("arr")?;
        self.build_array_rules(r, item_rule, min_items, max_items)?;
        Ok(r)
    }

    fn build_array_rules(
        &mut self,
        target: u16,
        item: u16,
        min_items: usize,
        max_items: Option<usize>,
    ) -> Result<()> {
        let ws = self.ensure_ws_opt()?;
        if min_items == 0 && max_items.is_none() {
            let tail = self.alloc("arr_tail")?;
            self.grammar.rules[tail as usize].alts.push(vec![
                Element::ByteSet(ByteSet::singleton(b',')),
                Element::RuleRef(ws),
                Element::RuleRef(item),
                Element::RuleRef(tail),
            ]);
            self.grammar.rules[tail as usize]
                .alts
                .push(vec![Element::ByteSet(ByteSet::singleton(b']'))]);

            self.grammar.rules[target as usize].alts.push(vec![
                Element::ByteSet(ByteSet::singleton(b'[')),
                Element::ByteSet(ByteSet::singleton(b']')),
            ]);
            self.grammar.rules[target as usize].alts.push(vec![
                Element::ByteSet(ByteSet::singleton(b'[')),
                Element::RuleRef(item),
                Element::RuleRef(tail),
            ]);
            return Ok(());
        }

        let mut base_seq = vec![Element::ByteSet(ByteSet::singleton(b'['))];
        for i in 0..min_items {
            if i > 0 {
                base_seq.push(Element::ByteSet(ByteSet::singleton(b',')));
                base_seq.push(Element::RuleRef(ws));
            }
            base_seq.push(Element::RuleRef(item));
        }

        match max_items {
            None => {
                let tail = self.alloc("arr_tail")?;
                self.grammar.rules[tail as usize].alts.push(vec![
                    Element::ByteSet(ByteSet::singleton(b',')),
                    Element::RuleRef(ws),
                    Element::RuleRef(item),
                    Element::RuleRef(tail),
                ]);
                self.grammar.rules[tail as usize]
                    .alts
                    .push(vec![Element::ByteSet(ByteSet::singleton(b']'))]);
                base_seq.push(Element::RuleRef(tail));
                self.grammar.rules[target as usize].alts.push(base_seq);
            }
            Some(mx) => {
                let extra = mx - min_items;
                if extra == 0 {
                    base_seq.push(Element::ByteSet(ByteSet::singleton(b']')));
                    self.grammar.rules[target as usize].alts.push(base_seq);
                } else {
                    let head_opt = self.alloc("arr_opt0")?;
                    let mut cur = head_opt;
                    for step in 0..extra {
                        let next = self.alloc("arr_opt")?;
                        let mut take = Vec::new();
                        if min_items > 0 || step > 0 {
                            take.push(Element::ByteSet(ByteSet::singleton(b',')));
                            take.push(Element::RuleRef(ws));
                        }
                        take.push(Element::RuleRef(item));
                        take.push(Element::RuleRef(next));
                        self.grammar.rules[cur as usize].alts.push(take);
                        self.grammar.rules[cur as usize]
                            .alts
                            .push(vec![Element::ByteSet(ByteSet::singleton(b']'))]);
                        cur = next;
                    }
                    self.grammar.rules[cur as usize]
                        .alts
                        .push(vec![Element::ByteSet(ByteSet::singleton(b']'))]);
                    base_seq.push(Element::RuleRef(head_opt));
                    self.grammar.rules[target as usize].alts.push(base_seq);
                }
            }
        }
        Ok(())
    }

    fn compile_object(&mut self, schema: &JsonValue, depth: usize) -> Result<u16> {
        let Some(props) = schema.get("properties").and_then(JsonValue::as_object) else {
            return self.json_object_generic();
        };
        if props.is_empty() {
            let allow_extra = !matches!(
                schema.get("additionalProperties"),
                Some(JsonValue::Bool(false))
            );
            if allow_extra {
                return self.json_object_generic();
            }
            let r = self.alloc("empty_obj")?;
            let mut s = Vec::new();
            Self::push_literal(&mut s, "{}");
            self.grammar.rules[r as usize].alts.push(s);
            return Ok(r);
        }

        let mut required: HashSet<&str> = HashSet::new();
        if let Some(req_arr) = schema.get("required").and_then(JsonValue::as_array) {
            for item in req_arr {
                if let Some(name) = item.as_str() {
                    required.insert(name);
                }
            }
        }

        let ws = self.ensure_ws_opt()?;
        let mut compiled_props: Vec<(u16, bool)> = Vec::with_capacity(props.len());
        for (name, prop_schema) in props {
            let val_rule = self.compile_node(prop_schema, depth + 1)?;
            let kv = self.alloc("kv")?;
            let mut escaped_key = String::new();
            write_json_string(name, &mut escaped_key);
            let mut seq = Vec::new();
            Self::push_literal(&mut seq, &escaped_key);
            seq.push(Element::ByteSet(ByteSet::singleton(b':')));
            seq.push(Element::RuleRef(ws));
            seq.push(Element::RuleRef(val_rule));
            self.grammar.rules[kv as usize].alts.push(seq);
            compiled_props.push((kv, required.contains(name.as_str())));
        }

        let extra_val = match schema.get("additionalProperties") {
            Some(JsonValue::Bool(false)) => None,
            Some(sub @ JsonValue::Object(_)) => Some(self.compile_node(sub, depth + 1)?),
            _ => Some(self.ensure_json_value()?),
        };

        let n = compiled_props.len();
        // suffix_rules[k][need_comma]: nối phần dư properties[k..] rồi đóng '}'.
        let mut suffix_no_comma = vec![0u16; n + 1];
        let mut suffix_need_comma = vec![0u16; n + 1];
        for k in 0..=n {
            suffix_no_comma[k] = self.alloc("sfx0")?;
            suffix_need_comma[k] = self.alloc("sfx1")?;
        }

        // Base k == n
        if let Some(ev) = extra_val {
            let ek = self.ensure_string(None, None)?;
            let extra_kv = self.alloc("ekv")?;
            self.grammar.rules[extra_kv as usize].alts.push(vec![
                Element::RuleRef(ek),
                Element::ByteSet(ByteSet::singleton(b':')),
                Element::RuleRef(ws),
                Element::RuleRef(ev),
            ]);
            // need_comma == true: ("," ws extra_kv tail)* "}" -> dùng chính suffix_need_comma[n]
            self.grammar.rules[suffix_need_comma[n] as usize]
                .alts
                .push(vec![
                    Element::ByteSet(ByteSet::singleton(b',')),
                    Element::RuleRef(ws),
                    Element::RuleRef(extra_kv),
                    Element::RuleRef(suffix_need_comma[n]),
                ]);
            self.grammar.rules[suffix_need_comma[n] as usize]
                .alts
                .push(vec![Element::ByteSet(ByteSet::singleton(b'}'))]);

            // need_comma == false: extra_kv suffix_need_comma[n] | "}"
            self.grammar.rules[suffix_no_comma[n] as usize]
                .alts
                .push(vec![
                    Element::RuleRef(extra_kv),
                    Element::RuleRef(suffix_need_comma[n]),
                ]);
            self.grammar.rules[suffix_no_comma[n] as usize]
                .alts
                .push(vec![Element::ByteSet(ByteSet::singleton(b'}'))]);
        } else {
            self.grammar.rules[suffix_no_comma[n] as usize]
                .alts
                .push(vec![Element::ByteSet(ByteSet::singleton(b'}'))]);
            self.grammar.rules[suffix_need_comma[n] as usize]
                .alts
                .push(vec![Element::ByteSet(ByteSet::singleton(b'}'))]);
        }

        for k in (0..n).rev() {
            let (kv, is_req) = compiled_props[k];
            // need_comma == false
            self.grammar.rules[suffix_no_comma[k] as usize]
                .alts
                .push(vec![
                    Element::RuleRef(kv),
                    Element::RuleRef(suffix_need_comma[k + 1]),
                ]);
            if !is_req {
                self.grammar.rules[suffix_no_comma[k] as usize]
                    .alts
                    .push(vec![Element::RuleRef(suffix_no_comma[k + 1])]);
            }

            // need_comma == true
            self.grammar.rules[suffix_need_comma[k] as usize]
                .alts
                .push(vec![
                    Element::ByteSet(ByteSet::singleton(b',')),
                    Element::RuleRef(ws),
                    Element::RuleRef(kv),
                    Element::RuleRef(suffix_need_comma[k + 1]),
                ]);
            if !is_req {
                self.grammar.rules[suffix_need_comma[k] as usize]
                    .alts
                    .push(vec![Element::RuleRef(suffix_need_comma[k + 1])]);
            }
        }

        let obj = self.alloc("obj")?;
        self.grammar.rules[obj as usize].alts.push(vec![
            Element::ByteSet(ByteSet::singleton(b'{')),
            Element::RuleRef(suffix_no_comma[0]),
        ]);
        Ok(obj)
    }
}
