//! SentencePiece BPE (`llama`/`spm`) và Unigram Viterbi (`t5`/`unigram`) thuần `std`.
//!
//! Hỗ trợ:
//! - Chuẩn hoá khoảng trắng `' ' → '▁'` (`U+2581`) kèm `add_space_prefix`.
//! - Byte fallback `<0x00>..<0xFF>` (`TOKEN_TYPE_BYTE = 6`) cho mọi byte UTF-8 (tiếng Việt, emoji…).
//! - SentencePiece BPE O(N log N) bằng `BinaryHeap` theo `score` (khớp `llama.cpp`).
//! - SentencePiece Unigram Viterbi tìm đường tối đa tổng log-prob `score`.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

pub const SPIECE_UNDERLINE: char = '\u{2581}';
pub const TOKEN_TYPE_NORMAL: i32 = 1;
pub const TOKEN_TYPE_UNKNOWN: i32 = 2;
pub const TOKEN_TYPE_CONTROL: i32 = 3;
pub const TOKEN_TYPE_USER_DEFINED: i32 = 4;
pub const TOKEN_TYPE_UNUSED: i32 = 5;
pub const TOKEN_TYPE_BYTE: i32 = 6;

/// Giải mã token byte-fallback `<0xHH>` (đúng 6 byte ASCII) thành giá trị byte `0..=255`.
pub fn parse_byte_fallback_token(tok: &str) -> Option<u8> {
    let b = tok.as_bytes();
    if b.len() != 6 || b[0] != b'<' || b[1] != b'0' || b[2] != b'x' || b[5] != b'>' {
        return None;
    }
    let hi = (b[3] as char).to_digit(16)?;
    let lo = (b[4] as char).to_digit(16)?;
    Some(((hi << 4) | lo) as u8)
}

#[inline]
pub fn is_non_mergeable_type(ty: i32) -> bool {
    matches!(ty, TOKEN_TYPE_CONTROL | TOKEN_TYPE_UNUSED | TOKEN_TYPE_BYTE)
}

#[derive(Debug, Clone)]
pub struct SpmData {
    pub scores: Vec<f32>,
    pub token_types: Vec<i32>,
    pub byte_ids: [u32; 256],
    pub unk_id: u32,
    pub add_space_prefix: bool,
    pub max_piece_len: usize,
    pub unk_penalty: f64,
}

impl SpmData {
    pub fn build(
        vocab: &[String],
        scores: Option<&[f32]>,
        token_types: Option<&[i32]>,
        unk_id: u32,
        add_space_prefix: bool,
    ) -> Self {
        let n = vocab.len();
        let mut out_scores = Vec::with_capacity(n);
        let mut out_types = Vec::with_capacity(n);
        let mut byte_ids = [u32::MAX; 256];
        let mut max_piece_len = 1usize;
        let mut min_normal_score = 0.0f64;
        let mut saw_normal = false;

        for (id, tok) in vocab.iter().enumerate() {
            let ty = token_types
                .and_then(|t| t.get(id).copied())
                .unwrap_or_else(|| {
                    if parse_byte_fallback_token(tok).is_some() {
                        TOKEN_TYPE_BYTE
                    } else {
                        TOKEN_TYPE_NORMAL
                    }
                });
            let sc = scores
                .and_then(|s| s.get(id).copied())
                .unwrap_or(-(id as f32));

            if ty == TOKEN_TYPE_BYTE {
                if let Some(bv) = parse_byte_fallback_token(tok) {
                    if byte_ids[bv as usize] == u32::MAX {
                        byte_ids[bv as usize] = id as u32;
                    }
                }
            } else if !is_non_mergeable_type(ty) {
                max_piece_len = max_piece_len.max(tok.len());
                if ty == TOKEN_TYPE_NORMAL && sc.is_finite() {
                    let s64 = sc as f64;
                    if !saw_normal || s64 < min_normal_score {
                        min_normal_score = s64;
                        saw_normal = true;
                    }
                }
            }

            out_scores.push(sc);
            out_types.push(ty);
        }

        let unk_id = if (unk_id as usize) < n { unk_id } else { 0 };
        let unk_penalty = min_normal_score - 10.0;
        Self {
            scores: out_scores,
            token_types: out_types,
            byte_ids,
            unk_id,
            add_space_prefix,
            max_piece_len,
            unk_penalty,
        }
    }

    #[inline]
    pub fn token_type(&self, id: u32) -> i32 {
        self.token_types
            .get(id as usize)
            .copied()
            .unwrap_or(TOKEN_TYPE_NORMAL)
    }

    #[inline]
    fn push_byte_fallback(&self, text: &str, out: &mut Vec<u32>) {
        let mut all_present = true;
        for &b in text.as_bytes() {
            if self.byte_ids[b as usize] == u32::MAX {
                all_present = false;
                break;
            }
        }
        if all_present {
            for &b in text.as_bytes() {
                out.push(self.byte_ids[b as usize]);
            }
        } else {
            out.push(self.unk_id);
        }
    }
}

/// Chuẩn hoá khoảng trắng `' ' → '▁'` và thêm `'▁'` đầu câu khi `prepend_space == true`.
pub fn normalize_spm(text: &str, prepend_space: bool) -> String {
    if text.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(text.len() + if prepend_space { 3 } else { 0 });
    if prepend_space {
        out.push(SPIECE_UNDERLINE);
    }
    for c in text.chars() {
        if c == ' ' {
            out.push(SPIECE_UNDERLINE);
        } else {
            out.push(c);
        }
    }
    out
}

#[derive(Clone, Copy)]
struct Symbol {
    prev: isize,
    next: isize,
    start: usize,
    len: usize,
}

#[derive(Clone, Copy)]
struct Bigram {
    left: usize,
    right: usize,
    score: f32,
    expected_len: usize,
}

impl PartialEq for Bigram {
    fn eq(&self, other: &Self) -> bool {
        self.left == other.left
            && self.right == other.right
            && self.score.to_bits() == other.score.to_bits()
    }
}

impl Eq for Bigram {}

impl Ord for Bigram {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.left.cmp(&self.left))
    }
}

impl PartialOrd for Bigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Mã hoá SentencePiece BPE (`llama`/`spm`) O(N log N) theo `score` cao hơn ghép trước.
pub fn encode_spm_bpe(
    text: &str,
    prepend_space: bool,
    token_to_id: &HashMap<String, u32>,
    spm: &SpmData,
    out: &mut Vec<u32>,
) {
    let norm = normalize_spm(text, prepend_space);
    if norm.is_empty() {
        return;
    }

    let mut symbols: Vec<Symbol> = Vec::new();
    for (byte_idx, ch) in norm.char_indices() {
        let idx = symbols.len();
        symbols.push(Symbol {
            prev: idx as isize - 1,
            next: idx as isize + 1,
            start: byte_idx,
            len: ch.len_utf8(),
        });
    }
    if let Some(last) = symbols.last_mut() {
        last.next = -1;
    }

    let try_add = |left: usize, right: usize, syms: &[Symbol], heap: &mut BinaryHeap<Bigram>| {
        let l = syms[left];
        let r = syms[right];
        if l.len == 0 || r.len == 0 {
            return;
        }
        let expected_len = l.len + r.len;
        let merged = &norm[l.start..l.start + expected_len];
        if let Some(&id) = token_to_id.get(merged) {
            if !is_non_mergeable_type(spm.token_type(id)) {
                heap.push(Bigram {
                    left,
                    right,
                    score: spm.scores[id as usize],
                    expected_len,
                });
            }
        }
    };

    let mut heap = BinaryHeap::new();
    for i in 0..symbols.len().saturating_sub(1) {
        try_add(i, i + 1, &symbols, &mut heap);
    }

    while let Some(bg) = heap.pop() {
        let l = symbols[bg.left];
        let r = symbols[bg.right];
        if l.len == 0
            || r.len == 0
            || l.next != bg.right as isize
            || l.len + r.len != bg.expected_len
        {
            continue;
        }

        symbols[bg.left].len += r.len;
        symbols[bg.right].len = 0;
        let new_next = r.next;
        symbols[bg.left].next = new_next;
        if new_next >= 0 {
            symbols[new_next as usize].prev = bg.left as isize;
        }

        let prev = symbols[bg.left].prev;
        if prev >= 0 {
            try_add(prev as usize, bg.left, &symbols, &mut heap);
        }
        if new_next >= 0 {
            try_add(bg.left, new_next as usize, &symbols, &mut heap);
        }
    }

    let mut cur = 0isize;
    while cur >= 0 {
        let s = symbols[cur as usize];
        if s.len > 0 {
            let piece = &norm[s.start..s.start + s.len];
            if let Some(&id) = token_to_id.get(piece) {
                if !is_non_mergeable_type(spm.token_type(id)) {
                    out.push(id);
                } else {
                    spm.push_byte_fallback(piece, out);
                }
            } else {
                spm.push_byte_fallback(piece, out);
            }
        }
        cur = s.next;
    }
}

/// Mã hoá SentencePiece Unigram (`t5`/`unigram`) bằng quy hoạch động Viterbi chính xác.
pub fn encode_spm_unigram(
    text: &str,
    prepend_space: bool,
    token_to_id: &HashMap<String, u32>,
    spm: &SpmData,
    out: &mut Vec<u32>,
) {
    let norm = normalize_spm(text, prepend_space);
    if norm.is_empty() {
        return;
    }

    let mut char_pos: Vec<usize> = norm.char_indices().map(|(i, _)| i).collect();
    char_pos.push(norm.len());

    let mut best_score = vec![f64::NEG_INFINITY; norm.len() + 1];
    let mut best_prev = vec![(0usize, u32::MAX); norm.len() + 1];
    best_score[0] = 0.0;

    let n_chars = char_pos.len() - 1;
    for ci in 0..n_chars {
        let i = char_pos[ci];
        let base = best_score[i];
        if base == f64::NEG_INFINITY {
            continue;
        }
        let mut cj = ci + 1;
        while cj <= n_chars {
            let j = char_pos[cj];
            if j - i > spm.max_piece_len {
                break;
            }
            if let Some(&id) = token_to_id.get(&norm[i..j]) {
                if !is_non_mergeable_type(spm.token_type(id)) {
                    let cand = base + spm.scores[id as usize] as f64;
                    if cand > best_score[j] {
                        best_score[j] = cand;
                        best_prev[j] = (i, id);
                    }
                }
            }
            cj += 1;
        }
        let j1 = char_pos[ci + 1];
        let fb = base + spm.unk_penalty;
        if fb > best_score[j1] {
            best_score[j1] = fb;
            best_prev[j1] = (i, u32::MAX);
        }
    }

    let mut segs: Vec<(usize, usize, u32)> = Vec::new();
    let mut cur = norm.len();
    while cur > 0 {
        let (prev, id) = best_prev[cur];
        segs.push((prev, cur, id));
        cur = prev;
    }
    segs.reverse();

    for (start, end, id) in segs {
        if id != u32::MAX {
            out.push(id);
        } else {
            spm.push_byte_fallback(&norm[start..end], out);
        }
    }
}

/// Giải mã 1 token SentencePiece thành byte UTF-8 thô.
pub fn decode_spm_token_bytes(tok: &str, token_type: i32, out: &mut Vec<u8>) {
    if token_type == TOKEN_TYPE_BYTE {
        if let Some(b) = parse_byte_fallback_token(tok) {
            out.push(b);
            return;
        }
    } else if let Some(b) = parse_byte_fallback_token(tok) {
        out.push(b);
        return;
    }
    let mut buf = [0u8; 4];
    for c in tok.chars() {
        if c == SPIECE_UNDERLINE {
            out.push(b' ');
        } else {
            out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar::{compile_json_schema, GrammarMatcher, VocabTrie};
    use crate::json::parse_json;
    use crate::tokenizer::Bpe;

    fn build_spm_vocab(extra: &[(&str, f32, i32)]) -> (Vec<String>, Vec<f32>, Vec<i32>) {
        let mut vocab = vec!["<unk>".to_string(), "<s>".to_string(), "</s>".to_string()];
        let mut scores = vec![0.0f32, 0.0, 0.0];
        let mut types = vec![TOKEN_TYPE_UNKNOWN, TOKEN_TYPE_CONTROL, TOKEN_TYPE_CONTROL];
        for b in 0u8..=255 {
            vocab.push(format!("<0x{b:02X}>"));
            scores.push(-100.0);
            types.push(TOKEN_TYPE_BYTE);
        }
        for &(tok, sc, ty) in extra {
            vocab.push(tok.to_string());
            scores.push(sc);
            types.push(ty);
        }
        (vocab, scores, types)
    }

    #[test]
    fn spm_bpe_score_priority_merge_and_roundtrip_vi() {
        let (vocab, scores, types) = build_spm_vocab(&[
            ("▁", -5.0, TOKEN_TYPE_NORMAL),
            ("a", -5.0, TOKEN_TYPE_NORMAL),
            ("b", -5.0, TOKEN_TYPE_NORMAL),
            ("c", -5.0, TOKEN_TYPE_NORMAL),
            ("ab", -1.0, TOKEN_TYPE_NORMAL),
            ("bc", -0.1, TOKEN_TYPE_NORMAL),
            ("▁x", -0.2, TOKEN_TYPE_NORMAL),
            ("in", -0.3, TOKEN_TYPE_NORMAL),
            ("▁chào", -0.1, TOKEN_TYPE_NORMAL),
        ]);
        let bpe = Bpe::new_spm(vocab, Some(&scores), Some(&types), 1, 2, 0, true, false).unwrap();
        assert_eq!(bpe.model_kind(), "llama");

        // "bc" (-0.1) phải được ghép trước "ab" (-1.0)
        let ids_abc = bpe.encode("abc");
        let bc_id = bpe.token_id("bc").unwrap();
        assert!(ids_abc.contains(&bc_id), "expected bc merge: {ids_abc:?}");
        assert_eq!(bpe.decode(&ids_abc), "abc");

        // Round-trip tiếng Việt kết hợp byte-fallback <0xHH>
        for s in ["xin chào", "ăn chay mỗi ngày!", "Thiền hành — bình an 2027"] {
            let ids = bpe.encode(s);
            assert_eq!(bpe.decode(&ids), s, "roundtrip failed for {s:?}");
        }
    }

    #[test]
    fn spm_unigram_viterbi_picks_max_score_path_and_roundtrips() {
        // Đường "▁a" + "bc" (-0.5 + -0.5 = -1.0) phải thắng "▁ab" + "c" (-2.0 + -2.0 = -4.0)
        let (vocab, scores, types) = build_spm_vocab(&[
            ("▁", -5.0, TOKEN_TYPE_NORMAL),
            ("a", -3.0, TOKEN_TYPE_NORMAL),
            ("b", -3.0, TOKEN_TYPE_NORMAL),
            ("c", -2.0, TOKEN_TYPE_NORMAL),
            ("▁a", -0.5, TOKEN_TYPE_NORMAL),
            ("bc", -0.5, TOKEN_TYPE_NORMAL),
            ("▁ab", -2.0, TOKEN_TYPE_NORMAL),
            ("▁xin", -0.4, TOKEN_TYPE_NORMAL),
            ("▁chào", -0.4, TOKEN_TYPE_NORMAL),
        ]);
        let uni = Bpe::new_spm(vocab, Some(&scores), Some(&types), 1, 2, 0, true, true).unwrap();
        assert_eq!(uni.model_kind(), "unigram");

        let ids = uni.encode("abc");
        assert_eq!(
            ids,
            vec![uni.token_id("▁a").unwrap(), uni.token_id("bc").unwrap()]
        );
        assert_eq!(uni.decode(&ids), "abc");

        let vi = "xin chào Việt Nam!";
        assert_eq!(uni.decode(&uni.encode(vi)), vi);
    }

    #[test]
    fn spm_streaming_decode_one_preserves_multibyte_utf8() {
        let (vocab, scores, types) = build_spm_vocab(&[("▁", -1.0, TOKEN_TYPE_NORMAL)]);
        let bpe = Bpe::new_spm(vocab, Some(&scores), Some(&types), 1, 2, 0, false, false).unwrap();

        let text = "Phở bò Hà Nội 🍜";
        let ids = bpe.encode(text);
        let mut pending = Vec::new();
        let mut rebuilt = String::new();
        for &id in &ids {
            let chunk = bpe.decode_one(id, &mut pending);
            assert!(
                !chunk.contains('\u{FFFD}'),
                "unexpected replacement char in {chunk:?}"
            );
            rebuilt.push_str(&chunk);
        }
        rebuilt.push_str(&bpe.flush_pending(&mut pending));
        assert_eq!(rebuilt, text);
    }

    #[test]
    fn spm_works_with_vocab_trie_and_json_schema_grammar() {
        let (vocab, scores, types) = build_spm_vocab(&[
            ("▁", -1.0, TOKEN_TYPE_NORMAL),
            ("ok", -0.5, TOKEN_TYPE_NORMAL),
            ("true", -0.5, TOKEN_TYPE_NORMAL),
            ("false", -0.5, TOKEN_TYPE_NORMAL),
        ]);
        let bpe = Bpe::new_spm(vocab, Some(&scores), Some(&types), 1, 2, 0, true, false).unwrap();
        let trie = VocabTrie::from_bpe(&bpe);
        assert!(!trie.token_bytes(bpe.token_id("ok").unwrap()).is_empty());
        assert!(trie.token_bytes(0).is_empty(), "<unk> must be masked");
        assert!(trie.token_bytes(1).is_empty(), "<s> must be masked");

        let schema = parse_json(
            r#"{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}"#,
        )
        .unwrap();
        let g = compile_json_schema(&schema).unwrap();
        let mut matcher = GrammarMatcher::new(g, &trie).unwrap();
        let target = r#"{"ok":true}"#;
        let ids = bpe.encode(target);
        // Bỏ token '▁' đầu do add_space_prefix=true (JSON grammar bắt đầu bằng '{')
        let mut start = 0;
        while start < ids.len() && bpe.token(ids[start]) == Some("▁") {
            start += 1;
        }
        assert!(start < ids.len());
        for &tok in &ids[start..] {
            let mask = matcher.compute_mask(&trie).unwrap();
            if let Some(m) = mask {
                assert!(
                    (m[(tok / 64) as usize] & (1u64 << (tok % 64))) != 0,
                    "token {tok} ({:?}) rejected by JSON grammar",
                    bpe.token(tok)
                );
            }
            matcher.advance_token(&bpe, tok).unwrap();
        }
    }
}
