//! Bộ khớp ngữ pháp pushdown tái dùng bitset & arena (`0 heap alloc` trong đường nóng decode).
//! (`docs/B-v4-spec.md §6.2–6.3`).

use std::sync::Arc;

use crate::error::{AppError, Result};
use crate::grammar::cache::{AdaptiveMask, CompiledGrammar};
use crate::grammar::gbnf::{ByteSet, Element, Grammar};
use crate::grammar::trie::VocabTrie;
use crate::tokenizer::bpe::Bpe;

const EMPTY_STACK: u32 = u32::MAX;
const MAX_ACTIVE_STACKS: usize = 256;
const POOL_INITIAL_CAP: usize = 16_384;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StackNode {
    rule: u16,
    alt: u16,
    elem: u16,
    parent: u32,
}

/// Snapshot bất biến của `GrammarMatcher` phục vụ Speculative Decoding.
#[derive(Debug, Clone)]
pub struct GrammarSnapshot {
    stacks: Vec<u32>,
    pool_len: usize,
    triggered_active: bool,
    trigger_pos: usize,
    finished: bool,
}

#[derive(Default)]
struct DfsScratchLevel {
    trans: Vec<(ByteSet, u32)>,
    next_stacks: Vec<u32>,
}

/// Bộ khớp ngữ pháp trên từng bước token (`VocabTrie` + adaptive cache kiểu XGrammar, 0 `unsafe`).
pub struct GrammarMatcher {
    compiled: Arc<CompiledGrammar>,
    pool: Vec<StackNode>,
    stacks: Vec<u32>,
    allowed_mask: Vec<u64>,

    // Vùng làm việc tạm cấp phát trước để `compute_mask` và `advance_token` đạt 0 heap alloc.
    worklist: Vec<u32>,
    seen_exp: Vec<(u16, u32)>,
    stack_worklist: Vec<u32>,
    seen_stacks: Vec<u32>,
    verify_cur: Vec<u32>,
    verify_next: Vec<u32>,
    verify_trans: Vec<(ByteSet, u32)>,
    dfs_levels: Vec<DfsScratchLevel>,
    tok_buf: Vec<u8>,

    // Hỗ trợ Triggered Tool Calling (`tool_choice: auto`).
    trigger_bytes: Vec<u8>,
    triggered_active: bool,
    trigger_pos: usize,
    finished: bool,
}

impl GrammarMatcher {
    /// Tạo matcher bắt buộc ngữ pháp ngay từ token đầu tiên (biên dịch `CompiledGrammar` cho `trie`).
    pub fn new(grammar: Grammar, trie: &VocabTrie) -> Result<Self> {
        let compiled = Arc::new(CompiledGrammar::compile(grammar, trie)?);
        Self::from_compiled(compiled, trie)
    }

    /// Tạo matcher từ `CompiledGrammar` đã cache sẵn (tái sử dụng giữa nhiều request/lượt chat).
    pub fn from_compiled(compiled: Arc<CompiledGrammar>, trie: &VocabTrie) -> Result<Self> {
        Self::new_inner(compiled, Vec::new(), trie)
    }

    /// Tạo matcher chế độ Triggered: tự do cho tới khi gặp `trigger_bytes` (ví dụ `b"<tool_call>"`),
    /// sau đó ép chặt ngữ pháp cho tới khi chấp nhận, rồi chỉ cho phép stop/EOS.
    pub fn new_triggered(
        grammar: Grammar,
        trigger_bytes: Vec<u8>,
        trie: &VocabTrie,
    ) -> Result<Self> {
        let compiled = Arc::new(CompiledGrammar::compile(grammar, trie)?);
        Self::from_compiled_triggered(compiled, trigger_bytes, trie)
    }

    /// Tạo matcher chế độ Triggered từ `CompiledGrammar` đã cache sẵn.
    pub fn from_compiled_triggered(
        compiled: Arc<CompiledGrammar>,
        trigger_bytes: Vec<u8>,
        trie: &VocabTrie,
    ) -> Result<Self> {
        Self::new_inner(compiled, trigger_bytes, trie)
    }

    fn new_inner(
        compiled: Arc<CompiledGrammar>,
        trigger_bytes: Vec<u8>,
        trie: &VocabTrie,
    ) -> Result<Self> {
        if compiled.vocab_size != trie.vocab_size {
            return Err(AppError::Grammar(format!(
                "CompiledGrammar vocab_size ({}) không khớp VocabTrie ({})",
                compiled.vocab_size, trie.vocab_size
            )));
        }
        let mut pool = Vec::with_capacity(POOL_INITIAL_CAP);

        let mut stacks = Vec::with_capacity(MAX_ACTIVE_STACKS);
        let root_id = compiled.grammar.root;
        for (a_idx, alt) in compiled.grammar.rules[root_id as usize]
            .alts
            .iter()
            .enumerate()
        {
            if alt.is_empty() {
                if !stacks.contains(&EMPTY_STACK) {
                    stacks.push(EMPTY_STACK);
                }
            } else {
                let s = push_unique(
                    &mut pool,
                    &stacks,
                    StackNode {
                        rule: root_id,
                        alt: a_idx as u16,
                        elem: 0,
                        parent: EMPTY_STACK,
                    },
                );
                if !stacks.contains(&s) && stacks.len() < MAX_ACTIVE_STACKS {
                    stacks.push(s);
                }
            }
        }

        let mask_words = trie.vocab_size.div_ceil(64);
        let mut dfs_levels = Vec::with_capacity(trie.max_token_len + 2);
        for _ in 0..=(trie.max_token_len + 1) {
            dfs_levels.push(DfsScratchLevel {
                trans: Vec::with_capacity(MAX_ACTIVE_STACKS * 2),
                next_stacks: Vec::with_capacity(MAX_ACTIVE_STACKS),
            });
        }

        let triggered_active = trigger_bytes.is_empty();
        Ok(Self {
            compiled,
            pool,
            stacks,
            allowed_mask: vec![0u64; mask_words],
            worklist: Vec::with_capacity(512),
            seen_exp: Vec::with_capacity(512),
            stack_worklist: Vec::with_capacity(MAX_ACTIVE_STACKS * 2),
            seen_stacks: Vec::with_capacity(MAX_ACTIVE_STACKS * 2),
            verify_cur: Vec::with_capacity(MAX_ACTIVE_STACKS),
            verify_next: Vec::with_capacity(MAX_ACTIVE_STACKS),
            verify_trans: Vec::with_capacity(MAX_ACTIVE_STACKS * 2),
            dfs_levels,
            tok_buf: Vec::with_capacity(128),
            trigger_bytes,
            triggered_active,
            trigger_pos: 0,
            finished: false,
        })
    }

    pub fn is_active(&self) -> bool {
        self.triggered_active
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    /// Ngữ pháp đang ở trạng thái có thể kết thúc hợp lệ (chỉ có ý nghĩa khi active).
    pub fn is_accepting(&mut self) -> bool {
        if !self.triggered_active {
            return true;
        }
        if self.finished {
            return true;
        }
        let mut accepts = false;
        let mut valid = ByteSet::empty();
        let mut loops = ByteSet::empty();
        let saved_pool = self.pool.len();
        expand_stacks(
            &self.compiled.grammar,
            &mut self.pool,
            &self.stacks,
            &mut self.worklist,
            &mut self.seen_exp,
            &mut self.dfs_levels[0].trans,
            &mut accepts,
            &mut valid,
            &mut loops,
        );
        self.pool.truncate(saved_pool);
        accepts
    }

    /// Lưu snapshot để rollback ở Speculative Decoding.
    pub fn snapshot(&self) -> GrammarSnapshot {
        GrammarSnapshot {
            stacks: self.stacks.clone(),
            pool_len: self.pool.len(),
            triggered_active: self.triggered_active,
            trigger_pos: self.trigger_pos,
            finished: self.finished,
        }
    }

    /// Phục hồi trạng thái từ snapshot.
    pub fn restore(&mut self, snap: &GrammarSnapshot) {
        self.stacks.clear();
        self.stacks.extend_from_slice(&snap.stacks);
        self.pool.truncate(snap.pool_len);
        self.triggered_active = snap.triggered_active;
        self.trigger_pos = snap.trigger_pos;
        self.finished = snap.finished;
    }

    /// Tính bitset token hợp lệ cho bước hiện tại (**0 cấp phát heap** sau khởi tạo).
    ///
    /// Trả `Ok(None)` nếu đang ở pha tự do trước trigger (`triggered_active == false`),
    /// ngược lại trả `Ok(Some(&self.allowed_mask))`.
    pub fn compute_mask(&mut self, trie: &VocabTrie) -> Result<Option<&[u64]>> {
        if !self.triggered_active {
            return Ok(None);
        }
        if self.compiled.vocab_size != trie.vocab_size {
            return Err(AppError::Grammar(format!(
                "CompiledGrammar vocab_size ({}) không khớp VocabTrie ({})",
                self.compiled.vocab_size, trie.vocab_size
            )));
        }
        self.allowed_mask.fill(0);
        if self.finished {
            for &eos in &trie.eos_ids {
                set_mask_bit(&mut self.allowed_mask, eos);
            }
            if mask_any(&self.allowed_mask) {
                return Ok(Some(&self.allowed_mask));
            }
            return Err(AppError::Grammar(
                "grammar kết thúc nhưng không có EOS hợp lệ".into(),
            ));
        }

        let compiled = &self.compiled;
        let grammar = &compiled.grammar;
        let pool = &mut self.pool;
        let allowed_mask = &mut self.allowed_mask;
        let stack_worklist = &mut self.stack_worklist;
        let seen_stacks = &mut self.seen_stacks;
        let worklist = &mut self.worklist;
        let seen_exp = &mut self.seen_exp;
        let verify_cur = &mut self.verify_cur;
        let verify_next = &mut self.verify_next;
        let verify_trans = &mut self.verify_trans;
        let dfs_levels = &mut self.dfs_levels;

        let saved_pool = pool.len();
        let mut accepts_root = false;
        stack_worklist.clear();
        seen_stacks.clear();
        for &s in &self.stacks {
            if !seen_stacks.contains(&s) {
                seen_stacks.push(s);
                stack_worklist.push(s);
            }
        }

        while let Some(s) = stack_worklist.pop() {
            if s == EMPTY_STACK {
                accepts_root = true;
                continue;
            }
            let node = pool[s as usize];
            let alt = &grammar.rules[node.rule as usize].alts[node.alt as usize];
            if (node.elem as usize) >= alt.len() {
                if !seen_stacks.contains(&node.parent) {
                    seen_stacks.push(node.parent);
                    stack_worklist.push(node.parent);
                }
                continue;
            }

            let Some(entry) = compiled.pos_entry(node.rule, node.alt, node.elem) else {
                // Fallback động nếu vị trí không nằm trong bảng cache.
                run_stack_dfs_fallback(
                    grammar,
                    trie,
                    s,
                    pool,
                    worklist,
                    seen_exp,
                    dfs_levels,
                    allowed_mask,
                    &mut accepts_root,
                )?;
                continue;
            };

            if entry.fallback_dynamic {
                run_stack_dfs_fallback(
                    grammar,
                    trie,
                    s,
                    pool,
                    worklist,
                    seen_exp,
                    dfs_levels,
                    allowed_mask,
                    &mut accepts_root,
                )?;
                continue;
            }

            // 1) Áp tức thì tập token độc lập ngữ cảnh đã biên dịch trước.
            match &entry.accepted {
                AdaptiveMask::Empty => {}
                AdaptiveMask::Sparse(toks) => {
                    for &tok in toks {
                        set_mask_bit(allowed_mask, tok);
                    }
                }
                AdaptiveMask::Bitset(bits) => {
                    for (dst, &src) in allowed_mask.iter_mut().zip(bits.iter()) {
                        *dst |= src;
                    }
                }
            }

            // 2) Nếu vị trí có thể kết thúc rỗng (`nullable`), xét tiếp stack cha.
            if entry.nullable && !seen_stacks.contains(&node.parent) {
                seen_stacks.push(node.parent);
                stack_worklist.push(node.parent);
            }

            // 3) Chỉ kiểm tra hậu tố các token uncertain có byte đầu thuộc `FOLLOW ∩ FIRST(parent)`.
            if node.parent != EMPTY_STACK && !entry.uncertain.next_bytes.is_empty() {
                let parent_first = compute_stack_first_bytes(compiled, pool, node.parent);
                let active = entry.uncertain.next_bytes.intersect(&parent_first);
                if !active.is_empty() {
                    for &(nb, start, end) in &entry.uncertain.buckets {
                        if !active.contains(nb) {
                            continue;
                        }
                        for item in &entry.uncertain.items[start as usize..end as usize] {
                            if is_mask_bit_set(allowed_mask, item.tok_id) {
                                continue;
                            }
                            let tok_bytes = trie.token_bytes(item.tok_id);
                            let off = item.pop_offset as usize;
                            if off >= tok_bytes.len() {
                                set_mask_bit(allowed_mask, item.tok_id);
                                continue;
                            }
                            let suffix = &tok_bytes[off..];
                            if suffix.len() == 1
                                || parent_accepts_bytes(
                                    grammar,
                                    pool,
                                    node.parent,
                                    suffix,
                                    worklist,
                                    seen_exp,
                                    verify_cur,
                                    verify_next,
                                    verify_trans,
                                )
                            {
                                set_mask_bit(allowed_mask, item.tok_id);
                            }
                        }
                    }
                }
            }
        }

        if accepts_root {
            for &eos in &trie.eos_ids {
                set_mask_bit(allowed_mask, eos);
            }
        }

        pool.truncate(saved_pool);

        if !mask_any(allowed_mask) {
            return Err(AppError::Grammar(
                "ngữ pháp rơi vào trạng thái chết — không có token hợp lệ tiếp theo".into(),
            ));
        }
        Ok(Some(allowed_mask))
    }

    /// Đặt `-inf` cho mọi token bị cấm trong `logits` (**0 cấp phát heap**).
    pub fn mask_logits(&mut self, trie: &VocabTrie, logits: &mut [f32]) -> Result<()> {
        let Some(mask) = self.compute_mask(trie)? else {
            return Ok(());
        };
        apply_mask_to_logits(mask, logits);
        Ok(())
    }

    /// Đẩy matcher tiến qua 1 token vừa sinh (**0 cấp phát heap** khi token <= 128 byte).
    pub fn advance_token(&mut self, bpe: &Bpe, tok: u32) -> Result<()> {
        let is_stop = bpe.stop_token_ids_ref().contains(&tok);

        if !self.triggered_active {
            if is_stop {
                return Ok(());
            }
            let mut buf = std::mem::take(&mut self.tok_buf);
            let res = if bpe.grammar_token_bytes_into(tok, &mut buf) {
                self.feed_trigger_bytes(&buf)
            } else {
                Ok(())
            };
            self.tok_buf = buf;
            return res;
        }

        if self.finished {
            return Ok(());
        }
        if is_stop {
            if self.is_accepting() {
                self.finished = true;
                return Ok(());
            }
            return Err(AppError::Grammar(
                "gặp EOS nhưng ngữ pháp chưa đạt trạng thái chấp nhận".into(),
            ));
        }

        let mut buf = std::mem::take(&mut self.tok_buf);
        let has_bytes = bpe.grammar_token_bytes_into(tok, &mut buf);
        let res = if has_bytes {
            self.advance_bytes(&buf)
        } else {
            Err(AppError::Grammar(format!(
                "token đặc biệt {tok} không hợp lệ trong ngữ pháp"
            )))
        };
        self.tok_buf = buf;
        res
    }

    /// Đẩy matcher tiến theo chuỗi byte thô.
    pub fn advance_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        if !self.triggered_active {
            return self.feed_trigger_bytes(bytes);
        }
        if self.finished {
            return Ok(());
        }
        for &b in bytes {
            let mut accepts = false;
            let mut valid = ByteSet::empty();
            let mut loops = ByteSet::empty();
            expand_stacks(
                &self.compiled.grammar,
                &mut self.pool,
                &self.stacks,
                &mut self.worklist,
                &mut self.seen_exp,
                &mut self.dfs_levels[0].trans,
                &mut accepts,
                &mut valid,
                &mut loops,
            );
            let (lvl0, rest) = self.dfs_levels.split_at_mut(1);
            let next_buf = if let Some(l1) = rest.first_mut() {
                &mut l1.next_stacks
            } else {
                return Err(AppError::Grammar("thiếu dfs_levels".into()));
            };
            step_from_trans(&self.pool, &lvl0[0].trans, b, next_buf);
            if next_buf.is_empty() {
                return Err(AppError::Grammar(format!(
                    "byte 0x{b:02x} ({}) vi phạm ngữ pháp",
                    b as char
                )));
            }
            self.stacks.clear();
            self.stacks.extend_from_slice(next_buf);
        }

        if !self.trigger_bytes.is_empty() && self.is_strictly_finished_only() {
            self.finished = true;
        }
        Ok(())
    }

    fn feed_trigger_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        for (i, &b) in bytes.iter().enumerate() {
            while self.trigger_pos > 0 && self.trigger_bytes[self.trigger_pos] != b {
                // fallback đơn giản cho mẫu ngắn không lặp nội bộ như "<tool_call>"
                self.trigger_pos = 0;
                if self.trigger_bytes[0] == b {
                    break;
                }
            }
            if self.trigger_bytes[self.trigger_pos] == b {
                self.trigger_pos += 1;
                if self.trigger_pos == self.trigger_bytes.len() {
                    self.triggered_active = true;
                    self.trigger_pos = 0;
                    if i + 1 < bytes.len() {
                        return self.advance_bytes(&bytes[i + 1..]);
                    }
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    fn is_strictly_finished_only(&self) -> bool {
        self.stacks.len() == 1 && self.stacks[0] == EMPTY_STACK
    }
}

/// Áp mặt nạ `allowed_mask` lên vector `logits` (`-inf` với token bị cấm).
pub fn apply_mask_to_logits(mask: &[u64], logits: &mut [f32]) {
    for (idx, val) in logits.iter_mut().enumerate() {
        let word = idx >> 6;
        let bit = idx & 63;
        let ok = word < mask.len() && ((mask[word] >> bit) & 1) != 0;
        if !ok {
            *val = f32::NEG_INFINITY;
        }
    }
}

#[inline]
fn set_mask_bit(mask: &mut [u64], tok: u32) {
    let idx = tok as usize;
    let w = idx >> 6;
    if w < mask.len() {
        mask[w] |= 1u64 << (idx & 63);
    }
}

#[inline]
fn is_mask_bit_set(mask: &[u64], tok: u32) -> bool {
    let idx = tok as usize;
    let w = idx >> 6;
    w < mask.len() && ((mask[w] >> (idx & 63)) & 1) != 0
}

fn compute_stack_first_bytes(
    compiled: &CompiledGrammar,
    pool: &[StackNode],
    mut s: u32,
) -> ByteSet {
    let mut out = ByteSet::empty();
    let mut steps = 0usize;
    while s != EMPTY_STACK {
        if steps >= 256 {
            return ByteSet {
                bits: [u64::MAX; 4],
            };
        }
        let node = pool[s as usize];
        if let Some(entry) = compiled.pos_entry(node.rule, node.alt, node.elem) {
            out.union_assign(&entry.first_bytes);
            if !entry.nullable {
                break;
            }
        }
        s = node.parent;
        steps += 1;
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn parent_accepts_bytes(
    grammar: &Grammar,
    pool: &mut Vec<StackNode>,
    parent: u32,
    suffix: &[u8],
    worklist: &mut Vec<u32>,
    seen_exp: &mut Vec<(u16, u32)>,
    cur: &mut Vec<u32>,
    next: &mut Vec<u32>,
    trans: &mut Vec<(ByteSet, u32)>,
) -> bool {
    let pool_mark = pool.len();
    cur.clear();
    cur.push(parent);
    let mut ok = true;
    for &b in suffix {
        let mut _accepts = false;
        let mut _valid = ByteSet::empty();
        let mut _loops = ByteSet::empty();
        expand_stacks(
            grammar,
            pool,
            cur,
            worklist,
            seen_exp,
            trans,
            &mut _accepts,
            &mut _valid,
            &mut _loops,
        );
        step_from_trans(pool, trans, b, next);
        if next.is_empty() {
            ok = false;
            break;
        }
        std::mem::swap(cur, next);
    }
    pool.truncate(pool_mark);
    ok
}

#[allow(clippy::too_many_arguments)]
fn run_stack_dfs_fallback(
    grammar: &Grammar,
    trie: &VocabTrie,
    stack_id: u32,
    pool: &mut Vec<StackNode>,
    worklist: &mut Vec<u32>,
    seen_exp: &mut Vec<(u16, u32)>,
    dfs_levels: &mut [DfsScratchLevel],
    allowed_mask: &mut [u64],
    accepts_root: &mut bool,
) -> Result<()> {
    let (lvl0, rest_levels) = dfs_levels.split_at_mut(1);
    if rest_levels.is_empty() {
        return Err(AppError::Grammar("dfs_levels quá ngắn".into()));
    }
    let mut accepts = false;
    let mut valid = ByteSet::empty();
    let mut loops = ByteSet::empty();
    expand_stacks(
        grammar,
        pool,
        std::slice::from_ref(&stack_id),
        worklist,
        seen_exp,
        &mut lvl0[0].trans,
        &mut accepts,
        &mut valid,
        &mut loops,
    );
    if accepts {
        *accepts_root = true;
    }
    for w in 0..4 {
        let mut word = valid.bits[w];
        while word != 0 {
            let bit = word.trailing_zeros() as usize;
            word &= word - 1;
            let byte = (w * 64 + bit) as u8;
            let child_idx = trie.root_children[byte as usize];
            if child_idx == u32::MAX {
                continue;
            }
            step_from_trans(pool, &lvl0[0].trans, byte, &mut rest_levels[0].next_stacks);
            if rest_levels[0].next_stacks.is_empty() {
                continue;
            }
            dfs_trie_node(
                grammar,
                trie,
                child_idx as usize,
                pool,
                worklist,
                seen_exp,
                rest_levels,
                allowed_mask,
            );
        }
    }
    Ok(())
}

fn mask_any(mask: &[u64]) -> bool {
    mask.iter().any(|&w| w != 0)
}

fn push_unique(pool: &mut Vec<StackNode>, hint: &[u32], node: StackNode) -> u32 {
    for &id in hint {
        if id != EMPTY_STACK && pool.get(id as usize) == Some(&node) {
            return id;
        }
    }
    let search_start = if pool.len() <= 256 {
        0
    } else {
        pool.len() - 64
    };
    for (rel, existing) in pool[search_start..].iter().enumerate() {
        if *existing == node {
            return (search_start + rel) as u32;
        }
    }
    let id = pool.len() as u32;
    pool.push(node);
    id
}

#[allow(clippy::too_many_arguments)]
fn expand_stacks(
    grammar: &Grammar,
    pool: &mut Vec<StackNode>,
    stacks: &[u32],
    worklist: &mut Vec<u32>,
    seen_exp: &mut Vec<(u16, u32)>,
    out_trans: &mut Vec<(ByteSet, u32)>,
    out_accepts: &mut bool,
    out_valid: &mut ByteSet,
    out_loop: &mut ByteSet,
) {
    worklist.clear();
    seen_exp.clear();
    out_trans.clear();
    *out_accepts = false;
    *out_valid = ByteSet::empty();

    for &s in stacks {
        worklist.push(s);
    }

    let singleton_cur = if stacks.len() == 1 {
        Some(stacks[0])
    } else {
        None
    };

    while let Some(s) = worklist.pop() {
        if s == EMPTY_STACK {
            *out_accepts = true;
            continue;
        }
        let node = pool[s as usize];
        let alt = &grammar.rules[node.rule as usize].alts[node.alt as usize];
        if (node.elem as usize) >= alt.len() {
            worklist.push(node.parent);
            continue;
        }

        let cont = if (node.elem as usize) + 1 < alt.len() {
            push_unique(
                pool,
                stacks,
                StackNode {
                    rule: node.rule,
                    alt: node.alt,
                    elem: node.elem + 1,
                    parent: node.parent,
                },
            )
        } else {
            node.parent
        };

        match alt[node.elem as usize] {
            Element::ByteSet(bs) => {
                out_valid.union_assign(&bs);
                if out_trans.len() < MAX_ACTIVE_STACKS * 2 {
                    out_trans.push((bs, cont));
                }
            }
            Element::RuleRef(target) => {
                if seen_exp.contains(&(target, cont)) {
                    continue;
                }
                if seen_exp.len() < 512 {
                    seen_exp.push((target, cont));
                }
                for (a_idx, sub_alt) in grammar.rules[target as usize].alts.iter().enumerate() {
                    if sub_alt.is_empty() {
                        worklist.push(cont);
                    } else {
                        let child_s = push_unique(
                            pool,
                            stacks,
                            StackNode {
                                rule: target,
                                alt: a_idx as u16,
                                elem: 0,
                                parent: cont,
                            },
                        );
                        worklist.push(child_s);
                    }
                }
            }
        }
    }

    // Xác định tập byte tự lặp giữ nguyên exact singleton stack (cắt tỉa O(1) subtree).
    let mut can_loop = ByteSet::empty();
    let mut breaks_loop = ByteSet::empty();
    if let Some(cur_s) = singleton_cur {
        for &(bs, next_s) in out_trans.iter() {
            if next_s == cur_s {
                can_loop.union_assign(&bs);
            } else {
                breaks_loop.union_assign(&bs);
            }
        }
        for w in 0..4 {
            out_loop.bits[w] = can_loop.bits[w] & !breaks_loop.bits[w];
        }
    } else {
        *out_loop = ByteSet::empty();
    }
}

fn step_from_trans(pool: &[StackNode], trans: &[(ByteSet, u32)], byte: u8, out: &mut Vec<u32>) {
    out.clear();
    for &(bs, next_s) in trans {
        if bs.contains(byte) {
            let duplicate = out.iter().any(|&existing| {
                existing == next_s
                    || (existing != EMPTY_STACK
                        && next_s != EMPTY_STACK
                        && pool[existing as usize] == pool[next_s as usize])
            });
            if !duplicate && out.len() < MAX_ACTIVE_STACKS {
                out.push(next_s);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dfs_trie_node(
    grammar: &Grammar,
    trie: &VocabTrie,
    node_idx: usize,
    pool: &mut Vec<StackNode>,
    worklist: &mut Vec<u32>,
    seen_exp: &mut Vec<(u16, u32)>,
    dfs_levels: &mut [DfsScratchLevel],
    allowed_mask: &mut [u64],
) {
    let node = &trie.nodes[node_idx];

    // Token kết thúc ngay tại nút này (đến được bằng chuỗi byte hợp lệ không rỗng).
    let own_start = node.own_tok_start as usize;
    let own_end = own_start + node.own_tok_len as usize;
    for &tok in &trie.preorder_tokens[own_start..own_end] {
        set_mask_bit(allowed_mask, tok);
    }

    let (cur_slice, rest_levels) = dfs_levels.split_at_mut(1);
    if node.child_len == 0 || rest_levels.is_empty() {
        return;
    }

    let pool_mark = pool.len();
    let cur_level = &mut cur_slice[0];

    let mut _accepts = false;
    let mut valid_child = ByteSet::empty();
    let mut loop_bytes = ByteSet::empty();
    expand_stacks(
        grammar,
        pool,
        &cur_level.next_stacks,
        worklist,
        seen_exp,
        &mut cur_level.trans,
        &mut _accepts,
        &mut valid_child,
        &mut loop_bytes,
    );

    // Kiểm tra bất biến tự lặp trên toàn bộ nhánh con của `node`:
    // nếu mọi byte con cháu dưới node đều nằm trong `loop_bytes`, toàn subtree hợp lệ ở O(1).
    let mut all_desc_loop = loop_bytes.bits != [0; 4];
    if all_desc_loop {
        for w in 0..4 {
            if (node.desc_bytes.bits[w] & !loop_bytes.bits[w]) != 0 {
                all_desc_loop = false;
                break;
            }
        }
    }
    if all_desc_loop {
        let d_start = node.desc_tok_start as usize;
        let d_end = node.desc_tok_end as usize;
        for &tok in &trie.preorder_tokens[d_start..d_end] {
            set_mask_bit(allowed_mask, tok);
        }
        pool.truncate(pool_mark);
        return;
    }

    let c_start = node.child_start as usize;
    let c_end = c_start + node.child_len as usize;
    for c_idx in c_start..c_end {
        let eb = trie.nodes[c_idx].edge_byte;
        if !valid_child.contains(eb) {
            continue;
        }
        step_from_trans(pool, &cur_level.trans, eb, &mut rest_levels[0].next_stacks);
        if rest_levels[0].next_stacks.is_empty() {
            continue;
        }
        dfs_trie_node(
            grammar,
            trie,
            c_idx,
            pool,
            worklist,
            seen_exp,
            rest_levels,
            allowed_mask,
        );
    }

    pool.truncate(pool_mark);
}
