//! Bộ biên dịch mặt nạ ngữ pháp thích nghi theo kiểu XGrammar (`arXiv:2411.15100`).
//!
//! Phân tách token độc lập ngữ cảnh (`accepted`: `Empty` / `Sparse` / `Bitset`) và token phụ thuộc
//! ngữ cảnh (`uncertain`: chỉ sinh khi chạm `SENTINEL` và byte kế tiếp nằm trong `FOLLOW(rule)`).
//! Giữ **0 `unsafe`** và đảm bảo `GrammarMatcher::compute_mask` **0 cấp phát heap**.

use std::collections::HashMap;

use crate::error::{AppError, Result};
use crate::grammar::gbnf::{ByteSet, Element, Grammar};
use crate::grammar::trie::VocabTrie;

const SENTINEL: u32 = u32::MAX;
const UNVISITED: u32 = u32::MAX;
const DEAD: u32 = u32::MAX - 1;
const SPARSE_THRESHOLD: usize = 512;
const MAX_LOCAL_DFA_STATES: usize = 256;
const MAX_LOCAL_STACKS: usize = 256;
const MAX_UNCERTAIN_PER_POS: usize = 8192;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct LocalStack {
    rule: u16,
    alt: u16,
    elem: u16,
    parent: u32,
}

/// Mặt nạ thích nghi cho các token chấp nhận độc lập ngữ cảnh tại một vị trí luật.
#[derive(Debug, Clone)]
pub enum AdaptiveMask {
    Empty,
    Sparse(Vec<u32>),
    Bitset(Vec<u64>),
}

/// Một ứng viên token phụ thuộc ngữ cảnh cần kiểm tra hậu tố `token_bytes[pop_offset..]` trên stack cha.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UncertainItem {
    pub tok_id: u32,
    pub pop_offset: u16,
}

/// Bảng token phụ thuộc ngữ cảnh được chia nhóm theo byte đầu của hậu tố (`token_bytes[pop_offset]`).
#[derive(Debug, Clone, Default)]
pub struct UncertainTable {
    pub next_bytes: ByteSet,
    pub items: Vec<UncertainItem>,
    pub buckets: Vec<(u8, u32, u32)>,
}

/// Kết quả biên dịch trước cho một vị trí luật `(rule, alt, elem)`.
#[derive(Debug, Clone)]
pub struct PosEntry {
    pub accepted: AdaptiveMask,
    pub uncertain: UncertainTable,
    pub nullable: bool,
    pub first_bytes: ByteSet,
    pub fallback_dynamic: bool,
}

impl PosEntry {
    fn minimal(nullable: bool, first_bytes: ByteSet, fallback_dynamic: bool) -> Self {
        Self {
            accepted: AdaptiveMask::Empty,
            uncertain: UncertainTable::default(),
            nullable,
            first_bytes,
            fallback_dynamic,
        }
    }
}

/// Ngữ pháp đã biên dịch kèm adaptive context-independent mask cache cho một `VocabTrie`.
#[derive(Debug, Clone)]
pub struct CompiledGrammar {
    pub grammar: Grammar,
    pub vocab_size: usize,
    rule_offsets: Vec<u32>,
    alt_offsets: Vec<u32>,
    alt_lens: Vec<u16>,
    entries: Vec<PosEntry>,
}

impl CompiledGrammar {
    /// Biên dịch ngữ pháp sang bảng cache thích nghi gắn với `trie`.
    pub fn compile(grammar: Grammar, trie: &VocabTrie) -> Result<Self> {
        grammar.validate()?;
        let n_rules = grammar.rules.len();
        let mut rule_offsets = Vec::with_capacity(n_rules + 1);
        let mut alt_offsets = Vec::new();
        let mut alt_lens = Vec::new();
        let mut pos_meta: Vec<(u16, u16, u16)> = Vec::new();

        for (r_idx, rule) in grammar.rules.iter().enumerate() {
            rule_offsets.push(alt_offsets.len() as u32);
            for (a_idx, alt) in rule.alts.iter().enumerate() {
                alt_offsets.push(pos_meta.len() as u32);
                alt_lens.push(
                    u16::try_from(alt.len()).map_err(|_| {
                        AppError::Grammar("độ dài alt ngữ pháp vượt quá 65535".into())
                    })?,
                );
                for e_idx in 0..alt.len() {
                    pos_meta.push((r_idx as u16, a_idx as u16, e_idx as u16));
                }
            }
        }
        rule_offsets.push(alt_offsets.len() as u32);

        let total_pos = pos_meta.len();
        let (nullable_rule, first_rule, follow_rule) = compute_cfg_sets(&grammar);

        // Tính chính xác nullable & first_bytes cho mọi vị trí `(rule, alt, elem)`.
        let mut pos_nullable = vec![false; total_pos];
        let mut pos_first = vec![ByteSet::empty(); total_pos];
        for (pid, &(r, a, e)) in pos_meta.iter().enumerate() {
            let alt = &grammar.rules[r as usize].alts[a as usize];
            let (is_null, first) =
                seq_nullable_and_first(&alt[e as usize..], &nullable_rule, &first_rule);
            pos_nullable[pid] = is_null;
            pos_first[pid] = first;
        }

        let mask_words = trie.vocab_size.div_ceil(64);
        let mut accepted_bits = vec![0u64; mask_words];
        let mut dirty_words: Vec<usize> = Vec::with_capacity(256);
        let mut raw_uncertain: Vec<(u8, u32, u16)> = Vec::with_capacity(256);
        let mut compiler = LocalPosCompiler::new(&grammar, trie);

        let mut entries = Vec::with_capacity(total_pos);
        for (pid, &(r, a, e)) in pos_meta.iter().enumerate() {
            let should_compile = r == grammar.root || e >= 1;
            if !should_compile {
                entries.push(PosEntry::minimal(pos_nullable[pid], pos_first[pid], true));
                continue;
            }

            let entry = compiler.compile_pos(
                r,
                a,
                e,
                pos_nullable[pid],
                pos_first[pid],
                follow_rule[r as usize],
                &mut accepted_bits,
                &mut dirty_words,
                &mut raw_uncertain,
            );
            entries.push(entry);
        }

        Ok(Self {
            grammar,
            vocab_size: trie.vocab_size,
            rule_offsets,
            alt_offsets,
            alt_lens,
            entries,
        })
    }

    #[inline]
    pub fn pos_entry(&self, rule: u16, alt: u16, elem: u16) -> Option<&PosEntry> {
        let r = rule as usize;
        let a_base = *self.rule_offsets.get(r)? as usize;
        let a_end = *self.rule_offsets.get(r + 1)? as usize;
        let a_idx = a_base + alt as usize;
        if a_idx >= a_end {
            return None;
        }
        let len = *self.alt_lens.get(a_idx)? as usize;
        if elem as usize >= len {
            return None;
        }
        let pid = *self.alt_offsets.get(a_idx)? as usize + elem as usize;
        self.entries.get(pid)
    }

    #[inline]
    pub fn is_rule_pos_nullable(&self, rule: u16, alt: u16, elem: u16) -> bool {
        match self.pos_entry(rule, alt, elem) {
            Some(e) => e.nullable,
            None => true,
        }
    }
}

/// Tính `(nullable, FIRST, FOLLOW)` bằng lặp điểm bất động trên CFG mức byte.
fn compute_cfg_sets(grammar: &Grammar) -> (Vec<bool>, Vec<ByteSet>, Vec<ByteSet>) {
    let n = grammar.rules.len();
    let mut nullable = vec![false; n];
    let mut first = vec![ByteSet::empty(); n];

    let mut changed = true;
    while changed {
        changed = false;
        for (r_idx, rule) in grammar.rules.iter().enumerate() {
            for alt in &rule.alts {
                let (alt_null, alt_first) = seq_nullable_and_first(alt, &nullable, &first);
                if alt_null && !nullable[r_idx] {
                    nullable[r_idx] = true;
                    changed = true;
                }
                let merged = first[r_idx].union(&alt_first);
                if merged != first[r_idx] {
                    first[r_idx] = merged;
                    changed = true;
                }
            }
        }
    }

    let mut follow = vec![ByteSet::empty(); n];
    let mut changed_f = true;
    while changed_f {
        changed_f = false;
        for (r_idx, rule) in grammar.rules.iter().enumerate() {
            let parent_follow = follow[r_idx];
            for alt in &rule.alts {
                let mut suffix_null = true;
                let mut suffix_first = ByteSet::empty();
                for el in alt.iter().rev() {
                    match *el {
                        Element::ByteSet(bs) => {
                            suffix_null = false;
                            suffix_first = bs;
                        }
                        Element::RuleRef(target) => {
                            let t = target as usize;
                            let mut add = suffix_first;
                            if suffix_null {
                                add.union_assign(&parent_follow);
                            }
                            let merged = follow[t].union(&add);
                            if merged != follow[t] {
                                follow[t] = merged;
                                changed_f = true;
                            }
                            if nullable[t] {
                                suffix_first.union_assign(&first[t]);
                            } else {
                                suffix_null = false;
                                suffix_first = first[t];
                            }
                        }
                    }
                }
            }
        }
    }

    (nullable, first, follow)
}

fn seq_nullable_and_first(
    seq: &[Element],
    nullable: &[bool],
    first: &[ByteSet],
) -> (bool, ByteSet) {
    let mut out_first = ByteSet::empty();
    for el in seq {
        match *el {
            Element::ByteSet(bs) => {
                out_first.union_assign(&bs);
                return (false, out_first);
            }
            Element::RuleRef(id) => {
                let idx = id as usize;
                out_first.union_assign(&first[idx]);
                if !nullable[idx] {
                    return (false, out_first);
                }
            }
        }
    }
    (true, out_first)
}

struct DfaState {
    reached_sentinel: bool,
    valid_child: ByteSet,
    self_loop: ByteSet,
    trans: Vec<(ByteSet, u32)>,
    next: [u32; 256],
}

impl DfaState {
    fn new(
        reached_sentinel: bool,
        valid_child: ByteSet,
        self_loop: ByteSet,
        trans: Vec<(ByteSet, u32)>,
    ) -> Self {
        Self {
            reached_sentinel,
            valid_child,
            self_loop,
            trans,
            next: [UNVISITED; 256],
        }
    }
}

struct LocalPosCompiler<'a> {
    grammar: &'a Grammar,
    trie: &'a VocabTrie,
    pool: Vec<LocalStack>,
    intern: HashMap<LocalStack, u32>,
    worklist: Vec<u32>,
    seen_exp: Vec<(u16, u32)>,
    dfa_states: Vec<DfaState>,
    state_map: HashMap<Vec<u32>, u32>,
    state_stacks: Vec<Vec<u32>>,
    tmp_next: Vec<u32>,
    fallback_levels: Vec<Vec<u32>>,
    fallback_trans: Vec<Vec<(ByteSet, u32)>>,
}

impl<'a> LocalPosCompiler<'a> {
    fn new(grammar: &'a Grammar, trie: &'a VocabTrie) -> Self {
        let max_depth = trie.max_token_len + 2;
        Self {
            grammar,
            trie,
            pool: Vec::with_capacity(4096),
            intern: HashMap::with_capacity(4096),
            worklist: Vec::with_capacity(256),
            seen_exp: Vec::with_capacity(256),
            dfa_states: Vec::with_capacity(64),
            state_map: HashMap::with_capacity(64),
            state_stacks: Vec::with_capacity(64),
            tmp_next: Vec::with_capacity(MAX_LOCAL_STACKS),
            fallback_levels: (0..max_depth)
                .map(|_| Vec::with_capacity(MAX_LOCAL_STACKS))
                .collect(),
            fallback_trans: (0..max_depth)
                .map(|_| Vec::with_capacity(MAX_LOCAL_STACKS * 2))
                .collect(),
        }
    }

    fn reset_local(&mut self) {
        self.pool.clear();
        self.intern.clear();
        self.dfa_states.clear();
        self.state_map.clear();
        self.state_stacks.clear();
    }

    fn intern_stack(&mut self, node: LocalStack) -> u32 {
        if let Some(&id) = self.intern.get(&node) {
            return id;
        }
        let id = self.pool.len() as u32;
        self.pool.push(node);
        self.intern.insert(node, id);
        id
    }

    fn expand_local(
        &mut self,
        stacks: &[u32],
        out_trans: &mut Vec<(ByteSet, u32)>,
    ) -> (bool, ByteSet, ByteSet) {
        self.worklist.clear();
        self.seen_exp.clear();
        out_trans.clear();
        let mut reached_sentinel = false;
        let mut valid = ByteSet::empty();

        for &s in stacks {
            self.worklist.push(s);
        }

        let singleton_cur = if stacks.len() == 1 {
            Some(stacks[0])
        } else {
            None
        };

        while let Some(s) = self.worklist.pop() {
            if s == SENTINEL {
                reached_sentinel = true;
                continue;
            }
            let node = self.pool[s as usize];
            let alt = &self.grammar.rules[node.rule as usize].alts[node.alt as usize];
            if (node.elem as usize) >= alt.len() {
                self.worklist.push(node.parent);
                continue;
            }

            let cont = if (node.elem as usize) + 1 < alt.len() {
                self.intern_stack(LocalStack {
                    rule: node.rule,
                    alt: node.alt,
                    elem: node.elem + 1,
                    parent: node.parent,
                })
            } else {
                node.parent
            };

            match alt[node.elem as usize] {
                Element::ByteSet(bs) => {
                    valid.union_assign(&bs);
                    if out_trans.len() < MAX_LOCAL_STACKS * 2 {
                        out_trans.push((bs, cont));
                    }
                }
                Element::RuleRef(target) => {
                    if self.seen_exp.contains(&(target, cont)) {
                        continue;
                    }
                    if self.seen_exp.len() < 512 {
                        self.seen_exp.push((target, cont));
                    }
                    let sub_alts = &self.grammar.rules[target as usize].alts;
                    for (a_idx, sub_alt) in sub_alts.iter().enumerate() {
                        if sub_alt.is_empty() {
                            self.worklist.push(cont);
                        } else {
                            let child_s = self.intern_stack(LocalStack {
                                rule: target,
                                alt: a_idx as u16,
                                elem: 0,
                                parent: cont,
                            });
                            self.worklist.push(child_s);
                        }
                    }
                }
            }
        }

        let mut self_loop = ByteSet::empty();
        if let Some(cur_s) = singleton_cur {
            let mut can_loop = ByteSet::empty();
            let mut breaks_loop = ByteSet::empty();
            for &(bs, next_s) in out_trans.iter() {
                if next_s == cur_s {
                    can_loop.union_assign(&bs);
                } else {
                    breaks_loop.union_assign(&bs);
                }
            }
            for w in 0..4 {
                self_loop.bits[w] = can_loop.bits[w] & !breaks_loop.bits[w];
            }
        }

        (reached_sentinel, valid, self_loop)
    }

    fn get_or_create_state(&mut self, mut stacks: Vec<u32>) -> Option<u32> {
        stacks.sort_unstable();
        stacks.dedup();
        if stacks.is_empty() {
            return Some(DEAD);
        }
        if let Some(&sid) = self.state_map.get(&stacks) {
            return Some(sid);
        }
        if self.dfa_states.len() >= MAX_LOCAL_DFA_STATES {
            return None;
        }
        let mut trans = Vec::new();
        let (reached_sentinel, valid_child, self_loop) = self.expand_local(&stacks, &mut trans);
        let sid = self.dfa_states.len() as u32;
        self.dfa_states.push(DfaState::new(
            reached_sentinel,
            valid_child,
            self_loop,
            trans,
        ));
        self.state_map.insert(stacks.clone(), sid);
        self.state_stacks.push(stacks);
        Some(sid)
    }

    fn transition_state(&mut self, sid: u32, byte: u8) -> Option<u32> {
        let cached = self.dfa_states[sid as usize].next[byte as usize];
        if cached != UNVISITED {
            return Some(cached);
        }
        let mut next_stacks = std::mem::take(&mut self.tmp_next);
        next_stacks.clear();
        for &(bs, target) in &self.dfa_states[sid as usize].trans {
            if bs.contains(byte) && next_stacks.len() < MAX_LOCAL_STACKS {
                next_stacks.push(target);
            }
        }
        let created = if next_stacks.is_empty() {
            self.tmp_next = next_stacks;
            Some(DEAD)
        } else {
            let key = next_stacks.clone();
            self.tmp_next = next_stacks;
            self.get_or_create_state(key)
        };
        if let Some(target_sid) = created {
            self.dfa_states[sid as usize].next[byte as usize] = target_sid;
        }
        created
    }

    #[allow(clippy::too_many_arguments)]
    fn compile_pos(
        &mut self,
        rule: u16,
        alt: u16,
        elem: u16,
        nullable: bool,
        first_bytes: ByteSet,
        follow: ByteSet,
        accepted_bits: &mut [u64],
        dirty_words: &mut Vec<usize>,
        raw_uncertain: &mut Vec<(u8, u32, u16)>,
    ) -> PosEntry {
        self.reset_local();
        dirty_words.clear();
        raw_uncertain.clear();

        let s0 = self.intern_stack(LocalStack {
            rule,
            alt,
            elem,
            parent: SENTINEL,
        });
        let Some(root_sid) = self.get_or_create_state(vec![s0]) else {
            return PosEntry::minimal(nullable, first_bytes, true);
        };

        let mut overflow_uncertain = false;
        let start_valid = self.dfa_states[root_sid as usize].valid_child;
        for w in 0..4 {
            let mut word = start_valid.bits[w];
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                word &= word - 1;
                let byte = (w * 64 + bit) as u8;
                let child_idx = self.trie.root_children[byte as usize];
                if child_idx == u32::MAX {
                    continue;
                }
                let next_sid = self.transition_state(root_sid, byte);
                match next_sid {
                    Some(DEAD) => {}
                    Some(sid) => {
                        self.walk_dfa(
                            child_idx as usize,
                            1,
                            sid,
                            follow,
                            accepted_bits,
                            dirty_words,
                            raw_uncertain,
                            &mut overflow_uncertain,
                        );
                    }
                    None => {
                        // Vượt giới hạn trạng thái DFA cục bộ: fallback stack DFS trực tiếp.
                        let mut start_stacks = Vec::new();
                        for &(bs, target) in &self.dfa_states[root_sid as usize].trans {
                            if bs.contains(byte) && start_stacks.len() < MAX_LOCAL_STACKS {
                                start_stacks.push(target);
                            }
                        }
                        start_stacks.sort_unstable();
                        start_stacks.dedup();
                        if !start_stacks.is_empty() {
                            self.fallback_levels[1] = start_stacks;
                            self.walk_fallback(
                                child_idx as usize,
                                1,
                                follow,
                                accepted_bits,
                                dirty_words,
                                raw_uncertain,
                                &mut overflow_uncertain,
                            );
                        }
                    }
                }
                if overflow_uncertain {
                    clear_dirty_bits(accepted_bits, dirty_words);
                    raw_uncertain.clear();
                    return PosEntry::minimal(nullable, first_bytes, true);
                }
            }
        }

        // Xây AdaptiveMask từ dirty_words.
        let mut accepted_count = 0usize;
        for &w in dirty_words.iter() {
            accepted_count += accepted_bits[w].count_ones() as usize;
        }
        let accepted = if accepted_count == 0 {
            AdaptiveMask::Empty
        } else if accepted_count <= SPARSE_THRESHOLD {
            let mut toks = Vec::with_capacity(accepted_count);
            dirty_words.sort_unstable();
            for &w in dirty_words.iter() {
                let mut val = accepted_bits[w];
                while val != 0 {
                    let b = val.trailing_zeros() as usize;
                    val &= val - 1;
                    toks.push((w * 64 + b) as u32);
                }
            }
            AdaptiveMask::Sparse(toks)
        } else {
            AdaptiveMask::Bitset(accepted_bits.to_vec())
        };

        // Lọc các token uncertain đã được chấp nhận độc lập ngữ cảnh, gom nhóm theo next_byte.
        raw_uncertain.retain(|&(_, tok_id, _)| !is_bit_set(accepted_bits, tok_id));
        clear_dirty_bits(accepted_bits, dirty_words);

        raw_uncertain.sort_unstable();
        raw_uncertain.dedup();

        let mut next_bytes = ByteSet::empty();
        let mut items = Vec::with_capacity(raw_uncertain.len());
        let mut buckets: Vec<(u8, u32, u32)> = Vec::new();
        for &(nb, tok_id, pop_off) in raw_uncertain.iter() {
            let pos = items.len() as u32;
            items.push(UncertainItem {
                tok_id,
                pop_offset: pop_off,
            });
            if let Some(last) = buckets.last_mut() {
                if last.0 == nb {
                    last.2 = pos + 1;
                    continue;
                }
            }
            next_bytes.insert(nb);
            buckets.push((nb, pos, pos + 1));
        }

        PosEntry {
            accepted,
            uncertain: UncertainTable {
                next_bytes,
                items,
                buckets,
            },
            nullable,
            first_bytes,
            fallback_dynamic: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_dfa(
        &mut self,
        node_idx: usize,
        depth: usize,
        sid: u32,
        follow: ByteSet,
        accepted_bits: &mut [u64],
        dirty_words: &mut Vec<usize>,
        raw_uncertain: &mut Vec<(u8, u32, u16)>,
        overflow_uncertain: &mut bool,
    ) {
        if *overflow_uncertain {
            return;
        }
        let node = &self.trie.nodes[node_idx];
        let own_start = node.own_tok_start as usize;
        let own_end = own_start + node.own_tok_len as usize;
        for &tok in &self.trie.preorder_tokens[own_start..own_end] {
            set_dirty_bit(accepted_bits, dirty_words, tok);
        }

        if node.child_len == 0 {
            return;
        }

        let (reached_sentinel, valid_child, self_loop) = {
            let st = &self.dfa_states[sid as usize];
            (st.reached_sentinel, st.valid_child, st.self_loop)
        };

        // Đường tắt O(1) cho subtree tự lặp hoàn toàn và không chạm SENTINEL.
        if !reached_sentinel && self_loop.bits != [0; 4] {
            let mut all_desc_loop = true;
            for w in 0..4 {
                if (node.desc_bytes.bits[w] & !self_loop.bits[w]) != 0 {
                    all_desc_loop = false;
                    break;
                }
            }
            if all_desc_loop {
                let d_start = node.desc_tok_start as usize;
                let d_end = node.desc_tok_end as usize;
                for &tok in &self.trie.preorder_tokens[d_start..d_end] {
                    set_dirty_bit(accepted_bits, dirty_words, tok);
                }
                return;
            }
        }

        let c_start = node.child_start as usize;
        let c_end = c_start + node.child_len as usize;
        for c_idx in c_start..c_end {
            let eb = self.trie.nodes[c_idx].edge_byte;
            if reached_sentinel
                && follow.contains(eb)
                && !push_subtree_uncertain(
                    self.trie,
                    c_idx,
                    depth as u16,
                    eb,
                    accepted_bits,
                    raw_uncertain,
                )
            {
                *overflow_uncertain = true;
                return;
            }
            if !valid_child.contains(eb) {
                continue;
            }
            match self.transition_state(sid, eb) {
                Some(DEAD) => {}
                Some(next_sid) => {
                    self.walk_dfa(
                        c_idx,
                        depth + 1,
                        next_sid,
                        follow,
                        accepted_bits,
                        dirty_words,
                        raw_uncertain,
                        overflow_uncertain,
                    );
                }
                None => {
                    let mut next_stacks = Vec::new();
                    for &(bs, target) in &self.dfa_states[sid as usize].trans {
                        if bs.contains(eb) && next_stacks.len() < MAX_LOCAL_STACKS {
                            next_stacks.push(target);
                        }
                    }
                    next_stacks.sort_unstable();
                    next_stacks.dedup();
                    if !next_stacks.is_empty() && depth + 1 < self.fallback_levels.len() {
                        self.fallback_levels[depth + 1] = next_stacks;
                        self.walk_fallback(
                            c_idx,
                            depth + 1,
                            follow,
                            accepted_bits,
                            dirty_words,
                            raw_uncertain,
                            overflow_uncertain,
                        );
                    }
                }
            }
            if *overflow_uncertain {
                return;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_fallback(
        &mut self,
        node_idx: usize,
        depth: usize,
        follow: ByteSet,
        accepted_bits: &mut [u64],
        dirty_words: &mut Vec<usize>,
        raw_uncertain: &mut Vec<(u8, u32, u16)>,
        overflow_uncertain: &mut bool,
    ) {
        if *overflow_uncertain {
            return;
        }
        let node = &self.trie.nodes[node_idx];
        let own_start = node.own_tok_start as usize;
        let own_end = own_start + node.own_tok_len as usize;
        for &tok in &self.trie.preorder_tokens[own_start..own_end] {
            set_dirty_bit(accepted_bits, dirty_words, tok);
        }

        if node.child_len == 0 || depth + 1 >= self.fallback_levels.len() {
            return;
        }

        let cur_stacks = std::mem::take(&mut self.fallback_levels[depth]);
        let mut cur_trans = std::mem::take(&mut self.fallback_trans[depth]);
        let (reached_sentinel, valid_child, self_loop) =
            self.expand_local(&cur_stacks, &mut cur_trans);
        self.fallback_levels[depth] = cur_stacks;

        if !reached_sentinel && self_loop.bits != [0; 4] {
            let mut all_desc_loop = true;
            for w in 0..4 {
                if (node.desc_bytes.bits[w] & !self_loop.bits[w]) != 0 {
                    all_desc_loop = false;
                    break;
                }
            }
            if all_desc_loop {
                let d_start = node.desc_tok_start as usize;
                let d_end = node.desc_tok_end as usize;
                for &tok in &self.trie.preorder_tokens[d_start..d_end] {
                    set_dirty_bit(accepted_bits, dirty_words, tok);
                }
                self.fallback_trans[depth] = cur_trans;
                return;
            }
        }

        let c_start = node.child_start as usize;
        let c_end = c_start + node.child_len as usize;
        for c_idx in c_start..c_end {
            let eb = self.trie.nodes[c_idx].edge_byte;
            if reached_sentinel
                && follow.contains(eb)
                && !push_subtree_uncertain(
                    self.trie,
                    c_idx,
                    depth as u16,
                    eb,
                    accepted_bits,
                    raw_uncertain,
                )
            {
                *overflow_uncertain = true;
                self.fallback_trans[depth] = cur_trans;
                return;
            }
            if !valid_child.contains(eb) {
                continue;
            }
            let next_lvl = &mut self.fallback_levels[depth + 1];
            next_lvl.clear();
            for &(bs, target) in &cur_trans {
                if bs.contains(eb) && next_lvl.len() < MAX_LOCAL_STACKS {
                    next_lvl.push(target);
                }
            }
            next_lvl.sort_unstable();
            next_lvl.dedup();
            if next_lvl.is_empty() {
                continue;
            }
            self.walk_fallback(
                c_idx,
                depth + 1,
                follow,
                accepted_bits,
                dirty_words,
                raw_uncertain,
                overflow_uncertain,
            );
            if *overflow_uncertain {
                self.fallback_trans[depth] = cur_trans;
                return;
            }
        }

        self.fallback_trans[depth] = cur_trans;
    }
}

fn push_subtree_uncertain(
    trie: &VocabTrie,
    node_idx: usize,
    pop_offset: u16,
    next_byte: u8,
    accepted_bits: &[u64],
    out: &mut Vec<(u8, u32, u16)>,
) -> bool {
    let node = &trie.nodes[node_idx];
    let own_start = node.own_tok_start as usize;
    let own_end = own_start + node.own_tok_len as usize;
    for &tok in &trie.preorder_tokens[own_start..own_end] {
        if !is_bit_set(accepted_bits, tok) {
            if out.len() >= MAX_UNCERTAIN_PER_POS {
                return false;
            }
            out.push((next_byte, tok, pop_offset));
        }
    }
    let d_start = node.desc_tok_start as usize;
    let d_end = node.desc_tok_end as usize;
    for &tok in &trie.preorder_tokens[d_start..d_end] {
        if !is_bit_set(accepted_bits, tok) {
            if out.len() >= MAX_UNCERTAIN_PER_POS {
                return false;
            }
            out.push((next_byte, tok, pop_offset));
        }
    }
    true
}

#[inline]
fn set_dirty_bit(bits: &mut [u64], dirty_words: &mut Vec<usize>, tok: u32) {
    let idx = tok as usize;
    let w = idx >> 6;
    if w >= bits.len() {
        return;
    }
    if bits[w] == 0 {
        dirty_words.push(w);
    }
    bits[w] |= 1u64 << (idx & 63);
}

#[inline]
fn is_bit_set(bits: &[u64], tok: u32) -> bool {
    let idx = tok as usize;
    let w = idx >> 6;
    w < bits.len() && ((bits[w] >> (idx & 63)) & 1) != 0
}

#[inline]
fn clear_dirty_bits(bits: &mut [u64], dirty_words: &mut Vec<usize>) {
    for w in dirty_words.drain(..) {
        bits[w] = 0;
    }
}
