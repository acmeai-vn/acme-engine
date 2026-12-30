//! Cây tiền tố byte nén phẳng (`VocabTrie`) dựng 1 lần từ bảng từ `Bpe` (`docs/B-v4-spec.md §6.2`).
//!
//! Giữ mảng phẳng (`Vec<TrieNode>` + `preorder_tokens`), không cấp phát từng node rời rạc,
//! và lưu `desc_bytes` để nhánh tự lặp bên trong chuỗi JSON cắt tỉa toàn bộ subtree ở O(1).

use crate::grammar::gbnf::ByteSet;
use crate::tokenizer::bpe::Bpe;

/// Một nút trong cây tiền tố byte từ vựng.
#[derive(Debug, Clone)]
pub struct TrieNode {
    pub edge_byte: u8,
    pub child_start: u32,
    pub child_len: u16,
    pub own_tok_start: u32,
    pub own_tok_len: u16,
    /// Dải trong `preorder_tokens` của toàn bộ token con cháu (không tính token ở chính node này).
    pub desc_tok_start: u32,
    pub desc_tok_end: u32,
    /// Hợp tất cả byte trên các cạnh con cháu nghiêm ngặt phía dưới node này.
    pub desc_bytes: ByteSet,
}

/// Cây tiền tố byte từ vựng cho `GrammarMatcher`.
#[derive(Debug, Clone)]
pub struct VocabTrie {
    pub nodes: Vec<TrieNode>,
    pub preorder_tokens: Vec<u32>,
    pub root_children: [u32; 256],
    pub token_bytes_blob: Vec<u8>,
    pub token_byte_ranges: Vec<(u32, u16)>,
    pub eos_ids: Vec<u32>,
    pub vocab_size: usize,
    pub max_token_len: usize,
}

#[derive(Default)]
struct BuildNode {
    children: Vec<(u8, usize)>,
    tokens: Vec<u32>,
}

impl VocabTrie {
    /// Lấy lát cắt byte của token `tok_id` ở O(1), 0 cấp phát heap.
    #[inline]
    pub fn token_bytes(&self, tok_id: u32) -> &[u8] {
        let Some(&(off, len)) = self.token_byte_ranges.get(tok_id as usize) else {
            return &[];
        };
        let start = off as usize;
        let end = start + len as usize;
        &self.token_bytes_blob[start..end]
    }

    /// Dựng `VocabTrie` 1 lần khi nạp model hoặc khởi động `engine serve`.
    pub fn from_bpe(bpe: &Bpe) -> Self {
        let vocab_size = bpe.vocab_len();
        let mut arena: Vec<BuildNode> = vec![BuildNode::default()];
        let mut token_bytes_blob: Vec<u8> = Vec::with_capacity(vocab_size * 6);
        let mut token_byte_ranges: Vec<(u32, u16)> = vec![(0, 0); vocab_size];
        let mut max_token_len = 1usize;

        for (id, range_slot) in token_byte_ranges.iter_mut().enumerate().take(vocab_size) {
            let tok_id = id as u32;
            let Some(bytes) = bpe.grammar_token_bytes(tok_id) else {
                continue;
            };
            max_token_len = max_token_len.max(bytes.len());
            if let (Ok(off), Ok(len)) = (
                u32::try_from(token_bytes_blob.len()),
                u16::try_from(bytes.len()),
            ) {
                token_bytes_blob.extend_from_slice(&bytes);
                *range_slot = (off, len);
            }
            let mut cur = 0usize;
            for &b in &bytes {
                if let Some(&(_, next)) = arena[cur].children.iter().find(|&&(eb, _)| eb == b) {
                    cur = next;
                } else {
                    let next = arena.len();
                    arena.push(BuildNode::default());
                    arena[cur].children.push((b, next));
                    cur = next;
                }
            }
            arena[cur].tokens.push(tok_id);
        }

        for node in &mut arena {
            node.children.sort_unstable_by_key(|&(b, _)| b);
        }

        let mut nodes: Vec<TrieNode> = Vec::with_capacity(arena.len());
        let mut preorder_tokens: Vec<u32> = Vec::with_capacity(vocab_size);
        let mut root_children = [u32::MAX; 256];

        // Tạo mảng con tuần tự dạng level-order / DFS đệ quy (độ sâu trie ~ <= 64).
        nodes.push(TrieNode {
            edge_byte: 0,
            child_start: 0,
            child_len: 0,
            own_tok_start: 0,
            own_tok_len: 0,
            desc_tok_start: 0,
            desc_tok_end: 0,
            desc_bytes: ByteSet::empty(),
        });

        build_packed(&arena, 0, 0, &mut nodes, &mut preorder_tokens);
        let rc_start = nodes[0].child_start as usize;
        let rc_len = nodes[0].child_len as usize;
        for (rel, node) in nodes[rc_start..rc_start + rc_len].iter().enumerate() {
            root_children[node.edge_byte as usize] = (rc_start + rel) as u32;
        }

        Self {
            nodes,
            preorder_tokens,
            root_children,
            token_bytes_blob,
            token_byte_ranges,
            eos_ids: bpe.stop_token_ids(),
            vocab_size,
            max_token_len,
        }
    }
}

fn build_packed(
    arena: &[BuildNode],
    src_idx: usize,
    dst_idx: usize,
    nodes: &mut Vec<TrieNode>,
    preorder_tokens: &mut Vec<u32>,
) -> ByteSet {
    let own_start = preorder_tokens.len() as u32;
    let own_len = arena[src_idx].tokens.len() as u16;
    preorder_tokens.extend_from_slice(&arena[src_idx].tokens);

    let child_start = nodes.len() as u32;
    let child_len = arena[src_idx].children.len() as u16;
    let mut desc_bytes = ByteSet::empty();

    for &(eb, _) in &arena[src_idx].children {
        desc_bytes.insert(eb);
        nodes.push(TrieNode {
            edge_byte: eb,
            child_start: 0,
            child_len: 0,
            own_tok_start: 0,
            own_tok_len: 0,
            desc_tok_start: 0,
            desc_tok_end: 0,
            desc_bytes: ByteSet::empty(),
        });
    }

    let desc_tok_start = preorder_tokens.len() as u32;
    for (i, &(_, child_src)) in arena[src_idx].children.iter().enumerate() {
        let child_dst = child_start as usize + i;
        let sub_desc = build_packed(arena, child_src, child_dst, nodes, preorder_tokens);
        desc_bytes.union_assign(&sub_desc);
    }
    let desc_tok_end = preorder_tokens.len() as u32;

    nodes[dst_idx].child_start = child_start;
    nodes[dst_idx].child_len = child_len;
    nodes[dst_idx].own_tok_start = own_start;
    nodes[dst_idx].own_tok_len = own_len;
    nodes[dst_idx].desc_tok_start = desc_tok_start;
    nodes[dst_idx].desc_tok_end = desc_tok_end;
    nodes[dst_idx].desc_bytes = desc_bytes;
    desc_bytes
}
