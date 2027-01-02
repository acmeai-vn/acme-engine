//! Block-based KV cache allocator & automatic cross-slot prefix caching (`PagedAttention`).
//!
//! Uses fixed `KV_BLOCK_SIZE = 16` token blocks so CUDA WMMA FA2 (`tile=32`, 2 blocks)
//! and Split-K Flash-Decoding (4 warps × stride 4) preserve coalesced intra-block reads,
//! while breaking the rigid `slot_ctx = total_ctx / parallel` ceiling and enabling
//! zero-copy prefix sharing across concurrent slots (`0 unsafe`, pure `std`).

use std::collections::{HashMap, VecDeque};

/// Number of logical tokens per physical KV block.
pub const KV_BLOCK_SIZE: usize = 16;

/// Deterministic 128-bit chained hash identifying a full sealed `KV_BLOCK_SIZE`-token prefix block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockHash(pub u64, pub u64);

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Computes the chained 128-bit hash for one full block given its optional parent hash.
pub fn hash_kv_block(parent: Option<BlockHash>, tokens: &[u32]) -> BlockHash {
    let (mut h0, mut h1) = match parent {
        Some(p) => (p.0, p.1),
        None => (0xCBF2_9CE4_8422_2325, 0x8422_2325_CBF2_9CE4),
    };
    h0 = splitmix64(h0 ^ (tokens.len() as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
    h1 = splitmix64(h1 ^ (tokens.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    for (i, &tok) in tokens.iter().enumerate() {
        let t = tok as u64;
        h0 = splitmix64(h0 ^ t.wrapping_add((i as u64) << 32));
        h1 ^= t.wrapping_mul(0x0100_0000_01B3);
        h1 = splitmix64(h1 ^ (h0 >> 17));
    }
    BlockHash(h0, h1)
}

/// Computes chained 128-bit hashes for every complete `KV_BLOCK_SIZE`-token chunk in `tokens`.
pub fn compute_block_hashes(tokens: &[u32]) -> Vec<BlockHash> {
    let n_full = tokens.len() / KV_BLOCK_SIZE;
    let mut out = Vec::with_capacity(n_full);
    let mut parent = None;
    for chunk in tokens.chunks_exact(KV_BLOCK_SIZE) {
        let h = hash_kv_block(parent, chunk);
        out.push(h);
        parent = Some(h);
    }
    out
}

/// Per-slot mapping from logical block index (`pos / KV_BLOCK_SIZE`) to physical pool block ID.
#[derive(Debug, Clone, Default)]
pub struct SlotBlockTable {
    pub blocks: Vec<u32>,
    /// Number of leading full blocks that have been sealed into the global prefix cache.
    pub sealed_blocks: usize,
    /// Chained hash of the last sealed block for O(1) incremental sealing.
    pub last_sealed_hash: Option<BlockHash>,
}

impl SlotBlockTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.blocks.clear();
        self.sealed_blocks = 0;
        self.last_sealed_hash = None;
    }

    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Maps a logical token position to its physical token slot in the shared KV pool.
    #[inline]
    pub fn physical_pos(&self, logical_pos: usize) -> Option<usize> {
        let blk = logical_pos / KV_BLOCK_SIZE;
        let off = logical_pos % KV_BLOCK_SIZE;
        self.blocks
            .get(blk)
            .map(|&phys| (phys as usize) * KV_BLOCK_SIZE + off)
    }
}

/// Reference-counted physical KV block allocator with automatic prefix caching and LRU eviction.
#[derive(Debug)]
pub struct KvBlockAllocator {
    num_blocks: usize,
    ref_counts: Vec<u32>,
    block_hashes: Vec<Option<BlockHash>>,
    block_stamp: Vec<u64>,
    free_list: Vec<u32>,
    evictable_lru: VecDeque<(u32, u64)>,
    prefix_index: HashMap<BlockHash, u32>,
    used_blocks: usize,
    cached_prefix_blocks: usize,
}

impl KvBlockAllocator {
    pub fn new(num_blocks: usize) -> Self {
        let mut free_list = Vec::with_capacity(num_blocks);
        for b in (0..num_blocks).rev() {
            free_list.push(b as u32);
        }
        Self {
            num_blocks,
            ref_counts: vec![0; num_blocks],
            block_hashes: vec![None; num_blocks],
            block_stamp: vec![0; num_blocks],
            free_list,
            evictable_lru: VecDeque::new(),
            prefix_index: HashMap::new(),
            used_blocks: 0,
            cached_prefix_blocks: 0,
        }
    }

    #[inline]
    pub fn total_blocks(&self) -> usize {
        self.num_blocks
    }

    /// Number of physical blocks currently pinned by active slots (`ref_count >= 1`).
    #[inline]
    pub fn used_blocks(&self) -> usize {
        self.used_blocks
    }

    /// Number of unpinned physical blocks retained in the warm prefix LRU cache (`ref_count == 0`).
    #[inline]
    pub fn cached_prefix_blocks(&self) -> usize {
        self.cached_prefix_blocks
    }

    /// Number of completely free physical blocks with no cached prefix hash.
    #[inline]
    pub fn free_blocks(&self) -> usize {
        self.free_list.len()
    }

    /// Number of blocks that can be allocated immediately (free + evictable warm prefix blocks).
    #[inline]
    pub fn available_blocks(&self) -> usize {
        self.num_blocks.saturating_sub(self.used_blocks)
    }

    /// Returns the longest contiguous prefix of physical block IDs matching `hashes`.
    /// Includes both active (pinned by another slot) and warm LRU blocks!
    pub fn match_prefix(&self, hashes: &[BlockHash]) -> Vec<u32> {
        let mut matched = Vec::new();
        for &h in hashes {
            if let Some(&blk) = self.prefix_index.get(&h) {
                matched.push(blk);
            } else {
                break;
            }
        }
        matched
    }

    /// Pins `blocks` (incrementing refcount). Warm LRU blocks transition from cached to used.
    pub fn pin_blocks(&mut self, blocks: &[u32]) {
        for &blk in blocks {
            let idx = blk as usize;
            debug_assert!(idx < self.num_blocks, "block {blk} out of bounds");
            let rc = self.ref_counts[idx];
            if rc == 0 {
                self.used_blocks += 1;
                if self.block_hashes[idx].is_some() {
                    self.cached_prefix_blocks = self.cached_prefix_blocks.saturating_sub(1);
                    self.block_stamp[idx] = self.block_stamp[idx].wrapping_add(1);
                }
            }
            self.ref_counts[idx] = rc + 1;
        }
    }

    /// Counts how many additional blocks are needed to cover `total_needed_blocks` after
    /// reusing `matched_prefix_blocks` (accounting for the fact that pinning a warm prefix block
    /// reduces `available_blocks()` by 1).
    pub fn can_admit(&self, matched_prefix_blocks: &[u32], new_blocks_needed: usize) -> bool {
        let mut newly_pinned_evictable = 0usize;
        for &b in matched_prefix_blocks {
            if self.ref_counts[b as usize] == 0 {
                newly_pinned_evictable += 1;
            }
        }
        self.available_blocks() >= newly_pinned_evictable.saturating_add(new_blocks_needed)
    }

    /// Allocates one exclusive physical block (`ref_count = 1`), preferring free blocks over LRU eviction.
    pub fn alloc_one(&mut self, _tick: u64) -> Option<u32> {
        if let Some(b) = self.free_list.pop() {
            let idx = b as usize;
            debug_assert_eq!(self.ref_counts[idx], 0);
            debug_assert!(self.block_hashes[idx].is_none());
            self.ref_counts[idx] = 1;
            self.used_blocks += 1;
            return Some(b);
        }

        while let Some((b, stamp)) = self.evictable_lru.pop_front() {
            let idx = b as usize;
            if self.ref_counts[idx] != 0 || self.block_stamp[idx] != stamp {
                continue;
            }
            if let Some(old_h) = self.block_hashes[idx].take() {
                if self.prefix_index.get(&old_h).copied() == Some(b) {
                    self.prefix_index.remove(&old_h);
                }
                self.cached_prefix_blocks = self.cached_prefix_blocks.saturating_sub(1);
            }
            self.block_stamp[idx] = self.block_stamp[idx].wrapping_add(1);
            self.ref_counts[idx] = 1;
            self.used_blocks += 1;
            return Some(b);
        }
        None
    }

    /// Atomically allocates `count` exclusive physical blocks (`ref_count = 1` each).
    /// Returns `None` without modifying allocator state if fewer than `count` blocks are available.
    pub fn alloc_blocks(&mut self, count: usize, tick: u64) -> Option<Vec<u32>> {
        if self.available_blocks() < count {
            return None;
        }
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let b = self.alloc_one(tick)?;
            out.push(b);
        }
        Some(out)
    }

    /// Marks a full `KV_BLOCK_SIZE`-token block as immutable and registers it in the prefix index.
    pub fn seal_block(&mut self, block: u32, hash: BlockHash) {
        let idx = block as usize;
        if idx >= self.num_blocks || self.ref_counts[idx] == 0 {
            return;
        }
        if self.block_hashes[idx].is_some() {
            return;
        }
        self.block_hashes[idx] = Some(hash);
        self.prefix_index.entry(hash).or_insert(block);
    }

    /// Decrements reference counts on `blocks`, returning zero-ref blocks to LRU (if sealed) or free list.
    pub fn release_blocks(&mut self, blocks: &[u32], _tick: u64) {
        for &blk in blocks {
            let idx = blk as usize;
            if idx >= self.num_blocks || self.ref_counts[idx] == 0 {
                continue;
            }
            self.ref_counts[idx] -= 1;
            if self.ref_counts[idx] == 0 {
                self.used_blocks = self.used_blocks.saturating_sub(1);
                if self.block_hashes[idx].is_some() {
                    let st = self.block_stamp[idx].wrapping_add(1);
                    self.block_stamp[idx] = st;
                    self.cached_prefix_blocks += 1;
                    self.evictable_lru.push_back((blk, st));
                } else {
                    self.free_list.push(blk);
                }
            }
        }
    }

    /// Drops tail blocks beyond `keep_tokens` from `table` and releases them.
    pub fn truncate_blocks(&mut self, table: &mut SlotBlockTable, keep_tokens: usize, tick: u64) {
        let keep_blocks = keep_tokens.div_ceil(KV_BLOCK_SIZE);
        if table.blocks.len() > keep_blocks {
            let tail: Vec<u32> = table.blocks.drain(keep_blocks..).collect();
            self.release_blocks(&tail, tick);
        }
        table.sealed_blocks = table
            .sealed_blocks
            .min(keep_tokens / KV_BLOCK_SIZE)
            .min(table.blocks.len());
        if table.sealed_blocks == 0 {
            table.last_sealed_hash = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_invariants(a: &KvBlockAllocator) {
        assert_eq!(
            a.used_blocks() + a.cached_prefix_blocks() + a.free_blocks(),
            a.total_blocks(),
            "used={} cached={} free={} total={}",
            a.used_blocks(),
            a.cached_prefix_blocks(),
            a.free_blocks(),
            a.total_blocks()
        );
    }

    #[test]
    fn alloc_release_and_atomicity() {
        let mut a = KvBlockAllocator::new(4);
        assert_invariants(&a);
        assert_eq!(a.alloc_blocks(5, 1), None);
        assert_eq!(a.used_blocks(), 0);
        assert_invariants(&a);

        let b = a.alloc_blocks(3, 1).unwrap();
        assert_eq!(b, vec![0, 1, 2]);
        assert_eq!(a.used_blocks(), 3);
        assert_eq!(a.free_blocks(), 1);
        assert_invariants(&a);

        a.release_blocks(&b, 2);
        assert_eq!(a.used_blocks(), 0);
        assert_eq!(a.free_blocks(), 4);
        assert_invariants(&a);
    }

    #[test]
    fn cross_slot_prefix_sharing_and_lru_eviction() {
        let mut a = KvBlockAllocator::new(4);
        let tok_a: Vec<u32> = (0..16).collect();
        let tok_b: Vec<u32> = (16..32).collect();
        let ha = hash_kv_block(None, &tok_a);
        let hb = hash_kv_block(Some(ha), &tok_b);

        // Slot 0 allocates and seals block A, B.
        let b0 = a.alloc_one(1).unwrap();
        let b1 = a.alloc_one(1).unwrap();
        a.seal_block(b0, ha);
        a.seal_block(b1, hb);
        assert_invariants(&a);

        // Slot 1 matches active prefix [b0, b1] while Slot 0 still holds them!
        let m = a.match_prefix(&[ha, hb]);
        assert_eq!(m, vec![b0, b1]);
        assert!(a.can_admit(&m, 1));
        a.pin_blocks(&m);
        let s1_tail = a.alloc_one(2).unwrap();
        assert_eq!(a.used_blocks(), 3);
        assert_invariants(&a);

        // Releasing Slot 0 keeps [b0, b1] pinned for Slot 1.
        a.release_blocks(&[b0, b1], 3);
        assert_eq!(a.used_blocks(), 3);
        assert_eq!(a.cached_prefix_blocks(), 0);
        assert_invariants(&a);

        // Releasing Slot 1 moves [b0, b1] to warm LRU prefix cache; s1_tail returns to free.
        a.release_blocks(&[b0, b1, s1_tail], 4);
        assert_eq!(a.used_blocks(), 0);
        assert_eq!(a.cached_prefix_blocks(), 2);
        assert_eq!(a.free_blocks(), 2);
        assert_invariants(&a);

        // Exhaust free blocks (2 free), then next alloc MUST evict oldest warm block (b0 = ha).
        let _x0 = a.alloc_one(5).unwrap();
        let _x1 = a.alloc_one(5).unwrap();
        assert_eq!(a.free_blocks(), 0);
        assert_eq!(a.cached_prefix_blocks(), 2);
        let evicted = a.alloc_one(6).unwrap();
        assert_eq!(evicted, b0);
        assert_eq!(a.match_prefix(&[ha]), Vec::<u32>::new());
        assert_eq!(a.cached_prefix_blocks(), 1);
        assert_invariants(&a);
    }

    #[test]
    fn chained_hash_is_order_and_parent_sensitive() {
        let t1: Vec<u32> = (0..32).collect();
        let mut t2 = t1.clone();
        t2.swap(0, 1);
        let h1 = compute_block_hashes(&t1);
        let h2 = compute_block_hashes(&t2);
        assert_eq!(h1.len(), 2);
        assert_ne!(h1[0], h2[0]);
        assert_ne!(h1[1], h2[1]);
        assert_ne!(hash_kv_block(None, &t1[16..]), h1[1]);
    }

    #[test]
    fn truncate_blocks_releases_tail() {
        let mut a = KvBlockAllocator::new(4);
        let blocks = a.alloc_blocks(3, 1).unwrap();
        let mut tbl = SlotBlockTable {
            blocks,
            sealed_blocks: 2,
            last_sealed_hash: None,
        };
        a.truncate_blocks(&mut tbl, 17, 2);
        assert_eq!(tbl.blocks.len(), 2);
        assert_eq!(tbl.sealed_blocks, 1);
        assert_eq!(a.used_blocks(), 2);
        assert_eq!(a.free_blocks(), 2);
        assert_invariants(&a);
    }
}
