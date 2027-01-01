//! Speculative Decoding không mất chất lượng (Leviathan et al. 2023) (`docs/B-v4-spec.md §7`).
//!
//! Dùng mô hình nháp (`--draft-model`) sinh K token liên tiếp rồi gọi `target.forward_all_batched`
//! kiểm chứng trong 1 lượt đọc trọng số, kết hợp `Session::truncate` và `GrammarMatcher::snapshot`.

use crate::error::{AppError, Result};
use crate::grammar::{GrammarMatcher, VocabTrie};
use crate::model::Session;
use crate::sampler::Sampler;
use crate::tokenizer::bpe::Bpe;

pub const DEFAULT_DRAFT_TOKENS: usize = 4;
pub const MAX_DRAFT_TOKENS: usize = 8;
pub const DEFAULT_NGRAM_N: usize = 3;
pub const MIN_NGRAM_N: usize = 2;
pub const MAX_NGRAM_N: usize = 6;

/// Cấu hình Prompt Lookup / N-gram Speculative Decoding (không cần model nháp).
#[derive(Debug, Clone, Copy)]
pub struct PromptLookupConfig {
    pub max_ngram: usize,
    pub min_ngram: usize,
    pub k_draft: usize,
    pub adaptive: bool,
}

impl Default for PromptLookupConfig {
    fn default() -> Self {
        Self {
            max_ngram: DEFAULT_NGRAM_N,
            min_ngram: MIN_NGRAM_N,
            k_draft: DEFAULT_DRAFT_TOKENS,
            adaptive: false,
        }
    }
}

impl PromptLookupConfig {
    pub fn validated(mut self) -> Result<Self> {
        if self.max_ngram < MIN_NGRAM_N || self.max_ngram > MAX_NGRAM_N {
            return Err(AppError::InvalidInput(format!(
                "--draft-ngram phải trong {MIN_NGRAM_N}..={MAX_NGRAM_N}, nhận {}",
                self.max_ngram
            )));
        }
        if self.min_ngram < MIN_NGRAM_N || self.min_ngram > self.max_ngram {
            return Err(AppError::InvalidInput(format!(
                "min_ngram ({}) phải trong {MIN_NGRAM_N}..={}",
                self.min_ngram, self.max_ngram
            )));
        }
        if self.k_draft == 0 || self.k_draft > MAX_DRAFT_TOKENS {
            return Err(AppError::InvalidInput(format!(
                "--draft-tokens phải trong 1..={MAX_DRAFT_TOKENS}, nhận {}",
                self.k_draft
            )));
        }
        self.k_draft = self.k_draft.clamp(1, MAX_DRAFT_TOKENS);
        Ok(self)
    }
}

/// Cấu hình Speculative Decoding.
#[derive(Debug, Clone, Copy)]
pub struct SpeculativeConfig {
    pub k_draft: usize,
    pub adaptive: bool,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            k_draft: DEFAULT_DRAFT_TOKENS,
            adaptive: false,
        }
    }
}

impl SpeculativeConfig {
    pub fn validated(mut self) -> Result<Self> {
        if self.k_draft == 0 || self.k_draft > MAX_DRAFT_TOKENS {
            return Err(AppError::InvalidInput(format!(
                "--draft-tokens phải trong 1..={MAX_DRAFT_TOKENS}, nhận {}",
                self.k_draft
            )));
        }
        self.k_draft = self.k_draft.clamp(1, MAX_DRAFT_TOKENS);
        Ok(self)
    }
}

/// Thống kê chấp nhận nháp.
#[derive(Debug, Clone)]
pub struct SpeculativeStats {
    pub drafted: usize,
    pub accepted: usize,
    pub steps: usize,
    pub ema_alpha: f32,
    pub current_k: usize,
    pub lookup_hits: usize,
    pub lookup_misses: usize,
}

impl SpeculativeStats {
    pub fn new(initial_k: usize) -> Self {
        Self {
            drafted: 0,
            accepted: 0,
            steps: 0,
            ema_alpha: 0.7,
            current_k: initial_k,
            lookup_hits: 0,
            lookup_misses: 0,
        }
    }

    pub fn acceptance_rate(&self) -> f64 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f64 / self.drafted as f64
        }
    }
}

/// Kiểm tra bảng từ (`vocab`, `bos`, `eos`) giữa draft và target trùng khớp 100%.
pub fn check_vocab_compatibility(draft: &Bpe, target: &Bpe) -> Result<()> {
    if draft.vocab_len() != target.vocab_len()
        || draft.bos != target.bos
        || draft.eos != target.eos
        || draft.vocab_hash() != target.vocab_hash()
    {
        return Err(AppError::Tokenizer(
            "draft model không cùng tokenizer với target model".into(),
        ));
    }
    Ok(())
}

/// Trạng thái từng slot khi chạy `SpeculativeRunner` theo từng vòng không chặn.
pub struct SpeculativeSessionState {
    pub last_tok: u32,
    pub recent: Vec<u32>,
    pub generated_count: usize,
}

/// Trạng thái từng slot khi chạy `PromptLookupRunner` theo từng vòng không chặn.
pub struct PromptLookupSessionState {
    pub last_tok: u32,
    pub recent: Vec<u32>,
    pub generated_count: usize,
}

/// Bộ điều phối Draft-Verify-Truncate (0 `unsafe`).
pub struct SpeculativeRunner {
    pub cfg: SpeculativeConfig,
    pub stats: SpeculativeStats,
    stop_ids: Vec<u32>,
    draft_probs: Vec<Vec<f32>>,
    target_prob: Vec<f32>,
}

impl SpeculativeRunner {
    pub fn new(cfg: SpeculativeConfig, stop_ids: Vec<u32>, vocab: usize) -> Result<Self> {
        let cfg = cfg.validated()?;
        let draft_probs = (0..MAX_DRAFT_TOKENS).map(|_| vec![0.0; vocab]).collect();
        Ok(Self {
            stats: SpeculativeStats::new(cfg.k_draft),
            cfg,
            stop_ids,
            draft_probs,
            target_prob: vec![0.0; vocab],
        })
    }

    /// Khởi tạo phiên speculative cho 1 prompt trên cặp `draft` + `target` đã reset.
    pub fn start_session(
        draft: &mut Session<'_, '_>,
        target: &mut Session<'_, '_>,
        prompt: &[u32],
    ) -> Result<SpeculativeSessionState> {
        if prompt.is_empty() {
            return Err(AppError::InvalidInput(
                "speculative generate cần ít nhất 1 prompt token".into(),
            ));
        }
        if prompt.len() > 1 {
            let prefix = &prompt[..prompt.len() - 1];
            draft.prefill(prefix)?;
            target.prefill(prefix)?;
        }
        Ok(SpeculativeSessionState {
            last_tok: prompt[prompt.len() - 1],
            recent: prompt.to_vec(),
            generated_count: 0,
        })
    }

    /// Thực thi đúng 1 vòng Draft-Verify-Truncate, ghi token mới vào `out_tokens`.
    /// Trả về `Ok(true)` khi đã gặp stop token hoặc đạt `max_new_tokens`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_round(
        &mut self,
        state: &mut SpeculativeSessionState,
        draft: &mut Session<'_, '_>,
        target: &mut Session<'_, '_>,
        bpe: &Bpe,
        max_new_tokens: usize,
        sampler_draft: &mut Sampler,
        sampler_target: &mut Sampler,
        mut grammar: Option<(&mut GrammarMatcher, &VocabTrie)>,
        out_tokens: &mut Vec<u32>,
    ) -> Result<bool> {
        out_tokens.clear();
        if state.generated_count >= max_new_tokens {
            return Ok(true);
        }

        let rem = max_new_tokens - state.generated_count;
        let k_cur = self.stats.current_k.min(rem);
        let base_pos = target.pos();
        let g_snap = grammar.as_ref().map(|(g, _)| g.snapshot());

        // 1) Pha Draft: chạy draft qua [last_tok, t_0 .. t_{k-2}]
        let mut draft_toks = Vec::with_capacity(k_cur);
        let mut cur_tok = state.last_tok;
        let mut cur_recent = state.recent.clone();

        for i in 0..k_cur {
            let d_logits = draft.step(cur_tok)?;
            let mask_opt = match grammar.as_mut() {
                Some((g, trie)) => g.compute_mask(trie)?,
                None => None,
            };
            sampler_draft.distribution(
                d_logits,
                &cur_recent,
                mask_opt,
                &mut self.draft_probs[i],
            )?;
            let tok = sampler_draft.sample_from_probs(&self.draft_probs[i]);
            draft_toks.push(tok);
            cur_recent.push(tok);
            if let Some((g, _)) = grammar.as_mut() {
                g.advance_token(bpe, tok)?;
            }
            cur_tok = tok;
            if self.stop_ids.contains(&tok) {
                break;
            }
        }

        let drafted_count = draft_toks.len();
        if drafted_count == 0 {
            return Ok(true);
        }
        self.stats.drafted += drafted_count;
        self.stats.steps += 1;

        // 2) Pha Verify: khôi phục grammar, gọi target 1 lần trên [last_tok, t_0 .. t_{k-1}]
        if let (Some((g, _)), Some(ref snap)) = (grammar.as_mut(), &g_snap) {
            g.restore(snap);
        }
        let mut verify_in = Vec::with_capacity(drafted_count + 1);
        verify_in.push(state.last_tok);
        verify_in.extend_from_slice(&draft_toks);

        let use_gpu_argmax =
            sampler_target.is_greedy() && grammar.is_none() && target.supports_gpu_batch_argmax();

        let mut round_accepted = 0usize;
        let mut rejected_tok: Option<u32> = None;
        let mut hit_stop = false;
        let mut bonus_argmax: Option<u32> = None;
        let target_logits = if use_gpu_argmax {
            let (target_argmax, _) =
                target.forward_all_batched_argmax_with_features(&verify_in, [0, 0, 0], false)?;
            for (i, &best) in target_argmax.iter().enumerate().take(drafted_count) {
                let t = draft_toks[i];
                if t == best {
                    round_accepted += 1;
                    out_tokens.push(t);
                    state.recent.push(t);
                    state.generated_count += 1;
                    if self.stop_ids.contains(&t) || state.generated_count >= max_new_tokens {
                        hit_stop = self.stop_ids.contains(&t);
                        break;
                    }
                } else {
                    rejected_tok = Some(best);
                    break;
                }
            }
            bonus_argmax = target_argmax.get(drafted_count).copied();
            Vec::new()
        } else {
            let logits = target.forward_all_batched(&verify_in)?;
            for (i, row_logits) in logits.iter().enumerate().take(drafted_count) {
                let mask_opt = match grammar.as_mut() {
                    Some((g, trie)) => g.compute_mask(trie)?,
                    None => None,
                };
                sampler_target.distribution(
                    row_logits,
                    &state.recent,
                    mask_opt,
                    &mut self.target_prob,
                )?;
                let t = draft_toks[i];
                let ok = if sampler_target.is_greedy() {
                    let best = argmax_slice(&self.target_prob);
                    t as usize == best
                } else {
                    let p_t = self.target_prob[t as usize];
                    let q_t = self.draft_probs[i][t as usize].max(1e-12);
                    let ratio = (p_t / q_t).min(1.0);
                    sampler_target.next_f32() < ratio
                };

                if ok {
                    round_accepted += 1;
                    out_tokens.push(t);
                    state.recent.push(t);
                    state.generated_count += 1;
                    if let Some((g, _)) = grammar.as_mut() {
                        g.advance_token(bpe, t)?;
                    }
                    if self.stop_ids.contains(&t) || state.generated_count >= max_new_tokens {
                        hit_stop = self.stop_ids.contains(&t);
                        break;
                    }
                } else {
                    let corrected = if sampler_target.is_greedy() {
                        argmax_slice(&self.target_prob) as u32
                    } else {
                        sampler_target.sample_residual(&self.target_prob, &self.draft_probs[i])
                    };
                    rejected_tok = Some(corrected);
                    break;
                }
            }
            logits
        };

        self.stats.accepted += round_accepted;
        self.update_adaptive_k(round_accepted, drafted_count);

        if hit_stop || state.generated_count >= max_new_tokens {
            let keep_len = base_pos + 1 + round_accepted;
            if draft.pos() > keep_len {
                draft.truncate(keep_len)?;
            }
            if target.pos() > keep_len {
                target.truncate(keep_len)?;
            }
            return Ok(true);
        }

        if let Some(corrected) = rejected_tok {
            let keep_len = base_pos + 1 + round_accepted;
            if draft.pos() > keep_len {
                draft.truncate(keep_len)?;
            }
            target.truncate(keep_len)?;
            out_tokens.push(corrected);
            state.recent.push(corrected);
            state.generated_count += 1;
            if let Some((g, _)) = grammar.as_mut() {
                g.advance_token(bpe, corrected)?;
            }
            if self.stop_ids.contains(&corrected) || state.generated_count >= max_new_tokens {
                return Ok(true);
            }
            state.last_tok = corrected;
        } else {
            // Toàn bộ k token được chấp nhận: đưa t_{k-1} vào draft để khớp vị trí với target, rồi rút bonus từ p_k.
            let last_draft = draft_toks[drafted_count - 1];
            draft.step(last_draft)?;
            if let Some(bonus) = bonus_argmax {
                out_tokens.push(bonus);
                state.recent.push(bonus);
                state.generated_count += 1;
                if self.stop_ids.contains(&bonus) || state.generated_count >= max_new_tokens {
                    return Ok(true);
                }
                state.last_tok = bonus;
            } else if let Some(bonus_logits) = target_logits.get(drafted_count) {
                let mask_opt = match grammar.as_mut() {
                    Some((g, trie)) => g.compute_mask(trie)?,
                    None => None,
                };
                sampler_target.distribution(
                    bonus_logits,
                    &state.recent,
                    mask_opt,
                    &mut self.target_prob,
                )?;
                let bonus = sampler_target.sample_from_probs(&self.target_prob);
                out_tokens.push(bonus);
                state.recent.push(bonus);
                state.generated_count += 1;
                if let Some((g, _)) = grammar.as_mut() {
                    g.advance_token(bpe, bonus)?;
                }
                if self.stop_ids.contains(&bonus) || state.generated_count >= max_new_tokens {
                    return Ok(true);
                }
                state.last_tok = bonus;
            }
        }

        Ok(false)
    }

    /// Sinh tối đa `max_new_tokens` từ `prompt` với cặp `draft` + `target` đã tạo mới/reset.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &mut self,
        draft: &mut Session<'_, '_>,
        target: &mut Session<'_, '_>,
        bpe: &Bpe,
        prompt: &[u32],
        max_new_tokens: usize,
        sampler_draft: &mut Sampler,
        sampler_target: &mut Sampler,
        mut grammar: Option<(&mut GrammarMatcher, &VocabTrie)>,
    ) -> Result<Vec<u32>> {
        if prompt.is_empty() {
            return Err(AppError::InvalidInput(
                "speculative generate cần ít nhất 1 prompt token".into(),
            ));
        }
        if max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        let mut state = Self::start_session(draft, target, prompt)?;
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut round_out = Vec::with_capacity(MAX_DRAFT_TOKENS + 1);
        loop {
            let g_opt = grammar.as_mut().map(|(g, trie)| (&mut **g, *trie));
            let done = self.step_round(
                &mut state,
                draft,
                target,
                bpe,
                max_new_tokens,
                sampler_draft,
                sampler_target,
                g_opt,
                &mut round_out,
            )?;
            generated.extend_from_slice(&round_out);
            if done {
                break;
            }
        }
        Ok(generated)
    }

    fn update_adaptive_k(&mut self, accepted: usize, drafted: usize) {
        if drafted == 0 {
            return;
        }
        let alpha = accepted as f32 / drafted as f32;
        self.stats.ema_alpha = self.stats.ema_alpha * 0.7 + alpha * 0.3;
        if self.cfg.adaptive {
            if self.stats.ema_alpha > 0.80 {
                self.stats.current_k = (self.stats.current_k + 1).min(MAX_DRAFT_TOKENS);
            } else if self.stats.ema_alpha < 0.45 {
                self.stats.current_k = (self.stats.current_k - 1).max(1);
            }
        }
    }
}

fn argmax_slice(v: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_v {
            best_v = x;
            best = i;
        }
    }
    best
}

#[inline]
fn is_mask_allowed(mask: &[u64], tok: u32) -> bool {
    let idx = tok as usize;
    let word = idx >> 6;
    if word >= mask.len() {
        return false;
    }
    ((mask[word] >> (idx & 63)) & 1) != 0
}

/// Tìm dãy token tiếp nối dựa trên hậu tố n-gram khớp dài nhất và gần nhất trong `history`.
/// Trả về số token nháp ghi vào `out` (`0` nếu không tìm thấy khớp).
pub fn lookup_ngram_draft(
    history: &[u32],
    min_ngram: usize,
    max_ngram: usize,
    max_draft: usize,
    out: &mut Vec<u32>,
) -> usize {
    out.clear();
    let len = history.len();
    if max_draft == 0 || min_ngram == 0 || len < min_ngram + 1 {
        return 0;
    }
    let hi = max_ngram.min(len - 1);
    for n in (min_ngram..=hi).rev() {
        let needle = &history[len - n..len];
        let mut i = len - n - 1;
        loop {
            if &history[i..i + n] == needle {
                let start = i + n;
                let end = (start + max_draft).min(len);
                if end > start {
                    out.extend_from_slice(&history[start..end]);
                    return out.len();
                }
            }
            if i == 0 {
                break;
            }
            i -= 1;
        }
    }
    0
}

/// Bộ điều phối Prompt Lookup / N-gram Speculative Decoding không cần model nháp (0 `unsafe`).
///
/// - Khi khớp n-gram: gọi `target.forward_all_batched` kiểm chứng toàn bộ nháp trong 1 lượt `vkQueueSubmit2`.
/// - Khi không khớp: rơi về `target.step_sample` (GPU Top-K / Masked Top-K nhanh nhất, không đọc logits).
/// - Bảo toàn 100% đầu ra greedy lẫn phân phối stochastic (Dirac-delta `q(t)=1` -> chấp nhận `p(t)`,
///   từ chối lấy mẫu lại từ `p` đã đặt `p(t)=0` và chuẩn hoá lại).
pub struct PromptLookupRunner {
    pub cfg: PromptLookupConfig,
    pub stats: SpeculativeStats,
    stop_ids: Vec<u32>,
    target_prob: Vec<f32>,
    draft_buf: Vec<u32>,
}

impl PromptLookupRunner {
    pub fn new(cfg: PromptLookupConfig, stop_ids: Vec<u32>, vocab: usize) -> Result<Self> {
        let cfg = cfg.validated()?;
        Ok(Self {
            stats: SpeculativeStats::new(cfg.k_draft),
            cfg,
            stop_ids,
            target_prob: vec![0.0; vocab],
            draft_buf: Vec::with_capacity(MAX_DRAFT_TOKENS),
        })
    }

    /// Khởi tạo phiên Prompt Lookup cho 1 prompt trên `target` đã reset.
    pub fn start_session(
        target: &mut Session<'_, '_>,
        prompt: &[u32],
    ) -> Result<PromptLookupSessionState> {
        if prompt.is_empty() {
            return Err(AppError::InvalidInput(
                "prompt lookup speculative generate cần ít nhất 1 prompt token".into(),
            ));
        }
        if prompt.len() > 1 {
            target.prefill(&prompt[..prompt.len() - 1])?;
        }
        Ok(PromptLookupSessionState {
            last_tok: prompt[prompt.len() - 1],
            recent: prompt.to_vec(),
            generated_count: 0,
        })
    }

    /// Thực thi đúng 1 vòng lookup/verify (hoặc `step_sample` khi miss), ghi token mới vào `out_tokens`.
    /// Trả về `Ok(true)` khi đã gặp stop token hoặc đạt `max_new_tokens`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_round(
        &mut self,
        state: &mut PromptLookupSessionState,
        target: &mut Session<'_, '_>,
        bpe: &Bpe,
        max_new_tokens: usize,
        sampler_target: &mut Sampler,
        mut grammar: Option<(&mut GrammarMatcher, &VocabTrie)>,
        out_tokens: &mut Vec<u32>,
    ) -> Result<bool> {
        out_tokens.clear();
        if state.generated_count >= max_new_tokens {
            return Ok(true);
        }

        let rem = max_new_tokens - state.generated_count;
        let k_cur = self.stats.current_k.min(rem);
        lookup_ngram_draft(
            &state.recent,
            self.cfg.min_ngram,
            self.cfg.max_ngram,
            k_cur,
            &mut self.draft_buf,
        );

        // Cắt nháp ngay sau stop token đầu tiên (giống SpeculativeRunner).
        if let Some(pos) = self
            .draft_buf
            .iter()
            .position(|t| self.stop_ids.contains(t))
        {
            self.draft_buf.truncate(pos + 1);
        }

        // Lọc tiền tố nháp hợp lệ với GrammarMatcher nếu đang ràng buộc schema/GBNF.
        if !self.draft_buf.is_empty() {
            if let Some((g, trie)) = grammar.as_mut() {
                let snap = g.snapshot();
                let mut keep = 0usize;
                for &tok in &self.draft_buf {
                    let allowed = match g.compute_mask(trie)? {
                        Some(mask) => is_mask_allowed(mask, tok),
                        None => true,
                    };
                    if !allowed {
                        break;
                    }
                    g.advance_token(bpe, tok)?;
                    keep += 1;
                }
                g.restore(&snap);
                self.draft_buf.truncate(keep);
            }
        }

        // Nhánh miss: dùng `step_sample` (GPU Top-K / Masked Top-K) với overhead gần bằng 0.
        if self.draft_buf.is_empty() {
            self.stats.lookup_misses += 1;
            let mask_opt = match grammar.as_mut() {
                Some((g, trie)) => g.compute_mask(trie)?,
                None => None,
            };
            let next = target.step_sample(
                state.last_tok,
                sampler_target,
                &state.recent,
                mask_opt,
                false,
            )?;
            out_tokens.push(next);
            state.recent.push(next);
            state.generated_count += 1;
            if let Some((g, _)) = grammar.as_mut() {
                g.advance_token(bpe, next)?;
            }
            state.last_tok = next;
            return Ok(self.stop_ids.contains(&next) || state.generated_count >= max_new_tokens);
        }

        // Nhánh hit: kiểm chứng 1 lượt batched cho [last_tok, d_0 .. d_{k-1}].
        self.stats.lookup_hits += 1;
        let base_pos = target.pos();
        let drafted_count = self.draft_buf.len();
        self.stats.drafted += drafted_count;
        self.stats.steps += 1;

        let mut verify_in = Vec::with_capacity(drafted_count + 1);
        verify_in.push(state.last_tok);
        verify_in.extend_from_slice(&self.draft_buf);

        let use_gpu_argmax =
            sampler_target.is_greedy() && grammar.is_none() && target.supports_gpu_batch_argmax();

        let mut round_accepted = 0usize;
        let mut rejected_tok: Option<u32> = None;
        let mut hit_stop = false;
        let mut bonus_argmax: Option<u32> = None;
        let target_logits = if use_gpu_argmax {
            let (target_argmax, _) =
                target.forward_all_batched_argmax_with_features(&verify_in, [0, 0, 0], false)?;
            for (i, &best) in target_argmax.iter().enumerate().take(drafted_count) {
                let t = self.draft_buf[i];
                if t == best {
                    round_accepted += 1;
                    out_tokens.push(t);
                    state.recent.push(t);
                    state.generated_count += 1;
                    if self.stop_ids.contains(&t) || state.generated_count >= max_new_tokens {
                        hit_stop = self.stop_ids.contains(&t);
                        break;
                    }
                } else {
                    rejected_tok = Some(best);
                    break;
                }
            }
            bonus_argmax = target_argmax.get(drafted_count).copied();
            Vec::new()
        } else {
            let logits = target.forward_all_batched(&verify_in)?;
            for (i, row_logits) in logits.iter().enumerate().take(drafted_count) {
                let mask_opt = match grammar.as_mut() {
                    Some((g, trie)) => g.compute_mask(trie)?,
                    None => None,
                };
                sampler_target.distribution(
                    row_logits,
                    &state.recent,
                    mask_opt,
                    &mut self.target_prob,
                )?;
                let t = self.draft_buf[i];
                let ok = if sampler_target.is_greedy() {
                    t as usize == argmax_slice(&self.target_prob)
                } else {
                    let p_t = self.target_prob[t as usize];
                    p_t >= 1.0 - 1e-7 || sampler_target.next_f32() < p_t
                };

                if ok {
                    round_accepted += 1;
                    out_tokens.push(t);
                    state.recent.push(t);
                    state.generated_count += 1;
                    if let Some((g, _)) = grammar.as_mut() {
                        g.advance_token(bpe, t)?;
                    }
                    if self.stop_ids.contains(&t) || state.generated_count >= max_new_tokens {
                        hit_stop = self.stop_ids.contains(&t);
                        break;
                    }
                } else {
                    let corrected = if sampler_target.is_greedy() {
                        argmax_slice(&self.target_prob) as u32
                    } else {
                        self.target_prob[t as usize] = 0.0;
                        let sum: f32 = self.target_prob.iter().sum();
                        if sum > 1e-12 {
                            let inv = 1.0 / sum;
                            for x in &mut self.target_prob {
                                *x *= inv;
                            }
                            sampler_target.sample_from_probs(&self.target_prob)
                        } else {
                            argmax_slice(&self.target_prob) as u32
                        }
                    };
                    rejected_tok = Some(corrected);
                    break;
                }
            }
            logits
        };

        self.stats.accepted += round_accepted;
        self.update_adaptive_k(round_accepted, drafted_count);

        if hit_stop || state.generated_count >= max_new_tokens {
            let keep_len = base_pos + 1 + round_accepted;
            if target.pos() > keep_len {
                target.truncate(keep_len)?;
            }
            return Ok(true);
        }

        if let Some(corrected) = rejected_tok {
            let keep_len = base_pos + 1 + round_accepted;
            target.truncate(keep_len)?;
            out_tokens.push(corrected);
            state.recent.push(corrected);
            state.generated_count += 1;
            if let Some((g, _)) = grammar.as_mut() {
                g.advance_token(bpe, corrected)?;
            }
            if self.stop_ids.contains(&corrected) || state.generated_count >= max_new_tokens {
                return Ok(true);
            }
            state.last_tok = corrected;
        } else if let Some(bonus) = bonus_argmax {
            out_tokens.push(bonus);
            state.recent.push(bonus);
            state.generated_count += 1;
            if self.stop_ids.contains(&bonus) || state.generated_count >= max_new_tokens {
                return Ok(true);
            }
            state.last_tok = bonus;
        } else if let Some(bonus_logits) = target_logits.get(drafted_count) {
            let mask_opt = match grammar.as_mut() {
                Some((g, trie)) => g.compute_mask(trie)?,
                None => None,
            };
            sampler_target.distribution(
                bonus_logits,
                &state.recent,
                mask_opt,
                &mut self.target_prob,
            )?;
            let bonus = sampler_target.sample_from_probs(&self.target_prob);
            out_tokens.push(bonus);
            state.recent.push(bonus);
            state.generated_count += 1;
            if let Some((g, _)) = grammar.as_mut() {
                g.advance_token(bpe, bonus)?;
            }
            if self.stop_ids.contains(&bonus) || state.generated_count >= max_new_tokens {
                return Ok(true);
            }
            state.last_tok = bonus;
        }

        Ok(false)
    }

    pub fn generate(
        &mut self,
        target: &mut Session<'_, '_>,
        bpe: &Bpe,
        prompt: &[u32],
        max_new_tokens: usize,
        sampler_target: &mut Sampler,
        mut grammar: Option<(&mut GrammarMatcher, &VocabTrie)>,
    ) -> Result<Vec<u32>> {
        if prompt.is_empty() {
            return Err(AppError::InvalidInput(
                "prompt lookup speculative generate cần ít nhất 1 prompt token".into(),
            ));
        }
        if max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        let mut state = Self::start_session(target, prompt)?;
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut round_out = Vec::with_capacity(MAX_DRAFT_TOKENS + 1);
        loop {
            let g_opt = grammar.as_mut().map(|(g, trie)| (&mut **g, *trie));
            let done = self.step_round(
                &mut state,
                target,
                bpe,
                max_new_tokens,
                sampler_target,
                g_opt,
                &mut round_out,
            )?;
            generated.extend_from_slice(&round_out);
            if done {
                break;
            }
        }
        Ok(generated)
    }

    fn update_adaptive_k(&mut self, accepted: usize, drafted: usize) {
        if drafted == 0 {
            return;
        }
        let alpha = accepted as f32 / drafted as f32;
        self.stats.ema_alpha = self.stats.ema_alpha * 0.7 + alpha * 0.3;
        if self.cfg.adaptive {
            if self.stats.ema_alpha > 0.75 {
                self.stats.current_k = (self.stats.current_k + 1).min(MAX_DRAFT_TOKENS);
            } else if self.stats.ema_alpha < 0.35 {
                self.stats.current_k = (self.stats.current_k - 1).max(1);
            }
        }
    }
}
