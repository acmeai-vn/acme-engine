//! Lấy mẫu token tiếp theo từ logits.
//!
//! Thứ tự áp dụng bắt buộc (theo `docs/B-v0-spec.md` mục 11.2):
//! 0. `temperature == 0.0` → bỏ qua 1–5, lấy `argmax`
//! 1. `logits /= temperature`
//! 2. repetition penalty trên cửa sổ cuối (mỗi token distinct phạt đúng 1 lần)
//! 3. top-k
//! 4. top-p
//! 5. softmax + multinomial (`ChaCha20Rng`)

/// Tham số lấy mẫu.
#[derive(Debug, Clone)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub seed: u64,
}

impl SamplerConfig {
    /// Cấu hình greedy tất định (dùng cho test và `bench`).
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 1,
        }
    }
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.05,
            repeat_last_n: 64,
            seed: 42,
        }
    }
}

/// Trạng thái sampler (giữ RNG và buffer để không cấp phát lại).
pub struct Sampler {
    cfg: SamplerConfig,
    rng: ChaCha20Rng,
    probs: Vec<(u32, f32)>,
    buf: Vec<f32>,
}

impl Sampler {
    pub fn new(vocab: usize, cfg: SamplerConfig) -> Self {
        Self {
            rng: ChaCha20Rng::seed_from_u64(cfg.seed),
            probs: Vec::with_capacity(vocab),
            buf: vec![0.0; vocab],
            cfg,
        }
    }

    pub fn config(&self) -> &SamplerConfig {
        &self.cfg
    }

    pub fn is_greedy(&self) -> bool {
        let t = self.cfg.temperature;
        !t.is_finite() || t <= 0.0
    }

    pub fn next_f32(&mut self) -> f32 {
        self.rng.next_f32()
    }

    pub fn reset(&mut self, seed: u64) {
        self.rng = ChaCha20Rng::seed_from_u64(seed);
    }

    /// Chuẩn bị buffer `self.buf` và áp temperature + repeat penalty + tuỳ chọn bitmask grammar.
    fn prepare_masked_logits(
        &mut self,
        logits: &[f32],
        recent: &[u32],
        allowed_mask: Option<&[u64]>,
    ) -> crate::error::Result<()> {
        if self.buf.len() != logits.len() {
            self.buf.resize(logits.len(), 0.0);
        }
        self.buf.copy_from_slice(logits);

        let inv_t = if self.is_greedy() {
            1.0
        } else {
            1.0 / self.cfg.temperature
        };
        if !self.is_greedy() {
            for v in self.buf.iter_mut() {
                *v *= inv_t;
            }
            let n = self.cfg.repeat_last_n.min(recent.len());
            if self.cfg.repeat_penalty > 1.0 && n > 0 {
                let penalty = self.cfg.repeat_penalty;
                let window = &recent[recent.len() - n..];
                for (idx, &tok) in window.iter().enumerate() {
                    if window[..idx].contains(&tok) {
                        continue;
                    }
                    let i = tok as usize;
                    if i >= self.buf.len() {
                        continue;
                    }
                    let v = self.buf[i];
                    self.buf[i] = if v > 0.0 { v / penalty } else { v * penalty };
                }
            }
        }

        if let Some(mask) = allowed_mask {
            let mut any_allowed = false;
            for (i, v) in self.buf.iter_mut().enumerate() {
                let w = i >> 6;
                let ok = w < mask.len() && ((mask[w] >> (i & 63)) & 1) != 0;
                if ok {
                    any_allowed = true;
                } else {
                    *v = f32::NEG_INFINITY;
                }
            }
            if !any_allowed {
                return Err(crate::error::AppError::Grammar(
                    "grammar mask cấm toàn bộ vocab".into(),
                ));
            }
        }
        Ok(())
    }

    /// Rút gọn danh sách ứng viên trên `self.probs` theo `top_k` / `softmax` / `top_p` -> trả về số phần tử `keep`.
    fn build_filtered_probs(&mut self) -> usize {
        self.probs.clear();
        self.probs.extend(
            self.buf
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, v)| v.is_finite())
                .map(|(i, v)| (i as u32, v)),
        );
        if self.probs.is_empty() {
            self.probs.push((0, 1.0));
            return 1;
        }
        self.probs.sort_unstable_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });

        let keep = self.probs.len().min(if self.cfg.top_k > 0 {
            self.cfg.top_k
        } else {
            self.probs.len()
        });
        self.finish_sorted_topk_sample(keep)
    }

    fn finish_sorted_topk_sample(&mut self, mut keep: usize) -> usize {
        if keep == 0 {
            self.probs.push((0, 1.0));
            return 1;
        }
        let max = self.probs[0].1;
        let mut sum = 0.0f32;
        for item in &mut self.probs[..keep] {
            item.1 = (item.1 - max).exp();
            sum += item.1;
        }
        if sum <= 0.0 || !sum.is_finite() {
            self.probs[0].1 = 1.0;
            return 1;
        }
        for item in &mut self.probs[..keep] {
            item.1 /= sum;
        }

        let top_p = self.cfg.top_p;
        if top_p > 0.0 && top_p < 1.0 {
            let mut cum = 0.0f32;
            let mut cut = keep;
            for (i, item) in self.probs[..keep].iter().enumerate() {
                cum += item.1;
                if cum >= top_p {
                    cut = i + 1;
                    break;
                }
            }
            keep = cut.max(1);
            let mut s2 = 0.0f32;
            for item in &self.probs[..keep] {
                s2 += item.1;
            }
            if s2 > 0.0 {
                for item in &mut self.probs[..keep] {
                    item.1 /= s2;
                }
            }
        }
        keep
    }

    /// Lấy mẫu trực tiếp từ danh sách ứng viên Top-K đã sắp xếp giảm dần (0 cấp phát heap).
    /// Cho kết quả khớp với `sample_with_mask(..., None)` khi `repeat_penalty <= 1.0` và `top_k <= cands.len()`.
    pub fn sample_top_candidates(&mut self, sorted_cands: &[(u32, f32)]) -> u32 {
        if sorted_cands.is_empty() {
            return 0;
        }
        if self.is_greedy() {
            return sorted_cands[0].0;
        }
        let inv_t = 1.0 / self.cfg.temperature;
        self.probs.clear();
        for &(tok, val) in sorted_cands {
            let scaled = val * inv_t;
            if scaled.is_finite() {
                self.probs.push((tok, scaled));
            }
        }
        if self.probs.is_empty() {
            return sorted_cands[0].0;
        }
        let keep = if self.cfg.top_k > 0 {
            self.probs.len().min(self.cfg.top_k)
        } else {
            self.probs.len()
        };
        let cut = self.finish_sorted_topk_sample(keep);
        let r = self.rng.next_f32();
        let mut cum = 0.0f32;
        for &(tok, p) in &self.probs[..cut] {
            cum += p;
            if r <= cum {
                return tok;
            }
        }
        self.probs[cut - 1].0
    }

    /// Chọn token tiếp theo có áp bitset grammar (`0` cấp phát heap).
    pub fn sample_with_mask(
        &mut self,
        logits: &[f32],
        recent: &[u32],
        allowed_mask: Option<&[u64]>,
    ) -> crate::error::Result<u32> {
        if logits.is_empty() {
            return Ok(0);
        }
        self.prepare_masked_logits(logits, recent, allowed_mask)?;
        if self.is_greedy() {
            return Ok(argmax(&self.buf) as u32);
        }
        let keep = self.build_filtered_probs();
        let r = self.rng.next_f32();
        let mut cum = 0.0f32;
        for &(tok, p) in &self.probs[..keep] {
            cum += p;
            if r <= cum {
                return Ok(tok);
            }
        }
        Ok(self.probs[keep - 1].0)
    }

    /// Tính phân phối xác suất đầy đủ `out_probs` (khớp thứ tự v0/v4 cho Speculative Decoding).
    pub fn distribution(
        &mut self,
        logits: &[f32],
        recent: &[u32],
        allowed_mask: Option<&[u64]>,
        out_probs: &mut [f32],
    ) -> crate::error::Result<()> {
        if out_probs.len() != logits.len() {
            return Err(crate::error::AppError::ShapeMismatch {
                tensor: "sampler.distribution".into(),
                expected: vec![logits.len()],
                got: vec![out_probs.len()],
            });
        }
        out_probs.fill(0.0);
        if logits.is_empty() {
            return Ok(());
        }
        self.prepare_masked_logits(logits, recent, allowed_mask)?;
        if self.is_greedy() {
            let best = argmax(&self.buf);
            out_probs[best] = 1.0;
            return Ok(());
        }
        let keep = self.build_filtered_probs();
        for &(tok, p) in &self.probs[..keep] {
            if let Some(slot) = out_probs.get_mut(tok as usize) {
                *slot = p;
            }
        }
        Ok(())
    }

    /// Chọn 1 token từ phân phối chuẩn hoá `probs`.
    pub fn sample_from_probs(&mut self, probs: &[f32]) -> u32 {
        if probs.is_empty() {
            return 0;
        }
        if self.is_greedy() {
            return argmax(probs) as u32;
        }
        let r = self.rng.next_f32();
        let mut cum = 0.0f32;
        let mut last_nonzero = 0u32;
        for (i, &p) in probs.iter().enumerate() {
            if p > 0.0 {
                last_nonzero = i as u32;
                cum += p;
                if r <= cum {
                    return i as u32;
                }
            }
        }
        last_nonzero
    }

    /// Lấy mẫu phân phối bù `norm(max(0, p - q))` cho bước reject trong Speculative Decoding.
    pub fn sample_residual(&mut self, p: &[f32], q: &[f32]) -> u32 {
        let mut sum = 0.0f32;
        for (&pi, &qi) in p.iter().zip(q.iter()) {
            let d = pi - qi;
            if d > 0.0 {
                sum += d;
            }
        }
        if sum <= 0.0 || !sum.is_finite() {
            return self.sample_from_probs(p);
        }
        let target_r = self.rng.next_f32() * sum;
        let mut cum = 0.0f32;
        let mut last = 0u32;
        for (i, (&pi, &qi)) in p.iter().zip(q.iter()).enumerate() {
            let d = pi - qi;
            if d > 0.0 {
                last = i as u32;
                cum += d;
                if target_r <= cum {
                    return last;
                }
            }
        }
        last
    }

    /// Chọn token tiếp theo. Không cấp phát.
    pub fn sample(&mut self, logits: &[f32], recent: &[u32]) -> u32 {
        self.sample_with_mask(logits, recent, None).unwrap_or(0)
    }
}

fn argmax(v: &[f32]) -> usize {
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

/// ChaCha20 RNG thuần Rust (RFC 8439, 20 vòng, 0 phụ thuộc ngoài, tất định đa nền tảng).
#[derive(Clone)]
struct ChaCha20Rng {
    state: [u32; 16],
    block: [u32; 16],
    idx: usize,
}

impl ChaCha20Rng {
    fn seed_from_u64(seed: u64) -> Self {
        // Mở rộng seed 64-bit bằng splitmix64 thành khoá 256-bit (giống rand_chacha).
        let mut sm = seed;
        let mut next_u32 = || {
            sm = sm.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (z ^ (z >> 31)) as u32
        };

        let mut state = [0u32; 16];
        // Hằng "expand 32-byte k"
        state[0] = 0x6170_7865;
        state[1] = 0x3320_646E;
        state[2] = 0x7962_2D32;
        state[3] = 0x6B20_6574;
        for slot in &mut state[4..12] {
            *slot = next_u32();
        }
        // counter = 0, nonce = 0
        Self {
            state,
            block: [0u32; 16],
            idx: 16,
        }
    }

    fn refill(&mut self) {
        let mut x = self.state;
        for _ in 0..10 {
            // 10 double-rounds = 20 rounds
            quarter_round(&mut x, 0, 4, 8, 12);
            quarter_round(&mut x, 1, 5, 9, 13);
            quarter_round(&mut x, 2, 6, 10, 14);
            quarter_round(&mut x, 3, 7, 11, 15);
            quarter_round(&mut x, 0, 5, 10, 15);
            quarter_round(&mut x, 1, 6, 11, 12);
            quarter_round(&mut x, 2, 7, 8, 13);
            quarter_round(&mut x, 3, 4, 9, 14);
        }
        for ((dst, &xi), &si) in self.block.iter_mut().zip(&x).zip(&self.state) {
            *dst = xi.wrapping_add(si);
        }
        // Tăng counter 64-bit tại state[12..14]
        self.state[12] = self.state[12].wrapping_add(1);
        if self.state[12] == 0 {
            self.state[13] = self.state[13].wrapping_add(1);
        }
        self.idx = 0;
    }

    fn next_u32(&mut self) -> u32 {
        if self.idx >= 16 {
            self.refill();
        }
        let v = self.block[self.idx];
        self.idx += 1;
        v
    }

    fn next_f32(&mut self) -> f32 {
        // 24 bit trên cùng → f32 trong [0, 1)
        (self.next_u32() >> 8) as f32 / ((1u32 << 24) as f32)
    }
}

#[inline]
fn quarter_round(x: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    x[a] = x[a].wrapping_add(x[b]);
    x[d] = (x[d] ^ x[a]).rotate_left(16);
    x[c] = x[c].wrapping_add(x[d]);
    x[b] = (x[b] ^ x[c]).rotate_left(12);
    x[a] = x[a].wrapping_add(x[b]);
    x[d] = (x[d] ^ x[a]).rotate_left(8);
    x[c] = x[c].wrapping_add(x[d]);
    x[b] = (x[b] ^ x[c]).rotate_left(7);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temperature_zero_is_argmax() {
        let mut s = Sampler::new(4, SamplerConfig::greedy());
        let logits = [0.1, 9.0, 3.0, -1.0];
        assert_eq!(s.sample(&logits, &[]), 1);
    }

    #[test]
    fn deterministic_with_same_seed() {
        let cfg = SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 123,
        };
        let mut a = Sampler::new(8, cfg.clone());
        let mut b = Sampler::new(8, cfg);
        let base = [0.1f32, 0.2, 0.3, 0.4, 0.5, 0.2, 0.1, 0.0];
        let mut sa = Vec::new();
        let mut sb = Vec::new();
        for _ in 0..50 {
            sa.push(a.sample(&base, &[]));
            sb.push(b.sample(&base, &[]));
        }
        assert_eq!(sa, sb);
    }

    #[test]
    fn different_seed_changes_sequence() {
        let base = [0.0f32; 8];
        let mk = |seed| {
            let mut s = Sampler::new(
                8,
                SamplerConfig {
                    temperature: 1.0,
                    top_k: 0,
                    top_p: 1.0,
                    repeat_penalty: 1.0,
                    repeat_last_n: 0,
                    seed,
                },
            );
            (0..20).map(|_| s.sample(&base, &[])).collect::<Vec<_>>()
        };
        assert_ne!(mk(1), mk(2));
    }

    #[test]
    fn top_k_limits_choices() {
        let mut s = Sampler::new(
            6,
            SamplerConfig {
                temperature: 1.0,
                top_k: 1,
                top_p: 1.0,
                repeat_penalty: 1.0,
                repeat_last_n: 0,
                seed: 7,
            },
        );
        let logits = [0.0, 0.1, 0.2, 5.0, 0.2, 0.1];
        for _ in 0..20 {
            assert_eq!(s.sample(&logits, &[]), 3);
        }
    }

    #[test]
    fn repeat_penalty_discourages_recent_token() {
        let cfg = SamplerConfig {
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            repeat_penalty: 100.0,
            repeat_last_n: 8,
            seed: 1,
        };
        let mut s = Sampler::new(4, cfg);
        let logits = [5.0, 4.9, 0.0, 0.0];
        let picked = s.sample(&logits, &[0]);
        assert_eq!(picked, 1);
    }

    #[test]
    fn repeat_penalty_applies_once_per_distinct_token() {
        // Với T=1.0, penalty=2.0: token 0 logit=6.0 -> 3.0 dù xuất hiện 5 lần trong recent.
        // Nếu phạt 5 lần (6.0 / 32 = 0.1875) sẽ thua token 1 (logit=2.0).
        let cfg = SamplerConfig {
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            repeat_penalty: 2.0,
            repeat_last_n: 8,
            seed: 1,
        };
        let mut s = Sampler::new(4, cfg);
        let logits = [6.0, 2.0, 0.0, 0.0];
        let picked = s.sample(&logits, &[0, 0, 0, 0, 0]);
        assert_eq!(picked, 0);
    }

    #[test]
    fn temperature_runs_before_repeat_penalty() {
        // Khi T=0.5: token 0 (logit=0.5 -> /0.5 = 1.0 > 0, bị chia penalty 2.0 => 0.5)
        // token 1 (logit=-0.5 -> /0.5 = -1.0 <= 0, nếu có dấu trừ; thử với logit dương vs nhỏ)
        // Kiểm tra sign: với T=1.0 và T=2.0 đảm bảo kết quả nhất quán với thứ tự T rồi penalty.
        let cfg = SamplerConfig {
            temperature: 0.5,
            top_k: 1,
            top_p: 1.0,
            repeat_penalty: 2.0,
            repeat_last_n: 4,
            seed: 1,
        };
        let mut s = Sampler::new(3, cfg);
        // logit[0] = 2.0 -> /0.5 = 4.0 -> /2.0 = 2.0
        // logit[1] = 1.1 -> /0.5 = 2.2
        let picked = s.sample(&[2.0, 1.1, 0.0], &[0]);
        assert_eq!(picked, 1);
    }

    #[test]
    fn greedy_ignores_sampling_controls_per_spec() {
        let cfg = SamplerConfig {
            temperature: 0.0,
            top_k: 1,
            top_p: 0.0,
            repeat_penalty: 100.0,
            repeat_last_n: 8,
            seed: 1,
        };
        let mut s = Sampler::new(4, cfg);
        let logits = [5.0, 4.9, 0.0, 0.0];
        let picked = s.sample(&logits, &[0]);
        assert_eq!(picked, 0);
    }

    #[test]
    fn rng_stays_in_range() {
        let mut rng = ChaCha20Rng::seed_from_u64(0);
        for _ in 0..1000 {
            let v = rng.next_f32();
            assert!((0.0..1.0).contains(&v), "{v}");
        }
    }
}
