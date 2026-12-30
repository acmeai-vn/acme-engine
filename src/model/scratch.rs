//! Bộ đệm trung gian tái dùng cho forward pass (cấp phát một lần trong `Session::new`).

use crate::model::ModelConfig;
use crate::ops::kquants::{BlockQ8_K, QK_K};
use crate::ops::quant::{BlockQ8_0, QK};

/// Toàn bộ buffer trung gian của một phiên chạy để vòng lặp decode không cấp phát.
pub struct Scratch {
    pub x: Vec<f32>,
    pub h: Vec<f32>,
    pub x_q8: Vec<BlockQ8_0>,
    pub x_q8k: Vec<BlockQ8_K>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn: Vec<f32>,
    pub proj: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub act: Vec<f32>,
    pub scores: Vec<f32>,
    pub tmp_head: Vec<f32>,
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
    pub fused_tmp: Vec<f32>,
    pub logits: Vec<f32>,
}

impl Scratch {
    pub fn new(cfg: &ModelConfig, max_ctx: usize) -> Self {
        let d = cfg.d_model;
        let qw = cfg.q_width();
        let kvw = cfg.kv_width();
        let i = cfg.ffn_len;
        let half_rope = cfg.rope_dim / 2;
        let max_in = d.max(qw).max(i);

        Self {
            x: vec![0.0; d],
            h: vec![0.0; d],
            x_q8: vec![BlockQ8_0::default(); max_in.div_ceil(QK)],
            x_q8k: vec![BlockQ8_K::default(); max_in.div_ceil(QK_K)],
            q: vec![0.0; qw],
            k: vec![0.0; kvw],
            v: vec![0.0; kvw],
            attn: vec![0.0; qw],
            proj: vec![0.0; d],
            gate: vec![0.0; i],
            up: vec![0.0; i],
            act: vec![0.0; i],
            scores: vec![0.0; max_ctx],
            tmp_head: vec![0.0; cfg.head_dim],
            rope_cos: vec![0.0; half_rope],
            rope_sin: vec![0.0; half_rope],
            fused_tmp: vec![0.0; (qw + 2 * kvw).max(2 * i)],
            logits: vec![0.0; cfg.vocab],
        }
    }
}

/// Bộ đệm theo batch `cap_b` token cho pha prefill, cấp phát lười 1 lần khi prefill batch dài.
pub struct BatchScratch {
    pub cap_b: usize,
    pub x: Vec<f32>,
    pub h: Vec<f32>,
    pub x_q8: Vec<BlockQ8_0>,
    pub x_q8k: Vec<BlockQ8_K>,
    pub x_panel_i32: Vec<i32>,
    pub x_panel_d: Vec<f32>,
    pub x_panel_bsum: Vec<i32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn: Vec<f32>,
    pub proj: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub act: Vec<f32>,
    pub tmp_head: Vec<f32>,
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
    pub mm_tmp0: Vec<f32>,
    pub mm_tmp1: Vec<f32>,
    pub mm_tmp2: Vec<f32>,
    pub vocab_logits: Vec<f32>,
    pub vocab_tmp: Vec<f32>,
}

impl BatchScratch {
    pub fn new(cfg: &ModelConfig, cap_b: usize) -> Self {
        let cap_b = cap_b.max(1);
        let d = cfg.d_model;
        let qw = cfg.q_width();
        let kvw = cfg.kv_width();
        let i = cfg.ffn_len;
        let half_rope = cfg.rope_dim / 2;
        let max_in = d.max(qw).max(i);
        let pad4 = |n: usize| n.div_ceil(4) * 4;
        let max_out0 = pad4(qw + 2 * kvw).max(pad4(2 * i)).max(pad4(d));
        let max_out1 = pad4(kvw).max(pad4(i));
        let max_out2 = pad4(kvw);
        let n_panels = cap_b.div_ceil(16);
        let max_nb_q8 = max_in.div_ceil(QK);
        let max_nb_q8k = max_in.div_ceil(QK_K);
        let panel_i32_len = n_panels * (max_nb_q8k * 64 * 16).max(max_nb_q8 * 8 * 16);
        let panel_d_len = n_panels * (max_nb_q8k * 16).max(max_nb_q8 * 16);
        let panel_bsum_len = n_panels * (max_nb_q8k * 256).max(max_nb_q8 * 16);

        Self {
            cap_b,
            x: vec![0.0; cap_b * d],
            h: vec![0.0; cap_b * d],
            x_q8: vec![BlockQ8_0::default(); cap_b * max_nb_q8],
            x_q8k: vec![BlockQ8_K::default(); cap_b * max_nb_q8k],
            x_panel_i32: vec![0; panel_i32_len],
            x_panel_d: vec![0.0; panel_d_len],
            x_panel_bsum: vec![0; panel_bsum_len],
            q: vec![0.0; cap_b * qw],
            k: vec![0.0; cap_b * kvw],
            v: vec![0.0; cap_b * kvw],
            attn: vec![0.0; cap_b * qw],
            proj: vec![0.0; cap_b * d],
            gate: vec![0.0; cap_b * i],
            up: vec![0.0; cap_b * i],
            act: vec![0.0; cap_b * i],
            tmp_head: vec![0.0; cfg.head_dim],
            rope_cos: vec![0.0; cap_b * half_rope],
            rope_sin: vec![0.0; cap_b * half_rope],
            mm_tmp0: vec![0.0; max_out0 * cap_b],
            mm_tmp1: vec![0.0; max_out1 * cap_b],
            mm_tmp2: vec![0.0; max_out2 * cap_b],
            vocab_logits: Vec::new(),
            vocab_tmp: Vec::new(),
        }
    }

    /// Đảm bảo đủ buffer cho bước chiếu LM head theo lô `[b, vocab]`.
    pub fn ensure_vocab_buffers(&mut self, b: usize, vocab: usize) {
        let need = b * vocab;
        let need_tmp = b * vocab.div_ceil(4) * 4;
        if self.vocab_logits.len() < need {
            self.vocab_logits.resize(need, 0.0);
        }
        if self.vocab_tmp.len() < need_tmp {
            self.vocab_tmp.resize(need_tmp, 0.0);
        }
    }
}
