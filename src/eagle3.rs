//! EAGLE-3 1-layer sidecar speculative decoding (`arXiv:2503.01840`, **0 `unsafe`**).
//!
//! Tương thích trực tiếp kiến trúc chính thức `LlamaForCausalLMEagle3` (SGLang / SpecForge).
//! Định dạng sidecar nhị phân `MMEG` v1 (56 byte header little-endian):
//! - `magic`: `"MMEG"` (4 B)
//! - `version`: `1` (u32)
//! - `n_layers_target`, `d_model`, `n_heads`, `n_kv_heads`, `head_dim`, `draft_ffn_len`,
//!   `draft_vocab`, `target_vocab`, `tap_l0`, `tap_l1`, `tap_l2`, `dtype` (`1 = F16`) (12 × u32)
//! - Payload (theo thứ tự):
//!   1. `d2t: [u32; draft_vocab]` (mỗi giá trị là token ID trực tiếp `< target_vocab`)
//!   2. `fc_fuse: f16[d_model, 3 * d_model]` (`fc.weight`)
//!   3. `norm_emb: f32[d_model]` (`midlayer.input_layernorm.weight`)
//!   4. `norm_feat: f32[d_model]` (`midlayer.hidden_norm.weight`)
//!   5. `attn_q: f16[q_width, 2 * d_model]` (`midlayer.self_attn.q_proj.weight`)
//!   6. `attn_k: f16[kv_width, 2 * d_model]` (`midlayer.self_attn.k_proj.weight`)
//!   7. `attn_v: f16[kv_width, 2 * d_model]` (`midlayer.self_attn.v_proj.weight`)
//!   8. `attn_out: f16[d_model, q_width]` (`midlayer.self_attn.o_proj.weight`)
//!   9. `ffn_norm: f32[d_model]` (`midlayer.post_attention_layernorm.weight`)
//!   10. `ffn_gate: f16[draft_ffn_len, d_model]` (`midlayer.mlp.gate_proj.weight`)
//!   11. `ffn_up: f16[draft_ffn_len, d_model]` (`midlayer.mlp.up_proj.weight`)
//!   12. `ffn_down: f16[d_model, draft_ffn_len]` (`midlayer.mlp.down_proj.weight`)
//!   13. `out_norm: f32[d_model]` (`norm.weight`)
//!   14. `lm_head: f16[draft_vocab, d_model]` (`lm_head.weight`)

use std::path::Path;

use half::f16;

use crate::error::{AppError, Result};
use crate::gguf::{GgmlType, TensorView};
use crate::grammar::{GrammarMatcher, VocabTrie};
use crate::kv_cache::KvCache;
use crate::model::{Model, ModelConfig, Session};
use crate::ops::{
    add_inplace, apply_rope_cached_with_layout, fill_rope_tables, flash_attention_decode,
    matvec_with, quantize_row_q4_0, quantize_row_q8_0_disk, rmsnorm, swiglu, BlockQ8_0, BlockQ8_K,
    KernelTable, QuantScratch, RopeLayout, Q4_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK, QK_K,
};
use crate::sampler::Sampler;
use crate::speculative::{SpeculativeStats, DEFAULT_DRAFT_TOKENS, MAX_DRAFT_TOKENS};
use crate::thread_pool::{default_threads, ThreadPool};
use crate::tokenizer::bpe::Bpe;

/// Magic bytes của tệp sidecar `.eagle3`.
pub const MMEG_MAGIC: [u8; 4] = *b"MMEG";
/// Phiên bản định dạng `MMEG` hiện hành.
pub const MMEG_VERSION: u32 = 1;
/// Mã kiểu lưu trữ `F16` cho ma trận trọng số trong `.eagle3`.
pub const MMEG_DTYPE_F16: u32 = 1;
/// Kích thước header nhị phân `MMEG` v1 (14 × 4 byte).
pub const MMEG_HEADER_BYTES: usize = 56;

/// Cấu hình chạy EAGLE-3 speculative decoding.
#[derive(Debug, Clone, Copy)]
pub struct Eagle3Config {
    pub k_draft: usize,
    pub adaptive: bool,
}

impl Default for Eagle3Config {
    fn default() -> Self {
        Self {
            k_draft: DEFAULT_DRAFT_TOKENS,
            adaptive: false,
        }
    }
}

impl Eagle3Config {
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

/// Kiểu lượng tử trọng số cho đường chạy GPU EAGLE-3 (`VkEagleDraft`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EagleGpuQuant {
    Q4_0,
    Q8_0,
}

impl EagleGpuQuant {
    /// Đọc biến môi trường `MM_EAGLE3_GPU_QUANT` (`"q4"` / `"q4_0"` -> `Q4_0`, mặc định `Q8_0`).
    pub fn from_env() -> Self {
        match std::env::var("MM_EAGLE3_GPU_QUANT")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("q4") | Some("q4_0") => Self::Q4_0,
            _ => Self::Q8_0,
        }
    }
}

/// Nguồn đặc trưng đầu vào cho 1 bước nháp EAGLE-3 trên GPU.
#[derive(Debug, Clone, Copy)]
pub enum EagleGpuFeatSource<'a> {
    /// Dùng lại `x_buf` từ bước nháp trước (bước `j > 0`).
    PrevHidden,
    /// Dùng `cur_feat_buf` đang giữ trong draft session.
    CurFeat,
    /// Copy 3 lát đặc trưng `slot_idx` trực tiếp từ `eagle_tap_bufs.feat_buf` của target rồi `fc_fuse` trên GPU.
    TapSlot(usize),
    /// Upload `3*d` float từ CPU rồi chạy `fc_fuse` trên GPU.
    CpuFeat3d(&'a [f32]),
}

/// Đầu ra yêu cầu từ 1 bước nháp EAGLE-3 trên GPU.
pub enum EagleGpuStepOut<'a> {
    /// Chỉ cập nhật KV cache và `x_buf`, không chạy `lm_head`.
    None,
    /// Chạy `lm_head` + GPU `argmax_topk(top_k=1)` và đọc về 1 chỉ số trong `draft_vocab`.
    Argmax(&'a mut u32),
    /// Chạy `lm_head` và đọc toàn bộ `draft_vocab` logits về CPU.
    FullLogits(&'a mut [f32]),
}

/// Ma trận trọng số nội bộ của EAGLE-3 (tự đóng gói `Q8_0` khi `in_dim % 32 == 0` để tăng tốc CPU SIMD).
#[derive(Debug, Clone)]
pub struct EagleMatrix {
    raw: Vec<u8>,
    dims: [usize; 2], // [out_dim, in_dim] chuẩn TensorView
    ty: GgmlType,
    name: &'static str,
}

impl EagleMatrix {
    fn from_f16_bytes(
        src: &[u8],
        out_dim: usize,
        in_dim: usize,
        name: &'static str,
    ) -> Result<Self> {
        let want = out_dim
            .checked_mul(in_dim)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| AppError::InvalidInput(format!("{name}: tràn kích thước ma trận")))?;
        if src.len() != want {
            return Err(AppError::InvalidInput(format!(
                "{name}: kích thước ma trận sai ({} B != {want} B)",
                src.len()
            )));
        }
        if in_dim > 0 && in_dim.is_multiple_of(QK) {
            let n_blocks = in_dim / QK;
            let row_bytes = n_blocks * Q8_0_BLOCK_BYTES;
            let mut q8 = vec![0u8; out_dim * row_bytes];
            let mut row_f32 = vec![0.0f32; in_dim];
            for r in 0..out_dim {
                let s_off = r * in_dim * 2;
                for c in 0..in_dim {
                    let b0 = src[s_off + c * 2];
                    let b1 = src[s_off + c * 2 + 1];
                    row_f32[c] = f16::from_le_bytes([b0, b1]).to_f32();
                }
                quantize_row_q8_0_disk(&row_f32, &mut q8[r * row_bytes..(r + 1) * row_bytes])?;
            }
            Ok(Self {
                raw: q8,
                dims: [out_dim, in_dim],
                ty: GgmlType::Q8_0,
                name,
            })
        } else {
            Ok(Self {
                raw: src.to_vec(),
                dims: [out_dim, in_dim],
                ty: GgmlType::F16,
                name,
            })
        }
    }

    pub fn from_f32_slice(
        src: &[f32],
        out_dim: usize,
        in_dim: usize,
        name: &'static str,
    ) -> Result<Self> {
        let mut f16_bytes = Vec::with_capacity(out_dim * in_dim * 2);
        for &v in src {
            f16_bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        Self::from_f16_bytes(&f16_bytes, out_dim, in_dim, name)
    }

    #[inline]
    pub fn as_view(&self) -> TensorView<'_> {
        TensorView::with_name(&self.raw, &self.dims, self.ty, self.name)
    }

    #[inline]
    pub fn dims(&self) -> [usize; 2] {
        self.dims
    }

    #[inline]
    pub fn name(&self) -> &'static str {
        self.name
    }

    /// Xuất dữ liệu lượng tử (`Q4_0`, `Q8_0`, hoặc fallback `F16` khi `in_dim % 32 != 0`) để upload lên Vulkan.
    pub fn to_quant_bytes(&self, quant: EagleGpuQuant) -> Result<(Vec<u8>, GgmlType)> {
        let out_dim = self.dims[0];
        let in_dim = self.dims[1];
        if quant == EagleGpuQuant::Q8_0 && self.ty == GgmlType::Q8_0 {
            return Ok((self.raw.clone(), GgmlType::Q8_0));
        }
        if quant == EagleGpuQuant::Q4_0 && in_dim > 0 && in_dim.is_multiple_of(QK) {
            let n_blocks = in_dim / QK;
            let row_bytes = n_blocks * Q4_0_BLOCK_BYTES;
            let mut dst = vec![0u8; out_dim * row_bytes];
            let mut row_f32 = vec![0.0f32; in_dim];
            let view = self.as_view();
            for r in 0..out_dim {
                view.row_into(r, &mut row_f32)?;
                quantize_row_q4_0(&row_f32, &mut dst[r * row_bytes..(r + 1) * row_bytes])?;
            }
            return Ok((dst, GgmlType::Q4_0));
        }
        Ok((self.to_f16_bytes()?, GgmlType::F16))
    }

    pub fn to_f16_bytes(&self) -> Result<Vec<u8>> {
        let out_dim = self.dims[0];
        let in_dim = self.dims[1];
        let mut out = Vec::with_capacity(out_dim * in_dim * 2);
        let view = self.as_view();
        let mut row = vec![0.0f32; in_dim];
        for r in 0..out_dim {
            view.row_into(r, &mut row)?;
            for &v in &row {
                out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
        }
        Ok(out)
    }
}

/// Bộ trọng số EAGLE-3 1 tầng đã nạp và kiểm chứng khớp `ModelConfig`.
#[derive(Debug, Clone)]
pub struct Eagle3Weights {
    pub n_layers_target: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub draft_ffn_len: usize,
    pub draft_vocab: usize,
    pub target_vocab: usize,
    pub tap_layers: [usize; 3],
    pub d2t: Vec<u32>,
    pub fc_fuse: EagleMatrix,
    pub norm_emb: Vec<f32>,
    pub norm_feat: Vec<f32>,
    pub attn_q: EagleMatrix,
    pub attn_k: EagleMatrix,
    pub attn_v: EagleMatrix,
    pub attn_out: EagleMatrix,
    pub ffn_norm: Vec<f32>,
    pub ffn_gate: EagleMatrix,
    pub ffn_up: EagleMatrix,
    pub ffn_down: EagleMatrix,
    pub out_norm: Vec<f32>,
    pub lm_head: EagleMatrix,
}

impl Eagle3Weights {
    /// Nạp và kiểm tra nghiêm ngặt tệp sidecar `.eagle3` (`MMEG` v1) khớp `ModelConfig`.
    pub fn load(path: &Path, cfg: &ModelConfig) -> Result<Self> {
        let raw = std::fs::read(path).map_err(|source| AppError::Io {
            path: path.display().to_string(),
            source,
        })?;
        Self::from_bytes(&raw, cfg, &path.display().to_string())
    }

    pub fn from_bytes(raw: &[u8], cfg: &ModelConfig, label: &str) -> Result<Self> {
        if raw.len() < MMEG_HEADER_BYTES {
            return Err(AppError::InvalidInput(format!(
                "{label}: tệp quá ngắn ({} B < {MMEG_HEADER_BYTES} B)",
                raw.len()
            )));
        }
        if raw[0..4] != MMEG_MAGIC {
            return Err(AppError::InvalidInput(format!(
                "{label}: magic sai (cần \"MMEG\")"
            )));
        }
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
        };
        let version = read_u32(4);
        let n_layers_target = read_u32(8) as usize;
        let d_model = read_u32(12) as usize;
        let n_heads = read_u32(16) as usize;
        let n_kv_heads = read_u32(20) as usize;
        let head_dim = read_u32(24) as usize;
        let draft_ffn_len = read_u32(28) as usize;
        let draft_vocab = read_u32(32) as usize;
        let target_vocab = read_u32(36) as usize;
        let tap_l0 = read_u32(40) as usize;
        let tap_l1 = read_u32(44) as usize;
        let tap_l2 = read_u32(48) as usize;
        let dtype = read_u32(52);

        if version != MMEG_VERSION {
            return Err(AppError::InvalidInput(format!(
                "{label}: version {version} không hỗ trợ (cần {MMEG_VERSION})"
            )));
        }
        if dtype != MMEG_DTYPE_F16 {
            return Err(AppError::InvalidInput(format!(
                "{label}: dtype {dtype} không hỗ trợ (cần {MMEG_DTYPE_F16} = F16)"
            )));
        }
        if n_layers_target != cfg.n_layers
            || d_model != cfg.d_model
            || n_heads != cfg.n_heads
            || n_kv_heads != cfg.n_kv_heads
            || head_dim != cfg.head_dim
            || target_vocab != cfg.vocab
        {
            return Err(AppError::InvalidInput(format!(
                "{label}: cấu hình không khớp target (sidecar L={n_layers_target} d={d_model} H={n_heads} Hkv={n_kv_heads} D={head_dim} V={target_vocab}, model L={} d={} H={} Hkv={} D={} V={})",
                cfg.n_layers, cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.vocab
            )));
        }
        if draft_ffn_len == 0 || draft_vocab == 0 || draft_vocab > target_vocab {
            return Err(AppError::InvalidInput(format!(
                "{label}: draft_ffn_len={draft_ffn_len}, draft_vocab={draft_vocab} không hợp lệ (V={target_vocab})"
            )));
        }
        for &tl in &[tap_l0, tap_l1, tap_l2] {
            if tl >= cfg.n_layers {
                return Err(AppError::InvalidInput(format!(
                    "{label}: tap_layer {tl} vượt quá số tầng ({})",
                    cfg.n_layers
                )));
            }
        }

        let qw = cfg.q_width();
        let kvw = cfg.kv_width();
        let mut cursor = MMEG_HEADER_BYTES;

        let take = |cur: &mut usize, nbytes: usize, what: &str| -> Result<&[u8]> {
            let end = cur
                .checked_add(nbytes)
                .ok_or_else(|| AppError::InvalidInput(format!("{label}: tràn offset {what}")))?;
            if end > raw.len() {
                return Err(AppError::InvalidInput(format!(
                    "{label}: thiếu dữ liệu cho {what} (cần {end} B, có {} B)",
                    raw.len()
                )));
            }
            let s = &raw[*cur..end];
            *cur = end;
            Ok(s)
        };
        let take_f32 = |cur: &mut usize, len: usize, what: &str| -> Result<Vec<f32>> {
            let bytes = take(cur, len * 4, what)?;
            let mut v = Vec::with_capacity(len);
            for ch in bytes.chunks_exact(4) {
                v.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
            Ok(v)
        };

        let d2t_bytes = take(&mut cursor, draft_vocab * 4, "d2t")?;
        let mut d2t = Vec::with_capacity(draft_vocab);
        for ch in d2t_bytes.chunks_exact(4) {
            let id = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
            if id as usize >= target_vocab {
                return Err(AppError::InvalidInput(format!(
                    "{label}: d2t id {id} vượt target_vocab={target_vocab}"
                )));
            }
            d2t.push(id);
        }

        let fc_fuse = EagleMatrix::from_f16_bytes(
            take(&mut cursor, d_model * 3 * d_model * 2, "fc_fuse")?,
            d_model,
            3 * d_model,
            "eagle3.fc_fuse",
        )?;
        let norm_emb = take_f32(&mut cursor, d_model, "norm_emb")?;
        let norm_feat = take_f32(&mut cursor, d_model, "norm_feat")?;
        let attn_q = EagleMatrix::from_f16_bytes(
            take(&mut cursor, qw * 2 * d_model * 2, "attn_q")?,
            qw,
            2 * d_model,
            "eagle3.attn_q",
        )?;
        let attn_k = EagleMatrix::from_f16_bytes(
            take(&mut cursor, kvw * 2 * d_model * 2, "attn_k")?,
            kvw,
            2 * d_model,
            "eagle3.attn_k",
        )?;
        let attn_v = EagleMatrix::from_f16_bytes(
            take(&mut cursor, kvw * 2 * d_model * 2, "attn_v")?,
            kvw,
            2 * d_model,
            "eagle3.attn_v",
        )?;
        let attn_out = EagleMatrix::from_f16_bytes(
            take(&mut cursor, d_model * qw * 2, "attn_out")?,
            d_model,
            qw,
            "eagle3.attn_out",
        )?;
        let ffn_norm = take_f32(&mut cursor, d_model, "ffn_norm")?;
        let ffn_gate = EagleMatrix::from_f16_bytes(
            take(&mut cursor, draft_ffn_len * d_model * 2, "ffn_gate")?,
            draft_ffn_len,
            d_model,
            "eagle3.ffn_gate",
        )?;
        let ffn_up = EagleMatrix::from_f16_bytes(
            take(&mut cursor, draft_ffn_len * d_model * 2, "ffn_up")?,
            draft_ffn_len,
            d_model,
            "eagle3.ffn_up",
        )?;
        let ffn_down = EagleMatrix::from_f16_bytes(
            take(&mut cursor, d_model * draft_ffn_len * 2, "ffn_down")?,
            d_model,
            draft_ffn_len,
            "eagle3.ffn_down",
        )?;
        let out_norm = take_f32(&mut cursor, d_model, "out_norm")?;
        let lm_head = EagleMatrix::from_f16_bytes(
            take(&mut cursor, draft_vocab * d_model * 2, "lm_head")?,
            draft_vocab,
            d_model,
            "eagle3.lm_head",
        )?;

        if cursor != raw.len() {
            return Err(AppError::InvalidInput(format!(
                "{label}: dư dữ liệu ở cuối tệp ({} B != {cursor} B)",
                raw.len()
            )));
        }

        Ok(Self {
            n_layers_target,
            d_model,
            n_heads,
            n_kv_heads,
            head_dim,
            draft_ffn_len,
            draft_vocab,
            target_vocab,
            tap_layers: [tap_l0, tap_l1, tap_l2],
            d2t,
            fc_fuse,
            norm_emb,
            norm_feat,
            attn_q,
            attn_k,
            attn_v,
            attn_out,
            ffn_norm,
            ffn_gate,
            ffn_up,
            ffn_down,
            out_norm,
            lm_head,
        })
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        out.extend_from_slice(&MMEG_MAGIC);
        for val in [
            MMEG_VERSION,
            self.n_layers_target as u32,
            self.d_model as u32,
            self.n_heads as u32,
            self.n_kv_heads as u32,
            self.head_dim as u32,
            self.draft_ffn_len as u32,
            self.draft_vocab as u32,
            self.target_vocab as u32,
            self.tap_layers[0] as u32,
            self.tap_layers[1] as u32,
            self.tap_layers[2] as u32,
            MMEG_DTYPE_F16,
        ] {
            out.extend_from_slice(&val.to_le_bytes());
        }
        for &id in &self.d2t {
            out.extend_from_slice(&id.to_le_bytes());
        }
        let push_f32 = |buf: &mut Vec<u8>, s: &[f32]| {
            for &x in s {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        };
        out.extend_from_slice(&self.fc_fuse.to_f16_bytes()?);
        push_f32(&mut out, &self.norm_emb);
        push_f32(&mut out, &self.norm_feat);
        out.extend_from_slice(&self.attn_q.to_f16_bytes()?);
        out.extend_from_slice(&self.attn_k.to_f16_bytes()?);
        out.extend_from_slice(&self.attn_v.to_f16_bytes()?);
        out.extend_from_slice(&self.attn_out.to_f16_bytes()?);
        push_f32(&mut out, &self.ffn_norm);
        out.extend_from_slice(&self.ffn_gate.to_f16_bytes()?);
        out.extend_from_slice(&self.ffn_up.to_f16_bytes()?);
        out.extend_from_slice(&self.ffn_down.to_f16_bytes()?);
        push_f32(&mut out, &self.out_norm);
        out.extend_from_slice(&self.lm_head.to_f16_bytes()?);
        Ok(out)
    }

    /// Tạo bộ trọng số tổng hợp tất định phục vụ kiểm thử đơn vị.
    pub fn synthetic_for_test(
        cfg: &ModelConfig,
        draft_vocab: usize,
        draft_ffn_len: usize,
    ) -> Result<Self> {
        let d = cfg.d_model;
        let qw = cfg.q_width();
        let kvw = cfg.kv_width();
        let l_max = cfg.n_layers - 1;
        let tap = [
            1.min(l_max),
            (cfg.n_layers / 2).saturating_sub(1).min(l_max),
            cfg.n_layers.saturating_sub(4).min(l_max),
        ];
        let dv = draft_vocab.min(cfg.vocab);
        let d2t: Vec<u32> = (0..dv as u32).collect();
        let fill = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i * 31 + seed * 17) % 101) as f32 - 50.0) * 0.002)
                .collect()
        };
        Ok(Self {
            n_layers_target: cfg.n_layers,
            d_model: d,
            n_heads: cfg.n_heads,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            draft_ffn_len,
            draft_vocab: dv,
            target_vocab: cfg.vocab,
            tap_layers: tap,
            d2t,
            fc_fuse: EagleMatrix::from_f32_slice(&fill(d * 3 * d, 1), d, 3 * d, "eagle3.fc_fuse")?,
            norm_emb: vec![1.0; d],
            norm_feat: vec![1.0; d],
            attn_q: EagleMatrix::from_f32_slice(&fill(qw * 2 * d, 3), qw, 2 * d, "eagle3.attn_q")?,
            attn_k: EagleMatrix::from_f32_slice(
                &fill(kvw * 2 * d, 4),
                kvw,
                2 * d,
                "eagle3.attn_k",
            )?,
            attn_v: EagleMatrix::from_f32_slice(
                &fill(kvw * 2 * d, 5),
                kvw,
                2 * d,
                "eagle3.attn_v",
            )?,
            attn_out: EagleMatrix::from_f32_slice(&fill(d * qw, 6), d, qw, "eagle3.attn_out")?,
            ffn_norm: vec![1.0; d],
            ffn_gate: EagleMatrix::from_f32_slice(
                &fill(draft_ffn_len * d, 7),
                draft_ffn_len,
                d,
                "eagle3.ffn_gate",
            )?,
            ffn_up: EagleMatrix::from_f32_slice(
                &fill(draft_ffn_len * d, 8),
                draft_ffn_len,
                d,
                "eagle3.ffn_up",
            )?,
            ffn_down: EagleMatrix::from_f32_slice(
                &fill(d * draft_ffn_len, 9),
                d,
                draft_ffn_len,
                "eagle3.ffn_down",
            )?,
            out_norm: vec![1.0; d],
            lm_head: EagleMatrix::from_f32_slice(&fill(dv * d, 10), dv, d, "eagle3.lm_head")?,
        })
    }

    pub fn draft_layer_cfg(&self, target_cfg: &ModelConfig) -> ModelConfig {
        let mut c = target_cfg.clone();
        c.n_layers = 1;
        c.ffn_len = self.draft_ffn_len;
        c.vocab = self.draft_vocab;
        c.has_qk_norm = false;
        c
    }
}

/// Trạng thái thực thi & KV cache 1 tầng cho `Eagle3Head`.
pub struct Eagle3State {
    draft_cfg: ModelConfig,
    kv: KvCache,
    pos: usize,
    emb: Vec<f32>,
    norm_e: Vec<f32>,
    norm_f: Vec<f32>,
    concat_2d: Vec<f32>,
    x: Vec<f32>,
    h: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    attn_proj: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    ffn_act: Vec<f32>,
    ffn_out: Vec<f32>,
    pub logits_draft: Vec<f32>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    q8: Vec<BlockQ8_0>,
    q8k: Vec<BlockQ8_K>,
    kernels: KernelTable,
    pool: ThreadPool,
}

impl Eagle3State {
    pub fn new(
        weights: &Eagle3Weights,
        target_cfg: &ModelConfig,
        max_ctx: usize,
        threads: Option<usize>,
    ) -> Self {
        let draft_cfg = weights.draft_layer_cfg(target_cfg);
        let d = weights.d_model;
        let qw = draft_cfg.q_width();
        let kvw = draft_cfg.kv_width();
        let ff = weights.draft_ffn_len;
        let max_in = (3 * d).max(qw).max(ff);
        let n_q8 = max_in.div_ceil(QK);
        let n_q8k = max_in.div_ceil(QK_K);
        let n_threads = threads.unwrap_or_else(default_threads).max(1);
        Self {
            kv: KvCache::new(&draft_cfg, max_ctx.max(1)),
            pos: 0,
            emb: vec![0.0; d],
            norm_e: vec![0.0; d],
            norm_f: vec![0.0; d],
            concat_2d: vec![0.0; 2 * d],
            x: vec![0.0; d],
            h: vec![0.0; d],
            q: vec![0.0; qw],
            k: vec![0.0; kvw],
            v: vec![0.0; kvw],
            attn_out: vec![0.0; qw],
            attn_proj: vec![0.0; d],
            gate: vec![0.0; ff],
            up: vec![0.0; ff],
            ffn_act: vec![0.0; ff],
            ffn_out: vec![0.0; d],
            logits_draft: vec![0.0; weights.draft_vocab],
            rope_cos: vec![0.0; draft_cfg.rope_dim / 2],
            rope_sin: vec![0.0; draft_cfg.rope_dim / 2],
            q8: vec![BlockQ8_0::default(); n_q8],
            q8k: vec![BlockQ8_K::default(); n_q8k],
            draft_cfg,
            kernels: KernelTable::auto_detect(),
            pool: ThreadPool::new(n_threads),
        }
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn hidden_state(&self) -> &[f32] {
        &self.x
    }

    pub fn reset(&mut self) {
        self.kv.reset();
        self.pos = 0;
    }

    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        if new_len > self.pos {
            return Err(AppError::KvPosMismatch {
                expected: self.pos,
                got: new_len,
            });
        }
        self.kv.truncate(new_len)?;
        self.pos = new_len;
        Ok(())
    }

    pub fn fuse_features(
        &mut self,
        w: &Eagle3Weights,
        feat_3d: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        let mut qs = QuantScratch {
            q8: &mut self.q8,
            q8k: &mut self.q8k,
        };
        matvec_with(
            &w.fc_fuse.as_view(),
            feat_3d,
            &mut qs,
            out,
            &self.kernels,
            &self.pool,
        )
    }

    pub fn step(
        &mut self,
        w: &Eagle3Weights,
        target_model: &Model<'_>,
        prev_feat: &[f32],
        tok: u32,
        rope_layout: RopeLayout,
        compute_logits: bool,
    ) -> Result<()> {
        if self.pos >= self.kv.capacity() {
            return Err(AppError::ContextOverflow {
                pos: self.pos + 1,
                ctx: self.kv.capacity(),
            });
        }
        let d = w.d_model;
        let eps = self.draft_cfg.rms_eps;
        target_model
            .w
            .token_embd
            .row_into(tok as usize, &mut self.emb)?;
        // `LlamaForCausalLMEagle3`: giữ `prev_feat` làm residual cho attention;
        // nối `[input_layernorm(emb) || hidden_norm(prev_feat)]` (2*d) đưa thẳng vào Q/K/V.
        self.x.copy_from_slice(prev_feat);
        rmsnorm(&self.emb, &w.norm_emb, eps, &mut self.norm_e);
        rmsnorm(prev_feat, &w.norm_feat, eps, &mut self.norm_f);
        self.concat_2d[..d].copy_from_slice(&self.norm_e);
        self.concat_2d[d..].copy_from_slice(&self.norm_f);

        // Attention GQA + RoPE
        {
            let mut qs = QuantScratch {
                q8: &mut self.q8,
                q8k: &mut self.q8k,
            };
            matvec_with(
                &w.attn_q.as_view(),
                &self.concat_2d,
                &mut qs,
                &mut self.q,
                &self.kernels,
                &self.pool,
            )?;
            matvec_with(
                &w.attn_k.as_view(),
                &self.concat_2d,
                &mut qs,
                &mut self.k,
                &self.kernels,
                &self.pool,
            )?;
            matvec_with(
                &w.attn_v.as_view(),
                &self.concat_2d,
                &mut qs,
                &mut self.v,
                &self.kernels,
                &self.pool,
            )?;
        }
        fill_rope_tables(
            self.pos,
            self.draft_cfg.rope_dim,
            self.draft_cfg.rope_theta,
            &mut self.rope_cos,
            &mut self.rope_sin,
        );
        apply_rope_cached_with_layout(
            &mut self.q,
            self.draft_cfg.head_dim,
            &self.rope_cos,
            &self.rope_sin,
            rope_layout,
        );
        apply_rope_cached_with_layout(
            &mut self.k,
            self.draft_cfg.head_dim,
            &self.rope_cos,
            &self.rope_sin,
            rope_layout,
        );
        self.kv.append(0, self.pos, &self.k, &self.v)?;
        flash_attention_decode(
            &self.draft_cfg,
            &self.kv,
            0,
            self.pos + 1,
            &self.q,
            &mut self.attn_out,
            &self.kernels,
        )?;
        {
            let mut qs = QuantScratch {
                q8: &mut self.q8,
                q8k: &mut self.q8k,
            };
            matvec_with(
                &w.attn_out.as_view(),
                &self.attn_out,
                &mut qs,
                &mut self.attn_proj,
                &self.kernels,
                &self.pool,
            )?;
        }
        add_inplace(&mut self.x, &self.attn_proj);

        // Pre-RMSNorm + SwiGLU FFN
        rmsnorm(&self.x, &w.ffn_norm, eps, &mut self.h);
        {
            let mut qs = QuantScratch {
                q8: &mut self.q8,
                q8k: &mut self.q8k,
            };
            matvec_with(
                &w.ffn_gate.as_view(),
                &self.h,
                &mut qs,
                &mut self.gate,
                &self.kernels,
                &self.pool,
            )?;
            matvec_with(
                &w.ffn_up.as_view(),
                &self.h,
                &mut qs,
                &mut self.up,
                &self.kernels,
                &self.pool,
            )?;
        }
        swiglu(&self.gate, &self.up, &mut self.ffn_act);
        {
            let mut qs = QuantScratch {
                q8: &mut self.q8,
                q8k: &mut self.q8k,
            };
            matvec_with(
                &w.ffn_down.as_view(),
                &self.ffn_act,
                &mut qs,
                &mut self.ffn_out,
                &self.kernels,
                &self.pool,
            )?;
        }
        add_inplace(&mut self.x, &self.ffn_out);

        if compute_logits {
            rmsnorm(&self.x, &w.out_norm, eps, &mut self.h);
            let mut qs = QuantScratch {
                q8: &mut self.q8,
                q8k: &mut self.q8k,
            };
            matvec_with(
                &w.lm_head.as_view(),
                &self.h,
                &mut qs,
                &mut self.logits_draft,
                &self.kernels,
                &self.pool,
            )?;
        }
        self.pos += 1;
        Ok(())
    }
}

/// Bộ điều phối EAGLE-3 Speculative Decoding (`0 unsafe`).
enum Eagle3SessionMode {
    Gpu {
        cur_feat_3d: Vec<f32>,
        pending_tap: Option<usize>,
        draft_logits_buf: Vec<f32>,
        fast_gpu_argmax: bool,
    },
    Cpu {
        draft: Box<Eagle3State>,
        fused_feat: Vec<f32>,
        cur_draft_feat: Vec<f32>,
        cur_feat: Vec<f32>,
        rope_layout: RopeLayout,
    },
}

/// Trạng thái từng slot khi chạy `Eagle3Runner` theo từng vòng không chặn.
pub struct Eagle3SessionState {
    mode: Eagle3SessionMode,
    cur_tok: u32,
    recent: Vec<u32>,
    pub generated_count: usize,
    pub done: bool,
    bypass_remaining: usize,
    low_accept_streak: usize,
    bypass_window: usize,
}

pub struct Eagle3Runner {
    pub cfg: Eagle3Config,
    pub stats: SpeculativeStats,
    pub bypass_tokens: usize,
    stop_ids: Vec<u32>,
    draft_probs: Vec<Vec<f32>>,
    target_prob: Vec<f32>,
    full_q: Vec<f32>,
}

impl Eagle3Runner {
    pub fn new(
        cfg: Eagle3Config,
        stop_ids: Vec<u32>,
        target_vocab: usize,
        draft_vocab: usize,
    ) -> Result<Self> {
        let cfg = cfg.validated()?;
        let draft_probs = (0..MAX_DRAFT_TOKENS)
            .map(|_| vec![0.0; draft_vocab])
            .collect();
        Ok(Self {
            stats: SpeculativeStats::new(cfg.k_draft),
            bypass_tokens: 0,
            cfg,
            stop_ids,
            draft_probs,
            target_prob: vec![0.0; target_vocab],
            full_q: vec![0.0; target_vocab],
        })
    }

    /// Khởi tạo phiên EAGLE-3 cho 1 prompt trên `target` đã reset, sinh ngay token đầu tiên vào `out_tokens`.
    #[allow(clippy::too_many_arguments)]
    pub fn start_session(
        &mut self,
        target: &mut Session<'_, '_>,
        weights: &Eagle3Weights,
        bpe: &Bpe,
        prompt: &[u32],
        max_new_tokens: usize,
        sampler_target: &mut Sampler,
        mut grammar: Option<(&mut GrammarMatcher, &VocabTrie)>,
        out_tokens: &mut Vec<u32>,
    ) -> Result<Eagle3SessionState> {
        out_tokens.clear();
        if prompt.is_empty() {
            return Err(AppError::InvalidInput(
                "eagle3 generate cần ít nhất 1 prompt token".into(),
            ));
        }

        let max_ctx = target.pos() + prompt.len() + max_new_tokens + 16;
        let is_gpu = target.supports_gpu_eagle_draft();
        let mode = if is_gpu {
            let quant = EagleGpuQuant::from_env();
            target.init_gpu_eagle_draft(weights, max_ctx, quant)?;
            Eagle3SessionMode::Gpu {
                cur_feat_3d: Vec::new(),
                pending_tap: None,
                draft_logits_buf: vec![0.0f32; weights.draft_vocab],
                fast_gpu_argmax: target.supports_gpu_batch_argmax(),
            }
        } else {
            let d = weights.d_model;
            let rope_layout = target.rope_layout();
            let draft = Box::new(Eagle3State::new(
                weights,
                &target.model().cfg,
                max_ctx,
                Some(target.threads()),
            ));
            Eagle3SessionMode::Cpu {
                draft,
                fused_feat: vec![0.0f32; d],
                cur_draft_feat: vec![0.0f32; d],
                cur_feat: vec![0.0f32; d],
                rope_layout,
            }
        };

        let (logits0, feats0) = target.prefill_with_features(prompt, weights.tap_layers)?;
        let mut recent = prompt.to_vec();
        let mut state = Eagle3SessionState {
            mode,
            cur_tok: 0,
            recent: Vec::new(),
            generated_count: 0,
            done: max_new_tokens == 0,
            bypass_remaining: 0,
            low_accept_streak: 0,
            bypass_window: 32,
        };

        match &mut state.mode {
            Eagle3SessionMode::Gpu { cur_feat_3d, .. } => {
                for i in 0..prompt.len().saturating_sub(1) {
                    target.gpu_eagle_draft_step(
                        EagleGpuFeatSource::CpuFeat3d(&feats0[i]),
                        prompt[i + 1],
                        EagleGpuStepOut::None,
                    )?;
                }
                *cur_feat_3d = feats0[prompt.len() - 1].clone();
            }
            Eagle3SessionMode::Cpu {
                draft,
                fused_feat,
                cur_feat,
                rope_layout,
                ..
            } => {
                let target_model = target.model();
                for i in 0..prompt.len().saturating_sub(1) {
                    draft.fuse_features(weights, &feats0[i], fused_feat)?;
                    draft.step(
                        weights,
                        target_model,
                        fused_feat,
                        prompt[i + 1],
                        *rope_layout,
                        false,
                    )?;
                }
                draft.fuse_features(weights, &feats0[prompt.len() - 1], cur_feat)?;
            }
        }

        if max_new_tokens > 0 {
            let mask0 = match grammar.as_mut() {
                Some((g, trie)) => g.compute_mask(trie)?,
                None => None,
            };
            sampler_target.distribution(&logits0, &recent, mask0, &mut self.target_prob)?;
            let first_tok = sampler_target.sample_from_probs(&self.target_prob);
            out_tokens.push(first_tok);
            recent.push(first_tok);
            if let Some((g, _)) = grammar.as_mut() {
                g.advance_token(bpe, first_tok)?;
            }
            state.cur_tok = first_tok;
            state.generated_count = 1;
            state.done =
                self.stop_ids.contains(&first_tok) || state.generated_count >= max_new_tokens;
        }
        state.recent = recent;
        Ok(state)
    }

    /// Thực thi đúng 1 vòng bypass hoặc draft-verify EAGLE-3, ghi token mới vào `out_tokens`.
    /// Trả về `Ok(true)` khi đã gặp stop token hoặc đạt `max_new_tokens`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_round(
        &mut self,
        state: &mut Eagle3SessionState,
        target: &mut Session<'_, '_>,
        weights: &Eagle3Weights,
        bpe: &Bpe,
        max_new_tokens: usize,
        sampler_draft: &mut Sampler,
        sampler_target: &mut Sampler,
        grammar: Option<(&mut GrammarMatcher, &VocabTrie)>,
        out_tokens: &mut Vec<u32>,
    ) -> Result<bool> {
        out_tokens.clear();
        if state.done || state.generated_count >= max_new_tokens {
            state.done = true;
            return Ok(true);
        }
        match &state.mode {
            Eagle3SessionMode::Gpu { .. } => self.step_round_gpu(
                state,
                target,
                weights,
                bpe,
                max_new_tokens,
                sampler_draft,
                sampler_target,
                grammar,
                out_tokens,
            ),
            Eagle3SessionMode::Cpu { .. } => self.step_round_cpu(
                state,
                target,
                weights,
                bpe,
                max_new_tokens,
                sampler_draft,
                sampler_target,
                grammar,
                out_tokens,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &mut self,
        target: &mut Session<'_, '_>,
        weights: &Eagle3Weights,
        bpe: &Bpe,
        prompt: &[u32],
        max_new_tokens: usize,
        sampler_draft: &mut Sampler,
        sampler_target: &mut Sampler,
        mut grammar: Option<(&mut GrammarMatcher, &VocabTrie)>,
    ) -> Result<Vec<u32>> {
        if prompt.is_empty() {
            return Err(AppError::InvalidInput(
                "eagle3 generate cần ít nhất 1 prompt token".into(),
            ));
        }
        if max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut round_out = Vec::with_capacity(MAX_DRAFT_TOKENS + 1);
        let g_start = grammar.as_mut().map(|(g, trie)| (&mut **g, *trie));
        let mut state = self.start_session(
            target,
            weights,
            bpe,
            prompt,
            max_new_tokens,
            sampler_target,
            g_start,
            &mut round_out,
        )?;
        generated.extend_from_slice(&round_out);
        while !state.done {
            let g_opt = grammar.as_mut().map(|(g, trie)| (&mut **g, *trie));
            self.step_round(
                &mut state,
                target,
                weights,
                bpe,
                max_new_tokens,
                sampler_draft,
                sampler_target,
                g_opt,
                &mut round_out,
            )?;
            generated.extend_from_slice(&round_out);
        }
        Ok(generated)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_round_gpu(
        &mut self,
        state: &mut Eagle3SessionState,
        target: &mut Session<'_, '_>,
        weights: &Eagle3Weights,
        bpe: &Bpe,
        max_new_tokens: usize,
        sampler_draft: &mut Sampler,
        sampler_target: &mut Sampler,
        mut grammar: Option<(&mut GrammarMatcher, &VocabTrie)>,
        out_tokens: &mut Vec<u32>,
    ) -> Result<bool> {
        let Eagle3SessionMode::Gpu {
            cur_feat_3d,
            pending_tap,
            draft_logits_buf,
            fast_gpu_argmax,
        } = &mut state.mode
        else {
            unreachable!()
        };
        let fast_gpu_argmax = *fast_gpu_argmax;
        let rem = max_new_tokens - state.generated_count;

        if state.bypass_remaining > 0 {
            let fast_bypass = grammar.is_none()
                && sampler_target.is_greedy()
                && sampler_target.config().repeat_penalty == 1.0;
            if state.bypass_remaining > 1 && rem > 1 {
                let next = if fast_bypass {
                    target.step_sample(state.cur_tok, sampler_target, &state.recent, None, false)?
                } else {
                    let logits = target.step(state.cur_tok)?.to_vec();
                    let mask_opt = match grammar.as_mut() {
                        Some((g, trie)) => g.compute_mask(trie)?,
                        None => None,
                    };
                    sampler_target.distribution(
                        &logits,
                        &state.recent,
                        mask_opt,
                        &mut self.target_prob,
                    )?;
                    sampler_target.sample_from_probs(&self.target_prob)
                };
                out_tokens.push(next);
                state.recent.push(next);
                state.generated_count += 1;
                if let Some((g, _)) = grammar.as_mut() {
                    g.advance_token(bpe, next)?;
                }
                self.bypass_tokens += 1;
                state.bypass_remaining -= 1;
                state.cur_tok = next;
                state.done =
                    self.stop_ids.contains(&next) || state.generated_count >= max_new_tokens;
                return Ok(state.done);
            }
            let next = if fast_bypass && fast_gpu_argmax {
                let (args, _) = target.forward_all_batched_argmax_with_features(
                    &[state.cur_tok],
                    weights.tap_layers,
                    false,
                )?;
                *pending_tap = Some(0);
                args[0]
            } else {
                let (t_logits, t_feats) = target
                    .forward_all_batched_with_features(&[state.cur_tok], weights.tap_layers)?;
                let mask_opt = match grammar.as_mut() {
                    Some((g, trie)) => g.compute_mask(trie)?,
                    None => None,
                };
                sampler_target.distribution(
                    &t_logits[0],
                    &state.recent,
                    mask_opt,
                    &mut self.target_prob,
                )?;
                cur_feat_3d.copy_from_slice(&t_feats[0]);
                *pending_tap = None;
                sampler_target.sample_from_probs(&self.target_prob)
            };
            target.gpu_eagle_draft_reset();
            out_tokens.push(next);
            state.recent.push(next);
            state.generated_count += 1;
            if let Some((g, _)) = grammar.as_mut() {
                g.advance_token(bpe, next)?;
            }
            self.bypass_tokens += 1;
            state.bypass_remaining = 0;
            state.cur_tok = next;
            state.done = self.stop_ids.contains(&next) || state.generated_count >= max_new_tokens;
            return Ok(state.done);
        }

        let k_cur = self.stats.current_k.min(rem);
        let target_base = target.pos();
        let draft_base = target.gpu_eagle_draft_pos();
        let g_snap = grammar.as_ref().map(|(g, _)| g.snapshot());
        let draft_greedy_no_grammar = grammar.is_none() && sampler_draft.is_greedy();

        let mut draft_toks = Vec::with_capacity(k_cur);
        let mut cur_draft_tok = state.cur_tok;
        for j in 0..k_cur {
            let feat_src = if j == 0 {
                match *pending_tap {
                    Some(slot) => EagleGpuFeatSource::TapSlot(slot),
                    None => EagleGpuFeatSource::CpuFeat3d(cur_feat_3d),
                }
            } else {
                EagleGpuFeatSource::PrevHidden
            };
            let d_idx = if draft_greedy_no_grammar {
                let mut idx = 0u32;
                target.gpu_eagle_draft_step(
                    feat_src,
                    cur_draft_tok,
                    EagleGpuStepOut::Argmax(&mut idx),
                )?;
                idx as usize
            } else {
                target.gpu_eagle_draft_step(
                    feat_src,
                    cur_draft_tok,
                    EagleGpuStepOut::FullLogits(draft_logits_buf),
                )?;
                let mask_opt = match grammar.as_mut() {
                    Some((g, trie)) => g.compute_mask(trie)?,
                    None => None,
                };
                if !compute_draft_probs(
                    draft_logits_buf,
                    &weights.d2t,
                    mask_opt,
                    sampler_draft,
                    &mut self.draft_probs[j],
                ) {
                    break;
                }
                sampler_draft.sample_from_probs(&self.draft_probs[j]) as usize
            };
            let tok = weights.d2t[d_idx.min(weights.d2t.len() - 1)];
            draft_toks.push(tok);
            if let Some((g, _)) = grammar.as_mut() {
                g.advance_token(bpe, tok)?;
            }
            cur_draft_tok = tok;
            if self.stop_ids.contains(&tok) {
                break;
            }
        }

        if let (Some((g, _)), Some(ref snap)) = (grammar.as_mut(), &g_snap) {
            g.restore(snap);
        }

        let drafted_count = draft_toks.len();
        if drafted_count == 0 {
            target.gpu_eagle_draft_truncate(draft_base)?;
            let (t_logits, t_feats) =
                target.forward_all_batched_with_features(&[state.cur_tok], weights.tap_layers)?;
            let mask_opt = match grammar.as_mut() {
                Some((g, trie)) => g.compute_mask(trie)?,
                None => None,
            };
            sampler_target.distribution(
                &t_logits[0],
                &state.recent,
                mask_opt,
                &mut self.target_prob,
            )?;
            let next = sampler_target.sample_from_probs(&self.target_prob);
            out_tokens.push(next);
            state.recent.push(next);
            state.generated_count += 1;
            if let Some((g, _)) = grammar.as_mut() {
                g.advance_token(bpe, next)?;
            }
            let feat_src = match *pending_tap {
                Some(slot) => EagleGpuFeatSource::TapSlot(slot),
                None => EagleGpuFeatSource::CpuFeat3d(cur_feat_3d),
            };
            target.gpu_eagle_draft_step(feat_src, state.cur_tok, EagleGpuStepOut::None)?;
            cur_feat_3d.copy_from_slice(&t_feats[0]);
            *pending_tap = None;
            state.cur_tok = next;
            state.done = self.stop_ids.contains(&next) || state.generated_count >= max_new_tokens;
            return Ok(state.done);
        }

        self.stats.drafted += drafted_count;
        self.stats.steps += 1;

        let mut verify_in = Vec::with_capacity(drafted_count + 1);
        verify_in.push(state.cur_tok);
        verify_in.extend_from_slice(&draft_toks);

        let use_verify_argmax = fast_gpu_argmax
            && grammar.is_none()
            && sampler_target.is_greedy()
            && sampler_target.config().repeat_penalty == 1.0;

        let mut round_accepted = 0usize;
        let mut rejected_tok: Option<u32> = None;
        let mut hit_stop = false;

        if use_verify_argmax {
            let (target_argmax, _) = target.forward_all_batched_argmax_with_features(
                &verify_in,
                weights.tap_layers,
                false,
            )?;
            for (i, &t) in draft_toks.iter().enumerate() {
                let want = target_argmax[i];
                if t == want {
                    round_accepted += 1;
                    out_tokens.push(t);
                    state.recent.push(t);
                    state.generated_count += 1;
                    if self.stop_ids.contains(&t) || state.generated_count >= max_new_tokens {
                        hit_stop = self.stop_ids.contains(&t);
                        break;
                    }
                } else {
                    rejected_tok = Some(want);
                    break;
                }
            }

            self.stats.accepted += round_accepted;
            update_eagle_adaptive_k(
                self.cfg.adaptive,
                self.cfg.k_draft,
                &mut self.stats,
                &mut state.bypass_remaining,
                &mut state.low_accept_streak,
                &mut state.bypass_window,
                round_accepted,
                drafted_count,
            );

            if hit_stop || state.generated_count >= max_new_tokens {
                let keep_target = target_base + 1 + round_accepted;
                if target.pos() > keep_target {
                    target.truncate(keep_target)?;
                }
                state.done = true;
                return Ok(true);
            }

            if let Some(corrected) = rejected_tok {
                let keep_target = target_base + 1 + round_accepted;
                let keep_draft = draft_base + 1 + round_accepted;
                if target.pos() > keep_target {
                    target.truncate(keep_target)?;
                }
                if target.gpu_eagle_draft_pos() > keep_draft {
                    target.gpu_eagle_draft_truncate(keep_draft)?;
                }
                out_tokens.push(corrected);
                state.recent.push(corrected);
                state.generated_count += 1;
                if self.stop_ids.contains(&corrected) || state.generated_count >= max_new_tokens {
                    state.done = true;
                    return Ok(true);
                }
                *pending_tap = Some(round_accepted);
                state.cur_tok = corrected;
            } else {
                let m = drafted_count;
                target.gpu_eagle_draft_step(
                    EagleGpuFeatSource::TapSlot(m - 1),
                    draft_toks[m - 1],
                    EagleGpuStepOut::None,
                )?;
                if let Some(&bonus) = target_argmax.get(m) {
                    out_tokens.push(bonus);
                    state.recent.push(bonus);
                    state.generated_count += 1;
                    if self.stop_ids.contains(&bonus) || state.generated_count >= max_new_tokens {
                        state.done = true;
                        return Ok(true);
                    }
                    *pending_tap = Some(m);
                    state.cur_tok = bonus;
                }
            }
        } else {
            let (target_logits, target_feats) =
                target.forward_all_batched_with_features(&verify_in, weights.tap_layers)?;
            for (i, row_logits) in target_logits.iter().enumerate().take(drafted_count) {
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
                    t as usize == argmax_slice(&self.target_prob)
                } else {
                    for (idx, &tid) in weights.d2t.iter().enumerate() {
                        self.full_q[tid as usize] = self.draft_probs[i][idx];
                    }
                    let p_t = self.target_prob[t as usize];
                    let q_t = self.full_q[t as usize].max(1e-12);
                    let ratio = (p_t / q_t).min(1.0);
                    let acc = sampler_target.next_f32() < ratio;
                    if acc {
                        for &tid in &weights.d2t {
                            self.full_q[tid as usize] = 0.0;
                        }
                    }
                    acc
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
                        let c = sampler_target.sample_residual(&self.target_prob, &self.full_q);
                        for &tid in &weights.d2t {
                            self.full_q[tid as usize] = 0.0;
                        }
                        c
                    };
                    rejected_tok = Some(corrected);
                    break;
                }
            }

            self.stats.accepted += round_accepted;
            update_eagle_adaptive_k(
                self.cfg.adaptive,
                self.cfg.k_draft,
                &mut self.stats,
                &mut state.bypass_remaining,
                &mut state.low_accept_streak,
                &mut state.bypass_window,
                round_accepted,
                drafted_count,
            );

            if hit_stop || state.generated_count >= max_new_tokens {
                let keep_target = target_base + 1 + round_accepted;
                if target.pos() > keep_target {
                    target.truncate(keep_target)?;
                }
                state.done = true;
                return Ok(true);
            }

            if let Some(corrected) = rejected_tok {
                let keep_target = target_base + 1 + round_accepted;
                let keep_draft = draft_base + 1 + round_accepted;
                if target.pos() > keep_target {
                    target.truncate(keep_target)?;
                }
                if target.gpu_eagle_draft_pos() > keep_draft {
                    target.gpu_eagle_draft_truncate(keep_draft)?;
                }
                out_tokens.push(corrected);
                state.recent.push(corrected);
                state.generated_count += 1;
                if let Some((g, _)) = grammar.as_mut() {
                    g.advance_token(bpe, corrected)?;
                }
                if self.stop_ids.contains(&corrected) || state.generated_count >= max_new_tokens {
                    state.done = true;
                    return Ok(true);
                }
                cur_feat_3d.copy_from_slice(&target_feats[round_accepted]);
                *pending_tap = Some(round_accepted);
                state.cur_tok = corrected;
            } else {
                let m = drafted_count;
                target.gpu_eagle_draft_step(
                    EagleGpuFeatSource::TapSlot(m - 1),
                    draft_toks[m - 1],
                    EagleGpuStepOut::None,
                )?;
                if let Some(bonus_logits) = target_logits.get(m) {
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
                        state.done = true;
                        return Ok(true);
                    }
                    cur_feat_3d.copy_from_slice(&target_feats[m]);
                    *pending_tap = Some(m);
                    state.cur_tok = bonus;
                }
            }
        }

        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_round_cpu(
        &mut self,
        state: &mut Eagle3SessionState,
        target: &mut Session<'_, '_>,
        weights: &Eagle3Weights,
        bpe: &Bpe,
        max_new_tokens: usize,
        sampler_draft: &mut Sampler,
        sampler_target: &mut Sampler,
        mut grammar: Option<(&mut GrammarMatcher, &VocabTrie)>,
        out_tokens: &mut Vec<u32>,
    ) -> Result<bool> {
        let Eagle3SessionMode::Cpu {
            draft,
            fused_feat,
            cur_draft_feat,
            cur_feat,
            rope_layout,
        } = &mut state.mode
        else {
            unreachable!()
        };
        let rope_layout = *rope_layout;
        let rem = max_new_tokens - state.generated_count;

        if state.bypass_remaining > 0 {
            let fast_bypass = grammar.is_none()
                && sampler_target.is_greedy()
                && sampler_target.config().repeat_penalty == 1.0;
            if state.bypass_remaining > 1 && rem > 1 {
                let next = if fast_bypass {
                    target.step_sample(state.cur_tok, sampler_target, &state.recent, None, false)?
                } else {
                    let logits = target.step(state.cur_tok)?.to_vec();
                    let mask_opt = match grammar.as_mut() {
                        Some((g, trie)) => g.compute_mask(trie)?,
                        None => None,
                    };
                    sampler_target.distribution(
                        &logits,
                        &state.recent,
                        mask_opt,
                        &mut self.target_prob,
                    )?;
                    sampler_target.sample_from_probs(&self.target_prob)
                };
                out_tokens.push(next);
                state.recent.push(next);
                state.generated_count += 1;
                if let Some((g, _)) = grammar.as_mut() {
                    g.advance_token(bpe, next)?;
                }
                self.bypass_tokens += 1;
                state.bypass_remaining -= 1;
                state.cur_tok = next;
                state.done =
                    self.stop_ids.contains(&next) || state.generated_count >= max_new_tokens;
                return Ok(state.done);
            }
            let (t_logits, t_feats) =
                target.forward_all_batched_with_features(&[state.cur_tok], weights.tap_layers)?;
            let mask_opt = match grammar.as_mut() {
                Some((g, trie)) => g.compute_mask(trie)?,
                None => None,
            };
            sampler_target.distribution(
                &t_logits[0],
                &state.recent,
                mask_opt,
                &mut self.target_prob,
            )?;
            let next = sampler_target.sample_from_probs(&self.target_prob);
            draft.reset();
            draft.fuse_features(weights, &t_feats[0], cur_feat)?;
            out_tokens.push(next);
            state.recent.push(next);
            state.generated_count += 1;
            if let Some((g, _)) = grammar.as_mut() {
                g.advance_token(bpe, next)?;
            }
            self.bypass_tokens += 1;
            state.bypass_remaining = 0;
            state.cur_tok = next;
            state.done = self.stop_ids.contains(&next) || state.generated_count >= max_new_tokens;
            return Ok(state.done);
        }

        let k_cur = self.stats.current_k.min(rem);
        let target_base = target.pos();
        let draft_base = draft.pos();
        let g_snap = grammar.as_ref().map(|(g, _)| g.snapshot());

        let mut draft_toks = Vec::with_capacity(k_cur);
        cur_draft_feat.copy_from_slice(cur_feat);
        let mut cur_draft_tok = state.cur_tok;

        for j in 0..k_cur {
            let t_model = target.model();
            draft.step(
                weights,
                t_model,
                cur_draft_feat,
                cur_draft_tok,
                rope_layout,
                true,
            )?;
            let mask_opt = match grammar.as_mut() {
                Some((g, trie)) => g.compute_mask(trie)?,
                None => None,
            };
            if !compute_draft_probs(
                &draft.logits_draft,
                &weights.d2t,
                mask_opt,
                sampler_draft,
                &mut self.draft_probs[j],
            ) {
                break;
            }
            let d_idx = sampler_draft.sample_from_probs(&self.draft_probs[j]) as usize;
            let tok = weights.d2t[d_idx];
            draft_toks.push(tok);
            if let Some((g, _)) = grammar.as_mut() {
                g.advance_token(bpe, tok)?;
            }
            cur_draft_feat.copy_from_slice(draft.hidden_state());
            cur_draft_tok = tok;
            if self.stop_ids.contains(&tok) {
                break;
            }
        }

        if let (Some((g, _)), Some(ref snap)) = (grammar.as_mut(), &g_snap) {
            g.restore(snap);
        }

        let drafted_count = draft_toks.len();
        if drafted_count == 0 {
            draft.truncate(draft_base)?;
            let (t_logits, t_feats) =
                target.forward_all_batched_with_features(&[state.cur_tok], weights.tap_layers)?;
            let mask_opt = match grammar.as_mut() {
                Some((g, trie)) => g.compute_mask(trie)?,
                None => None,
            };
            sampler_target.distribution(
                &t_logits[0],
                &state.recent,
                mask_opt,
                &mut self.target_prob,
            )?;
            let next = sampler_target.sample_from_probs(&self.target_prob);
            out_tokens.push(next);
            state.recent.push(next);
            state.generated_count += 1;
            if let Some((g, _)) = grammar.as_mut() {
                g.advance_token(bpe, next)?;
            }
            let t_model = target.model();
            draft.step(
                weights,
                t_model,
                cur_feat,
                state.cur_tok,
                rope_layout,
                false,
            )?;
            draft.fuse_features(weights, &t_feats[0], cur_feat)?;
            state.cur_tok = next;
            state.done = self.stop_ids.contains(&next) || state.generated_count >= max_new_tokens;
            return Ok(state.done);
        }

        self.stats.drafted += drafted_count;
        self.stats.steps += 1;

        let mut verify_in = Vec::with_capacity(drafted_count + 1);
        verify_in.push(state.cur_tok);
        verify_in.extend_from_slice(&draft_toks);
        let (target_logits, target_feats) =
            target.forward_all_batched_with_features(&verify_in, weights.tap_layers)?;

        let mut round_accepted = 0usize;
        let mut rejected_tok: Option<u32> = None;
        let mut hit_stop = false;

        for (i, row_logits) in target_logits.iter().enumerate().take(drafted_count) {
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
                t as usize == argmax_slice(&self.target_prob)
            } else {
                for (idx, &tid) in weights.d2t.iter().enumerate() {
                    self.full_q[tid as usize] = self.draft_probs[i][idx];
                }
                let p_t = self.target_prob[t as usize];
                let q_t = self.full_q[t as usize].max(1e-12);
                let ratio = (p_t / q_t).min(1.0);
                let acc = sampler_target.next_f32() < ratio;
                if acc {
                    for &tid in &weights.d2t {
                        self.full_q[tid as usize] = 0.0;
                    }
                }
                acc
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
                    let c = sampler_target.sample_residual(&self.target_prob, &self.full_q);
                    for &tid in &weights.d2t {
                        self.full_q[tid as usize] = 0.0;
                    }
                    c
                };
                rejected_tok = Some(corrected);
                break;
            }
        }

        self.stats.accepted += round_accepted;
        update_eagle_adaptive_k(
            self.cfg.adaptive,
            self.cfg.k_draft,
            &mut self.stats,
            &mut state.bypass_remaining,
            &mut state.low_accept_streak,
            &mut state.bypass_window,
            round_accepted,
            drafted_count,
        );

        if hit_stop || state.generated_count >= max_new_tokens {
            let keep_target = target_base + 1 + round_accepted;
            if target.pos() > keep_target {
                target.truncate(keep_target)?;
            }
            state.done = true;
            return Ok(true);
        }

        if let Some(corrected) = rejected_tok {
            let keep_target = target_base + 1 + round_accepted;
            let keep_draft = draft_base + 1 + round_accepted;
            if target.pos() > keep_target {
                target.truncate(keep_target)?;
            }
            if draft.pos() > keep_draft {
                draft.truncate(keep_draft)?;
            }
            out_tokens.push(corrected);
            state.recent.push(corrected);
            state.generated_count += 1;
            if let Some((g, _)) = grammar.as_mut() {
                g.advance_token(bpe, corrected)?;
            }
            if self.stop_ids.contains(&corrected) || state.generated_count >= max_new_tokens {
                state.done = true;
                return Ok(true);
            }
            draft.fuse_features(weights, &target_feats[round_accepted], cur_feat)?;
            state.cur_tok = corrected;
        } else {
            let m = drafted_count;
            draft.fuse_features(weights, &target_feats[m - 1], fused_feat)?;
            let t_model = target.model();
            draft.step(
                weights,
                t_model,
                fused_feat,
                draft_toks[m - 1],
                rope_layout,
                false,
            )?;
            if let Some(bonus_logits) = target_logits.get(m) {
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
                    state.done = true;
                    return Ok(true);
                }
                draft.fuse_features(weights, &target_feats[m], cur_feat)?;
                state.cur_tok = bonus;
            }
        }

        Ok(false)
    }
}

#[allow(clippy::too_many_arguments)]
fn update_eagle_adaptive_k(
    adaptive: bool,
    k_draft: usize,
    stats: &mut SpeculativeStats,
    bypass_remaining: &mut usize,
    low_accept_streak: &mut usize,
    bypass_window: &mut usize,
    accepted: usize,
    drafted: usize,
) {
    if drafted == 0 {
        return;
    }
    let alpha = accepted as f32 / drafted as f32;
    stats.ema_alpha = stats.ema_alpha * 0.7 + alpha * 0.3;
    if adaptive {
        if stats.ema_alpha > 0.75 {
            stats.current_k = (stats.current_k + 1).min(MAX_DRAFT_TOKENS);
        } else if stats.ema_alpha < 0.35 {
            let min_k = k_draft.clamp(1, 2);
            stats.current_k = (stats.current_k - 1).max(min_k);
        }
        // Cầu chì Auto-Bypass (`K = 0`): tạm tắt nháp khi tỷ lệ trúng thấp kéo dài.
        if stats.steps >= 4 {
            if (accepted == 0 || alpha < 0.25) && stats.ema_alpha < 0.28 {
                *low_accept_streak += 1;
                if *low_accept_streak >= 2 {
                    *bypass_remaining = *bypass_window;
                    *bypass_window = (*bypass_window * 2).min(128);
                    *low_accept_streak = 0;
                }
            } else {
                *low_accept_streak = 0;
                if alpha >= 0.35 {
                    *bypass_window = 32;
                }
            }
        }
    }
}

fn compute_draft_probs(
    logits: &[f32],
    d2t: &[u32],
    allowed_mask: Option<&[u64]>,
    sampler: &Sampler,
    out: &mut [f32],
) -> bool {
    let mut max_v = f32::NEG_INFINITY;
    let mut best_i = 0usize;
    let mut any_allowed = false;

    for (i, (&val, &tid)) in logits.iter().zip(d2t).enumerate() {
        let ok = match allowed_mask {
            Some(m) => {
                let idx = tid as usize;
                let w = idx >> 6;
                w < m.len() && ((m[w] >> (idx & 63)) & 1) != 0
            }
            None => true,
        };
        if ok && val.is_finite() {
            any_allowed = true;
            if val > max_v {
                max_v = val;
                best_i = i;
            }
        }
    }
    if !any_allowed {
        return false;
    }
    out.fill(0.0);
    if sampler.is_greedy() {
        out[best_i] = 1.0;
        return true;
    }
    let inv_t = 1.0 / sampler.config().temperature.max(1e-6);
    let mut sum = 0.0f32;
    for (i, (&val, &tid)) in logits.iter().zip(d2t).enumerate() {
        let ok = match allowed_mask {
            Some(m) => {
                let idx = tid as usize;
                let w = idx >> 6;
                w < m.len() && ((m[w] >> (idx & 63)) & 1) != 0
            }
            None => true,
        };
        if ok && val.is_finite() {
            let e = ((val - max_v) * inv_t).exp();
            out[i] = e;
            sum += e;
        }
    }
    if sum <= 0.0 || !sum.is_finite() {
        out.fill(0.0);
        out[best_i] = 1.0;
        return true;
    }
    let inv_s = 1.0 / sum;
    for x in out.iter_mut() {
        *x *= inv_s;
    }
    true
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
