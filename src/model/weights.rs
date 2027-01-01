//! Ánh xạ tên tensor GGUF → trọng số có kiểu, kèm kiểm tra shape.
//!
//! Mọi tensor lớn giữ dạng `TensorView` (zero-copy trên mmap). Chỉ vector
//! chuẩn hoá (rmsnorm, qk-norm) được giải nén thành `Vec<f32>` vì chúng nhỏ và
//! được dùng lại ở mọi vị trí.
//!
//! Tên tensor do `tools/convert_hf_to_gguf_v0.py` sinh ra (xem
//! `docs/B-v0-spec.md` mục 5.3). Không đọc tên kiểu llama.cpp đã hoán vị q/k —
//! đó là non-goal của v0.

use crate::error::{AppError, Result};
use crate::gguf::{GgufFile, TensorView};
use crate::model::config::{ensure_supported, expect_shape, ModelConfig};

/// Trọng số của một khối decoder.
pub struct LayerWeights<'a> {
    /// `[d]`
    pub attn_norm: Vec<f32>,
    /// `[n_heads · head_dim, d]`
    pub attn_q: TensorView<'a>,
    /// `[n_kv · head_dim, d]`
    pub attn_k: TensorView<'a>,
    /// `[n_kv · head_dim, d]`
    pub attn_v: TensorView<'a>,
    /// `[d, n_heads · head_dim]`
    pub attn_out: TensorView<'a>,
    /// `[head_dim]` — chỉ có khi `has_qk_norm`.
    pub attn_q_norm: Option<Vec<f32>>,
    pub attn_k_norm: Option<Vec<f32>>,
    /// `[d]`
    pub ffn_norm: Vec<f32>,
    /// `[I, d]`
    pub ffn_gate: TensorView<'a>,
    /// `[I, d]`
    pub ffn_up: TensorView<'a>,
    /// `[d, I]`
    pub ffn_down: TensorView<'a>,
}

/// Toàn bộ trọng số của một model.
pub struct Weights<'a> {
    /// `[V, d]` — cũng là `lm_head` khi `tie_embeddings`.
    pub token_embd: TensorView<'a>,
    /// `[d]`
    pub output_norm: Vec<f32>,
    /// `[V, d]` (trùng `token_embd` nếu tie).
    pub output: TensorView<'a>,
    pub layers: Vec<LayerWeights<'a>>,
    /// Số byte đã giải nén cho các vector chuẩn hoá (để báo cáo RAM).
    pub decoded_norm_bytes: usize,
}

fn matrix<'a>(g: &'a GgufFile, name: &str, shape: &[usize]) -> Result<TensorView<'a>> {
    let t = g.tensor(name)?;
    expect_shape(name, t.shape(), shape)?;
    ensure_supported(t.ty, name)?;
    if let Some((block_elems, _)) = t.ty.block() {
        if block_elems > 1 && t.row_elems() % block_elems != 0 {
            return Err(AppError::bad_gguf(format!(
                "{name}: kiểu {} yêu cầu in_dim ({}) chia hết cho {block_elems}",
                t.ty.label(),
                t.row_elems(),
            )));
        }
    }
    Ok(t)
}

fn vector(g: &GgufFile, name: &str, len: usize) -> Result<Vec<f32>> {
    let t = g.tensor(name)?;
    expect_shape(name, t.shape(), &[len])?;
    ensure_supported(t.ty, name)?;
    let v = t.to_f32()?;
    if v.len() != len {
        return Err(AppError::ShapeMismatch {
            tensor: name.to_string(),
            expected: vec![len],
            got: vec![v.len()],
        });
    }
    Ok(v)
}

impl<'a> Weights<'a> {
    /// Đọc và kiểm tra mọi tensor mà forward pass cần.
    pub fn load(g: &'a GgufFile, cfg: &ModelConfig) -> Result<Self> {
        let min_tensors = cfg.n_layers.saturating_mul(9).saturating_add(2);
        if g.tensors().len() < min_tensors {
            return Err(AppError::bad_gguf(format!(
                "số tensor thực có ({}) quá ít cho block_count = {} (cần tối thiểu {min_tensors})",
                g.tensors().len(),
                cfg.n_layers
            )));
        }
        let d = cfg.d_model;
        let q_width = cfg.q_width();
        let kv_width = cfg.kv_width();
        let i = cfg.ffn_len;

        let token_embd = matrix(g, "token_embd.weight", &[cfg.vocab, d])?;
        let output_norm = vector(g, "output_norm.weight", d)?;

        let output = if g.has_tensor("output.weight") {
            matrix(g, "output.weight", &[cfg.vocab, d])?
        } else if cfg.tie_embeddings {
            // Tie: dùng lại bảng từ. Không copy, chỉ mượn cùng vùng mmap.
            token_embd
        } else {
            return Err(AppError::MissingTensor("output.weight".into()));
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let p = |s: &str| format!("blk.{l}.{s}");
            let attn_norm = vector(g, &p("attn_norm.weight"), d)?;
            let attn_q = matrix(g, &p("attn_q.weight"), &[q_width, d])?;
            let attn_k = matrix(g, &p("attn_k.weight"), &[kv_width, d])?;
            let attn_v = matrix(g, &p("attn_v.weight"), &[kv_width, d])?;
            let attn_out = matrix(g, &p("attn_output.weight"), &[d, q_width])?;

            let (attn_q_norm, attn_k_norm) = if cfg.has_qk_norm {
                (
                    Some(vector(g, &p("attn_q_norm.weight"), cfg.head_dim)?),
                    Some(vector(g, &p("attn_k_norm.weight"), cfg.head_dim)?),
                )
            } else {
                (None, None)
            };

            let ffn_norm = vector(g, &p("ffn_norm.weight"), d)?;
            let ffn_gate = matrix(g, &p("ffn_gate.weight"), &[i, d])?;
            let ffn_up = matrix(g, &p("ffn_up.weight"), &[i, d])?;
            let ffn_down = matrix(g, &p("ffn_down.weight"), &[d, i])?;

            layers.push(LayerWeights {
                attn_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_out,
                attn_q_norm,
                attn_k_norm,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        let decoded_norm_bytes = (output_norm.len()
            + layers
                .iter()
                .map(|l| l.attn_norm.len() + l.ffn_norm.len())
                .sum::<usize>())
            * std::mem::size_of::<f32>()
            + layers
                .iter()
                .map(|l| {
                    l.attn_q_norm.as_ref().map_or(0, |v| v.len())
                        + l.attn_k_norm.as_ref().map_or(0, |v| v.len())
                })
                .sum::<usize>()
                * std::mem::size_of::<f32>();

        Ok(Self {
            token_embd,
            output_norm,
            output,
            layers,
            decoded_norm_bytes,
        })
    }

    /// Tổng số tham số của các tensor đã nạp (để so với `cfg.est_params`).
    pub fn total_elements(&self) -> u64 {
        let mut n = self.token_embd.n_elements() as u64;
        if !std::ptr::eq(self.output.data.as_ptr(), self.token_embd.data.as_ptr()) {
            n += self.output.n_elements() as u64;
        }
        n += self.output_norm.len() as u64;
        for l in &self.layers {
            n += l.attn_q.n_elements() as u64
                + l.attn_k.n_elements() as u64
                + l.attn_v.n_elements() as u64
                + l.attn_out.n_elements() as u64
                + l.ffn_gate.n_elements() as u64
                + l.ffn_up.n_elements() as u64
                + l.ffn_down.n_elements() as u64
                + l.attn_norm.len() as u64
                + l.ffn_norm.len() as u64;
            n += l.attn_q_norm.as_ref().map_or(0, |v| v.len()) as u64;
            n += l.attn_k_norm.as_ref().map_or(0, |v| v.len()) as u64;
        }
        n
    }
}
