//! Cấu hình kiến trúc, đọc từ metadata GGUF.
//!
//! Mọi key đều có tiền tố `{arch}.`, trong đó `arch` lấy từ
//! `general.architecture` (ví dụ `qwen3`, `llama`, `minimind`).

use crate::error::{AppError, Result};
use crate::gguf::{GgmlType, Metadata, Value};

/// Trần an toàn cho metadata GGUF để tránh DoS cấp phát bộ nhớ (~1 TB abort).
pub const MAX_MODEL_LAYERS: usize = 512;
pub const MAX_MODEL_DIM: usize = 131_072;
pub const MAX_MODEL_FFN_LEN: usize = 1_048_576;
pub const MAX_MODEL_HEADS: usize = 4_096;
pub const MAX_MODEL_HEAD_DIM: usize = 4_096;
pub const MAX_MODEL_VOCAB: usize = 4_194_304;
pub const MAX_MODEL_CTX: usize = 16_777_216;

/// Cấu hình một mô hình decoder-only.
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub arch: String,
    pub n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    /// Chiều mỗi đầu; **không** suy ra từ `d_model / n_heads` trừ khi thiếu metadata.
    pub head_dim: usize,
    pub ffn_len: usize,
    pub vocab: usize,
    pub n_ctx: usize,
    pub rope_theta: f32,
    pub rope_dim: usize,
    pub rms_eps: f32,
    pub has_qk_norm: bool,
    pub tie_embeddings: bool,
}

impl ModelConfig {
    pub fn from_metadata(m: &Metadata) -> Result<Self> {
        let arch = m
            .get("general.architecture")
            .and_then(Value::as_str)
            .ok_or_else(|| AppError::MissingMetadata("general.architecture".into()))?
            .to_string();

        let p = |k: &str| format!("{arch}.{k}");

        let n_layers = m.require_usize(&p("block_count"))?;
        let d_model = m.require_usize(&p("embedding_length"))?;
        let ffn_len = m.require_usize(&p("feed_forward_length"))?;
        let n_heads = m.require_usize(&p("attention.head_count"))?;
        let n_kv_heads = m
            .opt_usize(&p("attention.head_count_kv"))
            .unwrap_or(n_heads);

        let head_dim = m
            .opt_usize(&p("attention.key_length"))
            .unwrap_or_else(|| d_model.checked_div(n_heads).unwrap_or(0));
        if let Some(value_dim) = m.opt_usize(&p("attention.value_length")) {
            if value_dim != head_dim {
                return Err(AppError::Unsupported(format!(
                    "v0 chưa hỗ trợ value_length ({value_dim}) khác key_length ({head_dim})"
                )));
            }
        }

        let vocab = m
            .opt_usize(&p("vocab_size"))
            .or_else(|| tokens_len(m))
            .ok_or_else(|| {
                AppError::MissingMetadata(format!("{} hoặc tokenizer.ggml.tokens", p("vocab_size")))
            })?;

        let n_ctx = m.opt_usize(&p("context_length")).unwrap_or(2048);
        let rope_theta = m.opt_f32(&p("rope.freq_base")).unwrap_or(10_000.0);
        let rope_dim = m.opt_usize(&p("rope.dimension_count")).unwrap_or(head_dim);
        let rms_eps = m
            .opt_f32(&p("attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-5);

        // Cờ riêng của converter này; model không có QK-norm thì bỏ qua.
        let has_qk_norm = m.opt_bool(&p("attention.qk_norm")).unwrap_or(false);
        let tie_embeddings = m.opt_bool(&p("tie_word_embeddings")).unwrap_or(false);

        let cfg = Self {
            arch,
            n_layers,
            d_model,
            n_heads,
            n_kv_heads,
            head_dim,
            ffn_len,
            vocab,
            n_ctx,
            rope_theta,
            rope_dim,
            rms_eps,
            has_qk_norm,
            tie_embeddings,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Tỉ lệ nhóm GQA: số đầu q trên mỗi đầu kv.
    pub fn group_size(&self) -> usize {
        self.n_heads / self.n_kv_heads.max(1)
    }

    pub fn q_width(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn kv_width(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// Ước lượng tham số (không tính MoE).
    pub fn est_params(&self) -> u64 {
        let emb = (self.vocab as u64) * (self.d_model as u64);
        let per_layer = {
            let d = self.d_model as u64;
            let q = d * self.q_width() as u64;
            let k = d * self.kv_width() as u64;
            let v = d * self.kv_width() as u64;
            let o = d * self.q_width() as u64;
            let mlp = 3 * d * self.ffn_len as u64;
            q + k + v + o + mlp
        };
        let norms = (2 * self.n_layers as u64 + 1) * self.d_model as u64;
        let qk = if self.has_qk_norm {
            2 * self.n_layers as u64 * self.head_dim as u64
        } else {
            0
        };
        emb + norms + qk + per_layer * self.n_layers as u64
    }

    /// Kiểm tra chéo các trường. Lỗi ở đây nghĩa là file GGUF hỏng hoặc converter sai.
    pub fn validate(&self) -> Result<()> {
        let bad = |msg: String| Err(AppError::bad_gguf(msg));

        if self.n_layers == 0 || self.n_layers > MAX_MODEL_LAYERS {
            return bad(format!(
                "block_count = {} không nằm trong [1, {MAX_MODEL_LAYERS}]",
                self.n_layers
            ));
        }
        if self.d_model == 0 || self.d_model > MAX_MODEL_DIM {
            return bad(format!(
                "embedding_length = {} không nằm trong [1, {MAX_MODEL_DIM}]",
                self.d_model
            ));
        }
        if self.ffn_len == 0 || self.ffn_len > MAX_MODEL_FFN_LEN {
            return bad(format!(
                "feed_forward_length = {} không nằm trong [1, {MAX_MODEL_FFN_LEN}]",
                self.ffn_len
            ));
        }
        if self.n_heads == 0 || self.n_heads > MAX_MODEL_HEADS {
            return bad(format!(
                "attention.head_count = {} không nằm trong [1, {MAX_MODEL_HEADS}]",
                self.n_heads
            ));
        }
        if self.n_kv_heads == 0 || self.n_kv_heads > self.n_heads {
            return bad(format!(
                "attention.head_count_kv = {} không nằm trong [1, {}]",
                self.n_kv_heads, self.n_heads
            ));
        }
        if !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return bad(format!(
                "head_count ({}) không chia hết cho head_count_kv ({})",
                self.n_heads, self.n_kv_heads
            ));
        }
        if self.head_dim == 0 || self.head_dim > MAX_MODEL_HEAD_DIM {
            return bad(format!(
                "head_dim = {} không nằm trong [1, {MAX_MODEL_HEAD_DIM}]",
                self.head_dim
            ));
        }
        if self.n_heads.checked_mul(self.head_dim).is_none() {
            return bad("head_count * head_dim bị tràn số".into());
        }
        if self.rope_dim == 0 || self.rope_dim > self.head_dim {
            return bad(format!(
                "rope.dimension_count = {} không nằm trong (0, {}]",
                self.rope_dim, self.head_dim
            ));
        }
        if !self.rope_dim.is_multiple_of(2) {
            return bad(format!(
                "rope.dimension_count = {} phải chẵn",
                self.rope_dim
            ));
        }
        if !(self.rope_theta.is_finite()) || self.rope_theta <= 0.0 {
            return bad(format!("rope.freq_base = {} không hợp lệ", self.rope_theta));
        }
        if self.rms_eps <= 0.0 || !self.rms_eps.is_finite() {
            return bad(format!("rms_epsilon = {} không hợp lệ", self.rms_eps));
        }
        if self.vocab == 0 || self.vocab > MAX_MODEL_VOCAB {
            return bad(format!(
                "vocab = {} không nằm trong [1, {MAX_MODEL_VOCAB}]",
                self.vocab
            ));
        }
        if self.n_ctx == 0 || self.n_ctx > MAX_MODEL_CTX {
            return bad(format!(
                "context_length = {} không nằm trong [1, {MAX_MODEL_CTX}]",
                self.n_ctx
            ));
        }
        Ok(())
    }

    /// Câu mô tả một dòng, dùng cho log và `inspect`.
    pub fn summary(&self) -> String {
        format!(
            "{} L={} d={} H={} Hkv={} D={} I={} V={} ctx={} rope_theta={} qk_norm={} tied={}",
            self.arch,
            self.n_layers,
            self.d_model,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.ffn_len,
            self.vocab,
            self.n_ctx,
            self.rope_theta,
            if self.has_qk_norm { "có" } else { "không" },
            if self.tie_embeddings { "có" } else { "không" },
        )
    }
}

fn tokens_len(m: &Metadata) -> Option<usize> {
    match m.get("tokenizer.ggml.tokens")? {
        Value::Array(a) => Some(a.items.len()),
        _ => None,
    }
}

/// Kiểm tra kiểu tensor của một trọng số có khớp mong đợi.
pub fn expect_shape(name: &str, got: &[usize], expected: &[usize]) -> Result<()> {
    if got == expected {
        return Ok(());
    }
    Err(AppError::ShapeMismatch {
        tensor: name.to_string(),
        expected: expected.to_vec(),
        got: got.to_vec(),
    })
}

/// Kiểu tensor mà v0 tính toán được.
pub fn ensure_supported(ty: GgmlType, _name: &str) -> Result<()> {
    if ty.is_compute_supported() {
        Ok(())
    } else {
        Err(AppError::UnsupportedTensorType(ty.as_u32()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base(arch: &str) -> Metadata {
        let mut m = Metadata::default();
        let p = |k: &str| format!("{arch}.{k}");
        m.insert("general.architecture".into(), Value::String(arch.into()));
        m.insert(p("block_count"), Value::U32(8));
        m.insert(p("embedding_length"), Value::U32(768));
        m.insert(p("feed_forward_length"), Value::U32(2432));
        m.insert(p("attention.head_count"), Value::U32(8));
        m.insert(p("attention.head_count_kv"), Value::U32(4));
        m.insert(p("attention.key_length"), Value::U32(96));
        m.insert(p("vocab_size"), Value::U32(6400));
        m.insert(p("rope.freq_base"), Value::F32(1e6));
        m.insert(p("attention.qk_norm"), Value::Bool(true));
        m.insert(p("tie_word_embeddings"), Value::Bool(true));
        m
    }

    #[test]
    fn reads_minimind_like_config() {
        let cfg = ModelConfig::from_metadata(&base("minimind")).unwrap();
        assert_eq!(cfg.n_layers, 8);
        assert_eq!(cfg.head_dim, 96);
        assert_eq!(cfg.group_size(), 2);
        assert_eq!(cfg.q_width(), 768);
        assert_eq!(cfg.kv_width(), 384);
        assert!(cfg.has_qk_norm);
    }

    #[test]
    fn rejects_bad_group_ratio() {
        let mut m = base("x");
        m.insert("x.attention.head_count".into(), Value::U32(8));
        m.insert("x.attention.head_count_kv".into(), Value::U32(3));
        let err = ModelConfig::from_metadata(&m).unwrap_err();
        assert!(err.to_string().contains("chia hết"), "{err}");
    }

    #[test]
    fn head_dim_falls_back_to_d_over_heads() {
        let mut m = base("y");
        m.insert("y.attention.key_length".into(), Value::U32(0));
        // head_dim = 0 sẽ bị từ chối → đổi sang thiếu key hoàn toàn
        m = base("y");
        m.insert("y.attention.key_length".into(), Value::String("sai".into()));
        // key_length sai kiểu → opt_usize trả None → fallback 768/8 = 96
        let cfg = ModelConfig::from_metadata(&m).unwrap();
        assert_eq!(cfg.head_dim, 96);
    }

    #[test]
    fn param_estimate_matches_minimind() {
        let cfg = ModelConfig::from_metadata(&base("minimind")).unwrap();
        let p = cfg.est_params();
        // attn 1.77M + mlp 5.60M = 7.37M/layer × 8 = 58.9M, + embed 4.92M ≈ 63.8M
        assert!(p > 63_000_000 && p < 65_000_000, "est = {p}");
    }

    #[test]
    fn rejects_excessive_block_count_and_dimensions() {
        let mut m = base("evil");
        m.insert("evil.block_count".into(), Value::U32(i32::MAX as u32));
        assert!(ModelConfig::from_metadata(&m).is_err());

        let mut m2 = base("evil");
        m2.insert(
            "evil.vocab_size".into(),
            Value::U32((MAX_MODEL_VOCAB + 1) as u32),
        );
        assert!(ModelConfig::from_metadata(&m2).is_err());

        let mut m3 = base("evil");
        m3.insert(
            "evil.embedding_length".into(),
            Value::U32((MAX_MODEL_DIM + 1) as u32),
        );
        assert!(ModelConfig::from_metadata(&m3).is_err());

        let mut m4 = base("evil");
        m4.insert("evil.context_length".into(), Value::U32(0));
        assert!(ModelConfig::from_metadata(&m4).is_err());
    }
}
