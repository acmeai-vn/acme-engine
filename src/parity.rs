//! Khung đối chiếu số học từng tầng chéo backend kiểu NumericBridge (`arXiv:2612.41334`).
//!
//! Thu thập `embed`, `(post_attn, post_ffn)` cho mọi layer và `logits`, đo sai số chuẩn hoá
//! (`max_abs`, `mean_abs`, `rmse`, `rel_l2`, `cosine`, `nan/inf`, `top1`, `top5`, `kl_div`),
//! tự chỉ đích danh tầng lệch đầu tiên và phân loại nguyên nhân gốc. Giữ **0 `unsafe`**.

use std::sync::Arc;

use crate::error::{AppError, Result};
use crate::json::JsonValue;
use crate::kvbits::KvBitsWeights;
use crate::model::{Model, Session, SessionOptions};

/// Ảnh chụp residual tại 1 khối transformer.
#[derive(Debug, Clone)]
pub struct LayerTrace {
    pub layer: usize,
    pub post_attn: Vec<f32>,
    pub post_ffn: Vec<f32>,
}

/// Ảnh chụp đầy đủ 1 lượt forward (`prefill` tại token cuối hoặc `decode` 1 token).
#[derive(Debug, Clone)]
pub struct ForwardTrace {
    pub embed: Vec<f32>,
    pub layers: Vec<LayerTrace>,
    pub logits: Vec<f32>,
    pub backend_label: String,
}

impl ForwardTrace {
    /// Trả về token có logit lớn nhất (tie-break theo index nhỏ hơn).
    pub fn argmax(&self) -> u32 {
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in self.logits.iter().enumerate() {
            if v.is_finite() && v > best_val {
                best_val = v;
                best_id = i as u32;
            }
        }
        best_id
    }
}

/// Bộ chỉ số sai lệch số học giữa tensor chuẩn và tensor ứng viên.
#[derive(Debug, Clone, Copy)]
pub struct StageMetrics {
    pub max_abs_err: f32,
    pub mean_abs_err: f32,
    pub rmse: f32,
    pub rel_l2_err: f32,
    pub cosine_sim: f64,
    pub nan_inf_count: usize,
}

/// Chỉ số so sánh phân phối `logits` ở đầu ra.
#[derive(Debug, Clone, Copy)]
pub struct LogitsMetrics {
    pub top1_ref: u32,
    pub top1_cand: u32,
    pub top1_match: bool,
    pub top5_overlap: usize,
    pub kl_div: f64,
}

/// Phân loại nguyên nhân gốc của điểm lệch đầu tiên theo NumericBridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DivergenceCategory {
    Ok,
    NanOrInf,
    LayoutOrIndexing,
    QuantOrRoundingDrift,
    NormOrScaleMismatch,
}

impl DivergenceCategory {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::NanOrInf => "nan_or_inf",
            Self::LayoutOrIndexing => "layout_or_indexing",
            Self::QuantOrRoundingDrift => "quant_or_rounding_drift",
            Self::NormOrScaleMismatch => "norm_or_scale_mismatch",
        }
    }
}

/// Kết quả so sánh 1 giai đoạn (`embed`, `L{i}.post_attn`, `L{i}.post_ffn`, `logits`).
#[derive(Debug, Clone)]
pub struct StageDiff {
    pub stage: String,
    pub metrics: StageMetrics,
    pub passed: bool,
    pub category: DivergenceCategory,
}

/// Báo cáo so sánh 1 pha (`prefill` hoặc `decode_step_i`).
#[derive(Debug, Clone)]
pub struct ParityPhaseReport {
    pub phase: String,
    pub passed: bool,
    pub first_divergent_stage: Option<String>,
    pub first_divergent_category: DivergenceCategory,
    pub stages: Vec<StageDiff>,
    pub logits_metrics: LogitsMetrics,
}

/// Báo cáo tổng hợp `engine parity`.
#[derive(Debug, Clone)]
pub struct ParityReport {
    pub model_summary: String,
    pub ref_backend: String,
    pub cand_backend: String,
    pub kv_type: String,
    pub cos_tol: f64,
    pub abs_tol: f32,
    pub passed: bool,
    pub phases: Vec<ParityPhaseReport>,
}

/// Cấu hình chạy đối chiếu tự động `run_parity_check`.
#[derive(Debug, Clone)]
pub struct ParityConfig {
    pub ctx: usize,
    pub prompt_tokens: Vec<u32>,
    pub decode_steps: usize,
    pub cos_tol: f64,
    pub abs_tol: f32,
    pub ref_opts: SessionOptions,
    pub cand_opts: SessionOptions,
    pub kvbits: Option<Arc<KvBitsWeights>>,
}

/// Tính chỉ số sai số giữa 2 slice cùng độ dài (`f64` nội bộ để tránh tràn/mất chính xác).
pub fn compute_stage_metrics(a: &[f32], b: &[f32]) -> StageMetrics {
    let n = a.len().min(b.len());
    if n == 0 {
        return StageMetrics {
            max_abs_err: 0.0,
            mean_abs_err: 0.0,
            rmse: 0.0,
            rel_l2_err: 0.0,
            cosine_sim: 1.0,
            nan_inf_count: 0,
        };
    }

    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut sum_sq_err = 0.0f64;
    let mut sum_sq_a = 0.0f64;
    let mut sum_sq_b = 0.0f64;
    let mut dot = 0.0f64;
    let mut nan_inf = 0usize;

    for i in 0..n {
        let va = a[i];
        let vb = b[i];
        if !va.is_finite() || !vb.is_finite() {
            nan_inf += 1;
            continue;
        }
        let diff = (va - vb).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        let fa = va as f64;
        let fb = vb as f64;
        let df = fa - fb;
        sum_abs += diff as f64;
        sum_sq_err += df * df;
        sum_sq_a += fa * fa;
        sum_sq_b += fb * fb;
        dot += fa * fb;
    }

    let denom_n = (n - nan_inf).max(1) as f64;
    let mean_abs = (sum_abs / denom_n) as f32;
    let rmse = (sum_sq_err / denom_n).sqrt() as f32;
    let norm_a = sum_sq_a.sqrt();
    let norm_b = sum_sq_b.sqrt();
    let rel_l2 = if norm_a > 1e-12 {
        (sum_sq_err.sqrt() / norm_a) as f32
    } else {
        sum_sq_err.sqrt() as f32
    };
    let cosine = if nan_inf > 0 && n == nan_inf {
        0.0
    } else if norm_a <= 1e-12 && norm_b <= 1e-12 {
        1.0
    } else if norm_a <= 1e-12 || norm_b <= 1e-12 {
        0.0
    } else {
        (dot / (norm_a * norm_b)).clamp(-1.0, 1.0)
    };

    StageMetrics {
        max_abs_err: max_abs,
        mean_abs_err: mean_abs,
        rmse,
        rel_l2_err: rel_l2,
        cosine_sim: cosine,
        nan_inf_count: nan_inf,
    }
}

fn top_k_ids(logits: &[f32], k: usize) -> Vec<u32> {
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(k);
    for (i, &v) in logits.iter().enumerate() {
        let val = if v.is_finite() { v } else { f32::NEG_INFINITY };
        if best.len() < k {
            best.push((i as u32, val));
            best.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        } else if let Some(last) = best.last() {
            if val > last.1 || (val == last.1 && (i as u32) < last.0) {
                let last_idx = best.len() - 1;
                best[last_idx] = (i as u32, val);
                best.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            }
        }
    }
    best.into_iter().map(|(id, _)| id).collect()
}

/// Tính chỉ số top-1, top-5 overlap và KL(ref || cand) ổn định trong `f64`.
pub fn compute_logits_metrics(ref_logits: &[f32], cand_logits: &[f32]) -> LogitsMetrics {
    let n = ref_logits.len().min(cand_logits.len());
    if n == 0 {
        return LogitsMetrics {
            top1_ref: 0,
            top1_cand: 0,
            top1_match: true,
            top5_overlap: 0,
            kl_div: 0.0,
        };
    }

    let r_top5 = top_k_ids(&ref_logits[..n], 5);
    let c_top5 = top_k_ids(&cand_logits[..n], 5);
    let top1_ref = r_top5.first().copied().unwrap_or(0);
    let top1_cand = c_top5.first().copied().unwrap_or(0);
    let top5_overlap = r_top5.iter().filter(|id| c_top5.contains(id)).count();

    let mut max_r = f64::NEG_INFINITY;
    let mut max_c = f64::NEG_INFINITY;
    for i in 0..n {
        if ref_logits[i].is_finite() && (ref_logits[i] as f64) > max_r {
            max_r = ref_logits[i] as f64;
        }
        if cand_logits[i].is_finite() && (cand_logits[i] as f64) > max_c {
            max_c = cand_logits[i] as f64;
        }
    }

    let kl_div = if !max_r.is_finite() || !max_c.is_finite() {
        f64::INFINITY
    } else {
        let mut sum_r = 0.0f64;
        let mut sum_c = 0.0f64;
        for i in 0..n {
            if ref_logits[i].is_finite() {
                sum_r += (ref_logits[i] as f64 - max_r).exp();
            }
            if cand_logits[i].is_finite() {
                sum_c += (cand_logits[i] as f64 - max_c).exp();
            }
        }
        let log_zr = max_r + sum_r.ln();
        let log_zc = max_c + sum_c.ln();
        let mut kl = 0.0f64;
        for i in 0..n {
            if !ref_logits[i].is_finite() {
                continue;
            }
            let log_pr = ref_logits[i] as f64 - log_zr;
            let pr = log_pr.exp();
            if pr <= 0.0 {
                continue;
            }
            let log_pc = if cand_logits[i].is_finite() {
                (cand_logits[i] as f64 - log_zc).max(-69.07755278982137) // ln(1e-30)
            } else {
                -69.07755278982137
            };
            kl += pr * (log_pr - log_pc);
        }
        kl.max(0.0)
    };

    LogitsMetrics {
        top1_ref,
        top1_cand,
        top1_match: top1_ref == top1_cand,
        top5_overlap,
        kl_div,
    }
}

/// Phân loại trạng thái đạt/lỗi và nguyên nhân gốc theo quy tắc NumericBridge.
pub fn classify_stage(m: &StageMetrics, cos_tol: f64, abs_tol: f32) -> (bool, DivergenceCategory) {
    if m.nan_inf_count > 0 {
        return (false, DivergenceCategory::NanOrInf);
    }
    let passed = (1.0 - m.cosine_sim) <= cos_tol && m.max_abs_err <= abs_tol;
    if passed {
        return (true, DivergenceCategory::Ok);
    }
    let cat = if m.cosine_sim < 0.90 {
        DivergenceCategory::LayoutOrIndexing
    } else if m.cosine_sim >= 0.999 && m.rel_l2_err > 0.02 {
        DivergenceCategory::NormOrScaleMismatch
    } else {
        DivergenceCategory::QuantOrRoundingDrift
    };
    (false, cat)
}

/// Đối chiếu hai `ForwardTrace` và tự chỉ đích danh tầng lệch đầu tiên.
pub fn compare_traces(
    phase: &str,
    ref_tr: &ForwardTrace,
    cand_tr: &ForwardTrace,
    cos_tol: f64,
    abs_tol: f32,
) -> ParityPhaseReport {
    let mut stages = Vec::with_capacity(2 + ref_tr.layers.len() * 2);

    let push_stage = |out: &mut Vec<StageDiff>, name: String, a: &[f32], b: &[f32]| {
        let metrics = compute_stage_metrics(a, b);
        let (passed, category) = classify_stage(&metrics, cos_tol, abs_tol);
        out.push(StageDiff {
            stage: name,
            metrics,
            passed,
            category,
        });
    };

    push_stage(&mut stages, "embed".into(), &ref_tr.embed, &cand_tr.embed);

    let n_layers = ref_tr.layers.len().min(cand_tr.layers.len());
    for i in 0..n_layers {
        let rl = &ref_tr.layers[i];
        let cl = &cand_tr.layers[i];
        push_stage(
            &mut stages,
            format!("L{i}.post_attn"),
            &rl.post_attn,
            &cl.post_attn,
        );
        push_stage(
            &mut stages,
            format!("L{i}.post_ffn"),
            &rl.post_ffn,
            &cl.post_ffn,
        );
    }

    push_stage(
        &mut stages,
        "logits".into(),
        &ref_tr.logits,
        &cand_tr.logits,
    );

    let logits_metrics = compute_logits_metrics(&ref_tr.logits, &cand_tr.logits);
    let first_bad = stages.iter().find(|s| !s.passed);
    let passed = first_bad.is_none();
    let (first_divergent_stage, first_divergent_category) = match first_bad {
        Some(s) => (Some(s.stage.clone()), s.category),
        None => (None, DivergenceCategory::Ok),
    };

    ParityPhaseReport {
        phase: phase.to_string(),
        passed,
        first_divergent_stage,
        first_divergent_category,
        stages,
        logits_metrics,
    }
}

/// Chạy kiểm thử đối chiếu từng tầng cho pha `prefill` và `decode_steps` bước sinh kế tiếp.
pub fn run_parity_check(model: &Model<'_>, cfg: &ParityConfig) -> Result<ParityReport> {
    if cfg.prompt_tokens.is_empty() {
        return Err(AppError::InvalidInput(
            "run_parity_check cần ít nhất 1 prompt token".into(),
        ));
    }
    let mut ref_opts = cfg.ref_opts.clone();
    let mut cand_opts = cfg.cand_opts.clone();
    if let Some(ref kb) = cfg.kvbits {
        if ref_opts.kv_type == crate::kv_cache::KvType::KvBits {
            ref_opts.kvbits = Some(Arc::clone(kb));
        }
        if cand_opts.kv_type == crate::kv_cache::KvType::KvBits {
            cand_opts.kvbits = Some(Arc::clone(kb));
        }
    }

    let mut ref_sess = Session::with_options(model, cfg.ctx, ref_opts)?;
    let mut cand_sess = Session::with_options(model, cfg.ctx, cand_opts)?;
    let ref_backend = ref_sess.backend_label();
    let cand_backend = cand_sess.backend_label();
    let kv_type = cand_sess.kv_type().name().to_string();

    let mut phases = Vec::with_capacity(1 + cfg.decode_steps);
    let ref_pre = ref_sess.trace_prefill(&cfg.prompt_tokens)?;
    let cand_pre = cand_sess.trace_prefill(&cfg.prompt_tokens)?;
    let mut next_tok = ref_pre.argmax();
    phases.push(compare_traces(
        "prefill",
        &ref_pre,
        &cand_pre,
        cfg.cos_tol,
        cfg.abs_tol,
    ));

    for step_i in 0..cfg.decode_steps {
        let ref_st = ref_sess.trace_step(next_tok)?;
        let cand_st = cand_sess.trace_step(next_tok)?;
        next_tok = ref_st.argmax();
        phases.push(compare_traces(
            &format!("decode_step_{step_i}"),
            &ref_st,
            &cand_st,
            cfg.cos_tol,
            cfg.abs_tol,
        ));
    }

    let passed = phases.iter().all(|p| p.passed);
    Ok(ParityReport {
        model_summary: model.cfg.summary(),
        ref_backend,
        cand_backend,
        kv_type,
        cos_tol: cfg.cos_tol,
        abs_tol: cfg.abs_tol,
        passed,
        phases,
    })
}

impl ParityReport {
    /// Xuất bảng văn bản ngắn gọn kèm điểm lệch đầu tiên cho từng pha.
    pub fn format_table(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "parity: ref={} vs cand={} | kv={} | cos_tol={:.1e} abs_tol={:.1e} | verdict={}\n",
            self.ref_backend,
            self.cand_backend,
            self.kv_type,
            self.cos_tol,
            self.abs_tol,
            if self.passed { "PASS" } else { "FAIL" }
        ));
        for ph in &self.phases {
            let lm = &ph.logits_metrics;
            let first = match &ph.first_divergent_stage {
                Some(s) => format!("{s} ({})", ph.first_divergent_category.as_str()),
                None => "none".to_string(),
            };
            out.push_str(&format!(
                "[{}] {} | first_div={} | top1={}({} vs {}) top5={}/5 kl={:.3e}\n",
                ph.phase,
                if ph.passed { "PASS" } else { "FAIL" },
                first,
                if lm.top1_match { "OK" } else { "DIFF" },
                lm.top1_ref,
                lm.top1_cand,
                lm.top5_overlap,
                lm.kl_div,
            ));
            out.push_str(
                "  stage            1-cos      max_abs    rmse       rel_l2     nan  cat\n",
            );
            for sd in &ph.stages {
                let m = &sd.metrics;
                out.push_str(&format!(
                    "  {:<15}  {:<9.2e}  {:<9.2e}  {:<9.2e}  {:<9.2e}  {:<3}  {}\n",
                    sd.stage,
                    (1.0 - m.cosine_sim).max(0.0),
                    m.max_abs_err,
                    m.rmse,
                    m.rel_l2_err,
                    m.nan_inf_count,
                    sd.category.as_str(),
                ));
            }
        }
        out
    }

    pub fn to_json_value(&self) -> JsonValue {
        let phases: Vec<JsonValue> = self
            .phases
            .iter()
            .map(|ph| {
                let stages: Vec<JsonValue> = ph
                    .stages
                    .iter()
                    .map(|sd| {
                        let m = &sd.metrics;
                        JsonValue::object([
                            ("stage", JsonValue::String(sd.stage.clone())),
                            ("passed", JsonValue::Bool(sd.passed)),
                            (
                                "category",
                                JsonValue::String(sd.category.as_str().to_string()),
                            ),
                            ("cosine_sim", JsonValue::Number(m.cosine_sim)),
                            (
                                "one_minus_cos",
                                JsonValue::Number((1.0 - m.cosine_sim).max(0.0)),
                            ),
                            ("max_abs_err", JsonValue::Number(m.max_abs_err as f64)),
                            ("mean_abs_err", JsonValue::Number(m.mean_abs_err as f64)),
                            ("rmse", JsonValue::Number(m.rmse as f64)),
                            ("rel_l2_err", JsonValue::Number(m.rel_l2_err as f64)),
                            ("nan_inf_count", JsonValue::Number(m.nan_inf_count as f64)),
                        ])
                    })
                    .collect();
                let lm = &ph.logits_metrics;
                let first_stage = match &ph.first_divergent_stage {
                    Some(s) => JsonValue::String(s.clone()),
                    None => JsonValue::Null,
                };
                JsonValue::object([
                    ("phase", JsonValue::String(ph.phase.clone())),
                    ("passed", JsonValue::Bool(ph.passed)),
                    ("first_divergent_stage", first_stage),
                    (
                        "first_divergent_category",
                        JsonValue::String(ph.first_divergent_category.as_str().to_string()),
                    ),
                    (
                        "logits",
                        JsonValue::object([
                            ("top1_ref", JsonValue::Number(lm.top1_ref as f64)),
                            ("top1_cand", JsonValue::Number(lm.top1_cand as f64)),
                            ("top1_match", JsonValue::Bool(lm.top1_match)),
                            ("top5_overlap", JsonValue::Number(lm.top5_overlap as f64)),
                            ("kl_div", JsonValue::Number(lm.kl_div)),
                        ]),
                    ),
                    ("stages", JsonValue::Array(stages)),
                ])
            })
            .collect();

        JsonValue::object([
            (
                "model_summary",
                JsonValue::String(self.model_summary.clone()),
            ),
            ("ref_backend", JsonValue::String(self.ref_backend.clone())),
            ("cand_backend", JsonValue::String(self.cand_backend.clone())),
            ("kv_type", JsonValue::String(self.kv_type.clone())),
            ("cos_tol", JsonValue::Number(self.cos_tol)),
            ("abs_tol", JsonValue::Number(self.abs_tol as f64)),
            ("passed", JsonValue::Bool(self.passed)),
            ("phases", JsonValue::Array(phases)),
        ])
    }

    pub fn to_json_string(&self) -> String {
        self.to_json_value().to_json_string()
    }
}
