//! Đo hiệu năng suy luận (prefill, decode, first token, RSS đỉnh, KV cache) và xuất CSV (`§12.2`).

use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::error::{AppError, Result};
use crate::gpu_config::{
    DeviceMode, GpuBackend, GpuOffload, DEFAULT_GPU_MIN_PROMPT, DEFAULT_GPU_PREFILL_CHUNK,
};
use crate::json::JsonValue;
use crate::kv_cache::{KvMode, KvType};
use crate::model::repack::RepackWidth;
use crate::model::{Model, Session, SessionOptions};
use crate::ops::{KernelKind, RopeLayout, DEFAULT_PREFILL_BATCH};
use crate::sampler::{Sampler, SamplerConfig};
use crate::tokenizer::Bpe;

pub const DEFAULT_BENCH_PROMPT: usize = 512;
pub const DEFAULT_BENCH_GEN: usize = 128;
pub const DEFAULT_CTX_CAP: usize = 2048;

pub const CSV_HEADER: &str = "timestamp,git_sha,model,dtype,threads,kernel,n_prompt,n_gen,load_ms,prefill_tok_s,decode_tok_s,first_tok_s,rss_mb,kv_mb";

/// Tham số benchmark.
#[derive(Debug, Clone)]
pub struct BenchConfig {
    pub n_prompt: usize,
    pub n_gen: usize,
    pub ctx_size: Option<usize>,
    pub threads: Option<usize>,
    pub kernel: KernelKind,
    pub rope_layout: RopeLayout,
    pub kv_type: KvType,
    pub kv_mode: KvMode,
    pub prefill_batch: usize,
    pub pin_threads: bool,
    pub large_pages: bool,
    pub device: DeviceMode,
    pub gpu_backend: GpuBackend,
    pub gpu_offload: GpuOffload,
    pub gpu_min_prompt: usize,
    pub gpu_prefill_chunk: usize,
    pub gpu_adapter: Option<String>,
    pub no_repack: bool,
    pub repack_width: RepackWidth,
    pub kvbits_path: Option<std::path::PathBuf>,
    pub runs: usize,
    pub warmup_runs: Option<usize>,
    pub load_ms: f64,
    pub dtype: String,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            n_prompt: DEFAULT_BENCH_PROMPT,
            n_gen: DEFAULT_BENCH_GEN,
            ctx_size: None,
            threads: None,
            kernel: KernelKind::Auto,
            rope_layout: RopeLayout::HalfSplit,
            kv_type: KvType::F32,
            kv_mode: KvMode::Strict,
            prefill_batch: DEFAULT_PREFILL_BATCH,
            pin_threads: false,
            large_pages: false,
            device: DeviceMode::Auto,
            gpu_backend: GpuBackend::Auto,
            gpu_offload: GpuOffload::Prefill,
            gpu_min_prompt: DEFAULT_GPU_MIN_PROMPT,
            gpu_prefill_chunk: DEFAULT_GPU_PREFILL_CHUNK,
            gpu_adapter: None,
            no_repack: false,
            repack_width: RepackWidth::Auto,
            kvbits_path: None,
            runs: 1,
            warmup_runs: None,
            load_ms: 0.0,
            dtype: String::new(),
        }
    }
}

/// Thống kê mẫu cho benchmark lặp nhiều lượt (`mean ± std`, `p50/p95/p99`, `min..max`).
#[derive(Debug, Clone)]
pub struct StatSummary {
    pub mean: f64,
    pub std: f64,
    pub min: f64,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
}

impl StatSummary {
    pub fn from_samples(samples: &[f64]) -> Self {
        if samples.is_empty() {
            return Self {
                mean: 0.0,
                std: 0.0,
                min: 0.0,
                p50: 0.0,
                p95: 0.0,
                p99: 0.0,
                max: 0.0,
            };
        }
        let n = samples.len();
        let mean = samples.iter().sum::<f64>() / n as f64;
        let std = if n > 1 {
            let var = samples
                .iter()
                .map(|&x| (x - mean) * (x - mean))
                .sum::<f64>()
                / (n - 1) as f64;
            var.sqrt()
        } else {
            0.0
        };
        let mut sorted = samples.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let pct = |p: f64| -> f64 {
            if sorted.len() == 1 {
                return sorted[0];
            }
            let pos = (p / 100.0) * (sorted.len() - 1) as f64;
            let lo = pos.floor() as usize;
            let hi = (lo + 1).min(sorted.len() - 1);
            let frac = pos - lo as f64;
            sorted[lo] * (1.0 - frac) + sorted[hi] * frac
        };
        Self {
            mean,
            std,
            min: sorted[0],
            p50: pct(50.0),
            p95: pct(95.0),
            p99: pct(99.0),
            max: sorted[sorted.len() - 1],
        }
    }

    pub fn to_json(&self) -> JsonValue {
        JsonValue::object([
            ("mean", JsonValue::Number(self.mean)),
            ("std", JsonValue::Number(self.std)),
            ("min", JsonValue::Number(self.min)),
            ("p50", JsonValue::Number(self.p50)),
            ("p95", JsonValue::Number(self.p95)),
            ("p99", JsonValue::Number(self.p99)),
            ("max", JsonValue::Number(self.max)),
        ])
    }
}

/// Tổng hợp kết quả nhiều lượt benchmark cùng thống kê độ trễ `TTFT`/`TPOT`.
#[derive(Debug, Clone)]
pub struct BenchSummary {
    pub runs: Vec<BenchResult>,
    pub prefill_tok_s: StatSummary,
    pub decode_tok_s: StatSummary,
    pub ttft_ms: StatSummary,
    pub tpot_ms: StatSummary,
}

impl BenchSummary {
    /// Trả về 1 `BenchResult` đại diện (trung bình các lượt) để tương thích CSV 1 dòng.
    pub fn representative(&self) -> BenchResult {
        let mut rep = self.runs[0].clone();
        let n = self.runs.len().max(1) as f64;
        rep.prefill_s = self.runs.iter().map(|r| r.prefill_s).sum::<f64>() / n;
        rep.decode_s = self.runs.iter().map(|r| r.decode_s).sum::<f64>() / n;
        rep.first_tok_s = self.runs.iter().map(|r| r.first_tok_s).sum::<f64>() / n;
        rep
    }

    pub fn format_report(&self) -> String {
        let rep = self.representative();
        let mb = 1024.0 * 1024.0;
        let rss = match rep.rss_peak_bytes {
            Some(b) => format!("{:.0} MB", b as f64 / mb),
            None => "N/A".to_string(),
        };
        let kv_mb = rep.kv_bytes as f64 / mb;
        if self.runs.len() <= 1 {
            format!(
                "{}\nlatency:   ttft={:.1} ms | tpot={:.2} ms (p50={:.2}, p95={:.2}, p99={:.2})",
                rep.format_report(),
                self.ttft_ms.mean,
                self.tpot_ms.mean,
                self.tpot_ms.p50,
                self.tpot_ms.p95,
                self.tpot_ms.p99,
            )
        } else {
            format!(
                "runtime:   threads={} kernel={} dtype={} kv={} runs={}\n\
                 prefill:   {:.1} ± {:.1} tok/s (p50={:.1}, min={:.1}, max={:.1})\n\
                 decode:    {:.1} ± {:.1} tok/s (p50={:.1}, min={:.1}, max={:.1})\n\
                 ttft:      {:.1} ± {:.1} ms (p50={:.1}, p95={:.1}, p99={:.1})\n\
                 tpot:      {:.2} ± {:.2} ms (p50={:.2}, p95={:.2}, p99={:.2})\n\
                 rss peak:  {rss}\n\
                 kv cache:  {kv_mb:.1} MB",
                rep.threads,
                rep.backend_label,
                rep.dtype,
                rep.kv_type.name(),
                self.runs.len(),
                self.prefill_tok_s.mean,
                self.prefill_tok_s.std,
                self.prefill_tok_s.p50,
                self.prefill_tok_s.min,
                self.prefill_tok_s.max,
                self.decode_tok_s.mean,
                self.decode_tok_s.std,
                self.decode_tok_s.p50,
                self.decode_tok_s.min,
                self.decode_tok_s.max,
                self.ttft_ms.mean,
                self.ttft_ms.std,
                self.ttft_ms.p50,
                self.ttft_ms.p95,
                self.ttft_ms.p99,
                self.tpot_ms.mean,
                self.tpot_ms.std,
                self.tpot_ms.p50,
                self.tpot_ms.p95,
                self.tpot_ms.p99,
            )
        }
    }

    pub fn to_json(&self, model_name: &str) -> JsonValue {
        let rep = self.representative();
        let mb = 1024.0 * 1024.0;
        let rss_val = match rep.rss_peak_bytes {
            Some(b) => JsonValue::Number(b as f64 / mb),
            None => JsonValue::Null,
        };
        let raw_runs: Vec<JsonValue> = self
            .runs
            .iter()
            .map(|r| {
                JsonValue::object([
                    ("prefill_s", JsonValue::Number(r.prefill_s)),
                    ("decode_s", JsonValue::Number(r.decode_s)),
                    ("first_tok_s", JsonValue::Number(r.first_tok_s)),
                    ("prefill_tok_s", JsonValue::Number(r.prefill_tok_s())),
                    ("decode_tok_s", JsonValue::Number(r.decode_tok_s())),
                ])
            })
            .collect();
        JsonValue::object([
            ("timestamp", JsonValue::String(utc_timestamp_iso8601())),
            ("git_sha", JsonValue::String(current_git_sha())),
            ("version", JsonValue::String(crate::VERSION.to_string())),
            ("model", JsonValue::String(model_name.to_string())),
            ("dtype", JsonValue::String(rep.dtype)),
            ("backend", JsonValue::String(rep.backend_label)),
            ("kv_type", JsonValue::String(rep.kv_type.name().to_string())),
            ("threads", JsonValue::Number(rep.threads as f64)),
            ("n_prompt", JsonValue::Number(rep.n_prompt as f64)),
            ("n_gen", JsonValue::Number(rep.n_gen as f64)),
            ("runs", JsonValue::Number(self.runs.len() as f64)),
            ("load_ms", JsonValue::Number(rep.load_ms)),
            ("rss_mb", rss_val),
            ("kv_mb", JsonValue::Number(rep.kv_bytes as f64 / mb)),
            ("prefill_tok_s", self.prefill_tok_s.to_json()),
            ("decode_tok_s", self.decode_tok_s.to_json()),
            ("ttft_ms", self.ttft_ms.to_json()),
            ("tpot_ms", self.tpot_ms.to_json()),
            ("raw_runs", JsonValue::Array(raw_runs)),
        ])
    }
}

/// Ghi báo cáo benchmark JSON (UTF-8 không BOM) để tái lập và so sánh hồi quy.
pub fn write_bench_json(
    path: impl AsRef<Path>,
    model_name: &str,
    summary: &BenchSummary,
) -> Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|source| AppError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }
    }
    let body = summary.to_json(model_name).to_json_string();
    std::fs::write(path, body.as_bytes()).map_err(|source| AppError::Io {
        path: path.display().to_string(),
        source,
    })
}

/// Kết quả đo hiệu năng.
#[derive(Debug, Clone)]
pub struct BenchResult {
    pub n_prompt: usize,
    pub n_gen: usize,
    pub ctx: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    pub first_tok_s: f64,
    pub rss_peak_bytes: Option<u64>,
    pub kv_bytes: usize,
    pub kv_type: KvType,
    pub threads: usize,
    pub kernel: KernelKind,
    pub backend_label: String,
    pub load_ms: f64,
    pub dtype: String,
}

impl BenchResult {
    pub fn prefill_tok_s(&self) -> f64 {
        self.n_prompt as f64 / self.prefill_s.max(1e-9)
    }

    pub fn decode_tok_s(&self) -> f64 {
        self.n_gen as f64 / self.decode_s.max(1e-9)
    }

    /// Định dạng báo cáo theo spec §12.3.
    pub fn format_report(&self) -> String {
        let mb = 1024.0 * 1024.0;
        let rss = match self.rss_peak_bytes {
            Some(b) => format!("{:.0} MB", b as f64 / mb),
            None => "N/A".to_string(),
        };
        let kv_mb = self.kv_bytes as f64 / mb;
        format!(
            "runtime:   threads={} kernel={} dtype={} kv={}\n\
             prefill:   {:>4} tok in {:.2} s  ->  {:>6.1} tok/s\n\
             decode:    {:>4} tok in {:.2} s  ->  {:>6.1} tok/s\n\
             first tok: {:.2} s\n\
             rss peak:  {rss}\n\
             kv cache:  {kv_mb:.1} MB",
            self.threads,
            self.backend_label,
            self.dtype,
            self.kv_type.name(),
            self.n_prompt,
            self.prefill_s,
            self.prefill_tok_s(),
            self.n_gen,
            self.decode_s,
            self.decode_tok_s(),
            self.first_tok_s,
        )
    }

    /// Định dạng một dòng CSV theo `docs/B-v1-spec.md §12.2`.
    pub fn format_csv_row(&self, timestamp: &str, git_sha: &str, model_name: &str) -> String {
        let mb = 1024.0 * 1024.0;
        let rss_mb = match self.rss_peak_bytes {
            Some(b) => format!("{:.1}", b as f64 / mb),
            None => "N/A".to_string(),
        };
        let kv_mb = self.kv_bytes as f64 / mb;
        format!(
            "{},{},{},{},{},{},{},{},{:.1},{:.2},{:.2},{:.3},{},{:.1}",
            csv_cell(timestamp),
            csv_cell(git_sha),
            csv_cell(model_name),
            csv_cell(&self.dtype),
            self.threads,
            csv_cell(&self.backend_label),
            self.n_prompt,
            self.n_gen,
            self.load_ms,
            self.prefill_tok_s(),
            self.decode_tok_s(),
            self.first_tok_s,
            rss_mb,
            kv_mb
        )
    }
}

fn csv_cell(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn infer_model_dtype(model: &Model<'_>, explicit: &str, kv_type: KvType) -> String {
    let base = if !explicit.is_empty() {
        explicit.to_string()
    } else {
        // Kiểm tra nhãn dtype dựa trên các tensor compute chính (tính cả trường hợp fallback non-256).
        let has_q4k = model.w.layers.iter().any(|l| {
            l.attn_q.ty == crate::gguf::GgmlType::Q4_K
                || l.ffn_down.ty == crate::gguf::GgmlType::Q4_K
        });
        let has_q6k = model.w.layers.iter().any(|l| {
            l.ffn_down.ty == crate::gguf::GgmlType::Q6_K
                || l.attn_v.ty == crate::gguf::GgmlType::Q6_K
                || l.attn_q.ty == crate::gguf::GgmlType::Q6_K
        });
        let has_q4_0 = model.w.layers.iter().any(|l| {
            l.attn_q.ty == crate::gguf::GgmlType::Q4_0
                || l.ffn_down.ty == crate::gguf::GgmlType::Q4_0
        });
        let has_q5_0 = model.w.layers.iter().any(|l| {
            l.attn_q.ty == crate::gguf::GgmlType::Q5_0
                || l.ffn_down.ty == crate::gguf::GgmlType::Q5_0
        });
        let has_iq4_nl = model.w.layers.iter().any(|l| {
            l.attn_q.ty == crate::gguf::GgmlType::Iq4Nl
                || l.ffn_down.ty == crate::gguf::GgmlType::Iq4Nl
        });
        if (has_q4k || has_q4_0) && has_q6k && !has_q5_0 && !has_iq4_nl {
            "q4_k_m".to_string()
        } else if (has_q4k || has_q4_0 || has_q5_0 || has_iq4_nl) && has_q6k {
            "mixed".to_string()
        } else if has_q6k {
            "q6_k".to_string()
        } else if has_q4k {
            "q4_k".to_string()
        } else if has_q5_0 {
            "q5_0".to_string()
        } else if has_iq4_nl {
            "iq4_nl".to_string()
        } else {
            model
                .w
                .layers
                .first()
                .map(|l| l.attn_q.ty.name().to_string())
                .unwrap_or_else(|| model.w.token_embd.ty.name().to_string())
        }
    };
    match kv_type {
        KvType::F32 => base,
        other => format!("{base}+kv_{}", other.name()),
    }
}

/// Chạy benchmark 1 lượt trên `model` và `bpe`.
pub fn run_bench(model: &Model<'_>, bpe: &Bpe, cfg: &BenchConfig) -> Result<BenchResult> {
    let mut single = cfg.clone();
    single.runs = 1;
    let summary = run_bench_multi(model, bpe, &single)?;
    Ok(summary.runs.into_iter().next().expect("ít nhất 1 lượt đo"))
}

/// Chạy benchmark lặp `cfg.runs` lượt (kèm warmup) và trả về thống kê `mean ± std` + `p50/p95/p99`.
pub fn run_bench_multi(model: &Model<'_>, bpe: &Bpe, cfg: &BenchConfig) -> Result<BenchSummary> {
    let n_prompt = cfg.n_prompt.max(1);
    let n_gen = cfg.n_gen;
    let n_runs = cfg.runs.max(1);
    let need = match cfg.kv_mode {
        KvMode::Strict => n_prompt + n_gen + 1,
        KvMode::Shift { sink_tokens } => sink_tokens + 2,
    };
    let ctx = cfg
        .ctx_size
        .unwrap_or_else(|| model.cfg.n_ctx.min(DEFAULT_CTX_CAP));
    if ctx == 0 {
        return Err(AppError::InvalidInput("ctx phải lớn hơn 0".into()));
    }
    if ctx > model.cfg.n_ctx {
        return Err(AppError::ContextOverflow {
            pos: ctx,
            ctx: model.cfg.n_ctx,
        });
    }
    if need > ctx {
        return Err(AppError::ContextOverflow { pos: need, ctx });
    }

    let prompt_token = bpe.bos;
    let prompt = vec![prompt_token; n_prompt];

    let mut session = Session::with_options(
        model,
        ctx,
        SessionOptions {
            threads: cfg.threads,
            kernel: cfg.kernel,
            rope_layout: cfg.rope_layout,
            kv_type: cfg.kv_type,
            kv_mode: cfg.kv_mode,
            prefill_batch: cfg.prefill_batch,
            pin_threads: cfg.pin_threads,
            large_pages: cfg.large_pages,
            device: cfg.device,
            gpu_backend: cfg.gpu_backend,
            gpu_offload: cfg.gpu_offload,
            gpu_min_prompt: cfg.gpu_min_prompt,
            gpu_prefill_chunk: cfg.gpu_prefill_chunk,
            gpu_adapter: cfg.gpu_adapter.clone(),
            no_repack: cfg.no_repack,
            repack_width: cfg.repack_width,
            kvbits_path: cfg.kvbits_path.clone(),
            kvbits: None,
        },
    )?;

    // Warm up GPU P0 clocks (~100 ms), cuBLASLt heuristics, and CUDA Graph capture
    // before timing (fair steady-state comparison with `llama-bench`).
    let backend_label = session.backend_label();
    let is_gpu = backend_label.contains("cuda")
        || backend_label.contains("vulkan")
        || backend_label.contains("wgpu");
    let warmup_n = cfg.warmup_runs.unwrap_or(usize::from(is_gpu));
    if warmup_n > 0 && ctx >= 20 {
        let max_w = ctx.saturating_sub(17).max(1);
        let w_len = n_prompt.clamp(1, 256).min(max_w);
        for _ in 0..warmup_n {
            let mut ws = Sampler::new(model.cfg.vocab, SamplerConfig::greedy());
            let _ = session.prefill(&prompt[..w_len])?;
            for _ in 0..16.min(n_gen) {
                let _ = session.step_sample(prompt_token, &mut ws, &[], None, false)?;
            }
            session.reset();
        }
    }

    let dtype_label = infer_model_dtype(model, &cfg.dtype, cfg.kv_type);
    let threads = session.threads();
    let kernel_kind = session.kernel_kind();
    let kv_bytes = session.kv_bytes();

    let mut runs: Vec<BenchResult> = Vec::with_capacity(n_runs);
    let mut prefill_rates: Vec<f64> = Vec::with_capacity(n_runs);
    let mut decode_rates: Vec<f64> = Vec::with_capacity(n_runs);
    let mut ttft_samples: Vec<f64> = Vec::with_capacity(n_runs);
    let mut all_tpot_ms: Vec<f64> = Vec::with_capacity(n_runs * n_gen.max(1));

    for _ in 0..n_runs {
        session.reset();
        let mut sampler = Sampler::new(model.cfg.vocab, SamplerConfig::greedy());

        let t0 = Instant::now();
        let logits = session.prefill(&prompt)?;
        let prefill_s = t0.elapsed().as_secs_f64();

        let mut next = sampler.sample(logits, &[]);
        let first_tok_s = t0.elapsed().as_secs_f64();

        let t1 = Instant::now();
        let mut generated = 0usize;
        let mut recent: Vec<u32> = Vec::with_capacity(n_gen);
        for _ in 0..n_gen {
            if bpe.is_stop(next) {
                next = prompt_token;
            }
            recent.push(next);
            let ts = Instant::now();
            next = session.step_sample(next, &mut sampler, &recent, None, false)?;
            all_tpot_ms.push(ts.elapsed().as_secs_f64() * 1e3);
            generated += 1;
        }
        let decode_s = t1.elapsed().as_secs_f64();

        let r = BenchResult {
            n_prompt,
            n_gen: generated,
            ctx,
            prefill_s,
            decode_s,
            first_tok_s,
            rss_peak_bytes: rss_peak_bytes(),
            kv_bytes,
            kv_type: cfg.kv_type,
            threads,
            kernel: kernel_kind,
            backend_label: backend_label.clone(),
            load_ms: cfg.load_ms,
            dtype: dtype_label.clone(),
        };
        prefill_rates.push(r.prefill_tok_s());
        decode_rates.push(r.decode_tok_s());
        ttft_samples.push(r.first_tok_s * 1e3);
        runs.push(r);
    }

    Ok(BenchSummary {
        runs,
        prefill_tok_s: StatSummary::from_samples(&prefill_rates),
        decode_tok_s: StatSummary::from_samples(&decode_rates),
        ttft_ms: StatSummary::from_samples(&ttft_samples),
        tpot_ms: StatSummary::from_samples(&all_tpot_ms),
    })
}

/// Nối 1 dòng kết quả vào file CSV (`docs/B-v1-spec.md §12.2`), tự ghi header nếu file mới.
pub fn append_csv(path: impl AsRef<Path>, model_name: &str, res: &BenchResult) -> Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|source| AppError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }
    }

    let need_header = match std::fs::metadata(path) {
        Ok(m) => m.len() == 0,
        Err(_) => true,
    };

    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|source| AppError::Io {
            path: path.display().to_string(),
            source,
        })?;

    if need_header {
        writeln!(file, "{CSV_HEADER}").map_err(|source| AppError::Io {
            path: path.display().to_string(),
            source,
        })?;
    }

    let ts = utc_timestamp_iso8601();
    let sha = current_git_sha();
    let row = res.format_csv_row(&ts, &sha, model_name);
    writeln!(file, "{row}").map_err(|source| AppError::Io {
        path: path.display().to_string(),
        source,
    })?;
    Ok(())
}

fn current_git_sha() -> String {
    let Ok(out) = std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
    else {
        return "unknown".into();
    };
    if !out.status.success() {
        return "unknown".into();
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() {
        "unknown".into()
    } else {
        s
    }
}

fn utc_timestamp_iso8601() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let min = (rem % 3_600) / 60;
    let sec = rem % 60;

    // Thuật toán Howard Hinnant đổi ngày từ 1970-01-01 sang (năm, tháng, ngày).
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);

    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

/// Đọc RSS đỉnh (byte) của tiến trình hiện tại nếu hệ điều hành hỗ trợ.
pub fn rss_peak_bytes() -> Option<u64> {
    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }

        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn K32GetProcessMemoryInfo(
                process: *mut core::ffi::c_void,
                ppsmemcounters: *mut ProcessMemoryCounters,
                cb: u32,
            ) -> i32;
        }

        let mut pmc = ProcessMemoryCounters {
            cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
            page_fault_count: 0,
            peak_working_set_size: 0,
            working_set_size: 0,
            quota_peak_paged_pool_usage: 0,
            quota_paged_pool_usage: 0,
            quota_peak_non_paged_pool_usage: 0,
            quota_non_paged_pool_usage: 0,
            pagefile_usage: 0,
            peak_pagefile_usage: 0,
        };
        // SAFETY: `GetCurrentProcess` trả pseudo-handle hợp lệ cho tiến trình hiện tại,
        // `pmc` được khởi tạo đầy đủ với `cb` khớp kích thước struct `ProcessMemoryCounters`.
        let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) };
        if ok != 0 {
            return Some(pmc.peak_working_set_size as u64);
        }
        None
    }

    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(kb * 1024);
            }
        }
        None
    }

    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_includes_all_spec_fields() {
        let r = BenchResult {
            n_prompt: 512,
            n_gen: 128,
            ctx: 2048,
            prefill_s: 2.0,
            decode_s: 4.0,
            first_tok_s: 2.03,
            rss_peak_bytes: Some(812 * 1024 * 1024),
            kv_bytes: 235 * 1024 * 1024,
            kv_type: KvType::F32,
            threads: 4,
            kernel: KernelKind::Avx2,
            backend_label: "avx2".into(),
            load_ms: 42.5,
            dtype: "q4_0".into(),
        };
        let txt = r.format_report();
        assert!(txt.contains("prefill:"));
        assert!(txt.contains("decode:"));
        assert!(txt.contains("first tok:"));
        assert!(txt.contains("rss peak:  812 MB"));
        assert!(txt.contains("kv cache:  235.0 MB"));

        let csv_path = std::env::temp_dir().join(format!("mmq_bench_{}.csv", std::process::id()));
        let _ = std::fs::remove_file(&csv_path);
        append_csv(&csv_path, "qwen3-0.6b.gguf", &r).unwrap();
        append_csv(&csv_path, "qwen3-0.6b.gguf", &r).unwrap();
        let content = std::fs::read_to_string(&csv_path).unwrap();
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0], CSV_HEADER);
        assert!(lines[1].contains("qwen3-0.6b.gguf,q4_0,4,avx2,512,128,42.5,256.00,32.00"));
        let _ = std::fs::remove_file(&csv_path);
    }

    #[test]
    fn stat_summary_computes_percentiles_and_std() {
        let s = StatSummary::from_samples(&[10.0, 20.0, 30.0, 40.0, 50.0]);
        assert!((s.mean - 30.0).abs() < 1e-9);
        assert!(s.std > 15.0 && s.std < 16.5);
        assert_eq!(s.min, 10.0);
        assert_eq!(s.p50, 30.0);
        assert!(s.p95 >= 45.0 && s.p95 <= 50.0);
        assert!(s.p99 >= s.p95 && s.p99 <= 50.0);
        assert_eq!(s.max, 50.0);
        let empty = StatSummary::from_samples(&[]);
        assert_eq!(empty.mean, 0.0);
    }
}
