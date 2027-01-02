//! Utility subcommands: `selftest`, `ppl`, `parity`, `profile-kernels`, `quantize`.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use acme_engine::gpu_config::{DeviceMode, GpuBackend, GpuOffload};
use acme_engine::json::JsonValue;
use acme_engine::kv_cache::KvType;
use acme_engine::ops::{KernelKind, RopeLayout};
use acme_engine::profile_kernels::{profile_kernels, ProfileKernelsConfig};
use acme_engine::quantize::{quantize_gguf, QuantType, QuantizeOptions};
use acme_engine::{AppError, Result, Session, SessionOptions};

use super::options::Options;
use super::{human_bytes, human_count, load_model, pick_ctx};

pub fn cmd_selftest(opts: &Options) -> Result<ExitCode> {
    let profile = opts.profile.as_deref().unwrap_or("selftest");
    let out = opts.out.clone().unwrap_or_else(|| {
        if profile.eq_ignore_ascii_case("78m") {
            "parta-78m.gguf".to_string()
        } else {
            "selftest.gguf".to_string()
        }
    });

    let bytes = match profile.to_ascii_lowercase().as_str() {
        "selftest" => acme_engine::testkit::write_selftest_gguf(&out)?,
        "78m" => acme_engine::testkit::write_bench78m_gguf(&out)?,
        other => {
            return Err(AppError::Cli(format!(
                "--profile `{other}` không hợp lệ (chọn: selftest | 78m)"
            )));
        }
    };
    println!("đã ghi {out} ({} byte)", human_count(bytes as u64));
    println!("chạy tiếp: engine inspect --model {out}");
    Ok(ExitCode::SUCCESS)
}

pub fn cmd_ppl(opts: &Options) -> Result<ExitCode> {
    let model_path = opts.require_model()?;
    let text = match (opts.text.as_deref(), opts.text_file.as_deref()) {
        (Some(t), _) => t.to_string(),
        (None, Some(path)) => std::fs::read_to_string(path).map_err(|source| AppError::Io {
            path: path.to_string(),
            source,
        })?,
        (None, None) => {
            return Err(AppError::Cli("lệnh ppl cần --text hoặc --text-file".into()));
        }
    };
    let (model, bpe, load_ms) = load_model(
        model_path,
        !opts.no_prefetch,
        opts.want_repack_width(),
        opts.verbose,
    )?;
    let max_tokens = opts.max_new_tokens.unwrap_or(256).max(2);
    let mut ids = bpe.encode(&text);
    if ids.len() > max_tokens {
        ids.truncate(max_tokens);
    }
    if ids.len() < 2 {
        return Err(AppError::InvalidInput(
            "văn bản ppl cần tối thiểu 2 token sau mã hoá".into(),
        ));
    }
    let ctx = pick_ctx(&model.cfg, opts.ctx_size, ids.len())?;
    let mut sess = Session::with_options(&model, ctx, opts.session_options())?;
    let mut total_nll = 0.0f64;
    let steps = ids.len() - 1;
    for pos in 0..steps {
        let logits = sess.step(ids[pos])?;
        let next = ids[pos + 1] as usize;
        if next >= logits.len() {
            return Err(AppError::Tokenizer(format!(
                "token id {next} vượt vocab {}",
                logits.len()
            )));
        }
        let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum_exp: f64 = logits.iter().map(|&v| ((v as f64) - max_v).exp()).sum();
        let log_prob = ((logits[next] as f64) - max_v) - sum_exp.ln();
        total_nll -= log_prob;
    }
    let mean_nll = total_nll / steps as f64;
    let ppl = mean_nll.exp();
    println!("model      : {model_path}");
    println!(
        "ppl        : {ppl:.4} (nll={mean_nll:.5}, tokens={}/{}, backend={}, load={load_ms:.1} ms)",
        ids.len(),
        steps,
        sess.backend_label()
    );
    if let Some(out_path) = opts.json_out.as_deref() {
        let json = JsonValue::object([
            ("model", JsonValue::String(model_path.to_string())),
            ("tokens", JsonValue::Number(ids.len() as f64)),
            ("scored_steps", JsonValue::Number(steps as f64)),
            ("nll", JsonValue::Number(mean_nll)),
            ("ppl", JsonValue::Number(ppl)),
            (
                "backend",
                JsonValue::String(sess.backend_label().to_string()),
            ),
        ])
        .to_json_string();
        std::fs::write(out_path, json.as_bytes()).map_err(|source| AppError::Io {
            path: out_path.to_string(),
            source,
        })?;
    }
    Ok(ExitCode::SUCCESS)
}

pub fn cmd_parity(opts: &Options) -> Result<ExitCode> {
    use acme_engine::kvbits::KvBitsWeights;
    use acme_engine::parity::{run_parity_check, ParityConfig};

    let model_path = opts.require_model()?;
    let (model, bpe, load_ms) = load_model(
        model_path,
        !opts.no_prefetch,
        opts.want_repack_width(),
        opts.verbose,
    )?;

    let ref_kind = opts
        .parity_ref
        .as_deref()
        .unwrap_or("scalar")
        .trim()
        .to_ascii_lowercase();
    let cand_default = if cfg!(feature = "gpu-cuda") {
        "cuda"
    } else if cfg!(feature = "gpu-vulkan") {
        "vulkan"
    } else {
        "cpu"
    };
    let cand_kind = opts
        .parity_cand
        .as_deref()
        .unwrap_or(cand_default)
        .trim()
        .to_ascii_lowercase();

    let n_prompt = opts.n_prompt.unwrap_or(16).max(1);
    let decode_steps = opts.n_gen.unwrap_or(4);
    let prompt_tokens: Vec<u32> = if let Some(ref txt) = opts.prompt {
        let mut t = bpe.encode(txt);
        if t.is_empty() {
            t.push(1.min(model.cfg.vocab.saturating_sub(1) as u32));
        }
        t
    } else {
        (0..n_prompt)
            .map(|i| {
                (((i * 13 + 3) % model.cfg.vocab.max(1)) as u32)
                    .max(1 % model.cfg.vocab.max(1) as u32)
            })
            .collect()
    };

    let ctx = pick_ctx(
        &model.cfg,
        opts.ctx_size,
        prompt_tokens.len() + decode_steps + 4,
    )?;
    let kvbits = if opts.kv_type == KvType::KvBits {
        let kb_path = opts.kvbits_path.as_deref().ok_or_else(|| {
            AppError::Cli("parity với --kv-type kvbits cần kèm --kvbits <path.kvbits>".into())
        })?;
        Some(Arc::new(KvBitsWeights::load(
            Path::new(kb_path),
            &model.cfg,
        )?))
    } else {
        None
    };

    let rope_layout = if opts.llamacpp_layout {
        RopeLayout::Interleaved
    } else {
        RopeLayout::HalfSplit
    };

    let ref_kv_type = opts.ref_kv_type.unwrap_or_else(|| {
        if ref_kind == "cpu" {
            opts.kv_type
        } else {
            KvType::F32
        }
    });
    let ref_opts = match ref_kind.as_str() {
        "scalar" => SessionOptions {
            threads: Some(1),
            kernel: KernelKind::Scalar,
            kv_type: KvType::F32,
            no_repack: true,
            device: DeviceMode::Cpu,
            rope_layout,
            prefill_batch: opts.prefill_batch,
            ..Default::default()
        },
        "cpu" => SessionOptions {
            threads: opts.threads,
            kernel: opts.kernel,
            kv_type: ref_kv_type,
            no_repack: opts.no_repack,
            repack_width: opts.repack_width,
            device: DeviceMode::Cpu,
            rope_layout,
            prefill_batch: opts.prefill_batch,
            ..Default::default()
        },
        other => {
            return Err(AppError::Cli(format!(
                "--ref `{other}` không hợp lệ (chọn: scalar | cpu)"
            )));
        }
    };

    let cand_opts = match cand_kind.as_str() {
        "cpu" => SessionOptions {
            threads: opts.threads,
            kernel: opts.kernel,
            kv_type: opts.kv_type,
            no_repack: opts.no_repack,
            repack_width: opts.repack_width,
            device: DeviceMode::Cpu,
            rope_layout,
            prefill_batch: opts.prefill_batch,
            ..Default::default()
        },
        "cuda" => SessionOptions {
            threads: opts.threads,
            kernel: opts.kernel,
            kv_type: opts.kv_type,
            no_repack: opts.no_repack,
            device: DeviceMode::Gpu,
            gpu_backend: GpuBackend::Cuda,
            gpu_offload: GpuOffload::All,
            gpu_min_prompt: 1,
            gpu_prefill_chunk: opts.gpu_prefill_chunk,
            gpu_adapter: opts.gpu_adapter.clone(),
            rope_layout,
            prefill_batch: opts.prefill_batch,
            ..Default::default()
        },
        "vulkan" => SessionOptions {
            threads: opts.threads,
            kernel: opts.kernel,
            kv_type: opts.kv_type,
            no_repack: opts.no_repack,
            device: DeviceMode::Gpu,
            gpu_backend: GpuBackend::Vulkan,
            gpu_offload: GpuOffload::All,
            gpu_min_prompt: 1,
            gpu_prefill_chunk: opts.gpu_prefill_chunk,
            gpu_adapter: opts.gpu_adapter.clone(),
            rope_layout,
            prefill_batch: opts.prefill_batch,
            ..Default::default()
        },
        "wgpu" => SessionOptions {
            threads: opts.threads,
            kernel: opts.kernel,
            kv_type: opts.kv_type,
            no_repack: opts.no_repack,
            device: DeviceMode::Gpu,
            gpu_backend: GpuBackend::Wgpu,
            gpu_offload: GpuOffload::All,
            gpu_min_prompt: 1,
            gpu_prefill_chunk: opts.gpu_prefill_chunk,
            gpu_adapter: opts.gpu_adapter.clone(),
            rope_layout,
            prefill_batch: opts.prefill_batch,
            ..Default::default()
        },
        other => {
            return Err(AppError::Cli(format!(
                "--cand `{other}` không hợp lệ (chọn: cpu | cuda | vulkan | wgpu)"
            )));
        }
    };

    let report = run_parity_check(
        &model,
        &ParityConfig {
            ctx,
            prompt_tokens,
            decode_steps,
            cos_tol: opts.cos_tol.unwrap_or(1e-3),
            abs_tol: opts.abs_tol.unwrap_or(5e-2),
            ref_opts,
            cand_opts,
            kvbits,
        },
    )?;

    println!("model      : {model_path} (load={load_ms:.1} ms)");
    print!("{}", report.format_table());

    if let Some(out_path) = opts.json_out.as_deref() {
        let p = Path::new(out_path);
        if let Some(parent) = p.parent().filter(|par| !par.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|source| AppError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }
        std::fs::write(p, report.to_json_string().as_bytes()).map_err(|source| AppError::Io {
            path: out_path.to_string(),
            source,
        })?;
    }

    if report.passed {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::FAILURE)
    }
}

pub fn cmd_profile_kernels(opts: &Options) -> Result<ExitCode> {
    let model_path = opts.require_model()?;
    let report = profile_kernels(&ProfileKernelsConfig {
        model_path: PathBuf::from(model_path),
        device: opts.device,
        gpu_backend: opts.gpu_backend,
        gpu_adapter: opts.gpu_adapter.clone(),
        threads: opts.threads,
        kernel: opts.kernel,
        repack_width: opts.repack_width,
        iters: opts.profile_iters.unwrap_or(80),
        warmup: 12,
        include_f16: if opts.include_f16 { Some(true) } else { None },
    })?;
    let json_text = report.to_json_string();
    if let Some(out_path) = opts.out.as_deref() {
        let p = Path::new(out_path);
        if let Some(parent) = p.parent().filter(|par| !par.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent).map_err(|source| AppError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }
        std::fs::write(p, json_text.as_bytes()).map_err(|source| AppError::Io {
            path: out_path.to_string(),
            source,
        })?;
        println!(
            "profile     : {} ({}, {} nhóm, {} tensor, include_f16={}) -> {out_path}",
            report.model,
            report.backend,
            report.groups.len(),
            report.tensors.len(),
            report.include_f16
        );
        for (gname, g) in &report.groups {
            let summary = g
                .formats
                .iter()
                .map(|(f, m)| format!("{f}={:.1}us", m.latency_us))
                .collect::<Vec<_>>()
                .join(", ");
            println!("  {gname:<18} ({}x{}): {summary}", g.rows, g.cols);
        }
    } else {
        println!("{json_text}");
    }
    Ok(ExitCode::SUCCESS)
}

pub fn cmd_quantize(opts: &Options) -> Result<ExitCode> {
    let in_path = opts
        .in_path
        .as_deref()
        .ok_or_else(|| AppError::Cli("thiếu --in <src.gguf>".into()))?;
    let out_path = opts
        .out
        .as_deref()
        .ok_or_else(|| AppError::Cli("thiếu --out <dst.gguf>".into()))?;
    let plan_path = opts.plan_path.as_deref().map(PathBuf::from);
    let target = match opts.quant_type {
        Some(t) => t,
        None if plan_path.is_some() => QuantType::Q4_K_M,
        None => {
            return Err(AppError::Cli(
                "thiếu --type <q8_0|q4_0|q5_0|iq4_nl|q4_k|q4_k_m|q6_k> (hoặc --plan <plan.json>)"
                    .into(),
            ));
        }
    };

    let stats = quantize_gguf(&QuantizeOptions {
        in_path: PathBuf::from(in_path),
        out_path: PathBuf::from(out_path),
        target,
        embed_type: opts.embed_type,
        plan_path: plan_path.clone(),
        verify: opts.verify,
    })?;

    for w in &stats.warnings {
        eprintln!("cảnh báo: {w}");
    }
    let ratio = if stats.dst_bytes > 0 {
        stats.src_bytes as f64 / stats.dst_bytes as f64
    } else {
        0.0
    };
    println!(
        "quantize    : {} -> {} ({:.2}x)",
        human_bytes(stats.src_bytes),
        human_bytes(stats.dst_bytes),
        ratio
    );
    let dist = stats
        .dtype_counts
        .iter()
        .map(|(k, c)| format!("{k}={c}"))
        .collect::<Vec<_>>()
        .join(", ");
    let mode_label = if let Some(ref p) = plan_path {
        format!("plan({})", p.display())
    } else {
        target.name().to_string()
    };
    println!(
        "tensor      : {}/{} lượng tử hoá sang {} (fallback={}; [{dist}])",
        stats.quantized_tensors, stats.total_tensors, mode_label, stats.fallback_tensors,
    );
    println!("thời gian   : {:.1} ms", stats.elapsed_ms);
    if let Some(ref v) = stats.verify {
        println!(
            "verify      : OK ({} tensor, mean_cos={:.6}, worst={} cos={:.6}, max_mean_abs={:.6})",
            v.checked_tensors, v.mean_cosine, v.worst_tensor, v.worst_cosine, v.max_abs_mean
        );
    }
    Ok(ExitCode::SUCCESS)
}
