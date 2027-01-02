//! `bench` subcommand: single-run, multi-run statistical, and speculative benchmarks.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use acme_engine::bench::{
    append_csv, run_bench_multi, write_bench_json, BenchConfig, BenchResult, DEFAULT_BENCH_GEN,
    DEFAULT_BENCH_PROMPT,
};
use acme_engine::eagle3::{Eagle3Config, Eagle3Runner, Eagle3Weights};
use acme_engine::ops::RopeLayout;
use acme_engine::speculative::{
    check_vocab_compatibility, PromptLookupConfig, PromptLookupRunner, SpeculativeConfig,
    SpeculativeRunner,
};
use acme_engine::{AppError, Result, Sampler, SamplerConfig, Session};

use super::load_model;
use super::options::Options;

pub fn cmd_bench(opts: &Options) -> Result<ExitCode> {
    let path = opts.require_model()?;
    let (model, bpe, load_ms) = load_model(
        path,
        !opts.no_prefetch,
        opts.want_repack_width(),
        opts.verbose,
    )?;

    let spec_modes = usize::from(opts.draft_model.is_some())
        + usize::from(opts.draft_ngram.is_some())
        + usize::from(opts.eagle3.is_some());
    if spec_modes > 1 {
        return Err(AppError::Cli(
            "chỉ được chọn 1 trong 3: --draft-model, --draft-ngram hoặc --eagle3".into(),
        ));
    }

    if let Some(ref draft_path) = opts.draft_model {
        let (draft_model, draft_bpe, _) = load_model(
            draft_path,
            !opts.no_prefetch,
            opts.want_repack_width(),
            opts.verbose,
        )?;
        check_vocab_compatibility(&draft_bpe, &bpe)?;
        let n_prompt = opts.n_prompt.unwrap_or(DEFAULT_BENCH_PROMPT).max(1);
        let n_gen = opts.n_gen.unwrap_or(DEFAULT_BENCH_GEN).max(1);
        let ctx = opts
            .ctx_size
            .unwrap_or_else(|| (n_prompt + n_gen + 16).min(model.cfg.n_ctx));
        let mut target_sess = Session::with_options(&model, ctx, opts.session_options())?;
        let mut draft_sess = Session::with_options(&draft_model, ctx, opts.session_options())?;
        let prompt_ids: Vec<u32> = (0..n_prompt)
            .map(|i| ((i * 13 + 5) % model.cfg.vocab.max(1)) as u32)
            .collect();

        let t_prefill = Instant::now();
        if prompt_ids.len() > 1 {
            draft_sess.prefill(&prompt_ids[..prompt_ids.len() - 1])?;
            target_sess.prefill(&prompt_ids[..prompt_ids.len() - 1])?;
        }
        let prefill_s = t_prefill.elapsed().as_secs_f64();

        let mut sd = Sampler::new(draft_model.cfg.vocab, SamplerConfig::greedy());
        let mut st = Sampler::new(model.cfg.vocab, SamplerConfig::greedy());
        let mut runner = SpeculativeRunner::new(
            SpeculativeConfig {
                k_draft: opts.draft_tokens,
                adaptive: opts.draft_adaptive,
            },
            bpe.stop_token_ids(),
            model.cfg.vocab,
        )?;

        target_sess.reset();
        draft_sess.reset();
        let t_dec = Instant::now();
        let toks = runner.generate(
            &mut draft_sess,
            &mut target_sess,
            &bpe,
            &prompt_ids,
            n_gen,
            &mut sd,
            &mut st,
            None,
        )?;
        let total_s = t_dec.elapsed().as_secs_f64();
        let decode_s = (total_s - prefill_s).max(1e-6);
        let generated = toks.len().max(1);
        let dtype_str = model
            .w
            .layers
            .first()
            .map(|l| l.attn_q.ty.name())
            .unwrap_or("unknown");
        let res = BenchResult {
            n_prompt,
            n_gen: generated,
            ctx,
            prefill_s: prefill_s.max(1e-6),
            decode_s,
            first_tok_s: prefill_s,
            rss_peak_bytes: acme_engine::bench::rss_peak_bytes(),
            kv_bytes: target_sess.kv_bytes(),
            kv_type: opts.kv_type,
            threads: target_sess.threads(),
            kernel: opts.kernel,
            backend_label: format!(
                "spec_k{}+{}(acc={:.0}%)",
                runner.stats.current_k,
                target_sess.backend_label(),
                runner.stats.acceptance_rate() * 100.0
            ),
            load_ms,
            dtype: format!("{dtype_str}+spec"),
        };
        println!("model      : {path} (draft={draft_path})");
        println!("config     : {}", model.cfg.summary());
        println!(
            "speculative: drafted={} accepted={} accept_rate={:.1}% K={}",
            runner.stats.drafted,
            runner.stats.accepted,
            runner.stats.acceptance_rate() * 100.0,
            runner.stats.current_k
        );
        println!("{}", res.format_report());
        if let Some(csv_path) = opts.csv.as_deref() {
            let model_name = Path::new(path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(path);
            append_csv(csv_path, model_name, &res)?;
            println!("csv        : đã ghi -> {csv_path}");
        }
        return Ok(ExitCode::SUCCESS);
    }

    if let Some(ngram_n) = opts.draft_ngram {
        let n_gen = opts.n_gen.unwrap_or(DEFAULT_BENCH_GEN).max(1);
        let (prompt_ids, prompt_kind) = if let Some(ref ptxt) = opts.prompt {
            let mut ids = bpe.encode(ptxt);
            if ids.is_empty() {
                ids.push(bpe.bos);
            }
            (ids, "user")
        } else if let Some(ref tf) = opts.text_file {
            let raw = std::fs::read_to_string(tf).map_err(|source| AppError::Io {
                path: tf.clone(),
                source,
            })?;
            let mut ids = bpe.encode(&raw);
            if ids.is_empty() {
                ids.push(bpe.bos);
            }
            (ids, "text-file")
        } else {
            let target_len = opts.n_prompt.unwrap_or(DEFAULT_BENCH_PROMPT).max(16);
            let record = "{\"service\":\"acme-engine\",\"backend\":\"vulkan\",\"kv_type\":\"q8\",\"status\":\"ok\",\"note\":\"verified\"}\n";
            let prefix = "Repeat the following JSON records verbatim without changes:\n";
            let mut text = String::from(prefix);
            let mut approx = bpe.encode(&text);
            let rec_toks = bpe.encode(record);
            if rec_toks.len() >= 4 {
                while approx.len() < target_len {
                    let take = (target_len - approx.len()).min(rec_toks.len());
                    approx.extend_from_slice(&rec_toks[..take]);
                }
            } else {
                while approx.len() < target_len {
                    approx.push(bpe.bos);
                }
            }
            let _ = &mut text;
            (approx, "synthetic-repeat")
        };
        let n_prompt = prompt_ids.len();
        let ctx = opts
            .ctx_size
            .unwrap_or_else(|| (n_prompt + n_gen + 16).min(model.cfg.n_ctx));
        let mut target_sess = Session::with_options(&model, ctx, opts.session_options())?;
        let mut st = Sampler::new(model.cfg.vocab, SamplerConfig::greedy());
        let label = target_sess.backend_label();
        let is_gpu = label.contains("cuda") || label.contains("vulkan") || label.contains("wgpu");
        if is_gpu && ctx >= 20 && !prompt_ids.is_empty() {
            let max_w = ctx.saturating_sub(17).max(1);
            let w_len = prompt_ids.len().clamp(1, 256).min(max_w);
            let _ = target_sess.prefill(&prompt_ids[..w_len])?;
            for _ in 0..16.min(n_gen) {
                let _ = target_sess.step_sample(prompt_ids[0], &mut st, &[], None, false)?;
            }
            target_sess.reset();
            st = Sampler::new(model.cfg.vocab, SamplerConfig::greedy());
        }
        let t_prefill = Instant::now();
        if prompt_ids.len() > 1 {
            target_sess.prefill(&prompt_ids[..prompt_ids.len() - 1])?;
        }
        let prefill_s = t_prefill.elapsed().as_secs_f64();
        target_sess.reset();

        let mut runner = PromptLookupRunner::new(
            PromptLookupConfig {
                max_ngram: ngram_n,
                min_ngram: ngram_n.min(3),
                k_draft: opts.draft_tokens,
                adaptive: opts.draft_adaptive,
            },
            bpe.stop_token_ids(),
            model.cfg.vocab,
        )?;
        let t_dec = Instant::now();
        let toks = runner.generate(&mut target_sess, &bpe, &prompt_ids, n_gen, &mut st, None)?;
        let total_s = t_dec.elapsed().as_secs_f64();
        let decode_s = (total_s - prefill_s).max(1e-6);
        let generated = toks.len().max(1);
        let dtype_str = model
            .w
            .layers
            .first()
            .map(|l| l.attn_q.ty.name())
            .unwrap_or("unknown");
        let res = BenchResult {
            n_prompt,
            n_gen: generated,
            ctx,
            prefill_s: prefill_s.max(1e-6),
            decode_s,
            first_tok_s: prefill_s,
            rss_peak_bytes: acme_engine::bench::rss_peak_bytes(),
            kv_bytes: target_sess.kv_bytes(),
            kv_type: opts.kv_type,
            threads: target_sess.threads(),
            kernel: opts.kernel,
            backend_label: format!(
                "ngram{ngram_n}_k{}+{}(acc={:.0}%)",
                runner.stats.current_k,
                target_sess.backend_label(),
                runner.stats.acceptance_rate() * 100.0
            ),
            load_ms,
            dtype: format!("{dtype_str}+ngram"),
        };
        println!("model      : {path} (prompt={prompt_kind}, ngram={ngram_n})");
        println!("config     : {}", model.cfg.summary());
        println!(
            "speculative: hits={} misses={} drafted={} accepted={} accept_rate={:.1}% K={}",
            runner.stats.lookup_hits,
            runner.stats.lookup_misses,
            runner.stats.drafted,
            runner.stats.accepted,
            runner.stats.acceptance_rate() * 100.0,
            runner.stats.current_k
        );
        println!("{}", res.format_report());
        if let Some(csv_path) = opts.csv.as_deref() {
            let model_name = Path::new(path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(path);
            append_csv(csv_path, model_name, &res)?;
            println!("csv        : đã ghi -> {csv_path}");
        }
        return Ok(ExitCode::SUCCESS);
    }

    if let Some(ref e3_path) = opts.eagle3 {
        let e3_load_t = Instant::now();
        let e3_weights = Eagle3Weights::load(Path::new(e3_path), &model.cfg)?;
        let e3_load_ms = e3_load_t.elapsed().as_secs_f64() * 1e3;
        let n_gen = opts.n_gen.unwrap_or(DEFAULT_BENCH_GEN).max(1);
        let prompt_ids = if let Some(ref ptxt) = opts.prompt {
            let mut ids = bpe.encode(ptxt);
            if ids.is_empty() {
                ids.push(bpe.bos);
            }
            ids
        } else {
            let n_prompt = opts.n_prompt.unwrap_or(DEFAULT_BENCH_PROMPT).max(1);
            (0..n_prompt)
                .map(|i| (((i * 13 + 5) % model.cfg.vocab.max(1)) as u32).max(1))
                .collect()
        };
        let n_prompt = prompt_ids.len();
        let ctx = opts
            .ctx_size
            .unwrap_or_else(|| (n_prompt + n_gen + 16).min(model.cfg.n_ctx));
        let mut target_sess = Session::with_options(&model, ctx, opts.session_options())?;
        let t_prefill = Instant::now();
        let _ = target_sess.prefill_with_features(&prompt_ids, e3_weights.tap_layers)?;
        let prefill_s = t_prefill.elapsed().as_secs_f64();
        target_sess.reset();

        let mut sd = Sampler::new(e3_weights.draft_vocab, SamplerConfig::greedy());
        let mut st = Sampler::new(model.cfg.vocab, SamplerConfig::greedy());
        let mut runner = Eagle3Runner::new(
            Eagle3Config {
                k_draft: opts.draft_tokens,
                adaptive: opts.draft_adaptive,
            },
            bpe.stop_token_ids(),
            model.cfg.vocab,
            e3_weights.draft_vocab,
        )?;
        let t_dec = Instant::now();
        let toks = runner.generate(
            &mut target_sess,
            &e3_weights,
            &bpe,
            &prompt_ids,
            n_gen,
            &mut sd,
            &mut st,
            None,
        )?;
        let total_s = t_dec.elapsed().as_secs_f64();
        let decode_s = (total_s - prefill_s).max(1e-6);
        let generated = toks.len().max(1);
        let dtype_str = model
            .w
            .layers
            .first()
            .map(|l| l.attn_q.ty.name())
            .unwrap_or("unknown");
        let res = BenchResult {
            n_prompt,
            n_gen: generated,
            ctx,
            prefill_s: prefill_s.max(1e-6),
            decode_s,
            first_tok_s: prefill_s,
            rss_peak_bytes: acme_engine::bench::rss_peak_bytes(),
            kv_bytes: target_sess.kv_bytes(),
            kv_type: opts.kv_type,
            threads: target_sess.threads(),
            kernel: opts.kernel,
            backend_label: format!(
                "eagle3_k{}+{}(acc={:.0}%)",
                runner.stats.current_k,
                target_sess.backend_label(),
                runner.stats.acceptance_rate() * 100.0
            ),
            load_ms: load_ms + e3_load_ms,
            dtype: format!("{dtype_str}+eagle3"),
        };
        println!("model      : {path} (eagle3={e3_path}, load={e3_load_ms:.1} ms)");
        println!("config     : {}", model.cfg.summary());
        println!(
            "speculative: drafted={} accepted={} accept_rate={:.1}% K={}",
            runner.stats.drafted,
            runner.stats.accepted,
            runner.stats.acceptance_rate() * 100.0,
            runner.stats.current_k
        );
        println!("{}", res.format_report());
        if let Some(csv_path) = opts.csv.as_deref() {
            let model_name = Path::new(path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(path);
            append_csv(csv_path, model_name, &res)?;
            println!("csv        : đã ghi -> {csv_path}");
        }
        return Ok(ExitCode::SUCCESS);
    }

    let cfg = BenchConfig {
        n_prompt: opts.n_prompt.unwrap_or(DEFAULT_BENCH_PROMPT).max(1),
        n_gen: opts.n_gen.unwrap_or(DEFAULT_BENCH_GEN),
        ctx_size: opts.ctx_size,
        threads: opts.threads,
        kernel: opts.kernel,
        rope_layout: if opts.llamacpp_layout {
            RopeLayout::Interleaved
        } else {
            RopeLayout::HalfSplit
        },
        kv_type: opts.kv_type,
        kv_mode: opts.kv_mode(),
        prefill_batch: opts.prefill_batch,
        pin_threads: opts.pin_threads,
        large_pages: opts.large_pages,
        device: opts.device,
        gpu_backend: opts.gpu_backend,
        gpu_offload: opts.gpu_offload,
        gpu_min_prompt: opts.gpu_min_prompt,
        gpu_prefill_chunk: opts.gpu_prefill_chunk,
        gpu_adapter: opts.gpu_adapter.clone(),
        no_repack: opts.no_repack,
        repack_width: opts.repack_width,
        kvbits_path: opts.kvbits_path.as_deref().map(PathBuf::from),
        runs: opts.runs,
        warmup_runs: opts.warmup,
        load_ms,
        dtype: String::new(),
    };
    let summary = run_bench_multi(&model, &bpe, &cfg)?;
    let model_name = Path::new(path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(path);

    println!("model      : {path}");
    println!("config     : {}", model.cfg.summary());
    println!("load       : {:.1} ms", load_ms);
    println!("{}", summary.format_report());
    if let Some(csv_path) = opts.csv.as_deref() {
        let rep = summary.representative();
        append_csv(csv_path, model_name, &rep)?;
        println!("csv        : đã ghi -> {csv_path}");
    }
    if let Some(json_path) = opts.json_out.as_deref() {
        write_bench_json(json_path, model_name, &summary)?;
        println!("json       : đã ghi -> {json_path}");
    }
    Ok(ExitCode::SUCCESS)
}
