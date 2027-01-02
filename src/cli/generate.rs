//! Interactive & serving subcommands: `generate`, `chat`, `serve`.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use acme_engine::eagle3::{Eagle3Config, Eagle3Runner, Eagle3Weights};
use acme_engine::grammar::{CompiledGrammar, GrammarMatcher, VocabTrie};
use acme_engine::kv_cache::KvMode;
use acme_engine::server::scheduler::DEFAULT_SERVER_CTX;
use acme_engine::server::{start_server, ServerConfig};
use acme_engine::speculative::{
    check_vocab_compatibility, PromptLookupConfig, PromptLookupRunner, SpeculativeConfig,
    SpeculativeRunner,
};
use acme_engine::tokenizer::{Bpe, Message, Template};
use acme_engine::{AppError, Result, Sampler, Session, VERSION};

use super::options::Options;
use super::{
    encode_chat, load_cli_grammar, load_model, pick_ctx, write_logits_f32, DEFAULT_CHAT_RESERVE,
    DEFAULT_MAX_NEW_TOKENS, DEFAULT_REPEAT_LAST_N, DEFAULT_SEED,
};

pub fn cmd_generate(opts: &Options) -> Result<ExitCode> {
    let path = opts.require_model()?;
    let prompt = opts
        .prompt
        .as_deref()
        .ok_or_else(|| AppError::Cli("thiếu --prompt".into()))?;
    let max_new_tokens = opts.max_new_tokens.unwrap_or(DEFAULT_MAX_NEW_TOKENS);

    let (model, bpe, _) = load_model(
        path,
        !opts.no_prefetch,
        opts.want_repack_width(),
        opts.verbose,
    )?;

    let template = opts.template.resolve(bpe.detected_template());
    let ids = if template == Template::None {
        let mut raw = bpe.encode(prompt);
        if raw.is_empty() {
            raw.push(bpe.bos);
        }
        raw
    } else {
        let mut msgs = Vec::new();
        if let Some(sys) = opts.system.as_deref().filter(|s| !s.is_empty()) {
            msgs.push(Message::system(sys));
        }
        msgs.push(Message::user(prompt));
        encode_chat(&bpe, &msgs, template, true)
    };

    let need = match opts.kv_mode() {
        KvMode::Strict => ids.len() + max_new_tokens,
        KvMode::Shift { sink_tokens } => sink_tokens + 2,
    };
    let ctx = pick_ctx(&model.cfg, opts.ctx_size, need)?;
    if opts.verbose {
        eprintln!(
            "prompt: {} token, ctx: {ctx}, max_new_tokens: {max_new_tokens}, kv: {}/{}",
            ids.len(),
            opts.kv_type.name(),
            opts.kv_mode().name()
        );
    }

    let grammar_tmpl = load_cli_grammar(opts)?;
    let trie = grammar_tmpl.as_ref().map(|_| VocabTrie::from_bpe(&bpe));
    let compiled_grammar = match (grammar_tmpl, trie.as_ref()) {
        (Some(g), Some(tr)) => Some(Arc::new(CompiledGrammar::compile(g, tr)?)),
        _ => None,
    };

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
        let mut target_sess = Session::with_options(&model, ctx, opts.session_options())?;
        let mut draft_sess = Session::with_options(&draft_model, ctx, opts.session_options())?;
        let mut sampler_d = Sampler::new(draft_model.cfg.vocab, opts.sampler());
        let mut sampler_t = Sampler::new(model.cfg.vocab, opts.sampler());
        let mut runner = SpeculativeRunner::new(
            SpeculativeConfig {
                k_draft: opts.draft_tokens,
                adaptive: opts.draft_adaptive,
            },
            bpe.stop_token_ids(),
            model.cfg.vocab,
        )?;
        let mut gm = match (&compiled_grammar, &trie) {
            (Some(cg), Some(tr)) => Some(GrammarMatcher::from_compiled(Arc::clone(cg), tr)?),
            _ => None,
        };
        let t1 = Instant::now();
        let toks = {
            let g_pair = match (gm.as_mut(), trie.as_ref()) {
                (Some(g), Some(tr)) => Some((g, tr)),
                _ => None,
            };
            runner.generate(
                &mut draft_sess,
                &mut target_sess,
                &bpe,
                &ids,
                max_new_tokens,
                &mut sampler_d,
                &mut sampler_t,
                g_pair,
            )?
        };
        let elapsed_s = t1.elapsed().as_secs_f64();
        let mut pending = Vec::new();
        let mut out_text = String::new();
        let mut gen_count = 0usize;
        for tok in toks {
            if bpe.is_stop(tok) {
                break;
            }
            gen_count += 1;
            out_text.push_str(&bpe.decode_one(tok, &mut pending));
        }
        out_text.push_str(&bpe.flush_pending(&mut pending));
        println!("{out_text}");
        if opts.verbose {
            eprintln!(
                "speculative: {} token / {:.2}s = {:.2} tok/s (accept={:.1}%, K={})",
                gen_count,
                elapsed_s,
                gen_count as f64 / elapsed_s.max(1e-9),
                runner.stats.acceptance_rate() * 100.0,
                runner.stats.current_k
            );
        }
        return Ok(ExitCode::SUCCESS);
    }

    if let Some(ngram_n) = opts.draft_ngram {
        let mut target_sess = Session::with_options(&model, ctx, opts.session_options())?;
        let mut sampler_t = Sampler::new(model.cfg.vocab, opts.sampler());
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
        let mut gm = match (&compiled_grammar, &trie) {
            (Some(cg), Some(tr)) => Some(GrammarMatcher::from_compiled(Arc::clone(cg), tr)?),
            _ => None,
        };
        let t1 = Instant::now();
        let toks = {
            let g_pair = match (gm.as_mut(), trie.as_ref()) {
                (Some(g), Some(tr)) => Some((g, tr)),
                _ => None,
            };
            runner.generate(
                &mut target_sess,
                &bpe,
                &ids,
                max_new_tokens,
                &mut sampler_t,
                g_pair,
            )?
        };
        let elapsed_s = t1.elapsed().as_secs_f64();
        let mut pending = Vec::new();
        let mut out_text = String::new();
        let mut gen_count = 0usize;
        for tok in toks {
            if bpe.is_stop(tok) {
                break;
            }
            gen_count += 1;
            out_text.push_str(&bpe.decode_one(tok, &mut pending));
        }
        out_text.push_str(&bpe.flush_pending(&mut pending));
        println!("{out_text}");
        if opts.verbose {
            eprintln!(
                "speculative(ngram={ngram_n}): {} token / {:.2}s = {:.2} tok/s (hits={}, misses={}, drafted={}, accepted={}, accept={:.1}%, K={})",
                gen_count,
                elapsed_s,
                gen_count as f64 / elapsed_s.max(1e-9),
                runner.stats.lookup_hits,
                runner.stats.lookup_misses,
                runner.stats.drafted,
                runner.stats.accepted,
                runner.stats.acceptance_rate() * 100.0,
                runner.stats.current_k
            );
        }
        return Ok(ExitCode::SUCCESS);
    }

    if let Some(ref e3_path) = opts.eagle3 {
        let e3_weights = Eagle3Weights::load(Path::new(e3_path), &model.cfg)?;
        let mut target_sess = Session::with_options(&model, ctx, opts.session_options())?;
        let mut sd = Sampler::new(e3_weights.draft_vocab, opts.sampler());
        let mut st = Sampler::new(model.cfg.vocab, opts.sampler());
        let mut runner = Eagle3Runner::new(
            Eagle3Config {
                k_draft: opts.draft_tokens,
                adaptive: opts.draft_adaptive,
            },
            bpe.stop_token_ids(),
            model.cfg.vocab,
            e3_weights.draft_vocab,
        )?;
        let mut gm = match (&compiled_grammar, &trie) {
            (Some(cg), Some(tr)) => Some(GrammarMatcher::from_compiled(Arc::clone(cg), tr)?),
            _ => None,
        };
        let t1 = Instant::now();
        let toks = {
            let g_pair = match (gm.as_mut(), trie.as_ref()) {
                (Some(g), Some(tr)) => Some((g, tr)),
                _ => None,
            };
            runner.generate(
                &mut target_sess,
                &e3_weights,
                &bpe,
                &ids,
                max_new_tokens,
                &mut sd,
                &mut st,
                g_pair,
            )?
        };
        let elapsed_s = t1.elapsed().as_secs_f64();
        let mut pending = Vec::new();
        let mut out_text = String::new();
        let mut gen_count = 0usize;
        for tok in toks {
            if bpe.is_stop(tok) {
                break;
            }
            gen_count += 1;
            out_text.push_str(&bpe.decode_one(tok, &mut pending));
        }
        out_text.push_str(&bpe.flush_pending(&mut pending));
        println!("{out_text}");
        if opts.verbose {
            eprintln!(
                "speculative(eagle3): {} token / {:.2}s = {:.2} tok/s (drafted={}, accepted={}, accept={:.1}%, K={})",
                gen_count,
                elapsed_s,
                gen_count as f64 / elapsed_s.max(1e-9),
                runner.stats.drafted,
                runner.stats.accepted,
                runner.stats.acceptance_rate() * 100.0,
                runner.stats.current_k
            );
        }
        return Ok(ExitCode::SUCCESS);
    }

    let mut session = Session::with_options(&model, ctx, opts.session_options())?;
    if opts.verbose {
        eprintln!("backend: {}", session.backend_label());
        if let Some(reason) = session.gpu_fallback_reason() {
            eprintln!("gpu_fallback: {reason}");
        }
    }
    if opts.verbose && opts.large_pages {
        eprintln!("large_pages: {}", session.large_pages_applied());
    }
    let mut sampler = Sampler::new(model.cfg.vocab, opts.sampler());

    let t0 = Instant::now();
    session.prefill(&ids)?;
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if opts.verbose {
        eprintln!("prefill: {} token, {:.1} ms", ids.len(), prefill_ms);
    }

    let mut gm = match (&compiled_grammar, &trie) {
        (Some(cg), Some(tr)) => Some(GrammarMatcher::from_compiled(Arc::clone(cg), tr)?),
        _ => None,
    };
    let g_pair = match (gm.as_mut(), trie.as_ref()) {
        (Some(g), Some(tr)) => Some((g, tr)),
        _ => None,
    };

    let t1 = Instant::now();
    let stats = decode_loop(
        &mut session,
        &bpe,
        &mut sampler,
        max_new_tokens,
        ctx,
        opts.stream,
        opts.verbose,
        None,
        g_pair,
        opts.logits_out.is_some(),
    )?;
    let decode_s = t1.elapsed().as_secs_f64();

    if let Some(logits_path) = opts.logits_out.as_deref() {
        write_logits_f32(logits_path, session.logits())?;
    }

    if opts.verbose {
        let prefill_s = prefill_ms / 1000.0;
        eprintln!(
            "prefill: {} token / {:.2}s = {:.2} tok/s",
            ids.len(),
            prefill_s,
            ids.len() as f64 / prefill_s.max(1e-9)
        );
        if stats.generated > 0 {
            eprintln!(
                "decode : {} token / {decode_s:.2}s = {:.2} tok/s",
                stats.generated,
                stats.generated as f64 / decode_s.max(1e-9)
            );
        }
    }
    Ok(ExitCode::SUCCESS)
}

pub fn cmd_chat(opts: &Options) -> Result<ExitCode> {
    let path = opts.require_model()?;
    let max_new_tokens = opts.max_new_tokens.unwrap_or(DEFAULT_MAX_NEW_TOKENS);
    let (model, bpe, _) = load_model(
        path,
        !opts.no_prefetch,
        opts.want_repack_width(),
        opts.verbose,
    )?;
    let min_chat_ctx = if opts.ctx_size.is_some() {
        opts.sink_tokens + 2
    } else {
        DEFAULT_CHAT_RESERVE.min(model.cfg.n_ctx)
    };
    let ctx = pick_ctx(&model.cfg, opts.ctx_size, min_chat_ctx)?;
    let template = opts.template.resolve(bpe.detected_template());

    let mut session = Session::with_options(&model, ctx, opts.session_options())?;
    eprintln!(
        "{} [threads={}, backend={}, kv={}, mode={}, template={}]",
        model.cfg.summary(),
        session.threads(),
        session.backend_label(),
        session.kv_type().name(),
        session.kv_mode().name(),
        template.as_str(),
    );
    if opts.verbose {
        if let Some(reason) = session.gpu_fallback_reason() {
            eprintln!("gpu_fallback: {reason}");
        }
    }
    eprintln!("ctx={ctx}. Gõ câu hỏi rồi Enter. /exit để thoát, /reset để xoá lịch sử.");
    eprintln!();

    let mut sampler = Sampler::new(model.cfg.vocab, opts.sampler());
    let mut has_system = false;
    let stdin = std::io::stdin();

    let grammar_tmpl = load_cli_grammar(opts)?;
    let trie = grammar_tmpl.as_ref().map(|_| VocabTrie::from_bpe(&bpe));
    let compiled_grammar = match (grammar_tmpl, trie.as_ref()) {
        (Some(g), Some(tr)) => Some(Arc::new(CompiledGrammar::compile(g, tr)?)),
        _ => None,
    };

    loop {
        eprint!("> ");
        let _ = std::io::stderr().flush();
        let mut line = String::new();
        match stdin.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {
                eprintln!();
                break;
            }
            Err(e) => {
                return Err(AppError::Io {
                    path: "<stdin>".into(),
                    source: e,
                });
            }
        }
        let line = line.trim_end_matches(['\n', '\r']).trim();
        if line.is_empty() {
            continue;
        }
        match line {
            "/exit" | "/quit" => break,
            "/reset" => {
                session.reset();
                sampler.reset(opts.seed.unwrap_or(DEFAULT_SEED));
                has_system = false;
                eprintln!("[đã xoá lịch sử]");
                continue;
            }
            _ => {}
        }

        // Giữ nguyên KV cache giữa các lượt: chỉ mã hoá phần hội thoại mới của lượt này.
        let mut turn_msgs = Vec::new();
        if !has_system {
            if let Some(sys) = opts.system.as_deref().filter(|s| !s.is_empty()) {
                turn_msgs.push(Message::system(sys));
            }
        }
        turn_msgs.push(Message::user(line.to_string()));
        let turn_ids = encode_chat(&bpe, &turn_msgs, template, !has_system);

        if matches!(session.kv_mode(), KvMode::Strict) && session.pos() + turn_ids.len() >= ctx {
            let err = AppError::ContextOverflow {
                pos: session.pos() + turn_ids.len(),
                ctx,
            };
            eprintln!("lỗi: {err} (gõ /reset để bắt đầu hội thoại mới)");
            continue;
        }

        let t0 = Instant::now();
        session.prefill(&turn_ids)?;
        has_system = true;
        if opts.verbose {
            eprintln!(
                "prefill: {} token, {:.1} ms (pos={}/{ctx}, shifts={})",
                turn_ids.len(),
                t0.elapsed().as_secs_f64() * 1000.0,
                session.pos(),
                session.shift_count()
            );
        }

        let mut gm = match (&compiled_grammar, &trie) {
            (Some(cg), Some(tr)) => Some(GrammarMatcher::from_compiled(Arc::clone(cg), tr)?),
            _ => None,
        };
        let g_pair = match (gm.as_mut(), trie.as_ref()) {
            (Some(g), Some(tr)) => Some((g, tr)),
            _ => None,
        };
        let stats = decode_loop(
            &mut session,
            &bpe,
            &mut sampler,
            max_new_tokens,
            ctx,
            opts.stream,
            opts.verbose,
            None,
            g_pair,
            false,
        )?;

        // Đóng lượt assistant trong KV cache để lượt kế tiếp chỉ cần nối user mới.
        let is_shift = matches!(session.kv_mode(), KvMode::Shift { .. });
        if stats.stopped_on_eos && (is_shift || session.pos() + 2 <= ctx) {
            let closing = template.closing_suffix();
            for tok in bpe.encode(closing) {
                if is_shift || session.pos() < ctx {
                    session.step(tok)?;
                }
            }
        }
    }
    Ok(ExitCode::SUCCESS)
}

struct DecodeStats {
    generated: usize,
    stopped_on_eos: bool,
}

#[allow(clippy::too_many_arguments)]
fn decode_loop(
    session: &mut Session<'_, '_>,
    bpe: &Bpe,
    sampler: &mut Sampler,
    max_new_tokens: usize,
    ctx: usize,
    stream: bool,
    verbose: bool,
    mut record_ids: Option<&mut Vec<u32>>,
    mut grammar: Option<(&mut GrammarMatcher, &VocabTrie)>,
    keep_logits: bool,
) -> Result<DecodeStats> {
    let mut recent: Vec<u32> = Vec::with_capacity(max_new_tokens.min(DEFAULT_REPEAT_LAST_N));
    let mut pending: Vec<u8> = Vec::new();
    let mut buffered = String::new();
    let mut out = std::io::stdout().lock();

    let mut generated = 0usize;
    let mut stopped_on_eos = false;
    let t_start = Instant::now();
    let mask_init = match grammar.as_mut() {
        Some((g, tr)) => g.compute_mask(tr)?,
        None => None,
    };
    let mut next = sampler.sample_with_mask(session.logits(), &recent, mask_init)?;
    if let Some((g, _)) = grammar.as_mut() {
        g.advance_token(bpe, next)?;
    }

    for i in 0..max_new_tokens {
        if bpe.is_stop(next) {
            stopped_on_eos = true;
            break;
        }
        if verbose {
            eprintln!(
                "decode: token {} @ {:.1} ms",
                i + 1,
                t_start.elapsed().as_secs_f64() * 1000.0
            );
        }
        let piece = bpe.decode_one(next, &mut pending);
        if !piece.is_empty() {
            if stream {
                let _ = out.write_all(piece.as_bytes());
                let _ = out.flush();
            } else {
                buffered.push_str(&piece);
            }
        }
        recent.push(next);
        if let Some(ref mut ids) = record_ids {
            ids.push(next);
        }
        generated += 1;

        if matches!(session.kv_mode(), KvMode::Strict) && session.pos() >= ctx {
            break;
        }
        let mask_next = match grammar.as_mut() {
            Some((g, tr)) => g.compute_mask(tr)?,
            None => None,
        };
        next = session.step_sample(next, sampler, &recent, mask_next, keep_logits)?;
        if let Some((g, _)) = grammar.as_mut() {
            g.advance_token(bpe, next)?;
        }
    }

    let tail = bpe.flush_pending(&mut pending);
    if !tail.is_empty() {
        if stream {
            let _ = out.write_all(tail.as_bytes());
        } else {
            buffered.push_str(&tail);
        }
    }
    if !stream && !buffered.is_empty() {
        let _ = out.write_all(buffered.as_bytes());
    }
    let _ = out.write_all(b"\n");
    let _ = out.flush();

    Ok(DecodeStats {
        generated,
        stopped_on_eos,
    })
}

pub fn cmd_serve(opts: &Options) -> Result<ExitCode> {
    let path = opts.require_model()?;
    let model_path = PathBuf::from(path);
    let model_name = model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("acme-model")
        .to_string();
    let total_ctx = opts.ctx_size.unwrap_or(DEFAULT_SERVER_CTX);
    let mut cfg = ServerConfig::with_defaults(model_path, model_name);
    cfg.host = opts.host.clone();
    cfg.port = opts.port;
    cfg.draft_model_path = opts.draft_model.as_ref().map(PathBuf::from);
    cfg.draft_ngram = opts.draft_ngram;
    cfg.eagle3_path = opts.eagle3.as_ref().map(PathBuf::from);
    cfg.draft_cfg = SpeculativeConfig {
        k_draft: opts.draft_tokens,
        adaptive: opts.draft_adaptive,
    };
    cfg.parallel = opts.parallel;
    cfg.total_ctx = total_ctx;
    cfg.prefill_chunk = opts.prefill_chunk;
    cfg.max_queue = opts.max_queue;
    cfg.max_body_bytes = opts.max_body_bytes;
    cfg.read_timeout_ms = opts.read_timeout_ms;
    cfg.write_timeout_ms = opts.write_timeout_ms;
    cfg.max_connections = opts.max_connections;
    cfg.http_workers = opts.http_workers;
    cfg.keep_alive_timeout_ms = opts.keep_alive_timeout_ms;
    cfg.keep_alive_max_requests = opts.keep_alive_max_requests;
    cfg.request_timeout_ms = opts.request_timeout_ms;
    cfg.log_json = opts.log_json;
    cfg.api_key = opts.api_key.clone();
    cfg.cors_origin = opts.cors_origin.clone();
    cfg.enable_metrics = opts.metrics;
    cfg.guardrail_path = opts.guardrail.as_ref().map(PathBuf::from);
    cfg.template = opts.template;
    cfg.default_max_tokens = opts.max_new_tokens;
    cfg.kv_paged = opts.kv_paged;
    cfg.session_opts = opts.session_options();

    let log_json = opts.log_json;
    let server = start_server(cfg)?;
    if !log_json {
        let active_tpl = opts.template.resolve(server.summary.detected_template);
        let paged_label = if server.summary.paged_kv {
            format!("on ({} blocks)", server.summary.kv_blocks_total)
        } else {
            "off".to_string()
        };
        eprintln!(
            "engine serve v{VERSION}: đang lắng nghe tại http://{} [model={}, backend={}, slots={}, slot_ctx={}, paged={}, template={}]",
            server.addr,
            server.summary.model_name,
            server.summary.device_label,
            server.summary.parallel,
            server.summary.slot_ctx,
            paged_label,
            active_tpl.as_str()
        );
    }
    loop {
        std::thread::sleep(Duration::from_secs(60));
    }
}
