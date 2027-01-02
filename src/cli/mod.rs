//! CLI subcommand modules and shared helpers for `acme-engine`.

pub mod bench;
pub mod generate;
pub mod inspect;
pub mod options;
pub mod tools;

use std::time::Instant;

use acme_engine::bench::DEFAULT_CTX_CAP;
use acme_engine::gguf::GgufFile;
use acme_engine::grammar::{compile_json_schema, parse_gbnf, Grammar};
use acme_engine::json::parse_json;
use acme_engine::model::{repack::RepackWidth, Model, ModelConfig};
use acme_engine::tokenizer::{render, Bpe, Message, RenderOptions, Template};
use acme_engine::{AppError, Result};

use self::options::Options;

pub(super) const DEFAULT_MAX_NEW_TOKENS: usize = 256;
pub(super) const DEFAULT_CHAT_RESERVE: usize = 512;
pub(super) const DEFAULT_TEMP: f32 = 0.8;
pub(super) const DEFAULT_TOP_K: usize = 40;
pub(super) const DEFAULT_TOP_P: f32 = 0.9;
pub(super) const DEFAULT_REPEAT_PENALTY: f32 = 1.05;
pub(super) const DEFAULT_REPEAT_LAST_N: usize = 64;
pub(super) const DEFAULT_SEED: u64 = 42;

pub(super) fn load_cli_grammar(opts: &Options) -> Result<Option<Grammar>> {
    if opts.json_schema.is_some() && opts.grammar.is_some() {
        return Err(AppError::Cli(
            "không thể truyền đồng thời --json-schema và --grammar".into(),
        ));
    }
    if let Some(ref p) = opts.json_schema {
        let raw = std::fs::read_to_string(p).map_err(|source| AppError::Io {
            path: p.clone(),
            source,
        })?;
        let val = parse_json(&raw)?;
        return Ok(Some(compile_json_schema(&val)?));
    }
    if let Some(ref p) = opts.grammar {
        let raw = std::fs::read_to_string(p).map_err(|source| AppError::Io {
            path: p.clone(),
            source,
        })?;
        return Ok(Some(parse_gbnf(&raw)?));
    }
    Ok(None)
}

pub(super) fn load_model(
    path: &str,
    prefetch: bool,
    repack_width: Option<RepackWidth>,
    verbose: bool,
) -> Result<(Model<'static>, Bpe, f64)> {
    let t0 = Instant::now();
    // Mmap phải sống suốt chương trình → leak có chủ đích (CLI chạy một lần).
    // Khi repack bật, quá trình đóng gói sẽ đọc toàn bộ tensor trọng số nên không cần prefetch mmap trước.
    let effective_prefetch = prefetch && repack_width.is_none();
    let g = Box::new(GgufFile::open_with_options(path, effective_prefetch)?);
    let g: &'static GgufFile = Box::leak(g);
    if verbose {
        eprintln!(
            "gguf: mở {}, {} tensor, {:.1} MB",
            g.path().display(),
            g.tensors().len(),
            g.file_len() as f64 / (1024.0 * 1024.0)
        );
    }
    let model = Model::load_with_repack(g, repack_width)?;
    let bpe = Bpe::from_gguf(g)?;
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if verbose {
        let c = &model.cfg;
        eprintln!(
            "config: {} L={} d={} H={} Hkv={} D={} I={}",
            c.arch, c.n_layers, c.d_model, c.n_heads, c.n_kv_heads, c.head_dim, c.ffn_len
        );
        eprintln!("load: {:.1} ms", load_ms);
    }
    Ok((model, bpe, load_ms))
}

pub(super) fn write_logits_f32(path: &str, logits: &[f32]) -> Result<()> {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(logits));
    for &v in logits {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(path, bytes).map_err(|source| AppError::Io {
        path: path.to_string(),
        source,
    })
}

pub(super) fn pick_ctx(cfg: &ModelConfig, requested: Option<usize>, need: usize) -> Result<usize> {
    let cap = requested.unwrap_or_else(|| cfg.n_ctx.min(DEFAULT_CTX_CAP));
    if cap == 0 {
        return Err(AppError::Cli("--ctx-size phải > 0".into()));
    }
    if cap > cfg.n_ctx {
        return Err(AppError::ContextOverflow {
            pos: cap,
            ctx: cfg.n_ctx,
        });
    }
    if need > cap {
        return Err(AppError::ContextOverflow {
            pos: need,
            ctx: cap,
        });
    }
    Ok(cap)
}

pub(super) fn encode_chat(
    bpe: &Bpe,
    history: &[Message],
    template: Template,
    is_first_turn: bool,
) -> Vec<u32> {
    let prompt = render(
        history,
        &RenderOptions {
            template,
            add_generation_prompt: true,
            open_thinking: false,
            bos: is_first_turn && template.wants_leading_bos(),
            eos: false,
        },
    );
    let mut ids = bpe.encode(&prompt);
    if ids.is_empty() {
        ids.push(bpe.bos);
    }
    ids
}

pub(super) fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max.saturating_sub(1)).collect();
    out.push('…');
    out
}

pub(super) fn human_bytes(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut v = n as f64;
    let mut i = 0;
    while v >= 1024.0 && i + 1 < UNITS.len() {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{n} B")
    } else {
        format!("{v:.1} {}", UNITS[i])
    }
}

pub(super) fn human_count(n: u64) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push('.');
        }
        out.push(*b as char);
    }
    out
}
