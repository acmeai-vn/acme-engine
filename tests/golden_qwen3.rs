//! So sánh logits của engine với HuggingFace (golden).
//!
//! Cần model thật + golden đã sinh sẵn. Nếu file không có, test tự bỏ qua
//! (in lý do) để `cargo test` mặc định không bị gãy trên máy chưa tải model.
//!
//! Chạy rõ ràng:
//! ```bash
//! cargo test --release --test golden_qwen3 -- --nocapture
//! ```
//!
//! Biến môi trường (tuỳ chọn):
//! - `MM_GGUF`  : đường dẫn file GGUF (mặc định `../models/qwen3-0.6b-f16.gguf`)
//! - `MM_GOLDEN`: thư mục golden (mặc định `../tests/fixtures/golden/qwen3-0.6b`)

use std::path::{Path, PathBuf};

use acme_engine::gguf::{GgmlType, GgufFile};
use acme_engine::model::{Model, Session};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn env_or(name: &str, default: PathBuf) -> PathBuf {
    std::env::var_os(name).map(PathBuf::from).unwrap_or(default)
}

fn read_f32_bin(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("đọc {}: {e}", path.display()));
    assert!(
        bytes.len().is_multiple_of(4),
        "file không chia hết cho 4: {}",
        path.display()
    );
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[derive(Debug)]
struct GoldenMeta {
    positions: Vec<usize>,
    shape: [usize; 2],
    dtype: String,
}

impl GoldenMeta {
    fn load(path: &Path) -> Self {
        let text = std::fs::read_to_string(path).expect("đọc meta.json");
        let positions = parse_usize_array(&text, "positions");
        let shape = parse_shape(&text);
        let dtype = parse_string(&text, "dtype").unwrap_or_else(|| "f32".to_string());
        Self {
            positions,
            shape,
            dtype,
        }
    }
}

fn parse_string(text: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let start = text.find(&needle)?;
    let rest = &text[start + needle.len()..];
    let colon = rest.find(':')?;
    let after = &rest[colon + 1..];
    let q1 = after.find('"')?;
    let tail = &after[q1 + 1..];
    let q2 = tail.find('"')?;
    Some(tail[..q2].to_string())
}

fn parse_usize_array(text: &str, key: &str) -> Vec<usize> {
    let needle = format!("\"{key}\"");
    let start = text.find(&needle).unwrap_or_else(|| panic!("thiếu {key}"));
    let rest = &text[start..];
    let open = rest.find('[').expect("[");
    let close = rest.find(']').expect("]");
    let inner = &rest[open + 1..close];
    inner
        .split(',')
        .filter_map(|s| {
            let t = s.trim();
            if t.is_empty() {
                None
            } else {
                Some(t.parse::<usize>().expect("số"))
            }
        })
        .collect()
}

fn parse_shape(text: &str) -> [usize; 2] {
    let needle = "\"shape\"";
    let start = text.find(needle).expect("shape");
    let rest = &text[start..];
    let open = rest.find('[').expect("[");
    let close = rest.find(']').expect("]");
    let inner = &rest[open + 1..close];
    let nums: Vec<usize> = inner
        .split(',')
        .map(|s| s.trim().parse().expect("shape number"))
        .collect();
    [nums[0], nums[1]]
}

fn argmax(v: &[f32]) -> usize {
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

#[test]
fn qwen3_0_6b_logits_match_golden() {
    let root = workspace_root();
    let gguf_path = env_or("MM_GGUF", root.join("models/qwen3-0.6b-f16.gguf"));
    let golden_dir = env_or("MM_GOLDEN", root.join("tests/fixtures/golden/qwen3-0.6b"));

    if !gguf_path.exists() || !golden_dir.exists() {
        eprintln!(
            "bỏ qua golden test: cần GGUF ({}) và golden ({})",
            gguf_path.display(),
            golden_dir.display()
        );
        return;
    }

    let meta = GoldenMeta::load(&golden_dir.join("meta.json"));
    let tokens_text = std::fs::read_to_string(golden_dir.join("tokens.json")).expect("tokens.json");
    let ids: Vec<u32> = parse_usize_array(&tokens_text, "ids")
        .into_iter()
        .map(|x| x as u32)
        .collect();

    let g = GgufFile::open(&gguf_path).expect("mở GGUF");
    let model = Model::load(&g).expect("load model");

    // Ngưỡng theo spec §14.2: F32 → 1e-4 / rel 1e-5; F16 → 5e-3 / rel 1e-4.
    let (abs_tol, rel_tol) = if model.w.token_embd.ty == GgmlType::F32 && meta.dtype == "f32" {
        (1e-4f32, 1e-5f32)
    } else {
        (5e-3f32, 1e-4f32)
    };

    eprintln!("model  : {}", gguf_path.display());
    eprintln!("golden : {} (dtype={})", golden_dir.display(), meta.dtype);
    eprintln!("shape  : {:?}, positions={:?}", meta.shape, meta.positions);
    eprintln!("config : {}", model.cfg.summary());
    eprintln!("tol    : abs<{abs_tol} rel<{rel_tol}");

    let mut session = Session::new(&model, ids.len()).expect("session");
    let all_logits = session.forward_all(&ids).expect("forward_all");

    let mut max_abs_all = 0f32;
    for &pos in &meta.positions {
        let logits = &all_logits[pos];
        let want = read_f32_bin(&golden_dir.join(format!("logits_pos_{pos}.bin")));
        assert_eq!(want.len(), model.cfg.vocab, "vocab mismatch tại pos {pos}");
        assert_eq!(logits.len(), want.len());

        let mut max_abs = 0f32;
        let mut max_rel = 0f32;
        let mut sum_abs = 0f64;
        let mut worst_local = (0usize, 0f32, 0f32);
        for (i, (&got, &w)) in logits.iter().zip(&want).enumerate() {
            let d = (got - w).abs();
            sum_abs += d as f64;
            if d > max_abs {
                max_abs = d;
                worst_local = (i, got, w);
            }
            if w.abs() >= 1.0 {
                let rel = d / w.abs();
                if rel > max_rel {
                    max_rel = rel;
                }
            }
            if d > max_abs_all {
                max_abs_all = d;
            }
        }
        let mean_abs = sum_abs / want.len() as f64;
        let top_engine = argmax(logits);
        let top_golden = argmax(&want);
        eprintln!(
            "pos {pos:>3}: max_abs={max_abs:.6} max_rel={max_rel:.6} mean_abs={mean_abs:.6} argmax engine={top_engine} golden={top_golden}"
        );
        eprintln!(
            "         worst@{} got={} want={} (delta={})",
            worst_local.0,
            worst_local.1,
            worst_local.2,
            (worst_local.1 - worst_local.2).abs()
        );

        assert!(
            max_abs < abs_tol,
            "pos {pos}: sai số tuyệt đối {max_abs} >= {abs_tol}"
        );
        assert!(
            max_rel < rel_tol,
            "pos {pos}: sai số tương đối {max_rel} >= {rel_tol}"
        );
        assert_eq!(top_engine, top_golden, "argmax lệch tại pos {pos}");
    }

    eprintln!("max_abs_all = {max_abs_all}");
    assert!(max_abs_all < abs_tol);
}
