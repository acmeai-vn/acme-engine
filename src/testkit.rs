//! Sinh file GGUF tổng hợp để kiểm tra engine mà không cần model thật.
//!
//! Dùng bởi lệnh `engine selftest` và bởi test tích hợp. File sinh ra **hợp lệ
//! về định dạng** nhưng trọng số là số giả — mục đích là kiểm tra parser,
//! tokenizer và lệnh `inspect`, không phải để sinh văn bản có nghĩa.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::error::{AppError, Result};
use crate::gguf::reader::align_up;
use crate::gguf::tensor::bytes_for;
use crate::gguf::GgmlType;

/// Giá trị metadata.
#[derive(Clone)]
enum Val {
    U32(u32),
    F32(f32),
    Bool(bool),
    Str(String),
    ArrStr(Vec<String>),
    ArrI32(Vec<i32>),
    ArrF32(Vec<f32>),
}

struct Tensor {
    name: String,
    /// Thứ tự PyTorch; writer đảo lại khi ghi.
    dims: Vec<usize>,
    data: Vec<u8>,
    ty: u32,
}

/// Bộ dựng GGUF tối giản, chỉ hỗ trợ f32 và f16.
#[derive(Default)]
pub struct Builder {
    kv: Vec<(String, Val)>,
    tensors: Vec<Tensor>,
}

impl Builder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn kv_u32(mut self, key: &str, v: u32) -> Self {
        self.kv.push((key.to_string(), Val::U32(v)));
        self
    }

    pub fn kv_f32(mut self, key: &str, v: f32) -> Self {
        self.kv.push((key.to_string(), Val::F32(v)));
        self
    }

    pub fn kv_bool(mut self, key: &str, v: bool) -> Self {
        self.kv.push((key.to_string(), Val::Bool(v)));
        self
    }

    pub fn kv_str(mut self, key: &str, v: &str) -> Self {
        self.kv.push((key.to_string(), Val::Str(v.to_string())));
        self
    }

    pub fn kv_strs(mut self, key: &str, v: Vec<String>) -> Self {
        self.kv.push((key.to_string(), Val::ArrStr(v)));
        self
    }

    pub fn kv_i32s(mut self, key: &str, v: Vec<i32>) -> Self {
        self.kv.push((key.to_string(), Val::ArrI32(v)));
        self
    }

    pub fn kv_f32s(mut self, key: &str, v: Vec<f32>) -> Self {
        self.kv.push((key.to_string(), Val::ArrF32(v)));
        self
    }

    /// Thêm tensor f32 với dữ liệu sinh từ `f(i)`.
    pub fn f32_tensor<F: Fn(usize) -> f32>(mut self, name: &str, dims: Vec<usize>, f: F) -> Self {
        let n: usize = dims.iter().product();
        let mut data = Vec::with_capacity(n * 4);
        for i in 0..n {
            data.extend_from_slice(&f(i).to_le_bytes());
        }
        self.tensors.push(Tensor {
            name: name.to_string(),
            dims,
            data,
            ty: 0,
        });
        self
    }

    /// Thêm tensor f16.
    pub fn f16_tensor<F: Fn(usize) -> f32>(mut self, name: &str, dims: Vec<usize>, f: F) -> Self {
        let n: usize = dims.iter().product();
        let mut data = Vec::with_capacity(n * 2);
        for i in 0..n {
            data.extend_from_slice(&half::f16::from_f32(f(i)).to_bits().to_le_bytes());
        }
        self.tensors.push(Tensor {
            name: name.to_string(),
            dims,
            data,
            ty: 1,
        });
        self
    }

    /// Thêm tensor thô với mã `ty` và byte tuỳ ý (dùng cho test lỗi).
    pub fn raw_tensor(mut self, name: &str, dims: Vec<usize>, ty: u32, data: Vec<u8>) -> Self {
        self.tensors.push(Tensor {
            name: name.to_string(),
            dims,
            data,
            ty,
        });
        self
    }

    /// Ghép thành mảng byte của file GGUF hoàn chỉnh.
    pub fn build(self, alignment: usize) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());

        let mut kv = self.kv;
        if alignment != 32 {
            kv.push(("general.alignment".into(), Val::U32(alignment as u32)));
        }
        out.extend_from_slice(&(kv.len() as u64).to_le_bytes());
        for (k, v) in &kv {
            write_str(&mut out, k);
            write_val(&mut out, v);
        }

        let mut offsets = Vec::with_capacity(self.tensors.len());
        let mut cursor = 0usize;
        for t in &self.tensors {
            cursor = align_up(cursor, alignment);
            offsets.push(cursor);
            cursor += t.data.len();
        }
        let data_bytes = cursor;

        for (i, t) in self.tensors.iter().enumerate() {
            write_str(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for d in t.dims.iter().rev() {
                out.extend_from_slice(&(*d as u64).to_le_bytes());
            }
            out.extend_from_slice(&t.ty.to_le_bytes());
            out.extend_from_slice(&(offsets[i] as u64).to_le_bytes());
        }

        let data_start = align_up(out.len(), alignment);
        out.resize(data_start, 0);
        out.resize(data_start + data_bytes, 0);
        for (i, t) in self.tensors.iter().enumerate() {
            let at = data_start + offsets[i];
            out[at..at + t.data.len()].copy_from_slice(&t.data);
        }
        out
    }
}

// `align_up` dùng chung từ `crate::gguf::reader::align_up`.

fn write_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_val(out: &mut Vec<u8>, v: &Val) {
    match v {
        Val::U32(x) => {
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        Val::F32(x) => {
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&x.to_le_bytes());
        }
        Val::Bool(b) => {
            out.extend_from_slice(&7u32.to_le_bytes());
            out.push(*b as u8);
        }
        Val::Str(s) => {
            out.extend_from_slice(&8u32.to_le_bytes());
            write_str(out, s);
        }
        Val::ArrStr(items) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&8u32.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for s in items {
                write_str(out, s);
            }
        }
        Val::ArrI32(items) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&5u32.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for x in items {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        Val::ArrF32(items) => {
            out.extend_from_slice(&9u32.to_le_bytes());
            out.extend_from_slice(&6u32.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for x in items {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
}

/// Tham số của model tổng hợp (nhỏ nhưng đủ mọi loại tensor).
pub const SELFTEST_D_MODEL: usize = 32;
pub const SELFTEST_HEADS: usize = 4;
pub const SELFTEST_KV_HEADS: usize = 2;
pub const SELFTEST_HEAD_DIM: usize = 8;
pub const SELFTEST_FFN: usize = 64;
pub const SELFTEST_LAYERS: usize = 1;

/// Dựng model tổng hợp tuỳ kích thước (1+ khối, bảng từ 258 token GPT-2 byte-level).
pub fn selftest_builder_sized(
    layers: usize,
    d_model: usize,
    ffn: usize,
    heads: usize,
    kv_heads: usize,
    ctx: usize,
) -> Builder {
    use crate::tokenizer::bytes::byte_to_char;

    let mut tokens: Vec<String> = (0..256u32)
        .map(|b| byte_to_char(b as u8).to_string())
        .collect();
    tokens.push("ch".into());
    tokens.push("<|im_end|>".into());
    let mut types = vec![1i32; 256];
    types.push(1);
    types.push(3);

    let head_dim = d_model / heads;
    let d = d_model;
    let q = heads * head_dim;
    let kv = kv_heads * head_dim;
    let i = ffn;
    let v = tokens.len();

    // Giá trị giả nhưng xác định: sin/10 để trọng số nằm trong [-0.1, 0.1].
    let small = |k: usize| -> f32 { ((k as f32) * 0.017).sin() / 10.0 };
    let ones = |_: usize| -> f32 { 1.0 };

    let mut b = Builder::new()
        .kv_str("general.architecture", "minimind")
        .kv_str("general.name", "engine-selftest")
        .kv_u32("minimind.block_count", layers as u32)
        .kv_u32("minimind.embedding_length", d as u32)
        .kv_u32("minimind.feed_forward_length", i as u32)
        .kv_u32("minimind.attention.head_count", heads as u32)
        .kv_u32("minimind.attention.head_count_kv", kv_heads as u32)
        .kv_u32("minimind.attention.key_length", head_dim as u32)
        .kv_u32("minimind.attention.value_length", head_dim as u32)
        .kv_f32("minimind.attention.layer_norm_rms_epsilon", 1e-6)
        .kv_f32("minimind.rope.freq_base", 1e6)
        .kv_u32("minimind.rope.dimension_count", head_dim as u32)
        .kv_u32("minimind.context_length", ctx as u32)
        .kv_u32("minimind.vocab_size", v as u32)
        .kv_bool("minimind.attention.qk_norm", true)
        .kv_bool("minimind.tie_word_embeddings", true)
        .kv_str("tokenizer.ggml.model", "gpt2")
        .kv_strs("tokenizer.ggml.tokens", tokens)
        .kv_strs("tokenizer.ggml.merges", vec!["c h".to_string()])
        .kv_i32s("tokenizer.ggml.token_type", types)
        .kv_u32("tokenizer.ggml.bos_token_id", 0)
        .kv_u32("tokenizer.ggml.eos_token_id", 257)
        .kv_str("tokenizer.chat_template", "chatml")
        .f32_tensor("token_embd.weight", vec![v, d], small)
        .f32_tensor("output_norm.weight", vec![d], ones);

    for layer in 0..layers {
        let p = |s: &str| format!("blk.{layer}.{s}");
        b = b
            .f32_tensor(&p("attn_norm.weight"), vec![d], ones)
            .f16_tensor(&p("attn_q.weight"), vec![q, d], small)
            .f16_tensor(&p("attn_k.weight"), vec![kv, d], small)
            .f16_tensor(&p("attn_v.weight"), vec![kv, d], small)
            .f16_tensor(&p("attn_output.weight"), vec![d, q], small)
            .f32_tensor(&p("attn_q_norm.weight"), vec![head_dim], ones)
            .f32_tensor(&p("attn_k_norm.weight"), vec![head_dim], ones)
            .f32_tensor(&p("ffn_norm.weight"), vec![d], ones)
            .f16_tensor(&p("ffn_gate.weight"), vec![i, d], small)
            .f16_tensor(&p("ffn_up.weight"), vec![i, d], small)
            .f16_tensor(&p("ffn_down.weight"), vec![d, i], small);
    }
    b
}

/// Dựng model tổng hợp: 1 khối, d=32, 4 đầu q / 2 đầu kv, head_dim=8.
///
/// Bảng từ = 256 token byte + `"ch"` + `"<|im_end|>"` (258 token), nên
/// tokenizer trong file cũng kiểm tra được.
pub fn selftest_builder() -> Builder {
    selftest_builder_sized(
        SELFTEST_LAYERS,
        SELFTEST_D_MODEL,
        SELFTEST_FFN,
        SELFTEST_HEADS,
        SELFTEST_KV_HEADS,
        512,
    )
}

/// Ghi file GGUF tổng hợp tuỳ kích thước ra đĩa. Trả về số byte đã ghi.
pub fn write_selftest_gguf_sized(
    path: impl AsRef<Path>,
    layers: usize,
    d_model: usize,
    ffn: usize,
    heads: usize,
    kv_heads: usize,
    ctx: usize,
) -> Result<usize> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|source| AppError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }
    }
    let bytes = selftest_builder_sized(layers, d_model, ffn, heads, kv_heads, ctx).build(32);
    std::fs::write(path, &bytes).map_err(|source| AppError::Io {
        path: path.display().to_string(),
        source,
    })?;
    Ok(bytes.len())
}

/// Ghi file GGUF tổng hợp ra đĩa. Trả về số byte đã ghi.
pub fn write_selftest_gguf(path: impl AsRef<Path>) -> Result<usize> {
    write_selftest_gguf_sized(
        path,
        SELFTEST_LAYERS,
        SELFTEST_D_MODEL,
        SELFTEST_FFN,
        SELFTEST_HEADS,
        SELFTEST_KV_HEADS,
        512,
    )
}

/// Thông số model 78M Phần A (`docs/B-v1-spec.md §1.3`).
pub const BENCH78M_LAYERS: usize = 12;
pub const BENCH78M_D_MODEL: usize = 640;
pub const BENCH78M_HEADS: usize = 8;
pub const BENCH78M_KV_HEADS: usize = 4;
pub const BENCH78M_HEAD_DIM: usize = 80;
pub const BENCH78M_FFN: usize = 2048;
pub const BENCH78M_VOCAB: usize = 24_000;
pub const BENCH78M_CTX: usize = 2048;

/// Ghi trực tiếp GGUF v3 tổng hợp đúng kích thước model Phần A 78M (stream, ít tốn RAM)
/// để đo benchmark tốc độ và RSS theo `docs/B-v1-spec.md §1.3, §12.1`.
pub fn write_bench78m_gguf(path: impl AsRef<Path>) -> Result<usize> {
    use crate::tokenizer::bytes::byte_to_char;

    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|source| AppError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }
    }

    let mut tokens: Vec<String> = (0..256u32)
        .map(|b| byte_to_char(b as u8).to_string())
        .collect();
    for id in 256..(BENCH78M_VOCAB - 1) {
        tokens.push(format!("tok_{id}"));
    }
    tokens.push("<|im_end|>".into());
    let mut types = vec![1i32; BENCH78M_VOCAB];
    types[BENCH78M_VOCAB - 1] = 3;

    let d = BENCH78M_D_MODEL;
    let q = BENCH78M_HEADS * BENCH78M_HEAD_DIM;
    let kv = BENCH78M_KV_HEADS * BENCH78M_HEAD_DIM;
    let i = BENCH78M_FFN;
    let v = BENCH78M_VOCAB;

    let kv_entries: Vec<(&str, Val)> = vec![
        ("general.architecture", Val::Str("minimind".into())),
        ("general.name", Val::Str("parta-78m-synthetic".into())),
        ("general.alignment", Val::U32(32)),
        ("minimind.block_count", Val::U32(BENCH78M_LAYERS as u32)),
        ("minimind.embedding_length", Val::U32(d as u32)),
        ("minimind.feed_forward_length", Val::U32(i as u32)),
        (
            "minimind.attention.head_count",
            Val::U32(BENCH78M_HEADS as u32),
        ),
        (
            "minimind.attention.head_count_kv",
            Val::U32(BENCH78M_KV_HEADS as u32),
        ),
        (
            "minimind.attention.key_length",
            Val::U32(BENCH78M_HEAD_DIM as u32),
        ),
        (
            "minimind.attention.value_length",
            Val::U32(BENCH78M_HEAD_DIM as u32),
        ),
        ("minimind.attention.layer_norm_rms_epsilon", Val::F32(1e-6)),
        ("minimind.rope.freq_base", Val::F32(1e6)),
        (
            "minimind.rope.dimension_count",
            Val::U32(BENCH78M_HEAD_DIM as u32),
        ),
        ("minimind.context_length", Val::U32(BENCH78M_CTX as u32)),
        ("minimind.vocab_size", Val::U32(v as u32)),
        ("minimind.attention.qk_norm", Val::Bool(true)),
        ("minimind.tie_word_embeddings", Val::Bool(true)),
        ("tokenizer.ggml.model", Val::Str("gpt2".into())),
        ("tokenizer.ggml.tokens", Val::ArrStr(tokens)),
        ("tokenizer.ggml.merges", Val::ArrStr(vec!["c h".into()])),
        ("tokenizer.ggml.token_type", Val::ArrI32(types)),
        ("tokenizer.ggml.bos_token_id", Val::U32(0)),
        ("tokenizer.ggml.eos_token_id", Val::U32((v - 1) as u32)),
        ("tokenizer.chat_template", Val::Str("chatml".into())),
    ];

    struct SpecTensor {
        name: String,
        dims: Vec<usize>,
        ty: GgmlType,
        is_ones: bool,
        offset: usize,
        nbytes: usize,
    }

    let mut specs = Vec::with_capacity(2 + BENCH78M_LAYERS * 11);
    let mut push_spec = |name: String, dims: Vec<usize>, ty: GgmlType, is_ones: bool| {
        let n_elems: u64 = dims.iter().map(|&x| x as u64).product();
        let nbytes = bytes_for(ty, n_elems).unwrap_or(0);
        specs.push(SpecTensor {
            name,
            dims,
            ty,
            is_ones,
            offset: 0,
            nbytes,
        });
    };

    push_spec("token_embd.weight".into(), vec![v, d], GgmlType::F16, false);
    push_spec("output_norm.weight".into(), vec![d], GgmlType::F32, true);
    for layer in 0..BENCH78M_LAYERS {
        let p = |s: &str| format!("blk.{layer}.{s}");
        push_spec(p("attn_norm.weight"), vec![d], GgmlType::F32, true);
        push_spec(p("attn_q.weight"), vec![q, d], GgmlType::F16, false);
        push_spec(p("attn_k.weight"), vec![kv, d], GgmlType::F16, false);
        push_spec(p("attn_v.weight"), vec![kv, d], GgmlType::F16, false);
        push_spec(p("attn_output.weight"), vec![d, q], GgmlType::F16, false);
        push_spec(
            p("attn_q_norm.weight"),
            vec![BENCH78M_HEAD_DIM],
            GgmlType::F32,
            true,
        );
        push_spec(
            p("attn_k_norm.weight"),
            vec![BENCH78M_HEAD_DIM],
            GgmlType::F32,
            true,
        );
        push_spec(p("ffn_norm.weight"), vec![d], GgmlType::F32, true);
        push_spec(p("ffn_gate.weight"), vec![i, d], GgmlType::F16, false);
        push_spec(p("ffn_up.weight"), vec![i, d], GgmlType::F16, false);
        push_spec(p("ffn_down.weight"), vec![d, i], GgmlType::F16, false);
    }

    let mut cursor = 0usize;
    for t in &mut specs {
        cursor = align_up(cursor, 32);
        t.offset = cursor;
        cursor += t.nbytes;
    }
    let total_data = cursor;

    let mut header = Vec::with_capacity(64 * 1024);
    header.extend_from_slice(b"GGUF");
    header.extend_from_slice(&3u32.to_le_bytes());
    header.extend_from_slice(&(specs.len() as u64).to_le_bytes());
    header.extend_from_slice(&(kv_entries.len() as u64).to_le_bytes());
    for (k, val) in &kv_entries {
        write_str(&mut header, k);
        write_val(&mut header, val);
    }
    for t in &specs {
        write_str(&mut header, &t.name);
        header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in t.dims.iter().rev() {
            header.extend_from_slice(&(*d as u64).to_le_bytes());
        }
        header.extend_from_slice(&t.ty.as_u32().to_le_bytes());
        header.extend_from_slice(&(t.offset as u64).to_le_bytes());
    }
    let data_start = align_up(header.len(), 32);
    header.resize(data_start, 0);

    let io_err = |source| AppError::Io {
        path: path.display().to_string(),
        source,
    };
    let file = File::create(path).map_err(io_err)?;
    let mut w = BufWriter::with_capacity(1 << 20, file);
    w.write_all(&header).map_err(io_err)?;

    let mut written = 0usize;
    let mut row_buf: Vec<u8> = Vec::new();
    let zeros = [0u8; 32];

    for (t_idx, t) in specs.iter().enumerate() {
        if t.offset > written {
            let pad = t.offset - written;
            w.write_all(&zeros[..pad]).map_err(io_err)?;
            written += pad;
        }
        let rows = if t.dims.len() <= 1 { 1 } else { t.dims[0] };
        let cols = if t.dims.len() <= 1 {
            t.dims[0]
        } else {
            t.dims[1]
        };
        if t.ty == GgmlType::F32 {
            row_buf.resize(cols * 4, 0);
            for (c, slot) in row_buf.chunks_exact_mut(4).enumerate() {
                let val = if t.is_ones {
                    1.0f32
                } else {
                    (((t_idx + c) as f32) * 0.017).sin() / 10.0
                };
                slot.copy_from_slice(&val.to_le_bytes());
            }
            for _ in 0..rows {
                w.write_all(&row_buf).map_err(io_err)?;
                written += row_buf.len();
            }
        } else {
            row_buf.resize(cols * 2, 0);
            for r in 0..rows {
                for (c, slot) in row_buf.chunks_exact_mut(2).enumerate() {
                    let idx = t_idx * 97 + r * cols + c;
                    let val = ((idx as f32) * 0.017).sin() / 10.0;
                    slot.copy_from_slice(&half::f16::from_f32(val).to_bits().to_le_bytes());
                }
                w.write_all(&row_buf).map_err(io_err)?;
                written += row_buf.len();
            }
        }
    }
    if written < total_data {
        let pad = total_data - written;
        w.write_all(&zeros[..pad]).map_err(io_err)?;
    }
    w.flush().map_err(io_err)?;

    Ok(data_start + total_data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgufFile;
    use crate::model::ModelConfig;

    fn tmp(name: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!("mmq_kit_{}_{}.gguf", name, std::process::id()));
        p
    }

    #[test]
    fn selftest_file_is_readable() {
        let p = tmp("read");
        let n = write_selftest_gguf(&p).unwrap();
        assert!(n > 1000);

        let g = GgufFile::open(&p).unwrap();
        assert_eq!(
            g.tensor_info("token_embd.weight").unwrap().dims,
            vec![258, 32]
        );
        assert_eq!(
            g.tensor_info("blk.0.attn_k.weight").unwrap().dims,
            vec![16, 32]
        );
        assert_eq!(g.unsupported_tensor_count(), 0);

        let cfg = ModelConfig::from_metadata(g.metadata()).unwrap();
        assert_eq!(cfg.head_dim, 8);
        assert_eq!(cfg.group_size(), 2);

        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn selftest_tokenizer_works() {
        use crate::tokenizer::Bpe;

        let p = tmp("tok");
        write_selftest_gguf(&p).unwrap();
        let g = GgufFile::open(&p).unwrap();
        let bpe = Bpe::from_gguf(&g).unwrap();

        let ids = bpe.encode("chào<|im_end|>");
        assert!(ids.contains(&257));
        assert_eq!(bpe.decode(&ids), "chào<|im_end|>");

        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn builder_can_use_other_alignment() {
        let p = tmp("align");
        let bytes = selftest_builder().build(64);
        std::fs::write(&p, &bytes).unwrap();
        let g = GgufFile::open(&p).unwrap();
        assert_eq!(g.alignment(), 64);
        std::fs::remove_file(&p).ok();
    }
}
