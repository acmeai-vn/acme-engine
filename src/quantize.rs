//! Lượng tử hoá file GGUF `F32`/`F16` → `Q8_0`/`Q4_0`/`Q4_K`/`Q4_K_M`/`Q6_K`
//! (`docs/B-v1-spec.md §5.4`, `B-v2-spec.md §5.1, §5.3`).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::error::{AppError, Result};
use crate::gguf::reader::align_up;
use crate::gguf::tensor::bytes_for;
use crate::gguf::value::{ArrayValue, Value};
use crate::gguf::{GgmlType, GgufFile};
use crate::json::parse_json;
use crate::ops::kquants::{quantize_row_q4_k, quantize_row_q6_k, QK_K};
use crate::ops::quant::{
    quantize_row_iq4_nl, quantize_row_q4_0, quantize_row_q5_0, quantize_row_q8_0_disk, QK,
};

const GGUF_ALIGNMENT: usize = 32;
const GGUF_VERSION: u32 = 3;
const IO_BUF_BYTES: usize = 1 << 20;
const ZERO_PAD_CHUNK: usize = 64;
const MIN_COS_Q8_0: f64 = 0.98;
const MIN_COS_Q6_K: f64 = 0.97;
const MIN_COS_Q5_0: f64 = 0.95;
const MIN_COS_Q4_K: f64 = 0.90;
const MIN_COS_IQ4_NL: f64 = 0.90;
const MIN_COS_Q4_0: f64 = 0.85;

/// Kiểu lượng tử hoá đích cho ma trận tuyến tính.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantType {
    Q8_0,
    Q4_0,
    Q5_0,
    Iq4Nl,
    Q4_K,
    Q4_K_M,
    Q6_K,
}

impl QuantType {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "q8_0" => Some(Self::Q8_0),
            "q4_0" => Some(Self::Q4_0),
            "q5_0" => Some(Self::Q5_0),
            "iq4_nl" => Some(Self::Iq4Nl),
            "q4_k" | "q4_k_s" => Some(Self::Q4_K),
            "q4_k_m" => Some(Self::Q4_K_M),
            "q6_k" => Some(Self::Q6_K),
            _ => None,
        }
    }

    pub fn base_ggml_type(self) -> GgmlType {
        match self {
            Self::Q8_0 => GgmlType::Q8_0,
            Self::Q4_0 => GgmlType::Q4_0,
            Self::Q5_0 => GgmlType::Q5_0,
            Self::Iq4Nl => GgmlType::Iq4Nl,
            Self::Q4_K | Self::Q4_K_M => GgmlType::Q4_K,
            Self::Q6_K => GgmlType::Q6_K,
        }
    }

    pub fn default_embed_type(self) -> EmbedType {
        match self {
            Self::Q4_K_M | Self::Q6_K => EmbedType::Q6_K,
            Self::Q8_0 | Self::Q4_0 | Self::Q5_0 | Self::Iq4Nl | Self::Q4_K => EmbedType::F16,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::Q5_0 => "q5_0",
            Self::Iq4Nl => "iq4_nl",
            Self::Q4_K => "q4_k",
            Self::Q4_K_M => "q4_k_m",
            Self::Q6_K => "q6_k",
        }
    }

    /// Mã `general.file_type` chuẩn GGML.
    pub fn file_type_id(self) -> u32 {
        match self {
            Self::Q4_0 => 2,
            Self::Q8_0 => 7,
            Self::Q5_0 => 8,
            Self::Q4_K => 14,
            Self::Q4_K_M => 15,
            Self::Q6_K => 18,
            Self::Iq4Nl => 25,
        }
    }
}

/// Kiểu lưu cho `token_embd.weight` và `output.weight`.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EmbedType {
    #[default]
    F16,
    Q8_0,
    Q4_0,
    Q5_0,
    Iq4Nl,
    Q6_K,
}

impl EmbedType {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f16" => Some(Self::F16),
            "q8_0" => Some(Self::Q8_0),
            "q4_0" => Some(Self::Q4_0),
            "q5_0" => Some(Self::Q5_0),
            "iq4_nl" => Some(Self::Iq4Nl),
            "q6_k" => Some(Self::Q6_K),
            _ => None,
        }
    }

    pub fn as_ggml_type(self) -> GgmlType {
        match self {
            Self::F16 => GgmlType::F16,
            Self::Q8_0 => GgmlType::Q8_0,
            Self::Q4_0 => GgmlType::Q4_0,
            Self::Q5_0 => GgmlType::Q5_0,
            Self::Iq4Nl => GgmlType::Iq4Nl,
            Self::Q6_K => GgmlType::Q6_K,
        }
    }
}

/// Chuyển tên kiểu dữ liệu lượng tử hoá (`f32|f16|q4_0|q5_0|iq4_nl|q8_0|q4_k|q6_k`) sang `GgmlType`.
pub fn parse_ggml_type_name(s: &str) -> Option<GgmlType> {
    match s.trim().to_ascii_lowercase().as_str() {
        "f32" => Some(GgmlType::F32),
        "f16" => Some(GgmlType::F16),
        "q4_0" => Some(GgmlType::Q4_0),
        "q5_0" => Some(GgmlType::Q5_0),
        "iq4_nl" => Some(GgmlType::Iq4Nl),
        "q8_0" => Some(GgmlType::Q8_0),
        "q4_k" | "q4_k_s" => Some(GgmlType::Q4_K),
        "q6_k" => Some(GgmlType::Q6_K),
        _ => None,
    }
}

/// Đọc kế hoạch lượng tử hoá JSON (`plan.json`) bằng parser thuần Rust (`crate::json`).
///
/// Chấp nhận cả dạng bọc `{ "schema_version": 1, "tensors": { "<tên>": "<dtype>" } }`
/// và dạng phẳng `{ "<tên>": "<dtype>" }`.
pub fn load_quant_plan(path: &Path) -> Result<BTreeMap<String, GgmlType>> {
    let raw = std::fs::read_to_string(path).map_err(|source| AppError::Io {
        path: path.display().to_string(),
        source,
    })?;
    let val = parse_json(&raw).map_err(|e| {
        AppError::InvalidInput(format!("plan `{}` JSON không hợp lệ: {e}", path.display()))
    })?;
    let root = val.as_object().ok_or_else(|| {
        AppError::InvalidInput(format!("plan `{}` phải là JSON object", path.display()))
    })?;
    let entries = if let Some(tensors_val) = val.get("tensors") {
        tensors_val.as_object().ok_or_else(|| {
            AppError::InvalidInput(format!(
                "plan `{}`: khoá `tensors` phải là JSON object",
                path.display()
            ))
        })?
    } else {
        root
    };
    let mut map = BTreeMap::new();
    for (name, ty_val) in entries {
        let ty_str = ty_val.as_str().ok_or_else(|| {
            AppError::InvalidInput(format!(
                "plan `{}`: kiểu của `{name}` phải là chuỗi",
                path.display()
            ))
        })?;
        let ty = parse_ggml_type_name(ty_str).ok_or_else(|| {
            AppError::InvalidInput(format!(
                "plan `{}`: kiểu `{ty_str}` của `{name}` không hỗ trợ (chọn: f32|f16|q4_0|q8_0|q4_k|q6_k)",
                path.display()
            ))
        })?;
        map.insert(name.clone(), ty);
    }
    if map.is_empty() {
        return Err(AppError::InvalidInput(format!(
            "plan `{}` không chứa tensor nào",
            path.display()
        )));
    }
    Ok(map)
}

/// Tham số cho `quantize_gguf`.
#[derive(Debug, Clone)]
pub struct QuantizeOptions {
    pub in_path: PathBuf,
    pub out_path: PathBuf,
    pub target: QuantType,
    /// `None` sẽ tự chọn theo `target` (`Q6_K` cho `Q4_K_M`/`Q6_K`, `F16` cho loại khác).
    pub embed_type: Option<EmbedType>,
    /// Đường dẫn tệp kế hoạch lượng tử hoá JSON (`--plan`) ghi đè `choose_target_type`.
    pub plan_path: Option<PathBuf>,
    pub verify: bool,
}

/// Báo cáo kiểm chứng sau khi ghi file (`--verify`).
#[derive(Debug, Clone)]
pub struct VerifyReport {
    pub checked_tensors: usize,
    pub worst_tensor: String,
    pub worst_cosine: f64,
    pub mean_cosine: f64,
    pub max_abs_mean: f64,
}

/// Thống kê lượng tử hoá.
#[derive(Debug, Clone)]
pub struct QuantizeStats {
    pub src_bytes: u64,
    pub dst_bytes: u64,
    pub total_tensors: usize,
    pub quantized_tensors: usize,
    pub fallback_tensors: usize,
    pub dtype_counts: BTreeMap<String, usize>,
    pub warnings: Vec<String>,
    pub verify: Option<VerifyReport>,
    pub elapsed_ms: f64,
}

fn parse_block_layer_idx(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let (idx_str, _) = rest.split_once('.')?;
    idx_str.parse().ok()
}

/// Hạ kiểu K-quant (`Q4_K`/`Q6_K`) khi `in_dim % 256 != 0` về `Q4_0`/`Q8_0` (`QK=32`) hoặc `F16`.
fn resolve_with_block_fallback(
    name: &str,
    in_dim: usize,
    want: GgmlType,
    src_ty: GgmlType,
    fallback_tensors: &mut usize,
    warnings: &mut Vec<String>,
) -> GgmlType {
    if want.is_kquant() && !in_dim.is_multiple_of(QK_K) {
        if in_dim.is_multiple_of(QK) {
            let fb = match want {
                GgmlType::Q6_K => GgmlType::Q8_0,
                _ => GgmlType::Q4_0,
            };
            *fallback_tensors += 1;
            warnings.push(format!(
                "{name}: in_dim={in_dim} không chia hết cho {QK_K}, fallback {} -> {}",
                want.label(),
                fb.label()
            ));
            return fb;
        }
        let fb = match src_ty {
            GgmlType::F32 | GgmlType::F16 => src_ty,
            _ => GgmlType::F16,
        };
        *fallback_tensors += 1;
        warnings.push(format!(
            "{name}: in_dim={in_dim} không chia hết cho {QK}, giữ ở {}",
            fb.label()
        ));
        return fb;
    }

    if want.is_legacy_quant() && !in_dim.is_multiple_of(QK) {
        let fb = match src_ty {
            GgmlType::F32 | GgmlType::F16 => src_ty,
            _ => GgmlType::F16,
        };
        *fallback_tensors += 1;
        warnings.push(format!(
            "{name}: in_dim={in_dim} không chia hết cho {QK}, giữ nguyên {}",
            fb.label()
        ));
        return fb;
    }

    want
}

/// Chọn kiểu đích cho từng tensor theo `docs/B-v1-spec.md §5.4`, `B-v2-spec.md §5.1, §5.3` và `B-ilp-quant-spec.md`.
#[allow(clippy::too_many_arguments)]
fn choose_target_type(
    name: &str,
    dims: &[usize],
    src_ty: GgmlType,
    target: QuantType,
    embed_type: Option<EmbedType>,
    plan: Option<&BTreeMap<String, GgmlType>>,
    fallback_tensors: &mut usize,
    warnings: &mut Vec<String>,
) -> Result<GgmlType> {
    if !matches!(src_ty, GgmlType::F32 | GgmlType::F16) {
        return Err(AppError::UnsupportedTensorType(src_ty.as_u32()));
    }
    let in_dim = dims.iter().skip(1).product::<usize>().max(1);

    // 1. Mọi vector norm (hoặc tensor 1D): luôn giữ nguyên F32.
    if name.ends_with("_norm.weight") || dims.len() == 1 {
        if let Some(&planned_ty) = plan.and_then(|p| p.get(name)) {
            if planned_ty != GgmlType::F32 {
                warnings.push(format!(
                    "{name}: tensor norm/1D luôn giữ ở f32 (bỏ qua plan `{}`)",
                    planned_ty.label()
                ));
            }
        }
        return Ok(GgmlType::F32);
    }

    // 1b. Nếu có kế hoạch `--plan` chứa tensor này: dùng kiểu chỉ định (vẫn qua block fallback).
    if let Some(&planned_ty) = plan.and_then(|p| p.get(name)) {
        return Ok(resolve_with_block_fallback(
            name,
            in_dim,
            planned_ty,
            src_ty,
            fallback_tensors,
            warnings,
        ));
    }

    // 2. Embedding & output: theo `--embed-type` hoặc mặc định của `target`.
    if name == "token_embd.weight" || name == "output.weight" {
        let want = embed_type
            .unwrap_or_else(|| target.default_embed_type())
            .as_ggml_type();
        return Ok(resolve_with_block_fallback(
            name,
            in_dim,
            want,
            src_ty,
            fallback_tensors,
            warnings,
        ));
    }

    // 3. Ma trận tuyến tính trong khối theo policy mixed (`Q4_K_M`) hoặc thuần (`Q4_K`/`Q6_K`/v1).
    let want = match target {
        QuantType::Q4_K_M => {
            if name.ends_with(".attn_v.weight") {
                GgmlType::Q6_K
            } else if name.ends_with(".ffn_down.weight") {
                if parse_block_layer_idx(name).is_some_and(|l| l % 2 == 0) {
                    GgmlType::Q6_K
                } else {
                    GgmlType::Q4_K
                }
            } else {
                GgmlType::Q4_K
            }
        }
        other => other.base_ggml_type(),
    };

    Ok(resolve_with_block_fallback(
        name,
        in_dim,
        want,
        src_ty,
        fallback_tensors,
        warnings,
    ))
}

struct PlannedTensor {
    name: String,
    dims: Vec<usize>,
    dst_ty: GgmlType,
    rel_offset: usize,
    dst_bytes: usize,
}

/// Chuyển đổi GGUF nguồn (`F32`/`F16`) sang `Q8_0`/`Q4_0` và tuỳ chọn kiểm chứng.
pub fn quantize_gguf(opts: &QuantizeOptions) -> Result<QuantizeStats> {
    let t0 = Instant::now();
    if opts.in_path == opts.out_path {
        return Err(AppError::InvalidInput(
            "đường dẫn --in và --out không được trùng nhau".into(),
        ));
    }

    let src = GgufFile::open_with_options(&opts.in_path, false)?;
    let src_bytes = src.file_len() as u64;

    if let Some(parent) = opts.out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|source| AppError::Io {
                path: parent.display().to_string(),
                source,
            })?;
        }
    }

    let mut metadata: BTreeMap<String, Value> = BTreeMap::new();
    for (k, v) in src.metadata().iter() {
        metadata.insert(k.clone(), v.clone());
    }
    metadata.insert(
        "general.alignment".into(),
        Value::U32(GGUF_ALIGNMENT as u32),
    );
    metadata.insert(
        "general.file_type".into(),
        Value::U32(opts.target.file_type_id()),
    );

    let plan_map = match opts.plan_path.as_deref() {
        Some(p) => Some(load_quant_plan(p)?),
        None => None,
    };

    let mut warnings = Vec::new();
    if let Some(ref pm) = plan_map {
        for pname in pm.keys() {
            if !src.tensors().contains_key(pname) {
                warnings.push(format!(
                    "plan chứa tensor `{pname}` không có trong model nguồn"
                ));
            }
        }
    }
    let mut plan = Vec::with_capacity(src.tensors().len());
    let mut cursor = 0usize;
    let mut quantized_tensors = 0usize;
    let mut fallback_tensors = 0usize;
    let mut dtype_counts: BTreeMap<String, usize> = BTreeMap::new();

    for (name, info) in src.tensors() {
        let dst_ty = choose_target_type(
            name,
            &info.dims,
            info.ty,
            opts.target,
            opts.embed_type,
            plan_map.as_ref(),
            &mut fallback_tensors,
            &mut warnings,
        )?;
        if dst_ty.is_quantized() {
            quantized_tensors += 1;
        }
        *dtype_counts.entry(dst_ty.name().to_string()).or_insert(0) += 1;
        let dst_bytes = bytes_for(dst_ty, info.n_elements()).ok_or_else(|| {
            AppError::bad_gguf(format!(
                "{name}: không tính được kích thước đích cho {}",
                dst_ty.label()
            ))
        })?;
        cursor = align_up(cursor, GGUF_ALIGNMENT);
        plan.push(PlannedTensor {
            name: name.clone(),
            dims: info.dims.clone(),
            dst_ty,
            rel_offset: cursor,
            dst_bytes,
        });
        cursor += dst_bytes;
    }
    let total_data_bytes = cursor;

    let file = File::create(&opts.out_path).map_err(|source| AppError::Io {
        path: opts.out_path.display().to_string(),
        source,
    })?;
    let mut w = GgufWriter::new(BufWriter::with_capacity(IO_BUF_BYTES, file), &opts.out_path);

    w.write_all(b"GGUF")?;
    w.write_u32(GGUF_VERSION)?;
    w.write_u64(plan.len() as u64)?;
    w.write_u64(metadata.len() as u64)?;

    for (k, v) in &metadata {
        w.write_str(k)?;
        w.write_value(v)?;
    }

    for pt in &plan {
        w.write_str(&pt.name)?;
        w.write_u32(pt.dims.len() as u32)?;
        // GGML ghi chiều nhanh nhất trước → đảo ngược từ thứ tự PyTorch.
        for &d in pt.dims.iter().rev() {
            w.write_u64(d as u64)?;
        }
        w.write_u32(pt.dst_ty.as_u32())?;
        w.write_u64(pt.rel_offset as u64)?;
    }

    let data_start = align_up(w.pos, GGUF_ALIGNMENT);
    w.write_zeros(data_start - w.pos)?;

    let mut row_f32: Vec<f32> = Vec::new();
    let mut row_out: Vec<u8> = Vec::new();

    for pt in &plan {
        let written_data = w.pos - data_start;
        if pt.rel_offset > written_data {
            w.write_zeros(pt.rel_offset - written_data)?;
        }

        let tv = src.tensor(&pt.name)?;
        let (rows, row_elems) = tensor_row_layout(&tv);
        if row_f32.len() < row_elems {
            row_f32.resize(row_elems, 0.0);
        }
        let f32_slice = &mut row_f32[..row_elems];

        let out_row_bytes = bytes_for(pt.dst_ty, row_elems as u64).ok_or_else(|| {
            AppError::bad_gguf(format!(
                "{}: không tính được kích thước hàng đích cho {}",
                pt.name,
                pt.dst_ty.label()
            ))
        })?;
        if row_out.len() < out_row_bytes {
            row_out.resize(out_row_bytes, 0);
        }
        let out_slice = &mut row_out[..out_row_bytes];

        let mut total_written_tensor = 0usize;
        for r in 0..rows {
            if tv.dims.len() <= 1 {
                crate::gguf::tensor::decode_into(tv.data, tv.ty, f32_slice)?;
            } else {
                tv.row_into(r, f32_slice)?;
            }
            encode_row(f32_slice, pt.dst_ty, out_slice)?;
            w.write_all(out_slice)?;
            total_written_tensor += out_slice.len();
        }
        if total_written_tensor != pt.dst_bytes {
            return Err(AppError::bad_gguf(format!(
                "{}: số byte ghi ra ({total_written_tensor}) khác dự kiến ({})",
                pt.name, pt.dst_bytes
            )));
        }
    }

    let final_written = w.pos - data_start;
    if final_written < total_data_bytes {
        w.write_zeros(total_data_bytes - final_written)?;
    }
    w.flush()?;

    let dst_bytes = std::fs::metadata(&opts.out_path)
        .map_err(|source| AppError::Io {
            path: opts.out_path.display().to_string(),
            source,
        })?
        .len();

    let verify = if opts.verify {
        Some(verify_quantized(&src, &opts.out_path, &metadata, &plan)?)
    } else {
        None
    };

    Ok(QuantizeStats {
        src_bytes,
        dst_bytes,
        total_tensors: plan.len(),
        quantized_tensors,
        fallback_tensors,
        dtype_counts,
        warnings,
        verify,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    })
}

fn tensor_row_layout(tv: &crate::gguf::TensorView<'_>) -> (usize, usize) {
    if tv.dims.len() <= 1 {
        (1, tv.n_elements())
    } else {
        (tv.rows(), tv.row_elems())
    }
}

pub(crate) fn encode_row(src: &[f32], dst_ty: GgmlType, dst: &mut [u8]) -> Result<()> {
    match dst_ty {
        GgmlType::F32 => {
            for (&v, chunk) in src
                .iter()
                .zip(dst.chunks_exact_mut(std::mem::size_of::<f32>()))
            {
                chunk.copy_from_slice(&v.to_le_bytes());
            }
            Ok(())
        }
        GgmlType::F16 => {
            for (&v, chunk) in src
                .iter()
                .zip(dst.chunks_exact_mut(std::mem::size_of::<u16>()))
            {
                chunk.copy_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
            }
            Ok(())
        }
        GgmlType::Q8_0 => quantize_row_q8_0_disk(src, dst),
        GgmlType::Q4_0 => quantize_row_q4_0(src, dst),
        GgmlType::Q5_0 => quantize_row_q5_0(src, dst),
        GgmlType::Iq4Nl => quantize_row_iq4_nl(src, dst),
        GgmlType::Q4_K => quantize_row_q4_k(src, dst),
        GgmlType::Q6_K => quantize_row_q6_k(src, dst),
        other => Err(AppError::UnsupportedTensorType(other.as_u32())),
    }
}

fn verify_quantized(
    src: &GgufFile,
    dst_path: &PathBuf,
    expected_meta: &BTreeMap<String, Value>,
    plan: &[PlannedTensor],
) -> Result<VerifyReport> {
    let dst_label = dst_path.display();
    let dst = GgufFile::open_with_options(dst_path, false)?;
    if dst.version() != GGUF_VERSION {
        return Err(AppError::bad_gguf(format!(
            "verify {dst_label}: phiên bản file đích là {}, mong {GGUF_VERSION}",
            dst.version()
        )));
    }
    if dst.alignment() != GGUF_ALIGNMENT {
        return Err(AppError::bad_gguf(format!(
            "verify {dst_label}: alignment đích là {}, mong {GGUF_ALIGNMENT}",
            dst.alignment()
        )));
    }
    if dst.metadata().len() != expected_meta.len() {
        return Err(AppError::bad_gguf(format!(
            "verify {dst_label}: số metadata lệch ({} vs {})",
            dst.metadata().len(),
            expected_meta.len()
        )));
    }
    for (k, v) in expected_meta {
        if dst.metadata().get(k) != Some(v) {
            return Err(AppError::bad_gguf(format!(
                "verify {dst_label}: metadata key `{k}` không khớp bản nguồn"
            )));
        }
    }
    if dst.tensors().len() != plan.len() {
        return Err(AppError::bad_gguf(format!(
            "verify {dst_label}: số tensor lệch ({} vs {})",
            dst.tensors().len(),
            plan.len()
        )));
    }

    let mut checked = 0usize;
    let mut sum_cos = 0.0f64;
    let mut worst_cos = 1.0f64;
    let mut worst_tensor = String::new();
    let mut max_abs_mean = 0.0f64;

    let mut src_row: Vec<f32> = Vec::new();
    let mut dst_row: Vec<f32> = Vec::new();

    for pt in plan {
        let dt = dst.tensor(&pt.name)?;
        if dt.shape() != pt.dims.as_slice() {
            return Err(AppError::ShapeMismatch {
                tensor: pt.name.clone(),
                expected: pt.dims.clone(),
                got: dt.shape().to_vec(),
            });
        }
        if dt.ty != pt.dst_ty {
            return Err(AppError::bad_gguf(format!(
                "verify: {} có kiểu {}, mong {}",
                pt.name,
                dt.ty.label(),
                pt.dst_ty.label()
            )));
        }

        if !pt.dst_ty.is_quantized() {
            continue;
        }

        let st = src.tensor(&pt.name)?;
        let (rows, row_elems) = tensor_row_layout(&st);
        src_row.resize(row_elems, 0.0);
        dst_row.resize(row_elems, 0.0);

        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut abs_sum = 0.0f64;

        for r in 0..rows {
            st.row_into(r, &mut src_row)?;
            dt.row_into(r, &mut dst_row)?;
            for (&a, &b) in src_row.iter().zip(dst_row.iter()) {
                if !b.is_finite() {
                    return Err(AppError::bad_gguf(format!(
                        "verify: {} chứa giá trị không hữu hạn sau lượng tử hoá",
                        pt.name
                    )));
                }
                let af = a as f64;
                let bf = b as f64;
                dot += af * bf;
                na += af * af;
                nb += bf * bf;
                abs_sum += (af - bf).abs();
            }
        }

        let n_elems = st.n_elements().max(1) as f64;
        let mean_abs = abs_sum / n_elems;
        if mean_abs > max_abs_mean {
            max_abs_mean = mean_abs;
        }

        if na > 0.0 && nb > 0.0 {
            let cos = (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0);
            let min_cos = match pt.dst_ty {
                GgmlType::Q8_0 => MIN_COS_Q8_0,
                GgmlType::Q6_K => MIN_COS_Q6_K,
                GgmlType::Q5_0 => MIN_COS_Q5_0,
                GgmlType::Iq4Nl => MIN_COS_IQ4_NL,
                GgmlType::Q4_K => MIN_COS_Q4_K,
                _ => MIN_COS_Q4_0,
            };
            if cos < min_cos {
                return Err(AppError::bad_gguf(format!(
                    "verify: {} cosine similarity quá thấp ({cos:.5} < {min_cos})",
                    pt.name
                )));
            }
            checked += 1;
            sum_cos += cos;
            if cos < worst_cos {
                worst_cos = cos;
                worst_tensor = pt.name.clone();
            }
        }
    }

    let mean_cosine = if checked > 0 {
        sum_cos / checked as f64
    } else {
        1.0
    };

    Ok(VerifyReport {
        checked_tensors: checked,
        worst_tensor,
        worst_cosine: worst_cos,
        mean_cosine,
        max_abs_mean,
    })
}

struct GgufWriter<'a> {
    out: BufWriter<File>,
    path: &'a PathBuf,
    pos: usize,
}

impl<'a> GgufWriter<'a> {
    fn new(out: BufWriter<File>, path: &'a PathBuf) -> Self {
        Self { out, path, pos: 0 }
    }

    fn io_err(&self, source: std::io::Error) -> AppError {
        AppError::Io {
            path: self.path.display().to_string(),
            source,
        }
    }

    fn write_all(&mut self, bytes: &[u8]) -> Result<()> {
        self.out.write_all(bytes).map_err(|e| self.io_err(e))?;
        self.pos += bytes.len();
        Ok(())
    }

    fn write_zeros(&mut self, n: usize) -> Result<()> {
        const ZEROS: [u8; ZERO_PAD_CHUNK] = [0u8; ZERO_PAD_CHUNK];
        let mut left = n;
        while left > 0 {
            let take = left.min(ZEROS.len());
            self.write_all(&ZEROS[..take])?;
            left -= take;
        }
        Ok(())
    }

    fn write_u8(&mut self, v: u8) -> Result<()> {
        self.write_all(&[v])
    }

    fn write_u32(&mut self, v: u32) -> Result<()> {
        self.write_all(&v.to_le_bytes())
    }

    fn write_u64(&mut self, v: u64) -> Result<()> {
        self.write_all(&v.to_le_bytes())
    }

    fn write_str(&mut self, s: &str) -> Result<()> {
        let b = s.as_bytes();
        self.write_u64(b.len() as u64)?;
        self.write_all(b)
    }

    fn write_value(&mut self, v: &Value) -> Result<()> {
        self.write_u32(value_tag(v))?;
        self.write_typed_value(v)
    }

    fn write_typed_value(&mut self, v: &Value) -> Result<()> {
        match v {
            Value::U8(x) => self.write_u8(*x),
            Value::I8(x) => self.write_u8(*x as u8),
            Value::U16(x) => self.write_all(&x.to_le_bytes()),
            Value::I16(x) => self.write_all(&x.to_le_bytes()),
            Value::U32(x) => self.write_u32(*x),
            Value::I32(x) => self.write_all(&x.to_le_bytes()),
            Value::F32(x) => self.write_all(&x.to_le_bytes()),
            Value::Bool(b) => self.write_u8(u8::from(*b)),
            Value::String(s) => self.write_str(s),
            Value::Array(arr) => self.write_array(arr),
            Value::U64(x) => self.write_u64(*x),
            Value::I64(x) => self.write_all(&x.to_le_bytes()),
            Value::F64(x) => self.write_all(&x.to_le_bytes()),
        }
    }

    fn write_array(&mut self, arr: &ArrayValue) -> Result<()> {
        self.write_u32(arr.elem_type)?;
        self.write_u64(arr.items.len() as u64)?;
        for item in &arr.items {
            self.write_typed_value(item)?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        self.out.flush().map_err(|e| self.io_err(e))
    }
}

fn value_tag(v: &Value) -> u32 {
    match v {
        Value::U8(_) => 0,
        Value::I8(_) => 1,
        Value::U16(_) => 2,
        Value::I16(_) => 3,
        Value::U32(_) => 4,
        Value::I32(_) => 5,
        Value::F32(_) => 6,
        Value::Bool(_) => 7,
        Value::String(_) => 8,
        Value::Array(_) => 9,
        Value::U64(_) => 10,
        Value::I64(_) => 11,
        Value::F64(_) => 12,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testkit::Builder;

    #[test]
    fn test_non_256_fallback_and_q4_k_m_policy() {
        // d=640 (640 % 256 != 0, % 32 == 0) và I=2048 (2048 % 256 == 0) như Part A 78M.
        let d = 640usize;
        let i = 2048usize;
        let v = 32usize;
        let h = 8usize;
        let hd = 80usize;
        let kvw = 4 * hd;
        let val = |k: usize| ((k as f32) * 0.019).sin() * 0.25;
        let ones = |_: usize| 1.0f32;

        let mut b = Builder::new()
            .kv_str("general.architecture", "llama")
            .kv_u32("llama.block_count", 2)
            .kv_u32("llama.embedding_length", d as u32)
            .kv_u32("llama.feed_forward_length", i as u32)
            .kv_u32("llama.attention.head_count", h as u32)
            .kv_u32("llama.attention.head_count_kv", 4)
            .kv_u32("llama.attention.key_length", hd as u32)
            .kv_u32("llama.attention.value_length", hd as u32)
            .kv_u32("llama.vocab_size", v as u32)
            .kv_bool("llama.tie_word_embeddings", true)
            .f16_tensor("token_embd.weight", vec![v, d], val)
            .f32_tensor("output_norm.weight", vec![d], ones);

        for layer in 0..2 {
            let p = |s: &str| format!("blk.{layer}.{s}");
            b = b
                .f32_tensor(&p("attn_norm.weight"), vec![d], ones)
                .f16_tensor(&p("attn_q.weight"), vec![d, d], val)
                .f16_tensor(&p("attn_k.weight"), vec![kvw, d], val)
                .f16_tensor(&p("attn_v.weight"), vec![kvw, d], val)
                .f16_tensor(&p("attn_output.weight"), vec![d, d], val)
                .f32_tensor(&p("ffn_norm.weight"), vec![d], ones)
                .f16_tensor(&p("ffn_gate.weight"), vec![i, d], val)
                .f16_tensor(&p("ffn_up.weight"), vec![i, d], val)
                .f16_tensor(&p("ffn_down.weight"), vec![d, i], val);
        }

        let dir = std::env::temp_dir();
        let src_path = dir.join(format!("mmq_fallback_src_{}.gguf", std::process::id()));
        let dst_path = dir.join(format!("mmq_fallback_q4km_{}.gguf", std::process::id()));
        std::fs::write(&src_path, b.build(32)).unwrap();

        let stats = quantize_gguf(&QuantizeOptions {
            in_path: src_path.clone(),
            out_path: dst_path.clone(),
            target: QuantType::Q4_K_M,
            embed_type: None,
            plan_path: None,
            verify: true,
        })
        .unwrap();

        assert!(stats.fallback_tensors > 0);
        assert!(stats.verify.is_some());

        let g = GgufFile::open_with_options(&dst_path, false).unwrap();
        assert_eq!(g.tensor("token_embd.weight").unwrap().ty, GgmlType::Q8_0);
        assert_eq!(g.tensor("blk.0.attn_v.weight").unwrap().ty, GgmlType::Q8_0);
        assert_eq!(g.tensor("blk.0.attn_q.weight").unwrap().ty, GgmlType::Q4_0);
        assert_eq!(
            g.tensor("blk.0.ffn_down.weight").unwrap().ty,
            GgmlType::Q6_K
        );
        assert_eq!(
            g.tensor("blk.1.ffn_down.weight").unwrap().ty,
            GgmlType::Q4_K
        );

        std::fs::remove_file(&src_path).ok();
        std::fs::remove_file(&dst_path).ok();
    }
}
