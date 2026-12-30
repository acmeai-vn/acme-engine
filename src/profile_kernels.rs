//! Đo vi mô độ trễ kernel `matvec` decode và dung lượng thật theo từng backend
//! phục vụ bộ giải ILP hai ràng buộc (`docs/B-ilp-quant-spec.md`).
//!
//! Giữ **0 crate mới**, **0 proc-macro**, và **0 `unsafe`** (mọi Vulkan FFI nằm trong `gpu_vk/`).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use crate::error::{AppError, Result};
use crate::gguf::tensor::bytes_for;
use crate::gguf::{GgmlType, GgufFile, TensorView};
use crate::gpu_backend::{row_byte_strides, GPU_ALIGN};
use crate::gpu_config::{DeviceMode, GpuBackend};
use crate::json::JsonValue;
use crate::model::repack::{RepackWidth, RepackedMatrix};
use crate::model::ModelConfig;
use crate::ops::kquants::{BlockQ8_K, QK_K};
use crate::ops::matvec::{matvec_repacked_prequant_with, matvec_with};
use crate::ops::norm::{rmsnorm_quantize_q8_0, rmsnorm_quantize_q8_k};
use crate::ops::quant::{BlockQ8_0, QK};
use crate::ops::{KernelKind, KernelTable, QuantScratch};
use crate::quantize::encode_row;
use crate::thread_pool::{default_threads, ThreadPool};

const DEFAULT_ITERS: usize = 80;
const DEFAULT_WARMUP: usize = 12;
const SYNTHETIC_UNIQUE_ROWS: usize = 16;

/// Cấu hình chạy lệnh `engine profile-kernels`.
#[derive(Debug, Clone)]
pub struct ProfileKernelsConfig {
    pub model_path: PathBuf,
    pub device: DeviceMode,
    pub gpu_backend: GpuBackend,
    pub gpu_adapter: Option<String>,
    pub threads: Option<usize>,
    pub kernel: KernelKind,
    pub repack_width: RepackWidth,
    pub iters: usize,
    pub warmup: usize,
    /// `None` tự động chọn: `false` cho Vulkan (tránh hiệu ứng domino tắt `dp4a`/`MUL_MAT_ADD`), `true` cho CPU.
    pub include_f16: Option<bool>,
}

/// Số đo chi phí của 1 `(group, format)`.
#[derive(Debug, Clone)]
pub struct KernelFormatMetrics {
    pub latency_us: f64,
    pub disk_bytes: u64,
    pub cpu_repack_bytes: u64,
    pub vk_vram_bytes: u64,
}

/// Một nhóm thực thi độc nhất (`qkv_fused`, `qk_fused`, `v_split`, ...).
#[derive(Debug, Clone)]
pub struct KernelGroupProfile {
    pub rows: usize,
    pub cols: usize,
    pub formats: BTreeMap<String, KernelFormatMetrics>,
}

/// Thông tin tensor tuyến tính 2D xuất ra trong `kernel_profile.json`.
#[derive(Debug, Clone)]
pub struct ProfileTensorEntry {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub role: String,
    pub layer: Option<usize>,
    pub eligible: Vec<String>,
}

/// Báo cáo tổng hợp `kernel_profile.json` (`schema_version = 1`).
#[derive(Debug, Clone)]
pub struct KernelProfileReport {
    pub model: String,
    pub arch: String,
    pub backend: String,
    pub device_name: String,
    pub repack_width: usize,
    pub threads: usize,
    pub iters: usize,
    pub warmup: usize,
    pub include_f16: bool,
    pub tied_embeddings: bool,
    pub n_layers: usize,
    pub d_model: usize,
    pub q_width: usize,
    pub kv_width: usize,
    pub ffn_len: usize,
    pub vocab: usize,
    pub act_quant_q8_0_us: f64,
    pub act_quant_q8_k_us: f64,
    pub groups: BTreeMap<String, KernelGroupProfile>,
    pub tensors: Vec<ProfileTensorEntry>,
}

impl KernelProfileReport {
    /// Xuất JSON chuẩn RFC 8259 (`schema_version = 1`, không BOM).
    pub fn to_json_string(&self) -> String {
        let mut group_entries = Vec::with_capacity(self.groups.len());
        for (gname, g) in &self.groups {
            let mut fmt_entries = Vec::with_capacity(g.formats.len());
            for (fname, m) in &g.formats {
                fmt_entries.push((
                    fname.as_str(),
                    JsonValue::object([
                        ("latency_us", JsonValue::Number(m.latency_us)),
                        ("disk_bytes", JsonValue::Number(m.disk_bytes as f64)),
                        (
                            "cpu_repack_bytes",
                            JsonValue::Number(m.cpu_repack_bytes as f64),
                        ),
                        ("vk_vram_bytes", JsonValue::Number(m.vk_vram_bytes as f64)),
                    ]),
                ));
            }
            group_entries.push((
                gname.as_str(),
                JsonValue::object([
                    ("rows", JsonValue::Number(g.rows as f64)),
                    ("cols", JsonValue::Number(g.cols as f64)),
                    ("formats", JsonValue::object(fmt_entries)),
                ]),
            ));
        }

        let tensor_items: Vec<JsonValue> = self
            .tensors
            .iter()
            .map(|t| {
                let layer_val = match t.layer {
                    Some(l) => JsonValue::Number(l as f64),
                    None => JsonValue::Null,
                };
                let elig = JsonValue::Array(
                    t.eligible
                        .iter()
                        .map(|s| JsonValue::String(s.clone()))
                        .collect(),
                );
                JsonValue::object([
                    ("name", JsonValue::String(t.name.clone())),
                    ("rows", JsonValue::Number(t.rows as f64)),
                    ("cols", JsonValue::Number(t.cols as f64)),
                    ("role", JsonValue::String(t.role.clone())),
                    ("layer", layer_val),
                    ("eligible", elig),
                ])
            })
            .collect();

        JsonValue::object([
            ("schema_version", JsonValue::Number(1.0)),
            ("model", JsonValue::String(self.model.clone())),
            ("arch", JsonValue::String(self.arch.clone())),
            ("backend", JsonValue::String(self.backend.clone())),
            ("device_name", JsonValue::String(self.device_name.clone())),
            ("repack_width", JsonValue::Number(self.repack_width as f64)),
            ("threads", JsonValue::Number(self.threads as f64)),
            ("iters", JsonValue::Number(self.iters as f64)),
            ("warmup", JsonValue::Number(self.warmup as f64)),
            ("include_f16", JsonValue::Bool(self.include_f16)),
            ("tied_embeddings", JsonValue::Bool(self.tied_embeddings)),
            ("n_layers", JsonValue::Number(self.n_layers as f64)),
            ("d_model", JsonValue::Number(self.d_model as f64)),
            ("q_width", JsonValue::Number(self.q_width as f64)),
            ("kv_width", JsonValue::Number(self.kv_width as f64)),
            ("ffn_len", JsonValue::Number(self.ffn_len as f64)),
            ("vocab", JsonValue::Number(self.vocab as f64)),
            (
                "act_quant_q8_0_us",
                JsonValue::Number(self.act_quant_q8_0_us),
            ),
            (
                "act_quant_q8_k_us",
                JsonValue::Number(self.act_quant_q8_k_us),
            ),
            ("groups", JsonValue::object(group_entries)),
            ("tensors", JsonValue::Array(tensor_items)),
        ])
        .to_json_string()
    }
}

/// Kích thước byte trên đĩa GGUF cho ma trận `[rows, cols]`.
pub fn disk_bytes(ty: GgmlType, rows: usize, cols: usize) -> Option<u64> {
    let elems = (rows as u64).checked_mul(cols as u64)?;
    bytes_for(ty, elems).map(|b| b as u64)
}

/// Kích thước byte thực tế trong RAM sau repack `W4`/`W8` (`engine/src/model/repack.rs`).
pub fn cpu_repack_bytes(ty: GgmlType, rows: usize, cols: usize, width: RepackWidth) -> Option<u64> {
    let w = width.resolve();
    let (tile_rows, block_elems, tile_bytes) = match (ty, w) {
        (GgmlType::Q4_K, 4) => (4usize, QK_K, 592usize),
        (GgmlType::Q6_K, 4) => (4, QK_K, 848),
        (GgmlType::Q8_0, 4) => (4, QK, 144),
        (GgmlType::Q4_0, 4) => (4, QK, 80),
        (GgmlType::Q5_0, 4) => (4, QK, 96),
        (GgmlType::Iq4Nl, 4) => (4, QK, 80),
        (GgmlType::Q4_K, 8) => (8, QK_K, 1184),
        (GgmlType::Q6_K, 8) => (8, QK_K, 1696),
        (GgmlType::Q8_0, 8) => (8, QK, 288),
        (GgmlType::Q4_0, 8) => (8, QK, 160),
        (GgmlType::Q5_0, 8) => (8, QK, 192),
        (GgmlType::Iq4Nl, 8) => (8, QK, 160),
        (GgmlType::F16 | GgmlType::F32, _) => return disk_bytes(ty, rows, cols),
        _ => return None,
    };
    if cols == 0 || !cols.is_multiple_of(block_elems) {
        return None;
    }
    let tiles = rows.div_ceil(tile_rows) as u64;
    let nb = (cols / block_elems) as u64;
    tiles.checked_mul(nb)?.checked_mul(tile_bytes as u64)
}

/// Kích thước byte thực tế trên Vulkan VRAM (`uvec4` 8-block packing cho `Q8_0`/`Q4_0` ở `v7.1`).
pub fn vk_vram_bytes(ty: GgmlType, rows: usize, cols: usize) -> Option<u64> {
    match ty {
        GgmlType::Q5_0 => {
            if cols == 0 || !cols.is_multiple_of(QK) {
                return None;
            }
            let n_blocks = cols / QK;
            let n_groups = n_blocks / 8;
            let rem = n_blocks % 8;
            let tail_v4 = if rem > 0 { 3 + rem } else { 0 };
            let gpu_row = (n_groups * 11 + tail_v4) * 16;
            (rows as u64).checked_mul(gpu_row as u64)
        }
        GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Iq4Nl => {
            if cols == 0 || !cols.is_multiple_of(QK) {
                return None;
            }
            let n_blocks = cols / QK;
            let n_groups = n_blocks / 8;
            let rem = n_blocks % 8;
            let q_words = if ty == GgmlType::Q8_0 { 8usize } else { 4usize };
            let group_words = 4 + 8 * q_words;
            let tail_words = if rem > 0 { 4 + rem * q_words } else { 0 };
            let gpu_row = ((n_groups * group_words + tail_words) * std::mem::size_of::<u32>())
                .div_ceil(GPU_ALIGN)
                * GPU_ALIGN;
            (rows as u64).checked_mul(gpu_row as u64)
        }
        GgmlType::Q6_K => {
            if cols == 0 || !cols.is_multiple_of(QK_K) {
                return None;
            }
            let n_blocks = cols / QK_K;
            let n_groups = n_blocks / 8;
            let rem = n_blocks % 8;
            let tail_v4 = if rem > 0 { 1 + rem * 13 } else { 0 };
            let gpu_row = (n_groups * 105 + tail_v4) * 16;
            (rows as u64).checked_mul(gpu_row as u64)
        }
        _ => {
            let (_, gpu_row) = row_byte_strides(ty, cols).ok()?;
            (rows as u64).checked_mul(gpu_row as u64)
        }
    }
}

fn eligible_formats(cols: usize, include_f16: bool) -> Vec<GgmlType> {
    let mut out = Vec::new();
    if cols.is_multiple_of(QK_K) {
        out.extend([
            GgmlType::Q4_0,
            GgmlType::Iq4Nl,
            GgmlType::Q5_0,
            GgmlType::Q4_K,
            GgmlType::Q6_K,
            GgmlType::Q8_0,
        ]);
    } else if cols.is_multiple_of(QK) {
        out.extend([
            GgmlType::Q4_0,
            GgmlType::Iq4Nl,
            GgmlType::Q5_0,
            GgmlType::Q8_0,
        ]);
    }
    if include_f16 {
        out.push(GgmlType::F16);
    }
    if out.is_empty() {
        out.push(GgmlType::F32);
    }
    out
}

fn parse_tensor_role(name: &str) -> (String, Option<usize>) {
    if name == "token_embd.weight" {
        return ("token_embd".into(), None);
    }
    if name == "output.weight" {
        return ("output".into(), None);
    }
    if let Some(rest) = name.strip_prefix("blk.") {
        if let Some((idx_str, suffix)) = rest.split_once('.') {
            let layer = idx_str.parse::<usize>().ok();
            let role = suffix.strip_suffix(".weight").unwrap_or(suffix).to_string();
            return (role, layer);
        }
    }
    ("other".into(), None)
}

fn synth_matrix_bytes(ty: GgmlType, rows: usize, cols: usize) -> Result<Vec<u8>> {
    let row_bytes = bytes_for(ty, cols as u64).ok_or_else(|| {
        AppError::bad_gguf(format!("không tính được row_bytes cho {}", ty.label()))
    })?;
    let unique = rows.clamp(1, SYNTHETIC_UNIQUE_ROWS);
    let mut f32_row = vec![0.0f32; cols];
    let mut out = vec![0u8; rows * row_bytes];
    for r in 0..unique {
        for (c, slot) in f32_row.iter_mut().enumerate() {
            let x = ((r * 131 + c * 17) as f32) * 0.013;
            *slot = ((x.sin() * 0.45) + ((x * 0.37).cos() * 0.25)) * 0.08;
        }
        let dst = &mut out[r * row_bytes..(r + 1) * row_bytes];
        encode_row(&f32_row, ty, dst)?;
    }
    for r in unique..rows {
        let src_idx = r % unique;
        let (left, right) = out.split_at_mut(r * row_bytes);
        let src = &left[src_idx * row_bytes..(src_idx + 1) * row_bytes];
        right[..row_bytes].copy_from_slice(src);
    }
    Ok(out)
}

fn unique_groups(cfg: &ModelConfig) -> Vec<(&'static str, usize, usize)> {
    let d = cfg.d_model;
    let qw = cfg.q_width();
    let kvw = cfg.kv_width();
    let ff = cfg.ffn_len;
    vec![
        ("qkv_fused", qw + 2 * kvw, d),
        ("qk_fused", qw + kvw, d),
        ("q_split", qw, d),
        ("k_split", kvw, d),
        ("v_split", kvw, d),
        ("attn_out", d, qw),
        ("ffn_gate_up_fused", ff * 2, d),
        ("ffn_gate_split", ff, d),
        ("ffn_down", d, ff),
        ("lm_head", cfg.vocab, d),
    ]
}

fn profile_cpu(
    cfg: &ProfileKernelsConfig,
    mcfg: &ModelConfig,
    groups_def: &[(&'static str, usize, usize)],
    include_f16: bool,
) -> Result<(String, f64, f64, BTreeMap<String, KernelGroupProfile>)> {
    let n_threads = cfg.threads.unwrap_or_else(default_threads).max(1);
    let pool = ThreadPool::new(n_threads);
    let kernels = KernelTable::resolve(Some(cfg.kernel))?;
    let warmup = cfg.warmup.max(1);
    let iters = cfg.iters.max(1);

    let max_cols = groups_def
        .iter()
        .map(|&(_, _, c)| c)
        .max()
        .unwrap_or(mcfg.d_model)
        .max(mcfg.d_model);
    let max_rows = groups_def
        .iter()
        .map(|&(_, r, _)| r)
        .max()
        .unwrap_or(mcfg.d_model);

    let x: Vec<f32> = (0..max_cols)
        .map(|i| ((i as f32) * 0.031).sin() * 0.25)
        .collect();
    let norm_w = vec![1.0f32; mcfg.d_model];
    let mut x_q8 = vec![BlockQ8_0::default(); max_cols.div_ceil(QK)];
    let mut x_q8k = vec![BlockQ8_K::default(); max_cols.div_ceil(QK_K)];
    let mut out = vec![0.0f32; max_rows];

    let act_quant_q8_0_us = if mcfg.d_model.is_multiple_of(QK) {
        for _ in 0..warmup {
            rmsnorm_quantize_q8_0(&x[..mcfg.d_model], &norm_w, mcfg.rms_eps, &mut x_q8)?;
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            rmsnorm_quantize_q8_0(&x[..mcfg.d_model], &norm_w, mcfg.rms_eps, &mut x_q8)?;
        }
        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
    } else {
        0.0
    };

    let act_quant_q8_k_us = if mcfg.d_model.is_multiple_of(QK_K) {
        for _ in 0..warmup {
            rmsnorm_quantize_q8_k(&x[..mcfg.d_model], &norm_w, mcfg.rms_eps, &mut x_q8k)?;
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            rmsnorm_quantize_q8_k(&x[..mcfg.d_model], &norm_w, mcfg.rms_eps, &mut x_q8k)?;
        }
        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
    } else {
        0.0
    };

    let mut groups = BTreeMap::new();
    for &(gname, rows, cols) in groups_def {
        let mut formats = BTreeMap::new();
        for ty in eligible_formats(cols, include_f16) {
            let raw = synth_matrix_bytes(ty, rows, cols)?;
            let dims = [rows, cols];
            let view = TensorView::with_name(&raw, &dims, ty, gname);
            let latency_us = if ty.is_quantized() {
                let rep = RepackedMatrix::from_view_with_width(&view, cfg.repack_width)?
                    .ok_or_else(|| {
                        AppError::InvalidInput(format!(
                            "repack thất bại cho {gname} ({})",
                            ty.label()
                        ))
                    })?;
                let nb_q8 = if ty.is_legacy_quant() { cols / QK } else { 0 };
                let nb_q8k = if ty.is_kquant() { cols / QK_K } else { 0 };
                for _ in 0..warmup {
                    matvec_repacked_prequant_with(
                        &rep,
                        &x_q8[..nb_q8],
                        &x_q8k[..nb_q8k],
                        &mut out[..rows],
                        &kernels,
                        &pool,
                    )?;
                }
                let t0 = Instant::now();
                for _ in 0..iters {
                    matvec_repacked_prequant_with(
                        &rep,
                        &x_q8[..nb_q8],
                        &x_q8k[..nb_q8k],
                        &mut out[..rows],
                        &kernels,
                        &pool,
                    )?;
                }
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            } else {
                let mut qs = QuantScratch {
                    q8: &mut x_q8,
                    q8k: &mut x_q8k,
                };
                for _ in 0..warmup {
                    matvec_with(
                        &view,
                        &x[..cols],
                        &mut qs,
                        &mut out[..rows],
                        &kernels,
                        &pool,
                    )?;
                }
                let t0 = Instant::now();
                for _ in 0..iters {
                    matvec_with(
                        &view,
                        &x[..cols],
                        &mut qs,
                        &mut out[..rows],
                        &kernels,
                        &pool,
                    )?;
                }
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            };

            let d_bytes = disk_bytes(ty, rows, cols).unwrap_or(0);
            let r_bytes = cpu_repack_bytes(ty, rows, cols, cfg.repack_width).unwrap_or(d_bytes);
            let v_bytes = vk_vram_bytes(ty, rows, cols).unwrap_or(d_bytes);
            formats.insert(
                ty.name().to_string(),
                KernelFormatMetrics {
                    latency_us,
                    disk_bytes: d_bytes,
                    cpu_repack_bytes: r_bytes,
                    vk_vram_bytes: v_bytes,
                },
            );
        }
        groups.insert(
            gname.to_string(),
            KernelGroupProfile {
                rows,
                cols,
                formats,
            },
        );
    }

    let dev_name = format!("CPU ({} threads, {:?})", n_threads, kernels.kind);
    Ok((dev_name, act_quant_q8_0_us, act_quant_q8_k_us, groups))
}

#[cfg(feature = "gpu-vulkan")]
fn try_profile_vulkan(
    cfg: &ProfileKernelsConfig,
    mcfg: &ModelConfig,
    groups_def: &[(&'static str, usize, usize)],
    include_f16: bool,
) -> Result<(String, BTreeMap<String, KernelGroupProfile>)> {
    use std::sync::Arc;

    use ash::vk;

    use crate::gpu_backend::f32_slice_to_bytes;
    use crate::gpu_vk::buffer::VkMatrix;
    use crate::gpu_vk::memory::MemoryPoolKind;
    use crate::gpu_vk::{VkArenaAllocator, VkContext, VkPipelines};

    let ctx = Arc::new(VkContext::new(cfg.gpu_adapter.as_deref())?);
    let arena = VkArenaAllocator::new(Arc::clone(&ctx));
    let pipelines = VkPipelines::new(Arc::clone(&ctx))?;

    let max_cols = groups_def
        .iter()
        .map(|&(_, _, c)| c)
        .max()
        .unwrap_or(mcfg.d_model);
    let max_rows = groups_def
        .iter()
        .map(|&(_, r, _)| r)
        .max()
        .unwrap_or(mcfg.d_model);

    let dev_rw = vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST;
    let x_f32_vec: Vec<f32> = (0..max_cols)
        .map(|i| ((i as f32) * 0.031).sin() * 0.25)
        .collect();
    let mut x_f32_bytes = Vec::new();
    f32_slice_to_bytes(&x_f32_vec, &mut x_f32_bytes);
    let x_f32_buf = arena.create_storage_from_bytes(&x_f32_bytes, vk::BufferUsageFlags::empty())?;
    let x_q8_bytes = vec![0u8; (max_cols.div_ceil(QK) * 40).max(64)];
    let x_q8_buf = arena.create_storage_from_bytes(&x_q8_bytes, vk::BufferUsageFlags::empty())?;
    let y_buf = arena.allocate_buffer(
        ((max_rows * std::mem::size_of::<f32>()).max(64)) as u64,
        dev_rw,
        MemoryPoolKind::DeviceLocal,
    )?;
    let dummy_buf = arena.allocate_buffer(64, dev_rw, MemoryPoolKind::DeviceLocal)?;

    let mut groups = BTreeMap::new();
    for &(gname, rows, cols) in groups_def {
        let mut formats = BTreeMap::new();
        for ty in eligible_formats(cols, include_f16) {
            let raw = synth_matrix_bytes(ty, rows, cols)?;
            let dims = [rows, cols];
            let view = TensorView::with_name(&raw, &dims, ty, gname);
            let max_range =
                usize::try_from(ctx.caps.max_storage_buffer_range).unwrap_or(usize::MAX);
            let vk_mat = VkMatrix::upload(&arena, &view, max_range)?;

            let prefer_dp4a = pipelines.supports_dp4a(ty);
            let pipe = pipelines.matvec_pipeline(ty, prefer_dp4a)?;
            let rows_per_wg = pipelines.matvec_rows_per_wg(ty, prefer_dp4a);
            let x_buf = if prefer_dp4a { &x_q8_buf } else { &x_f32_buf };

            let mut latency_us = 0.0f64;
            for slab in &vk_mat.slabs {
                let gx = (slab.row_count as u32).div_ceil(rows_per_wg);
                let push = if prefer_dp4a || matches!(ty, GgmlType::F32 | GgmlType::F16) {
                    [
                        cols as u32,
                        slab.row_count as u32,
                        slab.row_start as u32,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ]
                } else {
                    [
                        cols as u32,
                        slab.row_count as u32,
                        slab.row_start as u32,
                        1,
                        0,
                        0,
                        rows as u32,
                        0,
                    ]
                };
                latency_us += pipelines.dispatch_repeated_us(
                    pipe,
                    &dummy_buf,
                    &[&slab.buffer, x_buf, &y_buf],
                    &push,
                    (gx, 1, 1),
                    cfg.warmup.max(1),
                    cfg.iters.max(1),
                )?;
            }

            let d_bytes = disk_bytes(ty, rows, cols).unwrap_or(0);
            let r_bytes = cpu_repack_bytes(ty, rows, cols, cfg.repack_width).unwrap_or(d_bytes);
            let v_bytes = vk_mat.total_bytes;
            formats.insert(
                ty.name().to_string(),
                KernelFormatMetrics {
                    latency_us,
                    disk_bytes: d_bytes,
                    cpu_repack_bytes: r_bytes,
                    vk_vram_bytes: v_bytes,
                },
            );
        }
        groups.insert(
            gname.to_string(),
            KernelGroupProfile {
                rows,
                cols,
                formats,
            },
        );
    }

    Ok((ctx.info.name.clone(), groups))
}

/// Chạy đo kernel vi mô cho toàn bộ nhóm thực thi độc nhất của `cfg.model_path`.
pub fn profile_kernels(cfg: &ProfileKernelsConfig) -> Result<KernelProfileReport> {
    let gguf = GgufFile::open_with_options(&cfg.model_path, false)?;
    let mcfg = ModelConfig::from_metadata(gguf.metadata())?;
    let tied_embeddings = mcfg.tie_embeddings || !gguf.tensors().contains_key("output.weight");
    let groups_def = unique_groups(&mcfg);

    if cfg.device != DeviceMode::Cpu && cfg.gpu_backend == GpuBackend::Cuda {
        return Err(AppError::Gpu(
            "profile-kernels chưa hỗ trợ trực tiếp `--gpu-backend cuda` (dùng vulkan hoặc cpu)"
                .into(),
        ));
    }
    let want_vulkan = cfg.device != DeviceMode::Cpu && cfg.gpu_backend != GpuBackend::Wgpu;
    #[cfg_attr(not(feature = "gpu-vulkan"), allow(unused_mut))]
    let mut use_backend = "cpu";
    #[cfg_attr(not(feature = "gpu-vulkan"), allow(unused_mut))]
    let mut vk_result: Option<(String, BTreeMap<String, KernelGroupProfile>)> = None;

    if want_vulkan {
        #[cfg(feature = "gpu-vulkan")]
        {
            let inc_f16 = cfg.include_f16.unwrap_or(false);
            match try_profile_vulkan(cfg, &mcfg, &groups_def, inc_f16) {
                Ok(res) => {
                    use_backend = "vulkan";
                    vk_result = Some(res);
                }
                Err(e) if cfg.device == DeviceMode::Gpu => return Err(e),
                Err(_) => {}
            }
        }
        #[cfg(not(feature = "gpu-vulkan"))]
        {
            if cfg.device == DeviceMode::Gpu {
                return Err(AppError::Gpu(
                    "binary chưa biên dịch với `--features gpu-vulkan`".into(),
                ));
            }
        }
    }

    let include_f16 = cfg.include_f16.unwrap_or(use_backend != "vulkan");
    let iters = if cfg.iters == 0 {
        DEFAULT_ITERS
    } else {
        cfg.iters
    };
    let warmup = if cfg.warmup == 0 {
        DEFAULT_WARMUP
    } else {
        cfg.warmup
    };

    let (device_name, act_quant_q8_0_us, act_quant_q8_k_us, groups) =
        if let Some((name, g)) = vk_result {
            (name, 0.0, 0.0, g)
        } else {
            let mut cpu_cfg = cfg.clone();
            cpu_cfg.iters = iters;
            cpu_cfg.warmup = warmup;
            profile_cpu(&cpu_cfg, &mcfg, &groups_def, include_f16)?
        };

    let mut tensors = Vec::new();
    for (name, info) in gguf.tensors() {
        if info.dims.len() != 2 || name.ends_with("_norm.weight") {
            continue;
        }
        let rows = info.dims[0];
        let cols = info.dims[1];
        let (role, layer) = parse_tensor_role(name);
        let eligible = eligible_formats(cols, include_f16)
            .into_iter()
            .map(|t| t.name().to_string())
            .collect();
        tensors.push(ProfileTensorEntry {
            name: name.clone(),
            rows,
            cols,
            role,
            layer,
            eligible,
        });
    }

    let model_name = cfg
        .model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.gguf")
        .to_string();

    let q_width = mcfg.q_width();
    let kv_width = mcfg.kv_width();
    Ok(KernelProfileReport {
        model: model_name,
        arch: mcfg.arch,
        backend: use_backend.to_string(),
        device_name,
        repack_width: cfg.repack_width.resolve(),
        threads: cfg.threads.unwrap_or_else(default_threads).max(1),
        iters,
        warmup,
        include_f16,
        tied_embeddings,
        n_layers: mcfg.n_layers,
        d_model: mcfg.d_model,
        q_width,
        kv_width,
        ffn_len: mcfg.ffn_len,
        vocab: mcfg.vocab,
        act_quant_q8_0_us,
        act_quant_q8_k_us,
        groups,
        tensors,
    })
}
