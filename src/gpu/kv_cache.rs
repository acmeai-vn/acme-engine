//! KV cache trên VRAM (`F32` / `F16` / `Q8` per-head) và đồng bộ 2 chiều GPU ↔ CPU (`docs/B-v3-spec.md §7.2`).

use std::cell::RefCell;

use crate::error::{AppError, Result};
use crate::gpu::device::{bytes_to_f32_slice, f32_slice_to_bytes, GpuContext};
use crate::kv_cache::{kv_q8_groups_per_head, KvCache, KvMode, KvType};
use crate::model::ModelConfig;

/// KV cache cấp phát trước toàn bộ trên VRAM (`[n_layers, n_ctx, kv_width]`).
pub struct GpuKvCache {
    pub k_buf: wgpu::Buffer,
    pub v_buf: wgpu::Buffer,
    pub k_scales: wgpu::Buffer,
    pub v_scales: wgpu::Buffer,
    pub shift_tmp_k: Option<wgpu::Buffer>,
    pub shift_tmp_v: Option<wgpu::Buffer>,
    pub shift_tmp_ks: Option<wgpu::Buffer>,
    pub shift_tmp_vs: Option<wgpu::Buffer>,

    staging_k: wgpu::Buffer,
    staging_v: wgpu::Buffer,
    staging_ks: Option<wgpu::Buffer>,
    staging_vs: Option<wgpu::Buffer>,
    staging_max_tokens: usize,
    host_scratch: RefCell<SyncHostScratch>,

    pub n_layers: usize,
    pub n_ctx: usize,
    pub n_kv_heads: usize,
    pub q8_groups_per_head: usize,
    pub head_dim: usize,
    pub kv_width: usize,
    pub kv_type: KvType,
    pub kv_mode: KvMode,
    pub total_bytes: u64,
}

#[derive(Default)]
struct SyncHostScratch {
    k_bytes: Vec<u8>,
    v_bytes: Vec<u8>,
    ks_f32: Vec<f32>,
    vs_f32: Vec<f32>,
}

impl std::fmt::Debug for GpuKvCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuKvCache")
            .field("n_layers", &self.n_layers)
            .field("n_ctx", &self.n_ctx)
            .field("kv_type", &self.kv_type)
            .field("kv_mode", &self.kv_mode)
            .field("total_bytes", &self.total_bytes)
            .finish()
    }
}

impl GpuKvCache {
    /// Tạo `GpuKvCache` cho `n_layers` lớp trên GPU.
    pub fn new(
        ctx: &GpuContext,
        cfg: &ModelConfig,
        n_layers: usize,
        n_ctx: usize,
        kv_type: KvType,
        kv_mode: KvMode,
        staging_chunk_cap: usize,
    ) -> Result<Self> {
        if n_ctx == 0 || n_layers == 0 {
            return Err(AppError::InvalidInput(
                "GpuKvCache yêu cầu n_ctx > 0 và n_layers > 0".into(),
            ));
        }
        let kv_width = cfg.kv_width();
        let hd = cfg.head_dim;
        if hd > 256 {
            return Err(AppError::Gpu(format!(
                "Flash-Attention GPU hiện hỗ trợ head_dim <= 256 (nhận {hd})"
            )));
        }
        if kv_type == KvType::F16 && !kv_width.is_multiple_of(2) {
            return Err(AppError::Gpu(format!(
                "KV F16 trên GPU yêu cầu kv_width chẵn (nhận {kv_width})"
            )));
        }
        if kv_type == KvType::Q8 && (!hd.is_multiple_of(4) || !kv_width.is_multiple_of(4)) {
            return Err(AppError::Gpu(format!(
                "KV Q8 trên GPU yêu cầu head_dim chia hết cho 4 (nhận {hd})"
            )));
        }

        if kv_type == KvType::KvBits {
            return Err(AppError::Unsupported(
                "wgpu chưa hỗ trợ KVBits (dùng --gpu-backend vulkan hoặc --device cpu)".into(),
            ));
        }

        let elem_bytes = match kv_type {
            KvType::F32 => 4usize,
            KvType::F16 => 2usize,
            KvType::Q8 => 1usize,
            KvType::KvBits => 1usize,
        };
        let q8_groups_per_head = kv_q8_groups_per_head(hd);
        let scales_per_token = cfg.n_kv_heads * q8_groups_per_head;
        let total_elems = n_layers * n_ctx * kv_width;
        let kv_bytes = ((total_elems * elem_bytes).max(16)).div_ceil(4) * 4;
        let total_scales = n_layers * n_ctx * scales_per_token;
        let scale_bytes = if kv_type == KvType::Q8 {
            ((total_scales * 4).max(16)).div_ceil(4) * 4
        } else {
            16
        };

        let kv_usage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST;
        let k_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-kv-k"),
            size: kv_bytes as u64,
            usage: kv_usage,
            mapped_at_creation: false,
        });
        let v_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-kv-v"),
            size: kv_bytes as u64,
            usage: kv_usage,
            mapped_at_creation: false,
        });
        let k_scales = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-kv-k-scales"),
            size: scale_bytes as u64,
            usage: kv_usage,
            mapped_at_creation: false,
        });
        let v_scales = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-kv-v-scales"),
            size: scale_bytes as u64,
            usage: kv_usage,
            mapped_at_creation: false,
        });

        let mut total_bytes = (kv_bytes as u64) * 2 + (scale_bytes as u64) * 2;

        let (shift_tmp_k, shift_tmp_v, shift_tmp_ks, shift_tmp_vs) =
            if let KvMode::Shift { sink_tokens } = kv_mode {
                let stride = ((n_ctx - sink_tokens) / 4).max(1);
                let moved = n_ctx.saturating_sub(sink_tokens + stride).max(1);
                let tmp_kv_bytes = ((moved * kv_width * elem_bytes).max(16)).div_ceil(4) * 4;
                let tmp_s_bytes = if kv_type == KvType::Q8 {
                    ((moved * scales_per_token * 4).max(16)).div_ceil(4) * 4
                } else {
                    16
                };
                total_bytes += (tmp_kv_bytes as u64) * 2 + (tmp_s_bytes as u64) * 2;
                (
                    Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("gpu-kv-shift-tmp-k"),
                        size: tmp_kv_bytes as u64,
                        usage: wgpu::BufferUsages::STORAGE,
                        mapped_at_creation: false,
                    })),
                    Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("gpu-kv-shift-tmp-v"),
                        size: tmp_kv_bytes as u64,
                        usage: wgpu::BufferUsages::STORAGE,
                        mapped_at_creation: false,
                    })),
                    Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("gpu-kv-shift-tmp-ks"),
                        size: tmp_s_bytes as u64,
                        usage: wgpu::BufferUsages::STORAGE,
                        mapped_at_creation: false,
                    })),
                    Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("gpu-kv-shift-tmp-vs"),
                        size: tmp_s_bytes as u64,
                        usage: wgpu::BufferUsages::STORAGE,
                        mapped_at_creation: false,
                    })),
                )
            } else {
                (None, None, None, None)
            };

        let staging_max_tokens = staging_chunk_cap.clamp(1, n_ctx);
        let stage_kv_bytes = (n_layers * staging_max_tokens * kv_width * elem_bytes)
            .max(16)
            .div_ceil(4)
            * 4;
        let staging_k = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-kv-stage-k"),
            size: stage_kv_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging_v = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-kv-stage-v"),
            size: stage_kv_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (staging_ks, staging_vs) = if kv_type == KvType::Q8 {
            let stage_s_bytes = (n_layers * staging_max_tokens * scales_per_token * 4)
                .max(16)
                .div_ceil(4)
                * 4;
            (
                Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gpu-kv-stage-ks"),
                    size: stage_s_bytes as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })),
                Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gpu-kv-stage-vs"),
                    size: stage_s_bytes as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            k_buf,
            v_buf,
            k_scales,
            v_scales,
            shift_tmp_k,
            shift_tmp_v,
            shift_tmp_ks,
            shift_tmp_vs,
            staging_k,
            staging_v,
            staging_ks,
            staging_vs,
            staging_max_tokens,
            host_scratch: RefCell::new(SyncHostScratch::default()),
            n_layers,
            n_ctx,
            n_kv_heads: cfg.n_kv_heads,
            q8_groups_per_head,
            head_dim: hd,
            kv_width,
            kv_type,
            kv_mode,
            total_bytes,
        })
    }

    fn elem_bytes(&self) -> usize {
        match self.kv_type {
            KvType::F32 => 4,
            KvType::F16 => 2,
            KvType::Q8 => 1,
            KvType::KvBits => 1,
        }
    }

    /// Cắt lùi độ dài logic trên GPU (`0` copy VRAM, `0` cấp phát).
    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        if new_len > self.n_ctx {
            return Err(AppError::ContextOverflow {
                pos: new_len,
                ctx: self.n_ctx,
            });
        }
        Ok(())
    }

    pub fn kv_type_code(&self) -> u32 {
        match self.kv_type {
            KvType::F32 => 0,
            KvType::F16 => 1,
            KvType::Q8 => 2,
            KvType::KvBits => 3,
        }
    }

    /// Tải dải vị trí `[start_pos .. start_pos + count)` từ GPU về `KvCache` CPU (Hybrid mode).
    pub fn download_range_to_cpu(
        &self,
        ctx: &GpuContext,
        cpu_kv: &mut KvCache,
        start_pos: usize,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        if count > self.staging_max_tokens {
            let mut off = 0usize;
            while off < count {
                let sub = (count - off).min(self.staging_max_tokens);
                self.download_range_to_cpu(ctx, cpu_kv, start_pos + off, sub)?;
                off += sub;
            }
            return Ok(());
        }

        let row_bytes = self.kv_width * self.elem_bytes();
        let scales_per_tok = self.n_kv_heads * self.q8_groups_per_head;
        let chunk_kv_bytes = count * row_bytes;
        let chunk_s_bytes = count * scales_per_tok * 4;
        let total_kv_bytes = self.n_layers * chunk_kv_bytes;
        let total_s_bytes = self.n_layers * chunk_s_bytes;

        let mut enc = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("kv-download-encoder"),
            });

        for layer in 0..self.n_layers {
            let src_kv_off = ((layer * self.n_ctx + start_pos) * row_bytes) as u64;
            let dst_kv_off = (layer * chunk_kv_bytes) as u64;
            enc.copy_buffer_to_buffer(
                &self.k_buf,
                src_kv_off,
                &self.staging_k,
                dst_kv_off,
                chunk_kv_bytes as u64,
            );
            enc.copy_buffer_to_buffer(
                &self.v_buf,
                src_kv_off,
                &self.staging_v,
                dst_kv_off,
                chunk_kv_bytes as u64,
            );

            if let (Some(sks), Some(svs)) = (&self.staging_ks, &self.staging_vs) {
                let src_s_off = ((layer * self.n_ctx + start_pos) * scales_per_tok * 4) as u64;
                let dst_s_off = (layer * chunk_s_bytes) as u64;
                enc.copy_buffer_to_buffer(
                    &self.k_scales,
                    src_s_off,
                    sks,
                    dst_s_off,
                    chunk_s_bytes as u64,
                );
                enc.copy_buffer_to_buffer(
                    &self.v_scales,
                    src_s_off,
                    svs,
                    dst_s_off,
                    chunk_s_bytes as u64,
                );
            }
        }
        ctx.queue.submit(Some(enc.finish()));

        let k_slice = self.staging_k.slice(..total_kv_bytes as u64);
        let v_slice = self.staging_v.slice(..total_kv_bytes as u64);
        let (tx_k, rx_k) = std::sync::mpsc::channel();
        let (tx_v, rx_v) = std::sync::mpsc::channel();
        k_slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx_k.send(r);
        });
        v_slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx_v.send(r);
        });

        let (rx_ks, rx_vs) = if let (Some(sks), Some(svs)) = (&self.staging_ks, &self.staging_vs) {
            let (tx_ks, rx_ks) = std::sync::mpsc::channel();
            let (tx_vs, rx_vs) = std::sync::mpsc::channel();
            sks.slice(..total_s_bytes as u64)
                .map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx_ks.send(r);
                });
            svs.slice(..total_s_bytes as u64)
                .map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx_vs.send(r);
                });
            (Some(rx_ks), Some(rx_vs))
        } else {
            (None, None)
        };

        ctx.poll_wait()?;
        rx_k.recv()
            .map_err(|e| AppError::Gpu(format!("map k recv: {e}")))?
            .map_err(|e| AppError::Gpu(format!("map k async: {e}")))?;
        rx_v.recv()
            .map_err(|e| AppError::Gpu(format!("map v recv: {e}")))?
            .map_err(|e| AppError::Gpu(format!("map v async: {e}")))?;

        let k_view = k_slice.get_mapped_range();
        let v_view = v_slice.get_mapped_range();

        let host = &mut *self.host_scratch.borrow_mut();
        if let (Some(rx_ks), Some(rx_vs), Some(sks), Some(svs)) =
            (rx_ks, rx_vs, &self.staging_ks, &self.staging_vs)
        {
            rx_ks
                .recv()
                .map_err(|e| AppError::Gpu(format!("map ks recv: {e}")))?
                .map_err(|e| AppError::Gpu(format!("map ks async: {e}")))?;
            rx_vs
                .recv()
                .map_err(|e| AppError::Gpu(format!("map vs recv: {e}")))?
                .map_err(|e| AppError::Gpu(format!("map vs async: {e}")))?;

            let ks_view = sks.slice(..total_s_bytes as u64).get_mapped_range();
            let vs_view = svs.slice(..total_s_bytes as u64).get_mapped_range();
            let total_scales = self.n_layers * count * scales_per_tok;
            host.ks_f32.resize(total_scales, 0.0);
            host.vs_f32.resize(total_scales, 0.0);
            bytes_to_f32_slice(&ks_view, &mut host.ks_f32)?;
            bytes_to_f32_slice(&vs_view, &mut host.vs_f32)?;
            drop(ks_view);
            drop(vs_view);

            let scales_per_layer = count * scales_per_tok;
            for layer in 0..self.n_layers {
                let k_off = layer * chunk_kv_bytes;
                let s_off = layer * scales_per_layer;
                cpu_kv.copy_range_from_gpu_bytes(
                    layer,
                    start_pos..start_pos + count,
                    &k_view[k_off..k_off + chunk_kv_bytes],
                    &v_view[k_off..k_off + chunk_kv_bytes],
                    &host.ks_f32[s_off..s_off + scales_per_layer],
                    &host.vs_f32[s_off..s_off + scales_per_layer],
                )?;
            }
            sks.unmap();
            svs.unmap();
        } else {
            for layer in 0..self.n_layers {
                let k_off = layer * chunk_kv_bytes;
                cpu_kv.copy_range_from_gpu_bytes(
                    layer,
                    start_pos..start_pos + count,
                    &k_view[k_off..k_off + chunk_kv_bytes],
                    &v_view[k_off..k_off + chunk_kv_bytes],
                    &[],
                    &[],
                )?;
            }
        }

        drop(k_view);
        drop(v_view);
        self.staging_k.unmap();
        self.staging_v.unmap();
        Ok(())
    }

    /// Đẩy dải `[start_pos .. start_pos + count)` từ `KvCache` CPU lên GPU (khi chat multi-turn).
    pub fn upload_range_from_cpu(
        &self,
        ctx: &GpuContext,
        cpu_kv: &KvCache,
        start_pos: usize,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let row_bytes = self.kv_width * self.elem_bytes();
        let host = &mut *self.host_scratch.borrow_mut();

        for layer in 0..self.n_layers {
            host.k_bytes.clear();
            host.v_bytes.clear();
            host.ks_f32.clear();
            host.vs_f32.clear();
            cpu_kv.copy_range_to_gpu_bytes(
                layer,
                start_pos..start_pos + count,
                &mut host.k_bytes,
                &mut host.v_bytes,
                &mut host.ks_f32,
                &mut host.vs_f32,
            )?;
            let kv_off = ((layer * self.n_ctx + start_pos) * row_bytes) as u64;
            ctx.queue.write_buffer(&self.k_buf, kv_off, &host.k_bytes);
            ctx.queue.write_buffer(&self.v_buf, kv_off, &host.v_bytes);

            if self.kv_type == KvType::Q8 {
                let scales_per_tok = self.n_kv_heads * self.q8_groups_per_head;
                let mut scale_bytes = Vec::with_capacity(host.ks_f32.len() * 4);
                let s_off = ((layer * self.n_ctx + start_pos) * scales_per_tok * 4) as u64;
                f32_slice_to_bytes(&host.ks_f32, &mut scale_bytes);
                ctx.queue.write_buffer(&self.k_scales, s_off, &scale_bytes);
                f32_slice_to_bytes(&host.vs_f32, &mut scale_bytes);
                ctx.queue.write_buffer(&self.v_scales, s_off, &scale_bytes);
            }
        }
        Ok(())
    }
}
