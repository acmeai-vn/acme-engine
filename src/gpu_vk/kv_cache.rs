//! KV cache trên VRAM Vulkan (`F32` / `F16` / `Q8_G`) và đồng bộ 2 chiều GPU ↔ CPU (`docs/B-v7-spec.md`).

use std::cell::RefCell;
use std::sync::Arc;

use ash::vk;

use crate::error::{AppError, Result};
use crate::gpu_backend::{bytes_to_f32_slice, f32_slice_to_bytes};
use crate::gpu_vk::device::VkContext;
use crate::gpu_vk::memory::{MemoryPoolKind, VkAllocatedBuffer, VkArenaAllocator};
use crate::kv_cache::{kv_q8_groups_per_head, KvCache, KvMode, KvType};
use crate::model::ModelConfig;

/// KV cache cấp phát trước toàn bộ trên Vulkan (`[n_layers, n_ctx, kv_width]`).
pub struct VkKvCache {
    pub k_buf: VkAllocatedBuffer,
    pub v_buf: VkAllocatedBuffer,
    pub k_scales: VkAllocatedBuffer,
    pub v_scales: VkAllocatedBuffer,
    pub shift_tmp_k: Option<VkAllocatedBuffer>,
    pub shift_tmp_v: Option<VkAllocatedBuffer>,
    pub shift_tmp_ks: Option<VkAllocatedBuffer>,
    pub shift_tmp_vs: Option<VkAllocatedBuffer>,

    staging_k: Option<VkAllocatedBuffer>,
    staging_v: Option<VkAllocatedBuffer>,
    staging_ks: Option<VkAllocatedBuffer>,
    staging_vs: Option<VkAllocatedBuffer>,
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
    pub kvbits_rank: usize,
    pub total_bytes: u64,
}

#[derive(Default)]
struct SyncHostScratch {
    k_bytes: Vec<u8>,
    v_bytes: Vec<u8>,
    ks_f32: Vec<f32>,
    vs_f32: Vec<f32>,
    tmp_bytes: Vec<u8>,
}

impl std::fmt::Debug for VkKvCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VkKvCache")
            .field("n_layers", &self.n_layers)
            .field("n_ctx", &self.n_ctx)
            .field("kv_type", &self.kv_type)
            .field("kv_mode", &self.kv_mode)
            .field("total_bytes", &self.total_bytes)
            .finish()
    }
}

impl VkKvCache {
    pub fn new(
        arena: &Arc<VkArenaAllocator>,
        cfg: &ModelConfig,
        n_layers: usize,
        n_ctx: usize,
        kv_type: KvType,
        kv_mode: KvMode,
        staging_chunk_cap: usize,
    ) -> Result<Self> {
        Self::new_with_kvbits(
            arena,
            cfg,
            n_layers,
            n_ctx,
            kv_type,
            kv_mode,
            staging_chunk_cap,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_kvbits(
        arena: &Arc<VkArenaAllocator>,
        cfg: &ModelConfig,
        n_layers: usize,
        n_ctx: usize,
        kv_type: KvType,
        kv_mode: KvMode,
        staging_chunk_cap: usize,
        kvbits_rank: usize,
    ) -> Result<Self> {
        if n_ctx == 0 || n_layers == 0 {
            return Err(AppError::InvalidInput(
                "VkKvCache yêu cầu n_ctx > 0 và n_layers > 0".into(),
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
        if kv_type == KvType::KvBits && (kvbits_rank < 32 || !kvbits_rank.is_multiple_of(32)) {
            return Err(AppError::InvalidInput(format!(
                "VkKvCache KvBits yêu cầu rank bội số 32 >= 32 (nhận {kvbits_rank})"
            )));
        }

        let f32_bytes = std::mem::size_of::<f32>();
        let elem_bytes = match kv_type {
            KvType::F32 => f32_bytes,
            KvType::F16 => std::mem::size_of::<u16>(),
            KvType::Q8 | KvType::KvBits => 1usize,
        };
        let q8_groups_per_head = kv_q8_groups_per_head(hd);
        let scales_per_token = cfg.n_kv_heads * q8_groups_per_head;
        let (kv_bytes, scale_bytes) = if kv_type == KvType::KvBits {
            let q_bytes_per_tok = kvbits_rank / 2;
            let n_grp = kvbits_rank / 32;
            let s_words_per_tok = n_grp.div_ceil(2);
            (
                ((n_layers * n_ctx * q_bytes_per_tok).max(16)).div_ceil(4) * 4,
                ((n_layers * n_ctx * s_words_per_tok * 4).max(16)).div_ceil(4) * 4,
            )
        } else {
            let total_elems = n_layers * n_ctx * kv_width;
            let kb = ((total_elems * elem_bytes).max(16)).div_ceil(4) * 4;
            let total_scales = n_layers * n_ctx * scales_per_token;
            let sb = if kv_type == KvType::Q8 {
                ((total_scales * f32_bytes).max(16)).div_ceil(4) * 4
            } else {
                16
            };
            (kb, sb)
        };

        let kv_usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let k_buf =
            arena.allocate_buffer(kv_bytes as u64, kv_usage, MemoryPoolKind::DeviceLocal)?;
        let v_buf =
            arena.allocate_buffer(kv_bytes as u64, kv_usage, MemoryPoolKind::DeviceLocal)?;
        let k_scales =
            arena.allocate_buffer(scale_bytes as u64, kv_usage, MemoryPoolKind::DeviceLocal)?;
        let v_scales =
            arena.allocate_buffer(scale_bytes as u64, kv_usage, MemoryPoolKind::DeviceLocal)?;

        let mut total_bytes = (kv_bytes as u64) * 2 + (scale_bytes as u64) * 2;

        let (shift_tmp_k, shift_tmp_v, shift_tmp_ks, shift_tmp_vs) =
            if let KvMode::Shift { sink_tokens } = kv_mode {
                let stride = ((n_ctx - sink_tokens) / 4).max(1);
                let moved = n_ctx.saturating_sub(sink_tokens + stride).max(1);
                let tmp_kv_bytes = ((moved * kv_width * elem_bytes).max(16)).div_ceil(4) * 4;
                let tmp_s_bytes = if kv_type == KvType::Q8 {
                    ((moved * scales_per_token * f32_bytes).max(16)).div_ceil(4) * 4
                } else {
                    16
                };
                total_bytes += (tmp_kv_bytes as u64) * 2 + (tmp_s_bytes as u64) * 2;
                (
                    Some(arena.allocate_buffer(
                        tmp_kv_bytes as u64,
                        vk::BufferUsageFlags::STORAGE_BUFFER,
                        MemoryPoolKind::DeviceLocal,
                    )?),
                    Some(arena.allocate_buffer(
                        tmp_kv_bytes as u64,
                        vk::BufferUsageFlags::STORAGE_BUFFER,
                        MemoryPoolKind::DeviceLocal,
                    )?),
                    Some(arena.allocate_buffer(
                        tmp_s_bytes as u64,
                        vk::BufferUsageFlags::STORAGE_BUFFER,
                        MemoryPoolKind::DeviceLocal,
                    )?),
                    Some(arena.allocate_buffer(
                        tmp_s_bytes as u64,
                        vk::BufferUsageFlags::STORAGE_BUFFER,
                        MemoryPoolKind::DeviceLocal,
                    )?),
                )
            } else {
                (None, None, None, None)
            };

        let staging_max_tokens = staging_chunk_cap.clamp(1, n_ctx);
        let needs_staging = !k_buf.is_host_cached() || !k_buf.is_host_mapped();
        let (staging_k, staging_v, staging_ks, staging_vs) = if needs_staging {
            let stage_kv_bytes = (n_layers * staging_max_tokens * kv_width * elem_bytes)
                .max(16)
                .div_ceil(4)
                * 4;
            let stage_usage =
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
            let sk = Some(arena.allocate_buffer(
                stage_kv_bytes as u64,
                stage_usage,
                MemoryPoolKind::HostStaging,
            )?);
            let sv = Some(arena.allocate_buffer(
                stage_kv_bytes as u64,
                stage_usage,
                MemoryPoolKind::HostStaging,
            )?);
            let (sks, svs) = if kv_type == KvType::Q8 {
                let stage_s_bytes = (n_layers * staging_max_tokens * scales_per_token * 4)
                    .max(16)
                    .div_ceil(4)
                    * 4;
                (
                    Some(arena.allocate_buffer(
                        stage_s_bytes as u64,
                        stage_usage,
                        MemoryPoolKind::HostStaging,
                    )?),
                    Some(arena.allocate_buffer(
                        stage_s_bytes as u64,
                        stage_usage,
                        MemoryPoolKind::HostStaging,
                    )?),
                )
            } else {
                (None, None)
            };
            (sk, sv, sks, svs)
        } else {
            (None, None, None, None)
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
            kvbits_rank,
            total_bytes,
        })
    }

    fn elem_bytes(&self) -> usize {
        match self.kv_type {
            KvType::F32 => 4,
            KvType::F16 => 2,
            KvType::Q8 | KvType::KvBits => 1,
        }
    }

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
        ctx: &VkContext,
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

        let f32_bytes = std::mem::size_of::<f32>();
        let row_bytes = if self.kv_type == KvType::KvBits {
            self.kvbits_rank / 2
        } else {
            self.kv_width * self.elem_bytes()
        };
        let scales_per_tok = if self.kv_type == KvType::KvBits {
            (self.kvbits_rank / 32).div_ceil(2)
        } else {
            self.n_kv_heads * self.q8_groups_per_head
        };
        let chunk_kv_bytes = count * row_bytes;
        let chunk_s_bytes = count * scales_per_tok * f32_bytes;
        let total_kv_bytes = self.n_layers * chunk_kv_bytes;
        let total_s_bytes = self.n_layers * chunk_s_bytes;

        let host = &mut *self.host_scratch.borrow_mut();
        host.k_bytes.resize(total_kv_bytes, 0);
        host.v_bytes.resize(total_kv_bytes, 0);

        if self.k_buf.is_host_cached() {
            for layer in 0..self.n_layers {
                let src_kv_off = (layer * self.n_ctx + start_pos) * row_bytes;
                let dst_off = layer * chunk_kv_bytes;
                self.k_buf.read_bytes_at(
                    src_kv_off,
                    &mut host.k_bytes[dst_off..dst_off + chunk_kv_bytes],
                )?;
                self.v_buf.read_bytes_at(
                    src_kv_off,
                    &mut host.v_bytes[dst_off..dst_off + chunk_kv_bytes],
                )?;
            }
            if self.kv_type == KvType::Q8 || self.kv_type == KvType::KvBits {
                let total_scales = self.n_layers * count * scales_per_tok;
                host.ks_f32.resize(total_scales, 0.0);
                host.vs_f32.resize(total_scales, 0.0);
                host.tmp_bytes.resize(total_s_bytes, 0);
                for (src_buf, dst_vec) in [
                    (&self.k_scales, &mut host.ks_f32),
                    (&self.v_scales, &mut host.vs_f32),
                ] {
                    for layer in 0..self.n_layers {
                        let src_s_off =
                            (layer * self.n_ctx + start_pos) * scales_per_tok * f32_bytes;
                        let dst_off = layer * chunk_s_bytes;
                        src_buf.read_bytes_at(
                            src_s_off,
                            &mut host.tmp_bytes[dst_off..dst_off + chunk_s_bytes],
                        )?;
                    }
                    bytes_to_f32_slice(&host.tmp_bytes[..total_s_bytes], dst_vec)?;
                }
            }
        } else {
            let (sk, sv) = self
                .staging_k
                .as_ref()
                .zip(self.staging_v.as_ref())
                .ok_or_else(|| AppError::Gpu("thiếu staging KV cho dGPU".into()))?;
            ctx.submit_one_shot(|dev, cmd| {
                for layer in 0..self.n_layers {
                    let src_kv_off = ((layer * self.n_ctx + start_pos) * row_bytes) as u64;
                    let dst_kv_off = (layer * chunk_kv_bytes) as u64;
                    let reg = [vk::BufferCopy::default()
                        .src_offset(src_kv_off)
                        .dst_offset(dst_kv_off)
                        .size(chunk_kv_bytes as u64)];
                    // SAFETY: copy vùng KV đã đồng bộ sang staging buffer.
                    unsafe {
                        dev.cmd_copy_buffer(cmd, self.k_buf.handle(), sk.handle(), &reg);
                        dev.cmd_copy_buffer(cmd, self.v_buf.handle(), sv.handle(), &reg);
                    }
                    if let (Some(sks), Some(svs)) = (&self.staging_ks, &self.staging_vs) {
                        let src_s_off =
                            ((layer * self.n_ctx + start_pos) * scales_per_tok * 4) as u64;
                        let dst_s_off = (layer * chunk_s_bytes) as u64;
                        let s_reg = [vk::BufferCopy::default()
                            .src_offset(src_s_off)
                            .dst_offset(dst_s_off)
                            .size(chunk_s_bytes as u64)];
                        // SAFETY: copy scales Q8_G sang staging.
                        unsafe {
                            dev.cmd_copy_buffer(cmd, self.k_scales.handle(), sks.handle(), &s_reg);
                            dev.cmd_copy_buffer(cmd, self.v_scales.handle(), svs.handle(), &s_reg);
                        }
                    }
                }
            })?;
            sk.read_bytes_at(0, &mut host.k_bytes[..total_kv_bytes])?;
            sv.read_bytes_at(0, &mut host.v_bytes[..total_kv_bytes])?;
            if let (Some(sks), Some(svs)) = (&self.staging_ks, &self.staging_vs) {
                let total_scales = self.n_layers * count * scales_per_tok;
                host.ks_f32.resize(total_scales, 0.0);
                host.vs_f32.resize(total_scales, 0.0);
                host.tmp_bytes.resize(total_s_bytes, 0);
                sks.read_bytes_at(0, &mut host.tmp_bytes[..total_s_bytes])?;
                bytes_to_f32_slice(&host.tmp_bytes[..total_s_bytes], &mut host.ks_f32)?;
                svs.read_bytes_at(0, &mut host.tmp_bytes[..total_s_bytes])?;
                bytes_to_f32_slice(&host.tmp_bytes[..total_s_bytes], &mut host.vs_f32)?;
            }
        }

        let scales_per_layer = count * scales_per_tok;
        for layer in 0..self.n_layers {
            let k_off = layer * chunk_kv_bytes;
            if self.kv_type == KvType::Q8 || self.kv_type == KvType::KvBits {
                let s_off = layer * scales_per_layer;
                cpu_kv.copy_range_from_gpu_bytes(
                    layer,
                    start_pos..start_pos + count,
                    &host.k_bytes[k_off..k_off + chunk_kv_bytes],
                    &host.v_bytes[k_off..k_off + chunk_kv_bytes],
                    &host.ks_f32[s_off..s_off + scales_per_layer],
                    &host.vs_f32[s_off..s_off + scales_per_layer],
                )?;
            } else {
                cpu_kv.copy_range_from_gpu_bytes(
                    layer,
                    start_pos..start_pos + count,
                    &host.k_bytes[k_off..k_off + chunk_kv_bytes],
                    &host.v_bytes[k_off..k_off + chunk_kv_bytes],
                    &[],
                    &[],
                )?;
            }
        }
        Ok(())
    }

    /// Đẩy dải `[start_pos .. start_pos + count)` từ `KvCache` CPU lên GPU.
    pub fn upload_range_from_cpu(
        &self,
        ctx: &VkContext,
        cpu_kv: &KvCache,
        start_pos: usize,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        if count > self.staging_max_tokens && !self.k_buf.is_host_mapped() {
            let mut off = 0usize;
            while off < count {
                let sub = (count - off).min(self.staging_max_tokens);
                self.upload_range_from_cpu(ctx, cpu_kv, start_pos + off, sub)?;
                off += sub;
            }
            return Ok(());
        }

        let row_bytes = if self.kv_type == KvType::KvBits {
            self.kvbits_rank / 2
        } else {
            self.kv_width * self.elem_bytes()
        };
        let scales_per_tok = if self.kv_type == KvType::KvBits {
            (self.kvbits_rank / 32).div_ceil(2)
        } else {
            self.n_kv_heads * self.q8_groups_per_head
        };
        let host = &mut *self.host_scratch.borrow_mut();

        if self.k_buf.is_host_cached() {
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
                let kv_off = (layer * self.n_ctx + start_pos) * row_bytes;
                self.k_buf.write_bytes_at(kv_off, &host.k_bytes)?;
                self.v_buf.write_bytes_at(kv_off, &host.v_bytes)?;
                if self.kv_type == KvType::Q8 || self.kv_type == KvType::KvBits {
                    let s_off = (layer * self.n_ctx + start_pos) * scales_per_tok * 4;
                    f32_slice_to_bytes(&host.ks_f32, &mut host.tmp_bytes);
                    self.k_scales.write_bytes_at(s_off, &host.tmp_bytes)?;
                    f32_slice_to_bytes(&host.vs_f32, &mut host.tmp_bytes);
                    self.v_scales.write_bytes_at(s_off, &host.tmp_bytes)?;
                }
            }
            return Ok(());
        }

        let (sk, sv) = self
            .staging_k
            .as_ref()
            .zip(self.staging_v.as_ref())
            .ok_or_else(|| AppError::Gpu("thiếu staging KV cho dGPU".into()))?;
        let chunk_kv_bytes = count * row_bytes;
        let chunk_s_bytes = count * scales_per_tok * 4;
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
            let dst_off = layer * chunk_kv_bytes;
            sk.write_bytes_at(dst_off, &host.k_bytes)?;
            sv.write_bytes_at(dst_off, &host.v_bytes)?;
            if let (Some(sks), Some(svs)) = (&self.staging_ks, &self.staging_vs) {
                let s_off = layer * chunk_s_bytes;
                f32_slice_to_bytes(&host.ks_f32, &mut host.tmp_bytes);
                sks.write_bytes_at(s_off, &host.tmp_bytes)?;
                f32_slice_to_bytes(&host.vs_f32, &mut host.tmp_bytes);
                svs.write_bytes_at(s_off, &host.tmp_bytes)?;
            }
        }

        ctx.submit_one_shot(|dev, cmd| {
            for layer in 0..self.n_layers {
                let src_kv_off = (layer * chunk_kv_bytes) as u64;
                let dst_kv_off = ((layer * self.n_ctx + start_pos) * row_bytes) as u64;
                let reg = [vk::BufferCopy::default()
                    .src_offset(src_kv_off)
                    .dst_offset(dst_kv_off)
                    .size(chunk_kv_bytes as u64)];
                // SAFETY: nạp KV từ staging vào `VkKvCache` device-local.
                unsafe {
                    dev.cmd_copy_buffer(cmd, sk.handle(), self.k_buf.handle(), &reg);
                    dev.cmd_copy_buffer(cmd, sv.handle(), self.v_buf.handle(), &reg);
                }
                if let (Some(sks), Some(svs)) = (&self.staging_ks, &self.staging_vs) {
                    let src_s_off = (layer * chunk_s_bytes) as u64;
                    let dst_s_off = ((layer * self.n_ctx + start_pos) * scales_per_tok * 4) as u64;
                    let s_reg = [vk::BufferCopy::default()
                        .src_offset(src_s_off)
                        .dst_offset(dst_s_off)
                        .size(chunk_s_bytes as u64)];
                    // SAFETY: nạp Q8 scales từ staging vào VRAM.
                    unsafe {
                        dev.cmd_copy_buffer(cmd, sks.handle(), self.k_scales.handle(), &s_reg);
                        dev.cmd_copy_buffer(cmd, svs.handle(), self.v_scales.handle(), &s_reg);
                    }
                }
            }
        })
    }
}
