//! Thực thi suy luận trên GPU (`GpuSession` / `GpuScratch`) với 0 cấp phát VRAM trong vòng lặp decode (`docs/B-v3-spec.md §7.3–7.4`).

use std::num::NonZeroU64;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::error::{AppError, Result};
use crate::gpu::buffer::{
    create_storage_buffer_from_bytes, GpuFfnUpWeights, GpuLayerWeights, GpuMatrix, GpuModel,
    GpuQkvWeights,
};
use crate::gpu::device::{bytes_to_f32_slice, f32_slice_to_bytes, GpuContext};
use crate::gpu::kv_cache::GpuKvCache;
use crate::gpu::pipelines::GpuPipelines;
use crate::kv_cache::{KvCache, KvMode, KvType};
use crate::model::{Model, ModelConfig};
use crate::ops::RopeLayout;

pub use crate::gpu_backend::GPU_TOPK_MAX;
use crate::gpu_backend::{GPU_ARGMAX_MAX_VOCAB, GPU_ARGMAX_MAX_WGS};

struct UniformRing {
    buffer: wgpu::Buffer,
    slot_stride: usize,
    cap_slots: usize,
    used_slots: usize,
    cpu_bytes: Vec<u8>,
}

impl UniformRing {
    fn new(ctx: &GpuContext, cap_slots: usize) -> Self {
        let slot_stride = ctx
            .device
            .limits()
            .min_uniform_buffer_offset_alignment
            .max(64) as usize;
        let total = cap_slots * slot_stride;
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-uniform-ring"),
            size: total as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            buffer,
            slot_stride,
            cap_slots,
            used_slots: 0,
            cpu_bytes: vec![0u8; total],
        }
    }

    fn reset(&mut self) {
        self.used_slots = 0;
    }

    fn push_words(&mut self, words: &[u32]) -> Result<u32> {
        let byte_len = std::mem::size_of_val(words);
        if byte_len > self.slot_stride {
            return Err(AppError::Gpu(format!(
                "uniform struct {byte_len} B vượt quá slot_stride {}",
                self.slot_stride
            )));
        }
        if self.used_slots >= self.cap_slots {
            return Err(AppError::Gpu(format!(
                "vượt quá số slot uniform trong 1 submit ({})",
                self.cap_slots
            )));
        }
        let slot = self.used_slots;
        self.used_slots += 1;
        let base = slot * self.slot_stride;
        for (i, &w) in words.iter().enumerate() {
            self.cpu_bytes[base + i * 4..base + (i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        Ok(base as u32)
    }

    fn flush(&self, queue: &wgpu::Queue) {
        if self.used_slots > 0 {
            let end = self.used_slots * self.slot_stride;
            queue.write_buffer(&self.buffer, 0, &self.cpu_bytes[..end]);
        }
    }

    fn binding_resource(&self) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(wgpu::BufferBinding {
            buffer: &self.buffer,
            offset: 0,
            size: NonZeroU64::new(self.slot_stride as u64),
        })
    }
}

enum LayerQkvBgs {
    FusedQkv(Vec<wgpu::BindGroup>),
    FusedQkSplitV {
        qk: Vec<wgpu::BindGroup>,
        v: Vec<wgpu::BindGroup>,
    },
    Split {
        q: Vec<wgpu::BindGroup>,
        k: Vec<wgpu::BindGroup>,
        v: Vec<wgpu::BindGroup>,
    },
}

enum LayerFfnUpBgs {
    Fused(Vec<wgpu::BindGroup>),
    Split {
        gate: Vec<wgpu::BindGroup>,
        up: Vec<wgpu::BindGroup>,
    },
}

struct LayerBindGroups {
    attn_norm: wgpu::BindGroup,
    qkv: LayerQkvBgs,
    q_norm: Option<wgpu::BindGroup>,
    k_norm: Option<wgpu::BindGroup>,
    rope_q: wgpu::BindGroup,
    rope_k: wgpu::BindGroup,
    qk_norm_rope: wgpu::BindGroup,
    kv_append: wgpu::BindGroup,
    flash_attn: wgpu::BindGroup,
    attn_out: Vec<wgpu::BindGroup>,
    ffn_norm_fused: wgpu::BindGroup,
    ffn_gate_up: LayerFfnUpBgs,
    swiglu: wgpu::BindGroup,
    ffn_down: Vec<wgpu::BindGroup>,
    ffn_res: wgpu::BindGroup,
}

/// Phiên thực thi trên GPU (`GpuModel` + `GpuKvCache` + `GpuScratch` + `BindGroup` cấp phát trước).
pub struct GpuSession {
    pub ctx: Arc<GpuContext>,
    pub pipes: GpuPipelines,
    pub model: GpuModel,
    pub kv: GpuKvCache,

    x_buf: wgpu::Buffer,
    _scratch_bufs: [wgpu::Buffer; 10],
    logits_buf: wgpu::Buffer,

    logits_staging: wgpu::Buffer,
    cand_out_buf: wgpu::Buffer,
    cand_staging: wgpu::Buffer,
    hidden_staging: wgpu::Buffer,
    _dummy_read: wgpu::Buffer,
    _dummy_rw: wgpu::Buffer,
    _fa_split_meta_buf: wgpu::Buffer,
    _fa_split_out_buf: wgpu::Buffer,

    uniforms: UniformRing,
    layer_bgs: Vec<LayerBindGroups>,
    bg_flash_attn_splitk: Option<wgpu::BindGroup>,
    bg_out_norm: Option<wgpu::BindGroup>,
    bg_output: Vec<wgpu::BindGroup>,
    bg_argmax: wgpu::BindGroup,
    bg_kv_shift: Option<wgpu::BindGroup>,

    staging_host_bytes: Vec<u8>,
    max_batch: usize,
    n_gpu_layers: usize,
    cfg: ModelConfig,
    rope_layout: RopeLayout,
    decode_allocs: AtomicUsize,
}

impl std::fmt::Debug for GpuSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuSession")
            .field("adapter", &self.ctx.info.name)
            .field("backend", &self.ctx.info.backend)
            .field("n_gpu_layers", &self.n_gpu_layers)
            .field("max_batch", &self.max_batch)
            .field("model_vram_bytes", &self.model.total_vram_bytes)
            .field("kv_vram_bytes", &self.kv.total_bytes)
            .finish()
    }
}

fn rw_storage_buf(
    ctx: &GpuContext,
    label: &str,
    bytes: usize,
    extra: wgpu::BufferUsages,
) -> wgpu::Buffer {
    let sz = (bytes.max(16)).div_ceil(4) * 4;
    ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: sz as u64,
        usage: wgpu::BufferUsages::STORAGE | extra,
        mapped_at_creation: false,
    })
}

fn build_mat_bgs(
    ctx: &GpuContext,
    pipes: &GpuPipelines,
    uniforms: &UniformRing,
    mat: &GpuMatrix,
    x_buf: &wgpu::Buffer,
    out_buf: &wgpu::Buffer,
) -> Vec<wgpu::BindGroup> {
    mat.slabs
        .iter()
        .map(|slab| {
            ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipes.bgl_mat,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding_resource(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: slab.buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: x_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: out_buf.as_entire_binding(),
                    },
                ],
            })
        })
        .collect()
}

fn build_rmsnorm_bg(
    ctx: &GpuContext,
    pipes: &GpuPipelines,
    uniforms: &UniformRing,
    x_buf: &wgpu::Buffer,
    res_buf: &wgpu::Buffer,
    w_buf: &wgpu::Buffer,
    out_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipes.bgl_rmsnorm,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.binding_resource(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: x_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: res_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: w_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: out_buf.as_entire_binding(),
            },
        ],
    })
}

impl GpuSession {
    /// Cấp phát toàn bộ `GpuModel`, `GpuKvCache`, `GpuScratch`, và `BindGroup` dùng lại 1 lần duy nhất.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        ctx: Arc<GpuContext>,
        cfg: &ModelConfig,
        model: GpuModel,
        max_ctx: usize,
        kv_type: KvType,
        kv_mode: KvMode,
        max_batch: usize,
        rope_layout: RopeLayout,
    ) -> Result<Self> {
        let pipes = GpuPipelines::new(&ctx)?;
        let n_gpu_layers = model.layers.len();
        let max_batch = max_batch.max(1);
        let kv = GpuKvCache::new(
            &ctx,
            cfg,
            n_gpu_layers,
            max_ctx,
            kv_type,
            kv_mode,
            max_batch,
        )?;

        let f4 = std::mem::size_of::<f32>();
        let d = cfg.d_model;
        let qw = cfg.q_width();
        let kvw = cfg.kv_width();
        let ff = cfg.ffn_len;
        let v = cfg.vocab;

        let x_bytes = max_batch * d * f4;
        let x_buf = rw_storage_buf(
            &ctx,
            "gpu-x",
            x_bytes,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        );
        let h_buf = rw_storage_buf(&ctx, "gpu-h", x_bytes, wgpu::BufferUsages::empty());
        let q_buf = rw_storage_buf(
            &ctx,
            "gpu-q",
            max_batch * (qw + 2 * kvw) * f4,
            wgpu::BufferUsages::empty(),
        );
        let k_buf = rw_storage_buf(
            &ctx,
            "gpu-k",
            max_batch * kvw * f4,
            wgpu::BufferUsages::empty(),
        );
        let v_buf = rw_storage_buf(
            &ctx,
            "gpu-v",
            max_batch * kvw * f4,
            wgpu::BufferUsages::empty(),
        );
        let attn_out_buf = rw_storage_buf(
            &ctx,
            "gpu-attn-out",
            max_batch * qw * f4,
            wgpu::BufferUsages::empty(),
        );
        let attn_proj_buf =
            rw_storage_buf(&ctx, "gpu-attn-proj", x_bytes, wgpu::BufferUsages::empty());
        let gate_buf = rw_storage_buf(
            &ctx,
            "gpu-gate",
            max_batch * (2 * ff) * f4,
            wgpu::BufferUsages::empty(),
        );
        let up_buf = rw_storage_buf(
            &ctx,
            "gpu-up",
            max_batch * ff * f4,
            wgpu::BufferUsages::empty(),
        );
        let ffn_out_buf = rw_storage_buf(&ctx, "gpu-ffn-out", x_bytes, wgpu::BufferUsages::empty());

        let has_output = model.output.is_some();
        let logits_bytes = if has_output { v * f4 } else { 16 };
        let logits_buf = rw_storage_buf(
            &ctx,
            "gpu-logits",
            logits_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );
        let logits_staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-logits-staging"),
            size: logits_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cand_stage_buf = rw_storage_buf(
            &ctx,
            "gpu-cand-stage",
            GPU_ARGMAX_MAX_WGS * GPU_TOPK_MAX * 8,
            wgpu::BufferUsages::empty(),
        );
        let cand_out_bytes = GPU_TOPK_MAX * 8;
        let cand_out_buf = rw_storage_buf(
            &ctx,
            "gpu-cand-out",
            cand_out_bytes,
            wgpu::BufferUsages::COPY_SRC,
        );
        let cand_staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-cand-staging"),
            size: cand_out_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let hidden_staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu-hidden-staging"),
            size: x_bytes as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_read = create_storage_buffer_from_bytes(&ctx, "gpu-dummy-r", &[0u8; 16]);
        let dummy_rw = rw_storage_buf(&ctx, "gpu-dummy-rw", 16, wgpu::BufferUsages::empty());
        let fa_split_meta_buf = rw_storage_buf(
            &ctx,
            "gpu-fa-split-meta",
            (cfg.n_heads * 8 * 2 * f4).max(64),
            wgpu::BufferUsages::empty(),
        );
        let fa_split_out_buf = rw_storage_buf(
            &ctx,
            "gpu-fa-split-out",
            (cfg.n_heads * 8 * cfg.head_dim * f4).max(64),
            wgpu::BufferUsages::empty(),
        );

        let slab_count_sum: usize = model
            .layers
            .iter()
            .map(|l| {
                l.qkv.slab_count()
                    + l.attn_out.slabs.len()
                    + l.ffn_gate_up.slab_count()
                    + l.ffn_down.slabs.len()
                    + 12
            })
            .sum::<usize>()
            + model.output.as_ref().map_or(0, |o| o.slabs.len())
            + 24;
        let uniforms = UniformRing::new(&ctx, slab_count_sum.max(2048));

        let mut layer_bgs = Vec::with_capacity(n_gpu_layers);
        for (layer_idx, lw) in model.layers.iter().enumerate() {
            layer_bgs.push(build_layer_bind_groups(
                &ctx,
                &pipes,
                &uniforms,
                lw,
                &kv,
                layer_idx,
                &x_buf,
                &h_buf,
                &q_buf,
                &k_buf,
                &v_buf,
                &attn_out_buf,
                &attn_proj_buf,
                &gate_buf,
                &up_buf,
                &ffn_out_buf,
                &dummy_read,
                &dummy_rw,
            ));
        }

        let bg_flash_attn_splitk = if pipes.has_splitk_flash {
            Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg-flash-attn-splitk"),
                layout: &pipes.bgl_flash_attn_splitk,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding_resource(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: q_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: kv.k_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: kv.v_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: kv.k_scales.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: kv.v_scales.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: fa_split_meta_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: fa_split_out_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: attn_out_buf.as_entire_binding(),
                    },
                ],
            }))
        } else {
            None
        };

        let bg_out_norm = model.output_norm.as_ref().map(|onorm| {
            build_rmsnorm_bg(&ctx, &pipes, &uniforms, &x_buf, &dummy_rw, onorm, &h_buf)
        });
        let bg_output = model
            .output
            .as_ref()
            .map(|omat| build_mat_bgs(&ctx, &pipes, &uniforms, omat, &h_buf, &logits_buf))
            .unwrap_or_default();
        let bg_argmax = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg-argmax"),
            layout: &pipes.bgl_argmax,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniforms.binding_resource(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: logits_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: cand_stage_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: cand_out_buf.as_entire_binding(),
                },
            ],
        });

        let bg_kv_shift = if let (Some(tk), Some(tv), Some(tks), Some(tvs)) = (
            &kv.shift_tmp_k,
            &kv.shift_tmp_v,
            &kv.shift_tmp_ks,
            &kv.shift_tmp_vs,
        ) {
            Some(ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bg-kv-shift"),
                layout: &pipes.bgl_kv_shift,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms.binding_resource(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: kv.k_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: kv.v_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: kv.k_scales.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: kv.v_scales.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: tk.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: tv.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: tks.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: tvs.as_entire_binding(),
                    },
                ],
            }))
        } else {
            None
        };

        ctx.poll_wait()?;
        Ok(Self {
            ctx,
            pipes,
            model,
            kv,
            x_buf,
            _scratch_bufs: [
                h_buf,
                q_buf,
                k_buf,
                v_buf,
                attn_out_buf,
                attn_proj_buf,
                gate_buf,
                up_buf,
                ffn_out_buf,
                cand_stage_buf,
            ],
            logits_buf,
            logits_staging,
            cand_out_buf,
            cand_staging,
            hidden_staging,
            _dummy_read: dummy_read,
            _dummy_rw: dummy_rw,
            _fa_split_meta_buf: fa_split_meta_buf,
            _fa_split_out_buf: fa_split_out_buf,
            uniforms,
            layer_bgs,
            bg_flash_attn_splitk,
            bg_out_norm,
            bg_output,
            bg_argmax,
            bg_kv_shift,
            staging_host_bytes: Vec::with_capacity(x_bytes.max(logits_bytes).max(cand_out_bytes)),
            max_batch,
            n_gpu_layers,
            cfg: cfg.clone(),
            rope_layout,
            decode_allocs: AtomicUsize::new(0),
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_model(
        model: &Model<'_>,
        n_gpu_layers: usize,
        upload_output: bool,
        max_ctx: usize,
        kv_type: KvType,
        kv_mode: KvMode,
        max_batch: usize,
        rope_layout: RopeLayout,
        adapter_filter: Option<&str>,
    ) -> Result<Self> {
        let ctx = Arc::new(GpuContext::new(adapter_filter)?);
        let gpu_model = GpuModel::upload(&ctx, model, n_gpu_layers, upload_output)?;
        Self::new(
            ctx,
            &model.cfg,
            gpu_model,
            max_ctx,
            kv_type,
            kv_mode,
            max_batch,
            rope_layout,
        )
    }

    pub fn decode_gpu_allocs(&self) -> usize {
        self.decode_allocs.load(Ordering::Relaxed)
    }

    pub fn max_batch(&self) -> usize {
        self.max_batch
    }

    pub fn supports_gpu_topk(&self) -> bool {
        self.model.output.is_some() && self.cfg.vocab <= GPU_ARGMAX_MAX_VOCAB
    }

    /// Chạy chunk prefill `[start_pos .. start_pos + batch)` qua các lớp GPU trong 1 `submit()`.
    pub fn run_forward_chunk(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        compute_lm_head: bool,
    ) -> Result<()> {
        self.run_forward_submit(x_in, start_pos, batch, compute_lm_head, ForwardCopy::None)
    }

    /// Chạy chunk prefill và đọc luôn logits cuối cùng trong **1 `submit()` + 1 `poll_wait()`**.
    pub fn prefill_and_read_logits(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        out_logits: &mut [f32],
    ) -> Result<()> {
        let v = self.cfg.vocab;
        if out_logits.len() != v {
            return Err(AppError::ShapeMismatch {
                tensor: "gpu.logits".into(),
                expected: vec![v],
                got: vec![out_logits.len()],
            });
        }
        self.run_forward_submit(
            x_in,
            start_pos,
            batch,
            true,
            ForwardCopy::FullLogits(out_logits),
        )
    }

    fn run_forward_submit(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        compute_lm_head: bool,
        copy: ForwardCopy<'_>,
    ) -> Result<()> {
        if batch == 0 || batch > self.max_batch {
            return Err(AppError::InvalidInput(format!(
                "gpu run_forward_chunk: batch={batch} vượt quá max_batch={}",
                self.max_batch
            )));
        }
        let d = self.cfg.d_model;
        if x_in.len() != batch * d {
            return Err(AppError::ShapeMismatch {
                tensor: "gpu.x_in".into(),
                expected: vec![batch * d],
                got: vec![x_in.len()],
            });
        }
        if compute_lm_head && self.model.output.is_none() {
            return Err(AppError::Gpu(
                "compute_lm_head=true nhưng GpuModel chưa upload output weight".into(),
            ));
        }

        f32_slice_to_bytes(x_in, &mut self.staging_host_bytes);
        self.ctx
            .queue
            .write_buffer(&self.x_buf, 0, &self.staging_host_bytes);

        self.uniforms.reset();
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gpu-forward-encoder"),
            });

        let use_tiled = batch > 1;
        let rope_layout_u32 = match self.rope_layout {
            RopeLayout::HalfSplit => 0u32,
            RopeLayout::Interleaved => 1u32,
        };
        let attn_scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let qw = self.cfg.q_width();
        let kvw = self.cfg.kv_width();
        let ff = self.cfg.ffn_len;
        let hd = self.cfg.head_dim;

        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gpu-forward-pass"),
                timestamp_writes: None,
            });

            for layer in 0..self.n_gpu_layers {
                let lw = &self.model.layers[layer];
                let bgs = &self.layer_bgs[layer];

                // 1) attn_norm: x -> h
                let off = self.uniforms.push_words(&[
                    batch as u32,
                    d as u32,
                    0u32,
                    self.cfg.rms_eps.to_bits(),
                ])?;
                pass.set_pipeline(&self.pipes.rmsnorm);
                pass.set_bind_group(0, &bgs.attn_norm, &[off]);
                pass.dispatch_workgroups(batch as u32, 1, 1);

                // 2) Q, K, V projections (fused QKV hoặc QK+V hoặc split)
                let (qkv_stride, v_fused) = match (&lw.qkv, &bgs.qkv) {
                    (GpuQkvWeights::FusedQkv(mat), LayerQkvBgs::FusedQkv(mat_bgs)) => {
                        dispatch_mat(
                            &mut pass,
                            &self.pipes,
                            &mut self.uniforms,
                            mat,
                            mat_bgs,
                            batch,
                            0,
                            use_tiled,
                        )?;
                        (qw + 2 * kvw, true)
                    }
                    (
                        GpuQkvWeights::FusedQkSplitV { qk, v },
                        LayerQkvBgs::FusedQkSplitV {
                            qk: qk_bgs,
                            v: v_bgs,
                        },
                    ) => {
                        dispatch_mat(
                            &mut pass,
                            &self.pipes,
                            &mut self.uniforms,
                            qk,
                            qk_bgs,
                            batch,
                            0,
                            use_tiled,
                        )?;
                        dispatch_mat(
                            &mut pass,
                            &self.pipes,
                            &mut self.uniforms,
                            v,
                            v_bgs,
                            batch,
                            0,
                            use_tiled,
                        )?;
                        (qw + kvw, false)
                    }
                    (
                        GpuQkvWeights::Split { q, k, v },
                        LayerQkvBgs::Split {
                            q: q_bgs,
                            k: k_bgs,
                            v: v_bgs,
                        },
                    ) => {
                        dispatch_mat(
                            &mut pass,
                            &self.pipes,
                            &mut self.uniforms,
                            q,
                            q_bgs,
                            batch,
                            0,
                            use_tiled,
                        )?;
                        dispatch_mat(
                            &mut pass,
                            &self.pipes,
                            &mut self.uniforms,
                            k,
                            k_bgs,
                            batch,
                            0,
                            use_tiled,
                        )?;
                        dispatch_mat(
                            &mut pass,
                            &self.pipes,
                            &mut self.uniforms,
                            v,
                            v_bgs,
                            batch,
                            0,
                            use_tiled,
                        )?;
                        (0usize, false)
                    }
                    _ => {
                        return Err(AppError::Gpu(
                            "trạng thái GpuQkvWeights và LayerQkvBgs không khớp".into(),
                        ));
                    }
                };
                let is_qkv_fused = qkv_stride > 0;

                // 3+4) Fused QK-norm + RoPE trên Q & K (hoặc tách rời khi head_dim > 256)
                if hd <= 256 {
                    let q_stride = if is_qkv_fused { qkv_stride } else { qw };
                    let k_stride = if is_qkv_fused { qkv_stride } else { kvw };
                    let k_base = if is_qkv_fused { qw } else { 0 };
                    let mut flags = rope_layout_u32;
                    if is_qkv_fused {
                        flags |= 2u32;
                    }
                    if bgs.q_norm.is_some() {
                        flags |= 4u32;
                    }
                    if bgs.k_norm.is_some() {
                        flags |= 8u32;
                    }
                    let off_qkr = self.uniforms.push_words(&[
                        batch as u32,
                        self.cfg.n_heads as u32,
                        self.cfg.n_kv_heads as u32,
                        hd as u32,
                        self.cfg.rope_dim as u32,
                        q_stride as u32,
                        k_stride as u32,
                        k_base as u32,
                        flags,
                        start_pos as i32 as u32,
                        self.cfg.rms_eps.to_bits(),
                        self.cfg.rope_theta.to_bits(),
                    ])?;
                    let total_heads = (batch * (self.cfg.n_heads + self.cfg.n_kv_heads)) as u32;
                    pass.set_pipeline(&self.pipes.qk_norm_rope);
                    pass.set_bind_group(0, &bgs.qk_norm_rope, &[off_qkr]);
                    pass.dispatch_workgroups(total_heads, 1, 1);
                } else {
                    if let Some(ref bg_qn) = bgs.q_norm {
                        let (dim_w, mode_w) = if is_qkv_fused {
                            (
                                ((qkv_stride as u32) << 16) | (hd as u32),
                                ((self.cfg.n_heads as u32) << 2) | 2u32,
                            )
                        } else {
                            (hd as u32, 2u32)
                        };
                        let off_qn = self.uniforms.push_words(&[
                            (batch * self.cfg.n_heads) as u32,
                            dim_w,
                            mode_w,
                            self.cfg.rms_eps.to_bits(),
                        ])?;
                        pass.set_pipeline(&self.pipes.rmsnorm);
                        pass.set_bind_group(0, bg_qn, &[off_qn]);
                        pass.dispatch_workgroups((batch * self.cfg.n_heads) as u32, 1, 1);
                    }
                    if let Some(ref bg_kn) = bgs.k_norm {
                        let (dim_w, mode_w) = if is_qkv_fused {
                            (
                                ((qkv_stride as u32) << 16) | (hd as u32),
                                ((qw as u32) << 16) | ((self.cfg.n_kv_heads as u32) << 2) | 2u32,
                            )
                        } else {
                            (hd as u32, 2u32)
                        };
                        let off_kn = self.uniforms.push_words(&[
                            (batch * self.cfg.n_kv_heads) as u32,
                            dim_w,
                            mode_w,
                            self.cfg.rms_eps.to_bits(),
                        ])?;
                        pass.set_pipeline(&self.pipes.rmsnorm);
                        pass.set_bind_group(0, bg_kn, &[off_kn]);
                        pass.dispatch_workgroups((batch * self.cfg.n_kv_heads) as u32, 1, 1);
                    }

                    let half_rope = (self.cfg.rope_dim / 2) as u32;
                    let q_rope_stride = if is_qkv_fused { qkv_stride } else { qw };
                    let off_rq = self.uniforms.push_words(&[
                        batch as u32,
                        self.cfg.n_heads as u32,
                        hd as u32,
                        self.cfg.rope_dim as u32,
                        q_rope_stride as u32,
                        start_pos as i32 as u32,
                        rope_layout_u32,
                        self.cfg.rope_theta.to_bits(),
                    ])?;
                    let q_pairs = (batch as u32) * (self.cfg.n_heads as u32) * half_rope;
                    pass.set_pipeline(&self.pipes.rope);
                    pass.set_bind_group(0, &bgs.rope_q, &[off_rq]);
                    pass.dispatch_workgroups(q_pairs.div_ceil(64), 1, 1);

                    let (k_rope_stride, k_rope_layout) = if is_qkv_fused {
                        (qkv_stride as u32, ((qw as u32) << 1) | rope_layout_u32)
                    } else {
                        (kvw as u32, rope_layout_u32)
                    };
                    let off_rk = self.uniforms.push_words(&[
                        batch as u32,
                        self.cfg.n_kv_heads as u32,
                        hd as u32,
                        self.cfg.rope_dim as u32,
                        k_rope_stride,
                        start_pos as i32 as u32,
                        k_rope_layout,
                        self.cfg.rope_theta.to_bits(),
                    ])?;
                    let k_pairs = (batch as u32) * (self.cfg.n_kv_heads as u32) * half_rope;
                    pass.set_bind_group(0, &bgs.rope_k, &[off_rk]);
                    pass.dispatch_workgroups(k_pairs.div_ceil(64), 1, 1);
                }

                // 5) Ghi vào GpuKvCache
                let (kv_type_arg, kv_pad_arg) = if is_qkv_fused {
                    let ty_code = self.kv.kv_type_code() | if v_fused { 4u32 } else { 0u32 };
                    let pad = ((qw as u32) << 16) | (qkv_stride as u32);
                    (ty_code, pad)
                } else {
                    (self.kv.kv_type_code(), 0u32)
                };
                let off_app = self.uniforms.push_words(&[
                    layer as u32,
                    start_pos as u32,
                    batch as u32,
                    self.kv.n_ctx as u32,
                    self.cfg.n_kv_heads as u32,
                    hd as u32,
                    kv_type_arg,
                    kv_pad_arg,
                ])?;
                pass.set_pipeline(&self.pipes.kv_append);
                pass.set_bind_group(0, &bgs.kv_append, &[off_app]);
                pass.dispatch_workgroups((batch * self.cfg.n_kv_heads) as u32, 1, 1);

                // 6) Flash-Attention (prefill hoặc decode)
                let fa_q_stride = if is_qkv_fused {
                    qkv_stride as u32
                } else {
                    0u32
                };
                if use_tiled {
                    let off_att = self.uniforms.push_words(&[
                        layer as u32,
                        start_pos as u32,
                        batch as u32,
                        self.kv.n_ctx as u32,
                        self.cfg.n_heads as u32,
                        self.cfg.n_kv_heads as u32,
                        hd as u32,
                        self.kv.kv_type_code(),
                        attn_scale.to_bits(),
                        fa_q_stride,
                        0u32,
                        0u32,
                    ])?;
                    pass.set_pipeline(&self.pipes.flash_attn_prefill);
                    pass.set_bind_group(0, &bgs.flash_attn, &[off_att]);
                    pass.dispatch_workgroups((batch * self.cfg.n_heads) as u32, 1, 1);
                } else {
                    let n_kv = start_pos + 1;
                    let use_splitk = n_kv >= 128 && (hd & 3) == 0 && hd <= 256;
                    if let (true, Some(ref p_part), Some(ref p_red), Some(ref bg_sk)) = (
                        use_splitk,
                        &self.pipes.flash_attn_splitk_part,
                        &self.pipes.flash_attn_splitk_reduce,
                        &self.bg_flash_attn_splitk,
                    ) {
                        let split_count = n_kv.div_ceil(64).clamp(2, 8) as u32;
                        let off_sk = self.uniforms.push_words(&[
                            layer as u32,
                            start_pos as u32,
                            batch as u32,
                            self.kv.n_ctx as u32,
                            self.cfg.n_heads as u32,
                            self.cfg.n_kv_heads as u32,
                            hd as u32,
                            self.kv.kv_type_code(),
                            attn_scale.to_bits(),
                            fa_q_stride,
                            split_count,
                            0u32,
                        ])?;
                        pass.set_pipeline(p_part);
                        pass.set_bind_group(0, bg_sk, &[off_sk]);
                        pass.dispatch_workgroups(self.cfg.n_heads as u32, split_count, 1);
                        pass.set_pipeline(p_red);
                        pass.set_bind_group(0, bg_sk, &[off_sk]);
                        pass.dispatch_workgroups(self.cfg.n_heads as u32, 1, 1);
                    } else {
                        let off_att = self.uniforms.push_words(&[
                            layer as u32,
                            start_pos as u32,
                            batch as u32,
                            self.kv.n_ctx as u32,
                            self.cfg.n_heads as u32,
                            self.cfg.n_kv_heads as u32,
                            hd as u32,
                            self.kv.kv_type_code(),
                            attn_scale.to_bits(),
                            fa_q_stride,
                            0u32,
                            0u32,
                        ])?;
                        pass.set_pipeline(&self.pipes.flash_attn_decode);
                        pass.set_bind_group(0, &bgs.flash_attn, &[off_att]);
                        pass.dispatch_workgroups(self.cfg.n_heads as u32, 1, 1);
                    }
                }

                // 7) Attention output projection (Wo)
                dispatch_mat(
                    &mut pass,
                    &self.pipes,
                    &mut self.uniforms,
                    &lw.attn_out,
                    &bgs.attn_out,
                    batch,
                    0,
                    use_tiled,
                )?;

                // 8) Fused x += attn_proj; h = rmsnorm(x, ffn_norm)
                let off_fn = self.uniforms.push_words(&[
                    batch as u32,
                    d as u32,
                    1u32,
                    self.cfg.rms_eps.to_bits(),
                ])?;
                pass.set_pipeline(&self.pipes.rmsnorm);
                pass.set_bind_group(0, &bgs.ffn_norm_fused, &[off_fn]);
                pass.dispatch_workgroups(batch as u32, 1, 1);

                // 9) FFN Gate+Up, SwiGLU, Down
                let sw_pad0 = match (&lw.ffn_gate_up, &bgs.ffn_gate_up) {
                    (GpuFfnUpWeights::Fused(mat), LayerFfnUpBgs::Fused(mat_bgs)) => {
                        dispatch_mat(
                            &mut pass,
                            &self.pipes,
                            &mut self.uniforms,
                            mat,
                            mat_bgs,
                            batch,
                            0,
                            use_tiled,
                        )?;
                        ff as u32
                    }
                    (
                        GpuFfnUpWeights::Split { gate, up },
                        LayerFfnUpBgs::Split {
                            gate: g_bgs,
                            up: u_bgs,
                        },
                    ) => {
                        dispatch_mat(
                            &mut pass,
                            &self.pipes,
                            &mut self.uniforms,
                            gate,
                            g_bgs,
                            batch,
                            0,
                            use_tiled,
                        )?;
                        dispatch_mat(
                            &mut pass,
                            &self.pipes,
                            &mut self.uniforms,
                            up,
                            u_bgs,
                            batch,
                            0,
                            use_tiled,
                        )?;
                        0u32
                    }
                    _ => {
                        return Err(AppError::Gpu(
                            "trạng thái GpuFfnUpWeights và LayerFfnUpBgs không khớp".into(),
                        ));
                    }
                };

                let sw_len = (batch * ff) as u32;
                let off_sw = self.uniforms.push_words(&[sw_len, sw_pad0, 0, 0])?;
                pass.set_pipeline(&self.pipes.swiglu);
                pass.set_bind_group(0, &bgs.swiglu, &[off_sw]);
                pass.dispatch_workgroups(sw_len.div_ceil(256), 1, 1);

                dispatch_mat(
                    &mut pass,
                    &self.pipes,
                    &mut self.uniforms,
                    &lw.ffn_down,
                    &bgs.ffn_down,
                    batch,
                    0,
                    use_tiled,
                )?;

                // 10) x += ffn_out
                let add_len = (batch * d) as u32;
                let off_add = self.uniforms.push_words(&[add_len, 0, 0, 0])?;
                pass.set_pipeline(&self.pipes.add_inplace);
                pass.set_bind_group(0, &bgs.ffn_res, &[off_add]);
                pass.dispatch_workgroups(add_len.div_ceil(256), 1, 1);
            }

            if compute_lm_head {
                if let (Some(ref bg_on), Some(ref omat)) = (&self.bg_out_norm, &self.model.output) {
                    let off_on = self.uniforms.push_words(&[
                        batch as u32,
                        d as u32,
                        0u32,
                        self.cfg.rms_eps.to_bits(),
                    ])?;
                    pass.set_pipeline(&self.pipes.rmsnorm);
                    pass.set_bind_group(0, bg_on, &[off_on]);
                    pass.dispatch_workgroups(batch as u32, 1, 1);

                    // Chỉ chạy matvec cho token cuối cùng tại offset (batch - 1) * d.
                    dispatch_mat(
                        &mut pass,
                        &self.pipes,
                        &mut self.uniforms,
                        omat,
                        &self.bg_output,
                        1,
                        (batch - 1) * d,
                        false,
                    )?;
                }
            }

            if let ForwardCopy::TopK { k, .. } = &copy {
                let vocab = self.cfg.vocab;
                let k_u32 = (*k).clamp(1, GPU_TOPK_MAX) as u32;
                let n_wg = vocab.div_ceil(256).clamp(1, GPU_ARGMAX_MAX_WGS) as u32;
                let off_a1 = self
                    .uniforms
                    .push_words(&[vocab as u32, k_u32, n_wg, 0u32])?;
                pass.set_pipeline(&self.pipes.argmax_pass1);
                pass.set_bind_group(0, &self.bg_argmax, &[off_a1]);
                pass.dispatch_workgroups(n_wg, 1, 1);

                let off_a2 = self
                    .uniforms
                    .push_words(&[vocab as u32, k_u32, n_wg, 1u32])?;
                pass.set_pipeline(&self.pipes.argmax_pass2);
                pass.set_bind_group(0, &self.bg_argmax, &[off_a2]);
                pass.dispatch_workgroups(1, 1, 1);
            }
        }

        match copy {
            ForwardCopy::None => {
                self.uniforms.flush(&self.ctx.queue);
                self.ctx.queue.submit(Some(enc.finish()));
                self.ctx.poll_wait()?;
                Ok(())
            }
            ForwardCopy::FullLogits(out_logits) => {
                let bytes = std::mem::size_of_val(out_logits) as u64;
                enc.copy_buffer_to_buffer(&self.logits_buf, 0, &self.logits_staging, 0, bytes);
                self.uniforms.flush(&self.ctx.queue);
                self.ctx.queue.submit(Some(enc.finish()));

                let slice = self.logits_staging.slice(..bytes);
                let (tx, rx) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
                self.ctx.poll_wait()?;
                rx.recv()
                    .map_err(|e| AppError::Gpu(format!("map logits recv: {e}")))?
                    .map_err(|e| AppError::Gpu(format!("map logits async: {e}")))?;
                {
                    let view = slice.get_mapped_range();
                    bytes_to_f32_slice(&view, out_logits)?;
                }
                self.logits_staging.unmap();
                Ok(())
            }
            ForwardCopy::TopK { k, out_cands } => {
                let k = k.clamp(1, GPU_TOPK_MAX);
                let bytes = (k * 8) as u64;
                enc.copy_buffer_to_buffer(&self.cand_out_buf, 0, &self.cand_staging, 0, bytes);
                self.uniforms.flush(&self.ctx.queue);
                self.ctx.queue.submit(Some(enc.finish()));

                let slice = self.cand_staging.slice(..bytes);
                let (tx, rx) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |r| {
                    let _ = tx.send(r);
                });
                self.ctx.poll_wait()?;
                rx.recv()
                    .map_err(|e| AppError::Gpu(format!("map topk recv: {e}")))?
                    .map_err(|e| AppError::Gpu(format!("map topk async: {e}")))?;
                let mut written = 0usize;
                {
                    let view = slice.get_mapped_range();
                    for ch in view.chunks_exact(8).take(out_cands.len()) {
                        let tok_id = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                        if tok_id == u32::MAX {
                            break;
                        }
                        let val = f32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]);
                        out_cands[written] = (tok_id, val);
                        written += 1;
                    }
                }
                self.cand_staging.unmap();
                if written == 0 {
                    out_cands[0] = (0, 0.0);
                    written = 1;
                }
                out_cands.resize(written, (0, 0.0));
                Ok(())
            }
        }
    }

    /// Đọc toàn bộ tensor `x` (`[count, d_model]`) hoặc phần tử cuối ra `out` (dùng staging buffer dựng sẵn).
    pub fn read_hidden_range(
        &mut self,
        start_tok: usize,
        count: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let d = self.cfg.d_model;
        if out.len() != count * d {
            return Err(AppError::ShapeMismatch {
                tensor: "gpu.read_hidden".into(),
                expected: vec![count * d],
                got: vec![out.len()],
            });
        }
        let src_off = (start_tok * d * std::mem::size_of::<f32>()) as u64;
        read_staging_f32(
            &self.ctx,
            &self.x_buf,
            src_off,
            &self.hidden_staging,
            out,
            "hidden",
        )
    }

    /// Đọc logits `[vocab]` ra `out_logits` (0 cấp phát VRAM mới).
    pub fn read_logits_into(&mut self, out_logits: &mut [f32]) -> Result<()> {
        let v = self.cfg.vocab;
        if out_logits.len() != v {
            return Err(AppError::ShapeMismatch {
                tensor: "gpu.logits".into(),
                expected: vec![v],
                got: vec![out_logits.len()],
            });
        }
        read_staging_f32(
            &self.ctx,
            &self.logits_buf,
            0,
            &self.logits_staging,
            out_logits,
            "logits",
        )
    }

    /// Một bước decode trên GPU (`Full-GPU`), gộp **1 `queue.submit` + 1 `poll_wait`**, 0 cấp phát buffer/bindgroup mới.
    pub fn step_gpu(&mut self, embd_row: &[f32], pos: usize, out_logits: &mut [f32]) -> Result<()> {
        let v = self.cfg.vocab;
        if out_logits.len() != v {
            return Err(AppError::ShapeMismatch {
                tensor: "gpu.logits".into(),
                expected: vec![v],
                got: vec![out_logits.len()],
            });
        }
        self.run_forward_submit(embd_row, pos, 1, true, ForwardCopy::FullLogits(out_logits))
    }

    /// Một bước decode trên GPU kèm rút gọn Top-K (`1..=128`) ngay trên GPU trong cùng **1 `queue.submit`**.
    pub fn step_gpu_topk(
        &mut self,
        embd_row: &[f32],
        pos: usize,
        top_k: usize,
        out_cands: &mut Vec<(u32, f32)>,
    ) -> Result<()> {
        if !self.supports_gpu_topk() {
            return Err(AppError::Gpu(
                "GpuSession không hỗ trợ step_gpu_topk cho cấu hình model này".into(),
            ));
        }
        let k = top_k.clamp(1, GPU_TOPK_MAX);
        out_cands.clear();
        out_cands.resize(k, (0, 0.0));
        self.run_forward_submit(embd_row, pos, 1, true, ForwardCopy::TopK { k, out_cands })
    }

    /// Dịch cửa sổ KV trên GPU trong chế độ `KvMode::Shift` (không cấp phát mới).
    pub fn shift_kv_if_full(&mut self, current_len: usize) -> Result<usize> {
        let sink_tokens = match self.kv.kv_mode {
            KvMode::Strict => return Ok(0),
            KvMode::Shift { sink_tokens } => sink_tokens,
        };
        if current_len < self.kv.n_ctx {
            return Ok(0);
        }
        let bg_shift = self.bg_kv_shift.as_ref().ok_or_else(|| {
            AppError::Gpu("thiếu bind group kv_shift_rope dù đang bật KvMode::Shift".into())
        })?;
        let stride = ((self.kv.n_ctx - sink_tokens) / 4).max(1);
        let moved = self.kv.n_ctx - (sink_tokens + stride);
        if moved == 0 {
            return Ok(stride);
        }
        let rope_layout_u32 = match self.rope_layout {
            RopeLayout::HalfSplit => 0u32,
            RopeLayout::Interleaved => 1u32,
        };

        self.uniforms.reset();
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gpu-kv-shift"),
            });
        for layer in 0..self.n_gpu_layers {
            for phase in [0u32, 1u32] {
                let off = self.uniforms.push_words(&[
                    layer as u32,
                    self.kv.n_ctx as u32,
                    self.cfg.n_kv_heads as u32,
                    self.cfg.head_dim as u32,
                    self.cfg.rope_dim as u32,
                    sink_tokens as u32,
                    stride as u32,
                    moved as u32,
                    self.kv.kv_type_code(),
                    rope_layout_u32,
                    phase,
                    self.cfg.rope_theta.to_bits(),
                ])?;
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipes.kv_shift_rope);
                pass.set_bind_group(0, bg_shift, &[off]);
                pass.dispatch_workgroups((moved * self.cfg.n_kv_heads) as u32, 1, 1);
            }
        }
        self.uniforms.flush(&self.ctx.queue);
        self.ctx.queue.submit(Some(enc.finish()));
        self.ctx.poll_wait()?;
        Ok(stride)
    }

    pub fn download_kv_range(
        &self,
        cpu_kv: &mut KvCache,
        start_pos: usize,
        count: usize,
    ) -> Result<()> {
        self.kv
            .download_range_to_cpu(&self.ctx, cpu_kv, start_pos, count)
    }

    pub fn upload_kv_range(&self, cpu_kv: &KvCache, start_pos: usize, count: usize) -> Result<()> {
        self.kv
            .upload_range_from_cpu(&self.ctx, cpu_kv, start_pos, count)
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_mat<'a>(
    pass: &mut wgpu::ComputePass<'a>,
    pipes: &'a GpuPipelines,
    uniforms: &mut UniformRing,
    mat: &GpuMatrix,
    slab_bgs: &'a [wgpu::BindGroup],
    batch: usize,
    x_offset: usize,
    use_tiled: bool,
) -> Result<()> {
    let vec4_ok = mat.in_dim.is_multiple_of(4) && x_offset.is_multiple_of(4);
    if !use_tiled {
        let pipe = pipes.matvec_pipeline_for(mat.ty, vec4_ok)?;
        pass.set_pipeline(pipe);
    }
    for (slab, bg) in mat.slabs.iter().zip(slab_bgs.iter()) {
        let off = uniforms.push_words(&[
            slab.row_count as u32,
            mat.out_dim as u32,
            mat.in_dim as u32,
            batch as u32,
            slab.row_start as u32,
            x_offset as u32,
            0u32,
            0u32,
        ])?;
        if use_tiled {
            let (pipe, gx, gy) =
                pipes.matmul_dispatch(mat.ty, slab.row_count as u32, batch as u32)?;
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, bg, &[off]);
            pass.dispatch_workgroups(gx, gy, 1);
        } else {
            let (gx, gy) = pipes.matvec_dispatch_grid_for(slab.row_count as u32, vec4_ok);
            pass.set_bind_group(0, bg, &[off]);
            pass.dispatch_workgroups(gx, gy, 1);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn build_layer_bind_groups(
    ctx: &GpuContext,
    pipes: &GpuPipelines,
    uniforms: &UniformRing,
    lw: &GpuLayerWeights,
    kv: &GpuKvCache,
    _layer_idx: usize,
    x_buf: &wgpu::Buffer,
    h_buf: &wgpu::Buffer,
    q_buf: &wgpu::Buffer,
    k_buf: &wgpu::Buffer,
    v_buf: &wgpu::Buffer,
    attn_out_buf: &wgpu::Buffer,
    attn_proj_buf: &wgpu::Buffer,
    gate_buf: &wgpu::Buffer,
    up_buf: &wgpu::Buffer,
    ffn_out_buf: &wgpu::Buffer,
    dummy_read: &wgpu::Buffer,
    dummy_rw: &wgpu::Buffer,
) -> LayerBindGroups {
    let attn_norm = build_rmsnorm_bg(ctx, pipes, uniforms, x_buf, dummy_rw, &lw.attn_norm, h_buf);
    let qkv = match &lw.qkv {
        GpuQkvWeights::FusedQkv(mat) => {
            LayerQkvBgs::FusedQkv(build_mat_bgs(ctx, pipes, uniforms, mat, h_buf, q_buf))
        }
        GpuQkvWeights::FusedQkSplitV { qk, v } => LayerQkvBgs::FusedQkSplitV {
            qk: build_mat_bgs(ctx, pipes, uniforms, qk, h_buf, q_buf),
            v: build_mat_bgs(ctx, pipes, uniforms, v, h_buf, v_buf),
        },
        GpuQkvWeights::Split { q, k, v } => LayerQkvBgs::Split {
            q: build_mat_bgs(ctx, pipes, uniforms, q, h_buf, q_buf),
            k: build_mat_bgs(ctx, pipes, uniforms, k, h_buf, k_buf),
            v: build_mat_bgs(ctx, pipes, uniforms, v, h_buf, v_buf),
        },
    };
    let (k_src_buf, v_src_buf) = match &lw.qkv {
        GpuQkvWeights::FusedQkv(_) => (q_buf, q_buf),
        GpuQkvWeights::FusedQkSplitV { .. } => (q_buf, v_buf),
        GpuQkvWeights::Split { .. } => (k_buf, v_buf),
    };
    let q_norm = lw
        .q_norm
        .as_ref()
        .map(|wn| build_rmsnorm_bg(ctx, pipes, uniforms, dummy_read, dummy_rw, wn, q_buf));
    let k_norm = lw
        .k_norm
        .as_ref()
        .map(|wn| build_rmsnorm_bg(ctx, pipes, uniforms, dummy_read, dummy_rw, wn, k_src_buf));

    let rope_q = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipes.bgl_rope,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.binding_resource(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: q_buf.as_entire_binding(),
            },
        ],
    });
    let rope_k = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipes.bgl_rope,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.binding_resource(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: k_src_buf.as_entire_binding(),
            },
        ],
    });
    let k_norm_only_buf = if matches!(&lw.qkv, GpuQkvWeights::Split { .. }) {
        k_buf
    } else {
        // Fused QKV/QK đọc K từ q_buf; gắn dummy_rw để tránh alias 2 binding read_write.
        dummy_rw
    };
    let qk_norm_rope = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("bg-qk-norm-rope"),
        layout: &pipes.bgl_qk_norm_rope,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.binding_resource(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: q_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: k_norm_only_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: lw.q_norm.as_ref().unwrap_or(dummy_read).as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: lw.k_norm.as_ref().unwrap_or(dummy_read).as_entire_binding(),
            },
        ],
    });
    let kv_append = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipes.bgl_kv_append,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.binding_resource(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: k_src_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: v_src_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: kv.k_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: kv.v_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: kv.k_scales.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: kv.v_scales.as_entire_binding(),
            },
        ],
    });
    let flash_attn = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipes.bgl_flash_attn,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.binding_resource(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: q_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: kv.k_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: kv.v_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: kv.k_scales.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: kv.v_scales.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: attn_out_buf.as_entire_binding(),
            },
        ],
    });
    let attn_out = build_mat_bgs(
        ctx,
        pipes,
        uniforms,
        &lw.attn_out,
        attn_out_buf,
        attn_proj_buf,
    );
    let ffn_norm_fused = build_rmsnorm_bg(
        ctx,
        pipes,
        uniforms,
        attn_proj_buf,
        x_buf,
        &lw.ffn_norm,
        h_buf,
    );
    let (ffn_gate_up, swiglu_b1, swiglu_b2, ffn_down_in) = match &lw.ffn_gate_up {
        GpuFfnUpWeights::Fused(mat) => (
            LayerFfnUpBgs::Fused(build_mat_bgs(ctx, pipes, uniforms, mat, h_buf, gate_buf)),
            up_buf,
            gate_buf,
            up_buf,
        ),
        GpuFfnUpWeights::Split { gate, up } => (
            LayerFfnUpBgs::Split {
                gate: build_mat_bgs(ctx, pipes, uniforms, gate, h_buf, gate_buf),
                up: build_mat_bgs(ctx, pipes, uniforms, up, h_buf, up_buf),
            },
            gate_buf,
            up_buf,
            gate_buf,
        ),
    };
    let swiglu = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipes.bgl_binary_rw_r,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.binding_resource(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: swiglu_b1.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: swiglu_b2.as_entire_binding(),
            },
        ],
    });
    let ffn_down = build_mat_bgs(ctx, pipes, uniforms, &lw.ffn_down, ffn_down_in, ffn_out_buf);
    let ffn_res = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipes.bgl_binary_rw_r,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniforms.binding_resource(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: x_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: ffn_out_buf.as_entire_binding(),
            },
        ],
    });

    LayerBindGroups {
        attn_norm,
        qkv,
        q_norm,
        k_norm,
        rope_q,
        rope_k,
        qk_norm_rope,
        kv_append,
        flash_attn,
        attn_out,
        ffn_norm_fused,
        ffn_gate_up,
        swiglu,
        ffn_down,
        ffn_res,
    }
}

enum ForwardCopy<'a> {
    None,
    FullLogits(&'a mut [f32]),
    TopK {
        k: usize,
        out_cands: &'a mut Vec<(u32, f32)>,
    },
}

fn read_staging_f32(
    ctx: &GpuContext,
    src: &wgpu::Buffer,
    src_off: u64,
    staging: &wgpu::Buffer,
    out: &mut [f32],
    label: &str,
) -> Result<()> {
    let bytes = std::mem::size_of_val(out) as u64;
    let mut enc = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
    enc.copy_buffer_to_buffer(src, src_off, staging, 0, bytes);
    ctx.queue.submit(Some(enc.finish()));

    let slice = staging.slice(..bytes);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    ctx.poll_wait()?;
    rx.recv()
        .map_err(|e| AppError::Gpu(format!("map {label} recv: {e}")))?
        .map_err(|e| AppError::Gpu(format!("map {label} async: {e}")))?;
    {
        let view = slice.get_mapped_range();
        bytes_to_f32_slice(&view, out)?;
    }
    staging.unmap();
    Ok(())
}
