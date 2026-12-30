//! Biên dịch và lưu cache các `ComputePipeline` WGSL (`docs/B-v3-spec.md §6`, 0 `unsafe`).

use crate::error::{AppError, Result};
use crate::gguf::GgmlType;
use crate::gpu::device::GpuContext;

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32, has_dynamic_offset: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset,
            min_binding_size: None,
        },
        count: None,
    }
}

fn build_compute_pipeline_entry(
    device: &wgpu::Device,
    label: &str,
    shader: &wgpu::ShaderModule,
    entry_point: &str,
    layout: &wgpu::BindGroupLayout,
) -> wgpu::ComputePipeline {
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[layout],
        push_constant_ranges: &[],
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        module: shader,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn build_compute_pipeline(
    ctx: &GpuContext,
    label: &str,
    wgsl_src: &str,
    layout: &wgpu::BindGroupLayout,
) -> Result<wgpu::ComputePipeline> {
    let d = &ctx.device;
    let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl_src.into()),
    });
    if let Err(e) = ctx.take_uncaptured_error() {
        return Err(AppError::Gpu(format!("shader {label}: {e}")));
    }
    let pipe = build_compute_pipeline_entry(d, label, &shader, "main", layout);
    if let Err(e) = ctx.take_uncaptured_error() {
        return Err(AppError::Gpu(format!("pipeline {label}: {e}")));
    }
    Ok(pipe)
}

/// Tập toàn bộ `ComputePipeline` và `BindGroupLayout` dùng cho suy luận GPU.
pub struct GpuPipelines {
    pub bgl_rmsnorm: wgpu::BindGroupLayout,
    pub bgl_rope: wgpu::BindGroupLayout,
    pub bgl_qk_norm_rope: wgpu::BindGroupLayout,
    pub bgl_binary_rw_r: wgpu::BindGroupLayout,
    pub bgl_mat: wgpu::BindGroupLayout,

    pub rmsnorm: wgpu::ComputePipeline,
    pub rope: wgpu::ComputePipeline,
    pub qk_norm_rope: wgpu::ComputePipeline,
    pub swiglu: wgpu::ComputePipeline,
    pub add_inplace: wgpu::ComputePipeline,

    pub matvec_f32: wgpu::ComputePipeline,
    pub matvec_f16: wgpu::ComputePipeline,
    pub matvec_q8_0: wgpu::ComputePipeline,
    pub matvec_q4_0: wgpu::ComputePipeline,
    pub matvec_q5_0: wgpu::ComputePipeline,
    pub matvec_iq4_nl: wgpu::ComputePipeline,
    pub matvec_q4_k: wgpu::ComputePipeline,
    pub matvec_q6_k: wgpu::ComputePipeline,

    pub has_subgroup_matvec: bool,
    pub min_subgroup_rows_per_wg: u32,
    pub matvec_f32_sg: Option<wgpu::ComputePipeline>,
    pub matvec_f16_sg: Option<wgpu::ComputePipeline>,
    pub matvec_q8_0_sg: Option<wgpu::ComputePipeline>,
    pub matvec_q4_0_sg: Option<wgpu::ComputePipeline>,
    pub matvec_q5_0_sg: Option<wgpu::ComputePipeline>,
    pub matvec_iq4_nl_sg: Option<wgpu::ComputePipeline>,
    pub matvec_q4_k_sg: Option<wgpu::ComputePipeline>,
    pub matvec_q6_k_sg: Option<wgpu::ComputePipeline>,

    pub matmul_f32: wgpu::ComputePipeline,
    pub matmul_f16: wgpu::ComputePipeline,
    pub matmul_q8_0: wgpu::ComputePipeline,
    pub matmul_q4_0: wgpu::ComputePipeline,
    pub matmul_q5_0: wgpu::ComputePipeline,
    pub matmul_iq4_nl: wgpu::ComputePipeline,
    pub matmul_q4_k: wgpu::ComputePipeline,
    pub matmul_q6_k: wgpu::ComputePipeline,

    pub bgl_kv_append: wgpu::BindGroupLayout,
    pub bgl_kv_shift: wgpu::BindGroupLayout,
    pub bgl_flash_attn: wgpu::BindGroupLayout,
    pub bgl_flash_attn_splitk: wgpu::BindGroupLayout,
    pub bgl_argmax: wgpu::BindGroupLayout,
    pub kv_append: wgpu::ComputePipeline,
    pub kv_shift_rope: wgpu::ComputePipeline,
    pub flash_attn_prefill: wgpu::ComputePipeline,
    pub flash_attn_decode: wgpu::ComputePipeline,
    pub has_splitk_flash: bool,
    pub flash_attn_splitk_part: Option<wgpu::ComputePipeline>,
    pub flash_attn_splitk_reduce: Option<wgpu::ComputePipeline>,
    pub argmax_pass1: wgpu::ComputePipeline,
    pub argmax_pass2: wgpu::ComputePipeline,
}

impl std::fmt::Debug for GpuPipelines {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuPipelines").finish_non_exhaustive()
    }
}

impl GpuPipelines {
    pub fn new(ctx: &GpuContext) -> Result<Self> {
        let d = &ctx.device;

        let bgl_rmsnorm = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_rmsnorm"),
            entries: &[
                uniform_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, true),
                storage_entry(4, false),
            ],
        });

        let bgl_rope = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_rope"),
            entries: &[uniform_entry(0, true), storage_entry(1, false)],
        });

        let bgl_qk_norm_rope = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_qk_norm_rope"),
            entries: &[
                uniform_entry(0, true),
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, true),
                storage_entry(4, true),
            ],
        });

        let bgl_binary_rw_r = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_binary_rw_r"),
            entries: &[
                uniform_entry(0, true),
                storage_entry(1, false),
                storage_entry(2, true),
            ],
        });

        let bgl_mat = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_mat"),
            entries: &[
                uniform_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
            ],
        });

        let rmsnorm = build_compute_pipeline(
            ctx,
            "rmsnorm",
            include_str!("shaders/rmsnorm.wgsl"),
            &bgl_rmsnorm,
        )?;
        let rope =
            build_compute_pipeline(ctx, "rope", include_str!("shaders/rope.wgsl"), &bgl_rope)?;
        let qk_norm_rope = build_compute_pipeline(
            ctx,
            "qk_norm_rope",
            include_str!("shaders/qk_norm_rope.wgsl"),
            &bgl_qk_norm_rope,
        )?;
        let swiglu = build_compute_pipeline(
            ctx,
            "swiglu",
            include_str!("shaders/swiglu.wgsl"),
            &bgl_binary_rw_r,
        )?;
        let add_inplace = build_compute_pipeline(
            ctx,
            "add_inplace",
            include_str!("shaders/add_inplace.wgsl"),
            &bgl_binary_rw_r,
        )?;

        let matvec_f32 = build_compute_pipeline(
            ctx,
            "matvec_f32",
            include_str!("shaders/matvec_f32.wgsl"),
            &bgl_mat,
        )?;
        let matvec_f16 = build_compute_pipeline(
            ctx,
            "matvec_f16",
            include_str!("shaders/matvec_f16.wgsl"),
            &bgl_mat,
        )?;
        let matvec_q8_0 = build_compute_pipeline(
            ctx,
            "matvec_q8_0",
            include_str!("shaders/matvec_q8_0.wgsl"),
            &bgl_mat,
        )?;
        let matvec_q4_0 = build_compute_pipeline(
            ctx,
            "matvec_q4_0",
            include_str!("shaders/matvec_q4_0.wgsl"),
            &bgl_mat,
        )?;
        let matvec_q5_0 = build_compute_pipeline(
            ctx,
            "matvec_q5_0",
            include_str!("shaders/matvec_q5_0.wgsl"),
            &bgl_mat,
        )?;
        let matvec_iq4_nl = build_compute_pipeline(
            ctx,
            "matvec_iq4_nl",
            include_str!("shaders/matvec_iq4_nl.wgsl"),
            &bgl_mat,
        )?;
        let matvec_q4_k = build_compute_pipeline(
            ctx,
            "matvec_q4_k",
            include_str!("shaders/matvec_q4_k.wgsl"),
            &bgl_mat,
        )?;
        let matvec_q6_k = build_compute_pipeline(
            ctx,
            "matvec_q6_k",
            include_str!("shaders/matvec_q6_k.wgsl"),
            &bgl_mat,
        )?;

        let raw_max_sg = d.limits().max_subgroup_size;
        let eff_max_sg = if raw_max_sg == 0 { 128 } else { raw_max_sg };
        let has_subgroup_matvec = ctx.info.has_subgroups && eff_max_sg <= 128;
        let min_subgroup_rows_per_wg = if has_subgroup_matvec {
            (256 / eff_max_sg).max(1) * 4
        } else {
            1
        };
        let (
            matvec_f32_sg,
            matvec_f16_sg,
            matvec_q8_0_sg,
            matvec_q4_0_sg,
            matvec_q5_0_sg,
            matvec_iq4_nl_sg,
            matvec_q4_k_sg,
            matvec_q6_k_sg,
        ) = if has_subgroup_matvec {
            (
                Some(build_compute_pipeline(
                    ctx,
                    "matvec_f32_subgroup",
                    include_str!("shaders/matvec_f32_subgroup.wgsl"),
                    &bgl_mat,
                )?),
                Some(build_compute_pipeline(
                    ctx,
                    "matvec_f16_subgroup",
                    include_str!("shaders/matvec_f16_subgroup.wgsl"),
                    &bgl_mat,
                )?),
                Some(build_compute_pipeline(
                    ctx,
                    "matvec_q8_0_subgroup",
                    include_str!("shaders/matvec_q8_0_subgroup.wgsl"),
                    &bgl_mat,
                )?),
                Some(build_compute_pipeline(
                    ctx,
                    "matvec_q4_0_subgroup",
                    include_str!("shaders/matvec_q4_0_subgroup.wgsl"),
                    &bgl_mat,
                )?),
                Some(build_compute_pipeline(
                    ctx,
                    "matvec_q5_0_subgroup",
                    include_str!("shaders/matvec_q5_0_subgroup.wgsl"),
                    &bgl_mat,
                )?),
                Some(build_compute_pipeline(
                    ctx,
                    "matvec_iq4_nl_subgroup",
                    include_str!("shaders/matvec_iq4_nl_subgroup.wgsl"),
                    &bgl_mat,
                )?),
                Some(build_compute_pipeline(
                    ctx,
                    "matvec_q4_k_subgroup",
                    include_str!("shaders/matvec_q4_k_subgroup.wgsl"),
                    &bgl_mat,
                )?),
                Some(build_compute_pipeline(
                    ctx,
                    "matvec_q6_k_subgroup",
                    include_str!("shaders/matvec_q6_k_subgroup.wgsl"),
                    &bgl_mat,
                )?),
            )
        } else {
            (None, None, None, None, None, None, None, None)
        };

        let matmul_f32 = build_compute_pipeline(
            ctx,
            "matmul_f32",
            include_str!("shaders/matmul_f32.wgsl"),
            &bgl_mat,
        )?;
        let matmul_f16 = build_compute_pipeline(
            ctx,
            "matmul_f16",
            include_str!("shaders/matmul_f16.wgsl"),
            &bgl_mat,
        )?;
        let matmul_q8_0 = build_compute_pipeline(
            ctx,
            "matmul_q8_0",
            include_str!("shaders/matmul_q8_0.wgsl"),
            &bgl_mat,
        )?;
        let matmul_q4_0 = build_compute_pipeline(
            ctx,
            "matmul_q4_0",
            include_str!("shaders/matmul_q4_0.wgsl"),
            &bgl_mat,
        )?;
        let matmul_q5_0 = build_compute_pipeline(
            ctx,
            "matmul_q5_0",
            include_str!("shaders/matmul_q5_0.wgsl"),
            &bgl_mat,
        )?;
        let matmul_iq4_nl = build_compute_pipeline(
            ctx,
            "matmul_iq4_nl",
            include_str!("shaders/matmul_iq4_nl.wgsl"),
            &bgl_mat,
        )?;
        let matmul_q4_k = build_compute_pipeline(
            ctx,
            "matmul_q4_k",
            include_str!("shaders/matmul_q4_k.wgsl"),
            &bgl_mat,
        )?;
        let matmul_q6_k = build_compute_pipeline(
            ctx,
            "matmul_q6_k",
            include_str!("shaders/matmul_q6_k.wgsl"),
            &bgl_mat,
        )?;

        let bgl_kv_append = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_kv_append"),
            entries: &[
                uniform_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
            ],
        });

        let bgl_kv_shift = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_kv_shift"),
            entries: &[
                uniform_entry(0, true),
                storage_entry(1, false),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, false),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, false),
            ],
        });

        let bgl_flash_attn = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_flash_attn"),
            entries: &[
                uniform_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, false),
            ],
        });

        let bgl_flash_attn_splitk = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_flash_attn_splitk"),
            entries: &[
                uniform_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, false),
                storage_entry(7, false),
                storage_entry(8, false),
            ],
        });

        let bgl_argmax = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_argmax"),
            entries: &[
                uniform_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
            ],
        });

        let kv_append = build_compute_pipeline(
            ctx,
            "kv_append",
            include_str!("shaders/kv_append.wgsl"),
            &bgl_kv_append,
        )?;
        let kv_shift_rope = build_compute_pipeline(
            ctx,
            "kv_shift_rope",
            include_str!("shaders/kv_shift_rope.wgsl"),
            &bgl_kv_shift,
        )?;
        let flash_attn_prefill = build_compute_pipeline(
            ctx,
            "flash_attn_prefill",
            include_str!("shaders/flash_attn_prefill.wgsl"),
            &bgl_flash_attn,
        )?;
        let flash_attn_decode = build_compute_pipeline(
            ctx,
            "flash_attn_decode",
            include_str!("shaders/flash_attn_decode.wgsl"),
            &bgl_flash_attn,
        )?;
        let raw_min_sg = d.limits().min_subgroup_size;
        let eff_min_sg = if raw_min_sg == 0 { 8 } else { raw_min_sg };
        let has_splitk_flash = has_subgroup_matvec && eff_min_sg >= 8;
        let (flash_attn_splitk_part, flash_attn_splitk_reduce) = if has_splitk_flash {
            let splitk_shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("flash_attn_decode_splitk"),
                source: wgpu::ShaderSource::Wgsl(
                    include_str!("shaders/flash_attn_decode_splitk.wgsl").into(),
                ),
            });
            ctx.take_uncaptured_error()?;
            let part = build_compute_pipeline_entry(
                d,
                "flash_attn_splitk_part",
                &splitk_shader,
                "pass_part",
                &bgl_flash_attn_splitk,
            );
            ctx.take_uncaptured_error()?;
            let reduce = build_compute_pipeline_entry(
                d,
                "flash_attn_splitk_reduce",
                &splitk_shader,
                "pass_reduce",
                &bgl_flash_attn_splitk,
            );
            ctx.take_uncaptured_error()?;
            (Some(part), Some(reduce))
        } else {
            (None, None)
        };
        let argmax_shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("argmax_topk"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/argmax_topk.wgsl").into()),
        });
        ctx.take_uncaptured_error()?;
        let argmax_pass1 =
            build_compute_pipeline_entry(d, "argmax_pass1", &argmax_shader, "pass1", &bgl_argmax);
        ctx.take_uncaptured_error()?;
        let argmax_pass2 =
            build_compute_pipeline_entry(d, "argmax_pass2", &argmax_shader, "pass2", &bgl_argmax);
        ctx.take_uncaptured_error()?;

        ctx.poll_wait()?;
        Ok(Self {
            bgl_rmsnorm,
            bgl_rope,
            bgl_qk_norm_rope,
            bgl_binary_rw_r,
            bgl_mat,
            rmsnorm,
            rope,
            qk_norm_rope,
            swiglu,
            add_inplace,
            matvec_f32,
            matvec_f16,
            matvec_q8_0,
            matvec_q4_0,
            matvec_q5_0,
            matvec_iq4_nl,
            matvec_q4_k,
            matvec_q6_k,
            has_subgroup_matvec,
            min_subgroup_rows_per_wg,
            matvec_f32_sg,
            matvec_f16_sg,
            matvec_q8_0_sg,
            matvec_q4_0_sg,
            matvec_q5_0_sg,
            matvec_iq4_nl_sg,
            matvec_q4_k_sg,
            matvec_q6_k_sg,
            matmul_f32,
            matmul_f16,
            matmul_q8_0,
            matmul_q4_0,
            matmul_q5_0,
            matmul_iq4_nl,
            matmul_q4_k,
            matmul_q6_k,
            bgl_kv_append,
            bgl_kv_shift,
            bgl_flash_attn,
            bgl_flash_attn_splitk,
            bgl_argmax,
            kv_append,
            kv_shift_rope,
            flash_attn_prefill,
            flash_attn_decode,
            has_splitk_flash,
            flash_attn_splitk_part,
            flash_attn_splitk_reduce,
            argmax_pass1,
            argmax_pass2,
        })
    }

    pub fn matvec_smem_pipeline(&self, ty: GgmlType) -> Result<&wgpu::ComputePipeline> {
        match ty {
            GgmlType::F32 => Ok(&self.matvec_f32),
            GgmlType::F16 => Ok(&self.matvec_f16),
            GgmlType::Q8_0 => Ok(&self.matvec_q8_0),
            GgmlType::Q4_0 => Ok(&self.matvec_q4_0),
            GgmlType::Q5_0 => Ok(&self.matvec_q5_0),
            GgmlType::Iq4Nl => Ok(&self.matvec_iq4_nl),
            GgmlType::Q4_K => Ok(&self.matvec_q4_k),
            GgmlType::Q6_K => Ok(&self.matvec_q6_k),
            GgmlType::Other(code) => Err(AppError::UnsupportedTensorType(code)),
        }
    }

    pub fn matvec_pipeline(&self, ty: GgmlType) -> Result<&wgpu::ComputePipeline> {
        self.matvec_pipeline_for(ty, true)
    }

    /// Chọn pipeline GEMV: chỉ dùng subgroup (`vec4<f32>`) khi `vec4_aligned` (`in_dim % 4 == 0 && x_offset % 4 == 0`).
    pub fn matvec_pipeline_for(
        &self,
        ty: GgmlType,
        vec4_aligned: bool,
    ) -> Result<&wgpu::ComputePipeline> {
        if self.has_subgroup_matvec && vec4_aligned {
            let opt = match ty {
                GgmlType::F32 => self.matvec_f32_sg.as_ref(),
                GgmlType::F16 => self.matvec_f16_sg.as_ref(),
                GgmlType::Q8_0 => self.matvec_q8_0_sg.as_ref(),
                GgmlType::Q4_0 => self.matvec_q4_0_sg.as_ref(),
                GgmlType::Q5_0 => self.matvec_q5_0_sg.as_ref(),
                GgmlType::Iq4Nl => self.matvec_iq4_nl_sg.as_ref(),
                GgmlType::Q4_K => self.matvec_q4_k_sg.as_ref(),
                GgmlType::Q6_K => self.matvec_q6_k_sg.as_ref(),
                GgmlType::Other(code) => return Err(AppError::UnsupportedTensorType(code)),
            };
            if let Some(p) = opt {
                return Ok(p);
            }
        }
        self.matvec_smem_pipeline(ty)
    }

    pub fn matvec_dispatch_grid(&self, slab_rows: u32) -> (u32, u32) {
        self.matvec_dispatch_grid_for(slab_rows, true)
    }

    /// Tính lưới workgroup tương ứng với `matvec_pipeline_for`.
    pub fn matvec_dispatch_grid_for(&self, slab_rows: u32, vec4_aligned: bool) -> (u32, u32) {
        let tiles = if self.has_subgroup_matvec && vec4_aligned {
            slab_rows.div_ceil(self.min_subgroup_rows_per_wg.max(1))
        } else {
            slab_rows
        };
        (tiles.min(32768), tiles.div_ceil(32768))
    }

    pub fn matmul_dispatch(
        &self,
        ty: GgmlType,
        slab_rows: u32,
        batch: u32,
    ) -> Result<(&wgpu::ComputePipeline, u32, u32)> {
        let pipe = self.matmul_pipeline(ty)?;
        let gx = slab_rows.div_ceil(64);
        let gy = batch.div_ceil(Self::matmul_tile_n(ty));
        Ok((pipe, gx, gy))
    }

    pub fn matmul_tile_n(ty: GgmlType) -> u32 {
        match ty {
            GgmlType::Q4_K
            | GgmlType::Q6_K
            | GgmlType::Q8_0
            | GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Iq4Nl => 64,
            _ => 32,
        }
    }

    pub fn matmul_pipeline(&self, ty: GgmlType) -> Result<&wgpu::ComputePipeline> {
        match ty {
            GgmlType::F32 => Ok(&self.matmul_f32),
            GgmlType::F16 => Ok(&self.matmul_f16),
            GgmlType::Q8_0 => Ok(&self.matmul_q8_0),
            GgmlType::Q4_0 => Ok(&self.matmul_q4_0),
            GgmlType::Q5_0 => Ok(&self.matmul_q5_0),
            GgmlType::Iq4Nl => Ok(&self.matmul_iq4_nl),
            GgmlType::Q4_K => Ok(&self.matmul_q4_k),
            GgmlType::Q6_K => Ok(&self.matmul_q6_k),
            GgmlType::Other(code) => Err(AppError::UnsupportedTensorType(code)),
        }
    }
}
