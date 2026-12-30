//! Pre-allocated KV cache on CUDA VRAM (`F32` / `F16` / `Q8_G`) with bidirectional GPU↔CPU sync.

use std::ffi::c_void;
use std::sync::Arc;

use crate::error::{AppError, Result};
use crate::gpu_backend::{bytes_to_f32_slice, f32_slice_to_bytes};
use crate::gpu_cuda::device::{launch_kernel, CudaBuffer, CudaContext, CudaModules, CudaStream};
use crate::kv_cache::{kv_q8_group_size, kv_q8_groups_per_head, KvCache, KvMode, KvType};
use crate::model::ModelConfig;
use crate::ops::RopeLayout;

pub fn kv_type_code(ty: KvType) -> Result<u32> {
    match ty {
        KvType::F32 => Ok(0),
        KvType::F16 => Ok(1),
        KvType::Q8 => Ok(2),
        KvType::KvBits => Err(AppError::Gpu(
            "backend CUDA v0.10.0 chưa hỗ trợ KVBits (dùng `--gpu-backend vulkan` hoặc CPU)".into(),
        )),
    }
}

pub struct CudaKvCache {
    pub k_buf: CudaBuffer,
    pub v_buf: CudaBuffer,
    pub k_scales: CudaBuffer,
    pub v_scales: CudaBuffer,
    pub n_layers: usize,
    pub n_ctx: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub kv_width: usize,
    pub q8_groups_per_head: usize,
    pub q8_group_size: usize,
    pub kv_type: KvType,
    pub kv_mode: KvMode,
    pub kv_len: usize,
    pub total_bytes: u64,
}

impl CudaKvCache {
    pub fn new(
        ctx: Arc<CudaContext>,
        stream: &CudaStream,
        cfg: &ModelConfig,
        n_layers: usize,
        n_ctx: usize,
        kv_type: KvType,
        kv_mode: KvMode,
    ) -> Result<Self> {
        let _ = kv_type_code(kv_type)?;
        if n_ctx == 0 || n_layers == 0 {
            return Err(AppError::InvalidInput(
                "CudaKvCache yêu cầu n_ctx > 0 và n_layers > 0".into(),
            ));
        }
        if cfg.head_dim > 256 {
            return Err(AppError::Gpu(format!(
                "Flash-Attention CUDA hiện hỗ trợ head_dim <= 256 (nhận {})",
                cfg.head_dim
            )));
        }
        let kv_width = cfg.kv_width();
        let elems = n_layers * n_ctx * kv_width;
        let elem_bytes = match kv_type {
            KvType::F32 => 4,
            KvType::F16 => 2,
            KvType::Q8 => 1,
            KvType::KvBits => unreachable!(),
        };
        let buf_bytes = elems * elem_bytes;
        let q8_groups_per_head = if kv_type == KvType::Q8 {
            kv_q8_groups_per_head(cfg.head_dim)
        } else {
            1
        };
        let q8_group_size = if kv_type == KvType::Q8 {
            kv_q8_group_size(cfg.head_dim)
        } else {
            cfg.head_dim
        };
        let scale_bytes = if kv_type == KvType::Q8 {
            n_layers * n_ctx * cfg.n_kv_heads * q8_groups_per_head * 4
        } else {
            16
        };

        let k_buf = CudaBuffer::zeroed(Arc::clone(&ctx), stream, buf_bytes)?;
        let v_buf = CudaBuffer::zeroed(Arc::clone(&ctx), stream, buf_bytes)?;
        let k_scales = CudaBuffer::zeroed(Arc::clone(&ctx), stream, scale_bytes)?;
        let v_scales = CudaBuffer::zeroed(Arc::clone(&ctx), stream, scale_bytes)?;
        let total_bytes = (buf_bytes * 2 + scale_bytes * 2) as u64;

        Ok(Self {
            k_buf,
            v_buf,
            k_scales,
            v_scales,
            n_layers,
            n_ctx,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            kv_width,
            q8_groups_per_head,
            q8_group_size,
            kv_type,
            kv_mode,
            kv_len: 0,
            total_bytes,
        })
    }

    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        if new_len > self.n_ctx {
            return Err(AppError::ContextOverflow {
                pos: new_len,
                ctx: self.n_ctx,
            });
        }
        self.kv_len = new_len;
        Ok(())
    }

    pub fn shift_if_full(
        &mut self,
        stream: &CudaStream,
        mods: &CudaModules,
        cfg: &ModelConfig,
        rope_layout: RopeLayout,
        current_len: usize,
    ) -> Result<usize> {
        let KvMode::Shift { sink_tokens } = self.kv_mode else {
            return Ok(0);
        };
        if current_len < self.n_ctx {
            return Ok(0);
        }
        let sink = sink_tokens.min(self.n_ctx.saturating_sub(2));
        let keep_tail = (self.n_ctx - sink) / 2;
        if keep_tail == 0 || current_len <= sink + keep_tail {
            return Ok(0);
        }
        let drop_cnt = current_len - sink - keep_tail;
        let kv_ty = kv_type_code(self.kv_type)?;
        let interleaved = u32::from(rope_layout == RopeLayout::Interleaved);

        for layer in 0..self.n_layers {
            let mut k_ptr = self.k_buf.ptr();
            let mut v_ptr = self.v_buf.ptr();
            let mut ks_ptr = self.k_scales.ptr();
            let mut vs_ptr = self.v_scales.ptr();
            let mut layer_u = layer as u32;
            let mut n_ctx_u = self.n_ctx as u32;
            let mut n_kvh_u = self.n_kv_heads as u32;
            let mut hd_u = self.head_dim as u32;
            let mut rdim_u = cfg.rope_dim as u32;
            let mut ilv_u = interleaved;
            let mut kv_ty_u = kv_ty;
            let mut grp_u = self.q8_group_size as u32;
            let mut src_start = (sink + drop_cnt) as u32;
            let mut dst_start = sink as u32;
            let mut count_u = keep_tail as u32;
            let mut delta_u = drop_cnt as u32;
            let mut theta = cfg.rope_theta;

            let mut params: [*mut c_void; 17] = [
                &mut k_ptr as *mut _ as *mut c_void,
                &mut v_ptr as *mut _ as *mut c_void,
                &mut ks_ptr as *mut _ as *mut c_void,
                &mut vs_ptr as *mut _ as *mut c_void,
                &mut layer_u as *mut _ as *mut c_void,
                &mut n_ctx_u as *mut _ as *mut c_void,
                &mut n_kvh_u as *mut _ as *mut c_void,
                &mut hd_u as *mut _ as *mut c_void,
                &mut rdim_u as *mut _ as *mut c_void,
                &mut ilv_u as *mut _ as *mut c_void,
                &mut kv_ty_u as *mut _ as *mut c_void,
                &mut grp_u as *mut _ as *mut c_void,
                &mut src_start as *mut _ as *mut c_void,
                &mut dst_start as *mut _ as *mut c_void,
                &mut count_u as *mut _ as *mut c_void,
                &mut delta_u as *mut _ as *mut c_void,
                &mut theta as *mut _ as *mut c_void,
            ];
            // SAFETY: Parameter pointers match `acme_kv_shift_rope` in `cuda/ops.cu`.
            unsafe {
                launch_kernel(
                    stream,
                    mods.kv_shift_rope,
                    (self.n_kv_heads as u32, keep_tail as u32, 1),
                    (32, 1, 1),
                    &mut params,
                    "acme_kv_shift_rope",
                )?;
            }
        }
        stream.sync()?;
        self.kv_len = current_len - drop_cnt;
        Ok(drop_cnt)
    }

    pub fn download_kv_range(
        &self,
        stream: &CudaStream,
        cpu_kv: &mut KvCache,
        start_pos: usize,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let elem_bytes = match self.kv_type {
            KvType::F32 => 4,
            KvType::F16 => 2,
            KvType::Q8 => 1,
            KvType::KvBits => return Err(AppError::Gpu("KVBits không hỗ trợ trên CUDA".into())),
        };
        let row_bytes = self.kv_width * elem_bytes;
        let len_bytes = count * row_bytes;
        let scales_per_tok = self.n_kv_heads * self.q8_groups_per_head;
        let s_len_f32 = count * scales_per_tok;

        let mut k_tmp = vec![0u8; len_bytes];
        let mut v_tmp = vec![0u8; len_bytes];
        let mut ks_bytes = vec![
            0u8;
            if self.kv_type == KvType::Q8 {
                s_len_f32 * 4
            } else {
                0
            }
        ];
        let mut vs_bytes = vec![
            0u8;
            if self.kv_type == KvType::Q8 {
                s_len_f32 * 4
            } else {
                0
            }
        ];
        let mut ks_f32 = vec![
            0.0f32;
            if self.kv_type == KvType::Q8 {
                s_len_f32
            } else {
                0
            }
        ];
        let mut vs_f32 = vec![
            0.0f32;
            if self.kv_type == KvType::Q8 {
                s_len_f32
            } else {
                0
            }
        ];

        for layer in 0..self.n_layers {
            let off_bytes = (layer * self.n_ctx + start_pos) * row_bytes;
            self.k_buf.download_bytes(stream, off_bytes, &mut k_tmp)?;
            self.v_buf.download_bytes(stream, off_bytes, &mut v_tmp)?;
            if self.kv_type == KvType::Q8 {
                let s_off = (layer * self.n_ctx + start_pos) * scales_per_tok * 4;
                self.k_scales.download_bytes(stream, s_off, &mut ks_bytes)?;
                self.v_scales.download_bytes(stream, s_off, &mut vs_bytes)?;
            }
            stream.sync()?;
            if self.kv_type == KvType::Q8 {
                bytes_to_f32_slice(&ks_bytes, &mut ks_f32)?;
                bytes_to_f32_slice(&vs_bytes, &mut vs_f32)?;
            }
            cpu_kv.copy_range_from_gpu_bytes(
                layer,
                start_pos..start_pos + count,
                &k_tmp,
                &v_tmp,
                &ks_f32,
                &vs_f32,
            )?;
        }
        Ok(())
    }

    pub fn upload_kv_range(
        &self,
        stream: &CudaStream,
        cpu_kv: &KvCache,
        start_pos: usize,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let elem_bytes = match self.kv_type {
            KvType::F32 => 4,
            KvType::F16 => 2,
            KvType::Q8 => 1,
            KvType::KvBits => return Err(AppError::Gpu("KVBits không hỗ trợ trên CUDA".into())),
        };
        let row_bytes = self.kv_width * elem_bytes;
        let mut k_tmp = Vec::new();
        let mut v_tmp = Vec::new();
        let mut ks_f32 = Vec::new();
        let mut vs_f32 = Vec::new();
        let mut ks_bytes = Vec::new();
        let mut vs_bytes = Vec::new();

        for layer in 0..self.n_layers {
            k_tmp.clear();
            v_tmp.clear();
            ks_f32.clear();
            vs_f32.clear();
            cpu_kv.copy_range_to_gpu_bytes(
                layer,
                start_pos..start_pos + count,
                &mut k_tmp,
                &mut v_tmp,
                &mut ks_f32,
                &mut vs_f32,
            )?;
            let off_bytes = (layer * self.n_ctx + start_pos) * row_bytes;
            self.k_buf.upload_bytes(stream, off_bytes, &k_tmp)?;
            self.v_buf.upload_bytes(stream, off_bytes, &v_tmp)?;
            if self.kv_type == KvType::Q8 {
                f32_slice_to_bytes(&ks_f32, &mut ks_bytes);
                f32_slice_to_bytes(&vs_f32, &mut vs_bytes);
                let s_off = (layer * self.n_ctx + start_pos)
                    * self.n_kv_heads
                    * self.q8_groups_per_head
                    * 4;
                self.k_scales.upload_bytes(stream, s_off, &ks_bytes)?;
                self.v_scales.upload_bytes(stream, s_off, &vs_bytes)?;
            }
        }
        stream.sync()?;
        Ok(())
    }
}
