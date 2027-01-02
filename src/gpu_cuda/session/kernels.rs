//! Low-level CUDA kernel launch helpers (embed, RMSNorm, Q8_1, GEMV/GEMM, SwiGLU, Top-K, argmax).

use std::ffi::c_void;

use crate::error::{AppError, Result};
use crate::gguf::GgmlType;
use crate::gpu_backend::{GPU_ARGMAX_MAX_WGS, GPU_TOPK_MAX};
use crate::gpu_cuda::device::{launch_kernel, CudaBuffer, CudaModules};

use super::{CudaMatrix, CudaPrefillMode, CudaSession, LmHeadMode};

impl CudaSession {
    pub(super) fn launch_embed(
        &self,
        use_dev_token: bool,
        token_imm: u32,
        batch: usize,
        tokens_ptr: u64,
    ) -> Result<()> {
        let mut tbl = self.shared.token_embd.buf.ptr();
        let mut dev_t = tokens_ptr;
        let mut tok_i = token_imm;
        let mut use_d = u32::from(use_dev_token);
        let mut wty = self.shared.token_embd.ty.as_u32();
        let mut rb = self.shared.token_embd.row_bytes as u32;
        let mut d_u = self.cfg.d_model as u32;
        let mut v_u = self.cfg.vocab as u32;
        let mut b_u = batch as u32;
        let mut out_p = self.shared.x_buf.ptr();
        let mut params: [*mut c_void; 10] = [
            &mut tbl as *mut _ as *mut c_void,
            &mut dev_t as *mut _ as *mut c_void,
            &mut tok_i as *mut _ as *mut c_void,
            &mut use_d as *mut _ as *mut c_void,
            &mut wty as *mut _ as *mut c_void,
            &mut rb as *mut _ as *mut c_void,
            &mut d_u as *mut _ as *mut c_void,
            &mut v_u as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
            &mut out_p as *mut _ as *mut c_void,
        ];
        let gx = (self.cfg.d_model as u32).div_ceil(256).max(1);
        // SAFETY: Args match `acme_embed_tokens`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.embed_tokens,
                (gx, batch as u32, 1),
                (256, 1, 1),
                &mut params,
                "acme_embed_tokens",
            )
        }
    }

    pub(super) fn will_use_cublas(&self, batch: usize) -> bool {
        batch >= 10
            && match self.prefill_mode {
                CudaPrefillMode::MmqWmma => false,
                CudaPrefillMode::Cublas => true,
                CudaPrefillMode::Auto => batch >= 64,
            }
    }

    pub(super) fn launch_rmsnorm_f32(
        &self,
        x_buf: &CudaBuffer,
        w_buf: &CudaBuffer,
        y_f32: &CudaBuffer,
        batch: usize,
    ) -> Result<()> {
        let mut x_p = x_buf.ptr();
        let mut w_p = w_buf.ptr();
        let mut y_p = y_f32.ptr();
        let mut d_u = self.cfg.d_model as u32;
        let mut b_u = batch as u32;
        let mut eps = self.cfg.rms_eps;
        let mut params: [*mut c_void; 6] = [
            &mut x_p as *mut _ as *mut c_void,
            &mut w_p as *mut _ as *mut c_void,
            &mut y_p as *mut _ as *mut c_void,
            &mut d_u as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        // SAFETY: Args match `acme_rmsnorm_f32`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.rmsnorm_f32,
                (batch as u32, 1, 1),
                (256, 1, 1),
                &mut params,
                "acme_rmsnorm_f32",
            )
        }
    }

    pub(super) fn launch_rmsnorm_f16(
        &self,
        x_buf: &CudaBuffer,
        w_buf: &CudaBuffer,
        y_f16: &CudaBuffer,
        batch: usize,
    ) -> Result<()> {
        let mut x_p = x_buf.ptr();
        let mut w_p = w_buf.ptr();
        let mut y_p = y_f16.ptr();
        let mut d_u = self.cfg.d_model as u32;
        let mut b_u = batch as u32;
        let mut eps = self.cfg.rms_eps;
        let mut params: [*mut c_void; 6] = [
            &mut x_p as *mut _ as *mut c_void,
            &mut w_p as *mut _ as *mut c_void,
            &mut y_p as *mut _ as *mut c_void,
            &mut d_u as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        // SAFETY: Args match `acme_rmsnorm_f16`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.rmsnorm_f16,
                (batch as u32, 1, 1),
                (256, 1, 1),
                &mut params,
                "acme_rmsnorm_f16",
            )
        }
    }

    pub(super) fn launch_rmsnorm_q8_1(
        &self,
        x_buf: &CudaBuffer,
        w_buf: &CudaBuffer,
        y_f32: &CudaBuffer,
        batch: usize,
        write_f32: bool,
    ) -> Result<()> {
        self.launch_rmsnorm_q8_1_ptr(x_buf.ptr(), w_buf, y_f32, batch, write_f32)
    }

    pub(super) fn launch_rmsnorm_q8_1_ptr(
        &self,
        x_ptr: u64,
        w_buf: &CudaBuffer,
        y_f32: &CudaBuffer,
        batch: usize,
        write_f32: bool,
    ) -> Result<()> {
        let mut x_p = x_ptr;
        let mut w_p = w_buf.ptr();
        let mut y_p = y_f32.ptr();
        let mut q8_p = self.shared.q8_buf.ptr();
        let mut d_u = self.cfg.d_model as u32;
        let mut b_u = batch as u32;
        let mut wf = u32::from(write_f32);
        let mut eps = self.cfg.rms_eps;
        let mut params: [*mut c_void; 8] = [
            &mut x_p as *mut _ as *mut c_void,
            &mut w_p as *mut _ as *mut c_void,
            &mut y_p as *mut _ as *mut c_void,
            &mut q8_p as *mut _ as *mut c_void,
            &mut d_u as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
            &mut wf as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        // SAFETY: Args match `acme_rmsnorm_q8_1`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.rmsnorm_q8_1,
                (batch as u32, 1, 1),
                (256, 1, 1),
                &mut params,
                "acme_rmsnorm_q8_1",
            )
        }
    }

    pub(super) fn launch_quantize_q8_1(&self, x_buf: &CudaBuffer, n_elems: usize) -> Result<()> {
        let total_blocks = (n_elems / 32) as u32;
        let mut x_p = x_buf.ptr();
        let mut q8_p = self.shared.q8_buf.ptr();
        let mut tb = total_blocks;
        let mut params: [*mut c_void; 3] = [
            &mut x_p as *mut _ as *mut c_void,
            &mut q8_p as *mut _ as *mut c_void,
            &mut tb as *mut _ as *mut c_void,
        ];
        let gx = total_blocks.div_ceil(8).max(1);
        // SAFETY: Args match `acme_quantize_q8_1`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.quantize_q8_1,
                (gx, 1, 1),
                (256, 1, 1),
                &mut params,
                "acme_quantize_q8_1",
            )
        }
    }

    pub(super) fn launch_matvec_q4_k_multi(
        &self,
        m0: &CudaMatrix,
        y0: &CudaBuffer,
        m1: &CudaMatrix,
        y1: &CudaBuffer,
        m2: Option<(&CudaMatrix, &CudaBuffer)>,
    ) -> Result<()> {
        let mut w0_p = m0.buf.ptr();
        let mut y0_p = y0.ptr();
        let mut o0_u = m0.out_dim as u32;
        let mut w1_p = m1.buf.ptr();
        let mut y1_p = y1.ptr();
        let mut o1_u = m1.out_dim as u32;
        let (mut w2_p, mut y2_p, mut o2_u) = match m2 {
            Some((mat, buf)) => (mat.buf.ptr(), buf.ptr(), mat.out_dim as u32),
            None => (m0.buf.ptr(), y0.ptr(), 0u32),
        };
        let mut x_p = self.shared.q8_buf.ptr();
        let mut in_u = m0.in_dim as u32;
        let mut ty2_u = m2.map_or(GgmlType::Q4_K.as_u32(), |(mat, _)| mat.ty.as_u32());
        let mut params: [*mut c_void; 12] = [
            &mut w0_p as *mut _ as *mut c_void,
            &mut y0_p as *mut _ as *mut c_void,
            &mut o0_u as *mut _ as *mut c_void,
            &mut w1_p as *mut _ as *mut c_void,
            &mut y1_p as *mut _ as *mut c_void,
            &mut o1_u as *mut _ as *mut c_void,
            &mut w2_p as *mut _ as *mut c_void,
            &mut y2_p as *mut _ as *mut c_void,
            &mut o2_u as *mut _ as *mut c_void,
            &mut x_p as *mut _ as *mut c_void,
            &mut in_u as *mut _ as *mut c_void,
            &mut ty2_u as *mut _ as *mut c_void,
        ];
        let total_out = o0_u + o1_u + o2_u;
        let gx = total_out.div_ceil(8).max(1);
        // SAFETY: Args match `acme_matvec_q4_k_multi_dp4a`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.matvec_q4_k_multi,
                (gx, 1, 1),
                (128, 1, 1),
                &mut params,
                "acme_matvec_q4_k_multi_dp4a",
            )
        }
    }

    pub(super) fn launch_mmq_small_q4_k_multi(
        &self,
        m0: &CudaMatrix,
        y0: &CudaBuffer,
        m1: &CudaMatrix,
        y1: &CudaBuffer,
        m2: Option<(&CudaMatrix, &CudaBuffer)>,
        batch: usize,
    ) -> Result<()> {
        let mut w0_p = m0.buf.ptr();
        let mut y0_p = y0.ptr();
        let mut o0_u = m0.out_dim as u32;
        let mut w1_p = m1.buf.ptr();
        let mut y1_p = y1.ptr();
        let mut o1_u = m1.out_dim as u32;
        let (mut w2_p, mut y2_p, mut o2_u) = match m2 {
            Some((mat, buf)) => (mat.buf.ptr(), buf.ptr(), mat.out_dim as u32),
            None => (m0.buf.ptr(), y0.ptr(), 0u32),
        };
        let mut x_p = self.shared.q8_buf.ptr();
        let mut in_u = m0.in_dim as u32;
        let mut b_u = batch as u32;
        let mut ty2_u = m2.map_or(GgmlType::Q4_K.as_u32(), |(mat, _)| mat.ty.as_u32());
        let mut params: [*mut c_void; 13] = [
            &mut w0_p as *mut _ as *mut c_void,
            &mut y0_p as *mut _ as *mut c_void,
            &mut o0_u as *mut _ as *mut c_void,
            &mut w1_p as *mut _ as *mut c_void,
            &mut y1_p as *mut _ as *mut c_void,
            &mut o1_u as *mut _ as *mut c_void,
            &mut w2_p as *mut _ as *mut c_void,
            &mut y2_p as *mut _ as *mut c_void,
            &mut o2_u as *mut _ as *mut c_void,
            &mut x_p as *mut _ as *mut c_void,
            &mut in_u as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
            &mut ty2_u as *mut _ as *mut c_void,
        ];
        let total_out = o0_u + o1_u + o2_u;
        let gx = total_out.div_ceil(8).max(1);
        // SAFETY: Args match `acme_mmq_small_q4_k_multi_dp4a`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.mmq_small_q4_k_multi,
                (gx, 1, 1),
                (128, 1, 1),
                &mut params,
                "acme_mmq_small_q4_k_multi_dp4a",
            )
        }
    }

    pub(super) fn launch_linear(
        &self,
        mat: &CudaMatrix,
        x_f32: &CudaBuffer,
        y_out: &CudaBuffer,
        batch: usize,
        accum_y: bool,
    ) -> Result<()> {
        self.launch_linear_with_f16(mat, x_f32, y_out, batch, accum_y, false)
    }

    pub(super) fn launch_linear_with_f16(
        &self,
        mat: &CudaMatrix,
        x_f32: &CudaBuffer,
        y_out: &CudaBuffer,
        batch: usize,
        accum_y: bool,
        reuse_x_f16: bool,
    ) -> Result<()> {
        if batch == 1 {
            let (f, rows_per_blk) = if mat.ty == GgmlType::Q6_K
                && mat.in_dim >= 1024
                && mat.in_dim.is_multiple_of(256)
                && mat.out_dim >= 2048
            {
                (self.shared.mods.matvec_q6_k_r4, 16u32)
            } else {
                (
                    self.shared.mods.matvec_fn(mat.ty)?,
                    CudaModules::matvec_rows_per_block(mat.ty),
                )
            };
            let mut w_p = mat.buf.ptr();
            let mut x_p = match mat.ty {
                GgmlType::F16 | GgmlType::F32 => x_f32.ptr(),
                _ => self.shared.q8_buf.ptr(),
            };
            let mut y_p = y_out.ptr();
            let mut in_u = mat.in_dim as u32;
            let mut out_u = mat.out_dim as u32;
            let mut acc_u = u32::from(accum_y);
            let mut params: [*mut c_void; 6] = [
                &mut w_p as *mut _ as *mut c_void,
                &mut x_p as *mut _ as *mut c_void,
                &mut y_p as *mut _ as *mut c_void,
                &mut in_u as *mut _ as *mut c_void,
                &mut out_u as *mut _ as *mut c_void,
                &mut acc_u as *mut _ as *mut c_void,
            ];
            let gx = (mat.out_dim as u32).div_ceil(rows_per_blk).max(1);
            // SAFETY: Args match `acme_matvec_*`.
            return unsafe {
                launch_kernel(
                    &self.shared.stream,
                    f,
                    (gx, 1, 1),
                    (128, 1, 1),
                    &mut params,
                    "acme_matvec",
                )
            };
        }

        if batch <= 9 {
            let f = self.shared.mods.mmq_small_fn(mat.ty)?;
            let mut w_p = mat.buf.ptr();
            let mut x_p = match mat.ty {
                GgmlType::F16 | GgmlType::F32 => x_f32.ptr(),
                _ => self.shared.q8_buf.ptr(),
            };
            let mut y_p = y_out.ptr();
            let mut in_u = mat.in_dim as u32;
            let mut out_u = mat.out_dim as u32;
            let mut b_u = batch as u32;
            let mut acc_u = u32::from(accum_y);
            let mut params: [*mut c_void; 7] = [
                &mut w_p as *mut _ as *mut c_void,
                &mut x_p as *mut _ as *mut c_void,
                &mut y_p as *mut _ as *mut c_void,
                &mut in_u as *mut _ as *mut c_void,
                &mut out_u as *mut _ as *mut c_void,
                &mut b_u as *mut _ as *mut c_void,
                &mut acc_u as *mut _ as *mut c_void,
            ];
            let rows_per_blk = CudaModules::mmq_small_rows_per_block(mat.ty);
            let gx = (mat.out_dim as u32).div_ceil(rows_per_blk).max(1);
            // SAFETY: Args match `acme_mmq_small_*`.
            return unsafe {
                launch_kernel(
                    &self.shared.stream,
                    f,
                    (gx, 1, 1),
                    (128, 1, 1),
                    &mut params,
                    "acme_mmq_small",
                )
            };
        }

        // Prefill `batch >= 10`: Auto routes `batch >= 64` to pre-warmed `cuBLASLt` Tensor Cores
        // and `10 <= batch < 64` to fused WMMA MMQ (`mmq`/`cublas` env vars override explicitly).
        let use_mmq = match self.prefill_mode {
            CudaPrefillMode::MmqWmma => true,
            CudaPrefillMode::Cublas => false,
            CudaPrefillMode::Auto => batch < 64,
        };
        if use_mmq {
            let f = self.shared.mods.mmq_prefill_fn(mat.ty)?;
            let mut w_p = mat.buf.ptr();
            let mut x_p = x_f32.ptr();
            let mut y_p = y_out.ptr();
            let mut in_u = mat.in_dim as u32;
            let mut out_u = mat.out_dim as u32;
            let mut b_u = batch as u32;
            let mut rb_u = mat.row_bytes as u32;
            let mut acc_u = u32::from(accum_y);
            let mut params: [*mut c_void; 8] = [
                &mut w_p as *mut _ as *mut c_void,
                &mut x_p as *mut _ as *mut c_void,
                &mut y_p as *mut _ as *mut c_void,
                &mut in_u as *mut _ as *mut c_void,
                &mut out_u as *mut _ as *mut c_void,
                &mut b_u as *mut _ as *mut c_void,
                &mut rb_u as *mut _ as *mut c_void,
                &mut acc_u as *mut _ as *mut c_void,
            ];
            let gx = (mat.out_dim as u32).div_ceil(64).max(1);
            let gy = (batch as u32).div_ceil(64).max(1);
            // SAFETY: Args match `acme_mmq_prefill_*` in `cuda/prefill_gemm.cu`.
            return unsafe {
                launch_kernel(
                    &self.shared.stream,
                    f,
                    (gx, gy, 1),
                    (128, 1, 1),
                    &mut params,
                    "acme_mmq_prefill",
                )
            };
        }

        let cublas = self
            .shared
            .cublas
            .as_ref()
            .ok_or_else(|| AppError::Gpu("cuBLASLt chưa khởi tạo".into()))?;
        let x_f16_buf = self
            .shared
            .x_f16_buf
            .as_ref()
            .ok_or_else(|| AppError::Gpu("x_f16_buf chưa khởi tạo".into()))?;
        let w_f16_scratch = self
            .shared
            .w_f16_scratch
            .as_ref()
            .ok_or_else(|| AppError::Gpu("w_f16_scratch chưa khởi tạo".into()))?;

        if !reuse_x_f16 {
            let n_x = (batch * mat.in_dim) as u32;
            let mut src_p = x_f32.ptr();
            let mut dst_p = x_f16_buf.ptr();
            let mut n_u = n_x;
            let mut params: [*mut c_void; 3] = [
                &mut src_p as *mut _ as *mut c_void,
                &mut dst_p as *mut _ as *mut c_void,
                &mut n_u as *mut _ as *mut c_void,
            ];
            let n_threads = if n_x.is_multiple_of(4) { n_x >> 2 } else { n_x };
            let gx = n_threads.div_ceil(256).max(1);
            // SAFETY: Args match `acme_f32_to_f16`.
            unsafe {
                launch_kernel(
                    &self.shared.stream,
                    self.shared.mods.f32_to_f16,
                    (gx, 1, 1),
                    (256, 1, 1),
                    &mut params,
                    "acme_f32_to_f16",
                )?;
            }
        }

        let beta = if accum_y { 1.0f32 } else { 0.0f32 };
        if let Some(dq_fn) = self.shared.mods.dequant_f16_fn(mat.ty)? {
            let raw_rows = (w_f16_scratch.bytes() / (mat.in_dim * 2).max(1)).max(1);
            let max_rows_per_tile = if raw_rows >= mat.out_dim {
                mat.out_dim
            } else if raw_rows >= 16 {
                raw_rows & !15
            } else {
                raw_rows
            };
            if max_rows_per_tile >= mat.out_dim {
                self.launch_dequant_mat_to_f16(mat, w_f16_scratch, 0)?;
                return cublas.gemm_f16_nt_to_f32(
                    &self.shared.stream,
                    batch,
                    mat.out_dim,
                    mat.in_dim,
                    x_f16_buf.ptr(),
                    w_f16_scratch.ptr(),
                    y_out.ptr(),
                    1.0,
                    beta,
                );
            }
            let is_kquant = matches!(mat.ty, GgmlType::Q4_K | GgmlType::Q6_K);
            let n_work = if is_kquant {
                (mat.in_dim >> 3) as u32
            } else {
                mat.in_dim as u32
            };
            let block_x = if is_kquant && (n_work <= 128 || n_work.is_multiple_of(128)) {
                128
            } else {
                256
            };
            let gx = n_work.div_ceil(block_x).max(1);
            let mut r0 = 0usize;
            while r0 < mat.out_dim {
                let n_rows = (mat.out_dim - r0).min(max_rows_per_tile);
                let mut w_p = mat.buf.ptr();
                let mut dst_p = w_f16_scratch.ptr();
                let mut in_u = mat.in_dim as u32;
                let mut r0_u = r0 as u32;
                let mut nr_u = n_rows as u32;
                let mut params: [*mut c_void; 5] = [
                    &mut w_p as *mut _ as *mut c_void,
                    &mut dst_p as *mut _ as *mut c_void,
                    &mut in_u as *mut _ as *mut c_void,
                    &mut r0_u as *mut _ as *mut c_void,
                    &mut nr_u as *mut _ as *mut c_void,
                ];
                // SAFETY: Args match `acme_dequant_f16_*`.
                unsafe {
                    launch_kernel(
                        &self.shared.stream,
                        dq_fn,
                        (gx, n_rows as u32, 1),
                        (block_x, 1, 1),
                        &mut params,
                        "acme_dequant_f16",
                    )?;
                }
                let d_ptr = y_out.ptr() + (r0 * 4) as u64;
                cublas.gemm_f16_nt_to_f32_strided(
                    &self.shared.stream,
                    batch,
                    n_rows,
                    mat.in_dim,
                    mat.out_dim,
                    x_f16_buf.ptr(),
                    w_f16_scratch.ptr(),
                    d_ptr,
                    1.0,
                    beta,
                )?;
                r0 += n_rows;
            }
            Ok(())
        } else {
            cublas.gemm_f16_nt_to_f32(
                &self.shared.stream,
                batch,
                mat.out_dim,
                mat.in_dim,
                x_f16_buf.ptr(),
                mat.buf.ptr(),
                y_out.ptr(),
                1.0,
                beta,
            )
        }
    }

    pub(super) fn launch_dequant_mat_to_f16(
        &self,
        mat: &CudaMatrix,
        dst_buf: &CudaBuffer,
        dst_byte_off: usize,
    ) -> Result<()> {
        if let Some(dq_fn) = self.shared.mods.dequant_f16_fn(mat.ty)? {
            let mut w_p = mat.buf.ptr();
            let mut dst_p = dst_buf.ptr() + dst_byte_off as u64;
            let mut in_u = mat.in_dim as u32;
            let mut r0_u = 0u32;
            let mut nr_u = mat.out_dim as u32;
            let mut params: [*mut c_void; 5] = [
                &mut w_p as *mut _ as *mut c_void,
                &mut dst_p as *mut _ as *mut c_void,
                &mut in_u as *mut _ as *mut c_void,
                &mut r0_u as *mut _ as *mut c_void,
                &mut nr_u as *mut _ as *mut c_void,
            ];
            let is_kquant = matches!(mat.ty, GgmlType::Q4_K | GgmlType::Q6_K);
            let n_work = if is_kquant {
                (mat.in_dim >> 3) as u32
            } else {
                mat.in_dim as u32
            };
            let block_x = if is_kquant && (n_work <= 128 || n_work.is_multiple_of(128)) {
                128
            } else {
                256
            };
            let gx = n_work.div_ceil(block_x).max(1);
            // SAFETY: Args match `acme_dequant_f16_*`.
            unsafe {
                launch_kernel(
                    &self.shared.stream,
                    dq_fn,
                    (gx, mat.out_dim as u32, 1),
                    (block_x, 1, 1),
                    &mut params,
                    "acme_dequant_f16",
                )
            }
        } else {
            dst_buf.copy_from_device(
                &self.shared.stream,
                dst_byte_off,
                &mat.buf,
                0,
                mat.out_dim * mat.in_dim * 2,
            )
        }
    }

    pub(super) fn launch_swiglu(&self, batch: usize, need_f32: bool, need_q8: bool) -> Result<()> {
        let n_elems = batch * self.cfg.ffn_len;
        let mut g_p = self.shared.gate_buf.ptr();
        let mut u_p = self.shared.up_buf.ptr();
        let mut a_p = self.shared.act_buf.ptr();
        let mut q8_p = self.shared.q8_buf.ptr();
        let mut wf = u32::from(need_f32);
        let mut wq = u32::from(need_q8);
        let mut n_u = n_elems as u32;
        let mut params: [*mut c_void; 7] = [
            &mut g_p as *mut _ as *mut c_void,
            &mut u_p as *mut _ as *mut c_void,
            &mut a_p as *mut _ as *mut c_void,
            &mut q8_p as *mut _ as *mut c_void,
            &mut wf as *mut _ as *mut c_void,
            &mut wq as *mut _ as *mut c_void,
            &mut n_u as *mut _ as *mut c_void,
        ];
        let gx = (n_elems as u32).div_ceil(256).max(1);
        // SAFETY: Args match `acme_swiglu`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.swiglu,
                (gx, 1, 1),
                (256, 1, 1),
                &mut params,
                "acme_swiglu",
            )
        }
    }

    pub(super) fn launch_swiglu_f16(&self, batch: usize, act_f16: &CudaBuffer) -> Result<()> {
        let n_elems = (batch * self.cfg.ffn_len) as u32;
        let mut g_p = self.shared.gate_buf.ptr();
        let mut u_p = self.shared.up_buf.ptr();
        let mut a_p = act_f16.ptr();
        let mut n_u = n_elems;
        let mut params: [*mut c_void; 4] = [
            &mut g_p as *mut _ as *mut c_void,
            &mut u_p as *mut _ as *mut c_void,
            &mut a_p as *mut _ as *mut c_void,
            &mut n_u as *mut _ as *mut c_void,
        ];
        let n_threads = if n_elems.is_multiple_of(4) {
            n_elems >> 2
        } else {
            n_elems
        };
        let gx = n_threads.div_ceil(256).max(1);
        // SAFETY: Args match `acme_swiglu_f16`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.swiglu_f16,
                (gx, 1, 1),
                (256, 1, 1),
                &mut params,
                "acme_swiglu_f16",
            )
        }
    }

    pub(super) fn launch_lm_head(&self, batch: usize, mode: LmHeadMode) -> Result<()> {
        if mode == LmHeadMode::None {
            return Ok(());
        }
        let norm = self.shared.output_norm.as_ref().ok_or_else(|| {
            AppError::Gpu("CUDA session thiếu output_norm (cần --gpu-offload all)".into())
        })?;
        let head = self.shared.output.as_ref().ok_or_else(|| {
            AppError::Gpu("CUDA session thiếu output lm_head (cần --gpu-offload all)".into())
        })?;
        if mode == LmHeadMode::LastToken || batch == 1 {
            let x_ptr = self.shared.x_buf.ptr() + ((batch - 1) * self.cfg.d_model * 4) as u64;
            let need_f32 = matches!(head.ty, GgmlType::F16 | GgmlType::F32);
            self.launch_rmsnorm_q8_1_ptr(x_ptr, norm, &self.shared.h_buf, 1, need_f32)?;
            return self.launch_linear(head, &self.shared.h_buf, &self.shared.logits_buf, 1, false);
        }
        let need_f32 = batch >= 10 || matches!(head.ty, GgmlType::F16 | GgmlType::F32);
        self.launch_rmsnorm_q8_1(
            &self.shared.x_buf,
            norm,
            &self.shared.h_buf,
            batch,
            need_f32,
        )?;
        self.launch_linear(
            head,
            &self.shared.h_buf,
            &self.shared.logits_buf,
            batch,
            false,
        )
    }

    pub(super) fn launch_topk(&self, top_k: usize, use_mask: bool) -> Result<()> {
        let k = top_k.clamp(1, GPU_TOPK_MAX);
        let vocab = self.cfg.vocab;
        let num_wgs = (vocab.div_ceil(256 * 16)).clamp(1, GPU_ARGMAX_MAX_WGS) as u32;
        let mut l_p = self.shared.logits_buf.ptr();
        let mut m_p = self.shared.grammar_mask_buf.ptr();
        let mut pi_p = self.shared.part_idx.ptr();
        let mut pv_p = self.shared.part_val.ptr();
        let mut v_u = vocab as u32;
        let mut k_u = k as u32;
        let mut um_u = u32::from(use_mask);
        let mut p1: [*mut c_void; 7] = [
            &mut l_p as *mut _ as *mut c_void,
            &mut m_p as *mut _ as *mut c_void,
            &mut pi_p as *mut _ as *mut c_void,
            &mut pv_p as *mut _ as *mut c_void,
            &mut v_u as *mut _ as *mut c_void,
            &mut k_u as *mut _ as *mut c_void,
            &mut um_u as *mut _ as *mut c_void,
        ];
        // SAFETY: Args match `acme_argmax_topk_pass1`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.argmax_topk_pass1,
                (num_wgs, 1, 1),
                (256, 1, 1),
                &mut p1,
                "acme_argmax_topk_pass1",
            )?;
        }
        let mut oi_p = self.shared.out_idx.ptr();
        let mut ov_p = self.shared.out_val.ptr();
        let mut nw_u = num_wgs;
        let mut p2: [*mut c_void; 6] = [
            &mut pi_p as *mut _ as *mut c_void,
            &mut pv_p as *mut _ as *mut c_void,
            &mut oi_p as *mut _ as *mut c_void,
            &mut ov_p as *mut _ as *mut c_void,
            &mut nw_u as *mut _ as *mut c_void,
            &mut k_u as *mut _ as *mut c_void,
        ];
        // SAFETY: Args match `acme_argmax_topk_pass2`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.argmax_topk_pass2,
                (1, 1, 1),
                (256, 1, 1),
                &mut p2,
                "acme_argmax_topk_pass2",
            )
        }
    }

    pub(super) fn launch_batch_argmax(&self, batch: usize) -> Result<()> {
        let mut l_p = self.shared.logits_buf.ptr();
        let mut o_p = self.shared.batch_argmax_buf.ptr();
        let mut v_u = self.cfg.vocab as u32;
        let mut b_u = batch as u32;
        let mut params: [*mut c_void; 4] = [
            &mut l_p as *mut _ as *mut c_void,
            &mut o_p as *mut _ as *mut c_void,
            &mut v_u as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
        ];
        // SAFETY: Args match `acme_batch_argmax`.
        unsafe {
            launch_kernel(
                &self.shared.stream,
                self.shared.mods.batch_argmax,
                (batch as u32, 1, 1),
                (256, 1, 1),
                &mut params,
                "acme_batch_argmax",
            )
        }
    }
}
