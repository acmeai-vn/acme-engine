//! EAGLE-3 GPU draft lifecycle wrappers on CudaSession.

use std::sync::Arc;

use crate::eagle3::{Eagle3Weights, EagleGpuFeatSource, EagleGpuQuant, EagleGpuStepOut};
use crate::error::{AppError, Result};
use crate::gpu_cuda::eagle::CudaEagleDraft;

use super::CudaSession;

impl CudaSession {
    pub fn init_eagle_draft(
        &mut self,
        weights: &Eagle3Weights,
        max_ctx: usize,
        quant: EagleGpuQuant,
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.ensure_tap_buf(self.max_batch)?;
        let draft = CudaEagleDraft::from_weights(
            &self.shared.ctx,
            &self.shared.stream,
            weights,
            &self.cfg,
            max_ctx,
            self.rope_layout,
            quant,
        )?;
        self.eagle_draft = Some(draft);
        Ok(())
    }

    pub fn eagle_draft_pos(&self) -> usize {
        self.eagle_draft.as_ref().map_or(0, |d| d.kv_pos)
    }

    pub fn eagle_draft_reset(&mut self) {
        if let Some(d) = self.eagle_draft.as_mut() {
            d.reset();
        }
    }

    pub fn eagle_draft_truncate(&mut self, new_len: usize) -> Result<()> {
        if let Some(d) = self.eagle_draft.as_mut() {
            d.truncate(new_len)?;
        }
        Ok(())
    }

    pub fn eagle_draft_needs_cpu_embed(&self) -> bool {
        false
    }

    pub fn eagle_draft_step_token(
        &mut self,
        feat: EagleGpuFeatSource<'_>,
        tok: u32,
        _embd_if_untied: Option<&[f32]>,
        out: EagleGpuStepOut<'_>,
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let draft = self
            .eagle_draft
            .as_mut()
            .ok_or_else(|| AppError::Gpu("CUDA EAGLE-3 draft chưa được khởi tạo".into()))?;
        draft.step_token(
            &self.shared.stream,
            &self.shared.mods,
            &self.shared.token_embd.buf,
            self.shared.token_embd.ty,
            self.shared.token_embd.row_bytes,
            self.tap_buf.as_ref(),
            self.tap_max_batch,
            feat,
            tok,
            out,
        )
    }
}
