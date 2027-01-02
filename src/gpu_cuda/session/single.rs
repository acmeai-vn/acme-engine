//! Single-slot CUDA execution: decode, CUDA Graphs, prefill, verify, and NumericBridge trace.

use std::sync::Arc;

use crate::error::Result;
use crate::gpu_backend::{
    bytes_to_f32_slice, f32_slice_to_bytes, u32_slice_to_bytes, GPU_TOPK_MAX,
};
use crate::parity::{ForwardTrace, LayerTrace};

use super::{CudaSession, LmHeadMode, MAX_VERIFY_BATCH};

impl CudaSession {
    fn run_forward_internal(
        &self,
        start_pos: usize,
        batch: usize,
        lm_head_mode: LmHeadMode,
        use_dev_meta: bool,
        tap_layers: Option<[usize; 3]>,
        mut trace_out: Option<&mut Vec<LayerTrace>>,
    ) -> Result<()> {
        for layer in 0..self.n_gpu_layers {
            self.launch_layer(
                layer,
                start_pos,
                batch,
                use_dev_meta,
                tap_layers,
                trace_out.as_deref_mut(),
            )?;
        }
        self.launch_lm_head(batch, lm_head_mode)?;
        Ok(())
    }

    fn update_graph_meta(&self, token: u32, pos: usize) -> Result<()> {
        let mut buf = [0u8; 8];
        buf[0..4].copy_from_slice(&token.to_le_bytes());
        buf[4..8].copy_from_slice(&(pos as u32).to_le_bytes());
        self.graph_meta_dev
            .upload_bytes(&self.shared.stream, 0, &buf)?;
        self.upload_paged_slot_desc(pos)
    }

    pub fn shift_kv_if_full(&mut self, current_len: usize) -> Result<usize> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.kv.shift_if_full(
            &self.shared.stream,
            &self.shared.mods,
            &self.cfg,
            self.rope_layout,
            current_len,
        )
    }

    pub fn run_forward_chunk(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        compute_lm_head: bool,
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        f32_slice_to_bytes(x_in, &mut self.host_bytes);
        self.shared
            .x_buf
            .upload_bytes(&self.shared.stream, 0, &self.host_bytes)?;
        let mode = if compute_lm_head {
            if batch <= MAX_VERIFY_BATCH {
                LmHeadMode::AllTokens
            } else {
                LmHeadMode::LastToken
            }
        } else {
            LmHeadMode::None
        };
        self.run_forward_internal(start_pos, batch, mode, false, None, None)?;
        self.kv.kv_len = self.kv.kv_len.max(start_pos + batch);
        self.shared.stream.sync()
    }

    pub fn run_forward_tokens_chunk(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        compute_lm_head: bool,
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let batch = tokens.len();
        u32_slice_to_bytes(tokens, &mut self.tok_bytes);
        self.shared
            .tokens_dev
            .upload_bytes(&self.shared.stream, 0, &self.tok_bytes)?;
        self.launch_embed(true, 0, batch, self.shared.tokens_dev.ptr())?;
        let mode = if compute_lm_head {
            if batch <= MAX_VERIFY_BATCH {
                LmHeadMode::AllTokens
            } else {
                LmHeadMode::LastToken
            }
        } else {
            LmHeadMode::None
        };
        self.run_forward_internal(start_pos, batch, mode, false, None, None)?;
        self.kv.kv_len = self.kv.kv_len.max(start_pos + batch);
        self.shared.stream.sync()
    }

    pub fn step_gpu(&mut self, embd_row: &[f32], pos: usize, out_logits: &mut [f32]) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.upload_paged_slot_desc(pos)?;
        f32_slice_to_bytes(embd_row, &mut self.host_bytes);
        self.shared
            .x_buf
            .upload_bytes(&self.shared.stream, 0, &self.host_bytes)?;
        self.run_forward_internal(pos, 1, LmHeadMode::LastToken, false, None, None)?;
        self.host_bytes.resize(self.cfg.vocab * 4, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = pos + 1;
        bytes_to_f32_slice(&self.host_bytes, out_logits)
    }

    pub fn step_token_gpu(&mut self, token: u32, pos: usize, out_logits: &mut [f32]) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.update_graph_meta(token, pos)?;
        if self.graphs_enabled {
            if self.graph_full_logits.is_none() {
                self.shared.stream.begin_capture()?;
                self.launch_embed(true, 0, 1, self.graph_meta_dev.ptr())?;
                self.run_forward_internal(0, 1, LmHeadMode::LastToken, true, None, None)?;
                let exec = self.shared.stream.end_capture_instantiate()?;
                self.graph_full_logits = Some(exec);
            }
            if let Some(ref exec) = self.graph_full_logits {
                self.shared.stream.launch_graph(exec)?;
            }
        } else {
            self.launch_embed(true, 0, 1, self.graph_meta_dev.ptr())?;
            self.run_forward_internal(0, 1, LmHeadMode::LastToken, true, None, None)?;
        }
        self.host_bytes.resize(self.cfg.vocab * 4, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = pos + 1;
        bytes_to_f32_slice(&self.host_bytes, out_logits)
    }

    fn read_topk_candidates(&mut self, k: usize, out_cands: &mut Vec<(u32, f32)>) -> Result<()> {
        self.shared.out_idx.download_bytes(
            &self.shared.stream,
            0,
            &mut self.cand_idx_bytes[..k * 4],
        )?;
        self.shared.out_val.download_bytes(
            &self.shared.stream,
            0,
            &mut self.cand_val_bytes[..k * 4],
        )?;
        self.shared.stream.sync()?;
        out_cands.clear();
        for i in 0..k {
            let idx = u32::from_le_bytes([
                self.cand_idx_bytes[i * 4],
                self.cand_idx_bytes[i * 4 + 1],
                self.cand_idx_bytes[i * 4 + 2],
                self.cand_idx_bytes[i * 4 + 3],
            ]);
            let val = f32::from_le_bytes([
                self.cand_val_bytes[i * 4],
                self.cand_val_bytes[i * 4 + 1],
                self.cand_val_bytes[i * 4 + 2],
                self.cand_val_bytes[i * 4 + 3],
            ]);
            out_cands.push((idx, val));
        }
        Ok(())
    }

    fn upload_mask(&mut self, mask: &[u64]) -> Result<()> {
        self.mask_bytes.clear();
        self.mask_bytes.reserve(mask.len() * 8);
        for &w in mask {
            self.mask_bytes.extend_from_slice(&w.to_le_bytes());
        }
        self.shared
            .grammar_mask_buf
            .upload_bytes(&self.shared.stream, 0, &self.mask_bytes)
    }

    pub fn step_gpu_topk(
        &mut self,
        embd_row: &[f32],
        pos: usize,
        top_k: usize,
        mask: Option<&[u64]>,
        out_cands: &mut Vec<(u32, f32)>,
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let k = top_k.clamp(1, GPU_TOPK_MAX);
        if let Some(m) = mask {
            self.upload_mask(m)?;
        }
        self.upload_paged_slot_desc(pos)?;
        f32_slice_to_bytes(embd_row, &mut self.host_bytes);
        self.shared
            .x_buf
            .upload_bytes(&self.shared.stream, 0, &self.host_bytes)?;
        self.run_forward_internal(pos, 1, LmHeadMode::LastToken, false, None, None)?;
        self.launch_topk(k, mask.is_some())?;
        self.kv.kv_len = pos + 1;
        self.read_topk_candidates(k, out_cands)
    }

    pub fn step_token_gpu_topk(
        &mut self,
        token: u32,
        pos: usize,
        top_k: usize,
        mask: Option<&[u64]>,
        out_cands: &mut Vec<(u32, f32)>,
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let k = top_k.clamp(1, GPU_TOPK_MAX);
        if let Some(m) = mask {
            self.upload_mask(m)?;
        }
        self.update_graph_meta(token, pos)?;
        if self.graphs_enabled && mask.is_none() {
            let need_capture = !matches!(self.graph_topk_nomask, Some((ck, _)) if ck == k);
            if need_capture {
                self.shared.stream.begin_capture()?;
                self.launch_embed(true, 0, 1, self.graph_meta_dev.ptr())?;
                self.run_forward_internal(0, 1, LmHeadMode::LastToken, true, None, None)?;
                self.launch_topk(k, false)?;
                let exec = self.shared.stream.end_capture_instantiate()?;
                self.graph_topk_nomask = Some((k, exec));
            }
            if let Some((_, ref exec)) = self.graph_topk_nomask {
                self.shared.stream.launch_graph(exec)?;
            }
        } else {
            self.launch_embed(true, 0, 1, self.graph_meta_dev.ptr())?;
            self.run_forward_internal(0, 1, LmHeadMode::LastToken, true, None, None)?;
            self.launch_topk(k, mask.is_some())?;
        }
        self.kv.kv_len = pos + 1;
        self.read_topk_candidates(k, out_cands)
    }

    pub fn prefill_and_read_logits(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        out_logits: &mut [f32],
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        f32_slice_to_bytes(x_in, &mut self.host_bytes);
        self.shared
            .x_buf
            .upload_bytes(&self.shared.stream, 0, &self.host_bytes)?;
        self.run_forward_internal(start_pos, batch, LmHeadMode::LastToken, false, None, None)?;
        self.host_bytes.resize(self.cfg.vocab * 4, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = start_pos + batch;
        bytes_to_f32_slice(&self.host_bytes, out_logits)
    }

    pub fn prefill_tokens_and_read_logits(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        out_logits: &mut [f32],
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let batch = tokens.len();
        u32_slice_to_bytes(tokens, &mut self.tok_bytes);
        self.shared
            .tokens_dev
            .upload_bytes(&self.shared.stream, 0, &self.tok_bytes)?;
        self.launch_embed(true, 0, batch, self.shared.tokens_dev.ptr())?;
        self.run_forward_internal(start_pos, batch, LmHeadMode::LastToken, false, None, None)?;
        self.host_bytes.resize(self.cfg.vocab * 4, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = start_pos + batch;
        bytes_to_f32_slice(&self.host_bytes, out_logits)
    }

    pub fn verify_tokens_batch(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        out_logits: &mut [f32],
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let batch = tokens.len();
        u32_slice_to_bytes(tokens, &mut self.tok_bytes);
        self.shared
            .tokens_dev
            .upload_bytes(&self.shared.stream, 0, &self.tok_bytes)?;
        self.launch_embed(true, 0, batch, self.shared.tokens_dev.ptr())?;
        self.run_forward_internal(start_pos, batch, LmHeadMode::AllTokens, false, None, None)?;
        let n_bytes = batch * self.cfg.vocab * 4;
        self.host_bytes.resize(n_bytes, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = start_pos + batch;
        bytes_to_f32_slice(&self.host_bytes, out_logits)
    }

    pub fn verify_embd_batch(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        out_logits: &mut [f32],
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        f32_slice_to_bytes(x_in, &mut self.host_bytes);
        self.shared
            .x_buf
            .upload_bytes(&self.shared.stream, 0, &self.host_bytes)?;
        self.run_forward_internal(start_pos, batch, LmHeadMode::AllTokens, false, None, None)?;
        let n_bytes = batch * self.cfg.vocab * 4;
        self.host_bytes.resize(n_bytes, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = start_pos + batch;
        bytes_to_f32_slice(&self.host_bytes, out_logits)
    }

    fn download_tap_features(&mut self, batch: usize, out_feats: &mut [f32]) -> Result<()> {
        let Some(ref tap_buf) = self.tap_buf else {
            return Ok(());
        };
        let d = self.cfg.d_model;
        let slot_stride_bytes = self.tap_max_batch * d * 4;
        let row_bytes = batch * d * 4;
        self.host_bytes.resize(row_bytes, 0);
        for slot in 0..3 {
            tap_buf.download_bytes(
                &self.shared.stream,
                slot * slot_stride_bytes,
                &mut self.host_bytes,
            )?;
            self.shared.stream.sync()?;
            bytes_to_f32_slice(
                &self.host_bytes,
                &mut out_feats[slot * batch * d..(slot + 1) * batch * d],
            )?;
        }
        Ok(())
    }

    pub(super) fn download_batch_argmax(
        &mut self,
        batch: usize,
        out_argmax: &mut [u32],
    ) -> Result<()> {
        self.shared.batch_argmax_buf.download_bytes(
            &self.shared.stream,
            0,
            &mut self.batch_argmax_bytes[..batch * 4],
        )?;
        self.shared.stream.sync()?;
        for (i, slot) in out_argmax.iter_mut().take(batch).enumerate() {
            *slot = u32::from_le_bytes([
                self.batch_argmax_bytes[i * 4],
                self.batch_argmax_bytes[i * 4 + 1],
                self.batch_argmax_bytes[i * 4 + 2],
                self.batch_argmax_bytes[i * 4 + 3],
            ]);
        }
        Ok(())
    }

    fn run_batch_argmax(&mut self, batch: usize, out_argmax: &mut [u32]) -> Result<()> {
        self.launch_batch_argmax(batch)?;
        self.download_batch_argmax(batch, out_argmax)
    }

    pub fn verify_tokens_batch_argmax_with_features(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        tap_layers: [usize; 3],
        out_argmax: &mut [u32],
        out_feats: Option<&mut [f32]>,
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let batch = tokens.len();
        self.ensure_tap_buf(batch)?;
        u32_slice_to_bytes(tokens, &mut self.tok_bytes);
        self.shared
            .tokens_dev
            .upload_bytes(&self.shared.stream, 0, &self.tok_bytes)?;
        self.launch_embed(true, 0, batch, self.shared.tokens_dev.ptr())?;
        self.run_forward_internal(
            start_pos,
            batch,
            LmHeadMode::AllTokens,
            false,
            Some(tap_layers),
            None,
        )?;
        self.kv.kv_len = start_pos + batch;
        self.run_batch_argmax(batch, out_argmax)?;
        if let Some(feats) = out_feats {
            self.download_tap_features(batch, feats)?;
        }
        Ok(())
    }

    pub fn verify_embd_batch_argmax_with_features(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        tap_layers: [usize; 3],
        out_argmax: &mut [u32],
        out_feats: Option<&mut [f32]>,
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.ensure_tap_buf(batch)?;
        f32_slice_to_bytes(x_in, &mut self.host_bytes);
        self.shared
            .x_buf
            .upload_bytes(&self.shared.stream, 0, &self.host_bytes)?;
        self.run_forward_internal(
            start_pos,
            batch,
            LmHeadMode::AllTokens,
            false,
            Some(tap_layers),
            None,
        )?;
        self.kv.kv_len = start_pos + batch;
        self.run_batch_argmax(batch, out_argmax)?;
        if let Some(feats) = out_feats {
            self.download_tap_features(batch, feats)?;
        }
        Ok(())
    }

    pub fn prefill_tokens_with_features(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        tap_layers: [usize; 3],
        out_logits: &mut [f32],
        out_feats: &mut [f32],
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let batch = tokens.len();
        self.ensure_tap_buf(batch)?;
        u32_slice_to_bytes(tokens, &mut self.tok_bytes);
        self.shared
            .tokens_dev
            .upload_bytes(&self.shared.stream, 0, &self.tok_bytes)?;
        self.launch_embed(true, 0, batch, self.shared.tokens_dev.ptr())?;
        self.run_forward_internal(
            start_pos,
            batch,
            LmHeadMode::LastToken,
            false,
            Some(tap_layers),
            None,
        )?;
        self.host_bytes.resize(self.cfg.vocab * 4, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = start_pos + batch;
        bytes_to_f32_slice(&self.host_bytes, out_logits)?;
        self.download_tap_features(batch, out_feats)
    }

    pub fn prefill_embd_with_features(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        tap_layers: [usize; 3],
        out_logits: &mut [f32],
        out_feats: &mut [f32],
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.ensure_tap_buf(batch)?;
        f32_slice_to_bytes(x_in, &mut self.host_bytes);
        self.shared
            .x_buf
            .upload_bytes(&self.shared.stream, 0, &self.host_bytes)?;
        self.run_forward_internal(
            start_pos,
            batch,
            LmHeadMode::LastToken,
            false,
            Some(tap_layers),
            None,
        )?;
        self.host_bytes.resize(self.cfg.vocab * 4, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = start_pos + batch;
        bytes_to_f32_slice(&self.host_bytes, out_logits)?;
        self.download_tap_features(batch, out_feats)
    }

    pub fn verify_tokens_batch_with_features(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        tap_layers: [usize; 3],
        out_logits: &mut [f32],
        out_feats: &mut [f32],
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let batch = tokens.len();
        self.ensure_tap_buf(batch)?;
        u32_slice_to_bytes(tokens, &mut self.tok_bytes);
        self.shared
            .tokens_dev
            .upload_bytes(&self.shared.stream, 0, &self.tok_bytes)?;
        self.launch_embed(true, 0, batch, self.shared.tokens_dev.ptr())?;
        self.run_forward_internal(
            start_pos,
            batch,
            LmHeadMode::AllTokens,
            false,
            Some(tap_layers),
            None,
        )?;
        let n_bytes = batch * self.cfg.vocab * 4;
        self.host_bytes.resize(n_bytes, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = start_pos + batch;
        bytes_to_f32_slice(&self.host_bytes, out_logits)?;
        self.download_tap_features(batch, out_feats)
    }

    pub fn verify_embd_batch_with_features(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        batch: usize,
        tap_layers: [usize; 3],
        out_logits: &mut [f32],
        out_feats: &mut [f32],
    ) -> Result<()> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.ensure_tap_buf(batch)?;
        f32_slice_to_bytes(x_in, &mut self.host_bytes);
        self.shared
            .x_buf
            .upload_bytes(&self.shared.stream, 0, &self.host_bytes)?;
        self.run_forward_internal(
            start_pos,
            batch,
            LmHeadMode::AllTokens,
            false,
            Some(tap_layers),
            None,
        )?;
        let n_bytes = batch * self.cfg.vocab * 4;
        self.host_bytes.resize(n_bytes, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = start_pos + batch;
        bytes_to_f32_slice(&self.host_bytes, out_logits)?;
        self.download_tap_features(batch, out_feats)
    }

    pub fn trace_step_gpu(
        &mut self,
        embd_row: &[f32],
        pos: usize,
        backend_label: &str,
    ) -> Result<ForwardTrace> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.upload_paged_slot_desc(pos)?;
        f32_slice_to_bytes(embd_row, &mut self.host_bytes);
        self.shared
            .x_buf
            .upload_bytes(&self.shared.stream, 0, &self.host_bytes)?;
        let mut layers = Vec::with_capacity(self.n_gpu_layers);
        self.run_forward_internal(
            pos,
            1,
            LmHeadMode::LastToken,
            false,
            None,
            Some(&mut layers),
        )?;
        self.host_bytes.resize(self.cfg.vocab * 4, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = pos + 1;
        let mut logits = vec![0.0f32; self.cfg.vocab];
        bytes_to_f32_slice(&self.host_bytes, &mut logits)?;
        Ok(ForwardTrace {
            embed: embd_row.to_vec(),
            layers,
            logits,
            backend_label: backend_label.to_string(),
        })
    }

    pub fn trace_step_token_gpu(
        &mut self,
        token: u32,
        pos: usize,
        backend_label: &str,
    ) -> Result<ForwardTrace> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.upload_paged_slot_desc(pos)?;
        self.launch_embed(false, token, 1, 0)?;
        let mut eb = vec![0u8; self.cfg.d_model * 4];
        self.shared
            .x_buf
            .download_bytes(&self.shared.stream, 0, &mut eb)?;
        self.shared.stream.sync()?;
        let mut embed = vec![0.0f32; self.cfg.d_model];
        bytes_to_f32_slice(&eb, &mut embed)?;
        let mut layers = Vec::with_capacity(self.n_gpu_layers);
        self.run_forward_internal(
            pos,
            1,
            LmHeadMode::LastToken,
            false,
            None,
            Some(&mut layers),
        )?;
        self.host_bytes.resize(self.cfg.vocab * 4, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = pos + 1;
        let mut logits = vec![0.0f32; self.cfg.vocab];
        bytes_to_f32_slice(&self.host_bytes, &mut logits)?;
        Ok(ForwardTrace {
            embed,
            layers,
            logits,
            backend_label: backend_label.to_string(),
        })
    }

    pub fn trace_prefill_gpu(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        backend_label: &str,
    ) -> Result<ForwardTrace> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let d = self.cfg.d_model;
        let batch = x_in.len() / d;
        f32_slice_to_bytes(x_in, &mut self.host_bytes);
        self.shared
            .x_buf
            .upload_bytes(&self.shared.stream, 0, &self.host_bytes)?;
        let mut layers = Vec::with_capacity(self.n_gpu_layers);
        self.run_forward_internal(
            start_pos,
            batch,
            LmHeadMode::LastToken,
            false,
            None,
            Some(&mut layers),
        )?;
        self.host_bytes.resize(self.cfg.vocab * 4, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = start_pos + batch;
        let mut logits = vec![0.0f32; self.cfg.vocab];
        bytes_to_f32_slice(&self.host_bytes, &mut logits)?;
        let embed = x_in[(batch - 1) * d..batch * d].to_vec();
        Ok(ForwardTrace {
            embed,
            layers,
            logits,
            backend_label: backend_label.to_string(),
        })
    }

    pub fn trace_prefill_tokens_gpu(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        backend_label: &str,
    ) -> Result<ForwardTrace> {
        let _shared_lock = Arc::clone(&self.shared);
        let _guard = _shared_lock
            .exec_mu
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let batch = tokens.len();
        let d = self.cfg.d_model;
        u32_slice_to_bytes(tokens, &mut self.tok_bytes);
        self.shared
            .tokens_dev
            .upload_bytes(&self.shared.stream, 0, &self.tok_bytes)?;
        self.launch_embed(true, 0, batch, self.shared.tokens_dev.ptr())?;
        let mut eb = vec![0u8; d * 4];
        self.shared
            .x_buf
            .download_bytes(&self.shared.stream, (batch - 1) * d * 4, &mut eb)?;
        self.shared.stream.sync()?;
        let mut embed = vec![0.0f32; d];
        bytes_to_f32_slice(&eb, &mut embed)?;
        let mut layers = Vec::with_capacity(self.n_gpu_layers);
        self.run_forward_internal(
            start_pos,
            batch,
            LmHeadMode::LastToken,
            false,
            None,
            Some(&mut layers),
        )?;
        self.host_bytes.resize(self.cfg.vocab * 4, 0);
        self.shared
            .logits_buf
            .download_bytes(&self.shared.stream, 0, &mut self.host_bytes)?;
        self.shared.stream.sync()?;
        self.kv.kv_len = start_pos + batch;
        let mut logits = vec![0.0f32; self.cfg.vocab];
        bytes_to_f32_slice(&self.host_bytes, &mut logits)?;
        Ok(ForwardTrace {
            embed,
            layers,
            logits,
            backend_label: backend_label.to_string(),
        })
    }
}
