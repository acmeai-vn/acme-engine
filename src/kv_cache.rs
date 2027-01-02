//! KV cache cho sinh token tuần tự và prefill theo batch (`docs/B-v0-spec.md §10`, `B-v2-spec.md §6`).
//!
//! Hỗ trợ 3 định dạng lưu trữ (`F32`, `F16`, `Q8` sub-group `Q8_G` symmetric) và 2 chế độ ngữ cảnh:
//! - `Strict`: báo `ContextOverflow` khi đầy.
//! - `Shift { sink_tokens }`: giữ nguyên `S` token đầu (attention sinks), loại bỏ một đoạn
//!   token cũ và xoay lại RoPE key bằng góc delta âm `-stride` để giữ liên kết tương đối.
//!
//! Bố cục vẫn liên tục theo `(layer, pos, kv_head, head_dim)` để Flash-Attention quét tuần tự.

use crate::error::{AppError, Result};
use crate::model::ModelConfig;
use crate::ops::{apply_rope_cached_with_layout, fill_rope_tables_signed, RopeLayout};

/// Số token attention sink mặc định khi bật `--kv-mode shift`.
pub const DEFAULT_SINK_TOKENS: usize = 4;

/// Số phần tử tối đa mỗi sub-group trong `KvType::Q8` (`Q8_G`).
pub const KV_Q8_MAX_GROUP_SIZE: usize = 32;

const STACK_HEAD_CAP: usize = 512;

/// Kích thước sub-group cho `KvType::Q8` theo `head_dim` (`docs/B-v5-spec.md §5.5`).
///
/// - `D = 128 / 96` (`D % 32 == 0`) → `G = 32`
/// - `D = 80` (`D % 16 == 0`) → `G = 16`
/// - Khác (ví dụ `selftest` `D = 8`) → `G = D`
#[inline]
pub const fn kv_q8_group_size(head_dim: usize) -> usize {
    if head_dim >= 32 && head_dim.is_multiple_of(32) {
        32
    } else if head_dim >= 16 && head_dim.is_multiple_of(16) {
        16
    } else if head_dim == 0 {
        1
    } else {
        head_dim
    }
}

/// Số sub-group (số scale `f32`) trên mỗi head của `KvType::Q8`.
#[inline]
pub const fn kv_q8_groups_per_head(head_dim: usize) -> usize {
    let g = kv_q8_group_size(head_dim);
    if head_dim == 0 {
        1
    } else {
        head_dim / g
    }
}

/// Kiểu lưu trữ cho KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvType {
    #[default]
    F32,
    F16,
    Q8,
    KvBits,
}

impl KvType {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" => Some(Self::F32),
            "f16" => Some(Self::F16),
            "q8" | "q8_0" => Some(Self::Q8),
            "kvbits" => Some(Self::KvBits),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Q8 => "q8",
            Self::KvBits => "kvbits",
        }
    }
}

/// Chính sách xử lý khi KV cache đầy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvMode {
    #[default]
    Strict,
    Shift {
        sink_tokens: usize,
    },
}

impl KvMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Shift { .. } => "shift",
        }
    }
}

/// Dữ liệu K/V một chiều nhìn (zero-copy) cho 1 layer trong khoảng `0..upto`.
pub enum KvLayerView<'a> {
    F32 {
        k: &'a [f32],
        v: &'a [f32],
    },
    F16 {
        k: &'a [u8],
        v: &'a [u8],
    },
    Q8 {
        k_q: &'a [i8],
        k_s: &'a [f32],
        v_q: &'a [i8],
        v_s: &'a [f32],
    },
    KvBits {
        k_q4: &'a [u8],
        k_s_f16: &'a [u16],
        v_q4: &'a [u8],
        v_s_f16: &'a [u16],
        rank: usize,
    },
}

#[derive(Debug)]
enum KvStorage {
    F32 {
        k: Vec<f32>,
        v: Vec<f32>,
    },
    F16 {
        k: Vec<u8>,
        v: Vec<u8>,
    },
    Q8 {
        k_q: Vec<i8>,
        k_s: Vec<f32>,
        v_q: Vec<i8>,
        v_s: Vec<f32>,
    },
    KvBits {
        k_q4: Vec<u8>,
        k_s_f16: Vec<u16>,
        v_q4: Vec<u8>,
        v_s_f16: Vec<u16>,
        rank: usize,
    },
}

/// Gợi ý hệ điều hành bật Transparent Huge Pages (Linux `MADV_HUGEPAGE`) cho buffer lớn.
/// Trả `true` nếu gợi ý thành công; trên hệ điều hành chưa hỗ trợ trả `false` an toàn.
#[cfg(target_os = "linux")]
pub(crate) fn advise_large_pages(ptr: *mut u8, len: usize) -> bool {
    const PAGE_SIZE: usize = 4096;
    const MADV_HUGEPAGE: core::ffi::c_int = 14;

    extern "C" {
        fn madvise(
            addr: *mut core::ffi::c_void,
            length: usize,
            advice: core::ffi::c_int,
        ) -> core::ffi::c_int;
    }

    if ptr.is_null() || len < PAGE_SIZE {
        return false;
    }
    let start = ptr as usize;
    let end = match start.checked_add(len) {
        Some(e) => e,
        None => return false,
    };
    let aligned_start = (start + PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
    if end <= aligned_start {
        return false;
    }
    let aligned_len = (end - aligned_start) & !(PAGE_SIZE - 1);
    if aligned_len < PAGE_SIZE {
        return false;
    }
    // SAFETY: Dải `[aligned_start, aligned_start + aligned_len)` đã căn lề trang 4 KB
    // và nằm hoàn toàn bên trong vùng `[ptr, ptr + len)` đang thuộc quyền sở hữu của caller.
    unsafe {
        madvise(
            aligned_start as *mut core::ffi::c_void,
            aligned_len,
            MADV_HUGEPAGE,
        ) == 0
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn advise_large_pages(_ptr: *mut u8, _len: usize) -> bool {
    false
}

/// Lượng tử hoá một nhóm `src` sang `Q8` đối xứng (clamp `[-127, 127]`, không `unsafe`).
#[inline]
pub(crate) fn quantize_head_q8(src: &[f32], dst_q: &mut [i8]) -> f32 {
    debug_assert_eq!(src.len(), dst_q.len());
    let mut m0 = 0.0f32;
    let mut m1 = 0.0f32;
    let mut m2 = 0.0f32;
    let mut m3 = 0.0f32;
    let mut chunks = src.chunks_exact(4);
    for c in &mut chunks {
        m0 = m0.max(c[0].abs());
        m1 = m1.max(c[1].abs());
        m2 = m2.max(c[2].abs());
        m3 = m3.max(c[3].abs());
    }
    let mut amax = m0.max(m1).max(m2.max(m3));
    for &v in chunks.remainder() {
        amax = amax.max(v.abs());
    }
    let scale = amax / 127.0;
    let inv = if scale != 0.0 { 1.0 / scale } else { 0.0 };
    let mut q_chunks = dst_q.chunks_exact_mut(4);
    let mut s_chunks = src.chunks_exact(4);
    for (qc, sc) in (&mut q_chunks).zip(&mut s_chunks) {
        qc[0] = (sc[0] * inv).round().clamp(-127.0, 127.0) as i8;
        qc[1] = (sc[1] * inv).round().clamp(-127.0, 127.0) as i8;
        qc[2] = (sc[2] * inv).round().clamp(-127.0, 127.0) as i8;
        qc[3] = (sc[3] * inv).round().clamp(-127.0, 127.0) as i8;
    }
    for (q, &v) in q_chunks
        .into_remainder()
        .iter_mut()
        .zip(s_chunks.remainder())
    {
        *q = (v * inv).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

fn encode_groups_q8(src: &[f32], group_size: usize, dst_q: &mut [i8], dst_s: &mut [f32]) {
    for ((grp, q_out), s_out) in src
        .chunks_exact(group_size)
        .zip(dst_q.chunks_exact_mut(group_size))
        .zip(dst_s.iter_mut())
    {
        *s_out = quantize_head_q8(grp, q_out);
    }
}

fn decode_groups_q8(q: &[i8], scales: &[f32], group_size: usize, out: &mut [f32]) {
    for ((qg, &scale), dst_g) in q
        .chunks_exact(group_size)
        .zip(scales.iter())
        .zip(out.chunks_exact_mut(group_size))
    {
        for (dst, &qv) in dst_g.iter_mut().zip(qg.iter()) {
            *dst = scale * (qv as f32);
        }
    }
}

/// Bộ nhớ đệm key/value.
pub struct KvCache {
    storage: KvStorage,
    len: usize,
    layer_lens: Vec<usize>,
    n_layers: usize,
    n_ctx: usize,
    n_kv_heads: usize,
    kv_width: usize,
    head_dim: usize,
    q8_group_size: usize,
    q8_groups_per_head: usize,
    kv_type: KvType,
    kv_mode: KvMode,
    large_pages_applied: bool,
}

fn build_kv_cache(
    cfg: &ModelConfig,
    n_ctx: usize,
    kv_type: KvType,
    kv_mode: KvMode,
    large_pages: bool,
) -> KvCache {
    let kv_width = cfg.kv_width();
    let n_kv_heads = cfg.n_kv_heads;
    let q8_group_size = kv_q8_group_size(cfg.head_dim);
    let q8_groups_per_head = kv_q8_groups_per_head(cfg.head_dim);
    let scales_per_token = n_kv_heads * q8_groups_per_head;
    let total_elems = cfg.n_layers * n_ctx * kv_width;
    let total_scales = cfg.n_layers * n_ctx * scales_per_token;
    let mut large_pages_applied = false;

    let storage = match kv_type {
        KvType::F32 => {
            let mut k = vec![0.0f32; total_elems];
            let mut v = vec![0.0f32; total_elems];
            if large_pages {
                let ok_k =
                    advise_large_pages(k.as_mut_ptr().cast(), k.len() * std::mem::size_of::<f32>());
                let ok_v =
                    advise_large_pages(v.as_mut_ptr().cast(), v.len() * std::mem::size_of::<f32>());
                large_pages_applied = ok_k || ok_v;
            }
            KvStorage::F32 { k, v }
        }
        KvType::F16 => {
            let mut k = vec![0u8; total_elems * 2];
            let mut v = vec![0u8; total_elems * 2];
            if large_pages {
                let ok_k = advise_large_pages(k.as_mut_ptr(), k.len());
                let ok_v = advise_large_pages(v.as_mut_ptr(), v.len());
                large_pages_applied = ok_k || ok_v;
            }
            KvStorage::F16 { k, v }
        }
        KvType::Q8 => {
            let mut k_q = vec![0i8; total_elems];
            let mut v_q = vec![0i8; total_elems];
            let k_s = vec![0.0f32; total_scales];
            let v_s = vec![0.0f32; total_scales];
            if large_pages {
                let ok_k = advise_large_pages(k_q.as_mut_ptr().cast(), k_q.len());
                let ok_v = advise_large_pages(v_q.as_mut_ptr().cast(), v_q.len());
                large_pages_applied = ok_k || ok_v;
            }
            KvStorage::Q8 { k_q, k_s, v_q, v_s }
        }
        KvType::KvBits => unreachable!("KvType::KvBits phải tạo qua KvCache::with_kvbits"),
    };

    KvCache {
        storage,
        len: 0,
        layer_lens: vec![0; cfg.n_layers],
        n_layers: cfg.n_layers,
        n_ctx,
        n_kv_heads,
        kv_width,
        head_dim: cfg.head_dim,
        q8_group_size,
        q8_groups_per_head,
        kv_type,
        kv_mode,
        large_pages_applied,
    }
}

impl KvCache {
    /// Cấp phát trước toàn bộ `n_ctx` vị trí với `F32` + `Strict` (tương thích ngược v0/v1).
    pub fn new(cfg: &ModelConfig, n_ctx: usize) -> Self {
        build_kv_cache(cfg, n_ctx.max(1), KvType::F32, KvMode::Strict, false)
    }

    /// Cấp phát trước KV cache theo `KvType`, `KvMode`, và tuỳ chọn `--large-pages`.
    pub fn with_options(
        cfg: &ModelConfig,
        n_ctx: usize,
        kv_type: KvType,
        kv_mode: KvMode,
        large_pages: bool,
    ) -> Result<Self> {
        if n_ctx == 0 {
            return Err(AppError::InvalidInput("ctx phải lớn hơn 0".into()));
        }
        if let KvMode::Shift { sink_tokens } = kv_mode {
            if sink_tokens >= n_ctx {
                return Err(AppError::InvalidInput(format!(
                    "--sink-tokens ({sink_tokens}) phải nhỏ hơn --ctx-size ({n_ctx})"
                )));
            }
        }
        if kv_type == KvType::KvBits {
            return Err(AppError::InvalidInput(
                "KvType::KvBits yêu cầu nạp sidecar qua --kvbits <path.kvbits>".into(),
            ));
        }
        Ok(build_kv_cache(cfg, n_ctx, kv_type, kv_mode, large_pages))
    }

    /// Cấp phát trước `KvCache` nén `KVBits` (`int4` nhóm 32 + `f16` scale, ~2 KB/token ở `r=64` trên `Qwen3-0.6B`).
    pub fn with_kvbits(
        cfg: &ModelConfig,
        n_ctx: usize,
        rank: usize,
        kv_mode: KvMode,
        large_pages: bool,
    ) -> Result<Self> {
        if n_ctx == 0 {
            return Err(AppError::InvalidInput("ctx phải lớn hơn 0".into()));
        }
        if matches!(kv_mode, KvMode::Shift { .. }) {
            return Err(AppError::InvalidInput(
                "KVBits hiện chưa hỗ trợ --kv-mode shift (dùng --kv-mode strict)".into(),
            ));
        }
        let q_bytes = crate::kvbits::KvBitsWeights::packed_bytes_per_vec(rank);
        let n_grp = crate::kvbits::KvBitsWeights::scales_per_vec(rank);
        let total_q4 = cfg.n_layers * n_ctx * q_bytes;
        let total_s = cfg.n_layers * n_ctx * n_grp;
        let mut k_q4 = vec![0u8; total_q4];
        let mut v_q4 = vec![0u8; total_q4];
        let k_s_f16 = vec![0u16; total_s];
        let v_s_f16 = vec![0u16; total_s];
        let mut large_pages_applied = false;
        if large_pages {
            let ok_k = advise_large_pages(k_q4.as_mut_ptr(), k_q4.len());
            let ok_v = advise_large_pages(v_q4.as_mut_ptr(), v_q4.len());
            large_pages_applied = ok_k || ok_v;
        }
        Ok(Self {
            storage: KvStorage::KvBits {
                k_q4,
                k_s_f16,
                v_q4,
                v_s_f16,
                rank,
            },
            len: 0,
            layer_lens: vec![0; cfg.n_layers],
            n_layers: cfg.n_layers,
            n_ctx,
            n_kv_heads: cfg.n_kv_heads,
            kv_width: cfg.kv_width(),
            head_dim: cfg.head_dim,
            q8_group_size: kv_q8_group_size(cfg.head_dim),
            q8_groups_per_head: kv_q8_groups_per_head(cfg.head_dim),
            kv_type: KvType::KvBits,
            kv_mode,
            large_pages_applied,
        })
    }

    /// Chiều tiềm ẩn `rank` nếu cache đang ở chế độ `KvType::KvBits`.
    pub fn kvbits_rank(&self) -> Option<usize> {
        match &self.storage {
            KvStorage::KvBits { rank, .. } => Some(*rank),
            _ => None,
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.n_ctx
    }

    pub fn kv_width(&self) -> usize {
        self.kv_width
    }

    pub fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn q8_group_size(&self) -> usize {
        self.q8_group_size
    }

    pub fn q8_groups_per_head(&self) -> usize {
        self.q8_groups_per_head
    }

    pub fn kv_type(&self) -> KvType {
        self.kv_type
    }

    pub fn kv_mode(&self) -> KvMode {
        self.kv_mode
    }

    pub fn large_pages_applied(&self) -> bool {
        self.large_pages_applied
    }

    /// Ghi 1 token đã mã hoá `KVBits` vào `layer` tại `pos`.
    pub fn append_kvbits_token(
        &mut self,
        layer: usize,
        pos: usize,
        k_q4: &[u8],
        k_s: &[u16],
        v_q4: &[u8],
        v_s: &[u16],
    ) -> Result<()> {
        if layer >= self.n_layers {
            return Err(AppError::InvalidInput(format!(
                "kv: layer {layer} vượt quá {}",
                self.n_layers
            )));
        }
        if pos >= self.n_ctx {
            return Err(AppError::ContextOverflow {
                pos,
                ctx: self.n_ctx,
            });
        }
        let expected = self.layer_lens[layer];
        if pos != expected {
            return Err(AppError::KvPosMismatch { expected, got: pos });
        }
        match &mut self.storage {
            KvStorage::KvBits {
                k_q4: kq_buf,
                k_s_f16: ks_buf,
                v_q4: vq_buf,
                v_s_f16: vs_buf,
                rank,
            } => {
                let qb = *rank / 2;
                let sg = *rank / crate::kvbits::KVBITS_GROUP;
                let q_off = (layer * self.n_ctx + pos) * qb;
                let s_off = (layer * self.n_ctx + pos) * sg;
                kq_buf[q_off..q_off + qb].copy_from_slice(k_q4);
                ks_buf[s_off..s_off + sg].copy_from_slice(k_s);
                vq_buf[q_off..q_off + qb].copy_from_slice(v_q4);
                vs_buf[s_off..s_off + sg].copy_from_slice(v_s);
                self.layer_lens[layer] = pos + 1;
                self.len = self.len.max(pos + 1);
                Ok(())
            }
            _ => Err(AppError::Unsupported(
                "append_kvbits_token chỉ dùng cho KvType::KvBits".into(),
            )),
        }
    }

    /// Trả về slice dữ liệu nén `KVBits` của `layer` trong khoảng `0..upto`.
    #[allow(clippy::type_complexity)]
    pub fn kvbits_layer_slices(
        &self,
        layer: usize,
        upto: usize,
    ) -> Result<(&[u8], &[u16], &[u8], &[u16], usize)> {
        if layer >= self.n_layers || upto > self.n_ctx {
            return Err(AppError::ContextOverflow {
                pos: upto,
                ctx: self.n_ctx,
            });
        }
        match &self.storage {
            KvStorage::KvBits {
                k_q4,
                k_s_f16,
                v_q4,
                v_s_f16,
                rank,
            } => {
                let qb = *rank / 2;
                let sg = *rank / crate::kvbits::KVBITS_GROUP;
                let q0 = layer * self.n_ctx * qb;
                let q1 = q0 + upto * qb;
                let s0 = layer * self.n_ctx * sg;
                let s1 = s0 + upto * sg;
                Ok((
                    &k_q4[q0..q1],
                    &k_s_f16[s0..s1],
                    &v_q4[q0..q1],
                    &v_s_f16[s0..s1],
                    *rank,
                ))
            }
            _ => Err(AppError::Unsupported(
                "kvbits_layer_slices chỉ dùng cho KvType::KvBits".into(),
            )),
        }
    }

    /// Số byte đã cấp phát thực tế (bao gồm cả scale nếu là `Q8` hoặc `KvBits`).
    pub fn bytes(&self) -> usize {
        match &self.storage {
            KvStorage::F32 { k, v } => (k.len() + v.len()) * std::mem::size_of::<f32>(),
            KvStorage::F16 { k, v } => k.len() + v.len(),
            KvStorage::Q8 { k_q, k_s, v_q, v_s } => {
                k_q.len() + v_q.len() + (k_s.len() + v_s.len()) * std::mem::size_of::<f32>()
            }
            KvStorage::KvBits {
                k_q4,
                k_s_f16,
                v_q4,
                v_s_f16,
                ..
            } => {
                k_q4.len()
                    + v_q4.len()
                    + (k_s_f16.len() + v_s_f16.len()) * std::mem::size_of::<u16>()
            }
        }
    }

    pub fn reset(&mut self) {
        self.len = 0;
        self.layer_lens.fill(0);
    }

    /// Cắt lùi độ dài KV cache về `new_len` trong O(n_layers), 0 copy, 0 cấp phát (Speculative / Prefix Cache).
    pub fn truncate(&mut self, new_len: usize) -> Result<()> {
        if new_len > self.len {
            return Err(AppError::KvPosMismatch {
                expected: self.len,
                got: new_len,
            });
        }
        self.len = new_len;
        self.layer_lens.fill(new_len);
        Ok(())
    }

    /// Số token tối đa có thể bỏ mỗi lần shift (`((n_ctx - sink_tokens) / 4).max(1)`).
    pub fn shift_stride(&self) -> usize {
        match self.kv_mode {
            KvMode::Strict => 0,
            KvMode::Shift { sink_tokens } => ((self.n_ctx - sink_tokens) / 4).max(1),
        }
    }

    /// Kiểm tra và dọn chỗ khi KV cache đầy trong `KvMode::Shift`.
    ///
    /// Giữ nguyên `[0..sink_tokens)`, xoá `[sink_tokens..sink_tokens+stride)`, dịch phần còn lại
    /// sang trái `stride` vị trí và xoay RoPE toàn bộ key đã dịch bằng delta `-stride`.
    /// Trả về `stride` (hoặc `0` nếu chưa đầy).
    pub fn shift_if_full(
        &mut self,
        rope_dim: usize,
        rope_theta: f32,
        rope_layout: RopeLayout,
    ) -> Result<usize> {
        let sink_tokens = match self.kv_mode {
            KvMode::Strict => return Ok(0),
            KvMode::Shift { sink_tokens } => sink_tokens,
        };
        if self.len < self.n_ctx {
            return Ok(0);
        }

        let stride = ((self.n_ctx - sink_tokens) / 4).max(1);
        let src_start = sink_tokens + stride;
        let new_len = self.n_ctx - stride;
        let moved_tokens = self.n_ctx - src_start;

        let half_rope = rope_dim / 2;
        let mut cos_stack = [0.0f32; STACK_HEAD_CAP / 2];
        let mut sin_stack = [0.0f32; STACK_HEAD_CAP / 2];
        let mut head_stack = [0.0f32; STACK_HEAD_CAP];

        let mut cos_heap = Vec::new();
        let mut sin_heap = Vec::new();
        let mut head_heap = Vec::new();

        let (cos_d, sin_d): (&mut [f32], &mut [f32]) = if half_rope <= cos_stack.len() {
            (&mut cos_stack[..half_rope], &mut sin_stack[..half_rope])
        } else {
            cos_heap.resize(half_rope, 0.0);
            sin_heap.resize(half_rope, 0.0);
            (&mut cos_heap, &mut sin_heap)
        };
        fill_rope_tables_signed(-(stride as isize), rope_dim, rope_theta, cos_d, sin_d);

        let head_tmp: &mut [f32] = if self.head_dim <= head_stack.len() {
            &mut head_stack[..self.head_dim]
        } else {
            head_heap.resize(self.head_dim, 0.0);
            &mut head_heap
        };

        let n_layers = self.n_layers;
        let n_ctx = self.n_ctx;
        let kvw = self.kv_width;
        let hd = self.head_dim;
        let n_kvh = self.n_kv_heads;

        for layer in 0..n_layers {
            match &mut self.storage {
                KvStorage::F32 { k, v } => {
                    let base = layer * n_ctx * kvw;
                    if moved_tokens > 0 {
                        k.copy_within(
                            base + src_start * kvw..base + n_ctx * kvw,
                            base + sink_tokens * kvw,
                        );
                        v.copy_within(
                            base + src_start * kvw..base + n_ctx * kvw,
                            base + sink_tokens * kvw,
                        );
                        for t in sink_tokens..new_len {
                            let row = &mut k[base + t * kvw..base + (t + 1) * kvw];
                            apply_rope_cached_with_layout(row, hd, cos_d, sin_d, rope_layout);
                        }
                    }
                }
                KvStorage::F16 { k, v } => {
                    let base = layer * n_ctx * kvw * 2;
                    if moved_tokens > 0 {
                        k.copy_within(
                            base + src_start * kvw * 2..base + n_ctx * kvw * 2,
                            base + sink_tokens * kvw * 2,
                        );
                        v.copy_within(
                            base + src_start * kvw * 2..base + n_ctx * kvw * 2,
                            base + sink_tokens * kvw * 2,
                        );
                        for t in sink_tokens..new_len {
                            let tok_base = base + t * kvw * 2;
                            for h in 0..n_kvh {
                                let off = tok_base + h * hd * 2;
                                for (dst, chunk) in head_tmp
                                    .iter_mut()
                                    .zip(k[off..off + hd * 2].chunks_exact(2))
                                {
                                    *dst = half::f16::from_bits(u16::from_le_bytes([
                                        chunk[0], chunk[1],
                                    ]))
                                    .to_f32();
                                }
                                apply_rope_cached_with_layout(
                                    head_tmp,
                                    hd,
                                    cos_d,
                                    sin_d,
                                    rope_layout,
                                );
                                for (chunk, &val) in k[off..off + hd * 2]
                                    .chunks_exact_mut(2)
                                    .zip(head_tmp.iter())
                                {
                                    chunk.copy_from_slice(
                                        &half::f16::from_f32(val).to_bits().to_le_bytes(),
                                    );
                                }
                            }
                        }
                    }
                }
                KvStorage::Q8 { k_q, k_s, v_q, v_s } => {
                    let gs = self.q8_group_size;
                    let n_grp = self.q8_groups_per_head;
                    let scales_per_tok = n_kvh * n_grp;
                    let q_base = layer * n_ctx * kvw;
                    let s_base = layer * n_ctx * scales_per_tok;
                    if moved_tokens > 0 {
                        k_q.copy_within(
                            q_base + src_start * kvw..q_base + n_ctx * kvw,
                            q_base + sink_tokens * kvw,
                        );
                        k_s.copy_within(
                            s_base + src_start * scales_per_tok..s_base + n_ctx * scales_per_tok,
                            s_base + sink_tokens * scales_per_tok,
                        );
                        v_q.copy_within(
                            q_base + src_start * kvw..q_base + n_ctx * kvw,
                            q_base + sink_tokens * kvw,
                        );
                        v_s.copy_within(
                            s_base + src_start * scales_per_tok..s_base + n_ctx * scales_per_tok,
                            s_base + sink_tokens * scales_per_tok,
                        );
                        for t in sink_tokens..new_len {
                            let q_tok = q_base + t * kvw;
                            let s_tok = s_base + t * scales_per_tok;
                            for h in 0..n_kvh {
                                let off = q_tok + h * hd;
                                let s_off = s_tok + h * n_grp;
                                decode_groups_q8(
                                    &k_q[off..off + hd],
                                    &k_s[s_off..s_off + n_grp],
                                    gs,
                                    head_tmp,
                                );
                                apply_rope_cached_with_layout(
                                    head_tmp,
                                    hd,
                                    cos_d,
                                    sin_d,
                                    rope_layout,
                                );
                                encode_groups_q8(
                                    head_tmp,
                                    gs,
                                    &mut k_q[off..off + hd],
                                    &mut k_s[s_off..s_off + n_grp],
                                );
                            }
                        }
                    }
                }
                KvStorage::KvBits { .. } => {
                    return Err(AppError::InvalidInput(
                        "KVBits hiện chưa hỗ trợ --kv-mode shift".into(),
                    ));
                }
            }
            self.layer_lens[layer] = new_len;
        }
        self.len = new_len;
        Ok(stride)
    }

    /// Ghi k/v của một layer tại vị trí `pos`.
    pub fn append(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32]) -> Result<()> {
        if k.len() != self.kv_width {
            return Err(AppError::ShapeMismatch {
                tensor: format!("kv.layer.{layer}.k"),
                expected: vec![self.kv_width],
                got: vec![k.len()],
            });
        }
        if v.len() != self.kv_width {
            return Err(AppError::ShapeMismatch {
                tensor: format!("kv.layer.{layer}.v"),
                expected: vec![self.kv_width],
                got: vec![v.len()],
            });
        }
        self.append_batch(layer, pos, 1, k, v)
    }

    /// Ghi liên tiếp `n_tokens` vector k/v (shape `[n_tokens, kv_width]`) cho `layer` từ `start_pos`.
    pub fn append_batch(
        &mut self,
        layer: usize,
        start_pos: usize,
        n_tokens: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<()> {
        if layer >= self.n_layers {
            return Err(AppError::InvalidInput(format!(
                "kv: layer {layer} vượt quá {}",
                self.n_layers
            )));
        }
        if n_tokens == 0 {
            return Ok(());
        }
        let end_pos = start_pos
            .checked_add(n_tokens)
            .ok_or(AppError::ContextOverflow {
                pos: start_pos,
                ctx: self.n_ctx,
            })?;
        if end_pos > self.n_ctx {
            return Err(AppError::ContextOverflow {
                pos: end_pos - 1,
                ctx: self.n_ctx,
            });
        }
        let expected = self.layer_lens[layer];
        if start_pos != expected {
            return Err(AppError::KvPosMismatch {
                expected,
                got: start_pos,
            });
        }
        let need_elems = n_tokens * self.kv_width;
        if k.len() != need_elems {
            return Err(AppError::ShapeMismatch {
                tensor: format!("kv.layer.{layer}.k"),
                expected: vec![need_elems],
                got: vec![k.len()],
            });
        }
        if v.len() != need_elems {
            return Err(AppError::ShapeMismatch {
                tensor: format!("kv.layer.{layer}.v"),
                expected: vec![need_elems],
                got: vec![v.len()],
            });
        }

        let elem_base = (layer * self.n_ctx + start_pos) * self.kv_width;
        let scales_per_tok = self.n_kv_heads * self.q8_groups_per_head;
        let gs = self.q8_group_size;

        match &mut self.storage {
            KvStorage::F32 { k: k_buf, v: v_buf } => {
                k_buf[elem_base..elem_base + need_elems].copy_from_slice(k);
                v_buf[elem_base..elem_base + need_elems].copy_from_slice(v);
            }
            KvStorage::F16 { k: k_buf, v: v_buf } => {
                let b0 = elem_base * 2;
                let b1 = (elem_base + need_elems) * 2;
                for (chunk, &val) in k_buf[b0..b1].chunks_exact_mut(2).zip(k) {
                    chunk.copy_from_slice(&half::f16::from_f32(val).to_bits().to_le_bytes());
                }
                for (chunk, &val) in v_buf[b0..b1].chunks_exact_mut(2).zip(v) {
                    chunk.copy_from_slice(&half::f16::from_f32(val).to_bits().to_le_bytes());
                }
            }
            KvStorage::Q8 { k_q, k_s, v_q, v_s } => {
                let scale_base = (layer * self.n_ctx + start_pos) * scales_per_tok;
                let need_scales = n_tokens * scales_per_tok;
                encode_groups_q8(
                    k,
                    gs,
                    &mut k_q[elem_base..elem_base + need_elems],
                    &mut k_s[scale_base..scale_base + need_scales],
                );
                encode_groups_q8(
                    v,
                    gs,
                    &mut v_q[elem_base..elem_base + need_elems],
                    &mut v_s[scale_base..scale_base + need_scales],
                );
            }
            KvStorage::KvBits { .. } => {
                return Err(AppError::Unsupported(
                    "KvType::KvBits dùng append_kvbits_token thay vì append_batch".into(),
                ));
            }
        }

        self.layer_lens[layer] = end_pos;
        self.len = self.len.max(end_pos);
        Ok(())
    }

    /// Ghi trực tiếp 1 vector k/v tại vị trí vật lý `phys_pos` mà không sửa `layer_lens` (dành cho PagedAttention).
    pub(crate) fn write_kv_raw(
        &mut self,
        layer: usize,
        phys_pos: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<()> {
        if layer >= self.n_layers {
            return Err(AppError::InvalidInput(format!(
                "kv: layer {layer} vượt quá {}",
                self.n_layers
            )));
        }
        if phys_pos >= self.n_ctx {
            return Err(AppError::ContextOverflow {
                pos: phys_pos,
                ctx: self.n_ctx,
            });
        }
        if k.len() != self.kv_width || v.len() != self.kv_width {
            return Err(AppError::ShapeMismatch {
                tensor: format!("kv.layer.{layer}.paged"),
                expected: vec![self.kv_width],
                got: vec![k.len()],
            });
        }
        let elem_base = (layer * self.n_ctx + phys_pos) * self.kv_width;
        let scales_per_tok = self.n_kv_heads * self.q8_groups_per_head;
        let gs = self.q8_group_size;
        match &mut self.storage {
            KvStorage::F32 { k: k_buf, v: v_buf } => {
                k_buf[elem_base..elem_base + self.kv_width].copy_from_slice(k);
                v_buf[elem_base..elem_base + self.kv_width].copy_from_slice(v);
            }
            KvStorage::F16 { k: k_buf, v: v_buf } => {
                let b0 = elem_base * 2;
                let b1 = (elem_base + self.kv_width) * 2;
                for (chunk, &val) in k_buf[b0..b1].chunks_exact_mut(2).zip(k) {
                    chunk.copy_from_slice(&half::f16::from_f32(val).to_bits().to_le_bytes());
                }
                for (chunk, &val) in v_buf[b0..b1].chunks_exact_mut(2).zip(v) {
                    chunk.copy_from_slice(&half::f16::from_f32(val).to_bits().to_le_bytes());
                }
            }
            KvStorage::Q8 { k_q, k_s, v_q, v_s } => {
                let scale_base = (layer * self.n_ctx + phys_pos) * scales_per_tok;
                encode_groups_q8(
                    k,
                    gs,
                    &mut k_q[elem_base..elem_base + self.kv_width],
                    &mut k_s[scale_base..scale_base + scales_per_tok],
                );
                encode_groups_q8(
                    v,
                    gs,
                    &mut v_q[elem_base..elem_base + self.kv_width],
                    &mut v_s[scale_base..scale_base + scales_per_tok],
                );
            }
            KvStorage::KvBits { .. } => {
                return Err(AppError::Unsupported(
                    "KvType::KvBits chưa hỗ trợ paged KV pool".into(),
                ));
            }
        }
        Ok(())
    }

    /// View zero-copy toàn bộ pool `0..self.n_ctx` cho `layer` (dành cho PagedAttention).
    pub(crate) fn full_layer_view(&self, layer: usize) -> Result<KvLayerView<'_>> {
        self.layer_view(layer, self.n_ctx)
    }

    /// Trả về view zero-copy tới dữ liệu K/V của `layer` trong khoảng `0..upto`.
    pub fn layer_view(&self, layer: usize, upto: usize) -> Result<KvLayerView<'_>> {
        let (start, end) = self.layer_span(layer, upto)?;
        let scales_per_tok = self.n_kv_heads * self.q8_groups_per_head;
        let s_start = layer * self.n_ctx * scales_per_tok;
        let s_end = s_start + upto * scales_per_tok;
        Ok(match &self.storage {
            KvStorage::F32 { k, v } => KvLayerView::F32 {
                k: &k[start..end],
                v: &v[start..end],
            },
            KvStorage::F16 { k, v } => KvLayerView::F16 {
                k: &k[start * 2..end * 2],
                v: &v[start * 2..end * 2],
            },
            KvStorage::Q8 { k_q, k_s, v_q, v_s } => KvLayerView::Q8 {
                k_q: &k_q[start..end],
                k_s: &k_s[s_start..s_end],
                v_q: &v_q[start..end],
                v_s: &v_s[s_start..s_end],
            },
            KvStorage::KvBits {
                k_q4,
                k_s_f16,
                v_q4,
                v_s_f16,
                rank,
            } => {
                let qb = *rank / 2;
                let sg = *rank / crate::kvbits::KVBITS_GROUP;
                let q0 = layer * self.n_ctx * qb;
                let q1 = q0 + upto * qb;
                let s0 = layer * self.n_ctx * sg;
                let s1 = s0 + upto * sg;
                KvLayerView::KvBits {
                    k_q4: &k_q4[q0..q1],
                    k_s_f16: &k_s_f16[s0..s1],
                    v_q4: &v_q4[q0..q1],
                    v_s_f16: &v_s_f16[s0..s1],
                    rank: *rank,
                }
            }
        })
    }

    /// Vùng key `f32` của một layer (`KvType::F32`).
    pub fn layer_k(&self, layer: usize, upto: usize) -> Result<&[f32]> {
        let (start, end) = self.layer_span(layer, upto)?;
        match &self.storage {
            KvStorage::F32 { k, .. } => Ok(&k[start..end]),
            _ => Err(AppError::Unsupported(format!(
                "layer_k chỉ hỗ trợ KV F32 (đang dùng {})",
                self.kv_type.name()
            ))),
        }
    }

    /// Vùng value `f32` của một layer (`KvType::F32`).
    pub fn layer_v(&self, layer: usize, upto: usize) -> Result<&[f32]> {
        let (start, end) = self.layer_span(layer, upto)?;
        match &self.storage {
            KvStorage::F32 { v, .. } => Ok(&v[start..end]),
            _ => Err(AppError::Unsupported(format!(
                "layer_v chỉ hỗ trợ KV F32 (đang dùng {})",
                self.kv_type.name()
            ))),
        }
    }

    fn layer_span(&self, layer: usize, upto: usize) -> Result<(usize, usize)> {
        if layer >= self.n_layers {
            return Err(AppError::InvalidInput(format!(
                "kv: layer {layer} vượt quá {}",
                self.n_layers
            )));
        }
        if upto > self.n_ctx {
            return Err(AppError::ContextOverflow {
                pos: upto,
                ctx: self.n_ctx,
            });
        }
        let start = layer * self.n_ctx * self.kv_width;
        let end = start + upto * self.kv_width;
        Ok((start, end))
    }

    /// Xuất dải `range = start_pos..end_pos` của một layer sang byte LE thô để đồng bộ GPU.
    #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
    fn gpu_copy_offsets(
        &self,
        layer: usize,
        range: &std::ops::Range<usize>,
    ) -> Result<(usize, usize, usize, usize, usize, usize)> {
        if layer >= self.n_layers || range.end > self.n_ctx {
            return Err(AppError::ContextOverflow {
                pos: range.end,
                ctx: self.n_ctx,
            });
        }
        let count = range.len();
        let start_pos = range.start;
        let elem_off = (layer * self.n_ctx + start_pos) * self.kv_width;
        let n_elems = count * self.kv_width;
        let scales_per_tok = self.n_kv_heads * self.q8_groups_per_head;
        let s_off = (layer * self.n_ctx + start_pos) * scales_per_tok;
        let n_scales = count * scales_per_tok;
        Ok((start_pos, count, elem_off, n_elems, s_off, n_scales))
    }

    /// Trích xuất dải `range = start_pos..end_pos` của một layer thành byte LE thô để upload lên GPU.
    #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
    pub(crate) fn copy_range_to_gpu_bytes(
        &self,
        layer: usize,
        range: std::ops::Range<usize>,
        k_out: &mut Vec<u8>,
        v_out: &mut Vec<u8>,
        ks_out: &mut Vec<f32>,
        vs_out: &mut Vec<f32>,
    ) -> Result<()> {
        let (_start_pos, _count, elem_off, n_elems, s_off, n_scales) =
            self.gpu_copy_offsets(layer, &range)?;

        match &self.storage {
            KvStorage::F32 { k, v } => {
                for &val in &k[elem_off..elem_off + n_elems] {
                    k_out.extend_from_slice(&val.to_le_bytes());
                }
                for &val in &v[elem_off..elem_off + n_elems] {
                    v_out.extend_from_slice(&val.to_le_bytes());
                }
            }
            KvStorage::F16 { k, v } => {
                k_out.extend_from_slice(&k[elem_off * 2..(elem_off + n_elems) * 2]);
                v_out.extend_from_slice(&v[elem_off * 2..(elem_off + n_elems) * 2]);
            }
            KvStorage::Q8 { k_q, k_s, v_q, v_s } => {
                for &q in &k_q[elem_off..elem_off + n_elems] {
                    k_out.push(q as u8);
                }
                for &q in &v_q[elem_off..elem_off + n_elems] {
                    v_out.push(q as u8);
                }
                ks_out.extend_from_slice(&k_s[s_off..s_off + n_scales]);
                vs_out.extend_from_slice(&v_s[s_off..s_off + n_scales]);
            }
            KvStorage::KvBits {
                k_q4,
                k_s_f16,
                v_q4,
                v_s_f16,
                rank,
            } => {
                let qb = *rank / 2;
                let sg = *rank / crate::kvbits::KVBITS_GROUP;
                let q0 = (layer * self.n_ctx + range.start) * qb;
                let qn = range.len() * qb;
                let s0 = (layer * self.n_ctx + range.start) * sg;
                let sn = range.len() * sg;
                k_out.extend_from_slice(&k_q4[q0..q0 + qn]);
                v_out.extend_from_slice(&v_q4[q0..q0 + qn]);
                for &bits in &k_s_f16[s0..s0 + sn] {
                    ks_out.push(f32::from_bits(bits as u32));
                }
                for &bits in &v_s_f16[s0..s0 + sn] {
                    vs_out.push(f32::from_bits(bits as u32));
                }
            }
        }
        Ok(())
    }

    /// Nạp dải `range = start_pos..end_pos` của một layer từ byte LE thô do GPU tải xuống.
    #[cfg(any(feature = "gpu-wgpu", feature = "gpu-vulkan", feature = "gpu-cuda"))]
    pub(crate) fn copy_range_from_gpu_bytes(
        &mut self,
        layer: usize,
        range: std::ops::Range<usize>,
        k_in: &[u8],
        v_in: &[u8],
        ks_in: &[f32],
        vs_in: &[f32],
    ) -> Result<()> {
        let (start_pos, count, elem_off, n_elems, s_off, n_scales) =
            self.gpu_copy_offsets(layer, &range)?;
        let expected_bytes = match &self.storage {
            KvStorage::F32 { .. } => n_elems * std::mem::size_of::<f32>(),
            KvStorage::F16 { .. } => n_elems * std::mem::size_of::<u16>(),
            KvStorage::Q8 { .. } => n_elems,
            KvStorage::KvBits { rank, .. } => count * (*rank / 2),
        };
        for (name, got) in [("kv_sync.k_in", k_in.len()), ("kv_sync.v_in", v_in.len())] {
            if got != expected_bytes {
                return Err(AppError::ShapeMismatch {
                    tensor: name.into(),
                    expected: vec![expected_bytes],
                    got: vec![got],
                });
            }
        }

        match &mut self.storage {
            KvStorage::F32 { k, v } => {
                for (dst, ch) in k[elem_off..elem_off + n_elems]
                    .iter_mut()
                    .zip(k_in.chunks_exact(4))
                {
                    *dst = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                }
                for (dst, ch) in v[elem_off..elem_off + n_elems]
                    .iter_mut()
                    .zip(v_in.chunks_exact(4))
                {
                    *dst = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                }
            }
            KvStorage::F16 { k, v } => {
                k[elem_off * 2..(elem_off + n_elems) * 2].copy_from_slice(k_in);
                v[elem_off * 2..(elem_off + n_elems) * 2].copy_from_slice(v_in);
            }
            KvStorage::Q8 { k_q, k_s, v_q, v_s } => {
                for (name, got) in [
                    ("kv_sync.ks_in", ks_in.len()),
                    ("kv_sync.vs_in", vs_in.len()),
                ] {
                    if got != n_scales {
                        return Err(AppError::ShapeMismatch {
                            tensor: name.into(),
                            expected: vec![n_scales],
                            got: vec![got],
                        });
                    }
                }
                for (dst, &b) in k_q[elem_off..elem_off + n_elems].iter_mut().zip(k_in) {
                    *dst = b as i8;
                }
                for (dst, &b) in v_q[elem_off..elem_off + n_elems].iter_mut().zip(v_in) {
                    *dst = b as i8;
                }
                k_s[s_off..s_off + n_scales].copy_from_slice(ks_in);
                v_s[s_off..s_off + n_scales].copy_from_slice(vs_in);
            }
            KvStorage::KvBits {
                k_q4,
                k_s_f16,
                v_q4,
                v_s_f16,
                rank,
            } => {
                let qb = *rank / 2;
                let sg = *rank / crate::kvbits::KVBITS_GROUP;
                let q0 = (layer * self.n_ctx + start_pos) * qb;
                let qn = count * qb;
                let s0 = (layer * self.n_ctx + start_pos) * sg;
                let sn = count * sg;
                k_q4[q0..q0 + qn].copy_from_slice(k_in);
                v_q4[q0..q0 + qn].copy_from_slice(v_in);
                for (dst, &f) in k_s_f16[s0..s0 + sn].iter_mut().zip(ks_in.iter().take(sn)) {
                    *dst = (f.to_bits() & 0xFFFF) as u16;
                }
                for (dst, &f) in v_s_f16[s0..s0 + sn].iter_mut().zip(vs_in.iter().take(sn)) {
                    *dst = (f.to_bits() & 0xFFFF) as u16;
                }
            }
        }
        let end_pos = start_pos + count;
        self.layer_lens[layer] = end_pos;
        self.len = end_pos;
        Ok(())
    }
}

impl std::fmt::Debug for KvCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KvCache")
            .field("len", &self.len)
            .field("n_ctx", &self.n_ctx)
            .field("n_layers", &self.n_layers)
            .field("kv_width", &self.kv_width)
            .field("kv_type", &self.kv_type)
            .field("kv_mode", &self.kv_mode)
            .field("bytes", &self.bytes())
            .finish()
    }
}

/// Shared thread-safe CPU physical KV pool for PagedAttention (`[n_layers, num_blocks, 16, kv_width]`).
#[derive(Clone)]
pub struct CpuPagedKvPool {
    inner: std::sync::Arc<std::sync::RwLock<KvCache>>,
    num_blocks: usize,
    capacity_tokens: usize,
    kv_type: KvType,
    bytes: usize,
}

impl std::fmt::Debug for CpuPagedKvPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuPagedKvPool")
            .field("num_blocks", &self.num_blocks)
            .field("capacity_tokens", &self.capacity_tokens)
            .field("kv_type", &self.kv_type)
            .field("bytes", &self.bytes)
            .finish()
    }
}

impl CpuPagedKvPool {
    pub fn new(
        cfg: &ModelConfig,
        num_blocks: usize,
        kv_type: KvType,
        large_pages: bool,
    ) -> Result<Self> {
        if num_blocks == 0 {
            return Err(AppError::InvalidInput(
                "CpuPagedKvPool yêu cầu num_blocks > 0".into(),
            ));
        }
        if kv_type == KvType::KvBits {
            return Err(AppError::Unsupported(
                "KvType::KvBits chưa hỗ trợ PagedAttention pool".into(),
            ));
        }
        let capacity_tokens = num_blocks
            .checked_mul(crate::kv_paged::KV_BLOCK_SIZE)
            .ok_or_else(|| AppError::InvalidInput("CpuPagedKvPool capacity tràn số".into()))?;
        let cache =
            KvCache::with_options(cfg, capacity_tokens, kv_type, KvMode::Strict, large_pages)?;
        let bytes = cache.bytes();
        Ok(Self {
            inner: std::sync::Arc::new(std::sync::RwLock::new(cache)),
            num_blocks,
            capacity_tokens,
            kv_type,
            bytes,
        })
    }

    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    pub fn capacity_tokens(&self) -> usize {
        self.capacity_tokens
    }

    pub fn kv_type(&self) -> KvType {
        self.kv_type
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn append_at_physical(
        &self,
        layer: usize,
        phys_pos: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<()> {
        let mut guard = self.inner.write().unwrap_or_else(|e| e.into_inner());
        guard.write_kv_raw(layer, phys_pos, k, v)
    }

    pub fn read_guard(&self) -> std::sync::RwLockReadGuard<'_, KvCache> {
        self.inner.read().unwrap_or_else(|e| e.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{Metadata, Value};
    use crate::ops::rope_inplace_with_layout;

    fn cfg_with_head_dim(hd: usize) -> ModelConfig {
        let mut m = Metadata::default();
        m.insert("general.architecture".into(), Value::String("t".into()));
        m.insert("t.block_count".into(), Value::U32(2));
        m.insert("t.embedding_length".into(), Value::U32((hd * 4) as u32));
        m.insert("t.feed_forward_length".into(), Value::U32(16));
        m.insert("t.attention.head_count".into(), Value::U32(4));
        m.insert("t.attention.head_count_kv".into(), Value::U32(2));
        m.insert("t.attention.key_length".into(), Value::U32(hd as u32));
        m.insert("t.vocab_size".into(), Value::U32(10));
        ModelConfig::from_metadata(&m).unwrap()
    }

    fn cfg() -> ModelConfig {
        let mut m = Metadata::default();
        m.insert("general.architecture".into(), Value::String("t".into()));
        m.insert("t.block_count".into(), Value::U32(2));
        m.insert("t.embedding_length".into(), Value::U32(8));
        m.insert("t.feed_forward_length".into(), Value::U32(16));
        m.insert("t.attention.head_count".into(), Value::U32(2));
        m.insert("t.attention.head_count_kv".into(), Value::U32(1));
        m.insert("t.attention.key_length".into(), Value::U32(4));
        m.insert("t.vocab_size".into(), Value::U32(10));
        ModelConfig::from_metadata(&m).unwrap()
    }

    #[test]
    fn allocates_layers_times_ctx_times_width() {
        let c = cfg();
        let kv = KvCache::new(&c, 16);
        assert_eq!(kv.bytes(), 128 * 4 * 2);
        assert_eq!(kv.capacity(), 16);
        assert!(kv.is_empty());
    }

    #[test]
    fn stores_and_reads_back() {
        let c = cfg();
        let mut kv = KvCache::new(&c, 8);
        kv.append(0, 0, &[1., 2., 3., 4.], &[5., 6., 7., 8.])
            .unwrap();
        kv.append(1, 0, &[9., 10., 11., 12.], &[13., 14., 15., 16.])
            .unwrap();
        kv.append(0, 1, &[0., 0., 0., 1.], &[0., 0., 0., 2.])
            .unwrap();

        assert_eq!(kv.len(), 2);
        assert_eq!(kv.layer_k(0, 2).unwrap(), &[1., 2., 3., 4., 0., 0., 0., 1.]);
        assert_eq!(kv.layer_v(1, 1).unwrap(), &[13., 14., 15., 16.]);
        assert_eq!(kv.layer_k(1, 1).unwrap(), &[9., 10., 11., 12.]);
    }

    #[test]
    fn rejects_pos_mismatch() {
        let c = cfg();
        let mut kv = KvCache::new(&c, 4);
        let v = [0f32; 4];
        kv.append(0, 0, &v, &v).unwrap();
        let err = kv.append(0, 2, &v, &v).unwrap_err();
        assert!(matches!(
            err,
            AppError::KvPosMismatch {
                expected: 1,
                got: 2
            }
        ));
        let err2 = kv.append(0, 0, &v, &v).unwrap_err();
        assert!(matches!(
            err2,
            AppError::KvPosMismatch {
                expected: 1,
                got: 0
            }
        ));
    }

    #[test]
    fn layer_slice_checks_bounds() {
        let c = cfg();
        let kv = KvCache::new(&c, 4);
        assert!(kv.layer_k(5, 1).is_err());
        assert!(kv.layer_v(0, 5).is_err());
    }

    #[test]
    fn rejects_context_overflow() {
        let c = cfg();
        let mut kv = KvCache::new(&c, 2);
        let v = [0f32; 4];
        kv.append(0, 0, &v, &v).unwrap();
        kv.append(0, 1, &v, &v).unwrap();
        let err = kv.append(0, 2, &v, &v).unwrap_err();
        assert!(matches!(err, AppError::ContextOverflow { pos: 2, ctx: 2 }));
    }

    #[test]
    fn rejects_wrong_vector_length() {
        let c = cfg();
        let mut kv = KvCache::new(&c, 4);
        assert!(kv.append(0, 0, &[0., 0.], &[0., 0.]).is_err());
    }

    #[test]
    fn reject_bad_layer() {
        let c = cfg();
        let mut kv = KvCache::new(&c, 4);
        let v = [0f32; 4];
        assert!(kv.append(5, 0, &v, &v).is_err());
    }

    #[test]
    fn reset_keeps_capacity() {
        let c = cfg();
        let mut kv = KvCache::new(&c, 4);
        kv.append(0, 0, &[0.; 4], &[0.; 4]).unwrap();
        kv.reset();
        assert_eq!(kv.len(), 0);
        assert_eq!(kv.capacity(), 4);
    }

    #[test]
    fn test_kv_q8_roundtrip_head_dim_80() {
        for hd in [80usize, 96, 128] {
            let c = cfg_with_head_dim(hd);
            let kv_f32 = KvCache::with_options(&c, 64, KvType::F32, KvMode::Strict, false).unwrap();
            let mut kv_q8 =
                KvCache::with_options(&c, 64, KvType::Q8, KvMode::Strict, false).unwrap();
            assert!(
                kv_q8.bytes() * 3 < kv_f32.bytes(),
                "hd={hd}: q8={} vs f32={}",
                kv_q8.bytes(),
                kv_f32.bytes()
            );

            let kvw = c.kv_width();
            let k_in: Vec<f32> = (0..kvw).map(|i| ((i as f32) * 0.13).sin() * 1.5).collect();
            let v_in: Vec<f32> = (0..kvw).map(|i| ((i as f32) * 0.29).cos() * 2.0).collect();
            kv_q8.append(0, 0, &k_in, &v_in).unwrap();

            let KvLayerView::Q8 { k_q, k_s, .. } = kv_q8.layer_view(0, 1).unwrap() else {
                panic!("mong Q8 view");
            };
            let gs = kv_q8_group_size(hd);
            let n_grp = kv_q8_groups_per_head(hd);
            assert_eq!(k_s.len(), c.n_kv_heads * n_grp);
            let mut dec = vec![0.0f32; hd];
            decode_groups_q8(&k_q[..hd], &k_s[..n_grp], gs, &mut dec);
            for (a, b) in k_in[..hd].iter().zip(&dec) {
                assert!((a - b).abs() < 0.02, "hd={hd}: {a} vs {b}");
            }
        }
        assert_eq!(kv_q8_group_size(128), 32);
        assert_eq!(kv_q8_group_size(96), 32);
        assert_eq!(kv_q8_group_size(80), 16);
        assert_eq!(kv_q8_group_size(8), 8);
    }

    #[test]
    fn test_kv_shift_preserves_sinks_and_rope() {
        let c = cfg_with_head_dim(64);
        let kvw = c.kv_width();
        let sink = 4usize;
        let cap = 32usize;

        for kv_type in [KvType::F32, KvType::F16, KvType::Q8] {
            let mut kv =
                KvCache::with_options(&c, cap, kv_type, KvMode::Shift { sink_tokens: sink }, false)
                    .unwrap();

            let mut raw_tokens = Vec::with_capacity(80);
            let mut kv_pos = 0usize;
            for step in 0..80usize {
                if kv.len() >= cap {
                    let dropped = kv
                        .shift_if_full(c.rope_dim, c.rope_theta, RopeLayout::HalfSplit)
                        .unwrap();
                    assert!(dropped > 0);
                    kv_pos = kv.len();
                }
                let raw_k: Vec<f32> = (0..kvw)
                    .map(|i| ((step as f32 + 1.0) * 0.07 + (i as f32) * 0.19).sin())
                    .collect();
                let raw_v = vec![step as f32 * 0.1; kvw];
                raw_tokens.push((step, raw_k.clone()));

                let mut roped_k = raw_k;
                rope_inplace_with_layout(
                    &mut roped_k,
                    kv_pos,
                    c.head_dim,
                    c.rope_theta,
                    c.rope_dim,
                    RopeLayout::HalfSplit,
                );
                for layer in 0..c.n_layers {
                    kv.append(layer, kv_pos, &roped_k, &raw_v).unwrap();
                }
                kv_pos += 1;
            }

            // Sink tokens [0..4] giữ nguyên vector gốc (pos 0..4), kiểm tra ở slot 2
            let mut exp_sink2 = raw_tokens[2].1.clone();
            rope_inplace_with_layout(
                &mut exp_sink2,
                2,
                c.head_dim,
                c.rope_theta,
                c.rope_dim,
                RopeLayout::HalfSplit,
            );
            let mut got_sink2 = vec![0.0f32; kvw];
            let mut got_slot10 = vec![0.0f32; kvw];
            let cur_len = kv.len();
            match kv.layer_view(0, cur_len).unwrap() {
                KvLayerView::F32 { k, .. } => {
                    got_sink2.copy_from_slice(&k[2 * kvw..3 * kvw]);
                    got_slot10.copy_from_slice(&k[10 * kvw..11 * kvw]);
                }
                KvLayerView::F16 { k, .. } => {
                    for (d, chunk) in got_sink2
                        .iter_mut()
                        .zip(k[2 * kvw * 2..3 * kvw * 2].chunks_exact(2))
                    {
                        *d =
                            half::f16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32();
                    }
                    for (d, chunk) in got_slot10
                        .iter_mut()
                        .zip(k[10 * kvw * 2..11 * kvw * 2].chunks_exact(2))
                    {
                        *d =
                            half::f16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32();
                    }
                }
                KvLayerView::Q8 { k_q, k_s, .. } => {
                    let gs = kv_q8_group_size(c.head_dim);
                    let n_grp = kv_q8_groups_per_head(c.head_dim);
                    let scales_per_tok = c.n_kv_heads * n_grp;
                    for h in 0..c.n_kv_heads {
                        let off2 = 2 * kvw + h * c.head_dim;
                        let s2 = 2 * scales_per_tok + h * n_grp;
                        decode_groups_q8(
                            &k_q[off2..off2 + c.head_dim],
                            &k_s[s2..s2 + n_grp],
                            gs,
                            &mut got_sink2[h * c.head_dim..(h + 1) * c.head_dim],
                        );
                        let off10 = 10 * kvw + h * c.head_dim;
                        let s10 = 10 * scales_per_tok + h * n_grp;
                        decode_groups_q8(
                            &k_q[off10..off10 + c.head_dim],
                            &k_s[s10..s10 + n_grp],
                            gs,
                            &mut got_slot10[h * c.head_dim..(h + 1) * c.head_dim],
                        );
                    }
                }
                KvLayerView::KvBits { .. } => unreachable!(),
            }

            let tol = match kv_type {
                KvType::F32 => 1e-4,
                KvType::F16 => 5e-3,
                KvType::Q8 => 0.03,
                KvType::KvBits => unreachable!(),
            };
            for (a, b) in got_sink2.iter().zip(&exp_sink2) {
                assert!((a - b).abs() < tol, "{kv_type:?} sink2: {a} vs {b}");
            }

            // Token ở slot 10 chính là token gần đây thứ `(cur_len - 10)` tính từ cuối!
            let orig_step = 80 - (cur_len - 10);
            let mut exp_slot10 = raw_tokens[orig_step].1.clone();
            rope_inplace_with_layout(
                &mut exp_slot10,
                10,
                c.head_dim,
                c.rope_theta,
                c.rope_dim,
                RopeLayout::HalfSplit,
            );
            for (a, b) in got_slot10.iter().zip(&exp_slot10) {
                assert!(
                    (a - b).abs() < tol,
                    "{kv_type:?} slot10 (orig_step={orig_step}): {a} vs {b}"
                );
            }
        }
    }
}
