//! Weight repacking theo tile 4 hàng để tối ưu GEMV và GEMM trên CPU (`docs/B-v5-spec.md §5.2`).
//!
//! Toàn bộ module này thuần Rust an toàn (**0 `unsafe`**):
//! - Gom 4 hàng liên tiếp (`row % 4 == 0..4`) thành một khối căn lề cache line để mỗi lần nạp vector
//!   kích hoạt (`x_q8` / `x_q8k`) phục vụ đồng thời 4 hàng trọng số mà không nhảy stride.
//! - Giải mã trước scale/min của `Q4_K`, scale `i8` + 6-bit weight `qu8` của `Q6_K`, và scale `f32`
//!   của `Q8_0`/`Q4_0` lúc nạp model, loại bỏ chi phí giải nén `f16` và bit-unpacking trong vòng lặp suy luận.
//! - Gộp `QKV` (hoặc `QK + V` trên `Q4_K_M`) và `Gate + Up` thành ma trận nối tiếp để giảm rào chắn `ThreadPool`.

use half::f16;

use crate::error::{AppError, Result};
use crate::gguf::{GgmlType, TensorView};
use crate::model::weights::{LayerWeights, Weights};
use crate::ops::kquants::{
    copy_arr, unpack_q4_k_scales, K_SCALE_SIZE, Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, QK_K,
};
use crate::ops::quant::{Q4_0_BLOCK_BYTES, Q5_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK};

/// Số hàng trên mỗi tile repacked 4-row.
pub const REPACK_TILE_ROWS: usize = 4;
/// Số hàng trên mỗi tile repacked 8-row.
pub const REPACK_TILE8_ROWS: usize = 8;

/// Chiều rộng tile khi repack trọng số CPU (`W4` = 4 hàng, `W8` = 8 hàng).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RepackWidth {
    /// Tự chọn theo CPU (mặc định `W4` ưu tiên tốc độ decode trên Zen 4; truyền `--repack-width 8` để dùng `W8`).
    #[default]
    Auto,
    /// Tile 4 hàng căn lề 16-byte (`v5`).
    W4,
    /// Tile 8 hàng xen kẽ 4-byte căn lề 32-byte (`v6`).
    W8,
}

impl RepackWidth {
    /// Giải mã cờ `--repack-width <4|8|auto>`.
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "4" => Ok(Self::W4),
            "8" => Ok(Self::W8),
            other => Err(AppError::Cli(format!(
                "repack-width không hợp lệ '{other}' (hỗ trợ: 4 | 8 | auto)"
            ))),
        }
    }

    /// Trả về số hàng tile thực tế (4 hoặc 8) cho cấu hình hiện tại.
    pub fn resolve(self) -> usize {
        match self {
            Self::Auto | Self::W4 => REPACK_TILE_ROWS,
            Self::W8 => REPACK_TILE8_ROWS,
        }
    }
}

/// Khối `Q4_K` đã repack cho 4 hàng × 1 super-block (`QK_K = 256` trọng số), kích thước 592 byte.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default)]
pub struct RepackedQ4KBlock4 {
    /// 4 chunk (`c = 0..4`) × 4 hàng (`r = 0..4`) × 32 byte nibble đóng gói (`c * 4 + r`).
    pub qs: [[u8; 32]; 16],
    pub sc: [[u8; 8]; 4],
    pub mins: [[u8; 8]; 4],
    /// `[d_bits, dmin_bits]` dạng `f16` (`u16`) cho 4 hàng; giải mã SIMD bằng `f16c`/`cvtph`.
    pub dm_f16: [[u16; 2]; 4],
}

/// Khối `Q6_K` đã repack cho 4 hàng × 1 super-block (`QK_K = 256` trọng số), kích thước 848 byte.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct RepackedQ6KBlock4 {
    /// 2 nửa (`n_idx = 0..2`) × 4 hàng (`r = 0..4`) × 64 byte `ql` (`n_idx * 4 + r`).
    pub ql: [[u8; 64]; 8],
    /// 2 nửa (`n_idx = 0..2`) × 4 hàng (`r = 0..4`) × 32 byte `qh` (`n_idx * 4 + r`).
    pub qh: [[u8; 32]; 8],
    pub sc: [[i8; 16]; 4],
    pub d_w: [f32; 4],
}

/// Khối `Q8_0` đã repack cho 4 hàng × 1 block (`QK = 32` trọng số), kích thước 144 byte.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct RepackedQ8_0Block4 {
    pub d_w: [f32; 4],
    pub qs: [[i8; 32]; 4],
}

/// Khối `Q4_0` đã repack cho 4 hàng × 1 block (`QK = 32` trọng số), kích thước 80 byte.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct RepackedQ4_0Block4 {
    pub d_w: [f32; 4],
    pub qs: [[u8; 16]; 4],
}

/// Khối `Q5_0` đã repack cho 4 hàng × 1 block (`QK = 32` trọng số), kích thước 96 byte.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct RepackedQ5_0Block4 {
    pub d_w: [f32; 4],
    pub qh: [u32; 4],
    pub qs: [[u8; 16]; 4],
}

const _: () = assert!(std::mem::size_of::<RepackedQ4KBlock4>() == 592);
const _: () = assert!(std::mem::size_of::<RepackedQ6KBlock4>() == 848);
const _: () = assert!(std::mem::size_of::<RepackedQ8_0Block4>() == 144);
const _: () = assert!(std::mem::size_of::<RepackedQ4_0Block4>() == 80);
const _: () = assert!(std::mem::size_of::<RepackedQ5_0Block4>() == 96);

/// Khối `Q4_K` đã repack cho 8 hàng × 1 super-block (`QK_K = 256` trọng số), kích thước 1.184 byte.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Default)]
pub struct RepackedQ4KBlock8 {
    /// 4 chunk (`c = 0..4`) × 8 `k4` (`0..8`) × 8 hàng (`r = 0..8`) × 4 byte nibble (`32` phần tử lo + `32` hi).
    pub qs: [[[[u8; 4]; 8]; 8]; 4],
    /// Scale `6-bit` theo `[subblock 0..8][row 0..8]`.
    pub sc: [[u8; 8]; 8],
    /// Min `6-bit` theo `[subblock 0..8][row 0..8]`.
    pub mins: [[u8; 8]; 8],
    /// `[d_bits, dmin_bits]` dạng `f16` (`u16`) cho 8 hàng.
    pub dm_f16: [[u16; 2]; 8],
}

/// Khối `Q6_K` đã repack cho 8 hàng × 1 super-block (`QK_K = 256` trọng số), kích thước 1.696 byte.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
pub struct RepackedQ6KBlock8 {
    /// `[half 0..2][pair 0..2][k4 0..8][row 0..8][0..4]` — 1.024 byte `ql`.
    pub ql: [[[[[u8; 4]; 8]; 8]; 2]; 2],
    /// `[half 0..2][k4 0..8][row 0..8][0..4]` — 512 byte `qh`.
    pub qh: [[[[u8; 4]; 8]; 8]; 2],
    /// Scale `i8` theo `[subblock 0..16][row 0..8]` — 128 byte.
    pub sc: [[i8; 8]; 16],
    /// Scale `f32` đã giải mã từ `f16` cho 8 hàng — 32 byte.
    pub d_w: [f32; 8],
}

/// Khối `Q8_0` đã repack cho 8 hàng × 1 block (`QK = 32` trọng số), kích thước 288 byte.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
pub struct RepackedQ8_0Block8 {
    /// `[k4 0..8][row 0..8][0..4]` — 256 byte trọng số `i8` xen kẽ 4-byte.
    pub qs: [[[i8; 4]; 8]; 8],
    /// Scale `f32` đã giải mã từ `f16` cho 8 hàng — 32 byte.
    pub d_w: [f32; 8],
}

/// Khối `Q4_0` đã repack cho 8 hàng × 1 block (`QK = 32` trọng số), kích thước 160 byte.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
pub struct RepackedQ4_0Block8 {
    /// `[k4 0..4][row 0..8][0..4]` — 128 byte nibble xen kẽ 4-byte.
    pub qs: [[[u8; 4]; 8]; 4],
    /// Scale `f32` đã giải mã từ `f16` cho 8 hàng — 32 byte.
    pub d_w: [f32; 8],
}

/// Khối `Q5_0` đã repack cho 8 hàng × 1 block (`QK = 32` trọng số), kích thước 192 byte.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug)]
pub struct RepackedQ5_0Block8 {
    /// `[k4 0..4][row 0..8][0..4]` — 128 byte nibble xen kẽ 4-byte.
    pub qs: [[[u8; 4]; 8]; 4],
    /// High-bit mask `qh` (`u32`) cho 8 hàng — 32 byte.
    pub qh: [u32; 8],
    /// Scale `f32` đã giải mã từ `f16` cho 8 hàng — 32 byte.
    pub d_w: [f32; 8],
}

const _: () = assert!(std::mem::size_of::<RepackedQ4KBlock8>() == 1184);
const _: () = assert!(std::mem::size_of::<RepackedQ6KBlock8>() == 1696);
const _: () = assert!(std::mem::size_of::<RepackedQ8_0Block8>() == 288);
const _: () = assert!(std::mem::size_of::<RepackedQ4_0Block8>() == 160);
const _: () = assert!(std::mem::size_of::<RepackedQ5_0Block8>() == 192);

impl Default for RepackedQ6KBlock8 {
    fn default() -> Self {
        Self {
            ql: [[[[[0; 4]; 8]; 8]; 2]; 2],
            qh: [[[[0; 4]; 8]; 8]; 2],
            sc: [[0; 8]; 16],
            d_w: [0.0; 8],
        }
    }
}

impl Default for RepackedQ8_0Block8 {
    fn default() -> Self {
        Self {
            qs: [[[0; 4]; 8]; 8],
            d_w: [0.0; 8],
        }
    }
}

impl Default for RepackedQ4_0Block8 {
    fn default() -> Self {
        Self {
            qs: [[[0; 4]; 8]; 4],
            d_w: [0.0; 8],
        }
    }
}

impl Default for RepackedQ5_0Block8 {
    fn default() -> Self {
        Self {
            qs: [[[0; 4]; 8]; 4],
            qh: [0; 8],
            d_w: [0.0; 8],
        }
    }
}

impl Default for RepackedQ6KBlock4 {
    fn default() -> Self {
        Self {
            ql: [[0; 64]; 8],
            qh: [[0; 32]; 8],
            sc: [[0; 16]; 4],
            d_w: [0.0; 4],
        }
    }
}

impl Default for RepackedQ8_0Block4 {
    fn default() -> Self {
        Self {
            d_w: [0.0; 4],
            qs: [[0; 32]; 4],
        }
    }
}

impl Default for RepackedQ4_0Block4 {
    fn default() -> Self {
        Self {
            d_w: [0.0; 4],
            qs: [[0; 16]; 4],
        }
    }
}

impl Default for RepackedQ5_0Block4 {
    fn default() -> Self {
        Self {
            d_w: [0.0; 4],
            qh: [0; 4],
            qs: [[0; 16]; 4],
        }
    }
}

/// Vùng lưu trữ tile đã repack theo từng kiểu lượng tử hoá.
#[derive(Debug)]
pub enum RepackedData {
    Q4K(Vec<RepackedQ4KBlock4>),
    Q6K(Vec<RepackedQ6KBlock4>),
    Q8_0(Vec<RepackedQ8_0Block4>),
    Q4_0(Vec<RepackedQ4_0Block4>),
    Q5_0(Vec<RepackedQ5_0Block4>),
    Iq4Nl(Vec<RepackedQ4_0Block4>),
    Q4K8(Vec<RepackedQ4KBlock8>),
    Q6K8(Vec<RepackedQ6KBlock8>),
    Q8_0_8(Vec<RepackedQ8_0Block8>),
    Q4_0_8(Vec<RepackedQ4_0Block8>),
    Q5_0_8(Vec<RepackedQ5_0Block8>),
    Iq4Nl8(Vec<RepackedQ4_0Block8>),
}

/// Ma trận trọng số 2D `[out_dim, in_dim]` đã được repack theo từng tile 4 hàng.
#[derive(Debug)]
pub struct RepackedMatrix {
    pub out_dim: usize,
    pub in_dim: usize,
    pub nb: usize,
    pub ty: GgmlType,
    pub data: RepackedData,
}

/// Biến thể repack cho phép chiếu QKV của một layer decoder.
#[derive(Debug)]
pub enum RepackedQkv {
    /// Cả Q, K, V cùng kiểu lượng tử hoá → gộp chung 1 ma trận.
    FusedQkv(RepackedMatrix),
    /// Q và K cùng kiểu (vd `Q4_K` trên `Q4_K_M`), V khác kiểu (vd `Q6_K`) → gộp QK + tách V.
    FusedQkSplitV {
        qk: RepackedMatrix,
        v: RepackedMatrix,
    },
    /// Giữ rời từng ma trận nếu không đồng kiểu hoặc có tensor `F32`/`F16`.
    Split {
        q: Option<RepackedMatrix>,
        k: Option<RepackedMatrix>,
        v: Option<RepackedMatrix>,
    },
}

/// Trọng số đã repack cho một khối decoder.
#[derive(Debug)]
pub struct RepackedLayerWeights {
    pub qkv: RepackedQkv,
    pub attn_out: Option<RepackedMatrix>,
    pub ffn_gate_up: Option<RepackedMatrix>,
    pub ffn_gate: Option<RepackedMatrix>,
    pub ffn_up: Option<RepackedMatrix>,
    pub ffn_down: Option<RepackedMatrix>,
}

/// Toàn bộ trọng số đã repack của một model.
#[derive(Debug)]
pub struct RepackedWeights {
    pub layers: Vec<RepackedLayerWeights>,
    pub output: Option<RepackedMatrix>,
}

#[inline]
pub fn supports_repack(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::Q4_K
            | GgmlType::Q6_K
            | GgmlType::Q8_0
            | GgmlType::Q4_0
            | GgmlType::Q5_0
            | GgmlType::Iq4Nl
    )
}

#[inline]
fn f16_from_le(lo: u8, hi: u8) -> f32 {
    f16::from_bits(u16::from_le_bytes([lo, hi])).to_f32()
}

fn validate_views(views: &[&TensorView<'_>]) -> Result<Option<(GgmlType, usize, usize)>> {
    let Some(first) = views.first() else {
        return Ok(None);
    };
    let ty = first.ty;
    if !supports_repack(ty) {
        return Ok(None);
    }
    let shape0 = first.shape();
    if shape0.len() != 2 {
        return Err(AppError::InvalidInput(format!(
            "repack chỉ hỗ trợ tensor 2D, nhận shape {:?}",
            shape0
        )));
    }
    let in_dim = shape0[1];
    let mut total_out = 0usize;
    for v in views {
        let s = v.shape();
        if s.len() != 2 || s[1] != in_dim || v.ty != ty {
            return Ok(None);
        }
        total_out += s[0];
    }
    let (group, block_bytes) = match ty {
        GgmlType::Q4_K => (QK_K, Q4_K_BLOCK_BYTES),
        GgmlType::Q6_K => (QK_K, Q6_K_BLOCK_BYTES),
        GgmlType::Q8_0 => (QK, Q8_0_BLOCK_BYTES),
        GgmlType::Q4_0 | GgmlType::Iq4Nl => (QK, Q4_0_BLOCK_BYTES),
        GgmlType::Q5_0 => (QK, Q5_0_BLOCK_BYTES),
        _ => return Ok(None),
    };
    if !in_dim.is_multiple_of(group) {
        return Err(AppError::InvalidInput(format!(
            "repack {:?}: in_dim={in_dim} không chia hết cho {group}",
            ty
        )));
    }
    let row_bytes = (in_dim / group) * block_bytes;
    for v in views {
        let need = v.shape()[0].saturating_mul(row_bytes);
        if v.data.len() < need {
            return Err(AppError::ShapeMismatch {
                tensor: v.name.to_string(),
                expected: vec![need],
                got: vec![v.data.len()],
            });
        }
    }
    Ok(Some((ty, total_out, in_dim)))
}

fn resolve_row<'a>(
    views: &[&'a TensorView<'a>],
    row_bytes: usize,
    global_row: usize,
) -> Option<&'a [u8]> {
    let mut off = global_row;
    for v in views {
        let rows = v.shape()[0];
        if off < rows {
            let start = off.checked_mul(row_bytes)?;
            let end = start.checked_add(row_bytes)?;
            return v.data.get(start..end);
        }
        off -= rows;
    }
    None
}

#[inline]
fn repack_worker_count() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 8)
}

fn pack_tiles<T: Default + Copy + Send>(
    n_tiles: usize,
    nb: usize,
    fill_tile: impl Fn(usize, &mut [T]) + Sync,
) -> Vec<T> {
    let total = n_tiles * nb;
    let mut out = vec![T::default(); total];
    if n_tiles == 0 || nb == 0 {
        return out;
    }
    let n_workers = repack_worker_count().min(n_tiles);
    if n_workers > 1 && total >= 32_768 {
        let tiles_per_worker = n_tiles.div_ceil(n_workers);
        let elems_per_worker = tiles_per_worker * nb;
        std::thread::scope(|scope| {
            for (chunk_idx, chunk) in out.chunks_mut(elems_per_worker).enumerate() {
                let t_base = chunk_idx * tiles_per_worker;
                let fill_ref = &fill_tile;
                scope.spawn(move || {
                    for (local_t, tile_dst) in chunk.chunks_exact_mut(nb).enumerate() {
                        fill_ref(t_base + local_t, tile_dst);
                    }
                });
            }
        });
    } else {
        for (t, tile_dst) in out.chunks_exact_mut(nb).enumerate() {
            fill_tile(t, tile_dst);
        }
    }
    out
}

fn pack_q4_k(views: &[&TensorView<'_>], total_out: usize, nb: usize) -> RepackedData {
    let row_bytes = nb * Q4_K_BLOCK_BYTES;
    let n_tiles = total_out.div_ceil(REPACK_TILE_ROWS);
    let out = pack_tiles(n_tiles, nb, |t, tile_dst: &mut [RepackedQ4KBlock4]| {
        let base_row = t * REPACK_TILE_ROWS;
        let rows = [
            resolve_row(views, row_bytes, base_row),
            resolve_row(views, row_bytes, base_row + 1),
            resolve_row(views, row_bytes, base_row + 2),
            resolve_row(views, row_bytes, base_row + 3),
        ];
        for (b, dst) in tile_dst.iter_mut().enumerate() {
            for (r, row_opt) in rows.iter().enumerate() {
                let Some(row_data) = row_opt else { continue };
                let wb = &row_data[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
                dst.dm_f16[r] = [
                    u16::from_le_bytes([wb[0], wb[1]]),
                    u16::from_le_bytes([wb[2], wb[3]]),
                ];
                let scales_arr = copy_arr::<K_SCALE_SIZE>(&wb[4..4 + K_SCALE_SIZE]);
                let (sc, mins) = unpack_q4_k_scales(&scales_arr);
                dst.sc[r] = sc;
                dst.mins[r] = mins;
                for c in 0..4 {
                    dst.qs[c * 4 + r].copy_from_slice(&wb[16 + c * 32..16 + (c + 1) * 32]);
                }
            }
        }
    });
    RepackedData::Q4K(out)
}

fn pack_q6_k(views: &[&TensorView<'_>], total_out: usize, nb: usize) -> RepackedData {
    let row_bytes = nb * Q6_K_BLOCK_BYTES;
    let n_tiles = total_out.div_ceil(REPACK_TILE_ROWS);
    let out = pack_tiles(n_tiles, nb, |t, tile_dst: &mut [RepackedQ6KBlock4]| {
        let base_row = t * REPACK_TILE_ROWS;
        let rows = [
            resolve_row(views, row_bytes, base_row),
            resolve_row(views, row_bytes, base_row + 1),
            resolve_row(views, row_bytes, base_row + 2),
            resolve_row(views, row_bytes, base_row + 3),
        ];
        for (b, dst) in tile_dst.iter_mut().enumerate() {
            for (r, row_opt) in rows.iter().enumerate() {
                let Some(row_data) = row_opt else { continue };
                let wb = &row_data[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES];
                for sb in 0..16 {
                    dst.sc[r][sb] = wb[192 + sb] as i8;
                }
                dst.d_w[r] = f16_from_le(wb[208], wb[209]);
                for n_idx in 0..2 {
                    dst.ql[n_idx * 4 + r].copy_from_slice(&wb[n_idx * 64..(n_idx + 1) * 64]);
                    dst.qh[n_idx * 4 + r]
                        .copy_from_slice(&wb[128 + n_idx * 32..128 + (n_idx + 1) * 32]);
                }
            }
        }
    });
    RepackedData::Q6K(out)
}

fn pack_q8_0(views: &[&TensorView<'_>], total_out: usize, nb: usize) -> RepackedData {
    let row_bytes = nb * Q8_0_BLOCK_BYTES;
    let n_tiles = total_out.div_ceil(REPACK_TILE_ROWS);
    let out = pack_tiles(n_tiles, nb, |t, tile_dst: &mut [RepackedQ8_0Block4]| {
        let base_row = t * REPACK_TILE_ROWS;
        let rows = [
            resolve_row(views, row_bytes, base_row),
            resolve_row(views, row_bytes, base_row + 1),
            resolve_row(views, row_bytes, base_row + 2),
            resolve_row(views, row_bytes, base_row + 3),
        ];
        for (b, dst) in tile_dst.iter_mut().enumerate() {
            for (r, row_opt) in rows.iter().enumerate() {
                let Some(row_data) = row_opt else { continue };
                let wb = &row_data[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
                dst.d_w[r] = f16_from_le(wb[0], wb[1]);
                for k in 0..QK {
                    dst.qs[r][k] = wb[2 + k] as i8;
                }
            }
        }
    });
    RepackedData::Q8_0(out)
}

fn pack_q4_0(views: &[&TensorView<'_>], total_out: usize, nb: usize) -> RepackedData {
    let row_bytes = nb * Q4_0_BLOCK_BYTES;
    let n_tiles = total_out.div_ceil(REPACK_TILE_ROWS);
    let out = pack_tiles(n_tiles, nb, |t, tile_dst: &mut [RepackedQ4_0Block4]| {
        let base_row = t * REPACK_TILE_ROWS;
        let rows = [
            resolve_row(views, row_bytes, base_row),
            resolve_row(views, row_bytes, base_row + 1),
            resolve_row(views, row_bytes, base_row + 2),
            resolve_row(views, row_bytes, base_row + 3),
        ];
        for (b, dst) in tile_dst.iter_mut().enumerate() {
            for (r, row_opt) in rows.iter().enumerate() {
                let Some(row_data) = row_opt else { continue };
                let wb = &row_data[b * Q4_0_BLOCK_BYTES..(b + 1) * Q4_0_BLOCK_BYTES];
                dst.d_w[r] = f16_from_le(wb[0], wb[1]);
                dst.qs[r].copy_from_slice(&wb[2..18]);
            }
        }
    });
    RepackedData::Q4_0(out)
}

fn pack_q5_0(views: &[&TensorView<'_>], total_out: usize, nb: usize) -> RepackedData {
    let row_bytes = nb * Q5_0_BLOCK_BYTES;
    let n_tiles = total_out.div_ceil(REPACK_TILE_ROWS);
    let out = pack_tiles(n_tiles, nb, |t, tile_dst: &mut [RepackedQ5_0Block4]| {
        let base_row = t * REPACK_TILE_ROWS;
        let rows = [
            resolve_row(views, row_bytes, base_row),
            resolve_row(views, row_bytes, base_row + 1),
            resolve_row(views, row_bytes, base_row + 2),
            resolve_row(views, row_bytes, base_row + 3),
        ];
        for (b, dst) in tile_dst.iter_mut().enumerate() {
            for (r, row_opt) in rows.iter().enumerate() {
                let Some(row_data) = row_opt else { continue };
                let wb = &row_data[b * Q5_0_BLOCK_BYTES..(b + 1) * Q5_0_BLOCK_BYTES];
                dst.d_w[r] = f16_from_le(wb[0], wb[1]);
                dst.qh[r] = u32::from_le_bytes([wb[2], wb[3], wb[4], wb[5]]);
                dst.qs[r].copy_from_slice(&wb[6..22]);
            }
        }
    });
    RepackedData::Q5_0(out)
}

fn pack_q4_k_8(views: &[&TensorView<'_>], total_out: usize, nb: usize) -> RepackedData {
    let row_bytes = nb * Q4_K_BLOCK_BYTES;
    let n_tiles = total_out.div_ceil(REPACK_TILE8_ROWS);
    let out = pack_tiles(n_tiles, nb, |t, tile_dst: &mut [RepackedQ4KBlock8]| {
        let base_row = t * REPACK_TILE8_ROWS;
        let rows: [Option<&[u8]>; 8] =
            std::array::from_fn(|r| resolve_row(views, row_bytes, base_row + r));
        for (b, dst) in tile_dst.iter_mut().enumerate() {
            for (r, row_opt) in rows.iter().enumerate() {
                let Some(row_data) = row_opt else { continue };
                let wb = &row_data[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
                dst.dm_f16[r] = [
                    u16::from_le_bytes([wb[0], wb[1]]),
                    u16::from_le_bytes([wb[2], wb[3]]),
                ];
                let scales_arr = copy_arr::<K_SCALE_SIZE>(&wb[4..4 + K_SCALE_SIZE]);
                let (sc, mins) = unpack_q4_k_scales(&scales_arr);
                for sb in 0..8 {
                    dst.sc[sb][r] = sc[sb];
                    dst.mins[sb][r] = mins[sb];
                }
                for c in 0..4 {
                    for k4 in 0..8 {
                        let off = 16 + c * 32 + k4 * 4;
                        dst.qs[c][k4][r].copy_from_slice(&wb[off..off + 4]);
                    }
                }
            }
        }
    });
    RepackedData::Q4K8(out)
}

fn pack_q6_k_8(views: &[&TensorView<'_>], total_out: usize, nb: usize) -> RepackedData {
    let row_bytes = nb * Q6_K_BLOCK_BYTES;
    let n_tiles = total_out.div_ceil(REPACK_TILE8_ROWS);
    let out = pack_tiles(n_tiles, nb, |t, tile_dst: &mut [RepackedQ6KBlock8]| {
        let base_row = t * REPACK_TILE8_ROWS;
        let rows: [Option<&[u8]>; 8] =
            std::array::from_fn(|r| resolve_row(views, row_bytes, base_row + r));
        for (b, dst) in tile_dst.iter_mut().enumerate() {
            for (r, row_opt) in rows.iter().enumerate() {
                let Some(row_data) = row_opt else { continue };
                let wb = &row_data[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES];
                for sb in 0..16 {
                    dst.sc[sb][r] = wb[192 + sb] as i8;
                }
                dst.d_w[r] = f16_from_le(wb[208], wb[209]);
                for n_idx in 0..2 {
                    for pair in 0..2 {
                        for k4 in 0..8 {
                            let off = n_idx * 64 + pair * 32 + k4 * 4;
                            dst.ql[n_idx][pair][k4][r].copy_from_slice(&wb[off..off + 4]);
                        }
                    }
                    for k4 in 0..8 {
                        let off = 128 + n_idx * 32 + k4 * 4;
                        dst.qh[n_idx][k4][r].copy_from_slice(&wb[off..off + 4]);
                    }
                }
            }
        }
    });
    RepackedData::Q6K8(out)
}

fn pack_q8_0_8(views: &[&TensorView<'_>], total_out: usize, nb: usize) -> RepackedData {
    let row_bytes = nb * Q8_0_BLOCK_BYTES;
    let n_tiles = total_out.div_ceil(REPACK_TILE8_ROWS);
    let out = pack_tiles(n_tiles, nb, |t, tile_dst: &mut [RepackedQ8_0Block8]| {
        let base_row = t * REPACK_TILE8_ROWS;
        let rows: [Option<&[u8]>; 8] =
            std::array::from_fn(|r| resolve_row(views, row_bytes, base_row + r));
        for (b, dst) in tile_dst.iter_mut().enumerate() {
            for (r, row_opt) in rows.iter().enumerate() {
                let Some(row_data) = row_opt else { continue };
                let wb = &row_data[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
                dst.d_w[r] = f16_from_le(wb[0], wb[1]);
                for k4 in 0..8 {
                    let off = 2 + k4 * 4;
                    for j in 0..4 {
                        dst.qs[k4][r][j] = wb[off + j] as i8;
                    }
                }
            }
        }
    });
    RepackedData::Q8_0_8(out)
}

fn pack_q4_0_8(views: &[&TensorView<'_>], total_out: usize, nb: usize) -> RepackedData {
    let row_bytes = nb * Q4_0_BLOCK_BYTES;
    let n_tiles = total_out.div_ceil(REPACK_TILE8_ROWS);
    let out = pack_tiles(n_tiles, nb, |t, tile_dst: &mut [RepackedQ4_0Block8]| {
        let base_row = t * REPACK_TILE8_ROWS;
        let rows: [Option<&[u8]>; 8] =
            std::array::from_fn(|r| resolve_row(views, row_bytes, base_row + r));
        for (b, dst) in tile_dst.iter_mut().enumerate() {
            for (r, row_opt) in rows.iter().enumerate() {
                let Some(row_data) = row_opt else { continue };
                let wb = &row_data[b * Q4_0_BLOCK_BYTES..(b + 1) * Q4_0_BLOCK_BYTES];
                dst.d_w[r] = f16_from_le(wb[0], wb[1]);
                for k4 in 0..4 {
                    let off = 2 + k4 * 4;
                    dst.qs[k4][r].copy_from_slice(&wb[off..off + 4]);
                }
            }
        }
    });
    RepackedData::Q4_0_8(out)
}

fn pack_q5_0_8(views: &[&TensorView<'_>], total_out: usize, nb: usize) -> RepackedData {
    let row_bytes = nb * Q5_0_BLOCK_BYTES;
    let n_tiles = total_out.div_ceil(REPACK_TILE8_ROWS);
    let out = pack_tiles(n_tiles, nb, |t, tile_dst: &mut [RepackedQ5_0Block8]| {
        let base_row = t * REPACK_TILE8_ROWS;
        let rows: [Option<&[u8]>; 8] =
            std::array::from_fn(|r| resolve_row(views, row_bytes, base_row + r));
        for (b, dst) in tile_dst.iter_mut().enumerate() {
            for (r, row_opt) in rows.iter().enumerate() {
                let Some(row_data) = row_opt else { continue };
                let wb = &row_data[b * Q5_0_BLOCK_BYTES..(b + 1) * Q5_0_BLOCK_BYTES];
                dst.d_w[r] = f16_from_le(wb[0], wb[1]);
                dst.qh[r] = u32::from_le_bytes([wb[2], wb[3], wb[4], wb[5]]);
                for k4 in 0..4 {
                    let off = 6 + k4 * 4;
                    dst.qs[k4][r].copy_from_slice(&wb[off..off + 4]);
                }
            }
        }
    });
    RepackedData::Q5_0_8(out)
}

impl RepackedMatrix {
    /// Repack một `TensorView` 2D với tile 4-row. Trả `Ok(None)` nếu dtype là `F32`/`F16`.
    pub fn from_view(view: &TensorView<'_>) -> Result<Option<Self>> {
        Self::from_fused_with_width(&[view], RepackWidth::W4)
    }

    /// Repack một `TensorView` 2D với chiều rộng tile chỉ định (`4` hoặc `8`).
    pub fn from_view_with_width(view: &TensorView<'_>, width: RepackWidth) -> Result<Option<Self>> {
        Self::from_fused_with_width(&[view], width)
    }

    /// Repack nhiều `TensorView` nối tiếp theo chiều hàng (`QKV`, `QK`, `Gate+Up`) với tile 4-row.
    pub fn from_fused(views: &[&TensorView<'_>]) -> Result<Option<Self>> {
        Self::from_fused_with_width(views, RepackWidth::W4)
    }

    /// Repack nhiều `TensorView` nối tiếp theo chiều hàng (`QKV`, `QK`, `Gate+Up`) với chiều rộng tile chỉ định.
    /// Trả `Ok(None)` nếu dtype khác nhau hoặc không thuộc nhóm lượng tử hỗ trợ repack.
    pub fn from_fused_with_width(
        views: &[&TensorView<'_>],
        width: RepackWidth,
    ) -> Result<Option<Self>> {
        let Some((ty, out_dim, in_dim)) = validate_views(views)? else {
            return Ok(None);
        };
        let use_w8 = width.resolve() == REPACK_TILE8_ROWS;
        let (nb, data) = match ty {
            GgmlType::Q4_K => {
                let nb = in_dim / QK_K;
                let data = if use_w8 {
                    pack_q4_k_8(views, out_dim, nb)
                } else {
                    pack_q4_k(views, out_dim, nb)
                };
                (nb, data)
            }
            GgmlType::Q6_K => {
                let nb = in_dim / QK_K;
                let data = if use_w8 {
                    pack_q6_k_8(views, out_dim, nb)
                } else {
                    pack_q6_k(views, out_dim, nb)
                };
                (nb, data)
            }
            GgmlType::Q8_0 => {
                let nb = in_dim / QK;
                let data = if use_w8 {
                    pack_q8_0_8(views, out_dim, nb)
                } else {
                    pack_q8_0(views, out_dim, nb)
                };
                (nb, data)
            }
            GgmlType::Q4_0 => {
                let nb = in_dim / QK;
                let data = if use_w8 {
                    pack_q4_0_8(views, out_dim, nb)
                } else {
                    pack_q4_0(views, out_dim, nb)
                };
                (nb, data)
            }
            GgmlType::Iq4Nl => {
                let nb = in_dim / QK;
                let data = if use_w8 {
                    match pack_q4_0_8(views, out_dim, nb) {
                        RepackedData::Q4_0_8(v) => RepackedData::Iq4Nl8(v),
                        other => other,
                    }
                } else {
                    match pack_q4_0(views, out_dim, nb) {
                        RepackedData::Q4_0(v) => RepackedData::Iq4Nl(v),
                        other => other,
                    }
                };
                (nb, data)
            }
            GgmlType::Q5_0 => {
                let nb = in_dim / QK;
                let data = if use_w8 {
                    pack_q5_0_8(views, out_dim, nb)
                } else {
                    pack_q5_0(views, out_dim, nb)
                };
                (nb, data)
            }
            _ => return Ok(None),
        };
        Ok(Some(Self {
            out_dim,
            in_dim,
            nb,
            ty,
            data,
        }))
    }

    /// Số hàng mỗi tile của ma trận này (`4` hoặc `8`).
    #[inline]
    pub fn tile_rows(&self) -> usize {
        match &self.data {
            RepackedData::Q4K(_)
            | RepackedData::Q6K(_)
            | RepackedData::Q8_0(_)
            | RepackedData::Q4_0(_)
            | RepackedData::Q5_0(_)
            | RepackedData::Iq4Nl(_) => REPACK_TILE_ROWS,
            RepackedData::Q4K8(_)
            | RepackedData::Q6K8(_)
            | RepackedData::Q8_0_8(_)
            | RepackedData::Q4_0_8(_)
            | RepackedData::Q5_0_8(_)
            | RepackedData::Iq4Nl8(_) => REPACK_TILE8_ROWS,
        }
    }

    /// Số tile (`out_dim.div_ceil(tile_rows)`).
    #[inline]
    pub fn n_tiles(&self) -> usize {
        self.out_dim.div_ceil(self.tile_rows())
    }

    /// Tổng byte bộ nhớ đang giữ trong `Vec`.
    pub fn memory_bytes(&self) -> usize {
        match &self.data {
            RepackedData::Q4K(v) => std::mem::size_of_val(v.as_slice()),
            RepackedData::Q6K(v) => std::mem::size_of_val(v.as_slice()),
            RepackedData::Q8_0(v) => std::mem::size_of_val(v.as_slice()),
            RepackedData::Q4_0(v) => std::mem::size_of_val(v.as_slice()),
            RepackedData::Q5_0(v) => std::mem::size_of_val(v.as_slice()),
            RepackedData::Iq4Nl(v) => std::mem::size_of_val(v.as_slice()),
            RepackedData::Q4K8(v) => std::mem::size_of_val(v.as_slice()),
            RepackedData::Q6K8(v) => std::mem::size_of_val(v.as_slice()),
            RepackedData::Q8_0_8(v) => std::mem::size_of_val(v.as_slice()),
            RepackedData::Q4_0_8(v) => std::mem::size_of_val(v.as_slice()),
            RepackedData::Q5_0_8(v) => std::mem::size_of_val(v.as_slice()),
            RepackedData::Iq4Nl8(v) => std::mem::size_of_val(v.as_slice()),
        }
    }
}

fn repack_layer(l: &LayerWeights<'_>, width: RepackWidth) -> Result<RepackedLayerWeights> {
    let qkv = if let Some(fused) =
        RepackedMatrix::from_fused_with_width(&[&l.attn_q, &l.attn_k, &l.attn_v], width)?
    {
        RepackedQkv::FusedQkv(fused)
    } else if let (Some(qk), Some(v)) = (
        RepackedMatrix::from_fused_with_width(&[&l.attn_q, &l.attn_k], width)?,
        RepackedMatrix::from_view_with_width(&l.attn_v, width)?,
    ) {
        RepackedQkv::FusedQkSplitV { qk, v }
    } else {
        RepackedQkv::Split {
            q: RepackedMatrix::from_view_with_width(&l.attn_q, width)?,
            k: RepackedMatrix::from_view_with_width(&l.attn_k, width)?,
            v: RepackedMatrix::from_view_with_width(&l.attn_v, width)?,
        }
    };

    let ffn_gate_up = RepackedMatrix::from_fused_with_width(&[&l.ffn_gate, &l.ffn_up], width)?;
    let (ffn_gate, ffn_up) = if ffn_gate_up.is_some() {
        (None, None)
    } else {
        (
            RepackedMatrix::from_view_with_width(&l.ffn_gate, width)?,
            RepackedMatrix::from_view_with_width(&l.ffn_up, width)?,
        )
    };

    Ok(RepackedLayerWeights {
        qkv,
        attn_out: RepackedMatrix::from_view_with_width(&l.attn_out, width)?,
        ffn_gate_up,
        ffn_gate,
        ffn_up,
        ffn_down: RepackedMatrix::from_view_with_width(&l.ffn_down, width)?,
    })
}

impl RepackedWeights {
    /// Repack toàn bộ layer và `output` (`lm_head`) theo chiều rộng `RepackWidth::Auto`.
    pub fn from_weights(w: &Weights<'_>) -> Result<Self> {
        Self::from_weights_with_width(w, RepackWidth::Auto)
    }

    /// Repack toàn bộ layer và `output` (`lm_head`) với chiều rộng tile chỉ định (đa luồng, 0 `unsafe`).
    pub fn from_weights_with_width(w: &Weights<'_>, width: RepackWidth) -> Result<Self> {
        let n_layers = w.layers.len();
        let n_workers = repack_worker_count().min(n_layers);
        let layers = if n_workers > 1 && n_layers >= 2 {
            let per_worker = n_layers.div_ceil(n_workers);
            let mut results: Vec<Option<Result<RepackedLayerWeights>>> =
                (0..n_layers).map(|_| None).collect();
            let all_layers = &w.layers;
            std::thread::scope(|scope| {
                for (chunk_idx, chunk) in results.chunks_mut(per_worker).enumerate() {
                    let base = chunk_idx * per_worker;
                    scope.spawn(move || {
                        for (local_i, slot) in chunk.iter_mut().enumerate() {
                            *slot = Some(repack_layer(&all_layers[base + local_i], width));
                        }
                    });
                }
            });
            let mut collected = Vec::with_capacity(n_layers);
            for slot in results {
                collected.push(slot.expect("layer slot đã gán đủ")?);
            }
            collected
        } else {
            let mut collected = Vec::with_capacity(n_layers);
            for l in &w.layers {
                collected.push(repack_layer(l, width)?);
            }
            collected
        };
        let output = RepackedMatrix::from_view_with_width(&w.output, width)?;
        Ok(Self { layers, output })
    }

    /// Tổng số byte RAM dùng cho trọng số repacked.
    pub fn memory_bytes(&self) -> usize {
        let mut total = self.output.as_ref().map_or(0, |m| m.memory_bytes());
        for l in &self.layers {
            total += match &l.qkv {
                RepackedQkv::FusedQkv(m) => m.memory_bytes(),
                RepackedQkv::FusedQkSplitV { qk, v } => qk.memory_bytes() + v.memory_bytes(),
                RepackedQkv::Split { q, k, v } => {
                    q.as_ref().map_or(0, |m| m.memory_bytes())
                        + k.as_ref().map_or(0, |m| m.memory_bytes())
                        + v.as_ref().map_or(0, |m| m.memory_bytes())
                }
            };
            total += l.attn_out.as_ref().map_or(0, |m| m.memory_bytes());
            total += l.ffn_gate_up.as_ref().map_or(0, |m| m.memory_bytes());
            total += l.ffn_gate.as_ref().map_or(0, |m| m.memory_bytes());
            total += l.ffn_up.as_ref().map_or(0, |m| m.memory_bytes());
            total += l.ffn_down.as_ref().map_or(0, |m| m.memory_bytes());
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_view_rejects_truncated_data_without_panic() {
        let dims = [4usize, 32usize];
        let short = [0u8; 32];
        let view = TensorView::with_name(&short, &dims, GgmlType::Q8_0, "trunc.weight");
        let err = RepackedMatrix::from_view(&view).unwrap_err();
        assert!(matches!(err, AppError::ShapeMismatch { .. }));
    }
}
