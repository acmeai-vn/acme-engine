//! Bảng hàm kernel SIMD & phát hiện tập lệnh lúc chạy (`docs/B-v1-spec.md §7`, `B-v2-spec.md §9.2`).

pub mod scalar;

#[cfg(target_arch = "x86_64")]
pub mod avx2;

#[cfg(target_arch = "x86_64")]
pub mod avx512;

#[cfg(target_arch = "aarch64")]
pub mod neon;

use crate::error::{AppError, Result};
use crate::model::repack::{
    RepackedQ4KBlock4, RepackedQ4KBlock8, RepackedQ4_0Block4, RepackedQ4_0Block8,
    RepackedQ5_0Block4, RepackedQ5_0Block8, RepackedQ6KBlock4, RepackedQ6KBlock8,
    RepackedQ8_0Block4, RepackedQ8_0Block8,
};
use crate::ops::kquants::BlockQ8_K;
use crate::ops::quant::BlockQ8_0;

/// Tên biến môi trường cho phép ghi đè kernel để debug / đối chiếu.
pub const ENV_KERNEL: &str = "MM_KERNEL";

/// Kiểu kernel SIMD.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KernelKind {
    #[default]
    Auto,
    Scalar,
    Avx2,
    Avx512,
    Neon,
}

impl KernelKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "scalar" => Some(Self::Scalar),
            "avx2" => Some(Self::Avx2),
            "avx512" | "avx-512" => Some(Self::Avx512),
            "neon" => Some(Self::Neon),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Scalar => "scalar",
            Self::Avx2 => "avx2",
            Self::Avx512 => "avx512",
            Self::Neon => "neon",
        }
    }

    /// Đọc `MM_KERNEL` từ môi trường nếu có.
    pub fn from_env() -> Result<Option<Self>> {
        match std::env::var(ENV_KERNEL) {
            Ok(v) if !v.trim().is_empty() => Self::parse(&v).map(Some).ok_or_else(|| {
                AppError::InvalidInput(format!(
                    "{ENV_KERNEL}={v:?} không hợp lệ (chọn: auto | scalar | avx2 | avx512 | neon)"
                ))
            }),
            _ => Ok(None),
        }
    }
}

/// Con trỏ hàm GEMM cho tile 4 hàng trên panel 16-token.
pub type GemmTile4Fn<B> = fn(&[B], &[i32], &[f32], &[i32], usize, usize, &mut [f32]);
/// Con trỏ hàm GEMM đa tile (`n_tiles` tile × 4 hàng) giữ panel trong L1D.
pub type GemmMultiTile4Fn<B> = fn(&[B], &[i32], &[f32], &[i32], usize, usize, usize, &mut [f32]);
/// Con trỏ hàm GEMM cho tile 8 hàng trên panel 16-token (chỉ ghi `valid_rows <= 8` hàng hợp lệ).
pub type GemmTile8Fn<B> = fn(&[B], &[i32], &[f32], &[i32], usize, usize, usize, &mut [f32]);

/// Bảng con trỏ hàm cho các phép tích vô hướng trong đường nóng.
#[derive(Clone, Copy)]
pub struct KernelTable {
    pub kind: KernelKind,
    pub dot_f32: fn(&[f32], &[f32]) -> f32,
    pub dot_f32_bytes: fn(&[u8], &[f32]) -> f32,
    pub dot_f16: fn(&[u8], &[f32]) -> f32,
    pub dot_q8_q8: fn(&[u8], &[BlockQ8_0]) -> f32,
    pub dot_q4_q8: fn(&[u8], &[BlockQ8_0]) -> f32,
    pub dot_q5_0_q8: fn(&[u8], &[BlockQ8_0]) -> f32,
    pub dot_iq4_nl_q8: fn(&[u8], &[BlockQ8_0]) -> f32,
    pub dot_q4_k_q8_k: fn(&[u8], &[BlockQ8_K]) -> f32,
    pub dot_q6_k_q8_k: fn(&[u8], &[BlockQ8_K]) -> f32,
    pub dot_i8_i8: fn(&[i8], &[i8]) -> i32,
    pub dot_f16_x4: fn(&[u8], [&[f32]; 4]) -> [f32; 4],
    pub dot_q8_q8_x4: fn(&[u8], [&[BlockQ8_0]; 4]) -> [f32; 4],
    pub dot_q4_q8_x4: fn(&[u8], [&[BlockQ8_0]; 4]) -> [f32; 4],
    pub dot_q5_0_q8_x4: fn(&[u8], [&[BlockQ8_0]; 4]) -> [f32; 4],
    pub dot_iq4_nl_q8_x4: fn(&[u8], [&[BlockQ8_0]; 4]) -> [f32; 4],
    pub dot_q4_k_q8_k_x4: fn(&[u8], [&[BlockQ8_K]; 4]) -> [f32; 4],
    pub dot_q6_k_q8_k_x4: fn(&[u8], [&[BlockQ8_K]; 4]) -> [f32; 4],
    pub axpy_f32: fn(&mut [f32], f32, &[f32]),
    pub axpy_f16: fn(&mut [f32], f32, &[u8]),
    pub axpy_i8: fn(&mut [f32], f32, &[i8]),
    pub cvt_f16_to_f32: fn(&[u8], &mut [f32]),
    pub gemv_4rows_f16: fn([&[u8]; 4], &[f32]) -> [f32; 4],
    pub gemv_4rows_q4k: fn(&[RepackedQ4KBlock4], &[BlockQ8_K]) -> [f32; 4],
    pub gemv_4rows_q6k: fn(&[RepackedQ6KBlock4], &[BlockQ8_K]) -> [f32; 4],
    pub gemv_4rows_q8_0: fn(&[RepackedQ8_0Block4], &[BlockQ8_0]) -> [f32; 4],
    pub gemv_4rows_q4_0: fn(&[RepackedQ4_0Block4], &[BlockQ8_0]) -> [f32; 4],
    pub gemv_4rows_q5_0: fn(&[RepackedQ5_0Block4], &[BlockQ8_0]) -> [f32; 4],
    pub gemv_4rows_iq4_nl: fn(&[RepackedQ4_0Block4], &[BlockQ8_0]) -> [f32; 4],
    pub gemm_tile4_q4k: GemmTile4Fn<RepackedQ4KBlock4>,
    pub gemm_tile4_q6k: GemmTile4Fn<RepackedQ6KBlock4>,
    pub gemm_tile4_q8_0: GemmTile4Fn<RepackedQ8_0Block4>,
    pub gemm_tile4_q4_0: GemmTile4Fn<RepackedQ4_0Block4>,
    pub gemm_tile4_q5_0: GemmTile4Fn<RepackedQ5_0Block4>,
    pub gemm_tile4_iq4_nl: GemmTile4Fn<RepackedQ4_0Block4>,
    pub gemm_mtile4_q4k: GemmMultiTile4Fn<RepackedQ4KBlock4>,
    pub gemm_mtile4_q6k: GemmMultiTile4Fn<RepackedQ6KBlock4>,
    pub gemm_mtile4_q8_0: GemmMultiTile4Fn<RepackedQ8_0Block4>,
    pub gemm_mtile4_q4_0: GemmMultiTile4Fn<RepackedQ4_0Block4>,
    pub gemm_mtile4_q5_0: GemmMultiTile4Fn<RepackedQ5_0Block4>,
    pub gemm_mtile4_iq4_nl: GemmMultiTile4Fn<RepackedQ4_0Block4>,
    pub gemv_8rows_q4k: fn(&[RepackedQ4KBlock8], &[BlockQ8_K]) -> [f32; 8],
    pub gemv_8rows_q6k: fn(&[RepackedQ6KBlock8], &[BlockQ8_K]) -> [f32; 8],
    pub gemv_8rows_q8_0: fn(&[RepackedQ8_0Block8], &[BlockQ8_0]) -> [f32; 8],
    pub gemv_8rows_q4_0: fn(&[RepackedQ4_0Block8], &[BlockQ8_0]) -> [f32; 8],
    pub gemv_8rows_q5_0: fn(&[RepackedQ5_0Block8], &[BlockQ8_0]) -> [f32; 8],
    pub gemv_8rows_iq4_nl: fn(&[RepackedQ4_0Block8], &[BlockQ8_0]) -> [f32; 8],
    pub gemm_tile8_q4k: GemmTile8Fn<RepackedQ4KBlock8>,
    pub gemm_tile8_q6k: GemmTile8Fn<RepackedQ6KBlock8>,
    pub gemm_tile8_q8_0: GemmTile8Fn<RepackedQ8_0Block8>,
    pub gemm_tile8_q4_0: GemmTile8Fn<RepackedQ4_0Block8>,
    pub gemm_tile8_q5_0: GemmTile8Fn<RepackedQ5_0Block8>,
    pub gemm_tile8_iq4_nl: GemmTile8Fn<RepackedQ4_0Block8>,
}

impl std::fmt::Debug for KernelTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KernelTable")
            .field("kind", &self.kind)
            .finish()
    }
}

impl KernelTable {
    /// Tạo bảng kernel `scalar` thuần.
    pub const fn scalar() -> Self {
        Self {
            kind: KernelKind::Scalar,
            dot_f32: scalar::dot_f32,
            dot_f32_bytes: scalar::dot_f32_bytes,
            dot_f16: scalar::dot_f16,
            dot_q8_q8: scalar::dot_q8_q8,
            dot_q4_q8: scalar::dot_q4_q8,
            dot_q5_0_q8: scalar::dot_q5_0_q8,
            dot_iq4_nl_q8: scalar::dot_iq4_nl_q8,
            dot_q4_k_q8_k: scalar::dot_q4_k_q8_k,
            dot_q6_k_q8_k: scalar::dot_q6_k_q8_k,
            dot_i8_i8: scalar::dot_i8_i8,
            dot_f16_x4: scalar::dot_f16_x4,
            dot_q8_q8_x4: scalar::dot_q8_q8_x4,
            dot_q4_q8_x4: scalar::dot_q4_q8_x4,
            dot_q5_0_q8_x4: scalar::dot_q5_0_q8_x4,
            dot_iq4_nl_q8_x4: scalar::dot_iq4_nl_q8_x4,
            dot_q4_k_q8_k_x4: scalar::dot_q4_k_q8_k_x4,
            dot_q6_k_q8_k_x4: scalar::dot_q6_k_q8_k_x4,
            axpy_f32: scalar::axpy_f32,
            axpy_f16: scalar::axpy_f16,
            axpy_i8: scalar::axpy_i8,
            cvt_f16_to_f32: scalar::cvt_f16_to_f32,
            gemv_4rows_f16: scalar::gemv_4rows_f16,
            gemv_4rows_q4k: scalar::gemv_4rows_q4k,
            gemv_4rows_q6k: scalar::gemv_4rows_q6k,
            gemv_4rows_q8_0: scalar::gemv_4rows_q8_0,
            gemv_4rows_q4_0: scalar::gemv_4rows_q4_0,
            gemv_4rows_q5_0: scalar::gemv_4rows_q5_0,
            gemv_4rows_iq4_nl: scalar::gemv_4rows_iq4_nl,
            gemm_tile4_q4k: scalar::gemm_tile4_q4k,
            gemm_tile4_q6k: scalar::gemm_tile4_q6k,
            gemm_tile4_q8_0: scalar::gemm_tile4_q8_0,
            gemm_tile4_q4_0: scalar::gemm_tile4_q4_0,
            gemm_tile4_q5_0: scalar::gemm_tile4_q5_0,
            gemm_tile4_iq4_nl: scalar::gemm_tile4_iq4_nl,
            gemm_mtile4_q4k: scalar::gemm_mtile4_q4k,
            gemm_mtile4_q6k: scalar::gemm_mtile4_q6k,
            gemm_mtile4_q8_0: scalar::gemm_mtile4_q8_0,
            gemm_mtile4_q4_0: scalar::gemm_mtile4_q4_0,
            gemm_mtile4_q5_0: scalar::gemm_mtile4_q5_0,
            gemm_mtile4_iq4_nl: scalar::gemm_mtile4_iq4_nl,
            gemv_8rows_q4k: scalar::gemv_8rows_q4k,
            gemv_8rows_q6k: scalar::gemv_8rows_q6k,
            gemv_8rows_q8_0: scalar::gemv_8rows_q8_0,
            gemv_8rows_q4_0: scalar::gemv_8rows_q4_0,
            gemv_8rows_q5_0: scalar::gemv_8rows_q5_0,
            gemv_8rows_iq4_nl: scalar::gemv_8rows_iq4_nl,
            gemm_tile8_q4k: scalar::gemm_tile8_q4k,
            gemm_tile8_q6k: scalar::gemm_tile8_q6k,
            gemm_tile8_q8_0: scalar::gemm_tile8_q8_0,
            gemm_tile8_q4_0: scalar::gemm_tile8_q4_0,
            gemm_tile8_q5_0: scalar::gemm_tile8_q5_0,
            gemm_tile8_iq4_nl: scalar::gemm_tile8_iq4_nl,
        }
    }

    /// Kiểm tra CPU có đủ `avx2 + fma + f16c` hay không.
    pub fn has_avx2_fma_f16c() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// Kiểm tra CPU có đủ `avx512f + avx512bw + avx512vl + fma + f16c` hay không.
    pub fn has_avx512() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("fma")
                && std::arch::is_x86_feature_detected!("f16c")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// Kiểm tra có hỗ trợ `NEON` (`aarch64`).
    pub fn has_neon() -> bool {
        cfg!(target_arch = "aarch64")
    }

    #[cfg(target_arch = "x86_64")]
    const fn avx2_table() -> Self {
        Self {
            kind: KernelKind::Avx2,
            dot_f32: avx2::dot_f32,
            dot_f32_bytes: avx2::dot_f32_bytes,
            dot_f16: avx2::dot_f16,
            dot_q8_q8: avx2::dot_q8_q8,
            dot_q4_q8: avx2::dot_q4_q8,
            dot_q5_0_q8: avx2::dot_q5_0_q8,
            dot_iq4_nl_q8: avx2::dot_iq4_nl_q8,
            dot_q4_k_q8_k: avx2::dot_q4_k_q8_k,
            dot_q6_k_q8_k: avx2::dot_q6_k_q8_k,
            dot_i8_i8: avx2::dot_i8_i8,
            dot_f16_x4: avx2::dot_f16_x4,
            dot_q8_q8_x4: avx2::dot_q8_q8_x4,
            dot_q4_q8_x4: avx2::dot_q4_q8_x4,
            dot_q5_0_q8_x4: avx2::dot_q5_0_q8_x4,
            dot_iq4_nl_q8_x4: avx2::dot_iq4_nl_q8_x4,
            dot_q4_k_q8_k_x4: avx2::dot_q4_k_q8_k_x4,
            dot_q6_k_q8_k_x4: avx2::dot_q6_k_q8_k_x4,
            axpy_f32: avx2::axpy_f32,
            axpy_f16: avx2::axpy_f16,
            axpy_i8: avx2::axpy_i8,
            cvt_f16_to_f32: avx2::cvt_f16_to_f32,
            gemv_4rows_f16: avx2::gemv_4rows_f16,
            gemv_4rows_q4k: avx2::gemv_4rows_q4k,
            gemv_4rows_q6k: avx2::gemv_4rows_q6k,
            gemv_4rows_q8_0: avx2::gemv_4rows_q8_0,
            gemv_4rows_q4_0: avx2::gemv_4rows_q4_0,
            gemv_4rows_q5_0: avx2::gemv_4rows_q5_0,
            gemv_4rows_iq4_nl: avx2::gemv_4rows_iq4_nl,
            gemm_tile4_q4k: avx2::gemm_tile4_q4k,
            gemm_tile4_q6k: avx2::gemm_tile4_q6k,
            gemm_tile4_q8_0: avx2::gemm_tile4_q8_0,
            gemm_tile4_q4_0: avx2::gemm_tile4_q4_0,
            gemm_tile4_q5_0: avx2::gemm_tile4_q5_0,
            gemm_tile4_iq4_nl: avx2::gemm_tile4_iq4_nl,
            gemm_mtile4_q4k: avx2::gemm_mtile4_q4k,
            gemm_mtile4_q6k: avx2::gemm_mtile4_q6k,
            gemm_mtile4_q8_0: avx2::gemm_mtile4_q8_0,
            gemm_mtile4_q4_0: avx2::gemm_mtile4_q4_0,
            gemm_mtile4_q5_0: avx2::gemm_mtile4_q5_0,
            gemm_mtile4_iq4_nl: avx2::gemm_mtile4_iq4_nl,
            gemv_8rows_q4k: avx2::gemv_8rows_q4k,
            gemv_8rows_q6k: avx2::gemv_8rows_q6k,
            gemv_8rows_q8_0: avx2::gemv_8rows_q8_0,
            gemv_8rows_q4_0: avx2::gemv_8rows_q4_0,
            gemv_8rows_q5_0: avx2::gemv_8rows_q5_0,
            gemv_8rows_iq4_nl: avx2::gemv_8rows_iq4_nl,
            gemm_tile8_q4k: avx2::gemm_tile8_q4k,
            gemm_tile8_q6k: avx2::gemm_tile8_q6k,
            gemm_tile8_q8_0: avx2::gemm_tile8_q8_0,
            gemm_tile8_q4_0: avx2::gemm_tile8_q4_0,
            gemm_tile8_q5_0: avx2::gemm_tile8_q5_0,
            gemm_tile8_iq4_nl: avx2::gemm_tile8_iq4_nl,
        }
    }

    #[cfg(target_arch = "x86_64")]
    const fn avx512_table() -> Self {
        Self {
            kind: KernelKind::Avx512,
            dot_f32: avx512::dot_f32,
            dot_f32_bytes: avx512::dot_f32_bytes,
            dot_f16: avx512::dot_f16,
            dot_q8_q8: avx512::dot_q8_q8,
            dot_q4_q8: avx512::dot_q4_q8,
            dot_q5_0_q8: avx512::dot_q5_0_q8,
            dot_iq4_nl_q8: avx512::dot_iq4_nl_q8,
            dot_q4_k_q8_k: avx512::dot_q4_k_q8_k,
            dot_q6_k_q8_k: avx512::dot_q6_k_q8_k,
            dot_i8_i8: avx512::dot_i8_i8,
            dot_f16_x4: avx512::dot_f16_x4,
            dot_q8_q8_x4: avx512::dot_q8_q8_x4,
            dot_q4_q8_x4: avx512::dot_q4_q8_x4,
            dot_q5_0_q8_x4: avx512::dot_q5_0_q8_x4,
            dot_iq4_nl_q8_x4: avx512::dot_iq4_nl_q8_x4,
            dot_q4_k_q8_k_x4: avx512::dot_q4_k_q8_k_x4,
            dot_q6_k_q8_k_x4: avx512::dot_q6_k_q8_k_x4,
            axpy_f32: avx512::axpy_f32,
            axpy_f16: avx512::axpy_f16,
            axpy_i8: avx512::axpy_i8,
            cvt_f16_to_f32: avx512::cvt_f16_to_f32,
            gemv_4rows_f16: avx512::gemv_4rows_f16,
            gemv_4rows_q4k: avx512::gemv_4rows_q4k,
            gemv_4rows_q6k: avx512::gemv_4rows_q6k,
            gemv_4rows_q8_0: avx512::gemv_4rows_q8_0,
            gemv_4rows_q4_0: avx512::gemv_4rows_q4_0,
            gemv_4rows_q5_0: avx512::gemv_4rows_q5_0,
            gemv_4rows_iq4_nl: avx512::gemv_4rows_iq4_nl,
            gemm_tile4_q4k: avx512::gemm_tile4_q4k,
            gemm_tile4_q6k: avx512::gemm_tile4_q6k,
            gemm_tile4_q8_0: avx512::gemm_tile4_q8_0,
            gemm_tile4_q4_0: avx512::gemm_tile4_q4_0,
            gemm_tile4_q5_0: avx512::gemm_tile4_q5_0,
            gemm_tile4_iq4_nl: avx512::gemm_tile4_iq4_nl,
            gemm_mtile4_q4k: avx512::gemm_mtile4_q4k,
            gemm_mtile4_q6k: avx512::gemm_mtile4_q6k,
            gemm_mtile4_q8_0: avx512::gemm_mtile4_q8_0,
            gemm_mtile4_q4_0: avx512::gemm_mtile4_q4_0,
            gemm_mtile4_q5_0: avx512::gemm_mtile4_q5_0,
            gemm_mtile4_iq4_nl: avx512::gemm_mtile4_iq4_nl,
            gemv_8rows_q4k: avx512::gemv_8rows_q4k,
            gemv_8rows_q6k: avx512::gemv_8rows_q6k,
            gemv_8rows_q8_0: avx512::gemv_8rows_q8_0,
            gemv_8rows_q4_0: avx512::gemv_8rows_q4_0,
            gemv_8rows_q5_0: avx512::gemv_8rows_q5_0,
            gemv_8rows_iq4_nl: avx512::gemv_8rows_iq4_nl,
            gemm_tile8_q4k: avx512::gemm_tile8_q4k,
            gemm_tile8_q6k: avx512::gemm_tile8_q6k,
            gemm_tile8_q8_0: avx512::gemm_tile8_q8_0,
            gemm_tile8_q4_0: avx512::gemm_tile8_q4_0,
            gemm_tile8_q5_0: avx512::gemm_tile8_q5_0,
            gemm_tile8_iq4_nl: avx512::gemm_tile8_iq4_nl,
        }
    }

    #[cfg(target_arch = "aarch64")]
    const fn neon_table() -> Self {
        Self {
            kind: KernelKind::Neon,
            dot_f32: neon::dot_f32,
            dot_f32_bytes: neon::dot_f32_bytes,
            dot_f16: neon::dot_f16,
            dot_q8_q8: neon::dot_q8_q8,
            dot_q4_q8: neon::dot_q4_q8,
            dot_q5_0_q8: neon::dot_q5_0_q8,
            dot_iq4_nl_q8: neon::dot_iq4_nl_q8,
            dot_q4_k_q8_k: neon::dot_q4_k_q8_k,
            dot_q6_k_q8_k: neon::dot_q6_k_q8_k,
            dot_i8_i8: neon::dot_i8_i8,
            dot_f16_x4: neon::dot_f16_x4,
            dot_q8_q8_x4: neon::dot_q8_q8_x4,
            dot_q4_q8_x4: neon::dot_q4_q8_x4,
            dot_q5_0_q8_x4: neon::dot_q5_0_q8_x4,
            dot_iq4_nl_q8_x4: neon::dot_iq4_nl_q8_x4,
            dot_q4_k_q8_k_x4: neon::dot_q4_k_q8_k_x4,
            dot_q6_k_q8_k_x4: neon::dot_q6_k_q8_k_x4,
            axpy_f32: neon::axpy_f32,
            axpy_f16: neon::axpy_f16,
            axpy_i8: neon::axpy_i8,
            cvt_f16_to_f32: neon::cvt_f16_to_f32,
            gemv_4rows_f16: neon::gemv_4rows_f16,
            gemv_4rows_q4k: neon::gemv_4rows_q4k,
            gemv_4rows_q6k: neon::gemv_4rows_q6k,
            gemv_4rows_q8_0: neon::gemv_4rows_q8_0,
            gemv_4rows_q4_0: neon::gemv_4rows_q4_0,
            gemv_4rows_q5_0: neon::gemv_4rows_q5_0,
            gemv_4rows_iq4_nl: neon::gemv_4rows_iq4_nl,
            gemm_tile4_q4k: neon::gemm_tile4_q4k,
            gemm_tile4_q6k: neon::gemm_tile4_q6k,
            gemm_tile4_q8_0: neon::gemm_tile4_q8_0,
            gemm_tile4_q4_0: neon::gemm_tile4_q4_0,
            gemm_tile4_q5_0: neon::gemm_tile4_q5_0,
            gemm_tile4_iq4_nl: neon::gemm_tile4_iq4_nl,
            gemm_mtile4_q4k: neon::gemm_mtile4_q4k,
            gemm_mtile4_q6k: neon::gemm_mtile4_q6k,
            gemm_mtile4_q8_0: neon::gemm_mtile4_q8_0,
            gemm_mtile4_q4_0: neon::gemm_mtile4_q4_0,
            gemm_mtile4_q5_0: neon::gemm_mtile4_q5_0,
            gemm_mtile4_iq4_nl: neon::gemm_mtile4_iq4_nl,
            gemv_8rows_q4k: neon::gemv_8rows_q4k,
            gemv_8rows_q6k: neon::gemv_8rows_q6k,
            gemv_8rows_q8_0: neon::gemv_8rows_q8_0,
            gemv_8rows_q4_0: neon::gemv_8rows_q4_0,
            gemv_8rows_q5_0: neon::gemv_8rows_q5_0,
            gemv_8rows_iq4_nl: neon::gemv_8rows_iq4_nl,
            gemm_tile8_q4k: neon::gemm_tile8_q4k,
            gemm_tile8_q6k: neon::gemm_tile8_q6k,
            gemm_tile8_q8_0: neon::gemm_tile8_q8_0,
            gemm_tile8_q4_0: neon::gemm_tile8_q4_0,
            gemm_tile8_q5_0: neon::gemm_tile8_q5_0,
            gemm_tile8_iq4_nl: neon::gemm_tile8_iq4_nl,
        }
    }

    /// Tự chọn kernel tốt nhất mà CPU hiện tại hỗ trợ.
    pub fn auto_detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if Self::has_avx512() {
                return Self::avx512_table();
            }
            if Self::has_avx2_fma_f16c() {
                return Self::avx2_table();
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            return Self::neon_table();
        }
        #[allow(unreachable_code)]
        Self::scalar()
    }

    /// Chọn kernel cụ thể; trả `AppError::Unsupported` nếu CPU không hỗ trợ.
    pub fn new(kind: KernelKind) -> Result<Self> {
        match kind {
            KernelKind::Auto => Ok(Self::auto_detect()),
            KernelKind::Scalar => Ok(Self::scalar()),
            KernelKind::Avx2 => {
                #[cfg(target_arch = "x86_64")]
                {
                    if Self::has_avx2_fma_f16c() {
                        return Ok(Self::avx2_table());
                    }
                }
                Err(AppError::Unsupported(
                    "CPU hiện tại không hỗ trợ đủ AVX2 + FMA + F16C (--kernel avx2)".into(),
                ))
            }
            KernelKind::Avx512 => {
                #[cfg(target_arch = "x86_64")]
                {
                    if Self::has_avx512() {
                        return Ok(Self::avx512_table());
                    }
                }
                Err(AppError::Unsupported(
                    "CPU hiện tại không hỗ trợ đủ AVX-512 F/BW/VL + FMA + F16C (--kernel avx512)"
                        .into(),
                ))
            }
            KernelKind::Neon => {
                #[cfg(target_arch = "aarch64")]
                {
                    return Ok(Self::neon_table());
                }
                #[allow(unreachable_code)]
                Err(AppError::Unsupported(
                    "kiến trúc hiện tại không hỗ trợ NEON (--kernel neon)".into(),
                ))
            }
        }
    }

    /// Kết hợp cờ CLI (`None` hoặc `Auto` nhường cho `MM_KERNEL`, sau đó mới `Auto`).
    pub fn resolve(cli: Option<KernelKind>) -> Result<Self> {
        let kind = match cli {
            Some(KernelKind::Auto) | None => KernelKind::from_env()?.unwrap_or(KernelKind::Auto),
            Some(explicit) => explicit,
        };
        Self::new(kind)
    }
}

/// Lượng tử hoá nhanh 1 khối `Q8_K` (256 pt), tự chọn `avx512`/`avx2` bit-exact với `scalar`.
#[inline]
pub fn quantize_block_q8_k_fast(src: &[f32; 256]) -> BlockQ8_K {
    #[cfg(target_arch = "x86_64")]
    {
        if KernelTable::has_avx512() {
            return avx512::quantize_block_q8_k(src);
        }
        if KernelTable::has_avx2_fma_f16c() {
            return avx2::quantize_block_q8_k(src);
        }
    }
    scalar::quantize_block_q8_k(src)
}

/// Lượng tử hoá nhanh 1 khối `Q8_0` (32 pt), tự chọn `avx512`/`avx2` bit-exact với `scalar`.
#[inline]
pub fn quantize_block_q8_0_fast(src: &[f32; 32]) -> BlockQ8_0 {
    #[cfg(target_arch = "x86_64")]
    {
        if KernelTable::has_avx512() {
            return avx512::quantize_block_q8_0(src);
        }
        if KernelTable::has_avx2_fma_f16c() {
            return avx2::quantize_block_q8_0(src);
        }
    }
    scalar::quantize_block_q8_0(src)
}

/// Nhân RMSNorm theo phần tử `(x[i] as f64 * inv) as f32 * w[i]` dùng `avx512`/`avx2` bit-exact.
#[inline]
pub fn rmsnorm_scale_slice(x: &[f32], w: &[f32], inv: f64, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if KernelTable::has_avx512() {
            avx512::rmsnorm_scale_slice(x, w, inv, out);
            return;
        }
        if KernelTable::has_avx2_fma_f16c() {
            avx2::rmsnorm_scale_slice(x, w, inv, out);
            return;
        }
    }
    scalar::rmsnorm_scale_slice(x, w, inv, out);
}

/// Tính `out[i] = silu(gate[i]) * up[i]` trên toàn mảng bằng SIMD (`avx512`/`avx2`).
#[inline]
pub fn swiglu_slice(gate: &[f32], up: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if KernelTable::has_avx512() {
            avx512::swiglu_slice(gate, up, out);
            return;
        }
        if KernelTable::has_avx2_fma_f16c() {
            avx2::swiglu_slice(gate, up, out);
            return;
        }
    }
    scalar::swiglu_slice(gate, up, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::kquants::{
        quantize_row_q4_k, quantize_row_q6_k, quantize_row_q8_k, Q4_K_BLOCK_BYTES,
        Q6_K_BLOCK_BYTES, QK_K,
    };
    use crate::ops::quant::{
        quantize_row_q4_0, quantize_row_q8_0, quantize_row_q8_0_disk, Q4_0_BLOCK_BYTES,
        Q8_0_BLOCK_BYTES, QK,
    };

    #[test]
    fn kquant_and_i8_kernels_match_scalar() {
        let scalar = KernelTable::scalar();
        let mut tables: Vec<KernelTable> = Vec::new();
        #[cfg(target_arch = "x86_64")]
        {
            if KernelTable::has_avx2_fma_f16c() {
                tables.push(KernelTable::new(KernelKind::Avx2).unwrap());
            }
            if KernelTable::has_avx512() {
                tables.push(KernelTable::new(KernelKind::Avx512).unwrap());
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            tables.push(KernelTable::new(KernelKind::Neon).unwrap());
        }

        let n = 512usize;
        let mut w = vec![0.0f32; n];
        let mut x = vec![0.0f32; n];
        for i in 0..n {
            w[i] = ((i as f32) * 0.137).sin() * 2.2 - ((i as f32) * 0.031).cos();
            x[i] = ((i as f32) * 0.271).cos() * 1.4;
        }

        let mut x_q8 = vec![BlockQ8_0::default(); n / QK];
        quantize_row_q8_0(&x, &mut x_q8).unwrap();
        let mut x_q8k = vec![BlockQ8_K::default(); n / QK_K];
        quantize_row_q8_k(&x, &mut x_q8k).unwrap();

        let mut q8_bytes = vec![0u8; (n / QK) * Q8_0_BLOCK_BYTES];
        quantize_row_q8_0_disk(&w, &mut q8_bytes).unwrap();
        let mut q4_bytes = vec![0u8; (n / QK) * Q4_0_BLOCK_BYTES];
        quantize_row_q4_0(&w, &mut q4_bytes).unwrap();
        let mut q4k_bytes = vec![0u8; (n / QK_K) * Q4_K_BLOCK_BYTES];
        quantize_row_q4_k(&w, &mut q4k_bytes).unwrap();
        let mut q6k_bytes = vec![0u8; (n / QK_K) * Q6_K_BLOCK_BYTES];
        quantize_row_q6_k(&w, &mut q6k_bytes).unwrap();

        let mut f16_bytes = vec![0u8; n * std::mem::size_of::<u16>()];
        for (i, &val) in w.iter().enumerate() {
            let bits = half::f16::from_f32(val).to_le_bytes();
            f16_bytes[i * 2] = bits[0];
            f16_bytes[i * 2 + 1] = bits[1];
        }
        let x1: Vec<f32> = x.iter().map(|v| v * 0.75 + 0.1).collect();
        let x2: Vec<f32> = x.iter().map(|v| -v * 0.5).collect();
        let x3: Vec<f32> = x.iter().map(|v| v * 1.25 - 0.05).collect();
        let cols_f16 = [&x[..], &x1[..], &x2[..], &x3[..]];
        let ref_f16_x4 = (scalar.dot_f16_x4)(&f16_bytes, cols_f16);

        let ref_q8 = (scalar.dot_q8_q8)(&q8_bytes, &x_q8);
        let ref_q4 = (scalar.dot_q4_q8)(&q4_bytes, &x_q8);
        let ref_q4k = (scalar.dot_q4_k_q8_k)(&q4k_bytes, &x_q8k);
        let ref_q6k = (scalar.dot_q6_k_q8_k)(&q6k_bytes, &x_q8k);

        let i8_a: Vec<i8> = (0..80i32).map(|k| ((k * 7) % 200 - 100) as i8).collect();
        let i8_b: Vec<i8> = (0..80i32).map(|k| ((k * 13) % 255 - 127) as i8).collect();
        let ref_i8 = (scalar.dot_i8_i8)(&i8_a, &i8_b);

        for kt in tables {
            let k = kt.kind.name();
            assert!(
                ((kt.dot_q8_q8)(&q8_bytes, &x_q8) - ref_q8).abs() < 1e-4,
                "{k} q8"
            );
            assert!(
                ((kt.dot_q4_q8)(&q4_bytes, &x_q8) - ref_q4).abs() < 1e-4,
                "{k} q4"
            );
            assert!(
                ((kt.dot_q4_k_q8_k)(&q4k_bytes, &x_q8k) - ref_q4k).abs() < 1e-4,
                "{k} q4_k"
            );
            assert!(
                ((kt.dot_q6_k_q8_k)(&q6k_bytes, &x_q8k) - ref_q6k).abs() < 1e-4,
                "{k} q6_k"
            );
            assert_eq!((kt.dot_i8_i8)(&i8_a, &i8_b), ref_i8, "{k} i8_i8");

            let cols_q8 = [&x_q8[..], &x_q8[..], &x_q8[..], &x_q8[..]];
            let cols_q8k = [&x_q8k[..], &x_q8k[..], &x_q8k[..], &x_q8k[..]];
            for (c, v) in (kt.dot_f16_x4)(&f16_bytes, cols_f16).iter().enumerate() {
                assert!((v - ref_f16_x4[c]).abs() < 1e-4, "{k} f16_x4[{c}]");
            }
            for v in (kt.dot_q8_q8_x4)(&q8_bytes, cols_q8) {
                assert!((v - ref_q8).abs() < 1e-4, "{k} q8_x4");
            }
            for v in (kt.dot_q4_q8_x4)(&q4_bytes, cols_q8) {
                assert!((v - ref_q4).abs() < 1e-4, "{k} q4_x4");
            }
            for v in (kt.dot_q4_k_q8_k_x4)(&q4k_bytes, cols_q8k) {
                assert!((v - ref_q4k).abs() < 1e-4, "{k} q4k_x4");
            }
            for v in (kt.dot_q6_k_q8_k_x4)(&q6k_bytes, cols_q8k) {
                assert!((v - ref_q6k).abs() < 1e-4, "{k} q6k_x4");
            }
        }
    }
}
