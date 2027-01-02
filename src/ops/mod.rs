//! Các phép toán lõi: nhân ma trận, chuẩn hoá, RoPE, softmax, kích hoạt.
//!
//! Mọi hàm nhận slice và **không cấp phát** trong đường nóng, trừ những hàm có
//! hậu tố `_alloc` được ghi rõ (dùng cho test hoặc tensor nhỏ).

pub mod flash_attn;
pub mod kquants;
pub mod matmul;
pub mod matvec;
pub mod norm;
pub mod quant;
pub mod rope;
pub mod silu;
pub mod simd;
pub mod softmax;

pub use flash_attn::{
    flash_attention_decode, flash_attention_decode_paged, flash_attention_decode_with_pool,
    flash_attention_prefill, flash_attention_prefill_paged, FLASH_BK,
};

pub use kquants::{
    dequantize_row_q4_k, dequantize_row_q6_k, quantize_row_q4_k, quantize_row_q6_k,
    quantize_row_q8_k, BlockQ8_K, Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, QK_K,
};
pub use matmul::{
    matmul_pair_with, matmul_qkv_with, matmul_repacked_pair_with, matmul_repacked_qkv_with,
    matmul_repacked_with, matmul_with, pack_q8_panel_16, pack_q8k_panel_16, MatmulScratch,
    DEFAULT_PREFILL_BATCH, MAX_PREFILL_BATCH, PREFILL_BATCH_MIN_TOKENS,
};
pub use matvec::{
    dot_row, matvec, matvec_alloc, matvec_pair_with, matvec_qkv_with,
    matvec_repacked_pair_prequant_with, matvec_repacked_pair_with, matvec_repacked_prequant_with,
    matvec_repacked_qkv_prequant_with, matvec_repacked_qkv_with, matvec_repacked_with, matvec_with,
    QuantScratch,
};
pub use norm::{add_inplace, rmsnorm, rmsnorm_quantize_q8_0, rmsnorm_quantize_q8_k};
pub use quant::{
    dequantize_row_iq4_nl, dequantize_row_q4_0, dequantize_row_q5_0, dequantize_row_q8_0,
    quantize_row_iq4_nl, quantize_row_q4_0, quantize_row_q5_0, quantize_row_q8_0,
    quantize_row_q8_0_disk, BlockQ8_0, IQ4_NL_BLOCK_BYTES, KVALUES_IQ4NL, Q4_0_BLOCK_BYTES,
    Q5_0_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK,
};
pub use rope::{
    apply_rope_cached, apply_rope_cached_with_layout, fill_rope_tables, fill_rope_tables_signed,
    rope_inplace, rope_inplace_with_layout, rope_tables, RopeLayout,
};
pub use silu::{silu, swiglu, swiglu_quantize_q8_0, swiglu_quantize_q8_k};
pub use simd::{KernelKind, KernelTable};
pub use softmax::softmax_inplace;
