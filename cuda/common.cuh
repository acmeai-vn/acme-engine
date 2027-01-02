#ifndef ACME_CUDA_COMMON_CUH
#define ACME_CUDA_COMMON_CUH

#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

#define ACME_WARP_SIZE 32
#define ACME_FULL_WARP_MASK 0xffffffffu
#define ACME_Q8_1_WORDS 10
#define ACME_B_TILE 9

// KV cache type codes matching `KvType` mapping in `src/gpu_cuda/kv_cache.rs`.
#define ACME_KV_F32    0u
#define ACME_KV_F16    1u
#define ACME_KV_Q8     2u
#define ACME_KV_KVBITS 3u

// GGML type codes matching `src/gguf/types.rs`.
#define ACME_TY_F32    0u
#define ACME_TY_F16    1u
#define ACME_TY_Q4_0   2u
#define ACME_TY_Q8_0   8u
#define ACME_TY_Q5_0   6u
#define ACME_TY_Q4_K   12u
#define ACME_TY_Q6_K   14u
#define ACME_TY_IQ4_NL 20u

// Per-slot KV cache descriptor for batched multi-slot decode kernels (48 bytes).
struct AcmeSlotKvDesc {
    uint64_t k_buf;
    uint64_t v_buf;
    uint64_t k_scales;
    uint64_t v_scales;
    uint32_t pos;
    uint32_t n_ctx;
    uint32_t q8_group_size;
    uint32_t pad;
};
static_assert(sizeof(AcmeSlotKvDesc) == 48, "AcmeSlotKvDesc must be 48 bytes");

// Per-slot paged KV cache descriptor for PagedAttention batched decode (32 bytes).
// Physical KV pool layout is `[n_layers, num_blocks, 16, kv_width]` with `KV_BLOCK_SIZE = 16`.
#define ACME_KV_BLOCK_SIZE 16u
struct AcmePagedSlotDesc {
    uint64_t block_table_ptr;
    uint32_t pos;
    uint32_t num_blocks;
    uint32_t max_blocks;
    uint32_t q8_group_size;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(AcmePagedSlotDesc) == 32, "AcmePagedSlotDesc must be 32 bytes");

// IQ4_NL non-linear 16-centroid lookup table (matches `src/ops/quant.rs` & Vulkan shader).
__device__ __constant__ int8_t ACME_IQ4_LUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ float acme_f16_bits_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint16_t acme_f32_to_f16_bits(float v) {
    return __half_as_ushort(__float2half_rn(v));
}

__device__ __forceinline__ float2 acme_unpack_f16x2(uint32_t w) {
    union {
        uint32_t u32;
        __half2 h2;
    } cvt;
    cvt.u32 = w;
    return __half22float2(cvt.h2);
}

__device__ __forceinline__ uint32_t acme_pack_f16x2(float a, float b) {
    union {
        uint32_t u32;
        __half2 h2;
    } cvt;
    cvt.h2 = __floats2half2_rn(a, b);
    return cvt.u32;
}

__device__ __forceinline__ uint16_t acme_rd_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

__device__ __forceinline__ uint32_t acme_rd_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8u)
         | (static_cast<uint32_t>(p[2]) << 16u)
         | (static_cast<uint32_t>(p[3]) << 24u);
}

__device__ __forceinline__ int acme_pack_i8x4(int b0, int b1, int b2, int b3) {
    return (b0 & 0xFF)
         | ((b1 & 0xFF) << 8)
         | ((b2 & 0xFF) << 16)
         | ((b3 & 0xFF) << 24);
}

__device__ __forceinline__ int acme_dp4a(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t a0 = static_cast<int8_t>(a & 0xFF);
    const int8_t a1 = static_cast<int8_t>((a >> 8) & 0xFF);
    const int8_t a2 = static_cast<int8_t>((a >> 16) & 0xFF);
    const int8_t a3 = static_cast<int8_t>((a >> 24) & 0xFF);
    const int8_t b0 = static_cast<int8_t>(b & 0xFF);
    const int8_t b1 = static_cast<int8_t>((b >> 8) & 0xFF);
    const int8_t b2 = static_cast<int8_t>((b >> 16) & 0xFF);
    const int8_t b3 = static_cast<int8_t>((b >> 24) & 0xFF);
    return c + static_cast<int>(a0) * b0 + static_cast<int>(a1) * b1
             + static_cast<int>(a2) * b2 + static_cast<int>(a3) * b3;
#endif
}

__device__ __forceinline__ float acme_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(ACME_FULL_WARP_MASK, v, off);
    }
    return v;
}

__device__ __forceinline__ int acme_warp_sum_i32(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(ACME_FULL_WARP_MASK, v, off);
    }
    return v;
}

__device__ __forceinline__ float acme_warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(ACME_FULL_WARP_MASK, v, off));
    }
    return v;
}

__device__ __forceinline__ float acme_silu(float x) {
    if (x >= 0.0f) {
        const float e = expf(-x);
        return x / (1.0f + e);
    }
    const float e = expf(x);
    return (x * e) / (1.0f + e);
}

__device__ __forceinline__ int acme_round_away(float v) {
    return (v >= 0.0f) ? static_cast<int>(floorf(v + 0.5f))
                       : -static_cast<int>(floorf(-v + 0.5f));
}

__device__ __forceinline__ void acme_q4k_scale_min(
    uint32_t j,
    const uint8_t* scales,
    uint32_t* sc_out,
    uint32_t* m_out
) {
    if (j < 4u) {
        *sc_out = static_cast<uint32_t>(scales[j] & 63u);
        *m_out = static_cast<uint32_t>(scales[j + 4u] & 63u);
    } else {
        *sc_out = static_cast<uint32_t>((scales[j + 4u] & 0x0Fu) | ((scales[j - 4u] >> 6u) << 4u));
        *m_out = static_cast<uint32_t>((scales[j + 4u] >> 4u) | ((scales[j] >> 6u) << 4u));
    }
}

__device__ __forceinline__ void acme_q4k_scale_min_words(
    uint32_t j,
    uint32_t sw0,
    uint32_t sw1,
    uint32_t sw2,
    uint32_t* sc_out,
    uint32_t* m_out
) {
    if (j < 4u) {
        const uint32_t sh = j * 8u;
        *sc_out = (sw0 >> sh) & 63u;
        *m_out = (sw1 >> sh) & 63u;
    } else {
        const uint32_t sh = (j - 4u) * 8u;
        const uint32_t b_hi = (sw2 >> sh) & 0xFFu;
        const uint32_t b_lo0 = (sw0 >> sh) & 0xFFu;
        const uint32_t b_lo1 = (sw1 >> sh) & 0xFFu;
        *sc_out = (b_hi & 0x0Fu) | ((b_lo0 >> 6u) << 4u);
        *m_out = (b_hi >> 4u) | ((b_lo1 >> 6u) << 4u);
    }
}

__device__ __forceinline__ int acme_q8_1_bsum_lo(uint32_t bsum_word) {
    return static_cast<int>(static_cast<int16_t>(bsum_word & 0xFFFFu));
}

__device__ __forceinline__ int acme_q8_1_bsum_hi(uint32_t bsum_word) {
    return static_cast<int>(static_cast<int16_t>((bsum_word >> 16u) & 0xFFFFu));
}

// Dequantizes a single element `col` from a GPU-padded row byte pointer.
__device__ __forceinline__ float acme_dequant_elem(
    const uint8_t* row_ptr,
    uint32_t ty,
    uint32_t col
) {
    if (ty == ACME_TY_F32) {
        const float* p = reinterpret_cast<const float*>(row_ptr);
        return p[col];
    }
    if (ty == ACME_TY_F16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(row_ptr);
        return acme_f16_bits_to_f32(p[col]);
    }
    if (ty == ACME_TY_Q8_0) {
        const uint32_t blk = col >> 5u;
        const uint32_t i = col & 31u;
        const uint8_t* bp = row_ptr + blk * 36u;
        const float d = acme_f16_bits_to_f32(acme_rd_u16_le(bp));
        const int8_t q = static_cast<int8_t>(bp[2u + i]);
        return d * static_cast<float>(q);
    }
    if (ty == ACME_TY_Q4_0) {
        const uint32_t blk = col >> 5u;
        const uint32_t i = col & 31u;
        const uint8_t* bp = row_ptr + blk * 20u;
        const float d = acme_f16_bits_to_f32(acme_rd_u16_le(bp));
        const uint8_t byte = bp[2u + (i & 15u)];
        const int q = static_cast<int>((i < 16u) ? (byte & 0x0Fu) : (byte >> 4u)) - 8;
        return d * static_cast<float>(q);
    }
    if (ty == ACME_TY_IQ4_NL) {
        const uint32_t blk = col >> 5u;
        const uint32_t i = col & 31u;
        const uint8_t* bp = row_ptr + blk * 20u;
        const float d = acme_f16_bits_to_f32(acme_rd_u16_le(bp));
        const uint8_t byte = bp[2u + (i & 15u)];
        const uint32_t idx = (i < 16u) ? (byte & 0x0Fu) : (byte >> 4u);
        return d * static_cast<float>(ACME_IQ4_LUT[idx]);
    }
    if (ty == ACME_TY_Q5_0) {
        const uint32_t blk = col >> 5u;
        const uint32_t i = col & 31u;
        const uint8_t* bp = row_ptr + blk * 24u;
        const float d = acme_f16_bits_to_f32(acme_rd_u16_le(bp));
        const uint32_t qh = acme_rd_u32_le(bp + 2u);
        const uint8_t byte = bp[6u + (i & 15u)];
        const uint32_t lo = (i < 16u) ? (byte & 0x0Fu) : (byte >> 4u);
        const uint32_t hi = ((qh >> i) & 1u) << 4u;
        return d * static_cast<float>(static_cast<int>(lo | hi) - 16);
    }
    if (ty == ACME_TY_Q4_K) {
        const uint32_t sb = col >> 8u;
        const uint32_t r = col & 255u;
        const uint8_t* bp = row_ptr + sb * 144u;
        const float d = acme_f16_bits_to_f32(acme_rd_u16_le(bp));
        const float dmin = acme_f16_bits_to_f32(acme_rd_u16_le(bp + 2u));
        const uint8_t* scales = bp + 4u;
        const uint8_t* qs = bp + 16u;
        const uint32_t group64 = r >> 6u;
        const uint32_t in64 = r & 63u;
        const uint32_t is_hi = in64 >> 5u;
        const uint32_t l = in64 & 31u;
        const uint32_t j = group64 * 2u + is_hi;
        uint32_t sc = 0u, m = 0u;
        acme_q4k_scale_min(j, scales, &sc, &m);
        const uint8_t byte = qs[group64 * 32u + l];
        const int q = static_cast<int>(is_hi ? (byte >> 4u) : (byte & 0x0Fu));
        return d * static_cast<float>(sc) * static_cast<float>(q)
             - dmin * static_cast<float>(m);
    }
    if (ty == ACME_TY_Q6_K) {
        const uint32_t sb = col >> 8u;
        const uint32_t r = col & 255u;
        const uint8_t* bp = row_ptr + sb * 212u;
        const uint8_t* ql = bp;
        const uint8_t* qh = bp + 128u;
        const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192u);
        const float d = acme_f16_bits_to_f32(acme_rd_u16_le(bp + 208u));
        const uint32_t n_half = r >> 7u;
        const uint32_t in128 = r & 127u;
        const uint32_t quad = in128 >> 5u;
        const uint32_t l = in128 & 31u;
        const uint32_t is = l >> 4u;
        const uint8_t ql_b = ql[n_half * 64u + (quad & 1u) * 32u + l];
        const uint8_t qh_b = qh[n_half * 32u + l];
        const uint32_t lo = (quad < 2u) ? (ql_b & 0x0Fu) : (ql_b >> 4u);
        const uint32_t hi = ((qh_b >> (quad * 2u)) & 3u) << 4u;
        const int q = static_cast<int>(lo | hi) - 32;
        const int s = static_cast<int>(sc[n_half * 8u + quad * 2u + is]);
        return d * static_cast<float>(s) * static_cast<float>(q);
    }
    return 0.0f;
}

#endif
