#include "common.cuh"

// ---------------------------------------------------------------------------
// Dot-product helpers for GPU-padded block formats x Q8_1 (40 B / 32 elems)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float dot_blk_q4_0_q8_1(const uint8_t* bp, const uint32_t* xq) {
    const float d_w = acme_f16_bits_to_f32(acme_rd_u16_le(bp));
    const float d_x = __uint_as_float(xq[0]);
    const uint8_t* qs = bp + 2u;
    int acc = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t w4 = acme_rd_u32_le(qs + k * 4);
        const int lo = acme_pack_i8x4(
            static_cast<int>((w4 >> 0u) & 0x0Fu) - 8,
            static_cast<int>((w4 >> 8u) & 0x0Fu) - 8,
            static_cast<int>((w4 >> 16u) & 0x0Fu) - 8,
            static_cast<int>((w4 >> 24u) & 0x0Fu) - 8
        );
        const int hi = acme_pack_i8x4(
            static_cast<int>((w4 >> 4u) & 0x0Fu) - 8,
            static_cast<int>((w4 >> 12u) & 0x0Fu) - 8,
            static_cast<int>((w4 >> 20u) & 0x0Fu) - 8,
            static_cast<int>((w4 >> 28u) & 0x0Fu) - 8
        );
        acc = acme_dp4a(lo, static_cast<int>(xq[2 + k]), acc);
        acc = acme_dp4a(hi, static_cast<int>(xq[6 + k]), acc);
    }
    return (d_w * d_x) * static_cast<float>(acc);
}

__device__ __forceinline__ float dot_blk_q8_0_q8_1(const uint8_t* bp, const uint32_t* xq) {
    const float d_w = acme_f16_bits_to_f32(acme_rd_u16_le(bp));
    const float d_x = __uint_as_float(xq[0]);
    const uint8_t* qs = bp + 2u;
    int acc = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int w4 = static_cast<int>(acme_rd_u32_le(qs + k * 4));
        acc = acme_dp4a(w4, static_cast<int>(xq[2 + k]), acc);
    }
    return (d_w * d_x) * static_cast<float>(acc);
}

__device__ __forceinline__ float dot_blk_q5_0_q8_1(const uint8_t* bp, const uint32_t* xq) {
    const float d_w = acme_f16_bits_to_f32(acme_rd_u16_le(bp));
    const float d_x = __uint_as_float(xq[0]);
    const uint32_t qh = acme_rd_u32_le(bp + 2u);
    const uint8_t* qs = bp + 6u;
    int acc = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t w4 = acme_rd_u32_le(qs + k * 4);
        const uint32_t b_lo = static_cast<uint32_t>(k * 4);
        const uint32_t b_hi = b_lo + 16u;
        const int lo = acme_pack_i8x4(
            static_cast<int>(((w4 >> 0u) & 0x0Fu) | (((qh >> (b_lo + 0u)) & 1u) << 4u)) - 16,
            static_cast<int>(((w4 >> 8u) & 0x0Fu) | (((qh >> (b_lo + 1u)) & 1u) << 4u)) - 16,
            static_cast<int>(((w4 >> 16u) & 0x0Fu) | (((qh >> (b_lo + 2u)) & 1u) << 4u)) - 16,
            static_cast<int>(((w4 >> 24u) & 0x0Fu) | (((qh >> (b_lo + 3u)) & 1u) << 4u)) - 16
        );
        const int hi = acme_pack_i8x4(
            static_cast<int>(((w4 >> 4u) & 0x0Fu) | (((qh >> (b_hi + 0u)) & 1u) << 4u)) - 16,
            static_cast<int>(((w4 >> 12u) & 0x0Fu) | (((qh >> (b_hi + 1u)) & 1u) << 4u)) - 16,
            static_cast<int>(((w4 >> 20u) & 0x0Fu) | (((qh >> (b_hi + 2u)) & 1u) << 4u)) - 16,
            static_cast<int>(((w4 >> 28u) & 0x0Fu) | (((qh >> (b_hi + 3u)) & 1u) << 4u)) - 16
        );
        acc = acme_dp4a(lo, static_cast<int>(xq[2 + k]), acc);
        acc = acme_dp4a(hi, static_cast<int>(xq[6 + k]), acc);
    }
    return (d_w * d_x) * static_cast<float>(acc);
}

__device__ __forceinline__ float dot_blk_iq4_nl_q8_1(const uint8_t* bp, const uint32_t* xq) {
    const float d_w = acme_f16_bits_to_f32(acme_rd_u16_le(bp));
    const float d_x = __uint_as_float(xq[0]);
    const uint8_t* qs = bp + 2u;
    int acc = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t w4 = acme_rd_u32_le(qs + k * 4);
        const int lo = acme_pack_i8x4(
            ACME_IQ4_LUT[(w4 >> 0u) & 0x0Fu],
            ACME_IQ4_LUT[(w4 >> 8u) & 0x0Fu],
            ACME_IQ4_LUT[(w4 >> 16u) & 0x0Fu],
            ACME_IQ4_LUT[(w4 >> 24u) & 0x0Fu]
        );
        const int hi = acme_pack_i8x4(
            ACME_IQ4_LUT[(w4 >> 4u) & 0x0Fu],
            ACME_IQ4_LUT[(w4 >> 12u) & 0x0Fu],
            ACME_IQ4_LUT[(w4 >> 20u) & 0x0Fu],
            ACME_IQ4_LUT[(w4 >> 28u) & 0x0Fu]
        );
        acc = acme_dp4a(lo, static_cast<int>(xq[2 + k]), acc);
        acc = acme_dp4a(hi, static_cast<int>(xq[6 + k]), acc);
    }
    return (d_w * d_x) * static_cast<float>(acc);
}

__device__ __forceinline__ float dot_blk_q4_k_q8_1(const uint8_t* bp, const uint32_t* xq_sb) {
    const float d = acme_f16_bits_to_f32(acme_rd_u16_le(bp));
    const float dmin = acme_f16_bits_to_f32(acme_rd_u16_le(bp + 2u));
    const uint8_t* scales = bp + 4u;
    const uint8_t* qs = bp + 16u;
    float sum = 0.0f;
#pragma unroll
    for (uint32_t pair = 0u; pair < 4u; ++pair) {
        uint32_t sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
        acme_q4k_scale_min(pair * 2u + 0u, scales, &sc0, &m0);
        acme_q4k_scale_min(pair * 2u + 1u, scales, &sc1, &m1);
        const uint32_t* x0 = xq_sb + (pair * 2u + 0u) * ACME_Q8_1_WORDS;
        const uint32_t* x1 = xq_sb + (pair * 2u + 1u) * ACME_Q8_1_WORDS;
        const float dx0 = __uint_as_float(x0[0]);
        const float dx1 = __uint_as_float(x1[0]);
        const int bsum0 = acme_q8_1_bsum_lo(x0[1]) + acme_q8_1_bsum_hi(x0[1]);
        const int bsum1 = acme_q8_1_bsum_lo(x1[1]) + acme_q8_1_bsum_hi(x1[1]);
        int i0 = 0, i1 = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t w4 = acme_rd_u32_le(qs + pair * 32u + k * 4);
            i0 = acme_dp4a(static_cast<int>(w4 & 0x0F0F0F0Fu), static_cast<int>(x0[2 + k]), i0);
            i1 = acme_dp4a(static_cast<int>((w4 >> 4u) & 0x0F0F0F0Fu), static_cast<int>(x1[2 + k]), i1);
        }
        sum += dx0 * (d * static_cast<float>(sc0) * static_cast<float>(i0)
                    - dmin * static_cast<float>(m0) * static_cast<float>(bsum0));
        sum += dx1 * (d * static_cast<float>(sc1) * static_cast<float>(i1)
                    - dmin * static_cast<float>(m1) * static_cast<float>(bsum1));
    }
    return sum;
}

__device__ __forceinline__ float dot_blk_q6_k_q8_1(const uint8_t* bp, const uint32_t* xq_sb) {
    const uint8_t* ql = bp;
    const uint8_t* qh = bp + 128u;
    const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192u);
    const float d = acme_f16_bits_to_f32(acme_rd_u16_le(bp + 208u));
    float sum = 0.0f;
#pragma unroll
    for (uint32_t n_half = 0u; n_half < 2u; ++n_half) {
        const uint8_t* qlp = ql + n_half * 64u;
        const uint8_t* qhp = qh + n_half * 32u;
        const int8_t* scp = sc + n_half * 8u;
        const uint32_t* xbase = xq_sb + n_half * 4u * ACME_Q8_1_WORDS;
#pragma unroll
        for (uint32_t quad = 0u; quad < 4u; ++quad) {
            const uint32_t* xq = xbase + quad * ACME_Q8_1_WORDS;
            const float dx = __uint_as_float(xq[0]);
            const uint32_t ql_off = (quad & 1u) * 32u;
            const uint32_t ql_sh = (quad >= 2u) ? 4u : 0u;
            const uint32_t qh_sh = quad * 2u;
            int i_lo = 0, i_hi = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t ql4 = (acme_rd_u32_le(qlp + ql_off + k * 4) >> ql_sh) & 0x0F0F0F0Fu;
                const uint32_t qh4 = (acme_rd_u32_le(qhp + k * 4) >> qh_sh) & 0x03030303u;
                const int w4 = acme_pack_i8x4(
                    static_cast<int>(((ql4 >> 0u) & 0x0Fu) | (((qh4 >> 0u) & 3u) << 4u)) - 32,
                    static_cast<int>(((ql4 >> 8u) & 0x0Fu) | (((qh4 >> 8u) & 3u) << 4u)) - 32,
                    static_cast<int>(((ql4 >> 16u) & 0x0Fu) | (((qh4 >> 16u) & 3u) << 4u)) - 32,
                    static_cast<int>(((ql4 >> 24u) & 0x0Fu) | (((qh4 >> 24u) & 3u) << 4u)) - 32
                );
                i_lo = acme_dp4a(w4, static_cast<int>(xq[2 + k]), i_lo);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t ql4 = (acme_rd_u32_le(qlp + ql_off + 16 + k * 4) >> ql_sh) & 0x0F0F0F0Fu;
                const uint32_t qh4 = (acme_rd_u32_le(qhp + 16 + k * 4) >> qh_sh) & 0x03030303u;
                const int w4 = acme_pack_i8x4(
                    static_cast<int>(((ql4 >> 0u) & 0x0Fu) | (((qh4 >> 0u) & 3u) << 4u)) - 32,
                    static_cast<int>(((ql4 >> 8u) & 0x0Fu) | (((qh4 >> 8u) & 3u) << 4u)) - 32,
                    static_cast<int>(((ql4 >> 16u) & 0x0Fu) | (((qh4 >> 16u) & 3u) << 4u)) - 32,
                    static_cast<int>(((ql4 >> 24u) & 0x0Fu) | (((qh4 >> 24u) & 3u) << 4u)) - 32
                );
                i_hi = acme_dp4a(w4, static_cast<int>(xq[6 + k]), i_hi);
            }
            sum += d * dx * (static_cast<float>(scp[quad * 2u + 0u]) * static_cast<float>(i_lo)
                           + static_cast<float>(scp[quad * 2u + 1u]) * static_cast<float>(i_hi));
        }
    }
    return sum;
}

// ---------------------------------------------------------------------------
// Generic macro: Decode GEMV (B = 1, 4 warps/block = 4 rows/block)
// ---------------------------------------------------------------------------

#define DEFINE_MATVEC_Q(NAME, BLK_ELEMS, BLK_BYTES, DOT_FN) \
extern "C" __global__ void NAME( \
    const uint8_t* w, \
    const uint32_t* x_q8, \
    float* y_out, \
    uint32_t in_dim, \
    uint32_t out_dim, \
    uint32_t accum_y \
) { \
    const uint32_t warp = threadIdx.x >> 5u; \
    const uint32_t lane = threadIdx.x & 31u; \
    const uint32_t warps_per_blk = blockDim.x >> 5u; \
    const uint32_t row = blockIdx.x * warps_per_blk + warp; \
    if (row >= out_dim) return; \
    const uint32_t nb = in_dim / (BLK_ELEMS); \
    const uint32_t q8_per_blk = ((BLK_ELEMS) / 32u) * ACME_Q8_1_WORDS; \
    const uint8_t* wr = w + static_cast<size_t>(row) * nb * (BLK_BYTES); \
    float acc = 0.0f; \
    for (uint32_t b = lane; b < nb; b += 32u) { \
        acc += DOT_FN(wr + b * (BLK_BYTES), x_q8 + b * q8_per_blk); \
    } \
    acc = acme_warp_sum(acc); \
    if (lane == 0u) { \
        if (accum_y != 0u) y_out[row] += acc; \
        else y_out[row] = acc; \
    } \
}

DEFINE_MATVEC_Q(acme_matvec_q4_k_dp4a, 256u, 144u, dot_blk_q4_k_q8_1)
DEFINE_MATVEC_Q(acme_matvec_q6_k_dp4a, 256u, 212u, dot_blk_q6_k_q8_1)
DEFINE_MATVEC_Q(acme_matvec_q4_0_dp4a, 32u, 20u, dot_blk_q4_0_q8_1)
DEFINE_MATVEC_Q(acme_matvec_q8_0_dp4a, 32u, 36u, dot_blk_q8_0_q8_1)
DEFINE_MATVEC_Q(acme_matvec_q5_0_dp4a, 32u, 24u, dot_blk_q5_0_q8_1)
DEFINE_MATVEC_Q(acme_matvec_iq4_nl_dp4a, 32u, 20u, dot_blk_iq4_nl_q8_1)

extern "C" __global__ void acme_matvec_f16(
    const uint16_t* w,
    const float* x,
    float* y_out,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t accum_y
) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * (blockDim.x >> 5u) + warp;
    if (row >= out_dim) return;
    const uint16_t* wr = w + static_cast<size_t>(row) * in_dim;
    float acc = 0.0f;
    for (uint32_t c = lane; c < in_dim; c += 32u) {
        acc += acme_f16_bits_to_f32(wr[c]) * x[c];
    }
    acc = acme_warp_sum(acc);
    if (lane == 0u) {
        if (accum_y != 0u) y_out[row] += acc;
        else y_out[row] = acc;
    }
}

extern "C" __global__ void acme_matvec_f32(
    const float* w,
    const float* x,
    float* y_out,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t accum_y
) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * (blockDim.x >> 5u) + warp;
    if (row >= out_dim) return;
    const float* wr = w + static_cast<size_t>(row) * in_dim;
    float acc = 0.0f;
    for (uint32_t c = lane; c < in_dim; c += 32u) {
        acc += wr[c] * x[c];
    }
    acc = acme_warp_sum(acc);
    if (lane == 0u) {
        if (accum_y != 0u) y_out[row] += acc;
        else y_out[row] = acc;
    }
}

// ---------------------------------------------------------------------------
// Generic macro: Small-Batch Verify MMQ (2 <= B <= 9, weight loaded once per row)
// Flat scalar accumulators `acc0..acc8` avoid local-memory register spills.
// ---------------------------------------------------------------------------

#define DEFINE_MMQ_SMALL_Q(NAME, BLK_ELEMS, BLK_BYTES, DOT_FN) \
extern "C" __global__ void NAME( \
    const uint8_t* w, \
    const uint32_t* x_q8, \
    float* y_out, \
    uint32_t in_dim, \
    uint32_t out_dim, \
    uint32_t batch, \
    uint32_t accum_y \
) { \
    const uint32_t warp = threadIdx.x >> 5u; \
    const uint32_t lane = threadIdx.x & 31u; \
    const uint32_t row = blockIdx.x * (blockDim.x >> 5u) + warp; \
    if (row >= out_dim) return; \
    const uint32_t nb = in_dim / (BLK_ELEMS); \
    const uint32_t q8_per_blk = ((BLK_ELEMS) / 32u) * ACME_Q8_1_WORDS; \
    const size_t x_row_stride = static_cast<size_t>(nb) * q8_per_blk; \
    const uint8_t* wr = w + static_cast<size_t>(row) * nb * (BLK_BYTES); \
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f; \
    float a5 = 0.0f, a6 = 0.0f, a7 = 0.0f, a8 = 0.0f; \
    for (uint32_t b = lane; b < nb; b += 32u) { \
        const uint8_t* bp = wr + b * (BLK_BYTES); \
        const uint32_t* xb = x_q8 + b * q8_per_blk; \
        if (batch > 0u) a0 += DOT_FN(bp, xb + 0u * x_row_stride); \
        if (batch > 1u) a1 += DOT_FN(bp, xb + 1u * x_row_stride); \
        if (batch > 2u) a2 += DOT_FN(bp, xb + 2u * x_row_stride); \
        if (batch > 3u) a3 += DOT_FN(bp, xb + 3u * x_row_stride); \
        if (batch > 4u) a4 += DOT_FN(bp, xb + 4u * x_row_stride); \
        if (batch > 5u) a5 += DOT_FN(bp, xb + 5u * x_row_stride); \
        if (batch > 6u) a6 += DOT_FN(bp, xb + 6u * x_row_stride); \
        if (batch > 7u) a7 += DOT_FN(bp, xb + 7u * x_row_stride); \
        if (batch > 8u) a8 += DOT_FN(bp, xb + 8u * x_row_stride); \
    } \
    a0 = acme_warp_sum(a0); a1 = acme_warp_sum(a1); a2 = acme_warp_sum(a2); \
    a3 = acme_warp_sum(a3); a4 = acme_warp_sum(a4); a5 = acme_warp_sum(a5); \
    a6 = acme_warp_sum(a6); a7 = acme_warp_sum(a7); a8 = acme_warp_sum(a8); \
    if (lane == 0u) { \
        if (accum_y != 0u) { \
            if (batch > 0u) y_out[0u * out_dim + row] += a0; \
            if (batch > 1u) y_out[1u * out_dim + row] += a1; \
            if (batch > 2u) y_out[2u * out_dim + row] += a2; \
            if (batch > 3u) y_out[3u * out_dim + row] += a3; \
            if (batch > 4u) y_out[4u * out_dim + row] += a4; \
            if (batch > 5u) y_out[5u * out_dim + row] += a5; \
            if (batch > 6u) y_out[6u * out_dim + row] += a6; \
            if (batch > 7u) y_out[7u * out_dim + row] += a7; \
            if (batch > 8u) y_out[8u * out_dim + row] += a8; \
        } else { \
            if (batch > 0u) y_out[0u * out_dim + row] = a0; \
            if (batch > 1u) y_out[1u * out_dim + row] = a1; \
            if (batch > 2u) y_out[2u * out_dim + row] = a2; \
            if (batch > 3u) y_out[3u * out_dim + row] = a3; \
            if (batch > 4u) y_out[4u * out_dim + row] = a4; \
            if (batch > 5u) y_out[5u * out_dim + row] = a5; \
            if (batch > 6u) y_out[6u * out_dim + row] = a6; \
            if (batch > 7u) y_out[7u * out_dim + row] = a7; \
            if (batch > 8u) y_out[8u * out_dim + row] = a8; \
        } \
    } \
}

DEFINE_MMQ_SMALL_Q(acme_mmq_small_q4_k_dp4a, 256u, 144u, dot_blk_q4_k_q8_1)
DEFINE_MMQ_SMALL_Q(acme_mmq_small_q6_k_dp4a, 256u, 212u, dot_blk_q6_k_q8_1)
DEFINE_MMQ_SMALL_Q(acme_mmq_small_q4_0_dp4a, 32u, 20u, dot_blk_q4_0_q8_1)
DEFINE_MMQ_SMALL_Q(acme_mmq_small_q8_0_dp4a, 32u, 36u, dot_blk_q8_0_q8_1)
DEFINE_MMQ_SMALL_Q(acme_mmq_small_q5_0_dp4a, 32u, 24u, dot_blk_q5_0_q8_1)
DEFINE_MMQ_SMALL_Q(acme_mmq_small_iq4_nl_dp4a, 32u, 20u, dot_blk_iq4_nl_q8_1)

extern "C" __global__ void acme_mmq_small_f16(
    const uint16_t* w,
    const float* x,
    float* y_out,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t batch,
    uint32_t accum_y
) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * (blockDim.x >> 5u) + warp;
    if (row >= out_dim) return;
    const uint16_t* wr = w + static_cast<size_t>(row) * in_dim;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    float a5 = 0.0f, a6 = 0.0f, a7 = 0.0f, a8 = 0.0f;
    for (uint32_t c = lane; c < in_dim; c += 32u) {
        const float wv = acme_f16_bits_to_f32(wr[c]);
        if (batch > 0u) a0 += wv * x[0u * in_dim + c];
        if (batch > 1u) a1 += wv * x[1u * in_dim + c];
        if (batch > 2u) a2 += wv * x[2u * in_dim + c];
        if (batch > 3u) a3 += wv * x[3u * in_dim + c];
        if (batch > 4u) a4 += wv * x[4u * in_dim + c];
        if (batch > 5u) a5 += wv * x[5u * in_dim + c];
        if (batch > 6u) a6 += wv * x[6u * in_dim + c];
        if (batch > 7u) a7 += wv * x[7u * in_dim + c];
        if (batch > 8u) a8 += wv * x[8u * in_dim + c];
    }
    a0 = acme_warp_sum(a0); a1 = acme_warp_sum(a1); a2 = acme_warp_sum(a2);
    a3 = acme_warp_sum(a3); a4 = acme_warp_sum(a4); a5 = acme_warp_sum(a5);
    a6 = acme_warp_sum(a6); a7 = acme_warp_sum(a7); a8 = acme_warp_sum(a8);
    if (lane == 0u) {
        if (accum_y != 0u) {
            if (batch > 0u) y_out[0u * out_dim + row] += a0;
            if (batch > 1u) y_out[1u * out_dim + row] += a1;
            if (batch > 2u) y_out[2u * out_dim + row] += a2;
            if (batch > 3u) y_out[3u * out_dim + row] += a3;
            if (batch > 4u) y_out[4u * out_dim + row] += a4;
            if (batch > 5u) y_out[5u * out_dim + row] += a5;
            if (batch > 6u) y_out[6u * out_dim + row] += a6;
            if (batch > 7u) y_out[7u * out_dim + row] += a7;
            if (batch > 8u) y_out[8u * out_dim + row] += a8;
        } else {
            if (batch > 0u) y_out[0u * out_dim + row] = a0;
            if (batch > 1u) y_out[1u * out_dim + row] = a1;
            if (batch > 2u) y_out[2u * out_dim + row] = a2;
            if (batch > 3u) y_out[3u * out_dim + row] = a3;
            if (batch > 4u) y_out[4u * out_dim + row] = a4;
            if (batch > 5u) y_out[5u * out_dim + row] = a5;
            if (batch > 6u) y_out[6u * out_dim + row] = a6;
            if (batch > 7u) y_out[7u * out_dim + row] = a7;
            if (batch > 8u) y_out[8u * out_dim + row] = a8;
        }
    }
}

extern "C" __global__ void acme_mmq_small_f32(
    const float* w,
    const float* x,
    float* y_out,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t batch,
    uint32_t accum_y
) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * (blockDim.x >> 5u) + warp;
    if (row >= out_dim) return;
    const float* wr = w + static_cast<size_t>(row) * in_dim;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    float a5 = 0.0f, a6 = 0.0f, a7 = 0.0f, a8 = 0.0f;
    for (uint32_t c = lane; c < in_dim; c += 32u) {
        const float wv = wr[c];
        if (batch > 0u) a0 += wv * x[0u * in_dim + c];
        if (batch > 1u) a1 += wv * x[1u * in_dim + c];
        if (batch > 2u) a2 += wv * x[2u * in_dim + c];
        if (batch > 3u) a3 += wv * x[3u * in_dim + c];
        if (batch > 4u) a4 += wv * x[4u * in_dim + c];
        if (batch > 5u) a5 += wv * x[5u * in_dim + c];
        if (batch > 6u) a6 += wv * x[6u * in_dim + c];
        if (batch > 7u) a7 += wv * x[7u * in_dim + c];
        if (batch > 8u) a8 += wv * x[8u * in_dim + c];
    }
    a0 = acme_warp_sum(a0); a1 = acme_warp_sum(a1); a2 = acme_warp_sum(a2);
    a3 = acme_warp_sum(a3); a4 = acme_warp_sum(a4); a5 = acme_warp_sum(a5);
    a6 = acme_warp_sum(a6); a7 = acme_warp_sum(a7); a8 = acme_warp_sum(a8);
    if (lane == 0u) {
        if (accum_y != 0u) {
            if (batch > 0u) y_out[0u * out_dim + row] += a0;
            if (batch > 1u) y_out[1u * out_dim + row] += a1;
            if (batch > 2u) y_out[2u * out_dim + row] += a2;
            if (batch > 3u) y_out[3u * out_dim + row] += a3;
            if (batch > 4u) y_out[4u * out_dim + row] += a4;
            if (batch > 5u) y_out[5u * out_dim + row] += a5;
            if (batch > 6u) y_out[6u * out_dim + row] += a6;
            if (batch > 7u) y_out[7u * out_dim + row] += a7;
            if (batch > 8u) y_out[8u * out_dim + row] += a8;
        } else {
            if (batch > 0u) y_out[0u * out_dim + row] = a0;
            if (batch > 1u) y_out[1u * out_dim + row] = a1;
            if (batch > 2u) y_out[2u * out_dim + row] = a2;
            if (batch > 3u) y_out[3u * out_dim + row] = a3;
            if (batch > 4u) y_out[4u * out_dim + row] = a4;
            if (batch > 5u) y_out[5u * out_dim + row] = a5;
            if (batch > 6u) y_out[6u * out_dim + row] = a6;
            if (batch > 7u) y_out[7u * out_dim + row] = a7;
            if (batch > 8u) y_out[8u * out_dim + row] = a8;
        }
    }
}
