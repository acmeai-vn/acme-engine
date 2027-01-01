#include "common.cuh"

// ---------------------------------------------------------------------------
// Aligned dot-product helpers for 32-elem GPU-padded block formats x Q8_1
// Every GPU-padded block is 4-byte aligned (20 B, 36 B, 24 B, 20 B).
// ---------------------------------------------------------------------------

__device__ __forceinline__ float dot_blk_q4_0_q8_1(const uint8_t* bp, const uint32_t* xq) {
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(bp);
    const float d_w = acme_f16_bits_to_f32(static_cast<uint16_t>(__ldg(&w32[0]) & 0xFFFFu));
    const float d_x = __uint_as_float(__ldg(&xq[0]));
    int acc = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t w4 = __funnelshift_r(__ldg(&w32[k]), __ldg(&w32[k + 1]), 16u);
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
        acc = acme_dp4a(lo, static_cast<int>(__ldg(&xq[2 + k])), acc);
        acc = acme_dp4a(hi, static_cast<int>(__ldg(&xq[6 + k])), acc);
    }
    return (d_w * d_x) * static_cast<float>(acc);
}

__device__ __forceinline__ float dot_blk_q8_0_q8_1(const uint8_t* bp, const uint32_t* xq) {
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(bp);
    const float d_w = acme_f16_bits_to_f32(static_cast<uint16_t>(__ldg(&w32[0]) & 0xFFFFu));
    const float d_x = __uint_as_float(__ldg(&xq[0]));
    int acc = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int w4 = static_cast<int>(__funnelshift_r(__ldg(&w32[k]), __ldg(&w32[k + 1]), 16u));
        acc = acme_dp4a(w4, static_cast<int>(__ldg(&xq[2 + k])), acc);
    }
    return (d_w * d_x) * static_cast<float>(acc);
}

__device__ __forceinline__ float dot_blk_q5_0_q8_1(const uint8_t* bp, const uint32_t* xq) {
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(bp);
    const float d_w = acme_f16_bits_to_f32(static_cast<uint16_t>(__ldg(&w32[0]) & 0xFFFFu));
    const float d_x = __uint_as_float(__ldg(&xq[0]));
    const uint32_t qh = __funnelshift_r(__ldg(&w32[0]), __ldg(&w32[1]), 16u);
    int acc = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t w4 = __funnelshift_r(__ldg(&w32[1 + k]), __ldg(&w32[2 + k]), 16u);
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
        acc = acme_dp4a(lo, static_cast<int>(__ldg(&xq[2 + k])), acc);
        acc = acme_dp4a(hi, static_cast<int>(__ldg(&xq[6 + k])), acc);
    }
    return (d_w * d_x) * static_cast<float>(acc);
}

__device__ __forceinline__ float dot_blk_iq4_nl_q8_1(const uint8_t* bp, const uint32_t* xq) {
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(bp);
    const float d_w = acme_f16_bits_to_f32(static_cast<uint16_t>(__ldg(&w32[0]) & 0xFFFFu));
    const float d_x = __uint_as_float(__ldg(&xq[0]));
    int acc = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t w4 = __funnelshift_r(__ldg(&w32[k]), __ldg(&w32[k + 1]), 16u);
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
        acc = acme_dp4a(lo, static_cast<int>(__ldg(&xq[2 + k])), acc);
        acc = acme_dp4a(hi, static_cast<int>(__ldg(&xq[6 + k])), acc);
    }
    return (d_w * d_x) * static_cast<float>(acc);
}

// ---------------------------------------------------------------------------
// 32/32-lane coalesced Q4_K / Q6_K Decode GEMV (B = 1)
// All 32 lanes cooperate on each super-block (144 B / 212 B) -> 100% active.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float q4k_lane_dot_tok(
    int q_lo,
    int q_hi,
    float ds0,
    float dm0,
    float ds1,
    float dm1,
    const uint32_t* x_sb,
    uint32_t pair,
    uint32_t k
) {
    const uint32_t* x0 = x_sb + (pair * 2u + 0u) * ACME_Q8_1_WORDS;
    const uint32_t* x1 = x_sb + (pair * 2u + 1u) * ACME_Q8_1_WORDS;
    const float dx0 = __uint_as_float(__ldg(&x0[0]));
    const float dx1 = __uint_as_float(__ldg(&x1[0]));
    const int i0 = acme_dp4a(q_lo, static_cast<int>(__ldg(&x0[2u + k])), 0);
    const int i1 = acme_dp4a(q_hi, static_cast<int>(__ldg(&x1[2u + k])), 0);
    float term = dx0 * ds0 * static_cast<float>(i0)
               + dx1 * ds1 * static_cast<float>(i1);
    if (k == 0u) {
        const uint32_t bw0 = __ldg(&x0[1]);
        const uint32_t bw1 = __ldg(&x1[1]);
        const int bsum0 = acme_q8_1_bsum_lo(bw0) + acme_q8_1_bsum_hi(bw0);
        const int bsum1 = acme_q8_1_bsum_lo(bw1) + acme_q8_1_bsum_hi(bw1);
        term -= dx0 * dm0 * static_cast<float>(bsum0);
        term -= dx1 * dm1 * static_cast<float>(bsum1);
    }
    return term;
}

__device__ __forceinline__ float q4k_sb_dot(
    const uint8_t* sbp,
    const uint32_t* x_sb,
    uint32_t lane,
    uint32_t pair,
    uint32_t k
) {
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(sbp));
    const float2 dd = acme_unpack_f16x2(hdr.x);
    uint32_t sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
    acme_q4k_scale_min_words(pair * 2u + 0u, hdr.y, hdr.z, hdr.w, &sc0, &m0);
    acme_q4k_scale_min_words(pair * 2u + 1u, hdr.y, hdr.z, hdr.w, &sc1, &m1);
    const uint32_t qs_w = __ldg(&(reinterpret_cast<const uint32_t*>(sbp))[4u + lane]);
    const int q_lo = static_cast<int>(qs_w & 0x0F0F0F0Fu);
    const int q_hi = static_cast<int>((qs_w >> 4u) & 0x0F0F0F0Fu);
    const float ds0 = dd.x * static_cast<float>(sc0);
    const float dm0 = dd.y * static_cast<float>(m0);
    const float ds1 = dd.x * static_cast<float>(sc1);
    const float dm1 = dd.y * static_cast<float>(m1);
    return q4k_lane_dot_tok(q_lo, q_hi, ds0, dm0, ds1, dm1, x_sb, pair, k);
}

__device__ __forceinline__ float q4k_row_dot(
    const uint8_t* wr,
    const uint32_t* xp,
    uint32_t nb,
    uint32_t lane
) {
    const uint32_t pair = lane >> 3u;
    const uint32_t k = lane & 7u;
    float acc = 0.0f;
    uint32_t sb = 0u;
    for (; sb + 4u <= nb; sb += 4u) {
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            acc += q4k_sb_dot(
                wr + static_cast<size_t>(sb + u) * 144u,
                xp + static_cast<size_t>(sb + u) * 80u,
                lane, pair, k
            );
        }
    }
    for (; sb < nb; ++sb) {
        acc += q4k_sb_dot(
            wr + static_cast<size_t>(sb) * 144u,
            xp + static_cast<size_t>(sb) * 80u,
            lane, pair, k
        );
    }
    return acme_warp_sum(acc);
}

// ---------------------------------------------------------------------------
// 8-lane uint4 (LDG.E.128) vectorized Q4_K Decode (2 rows/warp = 8 rows/block)
// Each group of 8 lanes owns 1 full 144 B super-block (4 groups/warp -> 4 SBs
// streamed in parallel per iteration), loading x_q8 once via 8 B uint2 reads
// and sharing it across both output rows in registers.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float q4k_sb_vec4_dot(
    const uint8_t* sbp,
    uint32_t sub_lane,
    uint32_t pair,
    float dx0,
    float dx1,
    float dx0_bs0,
    float dx1_bs1,
    uint2 xq0_a,
    uint2 xq0_b,
    uint2 xq1_a,
    uint2 xq1_b
) {
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(sbp));
    const float2 dd = acme_unpack_f16x2(hdr.x);
    uint32_t sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
    acme_q4k_scale_min_words(pair * 2u + 0u, hdr.y, hdr.z, hdr.w, &sc0, &m0);
    acme_q4k_scale_min_words(pair * 2u + 1u, hdr.y, hdr.z, hdr.w, &sc1, &m1);
    const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(sbp + 16u) + sub_lane);

    int i0 = acme_dp4a(static_cast<int>(qs4.x & 0x0F0F0F0Fu), static_cast<int>(xq0_a.x), 0);
    i0 = acme_dp4a(static_cast<int>(qs4.y & 0x0F0F0F0Fu), static_cast<int>(xq0_a.y), i0);
    i0 = acme_dp4a(static_cast<int>(qs4.z & 0x0F0F0F0Fu), static_cast<int>(xq0_b.x), i0);
    i0 = acme_dp4a(static_cast<int>(qs4.w & 0x0F0F0F0Fu), static_cast<int>(xq0_b.y), i0);

    int i1 = acme_dp4a(static_cast<int>((qs4.x >> 4u) & 0x0F0F0F0Fu), static_cast<int>(xq1_a.x), 0);
    i1 = acme_dp4a(static_cast<int>((qs4.y >> 4u) & 0x0F0F0F0Fu), static_cast<int>(xq1_a.y), i1);
    i1 = acme_dp4a(static_cast<int>((qs4.z >> 4u) & 0x0F0F0F0Fu), static_cast<int>(xq1_b.x), i1);
    i1 = acme_dp4a(static_cast<int>((qs4.w >> 4u) & 0x0F0F0F0Fu), static_cast<int>(xq1_b.y), i1);

    const float term = (dx0 * dd.x * static_cast<float>(sc0)) * static_cast<float>(i0)
                     + (dx1 * dd.x * static_cast<float>(sc1)) * static_cast<float>(i1);
    return term - (dd.y * static_cast<float>(m0)) * dx0_bs0
                - (dd.y * static_cast<float>(m1)) * dx1_bs1;
}

__device__ __forceinline__ float q4k_row1_dot_vec4(
    const uint8_t* wr,
    const uint32_t* xp,
    uint32_t nb,
    uint32_t lane
) {
    const uint32_t sb_lane = lane >> 3u;
    const uint32_t sub_lane = lane & 7u;
    const uint32_t pair = sub_lane >> 1u;
    const uint32_t half = sub_lane & 1u;
    const uint32_t k0 = half * 4u;
    float acc = 0.0f;
    for (uint32_t sb = sb_lane; sb < nb; sb += 4u) {
        const uint32_t* x_sb = xp + static_cast<size_t>(sb) * 80u;
        const uint32_t* x0 = x_sb + (pair * 2u + 0u) * ACME_Q8_1_WORDS;
        const uint32_t* x1 = x_sb + (pair * 2u + 1u) * ACME_Q8_1_WORDS;
        const uint2 h0 = __ldg(reinterpret_cast<const uint2*>(x0));
        const uint2 h1 = __ldg(reinterpret_cast<const uint2*>(x1));
        const float dx0 = __uint_as_float(h0.x);
        const float dx1 = __uint_as_float(h1.x);
        const float dx0_bs0 = (half == 0u)
            ? (dx0 * static_cast<float>(acme_q8_1_bsum_lo(h0.y) + acme_q8_1_bsum_hi(h0.y)))
            : 0.0f;
        const float dx1_bs1 = (half == 0u)
            ? (dx1 * static_cast<float>(acme_q8_1_bsum_lo(h1.y) + acme_q8_1_bsum_hi(h1.y)))
            : 0.0f;
        const uint2 xq0_a = __ldg(reinterpret_cast<const uint2*>(x0 + 2u + k0));
        const uint2 xq0_b = __ldg(reinterpret_cast<const uint2*>(x0 + 4u + k0));
        const uint2 xq1_a = __ldg(reinterpret_cast<const uint2*>(x1 + 2u + k0));
        const uint2 xq1_b = __ldg(reinterpret_cast<const uint2*>(x1 + 4u + k0));
        acc += q4k_sb_vec4_dot(
            wr + static_cast<size_t>(sb) * 144u,
            sub_lane, pair, dx0, dx1, dx0_bs0, dx1_bs1,
            xq0_a, xq0_b, xq1_a, xq1_b
        );
    }
    return acme_warp_sum(acc);
}

__device__ __forceinline__ void q4k_row2_dot_vec4(
    const uint8_t* wr0,
    const uint8_t* wr1,
    const uint32_t* xp,
    uint32_t nb,
    uint32_t lane,
    float* out0,
    float* out1
) {
    const uint32_t sb_lane = lane >> 3u;
    const uint32_t sub_lane = lane & 7u;
    const uint32_t pair = sub_lane >> 1u;
    const uint32_t half = sub_lane & 1u;
    const uint32_t k0 = half * 4u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t sb = sb_lane; sb < nb; sb += 4u) {
        const uint32_t* x_sb = xp + static_cast<size_t>(sb) * 80u;
        const uint32_t* x0 = x_sb + (pair * 2u + 0u) * ACME_Q8_1_WORDS;
        const uint32_t* x1 = x_sb + (pair * 2u + 1u) * ACME_Q8_1_WORDS;
        const uint2 h0 = __ldg(reinterpret_cast<const uint2*>(x0));
        const uint2 h1 = __ldg(reinterpret_cast<const uint2*>(x1));
        const float dx0 = __uint_as_float(h0.x);
        const float dx1 = __uint_as_float(h1.x);
        const float dx0_bs0 = (half == 0u)
            ? (dx0 * static_cast<float>(acme_q8_1_bsum_lo(h0.y) + acme_q8_1_bsum_hi(h0.y)))
            : 0.0f;
        const float dx1_bs1 = (half == 0u)
            ? (dx1 * static_cast<float>(acme_q8_1_bsum_lo(h1.y) + acme_q8_1_bsum_hi(h1.y)))
            : 0.0f;
        const uint2 xq0_a = __ldg(reinterpret_cast<const uint2*>(x0 + 2u + k0));
        const uint2 xq0_b = __ldg(reinterpret_cast<const uint2*>(x0 + 4u + k0));
        const uint2 xq1_a = __ldg(reinterpret_cast<const uint2*>(x1 + 2u + k0));
        const uint2 xq1_b = __ldg(reinterpret_cast<const uint2*>(x1 + 4u + k0));
        const size_t w_off = static_cast<size_t>(sb) * 144u;
        acc0 += q4k_sb_vec4_dot(
            wr0 + w_off, sub_lane, pair, dx0, dx1, dx0_bs0, dx1_bs1,
            xq0_a, xq0_b, xq1_a, xq1_b
        );
        acc1 += q4k_sb_vec4_dot(
            wr1 + w_off, sub_lane, pair, dx0, dx1, dx0_bs0, dx1_bs1,
            xq0_a, xq0_b, xq1_a, xq1_b
        );
    }
    *out0 = acme_warp_sum(acc0);
    *out1 = acme_warp_sum(acc1);
}

// High-occupancy 2 rows/warp (8 rows/block) uint4 (LDG.E.128) vectorized Q4_K decode GEMV.
extern "C" __global__ __launch_bounds__(128, 8) void acme_matvec_q4_k_dp4a(
    const uint8_t* w,
    const uint32_t* x_q8,
    float* y_out,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t accum_y
) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * (blockDim.x >> 5u) + warp) * 2u;
    if (row0 >= out_dim) return;
    const uint32_t nb = in_dim >> 8u;
    const size_t row_bytes = static_cast<size_t>(nb) * 144u;
    if (row0 + 1u < out_dim) {
        float a0 = 0.0f, a1 = 0.0f;
        q4k_row2_dot_vec4(
            w + static_cast<size_t>(row0) * row_bytes,
            w + static_cast<size_t>(row0 + 1u) * row_bytes,
            x_q8, nb, lane, &a0, &a1
        );
        if (lane == 0u) {
            if (accum_y != 0u) {
                y_out[row0] += a0;
                y_out[row0 + 1u] += a1;
            } else {
                y_out[row0] = a0;
                y_out[row0 + 1u] = a1;
            }
        }
    } else {
        const float a0 = q4k_row1_dot_vec4(
            w + static_cast<size_t>(row0) * row_bytes, x_q8, nb, lane
        );
        if (lane == 0u) {
            if (accum_y != 0u) y_out[row0] += a0;
            else y_out[row0] = a0;
        }
    }
}

// Coalesced Paired-Quadrant SWAR Q6_K (4-byte aligned uint32_t loads only; 212 % 8 == 4).
__device__ __forceinline__ float q6k_sb_dot(
    const uint8_t* sbp,
    const uint32_t* x_sb,
    uint32_t lane,
    uint32_t n_half,
    uint32_t q_odd,
    uint32_t k,
    uint32_t is,
    uint32_t sc_sh
) {
    const uint32_t* bp32 = reinterpret_cast<const uint32_t*>(sbp);
    const uint32_t ql_w = __ldg(&bp32[lane]);
    const uint32_t qh_s = __ldg(&bp32[32u + n_half * 8u + k]) >> (q_odd * 2u);
    const int u4_a = static_cast<int>((ql_w & 0x0F0F0F0Fu) | ((qh_s & 0x03030303u) << 4u));
    const int u4_b = static_cast<int>(((ql_w >> 4u) & 0x0F0F0F0Fu) | (qh_s & 0x30303030u));
    const int sc_a = static_cast<int>(static_cast<int8_t>((__ldg(&bp32[48u + n_half * 2u]) >> sc_sh) & 0xFFu));
    const int sc_b = static_cast<int>(static_cast<int8_t>((__ldg(&bp32[49u + n_half * 2u]) >> sc_sh) & 0xFFu));
    const float d = acme_f16_bits_to_f32(static_cast<uint16_t>(__ldg(&bp32[52]) & 0xFFFFu));

    const uint32_t* xq_a = x_sb + (n_half * 4u + q_odd) * ACME_Q8_1_WORDS;
    const uint32_t* xq_b = xq_a + 2u * ACME_Q8_1_WORDS;
    const float dxa = __uint_as_float(__ldg(&xq_a[0]));
    const float dxb = __uint_as_float(__ldg(&xq_b[0]));
    int ia = acme_dp4a(u4_a, static_cast<int>(__ldg(&xq_a[2u + k])), 0);
    int ib = acme_dp4a(u4_b, static_cast<int>(__ldg(&xq_b[2u + k])), 0);
    if ((k & 3u) == 0u) {
        const uint32_t bs_sh = is * 16u;
        const int bsa = static_cast<int>(static_cast<int16_t>((__ldg(&xq_a[1]) >> bs_sh) & 0xFFFFu));
        const int bsb = static_cast<int>(static_cast<int16_t>((__ldg(&xq_b[1]) >> bs_sh) & 0xFFFFu));
        ia -= 32 * bsa;
        ib -= 32 * bsb;
    }
    return d * (dxa * static_cast<float>(sc_a) * static_cast<float>(ia)
              + dxb * static_cast<float>(sc_b) * static_cast<float>(ib));
}

__device__ __forceinline__ float q6k_row_dot(
    const uint8_t* wr,
    const uint32_t* xp,
    uint32_t nb,
    uint32_t lane
) {
    const uint32_t n_half = lane >> 4u;
    const uint32_t q_odd = (lane >> 3u) & 1u;
    const uint32_t k = lane & 7u;
    const uint32_t is = k >> 2u;
    const uint32_t sc_sh = (q_odd * 2u + is) * 8u;
    float acc = 0.0f;
    uint32_t sb = 0u;
    for (; sb + 4u <= nb; sb += 4u) {
#pragma unroll
        for (uint32_t u = 0u; u < 4u; ++u) {
            acc += q6k_sb_dot(
                wr + static_cast<size_t>(sb + u) * 212u,
                xp + static_cast<size_t>(sb + u) * 80u,
                lane, n_half, q_odd, k, is, sc_sh
            );
        }
    }
    for (; sb < nb; ++sb) {
        acc += q6k_sb_dot(
            wr + static_cast<size_t>(sb) * 212u,
            xp + static_cast<size_t>(sb) * 80u,
            lane, n_half, q_odd, k, is, sc_sh
        );
    }
    return acme_warp_sum(acc);
}

// 2-row/warp Q6_K SWAR dot product (strictly 4-byte aligned uint32_t loads only; 212 % 8 == 4).
// Loads x_q8 once per super-block and shares it across both rows in registers.
__device__ __forceinline__ void q6k_row2_dot(
    const uint8_t* wr0,
    const uint8_t* wr1,
    const uint32_t* xp,
    uint32_t nb,
    uint32_t lane,
    float* out0,
    float* out1
) {
    const uint32_t n_half = lane >> 4u;
    const uint32_t q_odd = (lane >> 3u) & 1u;
    const uint32_t k = lane & 7u;
    const uint32_t is = k >> 2u;
    const uint32_t sc_sh = (q_odd * 2u + is) * 8u;
    const uint32_t bs_sh = is * 16u;
    const int bs_zero = ((k & 3u) == 0u) ? 1 : 0;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t sb = 0u; sb < nb; ++sb) {
        const uint32_t* x_sb = xp + static_cast<size_t>(sb) * 80u;
        const uint32_t* xq_a = x_sb + (n_half * 4u + q_odd) * ACME_Q8_1_WORDS;
        const uint32_t* xq_b = xq_a + 2u * ACME_Q8_1_WORDS;
        const float dxa = __uint_as_float(__ldg(&xq_a[0]));
        const float dxb = __uint_as_float(__ldg(&xq_b[0]));
        const int xqa = static_cast<int>(__ldg(&xq_a[2u + k]));
        const int xqb = static_cast<int>(__ldg(&xq_b[2u + k]));
        const int bsa_off = bs_zero
            ? (-32 * static_cast<int>(static_cast<int16_t>((__ldg(&xq_a[1]) >> bs_sh) & 0xFFFFu)))
            : 0;
        const int bsb_off = bs_zero
            ? (-32 * static_cast<int>(static_cast<int16_t>((__ldg(&xq_b[1]) >> bs_sh) & 0xFFFFu)))
            : 0;
        const size_t w_off = static_cast<size_t>(sb) * 212u;

        const uint32_t* bp0 = reinterpret_cast<const uint32_t*>(wr0 + w_off);
        const uint32_t ql0 = __ldg(&bp0[lane]);
        const uint32_t qh0 = __ldg(&bp0[32u + n_half * 8u + k]) >> (q_odd * 2u);
        const int u4a0 = static_cast<int>((ql0 & 0x0F0F0F0Fu) | ((qh0 & 0x03030303u) << 4u));
        const int u4b0 = static_cast<int>(((ql0 >> 4u) & 0x0F0F0F0Fu) | (qh0 & 0x30303030u));
        const int sca0 = static_cast<int>(static_cast<int8_t>((__ldg(&bp0[48u + n_half * 2u]) >> sc_sh) & 0xFFu));
        const int scb0 = static_cast<int>(static_cast<int8_t>((__ldg(&bp0[49u + n_half * 2u]) >> sc_sh) & 0xFFu));
        const float d0 = acme_f16_bits_to_f32(static_cast<uint16_t>(__ldg(&bp0[52]) & 0xFFFFu));
        acc0 += d0 * (dxa * static_cast<float>(sca0) * static_cast<float>(acme_dp4a(u4a0, xqa, bsa_off))
                    + dxb * static_cast<float>(scb0) * static_cast<float>(acme_dp4a(u4b0, xqb, bsb_off)));

        const uint32_t* bp1 = reinterpret_cast<const uint32_t*>(wr1 + w_off);
        const uint32_t ql1 = __ldg(&bp1[lane]);
        const uint32_t qh1 = __ldg(&bp1[32u + n_half * 8u + k]) >> (q_odd * 2u);
        const int u4a1 = static_cast<int>((ql1 & 0x0F0F0F0Fu) | ((qh1 & 0x03030303u) << 4u));
        const int u4b1 = static_cast<int>(((ql1 >> 4u) & 0x0F0F0F0Fu) | (qh1 & 0x30303030u));
        const int sca1 = static_cast<int>(static_cast<int8_t>((__ldg(&bp1[48u + n_half * 2u]) >> sc_sh) & 0xFFu));
        const int scb1 = static_cast<int>(static_cast<int8_t>((__ldg(&bp1[49u + n_half * 2u]) >> sc_sh) & 0xFFu));
        const float d1 = acme_f16_bits_to_f32(static_cast<uint16_t>(__ldg(&bp1[52]) & 0xFFFFu));
        acc1 += d1 * (dxa * static_cast<float>(sca1) * static_cast<float>(acme_dp4a(u4a1, xqa, bsa_off))
                    + dxb * static_cast<float>(scb1) * static_cast<float>(acme_dp4a(u4b1, xqb, bsb_off)));
    }
    *out0 = acme_warp_sum(acc0);
    *out1 = acme_warp_sum(acc1);
}

// Fused multi-projection decode GEMV (Q+K+V with optional Q6_K V, or Gate+Up in 1 launch).
// Runs 2 rows/warp (8 rows/block) with uint4-vectorized Q4_K and register-shared x_q8.
extern "C" __global__ __launch_bounds__(128, 8) void acme_matvec_q4_k_multi_dp4a(
    const uint8_t* w0,
    float* y0,
    uint32_t out0,
    const uint8_t* w1,
    float* y1,
    uint32_t out1,
    const uint8_t* w2,
    float* y2,
    uint32_t out2,
    const uint32_t* x_q8,
    uint32_t in_dim,
    uint32_t ty2
) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * (blockDim.x >> 5u) + warp) * 2u;
    const uint32_t total = out0 + out1 + out2;
    if (row0 >= total) return;
    const uint32_t nb = in_dim >> 8u;
    const size_t q4_rb = static_cast<size_t>(nb) * 144u;
    const size_t q6_rb = static_cast<size_t>(nb) * 212u;

    // Fast 2-row path when both rows belong to the same projection segment.
    if (row0 + 1u < out0) {
        float a0 = 0.0f, a1 = 0.0f;
        q4k_row2_dot_vec4(
            w0 + static_cast<size_t>(row0) * q4_rb,
            w0 + static_cast<size_t>(row0 + 1u) * q4_rb,
            x_q8, nb, lane, &a0, &a1
        );
        if (lane == 0u) {
            y0[row0] = a0;
            y0[row0 + 1u] = a1;
        }
        return;
    }
    if (row0 >= out0 && row0 + 1u < out0 + out1) {
        const uint32_t l0 = row0 - out0;
        float a0 = 0.0f, a1 = 0.0f;
        q4k_row2_dot_vec4(
            w1 + static_cast<size_t>(l0) * q4_rb,
            w1 + static_cast<size_t>(l0 + 1u) * q4_rb,
            x_q8, nb, lane, &a0, &a1
        );
        if (lane == 0u) {
            y1[l0] = a0;
            y1[l0 + 1u] = a1;
        }
        return;
    }
    if (row0 >= out0 + out1 && row0 + 1u < total) {
        const uint32_t l0 = row0 - out0 - out1;
        float a0 = 0.0f, a1 = 0.0f;
        if (ty2 == ACME_TY_Q6_K) {
            q6k_row2_dot(
                w2 + static_cast<size_t>(l0) * q6_rb,
                w2 + static_cast<size_t>(l0 + 1u) * q6_rb,
                x_q8, nb, lane, &a0, &a1
            );
        } else {
            q4k_row2_dot_vec4(
                w2 + static_cast<size_t>(l0) * q4_rb,
                w2 + static_cast<size_t>(l0 + 1u) * q4_rb,
                x_q8, nb, lane, &a0, &a1
            );
        }
        if (lane == 0u) {
            y2[l0] = a0;
            y2[l0 + 1u] = a1;
        }
        return;
    }

    // Per-row boundary fallback (odd segment lengths or trailing last row).
#pragma unroll
    for (uint32_t s = 0u; s < 2u; ++s) {
        const uint32_t row = row0 + s;
        if (row >= total) break;
        float acc = 0.0f;
        float* y_dst = nullptr;
        uint32_t local_row = 0u;
        if (row < out0) {
            local_row = row;
            y_dst = y0;
            acc = q4k_row1_dot_vec4(w0 + static_cast<size_t>(local_row) * q4_rb, x_q8, nb, lane);
        } else if (row < out0 + out1) {
            local_row = row - out0;
            y_dst = y1;
            acc = q4k_row1_dot_vec4(w1 + static_cast<size_t>(local_row) * q4_rb, x_q8, nb, lane);
        } else {
            local_row = row - out0 - out1;
            y_dst = y2;
            if (ty2 == ACME_TY_Q6_K) {
                acc = q6k_row_dot(w2 + static_cast<size_t>(local_row) * q6_rb, x_q8, nb, lane);
            } else {
                acc = q4k_row1_dot_vec4(w2 + static_cast<size_t>(local_row) * q4_rb, x_q8, nb, lane);
            }
        }
        if (lane == 0u) {
            y_dst[local_row] = acc;
        }
    }
}

// High-occupancy 1 row/warp (4 rows/block), zero-barrier L1 `__ldg` activations & Unroll-4 SWAR Q6_K.
extern "C" __global__ __launch_bounds__(128, 8) void acme_matvec_q6_k_dp4a(
    const uint8_t* w,
    const uint32_t* x_q8,
    float* y_out,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t accum_y
) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.x * (blockDim.x >> 5u) + warp;
    if (row >= out_dim) return;
    const uint32_t nb = in_dim >> 8u;
    const uint8_t* wr = w + static_cast<size_t>(row) * nb * 212u;
    const float acc = q6k_row_dot(wr, x_q8, nb, lane);
    if (lane == 0u) {
        if (accum_y != 0u) y_out[row] += acc;
        else y_out[row] = acc;
    }
}

// Register-pinned 4-row/warp (16 rows/block) Q6_K SWAR decode GEMV (strictly 4-byte aligned uint32_t loads only; 212 % 8 == 4).
extern "C" __global__ __launch_bounds__(128, 8) void acme_matvec_q6_k_r4_dp4a(
    const uint8_t* w,
    const uint32_t* x_q8,
    float* y_out,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t accum_y
) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * (blockDim.x >> 5u) + warp) * 4u;
    if (row0 >= out_dim) return;
    const uint32_t nb = in_dim >> 8u;

    if (in_dim == 1024u) {
        const uint32_t n_half = lane >> 4u;
        const uint32_t q_odd = (lane >> 3u) & 1u;
        const uint32_t k = lane & 7u;
        const uint32_t is = k >> 2u;
        const uint32_t sc_sh = (q_odd * 2u + is) * 8u;
        const uint32_t bs_sh = is * 16u;

        float dxa[4], dxb[4];
        int xqa[4], xqb[4], bsa_off[4], bsb_off[4];
#pragma unroll
        for (uint32_t sb = 0u; sb < 4u; ++sb) {
            const uint32_t* x_sb = x_q8 + static_cast<size_t>(sb) * 80u;
            const uint32_t* xq_a = x_sb + (n_half * 4u + q_odd) * ACME_Q8_1_WORDS;
            const uint32_t* xq_b = xq_a + 2u * ACME_Q8_1_WORDS;
            dxa[sb] = __uint_as_float(__ldg(&xq_a[0]));
            dxb[sb] = __uint_as_float(__ldg(&xq_b[0]));
            xqa[sb] = static_cast<int>(__ldg(&xq_a[2u + k]));
            xqb[sb] = static_cast<int>(__ldg(&xq_b[2u + k]));
            const int bsa = static_cast<int>(static_cast<int16_t>((__ldg(&xq_a[1]) >> bs_sh) & 0xFFFFu));
            const int bsb = static_cast<int>(static_cast<int16_t>((__ldg(&xq_b[1]) >> bs_sh) & 0xFFFFu));
            bsa_off[sb] = ((k & 3u) == 0u) ? (-32 * bsa) : 0;
            bsb_off[sb] = ((k & 3u) == 0u) ? (-32 * bsb) : 0;
        }

#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t row = row0 + r;
            if (row >= out_dim) break;
            const uint8_t* wr = w + static_cast<size_t>(row) * 848u;
            float acc = 0.0f;
#pragma unroll
            for (uint32_t sb = 0u; sb < 4u; ++sb) {
                const uint32_t* bp32 = reinterpret_cast<const uint32_t*>(wr + static_cast<size_t>(sb) * 212u);
                const uint32_t ql_w = __ldg(&bp32[lane]);
                const uint32_t qh_s = __ldg(&bp32[32u + n_half * 8u + k]) >> (q_odd * 2u);
                const int u4_a = static_cast<int>((ql_w & 0x0F0F0F0Fu) | ((qh_s & 0x03030303u) << 4u));
                const int u4_b = static_cast<int>(((ql_w >> 4u) & 0x0F0F0F0Fu) | (qh_s & 0x30303030u));
                const int sc_a = static_cast<int>(static_cast<int8_t>((__ldg(&bp32[48u + n_half * 2u]) >> sc_sh) & 0xFFu));
                const int sc_b = static_cast<int>(static_cast<int8_t>((__ldg(&bp32[49u + n_half * 2u]) >> sc_sh) & 0xFFu));
                const float d = acme_f16_bits_to_f32(static_cast<uint16_t>(__ldg(&bp32[52]) & 0xFFFFu));
                const int ia = acme_dp4a(u4_a, xqa[sb], bsa_off[sb]);
                const int ib = acme_dp4a(u4_b, xqb[sb], bsb_off[sb]);
                acc += d * (dxa[sb] * static_cast<float>(sc_a) * static_cast<float>(ia)
                          + dxb[sb] * static_cast<float>(sc_b) * static_cast<float>(ib));
            }
            acc = acme_warp_sum(acc);
            if (lane == 0u) {
                if (accum_y != 0u) y_out[row] += acc;
                else y_out[row] = acc;
            }
        }
        return;
    }

    // General 4-row/warp Q6_K SWAR loop (all `in_dim % 256 == 0`, e.g. 4B d=2560 / ffn=9728).
    // Loads `x_q8` once per super-block and reuses it across all 4 rows in registers.
    const uint32_t n_half = lane >> 4u;
    const uint32_t q_odd = (lane >> 3u) & 1u;
    const uint32_t k = lane & 7u;
    const uint32_t is = k >> 2u;
    const uint32_t sc_sh = (q_odd * 2u + is) * 8u;
    const uint32_t bs_sh = is * 16u;
    const size_t row_bytes = static_cast<size_t>(nb) * 212u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t sb = 0u; sb < nb; ++sb) {
        const uint32_t* x_sb = x_q8 + static_cast<size_t>(sb) * 80u;
        const uint32_t* xq_a = x_sb + (n_half * 4u + q_odd) * ACME_Q8_1_WORDS;
        const uint32_t* xq_b = xq_a + 2u * ACME_Q8_1_WORDS;
        const float dxa = __uint_as_float(__ldg(&xq_a[0]));
        const float dxb = __uint_as_float(__ldg(&xq_b[0]));
        const int xqa = static_cast<int>(__ldg(&xq_a[2u + k]));
        const int xqb = static_cast<int>(__ldg(&xq_b[2u + k]));
        const int bsa = static_cast<int>(static_cast<int16_t>((__ldg(&xq_a[1]) >> bs_sh) & 0xFFFFu));
        const int bsb = static_cast<int>(static_cast<int16_t>((__ldg(&xq_b[1]) >> bs_sh) & 0xFFFFu));
        const int bsa_off = ((k & 3u) == 0u) ? (-32 * bsa) : 0;
        const int bsb_off = ((k & 3u) == 0u) ? (-32 * bsb) : 0;
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t row = row0 + r;
            if (row < out_dim) {
                const uint32_t* bp32 = reinterpret_cast<const uint32_t*>(
                    w + static_cast<size_t>(row) * row_bytes + static_cast<size_t>(sb) * 212u);
                const uint32_t ql_w = __ldg(&bp32[lane]);
                const uint32_t qh_s = __ldg(&bp32[32u + n_half * 8u + k]) >> (q_odd * 2u);
                const int u4_a = static_cast<int>((ql_w & 0x0F0F0F0Fu) | ((qh_s & 0x03030303u) << 4u));
                const int u4_b = static_cast<int>(((ql_w >> 4u) & 0x0F0F0F0Fu) | (qh_s & 0x30303030u));
                const int sc_a = static_cast<int>(static_cast<int8_t>((__ldg(&bp32[48u + n_half * 2u]) >> sc_sh) & 0xFFu));
                const int sc_b = static_cast<int>(static_cast<int8_t>((__ldg(&bp32[49u + n_half * 2u]) >> sc_sh) & 0xFFu));
                const float d = acme_f16_bits_to_f32(static_cast<uint16_t>(__ldg(&bp32[52]) & 0xFFFFu));
                const int ia = acme_dp4a(u4_a, xqa, bsa_off);
                const int ib = acme_dp4a(u4_b, xqb, bsb_off);
                acc[r] += d * (dxa * static_cast<float>(sc_a) * static_cast<float>(ia)
                             + dxb * static_cast<float>(sc_b) * static_cast<float>(ib));
            }
        }
    }
#pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t row = row0 + r;
        if (row >= out_dim) break;
        const float sum = acme_warp_sum(acc[r]);
        if (lane == 0u) {
            if (accum_y != 0u) y_out[row] += sum;
            else y_out[row] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// Generic macro: 32-elem block Decode GEMV (B = 1, 4 warps/block = 4 rows/block)
// ---------------------------------------------------------------------------

#define DEFINE_MATVEC_Q(NAME, BLK_ELEMS, BLK_BYTES, DOT_FN) \
extern "C" __global__ __launch_bounds__(128, 8) void NAME( \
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
    if ((in_dim & 1u) == 0u) {
        const uint32_t* w2 = reinterpret_cast<const uint32_t*>(wr);
        const float2* x2 = reinterpret_cast<const float2*>(x);
        const uint32_t n2 = in_dim >> 1u;
        for (uint32_t c = lane; c < n2; c += 32u) {
            const float2 wf = acme_unpack_f16x2(w2[c]);
            const float2 xf = x2[c];
            acc += wf.x * xf.x + wf.y * xf.y;
        }
    } else {
        for (uint32_t c = lane; c < in_dim; c += 32u) {
            acc += acme_f16_bits_to_f32(wr[c]) * x[c];
        }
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

// Vectorized 8-lane uint4 Q4_K dot product for a single token (reuses unpacked weights/scales).
__device__ __forceinline__ float q4k_vec4_dot_tok(
    int q_lo0, int q_lo1, int q_lo2, int q_lo3,
    int q_hi0, int q_hi1, int q_hi2, int q_hi3,
    float ds0, float dm0, float ds1, float dm1,
    const uint32_t* x_sb,
    uint32_t pair,
    uint32_t half,
    uint32_t k0
) {
    const uint32_t* x0 = x_sb + (pair * 2u + 0u) * ACME_Q8_1_WORDS;
    const uint32_t* x1 = x_sb + (pair * 2u + 1u) * ACME_Q8_1_WORDS;
    const uint2 h0 = __ldg(reinterpret_cast<const uint2*>(x0));
    const uint2 h1 = __ldg(reinterpret_cast<const uint2*>(x1));
    const float dx0 = __uint_as_float(h0.x);
    const float dx1 = __uint_as_float(h1.x);
    const float dx0_bs0 = (half == 0u)
        ? (dx0 * static_cast<float>(acme_q8_1_bsum_lo(h0.y) + acme_q8_1_bsum_hi(h0.y)))
        : 0.0f;
    const float dx1_bs1 = (half == 0u)
        ? (dx1 * static_cast<float>(acme_q8_1_bsum_lo(h1.y) + acme_q8_1_bsum_hi(h1.y)))
        : 0.0f;
    const uint2 xq0_a = __ldg(reinterpret_cast<const uint2*>(x0 + 2u + k0));
    const uint2 xq0_b = __ldg(reinterpret_cast<const uint2*>(x0 + 4u + k0));
    const uint2 xq1_a = __ldg(reinterpret_cast<const uint2*>(x1 + 2u + k0));
    const uint2 xq1_b = __ldg(reinterpret_cast<const uint2*>(x1 + 4u + k0));

    int i0 = acme_dp4a(q_lo0, static_cast<int>(xq0_a.x), 0);
    i0 = acme_dp4a(q_lo1, static_cast<int>(xq0_a.y), i0);
    i0 = acme_dp4a(q_lo2, static_cast<int>(xq0_b.x), i0);
    i0 = acme_dp4a(q_lo3, static_cast<int>(xq0_b.y), i0);

    int i1 = acme_dp4a(q_hi0, static_cast<int>(xq1_a.x), 0);
    i1 = acme_dp4a(q_hi1, static_cast<int>(xq1_a.y), i1);
    i1 = acme_dp4a(q_hi2, static_cast<int>(xq1_b.x), i1);
    i1 = acme_dp4a(q_hi3, static_cast<int>(xq1_b.y), i1);

    return (dx0 * ds0) * static_cast<float>(i0)
         + (dx1 * ds1) * static_cast<float>(i1)
         - dm0 * dx0_bs0
         - dm1 * dx1_bs1;
}

// Paired-Quadrant SWAR Q6_K dot product for a single token (strictly 4-byte aligned uint32_t).
__device__ __forceinline__ float q6k_swar_lane_dot_tok(
    int u4_a,
    int u4_b,
    float d_sca,
    float d_scb,
    const uint32_t* x_sb,
    uint32_t n_half,
    uint32_t q_odd,
    uint32_t k,
    uint32_t bs_sh,
    bool do_bsum
) {
    const uint32_t* xq_a = x_sb + (n_half * 4u + q_odd) * ACME_Q8_1_WORDS;
    const uint32_t* xq_b = xq_a + 2u * ACME_Q8_1_WORDS;
    const float dxa = __uint_as_float(__ldg(&xq_a[0]));
    const float dxb = __uint_as_float(__ldg(&xq_b[0]));
    int ia = acme_dp4a(u4_a, static_cast<int>(__ldg(&xq_a[2u + k])), 0);
    int ib = acme_dp4a(u4_b, static_cast<int>(__ldg(&xq_b[2u + k])), 0);
    if (do_bsum) {
        const int bsa = static_cast<int>(static_cast<int16_t>((__ldg(&xq_a[1]) >> bs_sh) & 0xFFFFu));
        const int bsb = static_cast<int>(static_cast<int16_t>((__ldg(&xq_b[1]) >> bs_sh) & 0xFFFFu));
        ia -= 32 * bsa;
        ib -= 32 * bsb;
    }
    return dxa * d_sca * static_cast<float>(ia)
         + dxb * d_scb * static_cast<float>(ib);
}

// ---------------------------------------------------------------------------
// 8-lane uint4 (LDG.E.128) vectorized Q4_K / SWAR Q6_K Small-Batch Verify MMQ (2 <= B <= 9)
// Reuses unpacked weights & scales across all `batch` tokens in flat scalars.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void q4k_small_row_dot(
    const uint8_t* wr,
    const uint32_t* x_q8,
    float* y_out,
    uint32_t nb,
    uint32_t out_dim,
    uint32_t local_row,
    uint32_t batch,
    uint32_t accum_y,
    uint32_t lane
) {
    const uint32_t sb_lane = lane >> 3u;
    const uint32_t sub_lane = lane & 7u;
    const uint32_t pair = sub_lane >> 1u;
    const uint32_t half = sub_lane & 1u;
    const uint32_t k0 = half * 4u;
    const size_t x_row_stride = static_cast<size_t>(nb) * 80u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    float a5 = 0.0f, a6 = 0.0f, a7 = 0.0f, a8 = 0.0f;
    for (uint32_t sb = sb_lane; sb < nb; sb += 4u) {
        const uint8_t* sbp = wr + static_cast<size_t>(sb) * 144u;
        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(sbp));
        const float2 dd = acme_unpack_f16x2(hdr.x);
        uint32_t sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
        acme_q4k_scale_min_words(pair * 2u + 0u, hdr.y, hdr.z, hdr.w, &sc0, &m0);
        acme_q4k_scale_min_words(pair * 2u + 1u, hdr.y, hdr.z, hdr.w, &sc1, &m1);
        const uint4 qs4 = __ldg(reinterpret_cast<const uint4*>(sbp + 16u) + sub_lane);
        const int q_lo0 = static_cast<int>(qs4.x & 0x0F0F0F0Fu);
        const int q_lo1 = static_cast<int>(qs4.y & 0x0F0F0F0Fu);
        const int q_lo2 = static_cast<int>(qs4.z & 0x0F0F0F0Fu);
        const int q_lo3 = static_cast<int>(qs4.w & 0x0F0F0F0Fu);
        const int q_hi0 = static_cast<int>((qs4.x >> 4u) & 0x0F0F0F0Fu);
        const int q_hi1 = static_cast<int>((qs4.y >> 4u) & 0x0F0F0F0Fu);
        const int q_hi2 = static_cast<int>((qs4.z >> 4u) & 0x0F0F0F0Fu);
        const int q_hi3 = static_cast<int>((qs4.w >> 4u) & 0x0F0F0F0Fu);
        const float ds0 = dd.x * static_cast<float>(sc0);
        const float dm0 = dd.y * static_cast<float>(m0);
        const float ds1 = dd.x * static_cast<float>(sc1);
        const float dm1 = dd.y * static_cast<float>(m1);
        const uint32_t* xb = x_q8 + static_cast<size_t>(sb) * 80u;
        if (batch > 0u) a0 += q4k_vec4_dot_tok(q_lo0, q_lo1, q_lo2, q_lo3, q_hi0, q_hi1, q_hi2, q_hi3, ds0, dm0, ds1, dm1, xb + 0u * x_row_stride, pair, half, k0);
        if (batch > 1u) a1 += q4k_vec4_dot_tok(q_lo0, q_lo1, q_lo2, q_lo3, q_hi0, q_hi1, q_hi2, q_hi3, ds0, dm0, ds1, dm1, xb + 1u * x_row_stride, pair, half, k0);
        if (batch > 2u) a2 += q4k_vec4_dot_tok(q_lo0, q_lo1, q_lo2, q_lo3, q_hi0, q_hi1, q_hi2, q_hi3, ds0, dm0, ds1, dm1, xb + 2u * x_row_stride, pair, half, k0);
        if (batch > 3u) a3 += q4k_vec4_dot_tok(q_lo0, q_lo1, q_lo2, q_lo3, q_hi0, q_hi1, q_hi2, q_hi3, ds0, dm0, ds1, dm1, xb + 3u * x_row_stride, pair, half, k0);
        if (batch > 4u) a4 += q4k_vec4_dot_tok(q_lo0, q_lo1, q_lo2, q_lo3, q_hi0, q_hi1, q_hi2, q_hi3, ds0, dm0, ds1, dm1, xb + 4u * x_row_stride, pair, half, k0);
        if (batch > 5u) a5 += q4k_vec4_dot_tok(q_lo0, q_lo1, q_lo2, q_lo3, q_hi0, q_hi1, q_hi2, q_hi3, ds0, dm0, ds1, dm1, xb + 5u * x_row_stride, pair, half, k0);
        if (batch > 6u) a6 += q4k_vec4_dot_tok(q_lo0, q_lo1, q_lo2, q_lo3, q_hi0, q_hi1, q_hi2, q_hi3, ds0, dm0, ds1, dm1, xb + 6u * x_row_stride, pair, half, k0);
        if (batch > 7u) a7 += q4k_vec4_dot_tok(q_lo0, q_lo1, q_lo2, q_lo3, q_hi0, q_hi1, q_hi2, q_hi3, ds0, dm0, ds1, dm1, xb + 7u * x_row_stride, pair, half, k0);
        if (batch > 8u) a8 += q4k_vec4_dot_tok(q_lo0, q_lo1, q_lo2, q_lo3, q_hi0, q_hi1, q_hi2, q_hi3, ds0, dm0, ds1, dm1, xb + 8u * x_row_stride, pair, half, k0);
    }
    a0 = acme_warp_sum(a0); a1 = acme_warp_sum(a1); a2 = acme_warp_sum(a2);
    a3 = acme_warp_sum(a3); a4 = acme_warp_sum(a4); a5 = acme_warp_sum(a5);
    a6 = acme_warp_sum(a6); a7 = acme_warp_sum(a7); a8 = acme_warp_sum(a8);
    if (lane == 0u) {
        if (accum_y != 0u) {
            if (batch > 0u) y_out[0u * out_dim + local_row] += a0;
            if (batch > 1u) y_out[1u * out_dim + local_row] += a1;
            if (batch > 2u) y_out[2u * out_dim + local_row] += a2;
            if (batch > 3u) y_out[3u * out_dim + local_row] += a3;
            if (batch > 4u) y_out[4u * out_dim + local_row] += a4;
            if (batch > 5u) y_out[5u * out_dim + local_row] += a5;
            if (batch > 6u) y_out[6u * out_dim + local_row] += a6;
            if (batch > 7u) y_out[7u * out_dim + local_row] += a7;
            if (batch > 8u) y_out[8u * out_dim + local_row] += a8;
        } else {
            if (batch > 0u) y_out[0u * out_dim + local_row] = a0;
            if (batch > 1u) y_out[1u * out_dim + local_row] = a1;
            if (batch > 2u) y_out[2u * out_dim + local_row] = a2;
            if (batch > 3u) y_out[3u * out_dim + local_row] = a3;
            if (batch > 4u) y_out[4u * out_dim + local_row] = a4;
            if (batch > 5u) y_out[5u * out_dim + local_row] = a5;
            if (batch > 6u) y_out[6u * out_dim + local_row] = a6;
            if (batch > 7u) y_out[7u * out_dim + local_row] = a7;
            if (batch > 8u) y_out[8u * out_dim + local_row] = a8;
        }
    }
}

__device__ __forceinline__ void q6k_small_row_dot(
    const uint8_t* wr,
    const uint32_t* x_q8,
    float* y_out,
    uint32_t nb,
    uint32_t out_dim,
    uint32_t local_row,
    uint32_t batch,
    uint32_t accum_y,
    uint32_t lane
) {
    const uint32_t n_half = lane >> 4u;
    const uint32_t q_odd = (lane >> 3u) & 1u;
    const uint32_t k = lane & 7u;
    const uint32_t is = k >> 2u;
    const uint32_t sc_sh = (q_odd * 2u + is) * 8u;
    const uint32_t bs_sh = is * 16u;
    const bool do_bsum = ((k & 3u) == 0u);
    const size_t x_row_stride = static_cast<size_t>(nb) * 80u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    float a5 = 0.0f, a6 = 0.0f, a7 = 0.0f, a8 = 0.0f;
    for (uint32_t sb = 0u; sb < nb; ++sb) {
        const uint32_t* bp32 = reinterpret_cast<const uint32_t*>(wr + static_cast<size_t>(sb) * 212u);
        const uint32_t ql_w = __ldg(&bp32[lane]);
        const uint32_t qh_s = __ldg(&bp32[32u + n_half * 8u + k]) >> (q_odd * 2u);
        const int u4_a = static_cast<int>((ql_w & 0x0F0F0F0Fu) | ((qh_s & 0x03030303u) << 4u));
        const int u4_b = static_cast<int>(((ql_w >> 4u) & 0x0F0F0F0Fu) | (qh_s & 0x30303030u));
        const int sc_a = static_cast<int>(static_cast<int8_t>((__ldg(&bp32[48u + n_half * 2u]) >> sc_sh) & 0xFFu));
        const int sc_b = static_cast<int>(static_cast<int8_t>((__ldg(&bp32[49u + n_half * 2u]) >> sc_sh) & 0xFFu));
        const float d = acme_f16_bits_to_f32(static_cast<uint16_t>(__ldg(&bp32[52]) & 0xFFFFu));
        const float d_sca = d * static_cast<float>(sc_a);
        const float d_scb = d * static_cast<float>(sc_b);
        const uint32_t* xb = x_q8 + static_cast<size_t>(sb) * 80u;
        if (batch > 0u) a0 += q6k_swar_lane_dot_tok(u4_a, u4_b, d_sca, d_scb, xb + 0u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum);
        if (batch > 1u) a1 += q6k_swar_lane_dot_tok(u4_a, u4_b, d_sca, d_scb, xb + 1u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum);
        if (batch > 2u) a2 += q6k_swar_lane_dot_tok(u4_a, u4_b, d_sca, d_scb, xb + 2u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum);
        if (batch > 3u) a3 += q6k_swar_lane_dot_tok(u4_a, u4_b, d_sca, d_scb, xb + 3u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum);
        if (batch > 4u) a4 += q6k_swar_lane_dot_tok(u4_a, u4_b, d_sca, d_scb, xb + 4u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum);
        if (batch > 5u) a5 += q6k_swar_lane_dot_tok(u4_a, u4_b, d_sca, d_scb, xb + 5u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum);
        if (batch > 6u) a6 += q6k_swar_lane_dot_tok(u4_a, u4_b, d_sca, d_scb, xb + 6u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum);
        if (batch > 7u) a7 += q6k_swar_lane_dot_tok(u4_a, u4_b, d_sca, d_scb, xb + 7u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum);
        if (batch > 8u) a8 += q6k_swar_lane_dot_tok(u4_a, u4_b, d_sca, d_scb, xb + 8u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum);
    }
    a0 = acme_warp_sum(a0); a1 = acme_warp_sum(a1); a2 = acme_warp_sum(a2);
    a3 = acme_warp_sum(a3); a4 = acme_warp_sum(a4); a5 = acme_warp_sum(a5);
    a6 = acme_warp_sum(a6); a7 = acme_warp_sum(a7); a8 = acme_warp_sum(a8);
    if (lane == 0u) {
        if (accum_y != 0u) {
            if (batch > 0u) y_out[0u * out_dim + local_row] += a0;
            if (batch > 1u) y_out[1u * out_dim + local_row] += a1;
            if (batch > 2u) y_out[2u * out_dim + local_row] += a2;
            if (batch > 3u) y_out[3u * out_dim + local_row] += a3;
            if (batch > 4u) y_out[4u * out_dim + local_row] += a4;
            if (batch > 5u) y_out[5u * out_dim + local_row] += a5;
            if (batch > 6u) y_out[6u * out_dim + local_row] += a6;
            if (batch > 7u) y_out[7u * out_dim + local_row] += a7;
            if (batch > 8u) y_out[8u * out_dim + local_row] += a8;
        } else {
            if (batch > 0u) y_out[0u * out_dim + local_row] = a0;
            if (batch > 1u) y_out[1u * out_dim + local_row] = a1;
            if (batch > 2u) y_out[2u * out_dim + local_row] = a2;
            if (batch > 3u) y_out[3u * out_dim + local_row] = a3;
            if (batch > 4u) y_out[4u * out_dim + local_row] = a4;
            if (batch > 5u) y_out[5u * out_dim + local_row] = a5;
            if (batch > 6u) y_out[6u * out_dim + local_row] = a6;
            if (batch > 7u) y_out[7u * out_dim + local_row] = a7;
            if (batch > 8u) y_out[8u * out_dim + local_row] = a8;
        }
    }
}

// Vectorized 8-lane uint4 Q4_K 2-row dot product for a single token (shares x_q8 in registers).
__device__ __forceinline__ void q4k_vec4_dot_row2_tok(
    int q0_lo0, int q0_lo1, int q0_lo2, int q0_lo3,
    int q0_hi0, int q0_hi1, int q0_hi2, int q0_hi3,
    float d0_s0, float d0_m0, float d0_s1, float d0_m1,
    int q1_lo0, int q1_lo1, int q1_lo2, int q1_lo3,
    int q1_hi0, int q1_hi1, int q1_hi2, int q1_hi3,
    float d1_s0, float d1_m0, float d1_s1, float d1_m1,
    const uint32_t* x_sb,
    uint32_t pair,
    uint32_t half,
    uint32_t k0,
    float* acc0,
    float* acc1
) {
    const uint32_t* x0 = x_sb + (pair * 2u + 0u) * ACME_Q8_1_WORDS;
    const uint32_t* x1 = x_sb + (pair * 2u + 1u) * ACME_Q8_1_WORDS;
    const uint2 h0 = __ldg(reinterpret_cast<const uint2*>(x0));
    const uint2 h1 = __ldg(reinterpret_cast<const uint2*>(x1));
    const float dx0 = __uint_as_float(h0.x);
    const float dx1 = __uint_as_float(h1.x);
    const float dx0_bs0 = (half == 0u)
        ? (dx0 * static_cast<float>(acme_q8_1_bsum_lo(h0.y) + acme_q8_1_bsum_hi(h0.y)))
        : 0.0f;
    const float dx1_bs1 = (half == 0u)
        ? (dx1 * static_cast<float>(acme_q8_1_bsum_lo(h1.y) + acme_q8_1_bsum_hi(h1.y)))
        : 0.0f;
    const uint2 xq0_a = __ldg(reinterpret_cast<const uint2*>(x0 + 2u + k0));
    const uint2 xq0_b = __ldg(reinterpret_cast<const uint2*>(x0 + 4u + k0));
    const uint2 xq1_a = __ldg(reinterpret_cast<const uint2*>(x1 + 2u + k0));
    const uint2 xq1_b = __ldg(reinterpret_cast<const uint2*>(x1 + 4u + k0));

    int i0a = acme_dp4a(q0_lo0, static_cast<int>(xq0_a.x), 0);
    i0a = acme_dp4a(q0_lo1, static_cast<int>(xq0_a.y), i0a);
    i0a = acme_dp4a(q0_lo2, static_cast<int>(xq0_b.x), i0a);
    i0a = acme_dp4a(q0_lo3, static_cast<int>(xq0_b.y), i0a);
    int i0b = acme_dp4a(q0_hi0, static_cast<int>(xq1_a.x), 0);
    i0b = acme_dp4a(q0_hi1, static_cast<int>(xq1_a.y), i0b);
    i0b = acme_dp4a(q0_hi2, static_cast<int>(xq1_b.x), i0b);
    i0b = acme_dp4a(q0_hi3, static_cast<int>(xq1_b.y), i0b);
    *acc0 += (dx0 * d0_s0) * static_cast<float>(i0a)
           + (dx1 * d0_s1) * static_cast<float>(i0b)
           - d0_m0 * dx0_bs0
           - d0_m1 * dx1_bs1;

    int i1a = acme_dp4a(q1_lo0, static_cast<int>(xq0_a.x), 0);
    i1a = acme_dp4a(q1_lo1, static_cast<int>(xq0_a.y), i1a);
    i1a = acme_dp4a(q1_lo2, static_cast<int>(xq0_b.x), i1a);
    i1a = acme_dp4a(q1_lo3, static_cast<int>(xq0_b.y), i1a);
    int i1b = acme_dp4a(q1_hi0, static_cast<int>(xq1_a.x), 0);
    i1b = acme_dp4a(q1_hi1, static_cast<int>(xq1_a.y), i1b);
    i1b = acme_dp4a(q1_hi2, static_cast<int>(xq1_b.x), i1b);
    i1b = acme_dp4a(q1_hi3, static_cast<int>(xq1_b.y), i1b);
    *acc1 += (dx0 * d1_s0) * static_cast<float>(i1a)
           + (dx1 * d1_s1) * static_cast<float>(i1b)
           - d1_m0 * dx0_bs0
           - d1_m1 * dx1_bs1;
}

__device__ __forceinline__ void q4k_small_row2_dot(
    const uint8_t* wr0,
    const uint8_t* wr1,
    const uint32_t* x_q8,
    float* y_out,
    uint32_t nb,
    uint32_t out_dim,
    uint32_t local_row0,
    uint32_t batch,
    uint32_t accum_y,
    uint32_t lane
) {
    const uint32_t sb_lane = lane >> 3u;
    const uint32_t sub_lane = lane & 7u;
    const uint32_t pair = sub_lane >> 1u;
    const uint32_t half = sub_lane & 1u;
    const uint32_t k0 = half * 4u;
    const size_t x_row_stride = static_cast<size_t>(nb) * 80u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    float a5 = 0.0f, a6 = 0.0f, a7 = 0.0f, a8 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f;
    float b5 = 0.0f, b6 = 0.0f, b7 = 0.0f, b8 = 0.0f;
    for (uint32_t sb = sb_lane; sb < nb; sb += 4u) {
        const size_t w_off = static_cast<size_t>(sb) * 144u;
        const uint8_t* sbp0 = wr0 + w_off;
        const uint4 hdr0 = __ldg(reinterpret_cast<const uint4*>(sbp0));
        const float2 dd0 = acme_unpack_f16x2(hdr0.x);
        uint32_t sc00 = 0u, m00 = 0u, sc01 = 0u, m01 = 0u;
        acme_q4k_scale_min_words(pair * 2u + 0u, hdr0.y, hdr0.z, hdr0.w, &sc00, &m00);
        acme_q4k_scale_min_words(pair * 2u + 1u, hdr0.y, hdr0.z, hdr0.w, &sc01, &m01);
        const uint4 qs4_0 = __ldg(reinterpret_cast<const uint4*>(sbp0 + 16u) + sub_lane);

        const uint8_t* sbp1 = wr1 + w_off;
        const uint4 hdr1 = __ldg(reinterpret_cast<const uint4*>(sbp1));
        const float2 dd1 = acme_unpack_f16x2(hdr1.x);
        uint32_t sc10 = 0u, m10 = 0u, sc11 = 0u, m11 = 0u;
        acme_q4k_scale_min_words(pair * 2u + 0u, hdr1.y, hdr1.z, hdr1.w, &sc10, &m10);
        acme_q4k_scale_min_words(pair * 2u + 1u, hdr1.y, hdr1.z, hdr1.w, &sc11, &m11);
        const uint4 qs4_1 = __ldg(reinterpret_cast<const uint4*>(sbp1 + 16u) + sub_lane);

        const int q0_lo0 = static_cast<int>(qs4_0.x & 0x0F0F0F0Fu);
        const int q0_lo1 = static_cast<int>(qs4_0.y & 0x0F0F0F0Fu);
        const int q0_lo2 = static_cast<int>(qs4_0.z & 0x0F0F0F0Fu);
        const int q0_lo3 = static_cast<int>(qs4_0.w & 0x0F0F0F0Fu);
        const int q0_hi0 = static_cast<int>((qs4_0.x >> 4u) & 0x0F0F0F0Fu);
        const int q0_hi1 = static_cast<int>((qs4_0.y >> 4u) & 0x0F0F0F0Fu);
        const int q0_hi2 = static_cast<int>((qs4_0.z >> 4u) & 0x0F0F0F0Fu);
        const int q0_hi3 = static_cast<int>((qs4_0.w >> 4u) & 0x0F0F0F0Fu);
        const float d0_s0 = dd0.x * static_cast<float>(sc00);
        const float d0_m0 = dd0.y * static_cast<float>(m00);
        const float d0_s1 = dd0.x * static_cast<float>(sc01);
        const float d0_m1 = dd0.y * static_cast<float>(m01);

        const int q1_lo0 = static_cast<int>(qs4_1.x & 0x0F0F0F0Fu);
        const int q1_lo1 = static_cast<int>(qs4_1.y & 0x0F0F0F0Fu);
        const int q1_lo2 = static_cast<int>(qs4_1.z & 0x0F0F0F0Fu);
        const int q1_lo3 = static_cast<int>(qs4_1.w & 0x0F0F0F0Fu);
        const int q1_hi0 = static_cast<int>((qs4_1.x >> 4u) & 0x0F0F0F0Fu);
        const int q1_hi1 = static_cast<int>((qs4_1.y >> 4u) & 0x0F0F0F0Fu);
        const int q1_hi2 = static_cast<int>((qs4_1.z >> 4u) & 0x0F0F0F0Fu);
        const int q1_hi3 = static_cast<int>((qs4_1.w >> 4u) & 0x0F0F0F0Fu);
        const float d1_s0 = dd1.x * static_cast<float>(sc10);
        const float d1_m0 = dd1.y * static_cast<float>(m10);
        const float d1_s1 = dd1.x * static_cast<float>(sc11);
        const float d1_m1 = dd1.y * static_cast<float>(m11);

        const uint32_t* xb = x_q8 + static_cast<size_t>(sb) * 80u;
        if (batch > 0u) q4k_vec4_dot_row2_tok(q0_lo0, q0_lo1, q0_lo2, q0_lo3, q0_hi0, q0_hi1, q0_hi2, q0_hi3, d0_s0, d0_m0, d0_s1, d0_m1, q1_lo0, q1_lo1, q1_lo2, q1_lo3, q1_hi0, q1_hi1, q1_hi2, q1_hi3, d1_s0, d1_m0, d1_s1, d1_m1, xb + 0u * x_row_stride, pair, half, k0, &a0, &b0);
        if (batch > 1u) q4k_vec4_dot_row2_tok(q0_lo0, q0_lo1, q0_lo2, q0_lo3, q0_hi0, q0_hi1, q0_hi2, q0_hi3, d0_s0, d0_m0, d0_s1, d0_m1, q1_lo0, q1_lo1, q1_lo2, q1_lo3, q1_hi0, q1_hi1, q1_hi2, q1_hi3, d1_s0, d1_m0, d1_s1, d1_m1, xb + 1u * x_row_stride, pair, half, k0, &a1, &b1);
        if (batch > 2u) q4k_vec4_dot_row2_tok(q0_lo0, q0_lo1, q0_lo2, q0_lo3, q0_hi0, q0_hi1, q0_hi2, q0_hi3, d0_s0, d0_m0, d0_s1, d0_m1, q1_lo0, q1_lo1, q1_lo2, q1_lo3, q1_hi0, q1_hi1, q1_hi2, q1_hi3, d1_s0, d1_m0, d1_s1, d1_m1, xb + 2u * x_row_stride, pair, half, k0, &a2, &b2);
        if (batch > 3u) q4k_vec4_dot_row2_tok(q0_lo0, q0_lo1, q0_lo2, q0_lo3, q0_hi0, q0_hi1, q0_hi2, q0_hi3, d0_s0, d0_m0, d0_s1, d0_m1, q1_lo0, q1_lo1, q1_lo2, q1_lo3, q1_hi0, q1_hi1, q1_hi2, q1_hi3, d1_s0, d1_m0, d1_s1, d1_m1, xb + 3u * x_row_stride, pair, half, k0, &a3, &b3);
        if (batch > 4u) q4k_vec4_dot_row2_tok(q0_lo0, q0_lo1, q0_lo2, q0_lo3, q0_hi0, q0_hi1, q0_hi2, q0_hi3, d0_s0, d0_m0, d0_s1, d0_m1, q1_lo0, q1_lo1, q1_lo2, q1_lo3, q1_hi0, q1_hi1, q1_hi2, q1_hi3, d1_s0, d1_m0, d1_s1, d1_m1, xb + 4u * x_row_stride, pair, half, k0, &a4, &b4);
        if (batch > 5u) q4k_vec4_dot_row2_tok(q0_lo0, q0_lo1, q0_lo2, q0_lo3, q0_hi0, q0_hi1, q0_hi2, q0_hi3, d0_s0, d0_m0, d0_s1, d0_m1, q1_lo0, q1_lo1, q1_lo2, q1_lo3, q1_hi0, q1_hi1, q1_hi2, q1_hi3, d1_s0, d1_m0, d1_s1, d1_m1, xb + 5u * x_row_stride, pair, half, k0, &a5, &b5);
        if (batch > 6u) q4k_vec4_dot_row2_tok(q0_lo0, q0_lo1, q0_lo2, q0_lo3, q0_hi0, q0_hi1, q0_hi2, q0_hi3, d0_s0, d0_m0, d0_s1, d0_m1, q1_lo0, q1_lo1, q1_lo2, q1_lo3, q1_hi0, q1_hi1, q1_hi2, q1_hi3, d1_s0, d1_m0, d1_s1, d1_m1, xb + 6u * x_row_stride, pair, half, k0, &a6, &b6);
        if (batch > 7u) q4k_vec4_dot_row2_tok(q0_lo0, q0_lo1, q0_lo2, q0_lo3, q0_hi0, q0_hi1, q0_hi2, q0_hi3, d0_s0, d0_m0, d0_s1, d0_m1, q1_lo0, q1_lo1, q1_lo2, q1_lo3, q1_hi0, q1_hi1, q1_hi2, q1_hi3, d1_s0, d1_m0, d1_s1, d1_m1, xb + 7u * x_row_stride, pair, half, k0, &a7, &b7);
        if (batch > 8u) q4k_vec4_dot_row2_tok(q0_lo0, q0_lo1, q0_lo2, q0_lo3, q0_hi0, q0_hi1, q0_hi2, q0_hi3, d0_s0, d0_m0, d0_s1, d0_m1, q1_lo0, q1_lo1, q1_lo2, q1_lo3, q1_hi0, q1_hi1, q1_hi2, q1_hi3, d1_s0, d1_m0, d1_s1, d1_m1, xb + 8u * x_row_stride, pair, half, k0, &a8, &b8);
    }
    a0 = acme_warp_sum(a0); a1 = acme_warp_sum(a1); a2 = acme_warp_sum(a2);
    a3 = acme_warp_sum(a3); a4 = acme_warp_sum(a4); a5 = acme_warp_sum(a5);
    a6 = acme_warp_sum(a6); a7 = acme_warp_sum(a7); a8 = acme_warp_sum(a8);
    b0 = acme_warp_sum(b0); b1 = acme_warp_sum(b1); b2 = acme_warp_sum(b2);
    b3 = acme_warp_sum(b3); b4 = acme_warp_sum(b4); b5 = acme_warp_sum(b5);
    b6 = acme_warp_sum(b6); b7 = acme_warp_sum(b7); b8 = acme_warp_sum(b8);
    if (lane == 0u) {
        if (accum_y != 0u) {
            if (batch > 0u) { y_out[0u * out_dim + local_row0] += a0; y_out[0u * out_dim + local_row0 + 1u] += b0; }
            if (batch > 1u) { y_out[1u * out_dim + local_row0] += a1; y_out[1u * out_dim + local_row0 + 1u] += b1; }
            if (batch > 2u) { y_out[2u * out_dim + local_row0] += a2; y_out[2u * out_dim + local_row0 + 1u] += b2; }
            if (batch > 3u) { y_out[3u * out_dim + local_row0] += a3; y_out[3u * out_dim + local_row0 + 1u] += b3; }
            if (batch > 4u) { y_out[4u * out_dim + local_row0] += a4; y_out[4u * out_dim + local_row0 + 1u] += b4; }
            if (batch > 5u) { y_out[5u * out_dim + local_row0] += a5; y_out[5u * out_dim + local_row0 + 1u] += b5; }
            if (batch > 6u) { y_out[6u * out_dim + local_row0] += a6; y_out[6u * out_dim + local_row0 + 1u] += b6; }
            if (batch > 7u) { y_out[7u * out_dim + local_row0] += a7; y_out[7u * out_dim + local_row0 + 1u] += b7; }
            if (batch > 8u) { y_out[8u * out_dim + local_row0] += a8; y_out[8u * out_dim + local_row0 + 1u] += b8; }
        } else {
            if (batch > 0u) { y_out[0u * out_dim + local_row0] = a0; y_out[0u * out_dim + local_row0 + 1u] = b0; }
            if (batch > 1u) { y_out[1u * out_dim + local_row0] = a1; y_out[1u * out_dim + local_row0 + 1u] = b1; }
            if (batch > 2u) { y_out[2u * out_dim + local_row0] = a2; y_out[2u * out_dim + local_row0 + 1u] = b2; }
            if (batch > 3u) { y_out[3u * out_dim + local_row0] = a3; y_out[3u * out_dim + local_row0 + 1u] = b3; }
            if (batch > 4u) { y_out[4u * out_dim + local_row0] = a4; y_out[4u * out_dim + local_row0 + 1u] = b4; }
            if (batch > 5u) { y_out[5u * out_dim + local_row0] = a5; y_out[5u * out_dim + local_row0 + 1u] = b5; }
            if (batch > 6u) { y_out[6u * out_dim + local_row0] = a6; y_out[6u * out_dim + local_row0 + 1u] = b6; }
            if (batch > 7u) { y_out[7u * out_dim + local_row0] = a7; y_out[7u * out_dim + local_row0 + 1u] = b7; }
            if (batch > 8u) { y_out[8u * out_dim + local_row0] = a8; y_out[8u * out_dim + local_row0 + 1u] = b8; }
        }
    }
}

// Paired-Quadrant SWAR Q6_K 2-row dot product for a single token (strictly 4-byte aligned uint32_t).
__device__ __forceinline__ void q6k_swar_lane_dot_row2_tok(
    int u4a0, int u4b0, float d_sca0, float d_scb0,
    int u4a1, int u4b1, float d_sca1, float d_scb1,
    const uint32_t* x_sb,
    uint32_t n_half,
    uint32_t q_odd,
    uint32_t k,
    uint32_t bs_sh,
    bool do_bsum,
    float* acc0,
    float* acc1
) {
    const uint32_t* xq_a = x_sb + (n_half * 4u + q_odd) * ACME_Q8_1_WORDS;
    const uint32_t* xq_b = xq_a + 2u * ACME_Q8_1_WORDS;
    const float dxa = __uint_as_float(__ldg(&xq_a[0]));
    const float dxb = __uint_as_float(__ldg(&xq_b[0]));
    const int xqa = static_cast<int>(__ldg(&xq_a[2u + k]));
    const int xqb = static_cast<int>(__ldg(&xq_b[2u + k]));
    int bsa_off = 0;
    int bsb_off = 0;
    if (do_bsum) {
        bsa_off = -32 * static_cast<int>(static_cast<int16_t>((__ldg(&xq_a[1]) >> bs_sh) & 0xFFFFu));
        bsb_off = -32 * static_cast<int>(static_cast<int16_t>((__ldg(&xq_b[1]) >> bs_sh) & 0xFFFFu));
    }
    const int i0a = acme_dp4a(u4a0, xqa, bsa_off);
    const int i0b = acme_dp4a(u4b0, xqb, bsb_off);
    *acc0 += dxa * d_sca0 * static_cast<float>(i0a)
           + dxb * d_scb0 * static_cast<float>(i0b);

    const int i1a = acme_dp4a(u4a1, xqa, bsa_off);
    const int i1b = acme_dp4a(u4b1, xqb, bsb_off);
    *acc1 += dxa * d_sca1 * static_cast<float>(i1a)
           + dxb * d_scb1 * static_cast<float>(i1b);
}

// 2-row/warp Q6_K SWAR small-batch dot product (strictly 4-byte aligned uint32_t loads only; 212 % 8 == 4).
__device__ __forceinline__ void q6k_small_row2_dot(
    const uint8_t* wr0,
    const uint8_t* wr1,
    const uint32_t* x_q8,
    float* y_out,
    uint32_t nb,
    uint32_t out_dim,
    uint32_t local_row0,
    uint32_t batch,
    uint32_t accum_y,
    uint32_t lane
) {
    const uint32_t n_half = lane >> 4u;
    const uint32_t q_odd = (lane >> 3u) & 1u;
    const uint32_t k = lane & 7u;
    const uint32_t is = k >> 2u;
    const uint32_t sc_sh = (q_odd * 2u + is) * 8u;
    const uint32_t bs_sh = is * 16u;
    const bool do_bsum = ((k & 3u) == 0u);
    const size_t x_row_stride = static_cast<size_t>(nb) * 80u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    float a5 = 0.0f, a6 = 0.0f, a7 = 0.0f, a8 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f;
    float b5 = 0.0f, b6 = 0.0f, b7 = 0.0f, b8 = 0.0f;
    for (uint32_t sb = 0u; sb < nb; ++sb) {
        const size_t w_off = static_cast<size_t>(sb) * 212u;
        const uint32_t* bp0 = reinterpret_cast<const uint32_t*>(wr0 + w_off);
        const uint32_t ql0 = __ldg(&bp0[lane]);
        const uint32_t qh0 = __ldg(&bp0[32u + n_half * 8u + k]) >> (q_odd * 2u);
        const int u4a0 = static_cast<int>((ql0 & 0x0F0F0F0Fu) | ((qh0 & 0x03030303u) << 4u));
        const int u4b0 = static_cast<int>(((ql0 >> 4u) & 0x0F0F0F0Fu) | (qh0 & 0x30303030u));
        const int sca0 = static_cast<int>(static_cast<int8_t>((__ldg(&bp0[48u + n_half * 2u]) >> sc_sh) & 0xFFu));
        const int scb0 = static_cast<int>(static_cast<int8_t>((__ldg(&bp0[49u + n_half * 2u]) >> sc_sh) & 0xFFu));
        const float d0 = acme_f16_bits_to_f32(static_cast<uint16_t>(__ldg(&bp0[52]) & 0xFFFFu));
        const float d_sca0 = d0 * static_cast<float>(sca0);
        const float d_scb0 = d0 * static_cast<float>(scb0);

        const uint32_t* bp1 = reinterpret_cast<const uint32_t*>(wr1 + w_off);
        const uint32_t ql1 = __ldg(&bp1[lane]);
        const uint32_t qh1 = __ldg(&bp1[32u + n_half * 8u + k]) >> (q_odd * 2u);
        const int u4a1 = static_cast<int>((ql1 & 0x0F0F0F0Fu) | ((qh1 & 0x03030303u) << 4u));
        const int u4b1 = static_cast<int>(((ql1 >> 4u) & 0x0F0F0F0Fu) | (qh1 & 0x30303030u));
        const int sca1 = static_cast<int>(static_cast<int8_t>((__ldg(&bp1[48u + n_half * 2u]) >> sc_sh) & 0xFFu));
        const int scb1 = static_cast<int>(static_cast<int8_t>((__ldg(&bp1[49u + n_half * 2u]) >> sc_sh) & 0xFFu));
        const float d1 = acme_f16_bits_to_f32(static_cast<uint16_t>(__ldg(&bp1[52]) & 0xFFFFu));
        const float d_sca1 = d1 * static_cast<float>(sca1);
        const float d_scb1 = d1 * static_cast<float>(scb1);

        const uint32_t* xb = x_q8 + static_cast<size_t>(sb) * 80u;
        if (batch > 0u) q6k_swar_lane_dot_row2_tok(u4a0, u4b0, d_sca0, d_scb0, u4a1, u4b1, d_sca1, d_scb1, xb + 0u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum, &a0, &b0);
        if (batch > 1u) q6k_swar_lane_dot_row2_tok(u4a0, u4b0, d_sca0, d_scb0, u4a1, u4b1, d_sca1, d_scb1, xb + 1u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum, &a1, &b1);
        if (batch > 2u) q6k_swar_lane_dot_row2_tok(u4a0, u4b0, d_sca0, d_scb0, u4a1, u4b1, d_sca1, d_scb1, xb + 2u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum, &a2, &b2);
        if (batch > 3u) q6k_swar_lane_dot_row2_tok(u4a0, u4b0, d_sca0, d_scb0, u4a1, u4b1, d_sca1, d_scb1, xb + 3u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum, &a3, &b3);
        if (batch > 4u) q6k_swar_lane_dot_row2_tok(u4a0, u4b0, d_sca0, d_scb0, u4a1, u4b1, d_sca1, d_scb1, xb + 4u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum, &a4, &b4);
        if (batch > 5u) q6k_swar_lane_dot_row2_tok(u4a0, u4b0, d_sca0, d_scb0, u4a1, u4b1, d_sca1, d_scb1, xb + 5u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum, &a5, &b5);
        if (batch > 6u) q6k_swar_lane_dot_row2_tok(u4a0, u4b0, d_sca0, d_scb0, u4a1, u4b1, d_sca1, d_scb1, xb + 6u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum, &a6, &b6);
        if (batch > 7u) q6k_swar_lane_dot_row2_tok(u4a0, u4b0, d_sca0, d_scb0, u4a1, u4b1, d_sca1, d_scb1, xb + 7u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum, &a7, &b7);
        if (batch > 8u) q6k_swar_lane_dot_row2_tok(u4a0, u4b0, d_sca0, d_scb0, u4a1, u4b1, d_sca1, d_scb1, xb + 8u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum, &a8, &b8);
    }
    a0 = acme_warp_sum(a0); a1 = acme_warp_sum(a1); a2 = acme_warp_sum(a2);
    a3 = acme_warp_sum(a3); a4 = acme_warp_sum(a4); a5 = acme_warp_sum(a5);
    a6 = acme_warp_sum(a6); a7 = acme_warp_sum(a7); a8 = acme_warp_sum(a8);
    b0 = acme_warp_sum(b0); b1 = acme_warp_sum(b1); b2 = acme_warp_sum(b2);
    b3 = acme_warp_sum(b3); b4 = acme_warp_sum(b4); b5 = acme_warp_sum(b5);
    b6 = acme_warp_sum(b6); b7 = acme_warp_sum(b7); b8 = acme_warp_sum(b8);
    if (lane == 0u) {
        if (accum_y != 0u) {
            if (batch > 0u) { y_out[0u * out_dim + local_row0] += a0; y_out[0u * out_dim + local_row0 + 1u] += b0; }
            if (batch > 1u) { y_out[1u * out_dim + local_row0] += a1; y_out[1u * out_dim + local_row0 + 1u] += b1; }
            if (batch > 2u) { y_out[2u * out_dim + local_row0] += a2; y_out[2u * out_dim + local_row0 + 1u] += b2; }
            if (batch > 3u) { y_out[3u * out_dim + local_row0] += a3; y_out[3u * out_dim + local_row0 + 1u] += b3; }
            if (batch > 4u) { y_out[4u * out_dim + local_row0] += a4; y_out[4u * out_dim + local_row0 + 1u] += b4; }
            if (batch > 5u) { y_out[5u * out_dim + local_row0] += a5; y_out[5u * out_dim + local_row0 + 1u] += b5; }
            if (batch > 6u) { y_out[6u * out_dim + local_row0] += a6; y_out[6u * out_dim + local_row0 + 1u] += b6; }
            if (batch > 7u) { y_out[7u * out_dim + local_row0] += a7; y_out[7u * out_dim + local_row0 + 1u] += b7; }
            if (batch > 8u) { y_out[8u * out_dim + local_row0] += a8; y_out[8u * out_dim + local_row0 + 1u] += b8; }
        } else {
            if (batch > 0u) { y_out[0u * out_dim + local_row0] = a0; y_out[0u * out_dim + local_row0 + 1u] = b0; }
            if (batch > 1u) { y_out[1u * out_dim + local_row0] = a1; y_out[1u * out_dim + local_row0 + 1u] = b1; }
            if (batch > 2u) { y_out[2u * out_dim + local_row0] = a2; y_out[2u * out_dim + local_row0 + 1u] = b2; }
            if (batch > 3u) { y_out[3u * out_dim + local_row0] = a3; y_out[3u * out_dim + local_row0 + 1u] = b3; }
            if (batch > 4u) { y_out[4u * out_dim + local_row0] = a4; y_out[4u * out_dim + local_row0 + 1u] = b4; }
            if (batch > 5u) { y_out[5u * out_dim + local_row0] = a5; y_out[5u * out_dim + local_row0 + 1u] = b5; }
            if (batch > 6u) { y_out[6u * out_dim + local_row0] = a6; y_out[6u * out_dim + local_row0 + 1u] = b6; }
            if (batch > 7u) { y_out[7u * out_dim + local_row0] = a7; y_out[7u * out_dim + local_row0 + 1u] = b7; }
            if (batch > 8u) { y_out[8u * out_dim + local_row0] = a8; y_out[8u * out_dim + local_row0 + 1u] = b8; }
        }
    }
}

// Paired-Quadrant SWAR Q6_K 4-row dot product for a single token (strictly 4-byte aligned uint32_t).
__device__ __forceinline__ void q6k_swar_lane_dot_row4_tok(
    int u4a0, int u4b0, float d_sca0, float d_scb0,
    int u4a1, int u4b1, float d_sca1, float d_scb1,
    int u4a2, int u4b2, float d_sca2, float d_scb2,
    int u4a3, int u4b3, float d_sca3, float d_scb3,
    const uint32_t* x_sb,
    uint32_t n_half,
    uint32_t q_odd,
    uint32_t k,
    uint32_t bs_sh,
    bool do_bsum,
    float* acc0,
    float* acc1,
    float* acc2,
    float* acc3
) {
    const uint32_t* xq_a = x_sb + (n_half * 4u + q_odd) * ACME_Q8_1_WORDS;
    const uint32_t* xq_b = xq_a + 2u * ACME_Q8_1_WORDS;
    const float dxa = __uint_as_float(__ldg(&xq_a[0]));
    const float dxb = __uint_as_float(__ldg(&xq_b[0]));
    const int xqa = static_cast<int>(__ldg(&xq_a[2u + k]));
    const int xqb = static_cast<int>(__ldg(&xq_b[2u + k]));
    int bsa_off = 0;
    int bsb_off = 0;
    if (do_bsum) {
        bsa_off = -32 * static_cast<int>(static_cast<int16_t>((__ldg(&xq_a[1]) >> bs_sh) & 0xFFFFu));
        bsb_off = -32 * static_cast<int>(static_cast<int16_t>((__ldg(&xq_b[1]) >> bs_sh) & 0xFFFFu));
    }
    const int i0a = acme_dp4a(u4a0, xqa, bsa_off);
    const int i0b = acme_dp4a(u4b0, xqb, bsb_off);
    *acc0 += dxa * d_sca0 * static_cast<float>(i0a)
           + dxb * d_scb0 * static_cast<float>(i0b);

    const int i1a = acme_dp4a(u4a1, xqa, bsa_off);
    const int i1b = acme_dp4a(u4b1, xqb, bsb_off);
    *acc1 += dxa * d_sca1 * static_cast<float>(i1a)
           + dxb * d_scb1 * static_cast<float>(i1b);

    const int i2a = acme_dp4a(u4a2, xqa, bsa_off);
    const int i2b = acme_dp4a(u4b2, xqb, bsb_off);
    *acc2 += dxa * d_sca2 * static_cast<float>(i2a)
           + dxb * d_scb2 * static_cast<float>(i2b);

    const int i3a = acme_dp4a(u4a3, xqa, bsa_off);
    const int i3b = acme_dp4a(u4b3, xqb, bsb_off);
    *acc3 += dxa * d_sca3 * static_cast<float>(i3a)
           + dxb * d_scb3 * static_cast<float>(i3b);
}

// 4-row/warp Q6_K SWAR small-batch dot product (strictly 4-byte aligned uint32_t loads only; 212 % 8 == 4).
// Uses flat scalar accumulators a0..a8, b0..b8, c0..c8, d0..d8 to avoid local-memory stack frames.
__device__ __forceinline__ void q6k_small_row4_dot(
    const uint8_t* wr0,
    const uint8_t* wr1,
    const uint8_t* wr2,
    const uint8_t* wr3,
    const uint32_t* x_q8,
    float* y_out,
    uint32_t nb,
    uint32_t out_dim,
    uint32_t local_row0,
    uint32_t batch,
    uint32_t accum_y,
    uint32_t lane
) {
    const uint32_t n_half = lane >> 4u;
    const uint32_t q_odd = (lane >> 3u) & 1u;
    const uint32_t k = lane & 7u;
    const uint32_t is = k >> 2u;
    const uint32_t sc_sh = (q_odd * 2u + is) * 8u;
    const uint32_t bs_sh = is * 16u;
    const bool do_bsum = ((k & 3u) == 0u);
    const size_t x_row_stride = static_cast<size_t>(nb) * 80u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
    float a5 = 0.0f, a6 = 0.0f, a7 = 0.0f, a8 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f;
    float b5 = 0.0f, b6 = 0.0f, b7 = 0.0f, b8 = 0.0f;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f, c4 = 0.0f;
    float c5 = 0.0f, c6 = 0.0f, c7 = 0.0f, c8 = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f;
    float d5 = 0.0f, d6 = 0.0f, d7 = 0.0f, d8 = 0.0f;
    for (uint32_t sb = 0u; sb < nb; ++sb) {
        const size_t w_off = static_cast<size_t>(sb) * 212u;

        const uint32_t* bp0 = reinterpret_cast<const uint32_t*>(wr0 + w_off);
        const uint32_t ql0 = __ldg(&bp0[lane]);
        const uint32_t qh0 = __ldg(&bp0[32u + n_half * 8u + k]) >> (q_odd * 2u);
        const int u4a0 = static_cast<int>((ql0 & 0x0F0F0F0Fu) | ((qh0 & 0x03030303u) << 4u));
        const int u4b0 = static_cast<int>(((ql0 >> 4u) & 0x0F0F0F0Fu) | (qh0 & 0x30303030u));
        const int sca0 = static_cast<int>(static_cast<int8_t>((__ldg(&bp0[48u + n_half * 2u]) >> sc_sh) & 0xFFu));
        const int scb0 = static_cast<int>(static_cast<int8_t>((__ldg(&bp0[49u + n_half * 2u]) >> sc_sh) & 0xFFu));
        const float dd0 = acme_f16_bits_to_f32(static_cast<uint16_t>(__ldg(&bp0[52]) & 0xFFFFu));
        const float d_sca0 = dd0 * static_cast<float>(sca0);
        const float d_scb0 = dd0 * static_cast<float>(scb0);

        const uint32_t* bp1 = reinterpret_cast<const uint32_t*>(wr1 + w_off);
        const uint32_t ql1 = __ldg(&bp1[lane]);
        const uint32_t qh1 = __ldg(&bp1[32u + n_half * 8u + k]) >> (q_odd * 2u);
        const int u4a1 = static_cast<int>((ql1 & 0x0F0F0F0Fu) | ((qh1 & 0x03030303u) << 4u));
        const int u4b1 = static_cast<int>(((ql1 >> 4u) & 0x0F0F0F0Fu) | (qh1 & 0x30303030u));
        const int sca1 = static_cast<int>(static_cast<int8_t>((__ldg(&bp1[48u + n_half * 2u]) >> sc_sh) & 0xFFu));
        const int scb1 = static_cast<int>(static_cast<int8_t>((__ldg(&bp1[49u + n_half * 2u]) >> sc_sh) & 0xFFu));
        const float dd1 = acme_f16_bits_to_f32(static_cast<uint16_t>(__ldg(&bp1[52]) & 0xFFFFu));
        const float d_sca1 = dd1 * static_cast<float>(sca1);
        const float d_scb1 = dd1 * static_cast<float>(scb1);

        const uint32_t* bp2 = reinterpret_cast<const uint32_t*>(wr2 + w_off);
        const uint32_t ql2 = __ldg(&bp2[lane]);
        const uint32_t qh2 = __ldg(&bp2[32u + n_half * 8u + k]) >> (q_odd * 2u);
        const int u4a2 = static_cast<int>((ql2 & 0x0F0F0F0Fu) | ((qh2 & 0x03030303u) << 4u));
        const int u4b2 = static_cast<int>(((ql2 >> 4u) & 0x0F0F0F0Fu) | (qh2 & 0x30303030u));
        const int sca2 = static_cast<int>(static_cast<int8_t>((__ldg(&bp2[48u + n_half * 2u]) >> sc_sh) & 0xFFu));
        const int scb2 = static_cast<int>(static_cast<int8_t>((__ldg(&bp2[49u + n_half * 2u]) >> sc_sh) & 0xFFu));
        const float dd2 = acme_f16_bits_to_f32(static_cast<uint16_t>(__ldg(&bp2[52]) & 0xFFFFu));
        const float d_sca2 = dd2 * static_cast<float>(sca2);
        const float d_scb2 = dd2 * static_cast<float>(scb2);

        const uint32_t* bp3 = reinterpret_cast<const uint32_t*>(wr3 + w_off);
        const uint32_t ql3 = __ldg(&bp3[lane]);
        const uint32_t qh3 = __ldg(&bp3[32u + n_half * 8u + k]) >> (q_odd * 2u);
        const int u4a3 = static_cast<int>((ql3 & 0x0F0F0F0Fu) | ((qh3 & 0x03030303u) << 4u));
        const int u4b3 = static_cast<int>(((ql3 >> 4u) & 0x0F0F0F0Fu) | (qh3 & 0x30303030u));
        const int sca3 = static_cast<int>(static_cast<int8_t>((__ldg(&bp3[48u + n_half * 2u]) >> sc_sh) & 0xFFu));
        const int scb3 = static_cast<int>(static_cast<int8_t>((__ldg(&bp3[49u + n_half * 2u]) >> sc_sh) & 0xFFu));
        const float dd3 = acme_f16_bits_to_f32(static_cast<uint16_t>(__ldg(&bp3[52]) & 0xFFFFu));
        const float d_sca3 = dd3 * static_cast<float>(sca3);
        const float d_scb3 = dd3 * static_cast<float>(scb3);

        const uint32_t* xb = x_q8 + static_cast<size_t>(sb) * 80u;
        if (batch > 0u) q6k_swar_lane_dot_row4_tok(u4a0, u4b0, d_sca0, d_scb0, u4a1, u4b1, d_sca1, d_scb1, u4a2, u4b2, d_sca2, d_scb2, u4a3, u4b3, d_sca3, d_scb3, xb + 0u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum, &a0, &b0, &c0, &d0);
        if (batch > 1u) q6k_swar_lane_dot_row4_tok(u4a0, u4b0, d_sca0, d_scb0, u4a1, u4b1, d_sca1, d_scb1, u4a2, u4b2, d_sca2, d_scb2, u4a3, u4b3, d_sca3, d_scb3, xb + 1u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum, &a1, &b1, &c1, &d1);
        if (batch > 2u) q6k_swar_lane_dot_row4_tok(u4a0, u4b0, d_sca0, d_scb0, u4a1, u4b1, d_sca1, d_scb1, u4a2, u4b2, d_sca2, d_scb2, u4a3, u4b3, d_sca3, d_scb3, xb + 2u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum, &a2, &b2, &c2, &d2);
        if (batch > 3u) q6k_swar_lane_dot_row4_tok(u4a0, u4b0, d_sca0, d_scb0, u4a1, u4b1, d_sca1, d_scb1, u4a2, u4b2, d_sca2, d_scb2, u4a3, u4b3, d_sca3, d_scb3, xb + 3u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum, &a3, &b3, &c3, &d3);
        if (batch > 4u) q6k_swar_lane_dot_row4_tok(u4a0, u4b0, d_sca0, d_scb0, u4a1, u4b1, d_sca1, d_scb1, u4a2, u4b2, d_sca2, d_scb2, u4a3, u4b3, d_sca3, d_scb3, xb + 4u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum, &a4, &b4, &c4, &d4);
        if (batch > 5u) q6k_swar_lane_dot_row4_tok(u4a0, u4b0, d_sca0, d_scb0, u4a1, u4b1, d_sca1, d_scb1, u4a2, u4b2, d_sca2, d_scb2, u4a3, u4b3, d_sca3, d_scb3, xb + 5u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum, &a5, &b5, &c5, &d5);
        if (batch > 6u) q6k_swar_lane_dot_row4_tok(u4a0, u4b0, d_sca0, d_scb0, u4a1, u4b1, d_sca1, d_scb1, u4a2, u4b2, d_sca2, d_scb2, u4a3, u4b3, d_sca3, d_scb3, xb + 6u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum, &a6, &b6, &c6, &d6);
        if (batch > 7u) q6k_swar_lane_dot_row4_tok(u4a0, u4b0, d_sca0, d_scb0, u4a1, u4b1, d_sca1, d_scb1, u4a2, u4b2, d_sca2, d_scb2, u4a3, u4b3, d_sca3, d_scb3, xb + 7u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum, &a7, &b7, &c7, &d7);
        if (batch > 8u) q6k_swar_lane_dot_row4_tok(u4a0, u4b0, d_sca0, d_scb0, u4a1, u4b1, d_sca1, d_scb1, u4a2, u4b2, d_sca2, d_scb2, u4a3, u4b3, d_sca3, d_scb3, xb + 8u * x_row_stride, n_half, q_odd, k, bs_sh, do_bsum, &a8, &b8, &c8, &d8);
    }
    a0 = acme_warp_sum(a0); a1 = acme_warp_sum(a1); a2 = acme_warp_sum(a2);
    a3 = acme_warp_sum(a3); a4 = acme_warp_sum(a4); a5 = acme_warp_sum(a5);
    a6 = acme_warp_sum(a6); a7 = acme_warp_sum(a7); a8 = acme_warp_sum(a8);
    b0 = acme_warp_sum(b0); b1 = acme_warp_sum(b1); b2 = acme_warp_sum(b2);
    b3 = acme_warp_sum(b3); b4 = acme_warp_sum(b4); b5 = acme_warp_sum(b5);
    b6 = acme_warp_sum(b6); b7 = acme_warp_sum(b7); b8 = acme_warp_sum(b8);
    c0 = acme_warp_sum(c0); c1 = acme_warp_sum(c1); c2 = acme_warp_sum(c2);
    c3 = acme_warp_sum(c3); c4 = acme_warp_sum(c4); c5 = acme_warp_sum(c5);
    c6 = acme_warp_sum(c6); c7 = acme_warp_sum(c7); c8 = acme_warp_sum(c8);
    d0 = acme_warp_sum(d0); d1 = acme_warp_sum(d1); d2 = acme_warp_sum(d2);
    d3 = acme_warp_sum(d3); d4 = acme_warp_sum(d4); d5 = acme_warp_sum(d5);
    d6 = acme_warp_sum(d6); d7 = acme_warp_sum(d7); d8 = acme_warp_sum(d8);
    if (lane == 0u) {
        if (accum_y != 0u) {
            if (batch > 0u) { float* p = y_out + 0u * out_dim + local_row0; p[0] += a0; p[1] += b0; p[2] += c0; p[3] += d0; }
            if (batch > 1u) { float* p = y_out + 1u * out_dim + local_row0; p[0] += a1; p[1] += b1; p[2] += c1; p[3] += d1; }
            if (batch > 2u) { float* p = y_out + 2u * out_dim + local_row0; p[0] += a2; p[1] += b2; p[2] += c2; p[3] += d2; }
            if (batch > 3u) { float* p = y_out + 3u * out_dim + local_row0; p[0] += a3; p[1] += b3; p[2] += c3; p[3] += d3; }
            if (batch > 4u) { float* p = y_out + 4u * out_dim + local_row0; p[0] += a4; p[1] += b4; p[2] += c4; p[3] += d4; }
            if (batch > 5u) { float* p = y_out + 5u * out_dim + local_row0; p[0] += a5; p[1] += b5; p[2] += c5; p[3] += d5; }
            if (batch > 6u) { float* p = y_out + 6u * out_dim + local_row0; p[0] += a6; p[1] += b6; p[2] += c6; p[3] += d6; }
            if (batch > 7u) { float* p = y_out + 7u * out_dim + local_row0; p[0] += a7; p[1] += b7; p[2] += c7; p[3] += d7; }
            if (batch > 8u) { float* p = y_out + 8u * out_dim + local_row0; p[0] += a8; p[1] += b8; p[2] += c8; p[3] += d8; }
        } else {
            if (batch > 0u) { float* p = y_out + 0u * out_dim + local_row0; p[0] = a0; p[1] = b0; p[2] = c0; p[3] = d0; }
            if (batch > 1u) { float* p = y_out + 1u * out_dim + local_row0; p[0] = a1; p[1] = b1; p[2] = c1; p[3] = d1; }
            if (batch > 2u) { float* p = y_out + 2u * out_dim + local_row0; p[0] = a2; p[1] = b2; p[2] = c2; p[3] = d2; }
            if (batch > 3u) { float* p = y_out + 3u * out_dim + local_row0; p[0] = a3; p[1] = b3; p[2] = c3; p[3] = d3; }
            if (batch > 4u) { float* p = y_out + 4u * out_dim + local_row0; p[0] = a4; p[1] = b4; p[2] = c4; p[3] = d4; }
            if (batch > 5u) { float* p = y_out + 5u * out_dim + local_row0; p[0] = a5; p[1] = b5; p[2] = c5; p[3] = d5; }
            if (batch > 6u) { float* p = y_out + 6u * out_dim + local_row0; p[0] = a6; p[1] = b6; p[2] = c6; p[3] = d6; }
            if (batch > 7u) { float* p = y_out + 7u * out_dim + local_row0; p[0] = a7; p[1] = b7; p[2] = c7; p[3] = d7; }
            if (batch > 8u) { float* p = y_out + 8u * out_dim + local_row0; p[0] = a8; p[1] = b8; p[2] = c8; p[3] = d8; }
        }
    }
}

// 2-row/warp (8 rows/block) uint4 (LDG.E.128) vectorized Q4_K Small-Batch MMQ (2 <= B <= 9).
extern "C" __global__ __launch_bounds__(128, 4) void acme_mmq_small_q4_k_dp4a(
    const uint8_t* w,
    const uint32_t* x_q8,
    float* y_out,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t batch,
    uint32_t accum_y
) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * (blockDim.x >> 5u) + warp) * 2u;
    if (row0 >= out_dim) return;
    const uint32_t nb = in_dim >> 8u;
    const size_t rb = static_cast<size_t>(nb) * 144u;
    if (row0 + 1u < out_dim) {
        q4k_small_row2_dot(
            w + static_cast<size_t>(row0) * rb,
            w + static_cast<size_t>(row0 + 1u) * rb,
            x_q8, y_out, nb, out_dim, row0, batch, accum_y, lane
        );
    } else {
        q4k_small_row_dot(
            w + static_cast<size_t>(row0) * rb,
            x_q8, y_out, nb, out_dim, row0, batch, accum_y, lane
        );
    }
}

// 4-row/warp (16 rows/block) Paired-Quadrant SWAR Q6_K Small-Batch MMQ (2 <= B <= 9).
extern "C" __global__ __launch_bounds__(128, 4) void acme_mmq_small_q6_k_dp4a(
    const uint8_t* w,
    const uint32_t* x_q8,
    float* y_out,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t batch,
    uint32_t accum_y
) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * (blockDim.x >> 5u) + warp) * 4u;
    if (row0 >= out_dim) return;
    const uint32_t nb = in_dim >> 8u;
    const size_t rb = static_cast<size_t>(nb) * 212u;
    if (row0 + 3u < out_dim) {
        q6k_small_row4_dot(
            w + static_cast<size_t>(row0) * rb,
            w + static_cast<size_t>(row0 + 1u) * rb,
            w + static_cast<size_t>(row0 + 2u) * rb,
            w + static_cast<size_t>(row0 + 3u) * rb,
            x_q8, y_out, nb, out_dim, row0, batch, accum_y, lane
        );
    } else if (row0 + 1u < out_dim) {
        q6k_small_row2_dot(
            w + static_cast<size_t>(row0) * rb,
            w + static_cast<size_t>(row0 + 1u) * rb,
            x_q8, y_out, nb, out_dim, row0, batch, accum_y, lane
        );
        if (row0 + 2u < out_dim) {
            q6k_small_row_dot(
                w + static_cast<size_t>(row0 + 2u) * rb,
                x_q8, y_out, nb, out_dim, row0 + 2u, batch, accum_y, lane
            );
        }
    } else {
        q6k_small_row_dot(
            w + static_cast<size_t>(row0) * rb,
            x_q8, y_out, nb, out_dim, row0, batch, accum_y, lane
        );
    }
}

// Fused multi-projection Small-Batch MMQ (`2 <= B <= 9`): Q+K+V (optional Q6_K V) or Gate+Up in 1 launch.
// Grid: `(ceil((out0 + out1 + out2) / 8), 1, 1)`, Block: `(128, 1, 1)` (8 rows/block, 2 rows/warp).
extern "C" __global__ __launch_bounds__(128, 4) void acme_mmq_small_q4_k_multi_dp4a(
    const uint8_t* w0,
    float* y0,
    uint32_t out0,
    const uint8_t* w1,
    float* y1,
    uint32_t out1,
    const uint8_t* w2,
    float* y2,
    uint32_t out2,
    const uint32_t* x_q8,
    uint32_t in_dim,
    uint32_t batch,
    uint32_t ty2
) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row0 = (blockIdx.x * (blockDim.x >> 5u) + warp) * 2u;
    const uint32_t total = out0 + out1 + out2;
    if (row0 >= total) return;
    const uint32_t nb = in_dim >> 8u;
    const size_t q4_rb = static_cast<size_t>(nb) * 144u;
    const size_t q6_rb = static_cast<size_t>(nb) * 212u;

    if (row0 + 1u < out0) {
        q4k_small_row2_dot(
            w0 + static_cast<size_t>(row0) * q4_rb,
            w0 + static_cast<size_t>(row0 + 1u) * q4_rb,
            x_q8, y0, nb, out0, row0, batch, 0u, lane
        );
        return;
    }
    if (row0 >= out0 && row0 + 1u < out0 + out1) {
        const uint32_t lr = row0 - out0;
        q4k_small_row2_dot(
            w1 + static_cast<size_t>(lr) * q4_rb,
            w1 + static_cast<size_t>(lr + 1u) * q4_rb,
            x_q8, y1, nb, out1, lr, batch, 0u, lane
        );
        return;
    }
    if (row0 >= out0 + out1 && row0 + 1u < total) {
        const uint32_t lr = row0 - out0 - out1;
        if (ty2 == ACME_TY_Q6_K) {
            q6k_small_row2_dot(
                w2 + static_cast<size_t>(lr) * q6_rb,
                w2 + static_cast<size_t>(lr + 1u) * q6_rb,
                x_q8, y2, nb, out2, lr, batch, 0u, lane
            );
        } else {
            q4k_small_row2_dot(
                w2 + static_cast<size_t>(lr) * q4_rb,
                w2 + static_cast<size_t>(lr + 1u) * q4_rb,
                x_q8, y2, nb, out2, lr, batch, 0u, lane
            );
        }
        return;
    }

#pragma unroll
    for (uint32_t s = 0u; s < 2u; ++s) {
        const uint32_t row = row0 + s;
        if (row >= total) break;
        if (row < out0) {
            q4k_small_row_dot(
                w0 + static_cast<size_t>(row) * q4_rb,
                x_q8, y0, nb, out0, row, batch, 0u, lane
            );
        } else if (row < out0 + out1) {
            const uint32_t lr = row - out0;
            q4k_small_row_dot(
                w1 + static_cast<size_t>(lr) * q4_rb,
                x_q8, y1, nb, out1, lr, batch, 0u, lane
            );
        } else {
            const uint32_t lr = row - out0 - out1;
            if (ty2 == ACME_TY_Q6_K) {
                q6k_small_row_dot(
                    w2 + static_cast<size_t>(lr) * q6_rb,
                    x_q8, y2, nb, out2, lr, batch, 0u, lane
                );
            } else {
                q4k_small_row_dot(
                    w2 + static_cast<size_t>(lr) * q4_rb,
                    x_q8, y2, nb, out2, lr, batch, 0u, lane
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Generic macro: 32-elem block Small-Batch Verify MMQ (2 <= B <= 9)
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
