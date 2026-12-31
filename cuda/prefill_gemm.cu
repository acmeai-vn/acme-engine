#include "common.cuh"
#include <mma.h>

// Row-slice dequantization kernels preparing FP16 scratch tiles for `cuBLASLt`
// Tensor Core GEMMs (`CUBLAS_COMPUTE_32F`) when `ACME_CUDA_PREFILL_MODE=cublas`.

extern "C" __global__ __launch_bounds__(256, 4) void acme_dequant_f16_q4_k(
    const uint8_t* w,
    uint16_t* dst_f16,
    uint32_t in_dim,
    uint32_t row_start,
    uint32_t n_rows
) {
    const uint32_t r = blockIdx.y;
    if (r >= n_rows) return;
    const uint32_t nb = in_dim >> 8u;
    const uint8_t* src_row = w + static_cast<size_t>(row_start + r) * nb * 144u;
    uint16_t* dst_row = dst_f16 + static_cast<size_t>(r) * in_dim;
    // 1 uint32_t qs word per thread -> 8 FP16 outputs (2 aligned uint2 stores).
    const uint32_t total_words = nb * 32u;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_words;
         idx += gridDim.x * blockDim.x) {
        const uint32_t sb = idx >> 5u;
        const uint32_t w_in_sb = idx & 31u;
        const uint32_t group64 = w_in_sb >> 3u;
        const uint32_t k = w_in_sb & 7u;
        const uint32_t* bp32 = reinterpret_cast<const uint32_t*>(src_row + static_cast<size_t>(sb) * 144u);
        const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(bp32));
        const float2 dd = acme_unpack_f16x2(hdr.x);
        uint32_t sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
        acme_q4k_scale_min_words(group64 * 2u + 0u, hdr.y, hdr.z, hdr.w, &sc0, &m0);
        acme_q4k_scale_min_words(group64 * 2u + 1u, hdr.y, hdr.z, hdr.w, &sc1, &m1);
        const float ds0 = dd.x * static_cast<float>(sc0);
        const float dm0 = dd.y * static_cast<float>(m0);
        const float ds1 = dd.x * static_cast<float>(sc1);
        const float dm1 = dd.y * static_cast<float>(m1);
        const uint32_t qword = __ldg(&bp32[4u + w_in_sb]);
        const uint32_t b0 = (qword >> 0u) & 0xFFu;
        const uint32_t b1 = (qword >> 8u) & 0xFFu;
        const uint32_t b2 = (qword >> 16u) & 0xFFu;
        const uint32_t b3 = (qword >> 24u) & 0xFFu;
        const uint2 lo_v = make_uint2(
            acme_pack_f16x2(ds0 * static_cast<float>(b0 & 0x0Fu) - dm0,
                            ds0 * static_cast<float>(b1 & 0x0Fu) - dm0),
            acme_pack_f16x2(ds0 * static_cast<float>(b2 & 0x0Fu) - dm0,
                            ds0 * static_cast<float>(b3 & 0x0Fu) - dm0)
        );
        const uint2 hi_v = make_uint2(
            acme_pack_f16x2(ds1 * static_cast<float>(b0 >> 4u) - dm1,
                            ds1 * static_cast<float>(b1 >> 4u) - dm1),
            acme_pack_f16x2(ds1 * static_cast<float>(b2 >> 4u) - dm1,
                            ds1 * static_cast<float>(b3 >> 4u) - dm1)
        );
        const uint32_t dst_base = sb * 256u + group64 * 64u + k * 4u;
        reinterpret_cast<uint2*>(dst_row + dst_base)[0] = lo_v;
        reinterpret_cast<uint2*>(dst_row + dst_base + 32u)[0] = hi_v;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void acme_dequant_f16_q6_k(
    const uint8_t* w,
    uint16_t* dst_f16,
    uint32_t in_dim,
    uint32_t row_start,
    uint32_t n_rows
) {
    const uint32_t r = blockIdx.y;
    if (r >= n_rows) return;
    const uint32_t nb = in_dim >> 8u;
    const uint8_t* src_row = w + static_cast<size_t>(row_start + r) * nb * 212u;
    uint16_t* dst_row = dst_f16 + static_cast<size_t>(r) * in_dim;
    // 1 uint32_t word group per thread -> 8 FP16 outputs (2 aligned uint2 stores).
    const uint32_t total_words = nb * 32u;
    for (uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_words;
         idx += gridDim.x * blockDim.x) {
        const uint32_t sb = idx >> 5u;
        const uint32_t w_in_sb = idx & 31u;
        const uint32_t n_half = w_in_sb >> 4u;
        const uint32_t pair_q = (w_in_sb >> 3u) & 1u;
        const uint32_t k = w_in_sb & 7u;
        const uint32_t is = k >> 2u;
        const uint8_t* bp = src_row + static_cast<size_t>(sb) * 212u;
        const uint32_t* bp32 = reinterpret_cast<const uint32_t*>(bp);
        const uint32_t* ql32 = bp32;
        const uint32_t* qh32 = bp32 + 32u;
        const float d = acme_f16_bits_to_f32(static_cast<uint16_t>(__ldg(&bp32[52]) & 0xFFFFu));
        const uint32_t ql_sh = pair_q * 4u;
        const uint32_t quad0 = pair_q * 2u;
        const uint32_t ql0_w = __ldg(&ql32[n_half * 16u + k]);
        const uint32_t ql1_w = __ldg(&ql32[n_half * 16u + 8u + k]);
        const uint32_t qh_w = __ldg(&qh32[n_half * 8u + k]);
        const uint32_t sc_w = __ldg(&bp32[48u + n_half * 2u + pair_q]);
        const int sc0 = static_cast<int>(static_cast<int8_t>((sc_w >> (is * 8u)) & 0xFFu));
        const int sc1 = static_cast<int>(static_cast<int8_t>((sc_w >> (16u + is * 8u)) & 0xFFu));
        const float d0 = d * static_cast<float>(sc0);
        const float d1 = d * static_cast<float>(sc1);
        const uint32_t q0_sh = quad0 * 2u;
        const uint32_t q1_sh = (quad0 + 1u) * 2u;
        const int q0_0 = static_cast<int>((((ql0_w >> 0u) >> ql_sh) & 0x0Fu) | ((((qh_w >> 0u) >> q0_sh) & 3u) << 4u)) - 32;
        const int q0_1 = static_cast<int>((((ql0_w >> 8u) >> ql_sh) & 0x0Fu) | ((((qh_w >> 8u) >> q0_sh) & 3u) << 4u)) - 32;
        const int q0_2 = static_cast<int>((((ql0_w >> 16u) >> ql_sh) & 0x0Fu) | ((((qh_w >> 16u) >> q0_sh) & 3u) << 4u)) - 32;
        const int q0_3 = static_cast<int>((((ql0_w >> 24u) >> ql_sh) & 0x0Fu) | ((((qh_w >> 24u) >> q0_sh) & 3u) << 4u)) - 32;
        const int q1_0 = static_cast<int>((((ql1_w >> 0u) >> ql_sh) & 0x0Fu) | ((((qh_w >> 0u) >> q1_sh) & 3u) << 4u)) - 32;
        const int q1_1 = static_cast<int>((((ql1_w >> 8u) >> ql_sh) & 0x0Fu) | ((((qh_w >> 8u) >> q1_sh) & 3u) << 4u)) - 32;
        const int q1_2 = static_cast<int>((((ql1_w >> 16u) >> ql_sh) & 0x0Fu) | ((((qh_w >> 16u) >> q1_sh) & 3u) << 4u)) - 32;
        const int q1_3 = static_cast<int>((((ql1_w >> 24u) >> ql_sh) & 0x0Fu) | ((((qh_w >> 24u) >> q1_sh) & 3u) << 4u)) - 32;
        const uint2 lo_v = make_uint2(
            acme_pack_f16x2(d0 * static_cast<float>(q0_0), d0 * static_cast<float>(q0_1)),
            acme_pack_f16x2(d0 * static_cast<float>(q0_2), d0 * static_cast<float>(q0_3))
        );
        const uint2 hi_v = make_uint2(
            acme_pack_f16x2(d1 * static_cast<float>(q1_0), d1 * static_cast<float>(q1_1)),
            acme_pack_f16x2(d1 * static_cast<float>(q1_2), d1 * static_cast<float>(q1_3))
        );
        const uint32_t dst_base = sb * 256u + n_half * 128u + pair_q * 64u + k * 4u;
        reinterpret_cast<uint2*>(dst_row + dst_base)[0] = lo_v;
        reinterpret_cast<uint2*>(dst_row + dst_base + 32u)[0] = hi_v;
    }
}

#define DEFINE_DEQUANT_F16(NAME, TY_CODE, ROW_BYTES_EXPR) \
extern "C" __global__ void NAME( \
    const uint8_t* w, \
    uint16_t* dst_f16, \
    uint32_t in_dim, \
    uint32_t row_start, \
    uint32_t n_rows \
) { \
    const uint32_t r = blockIdx.y; \
    if (r >= n_rows) return; \
    const uint32_t row_bytes = (ROW_BYTES_EXPR); \
    const uint8_t* src_row = w + static_cast<size_t>(row_start + r) * row_bytes; \
    uint16_t* dst_row = dst_f16 + static_cast<size_t>(r) * in_dim; \
    for (uint32_t col = blockIdx.x * blockDim.x + threadIdx.x; \
         col < in_dim; \
         col += gridDim.x * blockDim.x) { \
        dst_row[col] = acme_f32_to_f16_bits(acme_dequant_elem(src_row, (TY_CODE), col)); \
    } \
}

DEFINE_DEQUANT_F16(acme_dequant_f16_q4_0, ACME_TY_Q4_0, (in_dim >> 5u) * 20u)
DEFINE_DEQUANT_F16(acme_dequant_f16_q8_0, ACME_TY_Q8_0, (in_dim >> 5u) * 36u)
DEFINE_DEQUANT_F16(acme_dequant_f16_q5_0, ACME_TY_Q5_0, (in_dim >> 5u) * 24u)
DEFINE_DEQUANT_F16(acme_dequant_f16_iq4_nl, ACME_TY_IQ4_NL, (in_dim >> 5u) * 20u)
DEFINE_DEQUANT_F16(acme_dequant_f16_f32, ACME_TY_F32, in_dim * 4u)

// Fused WMMA Tensor Core MMQ prefill (`sm_75+`, default prefill path).
// Tile: BM=64, BN=64, BK=64, LD_SH=72 (22.5 KB shared memory, 16-byte aligned).
// Uses `float4` loads for sA, single-read paired dequant for Q4_K/Q6_K sB, and zero-roundtrip F16.
// Grid: `(div_ceil(out_dim, 64), div_ceil(batch, 64), 1)`, Block: `(128, 1, 1)`.

#define ACME_MMQ_BM 64u
#define ACME_MMQ_BN 64u
#define ACME_MMQ_BK 64u
#define ACME_MMQ_LD_SH 72u

template <uint32_t TY>
__device__ __forceinline__ void dequant_sB_row64(
    const uint8_t* src_row,
    uint32_t k0,
    uint32_t in_dim,
    uint32_t lane,
    half* dst_row
) {
    const half zero_h = __float2half(0.0f);
    if (TY == ACME_TY_Q4_K && k0 + 64u <= in_dim) {
        const uint32_t sb = k0 >> 8u;
        const uint32_t group64 = (k0 & 255u) >> 6u;
        const uint32_t* bp32 = reinterpret_cast<const uint32_t*>(src_row + static_cast<size_t>(sb) * 144u);
        const float2 dd = acme_unpack_f16x2(bp32[0]);
        const uint8_t* scales = reinterpret_cast<const uint8_t*>(bp32 + 1u);
        uint32_t sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
        acme_q4k_scale_min(group64 * 2u + 0u, scales, &sc0, &m0);
        acme_q4k_scale_min(group64 * 2u + 1u, scales, &sc1, &m1);
        const float ds0 = dd.x * static_cast<float>(sc0);
        const float dm0 = dd.y * static_cast<float>(m0);
        const float ds1 = dd.x * static_cast<float>(sc1);
        const float dm1 = dd.y * static_cast<float>(m1);
        const uint32_t qword = bp32[4u + group64 * 8u + (lane >> 2u)];
        const uint32_t qbyte = (qword >> ((lane & 3u) * 8u)) & 0xFFu;
        dst_row[lane] = __float2half_rn(ds0 * static_cast<float>(qbyte & 0x0Fu) - dm0);
        dst_row[lane + 32u] = __float2half_rn(ds1 * static_cast<float>(qbyte >> 4u) - dm1);
        return;
    }
    if (TY == ACME_TY_Q6_K && k0 + 64u <= in_dim) {
        const uint32_t sb = k0 >> 8u;
        const uint32_t n_half = (k0 & 255u) >> 7u;
        const uint32_t pair_q = (k0 & 127u) >> 6u;
        const uint32_t quad0 = pair_q * 2u;
        const uint32_t ql_sh = pair_q * 4u;
        const uint32_t is = lane >> 4u;
        const uint8_t* bp = src_row + static_cast<size_t>(sb) * 212u;
        const uint32_t* bp32 = reinterpret_cast<const uint32_t*>(bp);
        const int8_t* sc = reinterpret_cast<const int8_t*>(bp + 192u);
        const float d = acme_f16_bits_to_f32(static_cast<uint16_t>(bp32[52] & 0xFFFFu));
        const uint32_t ql0_b = (bp[n_half * 64u + lane] >> ql_sh) & 0x0Fu;
        const uint32_t ql1_b = (bp[n_half * 64u + 32u + lane] >> ql_sh) & 0x0Fu;
        const uint32_t qh_b = bp[128u + n_half * 32u + lane];
        const int q0 = static_cast<int>(ql0_b | (((qh_b >> (quad0 * 2u)) & 3u) << 4u)) - 32;
        const int q1 = static_cast<int>(ql1_b | (((qh_b >> ((quad0 + 1u) * 2u)) & 3u) << 4u)) - 32;
        dst_row[lane] = __float2half_rn(d * static_cast<float>(sc[n_half * 8u + quad0 * 2u + is]) * static_cast<float>(q0));
        dst_row[lane + 32u] = __float2half_rn(d * static_cast<float>(sc[n_half * 8u + (quad0 + 1u) * 2u + is]) * static_cast<float>(q1));
        return;
    }
    if (TY == ACME_TY_F16) {
        const uint16_t* hp = reinterpret_cast<const uint16_t*>(src_row);
        const uint32_t g0 = k0 + lane;
        const uint32_t g1 = g0 + 32u;
        dst_row[lane] = (g0 < in_dim) ? __ushort_as_half(hp[g0]) : zero_h;
        dst_row[lane + 32u] = (g1 < in_dim) ? __ushort_as_half(hp[g1]) : zero_h;
        return;
    }
    if (TY == ACME_TY_Q4_0 && k0 + 64u <= in_dim) {
        const uint32_t blk0 = k0 >> 5u;
        const uint32_t* w0 = reinterpret_cast<const uint32_t*>(src_row + static_cast<size_t>(blk0) * 20u);
        const uint32_t* w1 = w0 + 5u;
        const float d0 = acme_f16_bits_to_f32(static_cast<uint16_t>(w0[0] & 0xFFFFu));
        const float d1 = acme_f16_bits_to_f32(static_cast<uint16_t>(w1[0] & 0xFFFFu));
        const uint8_t* p0 = reinterpret_cast<const uint8_t*>(w0) + 2u + (lane & 15u);
        const uint8_t* p1 = reinterpret_cast<const uint8_t*>(w1) + 2u + (lane & 15u);
        const int q0 = static_cast<int>((lane < 16u) ? (*p0 & 0x0Fu) : (*p0 >> 4u)) - 8;
        const int q1 = static_cast<int>((lane < 16u) ? (*p1 & 0x0Fu) : (*p1 >> 4u)) - 8;
        dst_row[lane] = __float2half_rn(d0 * static_cast<float>(q0));
        dst_row[lane + 32u] = __float2half_rn(d1 * static_cast<float>(q1));
        return;
    }
    if (TY == ACME_TY_Q8_0 && k0 + 64u <= in_dim) {
        const uint32_t blk0 = k0 >> 5u;
        const uint32_t* w0 = reinterpret_cast<const uint32_t*>(src_row + static_cast<size_t>(blk0) * 36u);
        const uint32_t* w1 = w0 + 9u;
        const float d0 = acme_f16_bits_to_f32(static_cast<uint16_t>(w0[0] & 0xFFFFu));
        const float d1 = acme_f16_bits_to_f32(static_cast<uint16_t>(w1[0] & 0xFFFFu));
        const int8_t q0 = reinterpret_cast<const int8_t*>(w0)[2u + lane];
        const int8_t q1 = reinterpret_cast<const int8_t*>(w1)[2u + lane];
        dst_row[lane] = __float2half_rn(d0 * static_cast<float>(q0));
        dst_row[lane + 32u] = __float2half_rn(d1 * static_cast<float>(q1));
        return;
    }
    const uint32_t g0 = k0 + lane;
    const uint32_t g1 = g0 + 32u;
    dst_row[lane] = (g0 < in_dim) ? __float2half_rn(acme_dequant_elem(src_row, TY, g0)) : zero_h;
    dst_row[lane + 32u] = (g1 < in_dim) ? __float2half_rn(acme_dequant_elem(src_row, TY, g1)) : zero_h;
}

template <uint32_t TY>
__device__ __forceinline__ void acme_mmq_prefill_impl(
    const uint8_t* w,
    const float* x,
    float* y,
    uint32_t in_dim,
    uint32_t out_dim,
    uint32_t batch,
    uint32_t row_bytes,
    uint32_t accum_y
) {
    using namespace nvcuda;

    __shared__ __align__(16) half sA[ACME_MMQ_BM][ACME_MMQ_LD_SH];
    __shared__ __align__(16) half sB[ACME_MMQ_BN][ACME_MMQ_LD_SH];
    __shared__ __align__(16) float sC[4][256];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t warp_m = warp_id >> 1u;
    const uint32_t warp_n = warp_id & 1u;

    const uint32_t block_n = blockIdx.x * ACME_MMQ_BN;
    const uint32_t block_m = blockIdx.y * ACME_MMQ_BM;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::fill_fragment(acc[i][j], 0.0f);
        }
    }

    const half zero_h = __float2half(0.0f);
    const bool x_vec4_ok = ((in_dim & 3u) == 0u);

    for (uint32_t k0 = 0u; k0 < in_dim; k0 += ACME_MMQ_BK) {
        // Cooperative load X[64, 64] -> sA (float4 vectorized when aligned).
        if (x_vec4_ok && (k0 + 64u <= in_dim)) {
#pragma unroll
            for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
                const uint32_t lm = idx >> 4u;
                const uint32_t lk = (idx & 15u) << 2u;
                const uint32_t gm = block_m + lm;
                if (gm < batch) {
                    const float4 xf = reinterpret_cast<const float4*>(x + static_cast<size_t>(gm) * in_dim + k0 + lk)[0];
                    sA[lm][lk + 0u] = __float2half_rn(xf.x);
                    sA[lm][lk + 1u] = __float2half_rn(xf.y);
                    sA[lm][lk + 2u] = __float2half_rn(xf.z);
                    sA[lm][lk + 3u] = __float2half_rn(xf.w);
                } else {
                    sA[lm][lk + 0u] = zero_h;
                    sA[lm][lk + 1u] = zero_h;
                    sA[lm][lk + 2u] = zero_h;
                    sA[lm][lk + 3u] = zero_h;
                }
            }
        } else {
            for (uint32_t idx = tid; idx < ACME_MMQ_BM * ACME_MMQ_BK; idx += 128u) {
                const uint32_t lm = idx >> 6u;
                const uint32_t lk = idx & 63u;
                const uint32_t gm = block_m + lm;
                const uint32_t gk = k0 + lk;
                sA[lm][lk] = (gm < batch && gk < in_dim)
                    ? __float2half_rn(x[static_cast<size_t>(gm) * in_dim + gk])
                    : zero_h;
            }
        }

        // Cooperative paired dequantize W[64, 64] -> sB (16 rows/warp).
#pragma unroll
        for (uint32_t ln = warp_id; ln < ACME_MMQ_BN; ln += 4u) {
            const uint32_t gn = block_n + ln;
            if (gn < out_dim) {
                const uint8_t* src_row = w + static_cast<size_t>(gn) * row_bytes;
                dequant_sB_row64<TY>(src_row, k0, in_dim, lane, &sB[ln][0]);
            } else {
                sB[ln][lane] = zero_h;
                sB[ln][lane + 32u] = zero_h;
            }
        }

        __syncthreads();

        // 4 WMMA K-steps (ks = 0, 16, 32, 48).
#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fragA[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fragB[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                wmma::load_matrix_sync(
                    fragA[i],
                    &sA[warp_m * 32u + static_cast<uint32_t>(i) * 16u][ks],
                    ACME_MMQ_LD_SH
                );
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::load_matrix_sync(
                    fragB[j],
                    &sB[warp_n * 32u + static_cast<uint32_t>(j) * 16u][ks],
                    ACME_MMQ_LD_SH
                );
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    wmma::mma_sync(acc[i][j], fragA[i], fragB[j], acc[i][j]);
                }
            }
        }

        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t tile_m = block_m + warp_m * 32u + static_cast<uint32_t>(i) * 16u;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t tile_n = block_n + warp_n * 32u + static_cast<uint32_t>(j) * 16u;
            wmma::store_matrix_sync(&sC[warp_id][0], acc[i][j], 16u, wmma::mem_row_major);
            __syncwarp();
            for (uint32_t e = lane; e < 256u; e += 32u) {
                const uint32_t gm = tile_m + (e >> 4u);
                const uint32_t gn = tile_n + (e & 15u);
                if (gm < batch && gn < out_dim) {
                    const size_t out_idx = static_cast<size_t>(gm) * out_dim + gn;
                    const float val = sC[warp_id][e];
                    if (accum_y != 0u) {
                        y[out_idx] += val;
                    } else {
                        y[out_idx] = val;
                    }
                }
            }
            __syncwarp();
        }
    }
}

#define DEFINE_MMQ_PREFILL(NAME, TY_CODE) \
extern "C" __global__ void NAME( \
    const uint8_t* w, \
    const float* x, \
    float* y, \
    uint32_t in_dim, \
    uint32_t out_dim, \
    uint32_t batch, \
    uint32_t row_bytes, \
    uint32_t accum_y \
) { \
    acme_mmq_prefill_impl<(TY_CODE)>(w, x, y, in_dim, out_dim, batch, row_bytes, accum_y); \
}

DEFINE_MMQ_PREFILL(acme_mmq_prefill_q4_k, ACME_TY_Q4_K)
DEFINE_MMQ_PREFILL(acme_mmq_prefill_q6_k, ACME_TY_Q6_K)
DEFINE_MMQ_PREFILL(acme_mmq_prefill_q4_0, ACME_TY_Q4_0)
DEFINE_MMQ_PREFILL(acme_mmq_prefill_q8_0, ACME_TY_Q8_0)
DEFINE_MMQ_PREFILL(acme_mmq_prefill_q5_0, ACME_TY_Q5_0)
DEFINE_MMQ_PREFILL(acme_mmq_prefill_iq4_nl, ACME_TY_IQ4_NL)
DEFINE_MMQ_PREFILL(acme_mmq_prefill_f16, ACME_TY_F16)
DEFINE_MMQ_PREFILL(acme_mmq_prefill_f32, ACME_TY_F32)
