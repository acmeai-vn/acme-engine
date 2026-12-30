#include "common.cuh"
#include <mma.h>

// Row-slice dequantization kernels preparing FP16 scratch tiles for `cuBLASLt`
// Tensor Core GEMMs (`CUBLAS_COMPUTE_32F`) when `ACME_CUDA_PREFILL_MODE=cublas`.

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

DEFINE_DEQUANT_F16(acme_dequant_f16_q4_k, ACME_TY_Q4_K, (in_dim >> 8u) * 144u)
DEFINE_DEQUANT_F16(acme_dequant_f16_q6_k, ACME_TY_Q6_K, (in_dim >> 8u) * 212u)
DEFINE_DEQUANT_F16(acme_dequant_f16_q4_0, ACME_TY_Q4_0, (in_dim >> 5u) * 20u)
DEFINE_DEQUANT_F16(acme_dequant_f16_q8_0, ACME_TY_Q8_0, (in_dim >> 5u) * 36u)
DEFINE_DEQUANT_F16(acme_dequant_f16_q5_0, ACME_TY_Q5_0, (in_dim >> 5u) * 24u)
DEFINE_DEQUANT_F16(acme_dequant_f16_iq4_nl, ACME_TY_IQ4_NL, (in_dim >> 5u) * 20u)
DEFINE_DEQUANT_F16(acme_dequant_f16_f32, ACME_TY_F32, in_dim * 4u)

// Fused WMMA Tensor Core MMQ prefill (`sm_75+`, default prefill path).
// Dequantizes packed weights straight into shared memory with 0 intermediate VRAM writes
// and converts FP32 activations directly to FP16 on load (skipping `acme_f32_to_f16`).
// Computes row-major `Y[batch, out_dim] = X[batch, in_dim] * W[out_dim, in_dim]^T`.
// Block tile: BM=64, BN=64, BK=32; 4 warps (128 threads, 2x2 warp grid, 4x 16x16 tiles/warp).
// Shared memory: 5120 + 5120 + 4096 = 14336 bytes (14 KB, padded stride 40 for bank-conflict freedom).
// Grid: `(div_ceil(out_dim, 64), div_ceil(batch, 64), 1)`, Block: `(128, 1, 1)`.

#define ACME_MMQ_BM 64u
#define ACME_MMQ_BN 64u
#define ACME_MMQ_BK 32u
#define ACME_MMQ_LD_SH 40u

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

    for (uint32_t k0 = 0u; k0 < in_dim; k0 += ACME_MMQ_BK) {
        // Cooperative load X[BM, BK] -> sA (FP32 -> FP16 on the fly).
#pragma unroll
        for (uint32_t idx = tid; idx < ACME_MMQ_BM * ACME_MMQ_BK; idx += 128u) {
            const uint32_t lm = idx >> 5u;
            const uint32_t lk = idx & 31u;
            const uint32_t gm = block_m + lm;
            const uint32_t gk = k0 + lk;
            sA[lm][lk] = (gm < batch && gk < in_dim)
                ? __float2half_rn(x[static_cast<size_t>(gm) * in_dim + gk])
                : zero_h;
        }

        // Cooperative dequantize W[BN, BK] -> sB (1 warp per 32-element block/sub-block).
        const uint32_t gk = k0 + lane;
        const bool k_valid = (gk < in_dim);
#pragma unroll
        for (uint32_t ln = warp_id; ln < ACME_MMQ_BN; ln += 4u) {
            const uint32_t gn = block_n + ln;
            if (gn < out_dim && k_valid) {
                const uint8_t* src_row = w + static_cast<size_t>(gn) * row_bytes;
                sB[ln][lane] = __float2half_rn(acme_dequant_elem(src_row, TY, gk));
            } else {
                sB[ln][lane] = zero_h;
            }
        }

        __syncthreads();

        // 2 WMMA K-steps (ks = 0, 16). `sB` loaded col_major reads sB[n][k] = W[n, k] -> X * W^T.
#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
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

    // Epilogue: store each 16x16 accumulator via per-warp shared staging with exact bounds checks.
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
