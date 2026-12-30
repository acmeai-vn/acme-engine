#include "common.cuh"

// Row-slice dequantization kernels preparing FP16 scratch tiles for `cuBLASLt`
// Tensor Core GEMMs (`CUBLAS_COMPUTE_32F`) during prefill (`batch >= 10`).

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
