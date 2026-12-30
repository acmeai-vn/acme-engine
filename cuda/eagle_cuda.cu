#include "common.cuh"

// Gathers the 3 tapped `post_ffn` layers for `slot` from target's `tap_buf` into
// contiguous `feat3d[3 * d_model]`.
extern "C" __global__ void acme_eagle_gather_tap3(
    const float* tap_buf,
    float* feat3d,
    uint32_t slot,
    uint32_t max_batch,
    uint32_t d_model
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3u * d_model) {
        return;
    }
    const uint32_t tap_idx = i / d_model;
    const uint32_t col = i - tap_idx * d_model;
    const size_t src_off = (static_cast<size_t>(tap_idx) * max_batch + slot) * d_model + col;
    feat3d[i] = tap_buf[src_off];
}

// Applies `norm_emb(emb)` and `norm_feat(prev_feat)`, concatenating into `out_2d[2 * d_model]`.
extern "C" __global__ void acme_eagle_concat_norm(
    const float* emb,
    const float* prev_feat,
    const float* norm_emb,
    const float* norm_feat,
    float* out_2d,
    uint32_t d_model,
    float eps
) {
    const uint32_t branch = blockIdx.x; // 0 = emb, 1 = prev_feat
    if (branch >= 2u) {
        return;
    }
    const float* src = (branch == 0u) ? emb : prev_feat;
    const float* w = (branch == 0u) ? norm_emb : norm_feat;
    float* dst = out_2d + static_cast<size_t>(branch) * d_model;

    float sum_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < d_model; i += blockDim.x) {
        const float v = src[i];
        sum_sq += v * v;
    }
    sum_sq = acme_warp_sum(sum_sq);

    __shared__ float warp_sums[8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t num_warps = (blockDim.x + 31u) >> 5u;
    if (lane == 0u) {
        warp_sums[warp] = sum_sq;
    }
    __syncthreads();

    if (warp == 0u) {
        float total = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        total = acme_warp_sum(total);
        if (lane == 0u) {
            warp_sums[0] = rsqrtf(total / static_cast<float>(d_model) + eps);
        }
    }
    __syncthreads();

    const float scale = warp_sums[0];
    for (uint32_t i = threadIdx.x; i < d_model; i += blockDim.x) {
        dst[i] = src[i] * scale * w[i];
    }
}
