#include "common.cuh"

// Embed `batch` token IDs into `out[batch * d_model]`.
// When `use_dev_token != 0`, reads `tokens_dev[0]` directly (for CUDA Graphs).
extern "C" __global__ void acme_embed_tokens(
    const uint8_t* table,
    const uint32_t* tokens_dev,
    uint32_t token_imm,
    uint32_t use_dev_token,
    uint32_t weight_ty,
    uint32_t row_bytes,
    uint32_t d_model,
    uint32_t vocab,
    uint32_t batch,
    float* out
) {
    const uint32_t b = blockIdx.y;
    if (b >= batch) {
        return;
    }
    const uint32_t tok = (use_dev_token != 0u) ? tokens_dev[b] : token_imm;
    const uint32_t safe_tok = (tok < vocab) ? tok : 0u;
    const uint8_t* row_ptr = table + static_cast<size_t>(safe_tok) * static_cast<size_t>(row_bytes);
    float* dst = out + static_cast<size_t>(b) * static_cast<size_t>(d_model);
    for (uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
         col < d_model;
         col += gridDim.x * blockDim.x) {
        dst[col] = acme_dequant_elem(row_ptr, weight_ty, col);
    }
}

extern "C" __global__ void acme_rmsnorm_f32(
    const float* x,
    const float* w,
    float* y,
    uint32_t d_model,
    uint32_t batch,
    float eps
) {
    const uint32_t row = blockIdx.x;
    if (row >= batch) {
        return;
    }
    const float* xr = x + static_cast<size_t>(row) * d_model;
    float* yr = y + static_cast<size_t>(row) * d_model;

    float sum_sq = 0.0f;
    if ((d_model & 3u) == 0u) {
        const uint32_t d4 = d_model >> 2u;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
            const float4 v = x4[i];
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (uint32_t i = threadIdx.x; i < d_model; i += blockDim.x) {
            const float v = xr[i];
            sum_sq += v * v;
        }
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

    float total = 0.0f;
    if (warp == 0u) {
        total = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        total = acme_warp_sum(total);
        if (lane == 0u) {
            warp_sums[0] = rsqrtf(total / static_cast<float>(d_model) + eps);
        }
    }
    __syncthreads();

    const float scale = warp_sums[0];
    if ((d_model & 3u) == 0u) {
        const uint32_t d4 = d_model >> 2u;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4* y4 = reinterpret_cast<float4*>(yr);
        for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
            const float4 xv = x4[i];
            const float4 wv = __ldg(&w4[i]);
            y4[i] = make_float4(
                xv.x * scale * wv.x,
                xv.y * scale * wv.y,
                xv.z * scale * wv.z,
                xv.w * scale * wv.w
            );
        }
    } else {
        for (uint32_t i = threadIdx.x; i < d_model; i += blockDim.x) {
            yr[i] = xr[i] * scale * w[i];
        }
    }
}

// Fused RMSNorm -> packed FP16 output (eliminates redundant Q8_1 & F32->F16 round-trips for cuBLASLt).
extern "C" __global__ void acme_rmsnorm_f16(
    const float* x,
    const float* w,
    uint16_t* y_f16,
    uint32_t d_model,
    uint32_t batch,
    float eps
) {
    const uint32_t row = blockIdx.x;
    if (row >= batch) {
        return;
    }
    const float* xr = x + static_cast<size_t>(row) * d_model;
    uint16_t* yr = y_f16 + static_cast<size_t>(row) * d_model;

    float sum_sq = 0.0f;
    if ((d_model & 3u) == 0u) {
        const uint32_t d4 = d_model >> 2u;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
            const float4 v = x4[i];
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (uint32_t i = threadIdx.x; i < d_model; i += blockDim.x) {
            const float v = xr[i];
            sum_sq += v * v;
        }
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
    if ((d_model & 3u) == 0u) {
        const uint32_t d4 = d_model >> 2u;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        uint2* y2 = reinterpret_cast<uint2*>(yr);
        for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
            const float4 xv = x4[i];
            const float4 wv = __ldg(&w4[i]);
            y2[i] = make_uint2(
                acme_pack_f16x2(xv.x * scale * wv.x, xv.y * scale * wv.y),
                acme_pack_f16x2(xv.z * scale * wv.z, xv.w * scale * wv.w)
            );
        }
    } else {
        for (uint32_t i = threadIdx.x; i < d_model; i += blockDim.x) {
            yr[i] = acme_f32_to_f16_bits(xr[i] * scale * __ldg(&w[i]));
        }
    }
}

// Fused RMSNorm -> Q8_1 quantization (optionally writes `y_f32` when `write_f32 != 0`).
extern "C" __global__ void acme_rmsnorm_q8_1(
    const float* x,
    const float* w,
    float* y_f32,
    uint32_t* q8_out,
    uint32_t d_model,
    uint32_t batch,
    uint32_t write_f32,
    float eps
) {
    const uint32_t row = blockIdx.x;
    if (row >= batch) {
        return;
    }
    const float* xr = x + static_cast<size_t>(row) * d_model;
    float* yr = (write_f32 != 0u) ? (y_f32 + static_cast<size_t>(row) * d_model) : nullptr;
    const uint32_t n_blocks = d_model >> 5u;
    uint32_t* q8r = q8_out + static_cast<size_t>(row) * n_blocks * ACME_Q8_1_WORDS;

    float sum_sq = 0.0f;
    if ((d_model & 3u) == 0u) {
        const uint32_t d4 = d_model >> 2u;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (uint32_t i = threadIdx.x; i < d4; i += blockDim.x) {
            const float4 v = x4[i];
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (uint32_t i = threadIdx.x; i < d_model; i += blockDim.x) {
            const float v = xr[i];
            sum_sq += v * v;
        }
    }
    sum_sq = acme_warp_sum(sum_sq);

    __shared__ float warp_sums[8];
    __shared__ int s_q[8][32];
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
    for (uint32_t blk = warp; blk < n_blocks; blk += num_warps) {
        const uint32_t col = blk * 32u + lane;
        const float val = xr[col] * scale * __ldg(&w[col]);
        if (yr != nullptr) {
            yr[col] = val;
        }
        const float amax = acme_warp_max(fabsf(val));
        const float d_x = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int qv = acme_round_away(val * inv_d);
        if (qv < -127) qv = -127;
        if (qv > 127) qv = 127;
        s_q[warp][lane] = qv;
        const int bsum_lo = acme_warp_sum_i32((lane < 16u) ? qv : 0);
        const int bsum_hi = acme_warp_sum_i32((lane >= 16u) ? qv : 0);
        __syncwarp();

        uint32_t* dst = q8r + blk * ACME_Q8_1_WORDS;
        if (lane < 8u) {
            dst[2u + lane] = static_cast<uint32_t>(acme_pack_i8x4(
                s_q[warp][lane * 4u + 0u],
                s_q[warp][lane * 4u + 1u],
                s_q[warp][lane * 4u + 2u],
                s_q[warp][lane * 4u + 3u]
            ));
        }
        if (lane == 0u) {
            dst[0] = __float_as_uint(d_x);
            dst[1] = (static_cast<uint32_t>(bsum_lo) & 0xFFFFu)
                   | ((static_cast<uint32_t>(bsum_hi) & 0xFFFFu) << 16u);
        }
        __syncwarp();
    }
}

// Quantize `x[total_blocks * 32]` -> `q8_out[total_blocks * 10]`.
extern "C" __global__ void acme_quantize_q8_1(
    const float* x,
    uint32_t* q8_out,
    uint32_t total_blocks
) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps_per_blk = blockDim.x >> 5u;
    const uint32_t blk = blockIdx.x * warps_per_blk + warp;
    if (blk >= total_blocks) {
        return;
    }
    __shared__ int s_q[8][32];
    const float y = x[blk * 32u + lane];
    const float amax = acme_warp_max(fabsf(y));
    const float d_x = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int qv = acme_round_away(y * inv_d);
    if (qv < -127) qv = -127;
    if (qv > 127) qv = 127;
    s_q[warp][lane] = qv;
    const int bsum_lo = acme_warp_sum_i32((lane < 16u) ? qv : 0);
    const int bsum_hi = acme_warp_sum_i32((lane >= 16u) ? qv : 0);
    __syncwarp();

    uint32_t* dst = q8_out + static_cast<size_t>(blk) * ACME_Q8_1_WORDS;
    if (lane < 8u) {
        dst[2u + lane] = static_cast<uint32_t>(acme_pack_i8x4(
            s_q[warp][lane * 4u + 0u],
            s_q[warp][lane * 4u + 1u],
            s_q[warp][lane * 4u + 2u],
            s_q[warp][lane * 4u + 3u]
        ));
    }
    if (lane == 0u) {
        dst[0] = __float_as_uint(d_x);
        dst[1] = (static_cast<uint32_t>(bsum_lo) & 0xFFFFu)
               | ((static_cast<uint32_t>(bsum_hi) & 0xFFFFu) << 16u);
    }
}

__device__ __forceinline__ void acme_rope_sincos(
    int32_t signed_pos,
    uint32_t rope_dim,
    float theta,
    uint32_t pair_idx,
    const double* inv_freq_tbl,
    float* s_out,
    float* c_out
) {
    constexpr double TWO_PI = 6.283185307179586476925286766559;
    constexpr double INV_TWO_PI = 0.15915494309189533576888376337251;
    const double inv_freq = (inv_freq_tbl != nullptr)
        ? __ldg(&inv_freq_tbl[pair_idx])
        : exp(
            -static_cast<double>(2u * pair_idx) * log(static_cast<double>(theta))
            / static_cast<double>(rope_dim)
        );
    const double ang = static_cast<double>(signed_pos) * inv_freq;
    const double wraps = rint(ang * INV_TWO_PI);
    const float reduced = static_cast<float>(ang - wraps * TWO_PI);
    sincosf(reduced, s_out, c_out);
}

__device__ __forceinline__ void apply_rope_pair(
    float* h,
    uint32_t rope_dim,
    uint32_t pos,
    float theta,
    uint32_t interleaved,
    uint32_t pair_idx,
    const double* inv_freq_tbl
) {
    float s = 0.0f, c = 1.0f;
    acme_rope_sincos(static_cast<int32_t>(pos), rope_dim, theta, pair_idx, inv_freq_tbl, &s, &c);
    if (interleaved != 0u) {
        const uint32_t i0 = 2u * pair_idx;
        const uint32_t i1 = i0 + 1u;
        const float x0 = h[i0];
        const float x1 = h[i1];
        h[i0] = x0 * c - x1 * s;
        h[i1] = x0 * s + x1 * c;
    } else {
        const uint32_t half = rope_dim >> 1u;
        const uint32_t i0 = pair_idx;
        const uint32_t i1 = pair_idx + half;
        const float x0 = h[i0];
        const float x1 = h[i1];
        h[i0] = x0 * c - x1 * s;
        h[i1] = x0 * s + x1 * c;
    }
}

__device__ __forceinline__ void qk_norm_rope_kv_append_impl(
    float s_h[4][256],
    float* q,
    float* k,
    const float* v,
    const float* q_norm,
    const float* k_norm,
    uint8_t* k_cache,
    uint8_t* v_cache,
    float* k_scales,
    float* v_scales,
    uint32_t t,
    uint32_t rope_pos,
    uint32_t kv_pos,
    uint32_t layer,
    uint32_t n_ctx,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t interleaved,
    uint32_t has_qk_norm,
    uint32_t kv_type,
    uint32_t q8_group_size,
    float rope_theta,
    float eps,
    const double* rope_inv_freq,
    uint32_t h_idx,
    uint32_t sg,
    uint32_t lane
) {
    const uint32_t kv_width = n_kv_heads * head_dim;
    const uint32_t q_width = n_heads * head_dim;
    const uint32_t half_rope = rope_dim >> 1u;

    if (h_idx < n_heads) {
        float* qh = q + static_cast<size_t>(t) * q_width + h_idx * head_dim;
        if (head_dim <= 256u) {
            float* sh = s_h[sg];
            if (head_dim == 128u) {
                reinterpret_cast<float4*>(sh)[lane] = reinterpret_cast<const float4*>(qh)[lane];
            } else {
                for (uint32_t d = lane; d < head_dim; d += 32u) {
                    sh[d] = qh[d];
                }
            }
            __syncwarp();
            if (has_qk_norm != 0u && q_norm != nullptr) {
                float ss = 0.0f;
                for (uint32_t d = lane; d < head_dim; d += 32u) {
                    ss += sh[d] * sh[d];
                }
                ss = acme_warp_sum(ss);
                const float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
                for (uint32_t d = lane; d < head_dim; d += 32u) {
                    sh[d] = sh[d] * inv * __ldg(&q_norm[d]);
                }
                __syncwarp();
            }
            for (uint32_t p_i = lane; p_i < half_rope; p_i += 32u) {
                apply_rope_pair(sh, rope_dim, rope_pos, rope_theta, interleaved, p_i, rope_inv_freq);
            }
            __syncwarp();
            if (head_dim == 128u) {
                reinterpret_cast<float4*>(qh)[lane] = reinterpret_cast<const float4*>(sh)[lane];
            } else {
                for (uint32_t d = lane; d < head_dim; d += 32u) {
                    qh[d] = sh[d];
                }
            }
            return;
        }
        if (has_qk_norm != 0u && q_norm != nullptr) {
            float ss = 0.0f;
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                ss += qh[d] * qh[d];
            }
            ss = acme_warp_sum(ss);
            const float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                qh[d] = qh[d] * inv * q_norm[d];
            }
            __syncwarp();
        }
        for (uint32_t p_i = lane; p_i < half_rope; p_i += 32u) {
            apply_rope_pair(qh, rope_dim, rope_pos, rope_theta, interleaved, p_i, rope_inv_freq);
        }
        return;
    }

    // KV head
    const uint32_t hk = h_idx - n_heads;
    float* kh = k + static_cast<size_t>(t) * kv_width + hk * head_dim;
    const float* vh = v + static_cast<size_t>(t) * kv_width + hk * head_dim;
    float* sh = (head_dim <= 256u) ? s_h[sg] : kh;
    if (sh != kh) {
        if (head_dim == 128u) {
            reinterpret_cast<float4*>(sh)[lane] = reinterpret_cast<const float4*>(kh)[lane];
        } else {
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                sh[d] = kh[d];
            }
        }
        __syncwarp();
    }

    if (has_qk_norm != 0u && k_norm != nullptr) {
        float ss = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            ss += sh[d] * sh[d];
        }
        ss = acme_warp_sum(ss);
        const float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            sh[d] = sh[d] * inv * __ldg(&k_norm[d]);
        }
        __syncwarp();
    }
    for (uint32_t p_i = lane; p_i < half_rope; p_i += 32u) {
        apply_rope_pair(sh, rope_dim, rope_pos, rope_theta, interleaved, p_i, rope_inv_freq);
    }
    __syncwarp();

    if (kv_type == ACME_KV_KVBITS) {
        if (sh != kh) {
            if (head_dim == 128u) {
                reinterpret_cast<float4*>(kh)[lane] = reinterpret_cast<const float4*>(sh)[lane];
            } else {
                for (uint32_t d = lane; d < head_dim; d += 32u) {
                    kh[d] = sh[d];
                }
            }
        }
        return;
    }

    const size_t base_elem = (static_cast<size_t>(layer) * n_ctx + kv_pos) * kv_width + hk * head_dim;
    if (kv_type == ACME_KV_F32) {
        float* kc = reinterpret_cast<float*>(k_cache) + base_elem;
        float* vc = reinterpret_cast<float*>(v_cache) + base_elem;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            kc[d] = sh[d];
            vc[d] = __ldg(&vh[d]);
        }
    } else if (kv_type == ACME_KV_F16 && head_dim == 128u) {
        const float4 kf = reinterpret_cast<const float4*>(sh)[lane];
        const float4 vf = __ldg(&reinterpret_cast<const float4*>(vh)[lane]);
        uint2* kc2 = reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(k_cache) + base_elem);
        uint2* vc2 = reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(v_cache) + base_elem);
        kc2[lane] = make_uint2(
            acme_pack_f16x2(kf.x, kf.y),
            acme_pack_f16x2(kf.z, kf.w)
        );
        vc2[lane] = make_uint2(
            acme_pack_f16x2(vf.x, vf.y),
            acme_pack_f16x2(vf.z, vf.w)
        );
    } else if (kv_type == ACME_KV_F16) {
        uint16_t* kc = reinterpret_cast<uint16_t*>(k_cache) + base_elem;
        uint16_t* vc = reinterpret_cast<uint16_t*>(v_cache) + base_elem;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            kc[d] = acme_f32_to_f16_bits(sh[d]);
            vc[d] = acme_f32_to_f16_bits(__ldg(&vh[d]));
        }
    } else if (head_dim == 128u && q8_group_size == 32u) {
        const uint32_t g = lane >> 3u;
        const float4 kf = reinterpret_cast<const float4*>(sh)[lane];
        const float4 vf = __ldg(&reinterpret_cast<const float4*>(vh)[lane]);
        float kamax = fmaxf(fmaxf(fabsf(kf.x), fabsf(kf.y)), fmaxf(fabsf(kf.z), fabsf(kf.w)));
        float vamax = fmaxf(fmaxf(fabsf(vf.x), fabsf(vf.y)), fmaxf(fabsf(vf.z), fabsf(vf.w)));
        kamax = fmaxf(kamax, __shfl_xor_sync(ACME_FULL_WARP_MASK, kamax, 4));
        kamax = fmaxf(kamax, __shfl_xor_sync(ACME_FULL_WARP_MASK, kamax, 2));
        kamax = fmaxf(kamax, __shfl_xor_sync(ACME_FULL_WARP_MASK, kamax, 1));
        vamax = fmaxf(vamax, __shfl_xor_sync(ACME_FULL_WARP_MASK, vamax, 4));
        vamax = fmaxf(vamax, __shfl_xor_sync(ACME_FULL_WARP_MASK, vamax, 2));
        vamax = fmaxf(vamax, __shfl_xor_sync(ACME_FULL_WARP_MASK, vamax, 1));
        const float kd = kamax / 127.0f;
        const float vd = vamax / 127.0f;
        const float kinv = (kamax > 0.0f) ? (127.0f / kamax) : 0.0f;
        const float vinv = (vamax > 0.0f) ? (127.0f / vamax) : 0.0f;
        const size_t s_base = ((static_cast<size_t>(layer) * n_ctx + kv_pos) * n_kv_heads + hk) * 4u;
        if ((lane & 7u) == 0u) {
            k_scales[s_base + g] = kd;
            v_scales[s_base + g] = vd;
        }
        int k0 = acme_round_away(kf.x * kinv); if (k0 < -127) k0 = -127; if (k0 > 127) k0 = 127;
        int k1 = acme_round_away(kf.y * kinv); if (k1 < -127) k1 = -127; if (k1 > 127) k1 = 127;
        int k2 = acme_round_away(kf.z * kinv); if (k2 < -127) k2 = -127; if (k2 > 127) k2 = 127;
        int k3 = acme_round_away(kf.w * kinv); if (k3 < -127) k3 = -127; if (k3 > 127) k3 = 127;
        int v0 = acme_round_away(vf.x * vinv); if (v0 < -127) v0 = -127; if (v0 > 127) v0 = 127;
        int v1 = acme_round_away(vf.y * vinv); if (v1 < -127) v1 = -127; if (v1 > 127) v1 = 127;
        int v2 = acme_round_away(vf.z * vinv); if (v2 < -127) v2 = -127; if (v2 > 127) v2 = 127;
        int v3 = acme_round_away(vf.w * vinv); if (v3 < -127) v3 = -127; if (v3 > 127) v3 = 127;
        reinterpret_cast<int*>(reinterpret_cast<int8_t*>(k_cache) + base_elem)[lane] = acme_pack_i8x4(k0, k1, k2, k3);
        reinterpret_cast<int*>(reinterpret_cast<int8_t*>(v_cache) + base_elem)[lane] = acme_pack_i8x4(v0, v1, v2, v3);
    } else {
        int8_t* kc = reinterpret_cast<int8_t*>(k_cache) + base_elem;
        int8_t* vc = reinterpret_cast<int8_t*>(v_cache) + base_elem;
        const uint32_t n_grp = head_dim / q8_group_size;
        const size_t s_base = ((static_cast<size_t>(layer) * n_ctx + kv_pos) * n_kv_heads + hk) * n_grp;
        for (uint32_t g = 0u; g < n_grp; ++g) {
            const uint32_t d0 = g * q8_group_size;
            float kamax = 0.0f, vamax = 0.0f;
            for (uint32_t d = lane; d < q8_group_size; d += 32u) {
                kamax = fmaxf(kamax, fabsf(sh[d0 + d]));
                vamax = fmaxf(vamax, fabsf(__ldg(&vh[d0 + d])));
            }
            kamax = acme_warp_max(kamax);
            vamax = acme_warp_max(vamax);
            const float kd = kamax / 127.0f;
            const float vd = vamax / 127.0f;
            const float kinv = (kamax > 0.0f) ? (127.0f / kamax) : 0.0f;
            const float vinv = (vamax > 0.0f) ? (127.0f / vamax) : 0.0f;
            if (lane == 0u) {
                k_scales[s_base + g] = kd;
                v_scales[s_base + g] = vd;
            }
            for (uint32_t d = lane; d < q8_group_size; d += 32u) {
                int kq = acme_round_away(sh[d0 + d] * kinv);
                int vq = acme_round_away(__ldg(&vh[d0 + d]) * vinv);
                if (kq < -127) kq = -127;
                if (kq > 127) kq = 127;
                if (vq < -127) vq = -127;
                if (vq > 127) vq = 127;
                kc[d0 + d] = static_cast<int8_t>(kq);
                vc[d0 + d] = static_cast<int8_t>(vq);
            }
        }
    }
}

// Fused QK-norm + RoPE + KV cache append (`F32`, `F16`, `Q8_G`).
// Supports multi-warp blocks (`blockDim = (32, 4, 1)` or `(32, 1, 1)`).
// `meta_dev` holds `[token_id, pos]` on device; when `use_pos_dev != 0`, `start_pos = meta_dev[1]`.
extern "C" __global__ void acme_qk_norm_rope_kv_append(
    float* q,
    float* k,
    const float* v,
    const float* q_norm,
    const float* k_norm,
    uint8_t* k_cache,
    uint8_t* v_cache,
    float* k_scales,
    float* v_scales,
    const uint32_t* meta_dev,
    uint32_t start_pos_imm,
    uint32_t use_pos_dev,
    uint32_t layer,
    uint32_t n_ctx,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t interleaved,
    uint32_t has_qk_norm,
    uint32_t kv_type,
    uint32_t q8_group_size,
    uint32_t batch,
    float rope_theta,
    float eps,
    const double* rope_inv_freq
) {
    __shared__ __align__(16) float s_h[4][256];
    const uint32_t sg = threadIdx.y;
    const uint32_t t = blockIdx.y;
    const uint32_t h_idx = blockIdx.x * blockDim.y + sg;
    if (sg >= 4u || t >= batch || h_idx >= (n_heads + n_kv_heads)) {
        return;
    }
    const uint32_t start_pos = (use_pos_dev != 0u) ? meta_dev[1] : start_pos_imm;
    const uint32_t pos = start_pos + t;
    qk_norm_rope_kv_append_impl(
        s_h, q, k, v, q_norm, k_norm,
        k_cache, v_cache, k_scales, v_scales,
        t, pos, pos, layer, n_ctx, n_heads, n_kv_heads, head_dim,
        rope_dim, interleaved, has_qk_norm, kv_type, q8_group_size,
        rope_theta, eps, rope_inv_freq, h_idx, sg, threadIdx.x
    );
}

// PagedAttention fused QK-norm + RoPE + KV pool append (`KV_BLOCK_SIZE = 16`).
extern "C" __global__ void acme_qk_norm_rope_kv_append_paged(
    float* q,
    float* k,
    const float* v,
    const float* q_norm,
    const float* k_norm,
    uint8_t* k_pool,
    uint8_t* v_pool,
    float* k_scales,
    float* v_scales,
    const uint32_t* block_table,
    const uint32_t* meta_dev,
    uint32_t start_pos_imm,
    uint32_t use_pos_dev,
    uint32_t layer,
    uint32_t pool_tokens,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t interleaved,
    uint32_t has_qk_norm,
    uint32_t kv_type,
    uint32_t q8_group_size,
    uint32_t batch,
    float rope_theta,
    float eps,
    const double* rope_inv_freq
) {
    __shared__ __align__(16) float s_h[4][256];
    const uint32_t sg = threadIdx.y;
    const uint32_t t = blockIdx.y;
    const uint32_t h_idx = blockIdx.x * blockDim.y + sg;
    if (sg >= 4u || t >= batch || h_idx >= (n_heads + n_kv_heads)) {
        return;
    }
    const uint32_t start_pos = (use_pos_dev != 0u) ? meta_dev[1] : start_pos_imm;
    const uint32_t logical_pos = start_pos + t;
    const uint32_t phys_blk = __ldg(&block_table[logical_pos >> 4u]);
    const uint32_t phys_pos = (phys_blk << 4u) | (logical_pos & 15u);
    qk_norm_rope_kv_append_impl(
        s_h, q, k, v, q_norm, k_norm,
        k_pool, v_pool, k_scales, v_scales,
        t, logical_pos, phys_pos, layer, pool_tokens, n_heads, n_kv_heads, head_dim,
        rope_dim, interleaved, has_qk_norm, kv_type, q8_group_size,
        rope_theta, eps, rope_inv_freq, h_idx, sg, threadIdx.x
    );
}

// Batched multi-slot PagedAttention QK-norm + RoPE + KV pool append (`1` launch for all `B` slots).
extern "C" __global__ void acme_qk_norm_rope_kv_append_paged_batched(
    float* q,
    float* k,
    const float* v,
    const float* q_norm,
    const float* k_norm,
    uint8_t* k_pool,
    uint8_t* v_pool,
    float* k_scales,
    float* v_scales,
    const AcmePagedSlotDesc* slot_descs,
    uint32_t layer,
    uint32_t pool_tokens,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t interleaved,
    uint32_t has_qk_norm,
    uint32_t kv_type,
    uint32_t batch,
    float rope_theta,
    float eps,
    const double* rope_inv_freq
) {
    __shared__ __align__(16) float s_h[4][256];
    const uint32_t sg = threadIdx.y;
    const uint32_t t = blockIdx.y;
    const uint32_t h_idx = blockIdx.x * blockDim.y + sg;
    if (sg >= 4u || t >= batch || h_idx >= (n_heads + n_kv_heads)) {
        return;
    }
    const AcmePagedSlotDesc desc = slot_descs[t];
    const uint32_t* bt = reinterpret_cast<const uint32_t*>(desc.block_table_ptr);
    const uint32_t phys_blk = __ldg(&bt[desc.pos >> 4u]);
    const uint32_t phys_pos = (phys_blk << 4u) | (desc.pos & 15u);
    qk_norm_rope_kv_append_impl(
        s_h, q, k, v, q_norm, k_norm,
        k_pool, v_pool, k_scales, v_scales,
        t, desc.pos, phys_pos, layer, pool_tokens, n_heads, n_kv_heads, head_dim,
        rope_dim, interleaved, has_qk_norm, kv_type, desc.q8_group_size,
        rope_theta, eps, rope_inv_freq, h_idx, sg, threadIdx.x
    );
}

// Batched multi-slot QK-norm + RoPE + KV cache append (`1` launch for all `B` slots).
// Grid: `(ceil((n_heads + n_kv_heads) / 4), batch, 1)`, Block: `(32, 4, 1)`.
extern "C" __global__ void acme_qk_norm_rope_kv_append_batched(
    float* q,
    float* k,
    const float* v,
    const float* q_norm,
    const float* k_norm,
    const AcmeSlotKvDesc* slot_descs,
    uint32_t layer,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t interleaved,
    uint32_t has_qk_norm,
    uint32_t kv_type,
    uint32_t batch,
    float rope_theta,
    float eps,
    const double* rope_inv_freq
) {
    __shared__ __align__(16) float s_h[4][256];
    const uint32_t sg = threadIdx.y;
    const uint32_t t = blockIdx.y;
    const uint32_t h_idx = blockIdx.x * blockDim.y + sg;
    if (sg >= 4u || t >= batch || h_idx >= (n_heads + n_kv_heads)) {
        return;
    }
    const AcmeSlotKvDesc desc = slot_descs[t];
    qk_norm_rope_kv_append_impl(
        s_h, q, k, v, q_norm, k_norm,
        reinterpret_cast<uint8_t*>(desc.k_buf),
        reinterpret_cast<uint8_t*>(desc.v_buf),
        reinterpret_cast<float*>(desc.k_scales),
        reinterpret_cast<float*>(desc.v_scales),
        t, desc.pos, desc.pos, layer, desc.n_ctx, n_heads, n_kv_heads, head_dim,
        rope_dim, interleaved, has_qk_norm, kv_type, desc.q8_group_size,
        rope_theta, eps, rope_inv_freq, h_idx, sg, threadIdx.x
    );
}

static __device__ __forceinline__ void qk_norm_rope_kv_append_packed_impl(
    float s_h[4][256],
    const float* qkv_packed,
    float* q_out,
    const float* q_norm,
    const float* k_norm,
    uint8_t* k_cache,
    uint8_t* v_cache,
    float* k_scales,
    float* v_scales,
    uint32_t t,
    uint32_t rope_pos,
    uint32_t kv_pos,
    uint32_t layer,
    uint32_t n_ctx,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t interleaved,
    uint32_t has_qk_norm,
    uint32_t kv_type,
    uint32_t q8_group_size,
    float rope_theta,
    float eps,
    const double* rope_inv_freq,
    uint32_t h_idx,
    uint32_t sg,
    uint32_t lane
) {
    const uint32_t kv_width = n_kv_heads * head_dim;
    const uint32_t q_width = n_heads * head_dim;
    const uint32_t qkv_stride = q_width + 2u * kv_width;
    const uint32_t half_rope = rope_dim >> 1u;
    const float* row_in = qkv_packed + static_cast<size_t>(t) * qkv_stride;

    if (h_idx < n_heads) {
        const float* qin = row_in + h_idx * head_dim;
        float* qh = q_out + static_cast<size_t>(t) * q_width + h_idx * head_dim;
        if (head_dim <= 256u) {
            float* sh = s_h[sg];
            if (head_dim == 128u) {
                reinterpret_cast<float4*>(sh)[lane] = __ldg(&reinterpret_cast<const float4*>(qin)[lane]);
            } else {
                for (uint32_t d = lane; d < head_dim; d += 32u) {
                    sh[d] = __ldg(&qin[d]);
                }
            }
            __syncwarp();
            if (has_qk_norm != 0u && q_norm != nullptr) {
                float ss = 0.0f;
                for (uint32_t d = lane; d < head_dim; d += 32u) {
                    ss += sh[d] * sh[d];
                }
                ss = acme_warp_sum(ss);
                const float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
                for (uint32_t d = lane; d < head_dim; d += 32u) {
                    sh[d] = sh[d] * inv * __ldg(&q_norm[d]);
                }
                __syncwarp();
            }
            for (uint32_t p_i = lane; p_i < half_rope; p_i += 32u) {
                apply_rope_pair(sh, rope_dim, rope_pos, rope_theta, interleaved, p_i, rope_inv_freq);
            }
            __syncwarp();
            if (head_dim == 128u) {
                reinterpret_cast<float4*>(qh)[lane] = reinterpret_cast<const float4*>(sh)[lane];
            } else {
                for (uint32_t d = lane; d < head_dim; d += 32u) {
                    qh[d] = sh[d];
                }
            }
            return;
        }
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            qh[d] = __ldg(&qin[d]);
        }
        __syncwarp();
        if (has_qk_norm != 0u && q_norm != nullptr) {
            float ss = 0.0f;
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                ss += qh[d] * qh[d];
            }
            ss = acme_warp_sum(ss);
            const float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                qh[d] = qh[d] * inv * __ldg(&q_norm[d]);
            }
            __syncwarp();
        }
        for (uint32_t p_i = lane; p_i < half_rope; p_i += 32u) {
            apply_rope_pair(qh, rope_dim, rope_pos, rope_theta, interleaved, p_i, rope_inv_freq);
        }
        return;
    }

    // KV head
    const uint32_t hk = h_idx - n_heads;
    const float* kin = row_in + q_width + hk * head_dim;
    const float* vh = row_in + q_width + kv_width + hk * head_dim;
    float* sh = s_h[sg];
    if (head_dim == 128u) {
        reinterpret_cast<float4*>(sh)[lane] = __ldg(&reinterpret_cast<const float4*>(kin)[lane]);
    } else {
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            sh[d] = __ldg(&kin[d]);
        }
    }
    __syncwarp();

    if (has_qk_norm != 0u && k_norm != nullptr) {
        float ss = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            ss += sh[d] * sh[d];
        }
        ss = acme_warp_sum(ss);
        const float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            sh[d] = sh[d] * inv * __ldg(&k_norm[d]);
        }
        __syncwarp();
    }
    for (uint32_t p_i = lane; p_i < half_rope; p_i += 32u) {
        apply_rope_pair(sh, rope_dim, rope_pos, rope_theta, interleaved, p_i, rope_inv_freq);
    }
    __syncwarp();

    const size_t base_elem = (static_cast<size_t>(layer) * n_ctx + kv_pos) * kv_width + hk * head_dim;
    if (kv_type == ACME_KV_F32) {
        float* kc = reinterpret_cast<float*>(k_cache) + base_elem;
        float* vc = reinterpret_cast<float*>(v_cache) + base_elem;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            kc[d] = sh[d];
            vc[d] = __ldg(&vh[d]);
        }
    } else if (kv_type == ACME_KV_F16 && head_dim == 128u) {
        const float4 kf = reinterpret_cast<const float4*>(sh)[lane];
        const float4 vf = __ldg(&reinterpret_cast<const float4*>(vh)[lane]);
        uint2* kc2 = reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(k_cache) + base_elem);
        uint2* vc2 = reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(v_cache) + base_elem);
        kc2[lane] = make_uint2(
            acme_pack_f16x2(kf.x, kf.y),
            acme_pack_f16x2(kf.z, kf.w)
        );
        vc2[lane] = make_uint2(
            acme_pack_f16x2(vf.x, vf.y),
            acme_pack_f16x2(vf.z, vf.w)
        );
    } else if (kv_type == ACME_KV_F16) {
        uint16_t* kc = reinterpret_cast<uint16_t*>(k_cache) + base_elem;
        uint16_t* vc = reinterpret_cast<uint16_t*>(v_cache) + base_elem;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            kc[d] = acme_f32_to_f16_bits(sh[d]);
            vc[d] = acme_f32_to_f16_bits(__ldg(&vh[d]));
        }
    } else if (head_dim == 128u && q8_group_size == 32u) {
        const uint32_t g = lane >> 3u;
        const float4 kf = reinterpret_cast<const float4*>(sh)[lane];
        const float4 vf = __ldg(&reinterpret_cast<const float4*>(vh)[lane]);
        float kamax = fmaxf(fmaxf(fabsf(kf.x), fabsf(kf.y)), fmaxf(fabsf(kf.z), fabsf(kf.w)));
        float vamax = fmaxf(fmaxf(fabsf(vf.x), fabsf(vf.y)), fmaxf(fabsf(vf.z), fabsf(vf.w)));
        kamax = fmaxf(kamax, __shfl_xor_sync(ACME_FULL_WARP_MASK, kamax, 4));
        kamax = fmaxf(kamax, __shfl_xor_sync(ACME_FULL_WARP_MASK, kamax, 2));
        kamax = fmaxf(kamax, __shfl_xor_sync(ACME_FULL_WARP_MASK, kamax, 1));
        vamax = fmaxf(vamax, __shfl_xor_sync(ACME_FULL_WARP_MASK, vamax, 4));
        vamax = fmaxf(vamax, __shfl_xor_sync(ACME_FULL_WARP_MASK, vamax, 2));
        vamax = fmaxf(vamax, __shfl_xor_sync(ACME_FULL_WARP_MASK, vamax, 1));
        const float kd = kamax / 127.0f;
        const float vd = vamax / 127.0f;
        const float kinv = (kamax > 0.0f) ? (127.0f / kamax) : 0.0f;
        const float vinv = (vamax > 0.0f) ? (127.0f / vamax) : 0.0f;
        const size_t s_base = ((static_cast<size_t>(layer) * n_ctx + kv_pos) * n_kv_heads + hk) * 4u;
        if ((lane & 7u) == 0u) {
            k_scales[s_base + g] = kd;
            v_scales[s_base + g] = vd;
        }
        int k0 = acme_round_away(kf.x * kinv); if (k0 < -127) k0 = -127; if (k0 > 127) k0 = 127;
        int k1 = acme_round_away(kf.y * kinv); if (k1 < -127) k1 = -127; if (k1 > 127) k1 = 127;
        int k2 = acme_round_away(kf.z * kinv); if (k2 < -127) k2 = -127; if (k2 > 127) k2 = 127;
        int k3 = acme_round_away(kf.w * kinv); if (k3 < -127) k3 = -127; if (k3 > 127) k3 = 127;
        int v0 = acme_round_away(vf.x * vinv); if (v0 < -127) v0 = -127; if (v0 > 127) v0 = 127;
        int v1 = acme_round_away(vf.y * vinv); if (v1 < -127) v1 = -127; if (v1 > 127) v1 = 127;
        int v2 = acme_round_away(vf.z * vinv); if (v2 < -127) v2 = -127; if (v2 > 127) v2 = 127;
        int v3 = acme_round_away(vf.w * vinv); if (v3 < -127) v3 = -127; if (v3 > 127) v3 = 127;
        reinterpret_cast<int*>(reinterpret_cast<int8_t*>(k_cache) + base_elem)[lane] = acme_pack_i8x4(k0, k1, k2, k3);
        reinterpret_cast<int*>(reinterpret_cast<int8_t*>(v_cache) + base_elem)[lane] = acme_pack_i8x4(v0, v1, v2, v3);
    } else {
        int8_t* kc = reinterpret_cast<int8_t*>(k_cache) + base_elem;
        int8_t* vc = reinterpret_cast<int8_t*>(v_cache) + base_elem;
        const uint32_t n_grp = head_dim / q8_group_size;
        const size_t s_base = ((static_cast<size_t>(layer) * n_ctx + kv_pos) * n_kv_heads + hk) * n_grp;
        for (uint32_t g = 0u; g < n_grp; ++g) {
            const uint32_t d0 = g * q8_group_size;
            float kamax = 0.0f, vamax = 0.0f;
            for (uint32_t d = lane; d < q8_group_size; d += 32u) {
                kamax = fmaxf(kamax, fabsf(sh[d0 + d]));
                vamax = fmaxf(vamax, fabsf(__ldg(&vh[d0 + d])));
            }
            kamax = acme_warp_max(kamax);
            vamax = acme_warp_max(vamax);
            const float kd = kamax / 127.0f;
            const float vd = vamax / 127.0f;
            const float kinv = (kamax > 0.0f) ? (127.0f / kamax) : 0.0f;
            const float vinv = (vamax > 0.0f) ? (127.0f / vamax) : 0.0f;
            if (lane == 0u) {
                k_scales[s_base + g] = kd;
                v_scales[s_base + g] = vd;
            }
            for (uint32_t d = lane; d < q8_group_size; d += 32u) {
                int kq = acme_round_away(sh[d0 + d] * kinv);
                int vq = acme_round_away(__ldg(&vh[d0 + d]) * vinv);
                if (kq < -127) kq = -127;
                if (kq > 127) kq = 127;
                if (vq < -127) vq = -127;
                if (vq > 127) vq = 127;
                kc[d0 + d] = static_cast<int8_t>(kq);
                vc[d0 + d] = static_cast<int8_t>(vq);
            }
        }
    }
}

// Fused QK-norm + RoPE + KV cache append reading from a single packed `[batch, q_width + 2*kv_width]`
// GEMM output (`QKV` fused `cuBLASLt` prefill), writing normalized+rotated Q to `q_out` and K/V to cache.
extern "C" __global__ void acme_qk_norm_rope_kv_append_packed(
    const float* qkv_packed,
    float* q_out,
    const float* q_norm,
    const float* k_norm,
    uint8_t* k_cache,
    uint8_t* v_cache,
    float* k_scales,
    float* v_scales,
    uint32_t start_pos,
    uint32_t layer,
    uint32_t n_ctx,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t interleaved,
    uint32_t has_qk_norm,
    uint32_t kv_type,
    uint32_t q8_group_size,
    uint32_t batch,
    float rope_theta,
    float eps,
    const double* rope_inv_freq
) {
    __shared__ __align__(16) float s_h[4][256];
    const uint32_t sg = threadIdx.y;
    const uint32_t t = blockIdx.y;
    const uint32_t h_idx = blockIdx.x * blockDim.y + sg;
    if (sg >= 4u || t >= batch || h_idx >= (n_heads + n_kv_heads)) {
        return;
    }
    const uint32_t pos = start_pos + t;
    qk_norm_rope_kv_append_packed_impl(
        s_h, qkv_packed, q_out, q_norm, k_norm,
        k_cache, v_cache, k_scales, v_scales,
        t, pos, pos, layer, n_ctx, n_heads, n_kv_heads, head_dim,
        rope_dim, interleaved, has_qk_norm, kv_type, q8_group_size,
        rope_theta, eps, rope_inv_freq, h_idx, sg, threadIdx.x
    );
}

// PagedAttention fused packed QK-norm + RoPE + KV pool append (`KV_BLOCK_SIZE = 16`).
extern "C" __global__ void acme_qk_norm_rope_kv_append_packed_paged(
    const float* qkv_packed,
    float* q_out,
    const float* q_norm,
    const float* k_norm,
    uint8_t* k_pool,
    uint8_t* v_pool,
    float* k_scales,
    float* v_scales,
    const uint32_t* block_table,
    uint32_t start_pos,
    uint32_t layer,
    uint32_t pool_tokens,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t interleaved,
    uint32_t has_qk_norm,
    uint32_t kv_type,
    uint32_t q8_group_size,
    uint32_t batch,
    float rope_theta,
    float eps,
    const double* rope_inv_freq
) {
    __shared__ __align__(16) float s_h[4][256];
    const uint32_t sg = threadIdx.y;
    const uint32_t t = blockIdx.y;
    const uint32_t h_idx = blockIdx.x * blockDim.y + sg;
    if (sg >= 4u || t >= batch || h_idx >= (n_heads + n_kv_heads)) {
        return;
    }
    const uint32_t logical_pos = start_pos + t;
    const uint32_t phys_blk = __ldg(&block_table[logical_pos >> 4u]);
    const uint32_t phys_pos = (phys_blk << 4u) | (logical_pos & 15u);
    qk_norm_rope_kv_append_packed_impl(
        s_h, qkv_packed, q_out, q_norm, k_norm,
        k_pool, v_pool, k_scales, v_scales,
        t, logical_pos, phys_pos, layer, pool_tokens, n_heads, n_kv_heads, head_dim,
        rope_dim, interleaved, has_qk_norm, kv_type, q8_group_size,
        rope_theta, eps, rope_inv_freq, h_idx, sg, threadIdx.x
    );
}

static __device__ __forceinline__ void qk_norm_rope_kv_append_packed_f16_impl(
    float s_h[4][256],
    const uint16_t* qkv_packed,
    uint8_t* q_out,
    const float* q_norm,
    const float* k_norm,
    uint8_t* k_cache,
    uint8_t* v_cache,
    float* k_scales,
    float* v_scales,
    uint32_t t,
    uint32_t rope_pos,
    uint32_t kv_pos,
    uint32_t layer,
    uint32_t n_ctx,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t interleaved,
    uint32_t has_qk_norm,
    uint32_t kv_type,
    uint32_t q8_group_size,
    float rope_theta,
    float eps,
    const double* rope_inv_freq,
    uint32_t out_q_f16,
    uint32_t h_idx,
    uint32_t sg,
    uint32_t lane
) {
    const uint32_t kv_width = n_kv_heads * head_dim;
    const uint32_t q_width = n_heads * head_dim;
    const uint32_t qkv_stride = q_width + 2u * kv_width;
    const uint32_t half_rope = rope_dim >> 1u;
    const uint16_t* row_in = qkv_packed + static_cast<size_t>(t) * qkv_stride;

    if (h_idx < n_heads) {
        const uint16_t* qin = row_in + h_idx * head_dim;
        const size_t q_off = static_cast<size_t>(t) * q_width + h_idx * head_dim;
        if (head_dim <= 256u) {
            float* sh = s_h[sg];
            if (head_dim == 128u) {
                const uint2 qv2 = __ldg(&reinterpret_cast<const uint2*>(qin)[lane]);
                const float2 a = acme_unpack_f16x2(qv2.x);
                const float2 b = acme_unpack_f16x2(qv2.y);
                reinterpret_cast<float4*>(sh)[lane] = make_float4(a.x, a.y, b.x, b.y);
            } else {
                for (uint32_t d = lane; d < head_dim; d += 32u) {
                    sh[d] = acme_f16_bits_to_f32(__ldg(&qin[d]));
                }
            }
            __syncwarp();
            if (has_qk_norm != 0u && q_norm != nullptr) {
                float ss = 0.0f;
                for (uint32_t d = lane; d < head_dim; d += 32u) {
                    ss += sh[d] * sh[d];
                }
                ss = acme_warp_sum(ss);
                const float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
                for (uint32_t d = lane; d < head_dim; d += 32u) {
                    sh[d] = sh[d] * inv * __ldg(&q_norm[d]);
                }
                __syncwarp();
            }
            for (uint32_t p_i = lane; p_i < half_rope; p_i += 32u) {
                apply_rope_pair(sh, rope_dim, rope_pos, rope_theta, interleaved, p_i, rope_inv_freq);
            }
            __syncwarp();
            if (out_q_f16 != 0u) {
                uint16_t* qh = reinterpret_cast<uint16_t*>(q_out) + q_off;
                if (head_dim == 128u) {
                    const float4 qf = reinterpret_cast<const float4*>(sh)[lane];
                    reinterpret_cast<uint2*>(qh)[lane] = make_uint2(
                        acme_pack_f16x2(qf.x, qf.y),
                        acme_pack_f16x2(qf.z, qf.w)
                    );
                } else {
                    for (uint32_t d = lane; d < head_dim; d += 32u) {
                        qh[d] = acme_f32_to_f16_bits(sh[d]);
                    }
                }
            } else {
                float* qh = reinterpret_cast<float*>(q_out) + q_off;
                if (head_dim == 128u) {
                    reinterpret_cast<float4*>(qh)[lane] = reinterpret_cast<const float4*>(sh)[lane];
                } else {
                    for (uint32_t d = lane; d < head_dim; d += 32u) {
                        qh[d] = sh[d];
                    }
                }
            }
            return;
        }
        // Fallback for head_dim > 256 (writes through q_out directly in FP32)
        float* qh = reinterpret_cast<float*>(q_out) + q_off;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            qh[d] = acme_f16_bits_to_f32(__ldg(&qin[d]));
        }
        __syncwarp();
        if (has_qk_norm != 0u && q_norm != nullptr) {
            float ss = 0.0f;
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                ss += qh[d] * qh[d];
            }
            ss = acme_warp_sum(ss);
            const float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
            for (uint32_t d = lane; d < head_dim; d += 32u) {
                qh[d] = qh[d] * inv * __ldg(&q_norm[d]);
            }
            __syncwarp();
        }
        for (uint32_t p_i = lane; p_i < half_rope; p_i += 32u) {
            apply_rope_pair(qh, rope_dim, rope_pos, rope_theta, interleaved, p_i, rope_inv_freq);
        }
        return;
    }

    // KV head
    const uint32_t hk = h_idx - n_heads;
    const uint16_t* kin = row_in + q_width + hk * head_dim;
    const uint16_t* vh = row_in + q_width + kv_width + hk * head_dim;
    float* sh = s_h[sg];
    if (head_dim == 128u) {
        const uint2 kv2 = __ldg(&reinterpret_cast<const uint2*>(kin)[lane]);
        const float2 a = acme_unpack_f16x2(kv2.x);
        const float2 b = acme_unpack_f16x2(kv2.y);
        reinterpret_cast<float4*>(sh)[lane] = make_float4(a.x, a.y, b.x, b.y);
    } else {
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            sh[d] = acme_f16_bits_to_f32(__ldg(&kin[d]));
        }
    }
    __syncwarp();

    if (has_qk_norm != 0u && k_norm != nullptr) {
        float ss = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            ss += sh[d] * sh[d];
        }
        ss = acme_warp_sum(ss);
        const float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            sh[d] = sh[d] * inv * __ldg(&k_norm[d]);
        }
        __syncwarp();
    }
    for (uint32_t p_i = lane; p_i < half_rope; p_i += 32u) {
        apply_rope_pair(sh, rope_dim, rope_pos, rope_theta, interleaved, p_i, rope_inv_freq);
    }
    __syncwarp();

    const size_t base_elem = (static_cast<size_t>(layer) * n_ctx + kv_pos) * kv_width + hk * head_dim;
    if (kv_type == ACME_KV_F32) {
        float* kc = reinterpret_cast<float*>(k_cache) + base_elem;
        float* vc = reinterpret_cast<float*>(v_cache) + base_elem;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            kc[d] = sh[d];
            vc[d] = acme_f16_bits_to_f32(__ldg(&vh[d]));
        }
    } else if (kv_type == ACME_KV_F16 && head_dim == 128u) {
        const float4 kf = reinterpret_cast<const float4*>(sh)[lane];
        uint2* kc2 = reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(k_cache) + base_elem);
        uint2* vc2 = reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(v_cache) + base_elem);
        kc2[lane] = make_uint2(
            acme_pack_f16x2(kf.x, kf.y),
            acme_pack_f16x2(kf.z, kf.w)
        );
        vc2[lane] = __ldg(&reinterpret_cast<const uint2*>(vh)[lane]);
    } else if (kv_type == ACME_KV_F16) {
        uint16_t* kc = reinterpret_cast<uint16_t*>(k_cache) + base_elem;
        uint16_t* vc = reinterpret_cast<uint16_t*>(v_cache) + base_elem;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            kc[d] = acme_f32_to_f16_bits(sh[d]);
            vc[d] = __ldg(&vh[d]);
        }
    } else if (head_dim == 128u && q8_group_size == 32u) {
        const uint32_t g = lane >> 3u;
        const float4 kf = reinterpret_cast<const float4*>(sh)[lane];
        const uint2 vv2 = __ldg(&reinterpret_cast<const uint2*>(vh)[lane]);
        const float2 va = acme_unpack_f16x2(vv2.x);
        const float2 vb = acme_unpack_f16x2(vv2.y);
        const float4 vf = make_float4(va.x, va.y, vb.x, vb.y);
        float kamax = fmaxf(fmaxf(fabsf(kf.x), fabsf(kf.y)), fmaxf(fabsf(kf.z), fabsf(kf.w)));
        float vamax = fmaxf(fmaxf(fabsf(vf.x), fabsf(vf.y)), fmaxf(fabsf(vf.z), fabsf(vf.w)));
        kamax = fmaxf(kamax, __shfl_xor_sync(ACME_FULL_WARP_MASK, kamax, 4));
        kamax = fmaxf(kamax, __shfl_xor_sync(ACME_FULL_WARP_MASK, kamax, 2));
        kamax = fmaxf(kamax, __shfl_xor_sync(ACME_FULL_WARP_MASK, kamax, 1));
        vamax = fmaxf(vamax, __shfl_xor_sync(ACME_FULL_WARP_MASK, vamax, 4));
        vamax = fmaxf(vamax, __shfl_xor_sync(ACME_FULL_WARP_MASK, vamax, 2));
        vamax = fmaxf(vamax, __shfl_xor_sync(ACME_FULL_WARP_MASK, vamax, 1));
        const float kd = kamax / 127.0f;
        const float vd = vamax / 127.0f;
        const float kinv = (kamax > 0.0f) ? (127.0f / kamax) : 0.0f;
        const float vinv = (vamax > 0.0f) ? (127.0f / vamax) : 0.0f;
        const size_t s_base = ((static_cast<size_t>(layer) * n_ctx + kv_pos) * n_kv_heads + hk) * 4u;
        if ((lane & 7u) == 0u) {
            k_scales[s_base + g] = kd;
            v_scales[s_base + g] = vd;
        }
        int k0 = acme_round_away(kf.x * kinv); if (k0 < -127) k0 = -127; if (k0 > 127) k0 = 127;
        int k1 = acme_round_away(kf.y * kinv); if (k1 < -127) k1 = -127; if (k1 > 127) k1 = 127;
        int k2 = acme_round_away(kf.z * kinv); if (k2 < -127) k2 = -127; if (k2 > 127) k2 = 127;
        int k3 = acme_round_away(kf.w * kinv); if (k3 < -127) k3 = -127; if (k3 > 127) k3 = 127;
        int v0 = acme_round_away(vf.x * vinv); if (v0 < -127) v0 = -127; if (v0 > 127) v0 = 127;
        int v1 = acme_round_away(vf.y * vinv); if (v1 < -127) v1 = -127; if (v1 > 127) v1 = 127;
        int v2 = acme_round_away(vf.z * vinv); if (v2 < -127) v2 = -127; if (v2 > 127) v2 = 127;
        int v3 = acme_round_away(vf.w * vinv); if (v3 < -127) v3 = -127; if (v3 > 127) v3 = 127;
        reinterpret_cast<int*>(reinterpret_cast<int8_t*>(k_cache) + base_elem)[lane] = acme_pack_i8x4(k0, k1, k2, k3);
        reinterpret_cast<int*>(reinterpret_cast<int8_t*>(v_cache) + base_elem)[lane] = acme_pack_i8x4(v0, v1, v2, v3);
    } else {
        int8_t* kc = reinterpret_cast<int8_t*>(k_cache) + base_elem;
        int8_t* vc = reinterpret_cast<int8_t*>(v_cache) + base_elem;
        const uint32_t n_grp = head_dim / q8_group_size;
        const size_t s_base = ((static_cast<size_t>(layer) * n_ctx + kv_pos) * n_kv_heads + hk) * n_grp;
        for (uint32_t g = 0u; g < n_grp; ++g) {
            const uint32_t d0 = g * q8_group_size;
            float kamax = 0.0f, vamax = 0.0f;
            for (uint32_t d = lane; d < q8_group_size; d += 32u) {
                kamax = fmaxf(kamax, fabsf(sh[d0 + d]));
                vamax = fmaxf(vamax, fabsf(acme_f16_bits_to_f32(__ldg(&vh[d0 + d]))));
            }
            kamax = acme_warp_max(kamax);
            vamax = acme_warp_max(vamax);
            const float kd = kamax / 127.0f;
            const float vd = vamax / 127.0f;
            const float kinv = (kamax > 0.0f) ? (127.0f / kamax) : 0.0f;
            const float vinv = (vamax > 0.0f) ? (127.0f / vamax) : 0.0f;
            if (lane == 0u) {
                k_scales[s_base + g] = kd;
                v_scales[s_base + g] = vd;
            }
            for (uint32_t d = lane; d < q8_group_size; d += 32u) {
                int kq = acme_round_away(sh[d0 + d] * kinv);
                int vq = acme_round_away(acme_f16_bits_to_f32(__ldg(&vh[d0 + d])) * vinv);
                if (kq < -127) kq = -127;
                if (kq > 127) kq = 127;
                if (vq < -127) vq = -127;
                if (vq > 127) vq = 127;
                kc[d0 + d] = static_cast<int8_t>(kq);
                vc[d0 + d] = static_cast<int8_t>(vq);
            }
        }
    }
}

// Fused QK-norm + RoPE + KV cache append reading from a single packed FP16 `[batch, q_width + 2*kv_width]`
// GEMM output (`QKV` fused `cuBLASLt` prefill), computing QK-norm/RoPE in FP32 and writing Q as FP16 or FP32.
extern "C" __global__ void acme_qk_norm_rope_kv_append_packed_f16(
    const uint16_t* qkv_packed,
    uint8_t* q_out,
    const float* q_norm,
    const float* k_norm,
    uint8_t* k_cache,
    uint8_t* v_cache,
    float* k_scales,
    float* v_scales,
    uint32_t start_pos,
    uint32_t layer,
    uint32_t n_ctx,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t interleaved,
    uint32_t has_qk_norm,
    uint32_t kv_type,
    uint32_t q8_group_size,
    uint32_t batch,
    float rope_theta,
    float eps,
    const double* rope_inv_freq,
    uint32_t out_q_f16
) {
    __shared__ __align__(16) float s_h[4][256];
    const uint32_t sg = threadIdx.y;
    const uint32_t t = blockIdx.y;
    const uint32_t h_idx = blockIdx.x * blockDim.y + sg;
    if (sg >= 4u || t >= batch || h_idx >= (n_heads + n_kv_heads)) {
        return;
    }
    const uint32_t pos = start_pos + t;
    qk_norm_rope_kv_append_packed_f16_impl(
        s_h, qkv_packed, q_out, q_norm, k_norm,
        k_cache, v_cache, k_scales, v_scales,
        t, pos, pos, layer, n_ctx, n_heads, n_kv_heads, head_dim,
        rope_dim, interleaved, has_qk_norm, kv_type, q8_group_size,
        rope_theta, eps, rope_inv_freq, out_q_f16, h_idx, sg, threadIdx.x
    );
}

// PagedAttention fused packed FP16 QK-norm + RoPE + KV pool append (`KV_BLOCK_SIZE = 16`).
extern "C" __global__ void acme_qk_norm_rope_kv_append_packed_f16_paged(
    const uint16_t* qkv_packed,
    uint8_t* q_out,
    const float* q_norm,
    const float* k_norm,
    uint8_t* k_pool,
    uint8_t* v_pool,
    float* k_scales,
    float* v_scales,
    const uint32_t* block_table,
    uint32_t start_pos,
    uint32_t layer,
    uint32_t pool_tokens,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t interleaved,
    uint32_t has_qk_norm,
    uint32_t kv_type,
    uint32_t q8_group_size,
    uint32_t batch,
    float rope_theta,
    float eps,
    const double* rope_inv_freq,
    uint32_t out_q_f16
) {
    __shared__ __align__(16) float s_h[4][256];
    const uint32_t sg = threadIdx.y;
    const uint32_t t = blockIdx.y;
    const uint32_t h_idx = blockIdx.x * blockDim.y + sg;
    if (sg >= 4u || t >= batch || h_idx >= (n_heads + n_kv_heads)) {
        return;
    }
    const uint32_t logical_pos = start_pos + t;
    const uint32_t phys_blk = __ldg(&block_table[logical_pos >> 4u]);
    const uint32_t phys_pos = (phys_blk << 4u) | (logical_pos & 15u);
    qk_norm_rope_kv_append_packed_f16_impl(
        s_h, qkv_packed, q_out, q_norm, k_norm,
        k_pool, v_pool, k_scales, v_scales,
        t, logical_pos, phys_pos, layer, pool_tokens, n_heads, n_kv_heads, head_dim,
        rope_dim, interleaved, has_qk_norm, kv_type, q8_group_size,
        rope_theta, eps, rope_inv_freq, out_q_f16, h_idx, sg, threadIdx.x
    );
}

// Re-rotates keys in `[dst_start .. dst_start + count)` by `-shift_delta` positions into `tmp`,
// copying values unchanged. Used by `KvMode::Shift`.
extern "C" __global__ void acme_kv_shift_rope(
    uint8_t* k_cache,
    uint8_t* v_cache,
    float* k_scales,
    float* v_scales,
    uint32_t layer,
    uint32_t n_ctx,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t interleaved,
    uint32_t kv_type,
    uint32_t q8_group_size,
    uint32_t src_pos_start,
    uint32_t dst_pos_start,
    uint32_t count,
    uint32_t shift_delta,
    float rope_theta
) {
    const uint32_t idx = blockIdx.y;
    const uint32_t hk = blockIdx.x;
    if (idx >= count || hk >= n_kv_heads) {
        return;
    }
    const uint32_t lane = threadIdx.x;
    const uint32_t src_pos = src_pos_start + idx;
    const uint32_t dst_pos = dst_pos_start + idx;
    const uint32_t kv_width = n_kv_heads * head_dim;
    const size_t src_off = (static_cast<size_t>(layer) * n_ctx + src_pos) * kv_width + hk * head_dim;
    const size_t dst_off = (static_cast<size_t>(layer) * n_ctx + dst_pos) * kv_width + hk * head_dim;

    __shared__ float sk[256];
    __shared__ float sv[256];

    if (kv_type == ACME_KV_F32) {
        const float* kc = reinterpret_cast<const float*>(k_cache);
        const float* vc = reinterpret_cast<const float*>(v_cache);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            sk[d] = kc[src_off + d];
            sv[d] = vc[src_off + d];
        }
    } else if (kv_type == ACME_KV_F16) {
        const uint16_t* kc = reinterpret_cast<const uint16_t*>(k_cache);
        const uint16_t* vc = reinterpret_cast<const uint16_t*>(v_cache);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            sk[d] = acme_f16_bits_to_f32(kc[src_off + d]);
            sv[d] = acme_f16_bits_to_f32(vc[src_off + d]);
        }
    } else {
        const int8_t* kc = reinterpret_cast<const int8_t*>(k_cache);
        const int8_t* vc = reinterpret_cast<const int8_t*>(v_cache);
        const uint32_t n_grp = head_dim / q8_group_size;
        const size_t s_src = ((static_cast<size_t>(layer) * n_ctx + src_pos) * n_kv_heads + hk) * n_grp;
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            const uint32_t g = d / q8_group_size;
            sk[d] = static_cast<float>(kc[src_off + d]) * k_scales[s_src + g];
            sv[d] = static_cast<float>(vc[src_off + d]) * v_scales[s_src + g];
        }
    }
    __syncwarp();

    const uint32_t half_rope = rope_dim >> 1u;
    for (uint32_t p_i = lane; p_i < half_rope; p_i += 32u) {
        float s = 0.0f, c = 1.0f;
        acme_rope_sincos(-static_cast<int32_t>(shift_delta), rope_dim, rope_theta, p_i, nullptr, &s, &c);
        const uint32_t i0 = (interleaved != 0u) ? (2u * p_i) : p_i;
        const uint32_t i1 = (interleaved != 0u) ? (i0 + 1u) : (p_i + half_rope);
        const float x0 = sk[i0];
        const float x1 = sk[i1];
        sk[i0] = x0 * c - x1 * s;
        sk[i1] = x0 * s + x1 * c;
    }
    __syncwarp();

    if (kv_type == ACME_KV_F32) {
        float* kc = reinterpret_cast<float*>(k_cache);
        float* vc = reinterpret_cast<float*>(v_cache);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            kc[dst_off + d] = sk[d];
            vc[dst_off + d] = sv[d];
        }
    } else if (kv_type == ACME_KV_F16) {
        uint16_t* kc = reinterpret_cast<uint16_t*>(k_cache);
        uint16_t* vc = reinterpret_cast<uint16_t*>(v_cache);
        for (uint32_t d = lane; d < head_dim; d += 32u) {
            kc[dst_off + d] = acme_f32_to_f16_bits(sk[d]);
            vc[dst_off + d] = acme_f32_to_f16_bits(sv[d]);
        }
    } else {
        int8_t* kc = reinterpret_cast<int8_t*>(k_cache);
        int8_t* vc = reinterpret_cast<int8_t*>(v_cache);
        const uint32_t n_grp = head_dim / q8_group_size;
        const size_t s_dst = ((static_cast<size_t>(layer) * n_ctx + dst_pos) * n_kv_heads + hk) * n_grp;
        for (uint32_t g = 0u; g < n_grp; ++g) {
            const uint32_t d0 = g * q8_group_size;
            float kamax = 0.0f, vamax = 0.0f;
            for (uint32_t d = lane; d < q8_group_size; d += 32u) {
                kamax = fmaxf(kamax, fabsf(sk[d0 + d]));
                vamax = fmaxf(vamax, fabsf(sv[d0 + d]));
            }
            kamax = acme_warp_max(kamax);
            vamax = acme_warp_max(vamax);
            const float kd = kamax / 127.0f;
            const float vd = vamax / 127.0f;
            const float kinv = (kamax > 0.0f) ? (127.0f / kamax) : 0.0f;
            const float vinv = (vamax > 0.0f) ? (127.0f / vamax) : 0.0f;
            if (lane == 0u) {
                k_scales[s_dst + g] = kd;
                v_scales[s_dst + g] = vd;
            }
            for (uint32_t d = lane; d < q8_group_size; d += 32u) {
                int kq = acme_round_away(sk[d0 + d] * kinv);
                int vq = acme_round_away(sv[d0 + d] * vinv);
                if (kq < -127) kq = -127;
                if (kq > 127) kq = 127;
                if (vq < -127) vq = -127;
                if (vq > 127) vq = 127;
                kc[dst_off + d0 + d] = static_cast<int8_t>(kq);
                vc[dst_off + d0 + d] = static_cast<int8_t>(vq);
            }
        }
    }
}

extern "C" __global__ void acme_swiglu(
    const float* gate,
    const float* up,
    float* act_f32,
    uint32_t* q8_out,
    uint32_t write_f32,
    uint32_t write_q8,
    uint32_t n_elems
) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warps_per_blk = blockDim.x >> 5u;
    const uint32_t blk = blockIdx.x * warps_per_blk + warp;
    const uint32_t i = blk * 32u + lane;
    if (blk * 32u >= n_elems) {
        return;
    }
    const float v = (i < n_elems) ? (acme_silu(gate[i]) * up[i]) : 0.0f;
    if (write_f32 != 0u && i < n_elems) {
        act_f32[i] = v;
    }
    if (write_q8 != 0u) {
        __shared__ int s_q[8][32];
        const float amax = acme_warp_max(fabsf(v));
        const float d_x = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int qv = acme_round_away(v * inv_d);
        if (qv < -127) qv = -127;
        if (qv > 127) qv = 127;
        s_q[warp][lane] = qv;
        const int bsum_lo = acme_warp_sum_i32((lane < 16u) ? qv : 0);
        const int bsum_hi = acme_warp_sum_i32((lane >= 16u) ? qv : 0);
        __syncwarp();
        uint32_t* dst = q8_out + static_cast<size_t>(blk) * ACME_Q8_1_WORDS;
        if (lane < 8u) {
            dst[2u + lane] = static_cast<uint32_t>(acme_pack_i8x4(
                s_q[warp][lane * 4u + 0u],
                s_q[warp][lane * 4u + 1u],
                s_q[warp][lane * 4u + 2u],
                s_q[warp][lane * 4u + 3u]
            ));
        }
        if (lane == 0u) {
            dst[0] = __float_as_uint(d_x);
            dst[1] = (static_cast<uint32_t>(bsum_lo) & 0xFFFFu)
                   | ((static_cast<uint32_t>(bsum_hi) & 0xFFFFu) << 16u);
        }
    }
}

// Fused SwiGLU -> packed FP16 output for zero-round-trip cuBLASLt `ffn_down` prefill.
extern "C" __global__ void acme_swiglu_f16(
    const float* gate,
    const float* up,
    uint16_t* act_f16,
    uint32_t n_elems
) {
    if ((n_elems & 3u) == 0u) {
        const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < (n_elems >> 2u)) {
            const float4 g = reinterpret_cast<const float4*>(gate)[idx];
            const float4 u = reinterpret_cast<const float4*>(up)[idx];
            const float a0 = acme_silu(g.x) * u.x;
            const float a1 = acme_silu(g.y) * u.y;
            const float a2 = acme_silu(g.z) * u.z;
            const float a3 = acme_silu(g.w) * u.w;
            reinterpret_cast<uint2*>(act_f16)[idx] = make_uint2(
                acme_pack_f16x2(a0, a1),
                acme_pack_f16x2(a2, a3)
            );
        }
        return;
    }
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_elems) {
        act_f16[i] = acme_f32_to_f16_bits(acme_silu(gate[i]) * up[i]);
    }
}

// Fused SwiGLU reading packed `[batch, 2 * ffn_len]` (`Gate+Up` cuBLASLt prefill) -> FP16 output.
extern "C" __global__ void acme_swiglu_packed_f16(
    const float* gate_up,
    uint16_t* act_f16,
    uint32_t ffn_len,
    uint32_t batch
) {
    if ((ffn_len & 3u) == 0u) {
        const uint32_t ffn4 = ffn_len >> 2u;
        const uint32_t total4 = batch * ffn4;
        const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total4) {
            return;
        }
        const uint32_t t = idx / ffn4;
        const uint32_t c4 = idx % ffn4;
        const float4* g4 = reinterpret_cast<const float4*>(gate_up + static_cast<size_t>(2u * t) * ffn_len);
        const float4* u4 = reinterpret_cast<const float4*>(gate_up + static_cast<size_t>(2u * t + 1u) * ffn_len);
        const float4 g = __ldg(&g4[c4]);
        const float4 u = __ldg(&u4[c4]);
        const float a0 = acme_silu(g.x) * u.x;
        const float a1 = acme_silu(g.y) * u.y;
        const float a2 = acme_silu(g.z) * u.z;
        const float a3 = acme_silu(g.w) * u.w;
        reinterpret_cast<uint2*>(act_f16)[idx] = make_uint2(
            acme_pack_f16x2(a0, a1),
            acme_pack_f16x2(a2, a3)
        );
        return;
    }
    const uint32_t total = batch * ffn_len;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const uint32_t t = idx / ffn_len;
    const uint32_t c = idx % ffn_len;
    const float g = __ldg(&gate_up[static_cast<size_t>(2u * t) * ffn_len + c]);
    const float u = __ldg(&gate_up[static_cast<size_t>(2u * t + 1u) * ffn_len + c]);
    act_f16[idx] = acme_f32_to_f16_bits(acme_silu(g) * u);
}

// Fused SwiGLU reading packed FP16 `[batch, 2 * ffn_len]` (`Gate+Up` cuBLASLt FP16 output) -> FP16 output.
extern "C" __global__ void acme_swiglu_packed_f16_in(
    const uint16_t* gate_up,
    uint16_t* act_f16,
    uint32_t ffn_len,
    uint32_t batch
) {
    if ((ffn_len & 3u) == 0u) {
        const uint32_t ffn4 = ffn_len >> 2u;
        const uint32_t total4 = batch * ffn4;
        const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total4) {
            return;
        }
        const uint32_t t = idx / ffn4;
        const uint32_t c4 = idx % ffn4;
        const uint2* g2_ptr = reinterpret_cast<const uint2*>(gate_up + static_cast<size_t>(2u * t) * ffn_len);
        const uint2* u2_ptr = reinterpret_cast<const uint2*>(gate_up + static_cast<size_t>(2u * t + 1u) * ffn_len);
        const uint2 g2 = __ldg(&g2_ptr[c4]);
        const uint2 u2 = __ldg(&u2_ptr[c4]);
        const float2 ga = acme_unpack_f16x2(g2.x);
        const float2 gb = acme_unpack_f16x2(g2.y);
        const float2 ua = acme_unpack_f16x2(u2.x);
        const float2 ub = acme_unpack_f16x2(u2.y);
        const float a0 = acme_silu(ga.x) * ua.x;
        const float a1 = acme_silu(ga.y) * ua.y;
        const float a2 = acme_silu(gb.x) * ub.x;
        const float a3 = acme_silu(gb.y) * ub.y;
        reinterpret_cast<uint2*>(act_f16)[idx] = make_uint2(
            acme_pack_f16x2(a0, a1),
            acme_pack_f16x2(a2, a3)
        );
        return;
    }
    const uint32_t total = batch * ffn_len;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const uint32_t t = idx / ffn_len;
    const uint32_t c = idx % ffn_len;
    const float g = acme_f16_bits_to_f32(__ldg(&gate_up[static_cast<size_t>(2u * t) * ffn_len + c]));
    const float u = acme_f16_bits_to_f32(__ldg(&gate_up[static_cast<size_t>(2u * t + 1u) * ffn_len + c]));
    act_f16[idx] = acme_f32_to_f16_bits(acme_silu(g) * u);
}

extern "C" __global__ void acme_add_inplace(
    float* y,
    const float* x,
    uint32_t n
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] += x[i];
    }
}

extern "C" __global__ void acme_f32_to_f16(
    const float* src,
    uint16_t* dst,
    uint32_t n
) {
    if ((n & 3u) == 0u) {
        const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < (n >> 2u)) {
            const float4 v = reinterpret_cast<const float4*>(src)[idx];
            reinterpret_cast<uint2*>(dst)[idx] = make_uint2(
                acme_pack_f16x2(v.x, v.y),
                acme_pack_f16x2(v.z, v.w)
            );
        }
        return;
    }
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = acme_f32_to_f16_bits(src[i]);
    }
}

// Pass 1 of 2-pass top-k/argmax reduction with optional XGrammar bitmask (`use_mask != 0`).
extern "C" __global__ void acme_argmax_topk_pass1(
    const float* logits,
    const uint64_t* mask,
    uint32_t* part_idx,
    float* part_val,
    uint32_t vocab,
    uint32_t top_k,
    uint32_t use_mask
) {
    const uint32_t wg = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t start = wg * blockDim.x + tid;

    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];

    if (top_k <= 1u) {
        float best_v = -INFINITY;
        uint32_t best_i = 0u;
        if (use_mask == 0u && (vocab & 3u) == 0u) {
            const uint32_t v4 = vocab >> 2u;
            const float4* l4 = reinterpret_cast<const float4*>(logits);
            for (uint32_t i4 = start; i4 < v4; i4 += stride) {
                const float4 vv = __ldg(&l4[i4]);
                const uint32_t base = i4 << 2u;
                if (vv.x > best_v || (vv.x == best_v && base < best_i)) {
                    best_v = vv.x;
                    best_i = base;
                }
                if (vv.y > best_v || (vv.y == best_v && (base + 1u) < best_i)) {
                    best_v = vv.y;
                    best_i = base + 1u;
                }
                if (vv.z > best_v || (vv.z == best_v && (base + 2u) < best_i)) {
                    best_v = vv.z;
                    best_i = base + 2u;
                }
                if (vv.w > best_v || (vv.w == best_v && (base + 3u) < best_i)) {
                    best_v = vv.w;
                    best_i = base + 3u;
                }
            }
        } else {
            for (uint32_t i = start; i < vocab; i += stride) {
                if (use_mask != 0u) {
                    const uint64_t word = mask[i >> 6u];
                    if (((word >> (i & 63u)) & 1ull) == 0ull) {
                        continue;
                    }
                }
                const float v = logits[i];
                if (v > best_v || (v == best_v && i < best_i)) {
                    best_v = v;
                    best_i = i;
                }
            }
        }
        s_val[tid] = best_v;
        s_idx[tid] = best_i;
        __syncthreads();
        for (uint32_t s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) {
                const float ov = s_val[tid + s];
                const uint32_t oi = s_idx[tid + s];
                if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                    s_val[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0u) {
            part_idx[wg] = s_idx[0];
            part_val[wg] = s_val[0];
        }
        return;
    }

    // General top_k <= 128: single-thread-0 iterative select per WG is kept simple and deterministic.
    // Parallel max extraction per round over masked logits.
    uint32_t* out_i = part_idx + static_cast<size_t>(wg) * top_k;
    float* out_v = part_val + static_cast<size_t>(wg) * top_k;
    __shared__ float prev_v;
    __shared__ uint32_t prev_i;
    if (tid == 0u) {
        prev_v = INFINITY;
        prev_i = 0u;
    }
    __syncthreads();

    for (uint32_t r = 0u; r < top_k; ++r) {
        const float pv = prev_v;
        const uint32_t pi = prev_i;
        float best_v = -INFINITY;
        uint32_t best_i = 0u;
        for (uint32_t i = start; i < vocab; i += stride) {
            if (use_mask != 0u) {
                const uint64_t word = mask[i >> 6u];
                if (((word >> (i & 63u)) & 1ull) == 0ull) {
                    continue;
                }
            }
            const float v = logits[i];
            if (r > 0u) {
                if (v > pv || (v == pv && i <= pi)) {
                    continue;
                }
            }
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
        s_val[tid] = best_v;
        s_idx[tid] = best_i;
        __syncthreads();
        for (uint32_t s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) {
                const float ov = s_val[tid + s];
                const uint32_t oi = s_idx[tid + s];
                if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                    s_val[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0u) {
            out_i[r] = s_idx[0];
            out_v[r] = s_val[0];
            prev_v = s_val[0];
            prev_i = s_idx[0];
        }
        __syncthreads();
    }
}

// Pass 2 merges `num_wgs` partial top-k lists into final `out_idx[top_k]`, `out_val[top_k]`.
extern "C" __global__ void acme_argmax_topk_pass2(
    const uint32_t* part_idx,
    const float* part_val,
    uint32_t* out_idx,
    float* out_val,
    uint32_t num_wgs,
    uint32_t top_k
) {
    const uint32_t tid = threadIdx.x;
    const uint32_t total = num_wgs * top_k;
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];
    __shared__ float prev_v;
    __shared__ uint32_t prev_i;

    if (tid == 0u) {
        prev_v = INFINITY;
        prev_i = 0u;
    }
    __syncthreads();

    for (uint32_t r = 0u; r < top_k; ++r) {
        const float pv = prev_v;
        const uint32_t pi = prev_i;
        float best_v = -INFINITY;
        uint32_t best_i = 0u;
        for (uint32_t i = tid; i < total; i += blockDim.x) {
            const float v = part_val[i];
            const uint32_t idx = part_idx[i];
            if (!isfinite(v)) {
                continue;
            }
            if (r > 0u) {
                if (v > pv || (v == pv && idx <= pi)) {
                    continue;
                }
            }
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
        s_val[tid] = best_v;
        s_idx[tid] = best_i;
        __syncthreads();
        for (uint32_t s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) {
                const float ov = s_val[tid + s];
                const uint32_t oi = s_idx[tid + s];
                if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                    s_val[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0u) {
            out_idx[r] = s_idx[0];
            out_val[r] = s_val[0];
            prev_v = s_val[0];
            prev_i = s_idx[0];
        }
        __syncthreads();
    }
}

// One block per verify row `r in 0..batch`, writing argmax token ID to `out_idx[r]`.
extern "C" __global__ void acme_batch_argmax(
    const float* logits,
    uint32_t* out_idx,
    uint32_t vocab,
    uint32_t batch
) {
    const uint32_t row = blockIdx.x;
    if (row >= batch) {
        return;
    }
    const uint32_t tid = threadIdx.x;
    const uint32_t n_vec = vocab >> 2u;
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    float best_v = -INFINITY;
    uint32_t best_i = 0u;
    if ((vocab & 3u) == 0u && (reinterpret_cast<size_t>(lr) & 15u) == 0u) {
        const float4* lr4 = reinterpret_cast<const float4*>(lr);
        for (uint32_t i4 = tid; i4 < n_vec; i4 += blockDim.x) {
            const float4 v4 = __ldg(&lr4[i4]);
            const uint32_t base = i4 << 2u;
            if (v4.x > best_v || (v4.x == best_v && base < best_i)) {
                best_v = v4.x;
                best_i = base;
            }
            if (v4.y > best_v || (v4.y == best_v && (base + 1u) < best_i)) {
                best_v = v4.y;
                best_i = base + 1u;
            }
            if (v4.z > best_v || (v4.z == best_v && (base + 2u) < best_i)) {
                best_v = v4.z;
                best_i = base + 2u;
            }
            if (v4.w > best_v || (v4.w == best_v && (base + 3u) < best_i)) {
                best_v = v4.w;
                best_i = base + 3u;
            }
        }
    } else {
        for (uint32_t i = tid; i < vocab; i += blockDim.x) {
            const float v = lr[i];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) {
            const float ov = s_val[tid + s];
            const uint32_t oi = s_idx[tid + s];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        out_idx[row] = s_idx[0];
    }
}

// Copies `batch` rows of `d_model` floats from `src` into `tap_buf[tap_slot * max_batch * d_model]`.
extern "C" __global__ void acme_copy_tap_feature(
    const float* src,
    float* tap_buf,
    uint32_t tap_slot,
    uint32_t max_batch,
    uint32_t batch,
    uint32_t d_model
) {
    const uint32_t n = batch * d_model;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        tap_buf[static_cast<size_t>(tap_slot) * max_batch * d_model + i] = src[i];
    }
}
