#include "common.cuh"

__device__ __forceinline__ float load_kv_elem(
    const uint8_t* cache,
    const float* scales,
    uint32_t kv_type,
    uint32_t layer,
    uint32_t n_ctx,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t q8_group_size,
    uint32_t pos,
    uint32_t hkv,
    uint32_t d
) {
    const uint32_t kv_width = n_kv_heads * head_dim;
    const size_t elem_idx = (static_cast<size_t>(layer) * n_ctx + pos) * kv_width + hkv * head_dim + d;
    if (kv_type == ACME_KV_F32) {
        return reinterpret_cast<const float*>(cache)[elem_idx];
    }
    if (kv_type == ACME_KV_F16) {
        return acme_f16_bits_to_f32(reinterpret_cast<const uint16_t*>(cache)[elem_idx]);
    }
    const uint32_t n_grp = head_dim / q8_group_size;
    const uint32_t g = d / q8_group_size;
    const size_t s_idx = ((static_cast<size_t>(layer) * n_ctx + pos) * n_kv_heads + hkv) * n_grp + g;
    return static_cast<float>(reinterpret_cast<const int8_t*>(cache)[elem_idx]) * scales[s_idx];
}

__device__ __forceinline__ float4 unpack_i8x4_scaled(int v4, float vs) {
    float4 o;
    o.x = static_cast<float>(static_cast<int8_t>(v4 & 0xFF)) * vs;
    o.y = static_cast<float>(static_cast<int8_t>((v4 >> 8) & 0xFF)) * vs;
    o.z = static_cast<float>(static_cast<int8_t>((v4 >> 16) & 0xFF)) * vs;
    o.w = static_cast<float>(static_cast<int8_t>((v4 >> 24) & 0xFF)) * vs;
    return o;
}

__device__ __forceinline__ float4 unpack_f16x4(uint2 v2) {
    const float2 a = acme_unpack_f16x2(v2.x);
    const float2 b = acme_unpack_f16x2(v2.y);
    float4 o;
    o.x = a.x; o.y = a.y; o.z = b.x; o.w = b.y;
    return o;
}

// Quantize 4 consecutive floats held by lane `lx` into an int8x4 word using 8-lane sub-warp max
// (matches Q8_G group size 32: 8 lanes * 4 elems = 32 elems per group).
__device__ __forceinline__ int quant_q4_subwarp8(const float4 qv, float* dq_out) {
    float amax = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
    amax = fmaxf(amax, __shfl_xor_sync(ACME_FULL_WARP_MASK, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(ACME_FULL_WARP_MASK, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(ACME_FULL_WARP_MASK, amax, 1));
    const float dq = amax / 127.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    *dq_out = dq;
    int i0 = acme_round_away(qv.x * inv); if (i0 < -127) i0 = -127; if (i0 > 127) i0 = 127;
    int i1 = acme_round_away(qv.y * inv); if (i1 < -127) i1 = -127; if (i1 > 127) i1 = 127;
    int i2 = acme_round_away(qv.z * inv); if (i2 < -127) i2 = -127; if (i2 > 127) i2 = 127;
    int i3 = acme_round_away(qv.w * inv); if (i3 < -127) i3 = -127; if (i3 > 127) i3 = 127;
    return acme_pack_i8x4(i0, i1, i2, i3);
}

#define ACME_FA_MAX_SPLITS 16u

// Tiled GQA FlashAttention-2 prefill (head_dim <= 128).
// Shares K/V tiles across 8 query tokens and pairs of GQA heads (up to 16x DRAM reuse).
// Grid: `(n_kv_heads, div_ceil(batch, 8), 1)`, Block: `(32, 8, 1)`.
extern "C" __global__ void acme_flash_attn_prefill(
    const float* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* k_scales,
    const float* v_scales,
    float* out,
    uint32_t layer,
    uint32_t n_ctx,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t kv_type,
    uint32_t q8_group_size,
    uint32_t start_pos,
    uint32_t batch,
    float scale
) {
    const uint32_t hkv = blockIdx.x;
    const uint32_t t_base = blockIdx.y * 8u;
    if (hkv >= n_kv_heads || t_base >= batch) {
        return;
    }
    const uint32_t lx = threadIdx.x;
    const uint32_t sg = threadIdx.y;
    const uint32_t tid = sg * 32u + lx;
    const uint32_t t = t_base + sg;
    const bool t_valid = (t < batch);
    const uint32_t group_sz = n_heads / n_kv_heads;
    const uint32_t qh_base = hkv * group_sz;
    const uint32_t q_width = n_heads * head_dim;
    const uint32_t kv_width = n_kv_heads * head_dim;

    // Fallback for large head_dim (> 128, up to 256): warp-per-token, no shared barriers.
    if (head_dim > 128u) {
        if (!t_valid) return;
        const uint32_t max_pos = start_pos + t;
        for (uint32_t g = 0u; g < group_sz; ++g) {
            const uint32_t h = qh_base + g;
            const float* qh = q + static_cast<size_t>(t) * q_width + h * head_dim;
            float* oh = out + static_cast<size_t>(t) * q_width + h * head_dim;
            float q_reg[8];
            float o_reg[8];
#pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t d = lx + k * 32u;
                q_reg[k] = (d < head_dim) ? qh[d] : 0.0f;
                o_reg[k] = 0.0f;
            }
            float m_run = -INFINITY;
            float l_run = 0.0f;
            for (uint32_t p = 0u; p <= max_pos; ++p) {
                float dot = 0.0f;
#pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t d = lx + k * 32u;
                    if (d < head_dim) {
                        dot += q_reg[k] * load_kv_elem(
                            k_cache, k_scales, kv_type, layer, n_ctx, n_kv_heads, head_dim, q8_group_size, p, hkv, d
                        );
                    }
                }
                const float score = acme_warp_sum(dot) * scale;
                const float m_new = fmaxf(m_run, score);
                const float alpha = isfinite(m_run) ? expf(m_run - m_new) : 0.0f;
                const float beta = expf(score - m_new);
                l_run = l_run * alpha + beta;
                m_run = m_new;
#pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t d = lx + k * 32u;
                    if (d < head_dim) {
                        o_reg[k] = o_reg[k] * alpha + beta * load_kv_elem(
                            v_cache, v_scales, kv_type, layer, n_ctx, n_kv_heads, head_dim, q8_group_size, p, hkv, d
                        );
                    }
                }
            }
            const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
#pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t d = lx + k * 32u;
                if (d < head_dim) oh[d] = o_reg[k] * inv_l;
            }
        }
        return;
    }

    // Shared memory: 16 KB total (8 KB K + 8 KB V).
    __shared__ __align__(16) half sK[32][128];
    __shared__ __align__(16) half sV[32][128];

    const uint32_t tile_last_tok = (t_base + 7u < batch) ? (t_base + 7u) : (batch - 1u);
    const uint32_t tile_max_pos = start_pos + tile_last_tok;
    const uint32_t my_pos = start_pos + t;
    const bool fast_q8_128 = (kv_type == ACME_KV_Q8 && head_dim == 128u && q8_group_size == 32u);
    const bool fast_f16_128 = (kv_type == ACME_KV_F16 && head_dim == 128u);
    const size_t layer_kv_base = static_cast<size_t>(layer) * n_ctx * kv_width + hkv * head_dim;
    const size_t layer_s_base = (static_cast<size_t>(layer) * n_ctx * n_kv_heads + hkv) * 4u;

    for (uint32_t g_base = 0u; g_base < group_sz; g_base += 2u) {
        const uint32_t g_cnt = (group_sz - g_base < 2u) ? (group_sz - g_base) : 2u;
        float q0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float q1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float m0 = -INFINITY, l0 = 0.0f;
        float m1 = -INFINITY, l1 = 0.0f;

        if (t_valid) {
            const float* qh0 = q + static_cast<size_t>(t) * q_width + (qh_base + g_base) * head_dim;
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t d = lx + k * 32u;
                q0[k] = (d < head_dim) ? qh0[d] : 0.0f;
            }
            if (g_cnt > 1u) {
                const float* qh1 = q + static_cast<size_t>(t) * q_width + (qh_base + g_base + 1u) * head_dim;
#pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t d = lx + k * 32u;
                    q1[k] = (d < head_dim) ? qh1[d] : 0.0f;
                }
            }
        }

        for (uint32_t k0 = 0u; k0 <= tile_max_pos; k0 += 32u) {
            const uint32_t tile_len = (tile_max_pos + 1u - k0 < 32u) ? (tile_max_pos + 1u - k0) : 32u;

            // Cooperative tile load by all 256 threads (deadlock-free).
            if (fast_q8_128) {
                const int* kc32 = reinterpret_cast<const int*>(k_cache);
                const int* vc32 = reinterpret_cast<const int*>(v_cache);
                for (uint32_t idx = tid; idx < tile_len * 32u; idx += 256u) {
                    const uint32_t jt = idx >> 5u;
                    const uint32_t w = idx & 31u;
                    const uint32_t g_grp = w >> 3u;
                    const size_t p_row = static_cast<size_t>(k0 + jt);
                    const size_t w_off = (layer_kv_base + p_row * kv_width) >> 2u;
                    const size_t s_off = layer_s_base + p_row * n_kv_heads * 4u + g_grp;
                    const float4 kv = unpack_i8x4_scaled(kc32[w_off + w], k_scales[s_off]);
                    const float4 vv = unpack_i8x4_scaled(vc32[w_off + w], v_scales[s_off]);
                    const uint32_t d = w << 2u;
                    sK[jt][d + 0u] = __float2half_rn(kv.x);
                    sK[jt][d + 1u] = __float2half_rn(kv.y);
                    sK[jt][d + 2u] = __float2half_rn(kv.z);
                    sK[jt][d + 3u] = __float2half_rn(kv.w);
                    sV[jt][d + 0u] = __float2half_rn(vv.x);
                    sV[jt][d + 1u] = __float2half_rn(vv.y);
                    sV[jt][d + 2u] = __float2half_rn(vv.z);
                    sV[jt][d + 3u] = __float2half_rn(vv.w);
                }
            } else if (fast_f16_128) {
                const uint2* kc2 = reinterpret_cast<const uint2*>(k_cache);
                const uint2* vc2 = reinterpret_cast<const uint2*>(v_cache);
                for (uint32_t idx = tid; idx < tile_len * 32u; idx += 256u) {
                    const uint32_t jt = idx >> 5u;
                    const uint32_t w = idx & 31u;
                    const size_t p_row = static_cast<size_t>(k0 + jt);
                    const size_t u2_off = (layer_kv_base + p_row * kv_width) >> 2u;
                    const uint2 kv = kc2[u2_off + w];
                    const uint2 vv = vc2[u2_off + w];
                    const uint32_t d = w << 2u;
                    reinterpret_cast<uint2*>(&sK[jt][d])[0] = kv;
                    reinterpret_cast<uint2*>(&sV[jt][d])[0] = vv;
                }
            } else {
                const uint32_t total = tile_len * head_dim;
                for (uint32_t idx = tid; idx < total; idx += 256u) {
                    const uint32_t jt = idx / head_dim;
                    const uint32_t d = idx - jt * head_dim;
                    const uint32_t p = k0 + jt;
                    sK[jt][d] = __float2half_rn(load_kv_elem(
                        k_cache, k_scales, kv_type, layer, n_ctx, n_kv_heads, head_dim, q8_group_size, p, hkv, d
                    ));
                    sV[jt][d] = __float2half_rn(load_kv_elem(
                        v_cache, v_scales, kv_type, layer, n_ctx, n_kv_heads, head_dim, q8_group_size, p, hkv, d
                    ));
                }
            }
            __syncthreads();

            if (t_valid && my_pos >= k0) {
                const uint32_t j_end = (my_pos - k0 + 1u < tile_len) ? (my_pos - k0 + 1u) : tile_len;
                for (uint32_t j = 0u; j < j_end; ++j) {
                    float d0 = 0.0f;
                    float d1 = 0.0f;
#pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint32_t d = lx + k * 32u;
                        if (d < head_dim) {
                            const float kv = __half2float(sK[j][d]);
                            d0 += q0[k] * kv;
                            if (g_cnt > 1u) d1 += q1[k] * kv;
                        }
                    }
                    const float sc0 = acme_warp_sum(d0) * scale;
                    const float mn0 = fmaxf(m0, sc0);
                    const float al0 = isfinite(m0) ? expf(m0 - mn0) : 0.0f;
                    const float pr0 = expf(sc0 - mn0);
                    l0 = l0 * al0 + pr0;
                    m0 = mn0;

                    float al1 = 0.0f, pr1 = 0.0f;
                    if (g_cnt > 1u) {
                        const float sc1 = acme_warp_sum(d1) * scale;
                        const float mn1 = fmaxf(m1, sc1);
                        al1 = isfinite(m1) ? expf(m1 - mn1) : 0.0f;
                        pr1 = expf(sc1 - mn1);
                        l1 = l1 * al1 + pr1;
                        m1 = mn1;
                    }
#pragma unroll
                    for (uint32_t k = 0u; k < 4u; ++k) {
                        const uint32_t d = lx + k * 32u;
                        if (d < head_dim) {
                            const float vv = __half2float(sV[j][d]);
                            o0[k] = o0[k] * al0 + pr0 * vv;
                            if (g_cnt > 1u) o1[k] = o1[k] * al1 + pr1 * vv;
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (t_valid) {
            const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float* oh0 = out + static_cast<size_t>(t) * q_width + (qh_base + g_base) * head_dim;
#pragma unroll
            for (uint32_t k = 0u; k < 4u; ++k) {
                const uint32_t d = lx + k * 32u;
                if (d < head_dim) oh0[d] = o0[k] * inv0;
            }
            if (g_cnt > 1u) {
                const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
                float* oh1 = out + static_cast<size_t>(t) * q_width + (qh_base + g_base + 1u) * head_dim;
#pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t d = lx + k * 32u;
                    if (d < head_dim) oh1[d] = o1[k] * inv1;
                }
            }
        }
    }
}

// Single-token decode Flash-Decoding (reads `pos` from `meta_dev[1]` when `use_pos_dev != 0`
// so CUDA Graphs replay cleanly as context length grows). Used by EAGLE-3 & ACME_CUDA_SPLITK=0.
extern "C" __global__ void acme_flash_attn_decode(
    const float* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* k_scales,
    const float* v_scales,
    float* out,
    const uint32_t* meta_dev,
    uint32_t pos_imm,
    uint32_t use_pos_dev,
    uint32_t layer,
    uint32_t n_ctx,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t kv_type,
    uint32_t q8_group_size,
    float scale
) {
    const uint32_t h = blockIdx.x;
    if (h >= n_heads) {
        return;
    }
    const uint32_t pos = (use_pos_dev != 0u) ? meta_dev[1] : pos_imm;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t group_sz = n_heads / n_kv_heads;
    const uint32_t hkv = h / group_sz;
    const float* qh = q + h * head_dim;
    float* oh = out + h * head_dim;

    float q_reg[8];
    float o_reg[8];
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t d = lane + k * 32u;
        q_reg[k] = (d < head_dim) ? qh[d] : 0.0f;
        o_reg[k] = 0.0f;
    }

    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (uint32_t p = 0u; p <= pos; ++p) {
        float dot = 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t d = lane + k * 32u;
            if (d < head_dim) {
                const float kv = load_kv_elem(
                    k_cache, k_scales, kv_type, layer, n_ctx, n_kv_heads, head_dim, q8_group_size, p, hkv, d
                );
                dot += q_reg[k] * kv;
            }
        }
        const float score = acme_warp_sum(dot) * scale;
        const float m_new = fmaxf(m_run, score);
        const float alpha = isfinite(m_run) ? expf(m_run - m_new) : 0.0f;
        const float beta = expf(score - m_new);
        l_run = l_run * alpha + beta;
        m_run = m_new;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t d = lane + k * 32u;
            if (d < head_dim) {
                const float vv = load_kv_elem(
                    v_cache, v_scales, kv_type, layer, n_ctx, n_kv_heads, head_dim, q8_group_size, p, hkv, d
                );
                o_reg[k] = o_reg[k] * alpha + beta * vv;
            }
        }
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t d = lane + k * 32u;
        if (d < head_dim) {
            oh[d] = o_reg[k] * inv_l;
        }
    }
}

__device__ __forceinline__ void splitk_merge_4warps(
    uint32_t qh,
    uint32_t split_id,
    uint32_t sg,
    uint32_t lx,
    uint32_t head_dim,
    float m_val,
    float l_val,
    float s_m[4],
    float s_l[4],
    float s_o[4][256],
    float* split_meta,
    float* split_out
) {
    if (lx == 0u) {
        s_m[sg] = m_val;
        s_l[sg] = l_val;
    }
    __syncthreads();
    if (sg == 0u) {
        const float m0 = s_m[0], m1 = s_m[1], m2 = s_m[2], m3 = s_m[3];
        const float l0 = s_l[0], l1 = s_l[1], l2 = s_l[2], l3 = s_l[3];
        float mg = -INFINITY;
        if (l0 > 0.0f) mg = fmaxf(mg, m0);
        if (l1 > 0.0f) mg = fmaxf(mg, m1);
        if (l2 > 0.0f) mg = fmaxf(mg, m2);
        if (l3 > 0.0f) mg = fmaxf(mg, m3);
        const float w0 = (l0 > 0.0f) ? expf(m0 - mg) : 0.0f;
        const float w1 = (l1 > 0.0f) ? expf(m1 - mg) : 0.0f;
        const float w2 = (l2 > 0.0f) ? expf(m2 - mg) : 0.0f;
        const float w3 = (l3 > 0.0f) ? expf(m3 - mg) : 0.0f;
        const float lg = l0 * w0 + l1 * w1 + l2 * w2 + l3 * w3;
        if (lx == 0u) {
            const size_t mb = (static_cast<size_t>(qh) * ACME_FA_MAX_SPLITS + split_id) * 2u;
            split_meta[mb + 0u] = mg;
            split_meta[mb + 1u] = lg;
        }
        const size_t ob = (static_cast<size_t>(qh) * ACME_FA_MAX_SPLITS + split_id) * head_dim;
        for (uint32_t d = lx; d < head_dim; d += 32u) {
            split_out[ob + d] = s_o[0][d] * w0 + s_o[1][d] * w1
                              + s_o[2][d] * w2 + s_o[3][d] * w3;
        }
    }
    __syncthreads();
}

// Split-K Flash-Decoding Pass 1 (GQA-grouped, 4 warps/block, vectorized Q8 dp4a & F16 uint2).
// Reads `pos` from `meta_dev[1]` when `use_pos_dev != 0` so CUDA Graphs replay cleanly.
// Grid: `(n_kv_heads, split_count, 1)`, Block: `(32, 4, 1)`.
extern "C" __global__ void acme_flash_attn_decode_splitk_part(
    const float* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* k_scales,
    const float* v_scales,
    float* split_meta,
    float* split_out,
    const uint32_t* meta_dev,
    uint32_t pos_imm,
    uint32_t use_pos_dev,
    uint32_t layer,
    uint32_t n_ctx,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t kv_type,
    uint32_t q8_group_size,
    uint32_t split_count,
    float scale
) {
    const uint32_t hkv = blockIdx.x;
    const uint32_t split_id = blockIdx.y;
    const uint32_t sc = (split_count > 0u) ? split_count : 1u;
    if (hkv >= n_kv_heads || split_id >= sc || sc > ACME_FA_MAX_SPLITS) {
        return;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][256];

    const uint32_t lx = threadIdx.x;
    const uint32_t sg = threadIdx.y;
    const uint32_t pos = (use_pos_dev != 0u) ? meta_dev[1] : pos_imm;
    const uint32_t n_kv = pos + 1u;
    const uint32_t chunk = (n_kv + sc - 1u) / sc;
    const uint32_t p_start = (split_id * chunk < n_kv) ? (split_id * chunk) : n_kv;
    const uint32_t p_end = (p_start + chunk < n_kv) ? (p_start + chunk) : n_kv;
    const uint32_t group_sz = n_heads / n_kv_heads;
    const uint32_t qh_base = hkv * group_sz;
    const uint32_t kv_width = n_kv_heads * head_dim;

    // Fast Path A: Q8_G with head_dim=128, group_size=32 (coalesced int32 + __dp4a + 0 scale div).
    if (kv_type == ACME_KV_Q8 && head_dim == 128u && q8_group_size == 32u && group_sz <= 8u) {
        const uint32_t g_idx = lx >> 3u;
        const uint32_t d0 = lx << 2u;
        const int* kc32 = reinterpret_cast<const int*>(k_cache);
        const int* vc32 = reinterpret_cast<const int*>(v_cache);
        const size_t layer_kv_w = (static_cast<size_t>(layer) * n_ctx * kv_width + hkv * 128u) >> 2u;
        const size_t kv_stride_w = kv_width >> 2u;
        const size_t layer_s = (static_cast<size_t>(layer) * n_ctx * n_kv_heads + hkv) * 4u;
        const size_t s_stride = n_kv_heads * 4u;

        if (group_sz == 2u) {
            float dq0 = 0.0f, dq1 = 0.0f;
            const float4 qf0 = reinterpret_cast<const float4*>(q + static_cast<size_t>(qh_base + 0u) * 128u)[lx];
            const float4 qf1 = reinterpret_cast<const float4*>(q + static_cast<size_t>(qh_base + 1u) * 128u)[lx];
            const int qi0 = quant_q4_subwarp8(qf0, &dq0);
            const int qi1 = quant_q4_subwarp8(qf1, &dq1);
            float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float m0 = -INFINITY, l0 = 0.0f;
            float m1 = -INFINITY, l1 = 0.0f;

            for (uint32_t p = p_start + sg; p < p_end; p += 4u) {
                const size_t w_off = layer_kv_w + static_cast<size_t>(p) * kv_stride_w + lx;
                const size_t s_off = layer_s + static_cast<size_t>(p) * s_stride + g_idx;
                const int k4 = kc32[w_off];
                const float ks = k_scales[s_off];
                const float sc0 = acme_warp_sum((dq0 * ks) * static_cast<float>(acme_dp4a(k4, qi0, 0))) * scale;
                const float sc1 = acme_warp_sum((dq1 * ks) * static_cast<float>(acme_dp4a(k4, qi1, 0))) * scale;
                const float mn0 = fmaxf(m0, sc0);
                const float al0 = isfinite(m0) ? expf(m0 - mn0) : 0.0f;
                const float pr0 = expf(sc0 - mn0);
                l0 = l0 * al0 + pr0; m0 = mn0;
                const float mn1 = fmaxf(m1, sc1);
                const float al1 = isfinite(m1) ? expf(m1 - mn1) : 0.0f;
                const float pr1 = expf(sc1 - mn1);
                l1 = l1 * al1 + pr1; m1 = mn1;

                const float4 vv = unpack_i8x4_scaled(vc32[w_off], v_scales[s_off]);
                o0[0] = o0[0] * al0 + pr0 * vv.x; o0[1] = o0[1] * al0 + pr0 * vv.y;
                o0[2] = o0[2] * al0 + pr0 * vv.z; o0[3] = o0[3] * al0 + pr0 * vv.w;
                o1[0] = o1[0] * al1 + pr1 * vv.x; o1[1] = o1[1] * al1 + pr1 * vv.y;
                o1[2] = o1[2] * al1 + pr1 * vv.z; o1[3] = o1[3] * al1 + pr1 * vv.w;
            }
            s_o[sg][d0 + 0u] = o0[0]; s_o[sg][d0 + 1u] = o0[1]; s_o[sg][d0 + 2u] = o0[2]; s_o[sg][d0 + 3u] = o0[3];
            splitk_merge_4warps(qh_base + 0u, split_id, sg, lx, 128u, m0, l0, s_m, s_l, s_o, split_meta, split_out);
            s_o[sg][d0 + 0u] = o1[0]; s_o[sg][d0 + 1u] = o1[1]; s_o[sg][d0 + 2u] = o1[2]; s_o[sg][d0 + 3u] = o1[3];
            splitk_merge_4warps(qh_base + 1u, split_id, sg, lx, 128u, m1, l1, s_m, s_l, s_o, split_meta, split_out);
            return;
        }

        for (uint32_t g = 0u; g < group_sz; ++g) {
            float dq0 = 0.0f;
            const float4 qf0 = reinterpret_cast<const float4*>(q + static_cast<size_t>(qh_base + g) * 128u)[lx];
            const int qi0 = quant_q4_subwarp8(qf0, &dq0);
            float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float m0 = -INFINITY, l0 = 0.0f;
            for (uint32_t p = p_start + sg; p < p_end; p += 4u) {
                const size_t w_off = layer_kv_w + static_cast<size_t>(p) * kv_stride_w + lx;
                const size_t s_off = layer_s + static_cast<size_t>(p) * s_stride + g_idx;
                const float sc0 = acme_warp_sum((dq0 * k_scales[s_off]) * static_cast<float>(acme_dp4a(kc32[w_off], qi0, 0))) * scale;
                const float mn0 = fmaxf(m0, sc0);
                const float al0 = isfinite(m0) ? expf(m0 - mn0) : 0.0f;
                const float pr0 = expf(sc0 - mn0);
                l0 = l0 * al0 + pr0; m0 = mn0;
                const float4 vv = unpack_i8x4_scaled(vc32[w_off], v_scales[s_off]);
                o0[0] = o0[0] * al0 + pr0 * vv.x; o0[1] = o0[1] * al0 + pr0 * vv.y;
                o0[2] = o0[2] * al0 + pr0 * vv.z; o0[3] = o0[3] * al0 + pr0 * vv.w;
            }
            s_o[sg][d0 + 0u] = o0[0]; s_o[sg][d0 + 1u] = o0[1]; s_o[sg][d0 + 2u] = o0[2]; s_o[sg][d0 + 3u] = o0[3];
            splitk_merge_4warps(qh_base + g, split_id, sg, lx, 128u, m0, l0, s_m, s_l, s_o, split_meta, split_out);
        }
        return;
    }

    // Fast Path B: F16 with head_dim=128 (coalesced uint2 = 4x half per lane).
    if (kv_type == ACME_KV_F16 && head_dim == 128u && group_sz <= 8u) {
        const uint32_t d0 = lx << 2u;
        const uint2* kc2 = reinterpret_cast<const uint2*>(k_cache);
        const uint2* vc2 = reinterpret_cast<const uint2*>(v_cache);
        const size_t layer_kv_u2 = (static_cast<size_t>(layer) * n_ctx * kv_width + hkv * 128u) >> 2u;
        const size_t kv_stride_u2 = kv_width >> 2u;

        if (group_sz == 2u) {
            const float4 qf0 = reinterpret_cast<const float4*>(q + static_cast<size_t>(qh_base + 0u) * 128u)[lx];
            const float4 qf1 = reinterpret_cast<const float4*>(q + static_cast<size_t>(qh_base + 1u) * 128u)[lx];
            float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float m0 = -INFINITY, l0 = 0.0f;
            float m1 = -INFINITY, l1 = 0.0f;
            for (uint32_t p = p_start + sg; p < p_end; p += 4u) {
                const size_t off = layer_kv_u2 + static_cast<size_t>(p) * kv_stride_u2 + lx;
                const float4 kv = unpack_f16x4(kc2[off]);
                const float d0_acc = qf0.x * kv.x + qf0.y * kv.y + qf0.z * kv.z + qf0.w * kv.w;
                const float d1_acc = qf1.x * kv.x + qf1.y * kv.y + qf1.z * kv.z + qf1.w * kv.w;
                const float sc0 = acme_warp_sum(d0_acc) * scale;
                const float sc1 = acme_warp_sum(d1_acc) * scale;
                const float mn0 = fmaxf(m0, sc0);
                const float al0 = isfinite(m0) ? expf(m0 - mn0) : 0.0f;
                const float pr0 = expf(sc0 - mn0);
                l0 = l0 * al0 + pr0; m0 = mn0;
                const float mn1 = fmaxf(m1, sc1);
                const float al1 = isfinite(m1) ? expf(m1 - mn1) : 0.0f;
                const float pr1 = expf(sc1 - mn1);
                l1 = l1 * al1 + pr1; m1 = mn1;
                const float4 vv = unpack_f16x4(vc2[off]);
                o0[0] = o0[0] * al0 + pr0 * vv.x; o0[1] = o0[1] * al0 + pr0 * vv.y;
                o0[2] = o0[2] * al0 + pr0 * vv.z; o0[3] = o0[3] * al0 + pr0 * vv.w;
                o1[0] = o1[0] * al1 + pr1 * vv.x; o1[1] = o1[1] * al1 + pr1 * vv.y;
                o1[2] = o1[2] * al1 + pr1 * vv.z; o1[3] = o1[3] * al1 + pr1 * vv.w;
            }
            s_o[sg][d0 + 0u] = o0[0]; s_o[sg][d0 + 1u] = o0[1]; s_o[sg][d0 + 2u] = o0[2]; s_o[sg][d0 + 3u] = o0[3];
            splitk_merge_4warps(qh_base + 0u, split_id, sg, lx, 128u, m0, l0, s_m, s_l, s_o, split_meta, split_out);
            s_o[sg][d0 + 0u] = o1[0]; s_o[sg][d0 + 1u] = o1[1]; s_o[sg][d0 + 2u] = o1[2]; s_o[sg][d0 + 3u] = o1[3];
            splitk_merge_4warps(qh_base + 1u, split_id, sg, lx, 128u, m1, l1, s_m, s_l, s_o, split_meta, split_out);
            return;
        }

        for (uint32_t g = 0u; g < group_sz; ++g) {
            const float4 qf0 = reinterpret_cast<const float4*>(q + static_cast<size_t>(qh_base + g) * 128u)[lx];
            float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float m0 = -INFINITY, l0 = 0.0f;
            for (uint32_t p = p_start + sg; p < p_end; p += 4u) {
                const size_t off = layer_kv_u2 + static_cast<size_t>(p) * kv_stride_u2 + lx;
                const float4 kv = unpack_f16x4(kc2[off]);
                const float sc0 = acme_warp_sum(qf0.x * kv.x + qf0.y * kv.y + qf0.z * kv.z + qf0.w * kv.w) * scale;
                const float mn0 = fmaxf(m0, sc0);
                const float al0 = isfinite(m0) ? expf(m0 - mn0) : 0.0f;
                const float pr0 = expf(sc0 - mn0);
                l0 = l0 * al0 + pr0; m0 = mn0;
                const float4 vv = unpack_f16x4(vc2[off]);
                o0[0] = o0[0] * al0 + pr0 * vv.x; o0[1] = o0[1] * al0 + pr0 * vv.y;
                o0[2] = o0[2] * al0 + pr0 * vv.z; o0[3] = o0[3] * al0 + pr0 * vv.w;
            }
            s_o[sg][d0 + 0u] = o0[0]; s_o[sg][d0 + 1u] = o0[1]; s_o[sg][d0 + 2u] = o0[2]; s_o[sg][d0 + 3u] = o0[3];
            splitk_merge_4warps(qh_base + g, split_id, sg, lx, 128u, m0, l0, s_m, s_l, s_o, split_meta, split_out);
        }
        return;
    }

    // Generic fallback for any head_dim <= 256 / F32 / group_sz > 8 (e.g. selftest head_dim=8).
    for (uint32_t g = 0u; g < group_sz; ++g) {
        const uint32_t qh = qh_base + g;
        const float* q_ptr = q + static_cast<size_t>(qh) * head_dim;
        float q_reg[8];
        float o_reg[8];
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t d = lx + k * 32u;
            q_reg[k] = (d < head_dim) ? q_ptr[d] : 0.0f;
            o_reg[k] = 0.0f;
        }
        float m_run = -INFINITY;
        float l_run = 0.0f;
        for (uint32_t p = p_start + sg; p < p_end; p += 4u) {
            float dot = 0.0f;
#pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t d = lx + k * 32u;
                if (d < head_dim) {
                    dot += q_reg[k] * load_kv_elem(
                        k_cache, k_scales, kv_type, layer, n_ctx, n_kv_heads, head_dim, q8_group_size, p, hkv, d
                    );
                }
            }
            const float score = acme_warp_sum(dot) * scale;
            const float m_new = fmaxf(m_run, score);
            const float alpha = isfinite(m_run) ? expf(m_run - m_new) : 0.0f;
            const float beta = expf(score - m_new);
            l_run = l_run * alpha + beta;
            m_run = m_new;
#pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t d = lx + k * 32u;
                if (d < head_dim) {
                    o_reg[k] = o_reg[k] * alpha + beta * load_kv_elem(
                        v_cache, v_scales, kv_type, layer, n_ctx, n_kv_heads, head_dim, q8_group_size, p, hkv, d
                    );
                }
            }
        }
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t d = lx + k * 32u;
            if (d < head_dim) {
                s_o[sg][d] = o_reg[k];
            }
        }
        splitk_merge_4warps(qh, split_id, sg, lx, head_dim, m_run, l_run, s_m, s_l, s_o, split_meta, split_out);
    }
}

// Split-K Flash-Decoding Pass 2: online-softmax merge across `0..split_count`.
// When `write_q8 != 0 && (head_dim & 31) == 0`, fuses `Q8_1` quantization directly into `q8_out`.
// Grid: `(n_heads, 1, 1)`, Block: `(32, 1, 1)`.
extern "C" __global__ void acme_flash_attn_decode_splitk_reduce(
    const float* split_meta,
    const float* split_out,
    float* out,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t split_count,
    uint32_t* q8_out,
    uint32_t write_q8
) {
    const uint32_t h = blockIdx.x;
    const uint32_t sc = (split_count > 0u) ? split_count : 1u;
    if (h >= n_heads || sc > ACME_FA_MAX_SPLITS) {
        return;
    }
    const uint32_t lane = threadIdx.x & 31u;
    const bool emit_q8 = (write_q8 != 0u) && ((head_dim & 31u) == 0u);
    __shared__ int s_q[32];

    float m_s[ACME_FA_MAX_SPLITS];
    float l_s[ACME_FA_MAX_SPLITS];
    float m_global = -INFINITY;
    for (uint32_t s = 0u; s < sc; ++s) {
        const size_t mb = (static_cast<size_t>(h) * ACME_FA_MAX_SPLITS + s) * 2u;
        const float ms = split_meta[mb + 0u];
        const float ls = split_meta[mb + 1u];
        m_s[s] = ms;
        l_s[s] = ls;
        if (ls > 0.0f) {
            m_global = fmaxf(m_global, ms);
        }
    }

    float w_s[ACME_FA_MAX_SPLITS];
    float l_global = 0.0f;
    for (uint32_t s = 0u; s < sc; ++s) {
        if (l_s[s] > 0.0f) {
            const float w = expf(m_s[s] - m_global);
            w_s[s] = w;
            l_global += l_s[s] * w;
        } else {
            w_s[s] = 0.0f;
        }
    }
    const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    float* oh = out + static_cast<size_t>(h) * head_dim;

#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        if (k * 32u >= head_dim) {
            break;
        }
        const uint32_t d = lane + k * 32u;
        float val = 0.0f;
        if (d < head_dim) {
            float acc = 0.0f;
            for (uint32_t s = 0u; s < sc; ++s) {
                if (w_s[s] > 0.0f) {
                    const size_t ob = (static_cast<size_t>(h) * ACME_FA_MAX_SPLITS + s) * head_dim + d;
                    acc += w_s[s] * split_out[ob];
                }
            }
            val = acc * inv_l;
        }
        if (emit_q8) {
            const float amax = acme_warp_max(fabsf(val));
            const float d_x = amax / 127.0f;
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int qv = acme_round_away(val * inv_d);
            if (qv < -127) qv = -127;
            if (qv > 127) qv = 127;
            s_q[lane] = qv;
            const int bsum_lo = acme_warp_sum_i32((lane < 16u) ? qv : 0);
            const int bsum_hi = acme_warp_sum_i32((lane >= 16u) ? qv : 0);
            __syncwarp();
            const size_t blk_off = (static_cast<size_t>(h) * (head_dim >> 5u) + k) * ACME_Q8_1_WORDS;
            if (lane < 8u) {
                q8_out[blk_off + 2u + lane] = static_cast<uint32_t>(acme_pack_i8x4(
                    s_q[lane * 4u + 0u],
                    s_q[lane * 4u + 1u],
                    s_q[lane * 4u + 2u],
                    s_q[lane * 4u + 3u]
                ));
            }
            if (lane == 0u) {
                q8_out[blk_off + 0u] = __float_as_uint(d_x);
                q8_out[blk_off + 1u] = (static_cast<uint32_t>(bsum_lo) & 0xFFFFu)
                                     | ((static_cast<uint32_t>(bsum_hi) & 0xFFFFu) << 16u);
            }
            __syncwarp();
        } else if (d < head_dim) {
            oh[d] = val;
        }
    }
}
