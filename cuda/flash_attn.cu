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

// One warp per `(head, q_tok)` running causal online-softmax FlashAttention.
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
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (h >= n_heads || t >= batch) {
        return;
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t group_sz = n_heads / n_kv_heads;
    const uint32_t hkv = h / group_sz;
    const uint32_t q_width = n_heads * head_dim;
    const float* qh = q + static_cast<size_t>(t) * q_width + h * head_dim;
    float* oh = out + static_cast<size_t>(t) * q_width + h * head_dim;
    const uint32_t max_pos = start_pos + t;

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

    for (uint32_t p = 0u; p <= max_pos; ++p) {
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

// Single-token decode Flash-Decoding (reads `pos` from `meta_dev[1]` when `use_pos_dev != 0`
// so CUDA Graphs replay cleanly as context length grows).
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

#define ACME_FA_MAX_SPLITS 8u

// Split-K Flash-Decoding Pass 1: divides `0..=pos` across `split_count` GPU blocks per head.
// Reads `pos` from `meta_dev[1]` when `use_pos_dev != 0` so CUDA Graphs replay across all
// context lengths without re-capture.
// Grid: `(n_heads, split_count, 1)`, Block: `(32, 1, 1)`.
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
    const uint32_t h = blockIdx.x;
    const uint32_t split_id = blockIdx.y;
    const uint32_t sc = (split_count > 0u) ? split_count : 1u;
    if (h >= n_heads || split_id >= sc || sc > ACME_FA_MAX_SPLITS) {
        return;
    }
    const uint32_t pos = (use_pos_dev != 0u) ? meta_dev[1] : pos_imm;
    const uint32_t n_kv = pos + 1u;
    const uint32_t chunk = (n_kv + sc - 1u) / sc;
    const uint32_t p_start = split_id * chunk;
    const uint32_t p_end = (p_start + chunk < n_kv) ? (p_start + chunk) : n_kv;

    const uint32_t lane = threadIdx.x & 31u;
    const size_t meta_base = (static_cast<size_t>(h) * ACME_FA_MAX_SPLITS + split_id) * 2u;
    const size_t out_base = (static_cast<size_t>(h) * ACME_FA_MAX_SPLITS + split_id) * head_dim;

    if (p_start >= n_kv) {
        if (lane == 0u) {
            split_meta[meta_base + 0u] = -INFINITY;
            split_meta[meta_base + 1u] = 0.0f;
        }
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t d = lane + k * 32u;
            if (d < head_dim) {
                split_out[out_base + d] = 0.0f;
            }
        }
        return;
    }

    const uint32_t group_sz = n_heads / n_kv_heads;
    const uint32_t hkv = h / group_sz;
    const float* qh = q + h * head_dim;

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

    for (uint32_t p = p_start; p < p_end; ++p) {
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

    if (lane == 0u) {
        split_meta[meta_base + 0u] = m_run;
        split_meta[meta_base + 1u] = l_run;
    }
#pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        const uint32_t d = lane + k * 32u;
        if (d < head_dim) {
            split_out[out_base + d] = o_reg[k];
        }
    }
}

// Split-K Flash-Decoding Pass 2: online-softmax merge across `0..split_count`.
// Grid: `(n_heads, 1, 1)`, Block: `(32, 1, 1)`.
extern "C" __global__ void acme_flash_attn_decode_splitk_reduce(
    const float* split_meta,
    const float* split_out,
    float* out,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t split_count
) {
    const uint32_t h = blockIdx.x;
    const uint32_t sc = (split_count > 0u) ? split_count : 1u;
    if (h >= n_heads || sc > ACME_FA_MAX_SPLITS) {
        return;
    }
    const uint32_t lane = threadIdx.x & 31u;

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
        const uint32_t d = lane + k * 32u;
        if (d < head_dim) {
            float acc = 0.0f;
            for (uint32_t s = 0u; s < sc; ++s) {
                if (w_s[s] > 0.0f) {
                    const size_t ob = (static_cast<size_t>(h) * ACME_FA_MAX_SPLITS + s) * head_dim + d;
                    acc += w_s[s] * split_out[ob];
                }
            }
            oh[d] = acc * inv_l;
        }
    }
}
