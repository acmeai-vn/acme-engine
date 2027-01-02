#include "common.cuh"
#include <mma.h>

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

union AcmeFa2WmmaWork {
    float sS[16][36];
    half sP[16][40];
};

struct AcmeFa2WmmaSmem {
    half sKV[32][136];
    AcmeFa2WmmaWork sWork[4];
};

union AcmeFa2PrefillSmem {
    AcmeFa2WmmaSmem wmma;
    struct {
        half sK[32][128];
        half sV[32][128];
    } fb;
};

// WMMA Tensor Core FlashAttention-2 prefill for head_dim == 64 or 128.
// Uses compile-time HEAD_DIM + __forceinline__ so fragQ/accO stay in registers (0 B stack frame),
// LPT causal block scheduling, direct FP16 Q/O support, and register-lean loops.
// Grid: `(n_kv_heads, div_ceil(batch, 32), 1)`, Block: `(32, 4, 1)`.
// Shared memory: 17.5 KB (fits 3 blocks/SM on T4, 4 blocks/SM on L4).
template <bool OUT_F16, uint32_t HEAD_DIM>
__device__ __forceinline__ void flash_attn_prefill_wmma(
    AcmeFa2WmmaSmem& smem,
    const void* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* k_scales,
    const float* v_scales,
    void* out,
    uint32_t layer,
    uint32_t n_ctx,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t kv_type,
    uint32_t q8_group_size,
    uint32_t start_pos,
    uint32_t batch,
    float scale,
    uint32_t q_is_f16
) {
    using namespace nvcuda;

    const uint32_t hkv = blockIdx.x;
    // LPT (Longest Processing Time First): schedule heaviest causal tiles first.
    const uint32_t t_tile = (gridDim.y - 1u) - blockIdx.y;
    const uint32_t t_base = t_tile * 32u;
    if (hkv >= n_kv_heads || t_base >= batch) {
        return;
    }

    const float* qf = reinterpret_cast<const float*>(q);
    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(q);
    const uint2* q2 = reinterpret_cast<const uint2*>(q);

    half (&sKV)[32][136] = smem.sKV;
    AcmeFa2WmmaWork (&sWork)[4] = smem.sWork;

    const uint32_t lx = threadIdx.x;
    const uint32_t sg = threadIdx.y;
    const uint32_t tid = sg * 32u + lx;
    const uint32_t g_off = sg >> 1u;
    const uint32_t t_half = sg & 1u;
    const uint32_t r_local = lx >> 1u;
    const uint32_t c_half = lx & 1u;

    const uint32_t group_sz = n_heads / n_kv_heads;
    const uint32_t qh_base = hkv * group_sz;
    const uint32_t q_width = n_heads * HEAD_DIM;
    const uint32_t kv_width = n_kv_heads * HEAD_DIM;
    static constexpr uint32_t N_D_TILES = HEAD_DIM >> 4u;
    static constexpr uint32_t D_SHIFT = (HEAD_DIM == 128u) ? 7u : 6u;
    static constexpr uint32_t D_MASK = HEAD_DIM - 1u;
    const uint32_t tile_last_tok = (t_base + 31u < batch) ? (t_base + 31u) : (batch - 1u);
    const uint32_t tile_max_pos = start_pos + tile_last_tok;

    const bool fast_q8_128 = (HEAD_DIM == 128u) && (kv_type == ACME_KV_Q8) && (q8_group_size == 32u);
    const bool fast_f16_128 = (HEAD_DIM == 128u) && (kv_type == ACME_KV_F16);
    const size_t layer_kv_base = static_cast<size_t>(layer) * n_ctx * kv_width + hkv * HEAD_DIM;
    const size_t layer_s_base = (static_cast<size_t>(layer) * n_ctx * n_kv_heads + hkv) * 4u;
    const half zero_h = __float2half(0.0f);
    const float scale_log2 = scale * 1.4426950408889634f;

    for (uint32_t g_base = 0u; g_base < group_sz; g_base += 2u) {
        const uint32_t g = g_base + g_off;
        const bool head_valid = (g < group_sz);
        const uint32_t qh = qh_base + (head_valid ? g : 0u);
        const uint32_t t_warp_base = t_base + t_half * 16u;
        const bool warp_active = head_valid && (t_warp_base < batch);

        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fragQ[N_D_TILES];

        // Stage Q for head g_base + 0
        if (HEAD_DIM == 128u) {
            if (q_is_f16 != 0u) {
                for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
                    const uint32_t r = idx >> 5u;
                    const uint32_t w = idx & 31u;
                    const uint32_t d = w << 2u;
                    const uint32_t gt = t_base + r;
                    if (gt < batch && g_base < group_sz) {
                        const size_t u2_off = ((static_cast<size_t>(gt) * q_width + (qh_base + g_base) * HEAD_DIM) >> 2u) + w;
                        reinterpret_cast<uint2*>(&sKV[r][d])[0] = __ldg(&q2[u2_off]);
                    } else {
                        reinterpret_cast<uint2*>(&sKV[r][d])[0] = make_uint2(0u, 0u);
                    }
                }
            } else {
                for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
                    const uint32_t r = idx >> 5u;
                    const uint32_t w = idx & 31u;
                    const uint32_t d = w << 2u;
                    const uint32_t gt = t_base + r;
                    if (gt < batch && g_base < group_sz) {
                        const float4 qv = __ldg(reinterpret_cast<const float4*>(
                            &qf[static_cast<size_t>(gt) * q_width + (qh_base + g_base) * HEAD_DIM + d]
                        ));
                        reinterpret_cast<uint2*>(&sKV[r][d])[0] = make_uint2(
                            acme_pack_f16x2(qv.x, qv.y),
                            acme_pack_f16x2(qv.z, qv.w)
                        );
                    } else {
                        reinterpret_cast<uint2*>(&sKV[r][d])[0] = make_uint2(0u, 0u);
                    }
                }
            }
        } else if (q_is_f16 != 0u) {
            for (uint32_t idx = tid; idx < (32u << D_SHIFT); idx += 128u) {
                const uint32_t r = idx >> D_SHIFT;
                const uint32_t d = idx & D_MASK;
                const uint32_t gt = t_base + r;
                sKV[r][d] = (gt < batch && g_base < group_sz)
                    ? __ushort_as_half(__ldg(&q16[static_cast<size_t>(gt) * q_width + (qh_base + g_base) * HEAD_DIM + d]))
                    : zero_h;
            }
        } else {
            for (uint32_t idx = tid; idx < (32u << D_SHIFT); idx += 128u) {
                const uint32_t r = idx >> D_SHIFT;
                const uint32_t d = idx & D_MASK;
                const uint32_t gt = t_base + r;
                sKV[r][d] = (gt < batch && g_base < group_sz)
                    ? __float2half_rn(__ldg(&qf[static_cast<size_t>(gt) * q_width + (qh_base + g_base) * HEAD_DIM + d]))
                    : zero_h;
            }
        }
        __syncthreads();
        if (g_off == 0u && warp_active) {
#pragma unroll
            for (uint32_t td = 0u; td < N_D_TILES; ++td) {
                wmma::load_matrix_sync(fragQ[td], &sKV[t_half * 16u][td * 16u], 136u);
            }
        }
        __syncthreads();

        // Stage Q for head g_base + 1 (if present)
        if (g_base + 1u < group_sz) {
            if (HEAD_DIM == 128u) {
                if (q_is_f16 != 0u) {
                    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
                        const uint32_t r = idx >> 5u;
                        const uint32_t w = idx & 31u;
                        const uint32_t d = w << 2u;
                        const uint32_t gt = t_base + r;
                        if (gt < batch) {
                            const size_t u2_off = ((static_cast<size_t>(gt) * q_width + (qh_base + g_base + 1u) * HEAD_DIM) >> 2u) + w;
                            reinterpret_cast<uint2*>(&sKV[r][d])[0] = __ldg(&q2[u2_off]);
                        } else {
                            reinterpret_cast<uint2*>(&sKV[r][d])[0] = make_uint2(0u, 0u);
                        }
                    }
                } else {
                    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
                        const uint32_t r = idx >> 5u;
                        const uint32_t w = idx & 31u;
                        const uint32_t d = w << 2u;
                        const uint32_t gt = t_base + r;
                        if (gt < batch) {
                            const float4 qv = __ldg(reinterpret_cast<const float4*>(
                                &qf[static_cast<size_t>(gt) * q_width + (qh_base + g_base + 1u) * HEAD_DIM + d]
                            ));
                            reinterpret_cast<uint2*>(&sKV[r][d])[0] = make_uint2(
                                acme_pack_f16x2(qv.x, qv.y),
                                acme_pack_f16x2(qv.z, qv.w)
                            );
                        } else {
                            reinterpret_cast<uint2*>(&sKV[r][d])[0] = make_uint2(0u, 0u);
                        }
                    }
                }
            } else if (q_is_f16 != 0u) {
                for (uint32_t idx = tid; idx < (32u << D_SHIFT); idx += 128u) {
                    const uint32_t r = idx >> D_SHIFT;
                    const uint32_t d = idx & D_MASK;
                    const uint32_t gt = t_base + r;
                    sKV[r][d] = (gt < batch)
                        ? __ushort_as_half(__ldg(&q16[static_cast<size_t>(gt) * q_width + (qh_base + g_base + 1u) * HEAD_DIM + d]))
                        : zero_h;
                }
            } else {
                for (uint32_t idx = tid; idx < (32u << D_SHIFT); idx += 128u) {
                    const uint32_t r = idx >> D_SHIFT;
                    const uint32_t d = idx & D_MASK;
                    const uint32_t gt = t_base + r;
                    sKV[r][d] = (gt < batch)
                        ? __float2half_rn(__ldg(&qf[static_cast<size_t>(gt) * q_width + (qh_base + g_base + 1u) * HEAD_DIM + d]))
                        : zero_h;
                }
            }
            __syncthreads();
            if (g_off == 1u && warp_active) {
#pragma unroll
                for (uint32_t td = 0u; td < N_D_TILES; ++td) {
                    wmma::load_matrix_sync(fragQ[td], &sKV[t_half * 16u][td * 16u], 136u);
                }
            }
            __syncthreads();
        }

        const uint32_t my_t = t_warp_base + r_local;
        const bool row_valid = head_valid && (my_t < batch);
        const uint32_t my_pos = start_pos + my_t;

        float m_row = -INFINITY;
        float l_row = 0.0f;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> accO[N_D_TILES];
        if (warp_active) {
#pragma unroll
            for (uint32_t td = 0u; td < N_D_TILES; ++td) {
                wmma::fill_fragment(accO[td], 0.0f);
            }
        }
        bool acc_zero = true;

        for (uint32_t k0 = 0u; k0 <= tile_max_pos; k0 += 32u) {
            const uint32_t tile_len = (tile_max_pos + 1u - k0 < 32u) ? (tile_max_pos + 1u - k0) : 32u;

            // Cooperative load K[k0..k0+32] -> sKV[32][136] (register-lean strided loop on full tiles).
            if (fast_q8_128) {
                const int* kc32 = reinterpret_cast<const int*>(k_cache);
                if (tile_len == 32u) {
                    const uint32_t w = lx;
                    const uint32_t d = lx << 2u;
                    const uint32_t g_grp = lx >> 3u;
                    const size_t kv_words_row = static_cast<size_t>(kv_width) >> 2u;
                    const size_t w_stride4 = kv_words_row * 4u;
                    const size_t s_stride4 = static_cast<size_t>(n_kv_heads) * 16u;
                    size_t base_w = (layer_kv_base >> 2u) + static_cast<size_t>(k0 + sg) * kv_words_row + w;
                    size_t base_s = layer_s_base + static_cast<size_t>(k0 + sg) * (static_cast<size_t>(n_kv_heads) * 4u) + g_grp;
                    for (uint32_t jt = sg; jt < 32u; jt += 4u) {
                        const float4 kv = unpack_i8x4_scaled(__ldg(&kc32[base_w]), __ldg(&k_scales[base_s]));
                        reinterpret_cast<uint2*>(&sKV[jt][d])[0] = make_uint2(
                            acme_pack_f16x2(kv.x, kv.y),
                            acme_pack_f16x2(kv.z, kv.w)
                        );
                        base_w += w_stride4;
                        base_s += s_stride4;
                    }
                } else {
                    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
                        const uint32_t jt = idx >> 5u;
                        const uint32_t w = idx & 31u;
                        const uint32_t d = w << 2u;
                        if (jt < tile_len) {
                            const uint32_t g_grp = w >> 3u;
                            const size_t p_row = static_cast<size_t>(k0 + jt);
                            const size_t w_off = (layer_kv_base + p_row * kv_width) >> 2u;
                            const size_t s_off = layer_s_base + p_row * n_kv_heads * 4u + g_grp;
                            const float4 kv = unpack_i8x4_scaled(__ldg(&kc32[w_off + w]), __ldg(&k_scales[s_off]));
                            reinterpret_cast<uint2*>(&sKV[jt][d])[0] = make_uint2(
                                acme_pack_f16x2(kv.x, kv.y),
                                acme_pack_f16x2(kv.z, kv.w)
                            );
                        } else {
                            reinterpret_cast<uint2*>(&sKV[jt][d])[0] = make_uint2(0u, 0u);
                        }
                    }
                }
            } else if (fast_f16_128) {
                const uint2* kc2 = reinterpret_cast<const uint2*>(k_cache);
                if (tile_len == 32u) {
                    const uint32_t w = lx;
                    const uint32_t d = lx << 2u;
                    const size_t kv_words_row = static_cast<size_t>(kv_width) >> 2u;
                    const size_t u2_stride4 = kv_words_row * 4u;
                    size_t base_u2 = (layer_kv_base >> 2u) + static_cast<size_t>(k0 + sg) * kv_words_row + w;
                    for (uint32_t jt = sg; jt < 32u; jt += 4u) {
                        reinterpret_cast<uint2*>(&sKV[jt][d])[0] = __ldg(&kc2[base_u2]);
                        base_u2 += u2_stride4;
                    }
                } else {
                    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
                        const uint32_t jt = idx >> 5u;
                        const uint32_t w = idx & 31u;
                        const uint32_t d = w << 2u;
                        if (jt < tile_len) {
                            const size_t p_row = static_cast<size_t>(k0 + jt);
                            const size_t u2_off = (layer_kv_base + p_row * kv_width) >> 2u;
                            reinterpret_cast<uint2*>(&sKV[jt][d])[0] = __ldg(&kc2[u2_off + w]);
                        } else {
                            reinterpret_cast<uint2*>(&sKV[jt][d])[0] = make_uint2(0u, 0u);
                        }
                    }
                }
            } else {
                for (uint32_t idx = tid; idx < (32u << D_SHIFT); idx += 128u) {
                    const uint32_t jt = idx >> D_SHIFT;
                    const uint32_t d = idx & D_MASK;
                    sKV[jt][d] = (jt < tile_len)
                        ? __float2half_rn(load_kv_elem(
                            k_cache, k_scales, kv_type, layer, n_ctx, n_kv_heads, HEAD_DIM, q8_group_size, k0 + jt, hkv, d
                        ))
                        : zero_h;
                }
            }
            __syncthreads();

            // WMMA S = Q * K^T -> sS[sg][16][32]
            if (warp_active) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> accS0;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> accS1;
                wmma::fill_fragment(accS0, 0.0f);
                wmma::fill_fragment(accS1, 0.0f);
#pragma unroll
                for (uint32_t td = 0u; td < N_D_TILES; ++td) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fragK;
                    wmma::load_matrix_sync(fragK, &sKV[0][td * 16u], 136u);
                    wmma::mma_sync(accS0, fragQ[td], fragK, accS0);
                    wmma::load_matrix_sync(fragK, &sKV[16][td * 16u], 136u);
                    wmma::mma_sync(accS1, fragQ[td], fragK, accS1);
                }
                wmma::store_matrix_sync(&sWork[sg].sS[0][0], accS0, 36u, wmma::mem_row_major);
                wmma::store_matrix_sync(&sWork[sg].sS[0][16], accS1, 36u, wmma::mem_row_major);
                __syncwarp();
            }

            // Online softmax (2 lanes per query row, log2/exp2f domain, bank-free float4/uint2).
            float alpha = 0.0f;
            if (warp_active) {
                const uint32_t c_base = c_half * 16u;
                const float4* s_row4 = reinterpret_cast<const float4*>(&sWork[sg].sS[r_local][c_base]);
                const float4 r0 = s_row4[0];
                const float4 r1 = s_row4[1];
                const float4 r2 = s_row4[2];
                const float4 r3 = s_row4[3];
                // Finish all reads from sWork[sg].sS before aliasing writes to sWork[sg].sP.
                __syncwarp();

                float v[16] = {
                    r0.x, r0.y, r0.z, r0.w,
                    r1.x, r1.y, r1.z, r1.w,
                    r2.x, r2.y, r2.z, r2.w,
                    r3.x, r3.y, r3.z, r3.w
                };
                float m_loc = -INFINITY;
                const bool all_causal = __all_sync(
                    ACME_FULL_WARP_MASK,
                    row_valid && (tile_len == 32u) && (k0 + 31u <= my_pos)
                );
                if (all_causal) {
#pragma unroll
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        v[j] *= scale_log2;
                        m_loc = fmaxf(m_loc, v[j]);
                    }
                    const float m_tile = fmaxf(m_loc, __shfl_xor_sync(ACME_FULL_WARP_MASK, m_loc, 1));
                    const float m_new = fmaxf(m_row, m_tile);
                    alpha = (m_row > -1e30f) ? exp2f(m_row - m_new) : 0.0f;
                    float l_loc = 0.0f;
#pragma unroll
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        v[j] = exp2f(v[j] - m_new);
                        l_loc += v[j];
                    }
                    const float l_tile = l_loc + __shfl_xor_sync(ACME_FULL_WARP_MASK, l_loc, 1);
                    l_row = l_row * alpha + l_tile;
                    m_row = m_new;
                } else {
#pragma unroll
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const uint32_t c = c_base + j;
                        const bool valid_k = row_valid && (c < tile_len) && (k0 + c <= my_pos);
                        v[j] = valid_k ? (v[j] * scale_log2) : -INFINITY;
                        m_loc = fmaxf(m_loc, v[j]);
                    }
                    const float m_tile = fmaxf(m_loc, __shfl_xor_sync(ACME_FULL_WARP_MASK, m_loc, 1));
                    const float m_new = fmaxf(m_row, m_tile);
                    alpha = (isfinite(m_row) && isfinite(m_new)) ? exp2f(m_row - m_new) : 0.0f;
                    float l_loc = 0.0f;
#pragma unroll
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        v[j] = (isfinite(v[j]) && isfinite(m_new)) ? exp2f(v[j] - m_new) : 0.0f;
                        l_loc += v[j];
                    }
                    const float l_tile = l_loc + __shfl_xor_sync(ACME_FULL_WARP_MASK, l_loc, 1);
                    l_row = l_row * alpha + l_tile;
                    m_row = m_new;
                }
                uint2* p_row2 = reinterpret_cast<uint2*>(&sWork[sg].sP[r_local][c_base]);
                p_row2[0] = make_uint2(acme_pack_f16x2(v[0], v[1]), acme_pack_f16x2(v[2], v[3]));
                p_row2[1] = make_uint2(acme_pack_f16x2(v[4], v[5]), acme_pack_f16x2(v[6], v[7]));
                p_row2[2] = make_uint2(acme_pack_f16x2(v[8], v[9]), acme_pack_f16x2(v[10], v[11]));
                p_row2[3] = make_uint2(acme_pack_f16x2(v[12], v[13]), acme_pack_f16x2(v[14], v[15]));
                __syncwarp();
            }
            __syncthreads();

            // Cooperative load V[k0..k0+32] -> sKV[32][136] (register-lean strided loop on full tiles).
            if (fast_q8_128) {
                const int* vc32 = reinterpret_cast<const int*>(v_cache);
                if (tile_len == 32u) {
                    const uint32_t w = lx;
                    const uint32_t d = lx << 2u;
                    const uint32_t g_grp = lx >> 3u;
                    const size_t kv_words_row = static_cast<size_t>(kv_width) >> 2u;
                    const size_t w_stride4 = kv_words_row * 4u;
                    const size_t s_stride4 = static_cast<size_t>(n_kv_heads) * 16u;
                    size_t base_w = (layer_kv_base >> 2u) + static_cast<size_t>(k0 + sg) * kv_words_row + w;
                    size_t base_s = layer_s_base + static_cast<size_t>(k0 + sg) * (static_cast<size_t>(n_kv_heads) * 4u) + g_grp;
                    for (uint32_t jt = sg; jt < 32u; jt += 4u) {
                        const float4 vv = unpack_i8x4_scaled(__ldg(&vc32[base_w]), __ldg(&v_scales[base_s]));
                        reinterpret_cast<uint2*>(&sKV[jt][d])[0] = make_uint2(
                            acme_pack_f16x2(vv.x, vv.y),
                            acme_pack_f16x2(vv.z, vv.w)
                        );
                        base_w += w_stride4;
                        base_s += s_stride4;
                    }
                } else {
                    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
                        const uint32_t jt = idx >> 5u;
                        const uint32_t w = idx & 31u;
                        const uint32_t d = w << 2u;
                        if (jt < tile_len) {
                            const uint32_t g_grp = w >> 3u;
                            const size_t p_row = static_cast<size_t>(k0 + jt);
                            const size_t w_off = (layer_kv_base + p_row * kv_width) >> 2u;
                            const size_t s_off = layer_s_base + p_row * n_kv_heads * 4u + g_grp;
                            const float4 vv = unpack_i8x4_scaled(__ldg(&vc32[w_off + w]), __ldg(&v_scales[s_off]));
                            reinterpret_cast<uint2*>(&sKV[jt][d])[0] = make_uint2(
                                acme_pack_f16x2(vv.x, vv.y),
                                acme_pack_f16x2(vv.z, vv.w)
                            );
                        } else {
                            reinterpret_cast<uint2*>(&sKV[jt][d])[0] = make_uint2(0u, 0u);
                        }
                    }
                }
            } else if (fast_f16_128) {
                const uint2* vc2 = reinterpret_cast<const uint2*>(v_cache);
                if (tile_len == 32u) {
                    const uint32_t w = lx;
                    const uint32_t d = lx << 2u;
                    const size_t kv_words_row = static_cast<size_t>(kv_width) >> 2u;
                    const size_t u2_stride4 = kv_words_row * 4u;
                    size_t base_u2 = (layer_kv_base >> 2u) + static_cast<size_t>(k0 + sg) * kv_words_row + w;
                    for (uint32_t jt = sg; jt < 32u; jt += 4u) {
                        reinterpret_cast<uint2*>(&sKV[jt][d])[0] = __ldg(&vc2[base_u2]);
                        base_u2 += u2_stride4;
                    }
                } else {
                    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
                        const uint32_t jt = idx >> 5u;
                        const uint32_t w = idx & 31u;
                        const uint32_t d = w << 2u;
                        if (jt < tile_len) {
                            const size_t p_row = static_cast<size_t>(k0 + jt);
                            const size_t u2_off = (layer_kv_base + p_row * kv_width) >> 2u;
                            reinterpret_cast<uint2*>(&sKV[jt][d])[0] = __ldg(&vc2[u2_off + w]);
                        } else {
                            reinterpret_cast<uint2*>(&sKV[jt][d])[0] = make_uint2(0u, 0u);
                        }
                    }
                }
            } else {
                for (uint32_t idx = tid; idx < (32u << D_SHIFT); idx += 128u) {
                    const uint32_t jt = idx >> D_SHIFT;
                    const uint32_t d = idx & D_MASK;
                    sKV[jt][d] = (jt < tile_len)
                        ? __float2half_rn(load_kv_elem(
                            v_cache, v_scales, kv_type, layer, n_ctx, n_kv_heads, HEAD_DIM, q8_group_size, k0 + jt, hkv, d
                        ))
                        : zero_h;
                }
            }
            __syncthreads();

            // Register-resident WMMA PV = sP * sKV: keep accO[td] in Tensor Core registers
            // across k0 tiles and only stage through sTile when alpha actually rescales.
            if (warp_active) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fragP0;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fragP1;
                wmma::load_matrix_sync(fragP0, &sWork[sg].sP[0][0], 40u);
                wmma::load_matrix_sync(fragP1, &sWork[sg].sP[0][16], 40u);
                // Finish all reads from sWork[sg].sP before aliasing sTile in sWork[sg].sS.
                __syncwarp();
                const bool all_one = !acc_zero && __all_sync(ACME_FULL_WARP_MASK, alpha == 1.0f);
                const bool all_zero = acc_zero || __all_sync(ACME_FULL_WARP_MASK, alpha == 0.0f);
                if (!all_one) {
                    if (all_zero) {
                        if (!acc_zero) {
#pragma unroll
                            for (uint32_t td = 0u; td < N_D_TILES; ++td) {
                                wmma::fill_fragment(accO[td], 0.0f);
                            }
                        }
                    } else {
                        // Batch 2 tiles at a time inside sWork[sg].sS (ldm=36) to halve warp barriers.
                        const uint32_t c_base = c_half * 16u;
#pragma unroll
                        for (uint32_t td = 0u; td < N_D_TILES; td += 2u) {
                            wmma::store_matrix_sync(&sWork[sg].sS[0][0], accO[td], 36u, wmma::mem_row_major);
                            wmma::store_matrix_sync(&sWork[sg].sS[0][16], accO[td + 1u], 36u, wmma::mem_row_major);
                            __syncwarp();
                            float4* st4 = reinterpret_cast<float4*>(&sWork[sg].sS[r_local][c_base]);
#pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                float4 a = st4[j];
                                a.x *= alpha; a.y *= alpha; a.z *= alpha; a.w *= alpha;
                                st4[j] = a;
                            }
                            __syncwarp();
                            wmma::load_matrix_sync(accO[td], &sWork[sg].sS[0][0], 36u, wmma::mem_row_major);
                            wmma::load_matrix_sync(accO[td + 1u], &sWork[sg].sS[0][16], 36u, wmma::mem_row_major);
                            __syncwarp();
                        }
                    }
                }
#pragma unroll
                for (uint32_t td = 0u; td < N_D_TILES; ++td) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fragV;
                    wmma::load_matrix_sync(fragV, &sKV[0][td * 16u], 136u);
                    wmma::mma_sync(accO[td], fragP0, fragV, accO[td]);
                    wmma::load_matrix_sync(fragV, &sKV[16][td * 16u], 136u);
                    wmma::mma_sync(accO[td], fragP1, fragV, accO[td]);
                }
                acc_zero = false;
            }
            __syncthreads();
        }

        if (warp_active) {
            float* sTile = &sWork[sg].sS[0][0];
            const uint32_t base_idx = r_local * 20u + c_half * 8u;
            const float inv_l = (row_valid && l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
            if (OUT_F16) {
                uint16_t* oh_row = reinterpret_cast<uint16_t*>(out) + static_cast<size_t>(my_t) * q_width + qh * HEAD_DIM + c_half * 8u;
#pragma unroll
                for (uint32_t td = 0u; td < N_D_TILES; ++td) {
                    wmma::store_matrix_sync(sTile, accO[td], 20u, wmma::mem_row_major);
                    __syncwarp();
                    if (row_valid) {
                        const float4* st4 = reinterpret_cast<const float4*>(&sTile[base_idx]);
                        const float4 a0 = st4[0];
                        const float4 a1 = st4[1];
                        uint2* dst2 = reinterpret_cast<uint2*>(oh_row + td * 16u);
                        dst2[0] = make_uint2(
                            acme_pack_f16x2(a0.x * inv_l, a0.y * inv_l),
                            acme_pack_f16x2(a0.z * inv_l, a0.w * inv_l)
                        );
                        dst2[1] = make_uint2(
                            acme_pack_f16x2(a1.x * inv_l, a1.y * inv_l),
                            acme_pack_f16x2(a1.z * inv_l, a1.w * inv_l)
                        );
                    }
                    __syncwarp();
                }
            } else {
                float* oh_row = reinterpret_cast<float*>(out) + static_cast<size_t>(my_t) * q_width + qh * HEAD_DIM + c_half * 8u;
#pragma unroll
                for (uint32_t td = 0u; td < N_D_TILES; ++td) {
                    wmma::store_matrix_sync(sTile, accO[td], 20u, wmma::mem_row_major);
                    __syncwarp();
                    if (row_valid) {
                        const float4* st4 = reinterpret_cast<const float4*>(&sTile[base_idx]);
                        const float4 a0 = st4[0];
                        const float4 a1 = st4[1];
                        float4* dst4 = reinterpret_cast<float4*>(oh_row + td * 16u);
                        dst4[0] = make_float4(a0.x * inv_l, a0.y * inv_l, a0.z * inv_l, a0.w * inv_l);
                        dst4[1] = make_float4(a1.x * inv_l, a1.y * inv_l, a1.z * inv_l, a1.w * inv_l);
                    }
                    __syncwarp();
                }
            }
        }
        __syncthreads();
    }
}

// Direct FP16-output WMMA FlashAttention-2 prefill (head_dim == 64 or 128, blockDim = (32, 4, 1)).
extern "C" __global__ __launch_bounds__(128, 2) void acme_flash_attn_prefill_f16(
    const uint8_t* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* k_scales,
    const float* v_scales,
    uint16_t* out,
    uint32_t layer,
    uint32_t n_ctx,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t kv_type,
    uint32_t q8_group_size,
    uint32_t start_pos,
    uint32_t batch,
    float scale,
    uint32_t q_is_f16
) {
    __shared__ __align__(16) AcmeFa2WmmaSmem smem;
    if (head_dim == 128u) {
        flash_attn_prefill_wmma<true, 128u>(
            smem, q, k_cache, v_cache, k_scales, v_scales, out,
            layer, n_ctx, n_heads, n_kv_heads, kv_type, q8_group_size, start_pos, batch, scale, q_is_f16
        );
    } else if (head_dim == 64u) {
        flash_attn_prefill_wmma<true, 64u>(
            smem, q, k_cache, v_cache, k_scales, v_scales, out,
            layer, n_ctx, n_heads, n_kv_heads, kv_type, q8_group_size, start_pos, batch, scale, q_is_f16
        );
    }
}

// Tiled GQA FlashAttention-2 prefill (head_dim <= 128).
// Dispatches WMMA Tensor Core path for head_dim == 64 or 128 when blockDim is (32, 4, 1).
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
    __shared__ __align__(16) AcmeFa2PrefillSmem smem;
    if (blockDim.x == 32u && blockDim.y == 4u) {
        if (head_dim == 128u) {
            flash_attn_prefill_wmma<false, 128u>(
                smem.wmma, q, k_cache, v_cache, k_scales, v_scales, out,
                layer, n_ctx, n_heads, n_kv_heads, kv_type, q8_group_size, start_pos, batch, scale, 0u
            );
            return;
        }
        if (head_dim == 64u) {
            flash_attn_prefill_wmma<false, 64u>(
                smem.wmma, q, k_cache, v_cache, k_scales, v_scales, out,
                layer, n_ctx, n_heads, n_kv_heads, kv_type, q8_group_size, start_pos, batch, scale, 0u
            );
            return;
        }
    }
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

    // Shared memory: aliased with WMMA workspace (17.5 KB total, avoids duplicating SMEM).
    half (&sK)[32][128] = smem.fb.sK;
    half (&sV)[32][128] = smem.fb.sV;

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

__device__ __forceinline__ void flash_attn_decode_splitk_part_impl(
    float* s_m,
    float* s_l,
    float s_o[4][256],
    const float* q,
    const uint8_t* k_cache,
    const uint8_t* v_cache,
    const float* k_scales,
    const float* v_scales,
    float* split_meta,
    float* split_out,
    uint32_t pos,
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

    const uint32_t lx = threadIdx.x;
    const uint32_t sg = threadIdx.y;
    const uint32_t n_kv = pos + 1u;
    const uint32_t group_sz = n_heads / n_kv_heads;
    const uint32_t qh_base = hkv * group_sz;
    const uint32_t kv_width = n_kv_heads * head_dim;

    const uint32_t min_per_split = 64u;
    uint32_t active_sc = (n_kv + min_per_split - 1u) / min_per_split;
    if (active_sc < 1u) active_sc = 1u;
    if (active_sc > sc) active_sc = sc;
    if (split_id >= active_sc) {
        if (lx == 0u && sg == 0u) {
            for (uint32_t g = 0u; g < group_sz; ++g) {
                const size_t mb = (static_cast<size_t>(qh_base + g) * ACME_FA_MAX_SPLITS + split_id) * 2u;
                split_meta[mb + 0u] = -INFINITY;
                split_meta[mb + 1u] = 0.0f;
            }
        }
        return;
    }

    const uint32_t chunk = (n_kv + active_sc - 1u) / active_sc;
    const uint32_t p_start = (split_id * chunk < n_kv) ? (split_id * chunk) : n_kv;
    const uint32_t p_end = (p_start + chunk < n_kv) ? (p_start + chunk) : n_kv;

    // Fast Path A: Q8_G with head_dim=128, group_size=32 (coalesced int32 + __dp4a + simultaneous K/V __ldg).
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
            const float dqs0 = dq0 * scale;
            const float dqs1 = dq1 * scale;
            float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float m0 = -INFINITY, l0 = 0.0f;
            float m1 = -INFINITY, l1 = 0.0f;

            uint32_t p = p_start + sg;
            for (; p + 4u < p_end; p += 8u) {
                const size_t w0 = layer_kv_w + static_cast<size_t>(p) * kv_stride_w + lx;
                const size_t s0 = layer_s + static_cast<size_t>(p) * s_stride + g_idx;
                const size_t w1 = w0 + static_cast<size_t>(4u) * kv_stride_w;
                const size_t s1 = s0 + static_cast<size_t>(4u) * s_stride;
                const int k4_0 = __ldg(&kc32[w0]);
                const float ks_0 = __ldg(&k_scales[s0]);
                const int v4_0 = __ldg(&vc32[w0]);
                const float vs_0 = __ldg(&v_scales[s0]);
                const int k4_1 = __ldg(&kc32[w1]);
                const float ks_1 = __ldg(&k_scales[s1]);
                const int v4_1 = __ldg(&vc32[w1]);
                const float vs_1 = __ldg(&v_scales[s1]);

                {
                    const float sc0 = acme_warp_sum((dqs0 * ks_0) * static_cast<float>(acme_dp4a(k4_0, qi0, 0)));
                    const float sc1 = acme_warp_sum((dqs1 * ks_0) * static_cast<float>(acme_dp4a(k4_0, qi1, 0)));
                    const float mn0 = fmaxf(m0, sc0);
                    const float al0 = isfinite(m0) ? expf(m0 - mn0) : 0.0f;
                    const float pr0 = expf(sc0 - mn0);
                    l0 = l0 * al0 + pr0; m0 = mn0;
                    const float mn1 = fmaxf(m1, sc1);
                    const float al1 = isfinite(m1) ? expf(m1 - mn1) : 0.0f;
                    const float pr1 = expf(sc1 - mn1);
                    l1 = l1 * al1 + pr1; m1 = mn1;
                    const float4 vv = unpack_i8x4_scaled(v4_0, vs_0);
                    o0[0] = o0[0] * al0 + pr0 * vv.x; o0[1] = o0[1] * al0 + pr0 * vv.y;
                    o0[2] = o0[2] * al0 + pr0 * vv.z; o0[3] = o0[3] * al0 + pr0 * vv.w;
                    o1[0] = o1[0] * al1 + pr1 * vv.x; o1[1] = o1[1] * al1 + pr1 * vv.y;
                    o1[2] = o1[2] * al1 + pr1 * vv.z; o1[3] = o1[3] * al1 + pr1 * vv.w;
                }
                {
                    const float sc0 = acme_warp_sum((dqs0 * ks_1) * static_cast<float>(acme_dp4a(k4_1, qi0, 0)));
                    const float sc1 = acme_warp_sum((dqs1 * ks_1) * static_cast<float>(acme_dp4a(k4_1, qi1, 0)));
                    const float mn0 = fmaxf(m0, sc0);
                    const float al0 = isfinite(m0) ? expf(m0 - mn0) : 0.0f;
                    const float pr0 = expf(sc0 - mn0);
                    l0 = l0 * al0 + pr0; m0 = mn0;
                    const float mn1 = fmaxf(m1, sc1);
                    const float al1 = isfinite(m1) ? expf(m1 - mn1) : 0.0f;
                    const float pr1 = expf(sc1 - mn1);
                    l1 = l1 * al1 + pr1; m1 = mn1;
                    const float4 vv = unpack_i8x4_scaled(v4_1, vs_1);
                    o0[0] = o0[0] * al0 + pr0 * vv.x; o0[1] = o0[1] * al0 + pr0 * vv.y;
                    o0[2] = o0[2] * al0 + pr0 * vv.z; o0[3] = o0[3] * al0 + pr0 * vv.w;
                    o1[0] = o1[0] * al1 + pr1 * vv.x; o1[1] = o1[1] * al1 + pr1 * vv.y;
                    o1[2] = o1[2] * al1 + pr1 * vv.z; o1[3] = o1[3] * al1 + pr1 * vv.w;
                }
            }
            if (p < p_end) {
                const size_t w_off = layer_kv_w + static_cast<size_t>(p) * kv_stride_w + lx;
                const size_t s_off = layer_s + static_cast<size_t>(p) * s_stride + g_idx;
                const int k4 = __ldg(&kc32[w_off]);
                const float ks = __ldg(&k_scales[s_off]);
                const int v4 = __ldg(&vc32[w_off]);
                const float vs = __ldg(&v_scales[s_off]);
                const float sc0 = acme_warp_sum((dqs0 * ks) * static_cast<float>(acme_dp4a(k4, qi0, 0)));
                const float sc1 = acme_warp_sum((dqs1 * ks) * static_cast<float>(acme_dp4a(k4, qi1, 0)));
                const float mn0 = fmaxf(m0, sc0);
                const float al0 = isfinite(m0) ? expf(m0 - mn0) : 0.0f;
                const float pr0 = expf(sc0 - mn0);
                l0 = l0 * al0 + pr0; m0 = mn0;
                const float mn1 = fmaxf(m1, sc1);
                const float al1 = isfinite(m1) ? expf(m1 - mn1) : 0.0f;
                const float pr1 = expf(sc1 - mn1);
                l1 = l1 * al1 + pr1; m1 = mn1;
                const float4 vv = unpack_i8x4_scaled(v4, vs);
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
                const int k4 = __ldg(&kc32[w_off]);
                const float ks = __ldg(&k_scales[s_off]);
                const int v4 = __ldg(&vc32[w_off]);
                const float vs = __ldg(&v_scales[s_off]);
                const float sc0 = acme_warp_sum((dq0 * ks) * static_cast<float>(acme_dp4a(k4, qi0, 0))) * scale;
                const float mn0 = fmaxf(m0, sc0);
                const float al0 = isfinite(m0) ? expf(m0 - mn0) : 0.0f;
                const float pr0 = expf(sc0 - mn0);
                l0 = l0 * al0 + pr0; m0 = mn0;
                const float4 vv = unpack_i8x4_scaled(v4, vs);
                o0[0] = o0[0] * al0 + pr0 * vv.x; o0[1] = o0[1] * al0 + pr0 * vv.y;
                o0[2] = o0[2] * al0 + pr0 * vv.z; o0[3] = o0[3] * al0 + pr0 * vv.w;
            }
            s_o[sg][d0 + 0u] = o0[0]; s_o[sg][d0 + 1u] = o0[1]; s_o[sg][d0 + 2u] = o0[2]; s_o[sg][d0 + 3u] = o0[3];
            splitk_merge_4warps(qh_base + g, split_id, sg, lx, 128u, m0, l0, s_m, s_l, s_o, split_meta, split_out);
        }
        return;
    }

    // Fast Path B: F16 with head_dim=128 (coalesced uint2 + simultaneous K/V __ldg).
    if (kv_type == ACME_KV_F16 && head_dim == 128u && group_sz <= 8u) {
        const uint32_t d0 = lx << 2u;
        const uint2* kc2 = reinterpret_cast<const uint2*>(k_cache);
        const uint2* vc2 = reinterpret_cast<const uint2*>(v_cache);
        const size_t layer_kv_u2 = (static_cast<size_t>(layer) * n_ctx * kv_width + hkv * 128u) >> 2u;
        const size_t kv_stride_u2 = kv_width >> 2u;

        if (group_sz == 2u) {
            const float4 qf0_r = reinterpret_cast<const float4*>(q + static_cast<size_t>(qh_base + 0u) * 128u)[lx];
            const float4 qf1_r = reinterpret_cast<const float4*>(q + static_cast<size_t>(qh_base + 1u) * 128u)[lx];
            const float4 qf0 = make_float4(qf0_r.x * scale, qf0_r.y * scale, qf0_r.z * scale, qf0_r.w * scale);
            const float4 qf1 = make_float4(qf1_r.x * scale, qf1_r.y * scale, qf1_r.z * scale, qf1_r.w * scale);
            float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float m0 = -INFINITY, l0 = 0.0f;
            float m1 = -INFINITY, l1 = 0.0f;
            uint32_t p = p_start + sg;
            for (; p + 4u < p_end; p += 8u) {
                const size_t off0 = layer_kv_u2 + static_cast<size_t>(p) * kv_stride_u2 + lx;
                const size_t off1 = off0 + static_cast<size_t>(4u) * kv_stride_u2;
                const uint2 kv_u2_0 = __ldg(&kc2[off0]);
                const uint2 vv_u2_0 = __ldg(&vc2[off0]);
                const uint2 kv_u2_1 = __ldg(&kc2[off1]);
                const uint2 vv_u2_1 = __ldg(&vc2[off1]);

                {
                    const float4 kv = unpack_f16x4(kv_u2_0);
                    const float d0_acc = qf0.x * kv.x + qf0.y * kv.y + qf0.z * kv.z + qf0.w * kv.w;
                    const float d1_acc = qf1.x * kv.x + qf1.y * kv.y + qf1.z * kv.z + qf1.w * kv.w;
                    const float sc0 = acme_warp_sum(d0_acc);
                    const float sc1 = acme_warp_sum(d1_acc);
                    const float mn0 = fmaxf(m0, sc0);
                    const float al0 = isfinite(m0) ? expf(m0 - mn0) : 0.0f;
                    const float pr0 = expf(sc0 - mn0);
                    l0 = l0 * al0 + pr0; m0 = mn0;
                    const float mn1 = fmaxf(m1, sc1);
                    const float al1 = isfinite(m1) ? expf(m1 - mn1) : 0.0f;
                    const float pr1 = expf(sc1 - mn1);
                    l1 = l1 * al1 + pr1; m1 = mn1;
                    const float4 vv = unpack_f16x4(vv_u2_0);
                    o0[0] = o0[0] * al0 + pr0 * vv.x; o0[1] = o0[1] * al0 + pr0 * vv.y;
                    o0[2] = o0[2] * al0 + pr0 * vv.z; o0[3] = o0[3] * al0 + pr0 * vv.w;
                    o1[0] = o1[0] * al1 + pr1 * vv.x; o1[1] = o1[1] * al1 + pr1 * vv.y;
                    o1[2] = o1[2] * al1 + pr1 * vv.z; o1[3] = o1[3] * al1 + pr1 * vv.w;
                }
                {
                    const float4 kv = unpack_f16x4(kv_u2_1);
                    const float d0_acc = qf0.x * kv.x + qf0.y * kv.y + qf0.z * kv.z + qf0.w * kv.w;
                    const float d1_acc = qf1.x * kv.x + qf1.y * kv.y + qf1.z * kv.z + qf1.w * kv.w;
                    const float sc0 = acme_warp_sum(d0_acc);
                    const float sc1 = acme_warp_sum(d1_acc);
                    const float mn0 = fmaxf(m0, sc0);
                    const float al0 = isfinite(m0) ? expf(m0 - mn0) : 0.0f;
                    const float pr0 = expf(sc0 - mn0);
                    l0 = l0 * al0 + pr0; m0 = mn0;
                    const float mn1 = fmaxf(m1, sc1);
                    const float al1 = isfinite(m1) ? expf(m1 - mn1) : 0.0f;
                    const float pr1 = expf(sc1 - mn1);
                    l1 = l1 * al1 + pr1; m1 = mn1;
                    const float4 vv = unpack_f16x4(vv_u2_1);
                    o0[0] = o0[0] * al0 + pr0 * vv.x; o0[1] = o0[1] * al0 + pr0 * vv.y;
                    o0[2] = o0[2] * al0 + pr0 * vv.z; o0[3] = o0[3] * al0 + pr0 * vv.w;
                    o1[0] = o1[0] * al1 + pr1 * vv.x; o1[1] = o1[1] * al1 + pr1 * vv.y;
                    o1[2] = o1[2] * al1 + pr1 * vv.z; o1[3] = o1[3] * al1 + pr1 * vv.w;
                }
            }
            if (p < p_end) {
                const size_t off = layer_kv_u2 + static_cast<size_t>(p) * kv_stride_u2 + lx;
                const uint2 kv_u2 = __ldg(&kc2[off]);
                const uint2 vv_u2 = __ldg(&vc2[off]);
                const float4 kv = unpack_f16x4(kv_u2);
                const float d0_acc = qf0.x * kv.x + qf0.y * kv.y + qf0.z * kv.z + qf0.w * kv.w;
                const float d1_acc = qf1.x * kv.x + qf1.y * kv.y + qf1.z * kv.z + qf1.w * kv.w;
                const float sc0 = acme_warp_sum(d0_acc);
                const float sc1 = acme_warp_sum(d1_acc);
                const float mn0 = fmaxf(m0, sc0);
                const float al0 = isfinite(m0) ? expf(m0 - mn0) : 0.0f;
                const float pr0 = expf(sc0 - mn0);
                l0 = l0 * al0 + pr0; m0 = mn0;
                const float mn1 = fmaxf(m1, sc1);
                const float al1 = isfinite(m1) ? expf(m1 - mn1) : 0.0f;
                const float pr1 = expf(sc1 - mn1);
                l1 = l1 * al1 + pr1; m1 = mn1;
                const float4 vv = unpack_f16x4(vv_u2);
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
                const uint2 kv_u2 = __ldg(&kc2[off]);
                const uint2 vv_u2 = __ldg(&vc2[off]);
                const float4 kv = unpack_f16x4(kv_u2);
                const float sc0 = acme_warp_sum(qf0.x * kv.x + qf0.y * kv.y + qf0.z * kv.z + qf0.w * kv.w) * scale;
                const float mn0 = fmaxf(m0, sc0);
                const float al0 = isfinite(m0) ? expf(m0 - mn0) : 0.0f;
                const float pr0 = expf(sc0 - mn0);
                l0 = l0 * al0 + pr0; m0 = mn0;
                const float4 vv = unpack_f16x4(vv_u2);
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
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][256];
    const uint32_t pos = (use_pos_dev != 0u) ? meta_dev[1] : pos_imm;
    flash_attn_decode_splitk_part_impl(
        s_m, s_l, s_o, q, k_cache, v_cache, k_scales, v_scales,
        split_meta, split_out, pos, layer, n_ctx, n_heads, n_kv_heads,
        head_dim, kv_type, q8_group_size, split_count, scale
    );
}

// Batched multi-slot Split-K Flash-Decoding Pass 1 (`1` launch for all `B` slots).
// Grid: `(n_kv_heads, split_count, batch)`, Block: `(32, 4, 1)`.
extern "C" __global__ void acme_flash_attn_decode_splitk_part_batched(
    const float* q,
    const AcmeSlotKvDesc* slot_descs,
    float* split_meta,
    float* split_out,
    uint32_t layer,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t kv_type,
    uint32_t split_count,
    uint32_t batch,
    float scale
) {
    const uint32_t slot_i = blockIdx.z;
    if (slot_i >= batch) {
        return;
    }
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][256];
    const AcmeSlotKvDesc desc = slot_descs[slot_i];
    const float* q_slot = q + static_cast<size_t>(slot_i) * n_heads * head_dim;
    float* meta_slot = split_meta + static_cast<size_t>(slot_i) * n_heads * ACME_FA_MAX_SPLITS * 2u;
    float* out_slot = split_out + static_cast<size_t>(slot_i) * n_heads * ACME_FA_MAX_SPLITS * head_dim;
    flash_attn_decode_splitk_part_impl(
        s_m, s_l, s_o, q_slot,
        reinterpret_cast<const uint8_t*>(desc.k_buf),
        reinterpret_cast<const uint8_t*>(desc.v_buf),
        reinterpret_cast<const float*>(desc.k_scales),
        reinterpret_cast<const float*>(desc.v_scales),
        meta_slot, out_slot, desc.pos, layer, desc.n_ctx, n_heads, n_kv_heads,
        head_dim, kv_type, desc.q8_group_size, split_count, scale
    );
}

__device__ __forceinline__ void flash_attn_decode_splitk_reduce_impl(
    int s_q[4][32],
    const float* split_meta,
    const float* split_out,
    float* out,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t split_count,
    uint32_t* q8_out,
    uint32_t write_q8
) {
    const uint32_t sg = threadIdx.y;
    const uint32_t h = blockIdx.x * blockDim.y + sg;
    const uint32_t sc = (split_count > 0u) ? split_count : 1u;
    if (sg >= 4u || h >= n_heads || sc > ACME_FA_MAX_SPLITS) {
        return;
    }
    const uint32_t lane = threadIdx.x & 31u;
    const bool emit_q8 = (write_q8 != 0u) && ((head_dim & 31u) == 0u);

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
            s_q[sg][lane] = qv;
            const int bsum_lo = acme_warp_sum_i32((lane < 16u) ? qv : 0);
            const int bsum_hi = acme_warp_sum_i32((lane >= 16u) ? qv : 0);
            __syncwarp();
            const size_t blk_off = (static_cast<size_t>(h) * (head_dim >> 5u) + k) * ACME_Q8_1_WORDS;
            if (lane < 8u) {
                q8_out[blk_off + 2u + lane] = static_cast<uint32_t>(acme_pack_i8x4(
                    s_q[sg][lane * 4u + 0u],
                    s_q[sg][lane * 4u + 1u],
                    s_q[sg][lane * 4u + 2u],
                    s_q[sg][lane * 4u + 3u]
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

// Split-K Flash-Decoding Pass 2: online-softmax merge across `0..split_count`.
// Supports multi-warp blocks (`blockDim = (32, 4, 1)` or `(32, 1, 1)`).
// When `write_q8 != 0 && (head_dim & 31) == 0`, fuses `Q8_1` quantization directly into `q8_out`.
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
    __shared__ int s_q[4][32];
    flash_attn_decode_splitk_reduce_impl(
        s_q, split_meta, split_out, out, n_heads, head_dim, split_count, q8_out, write_q8
    );
}

// Batched multi-slot Split-K Flash-Decoding Pass 2 (`1` launch for all `B` slots).
// Grid: `(ceil(n_heads / 4), batch, 1)`, Block: `(32, 4, 1)`.
extern "C" __global__ void acme_flash_attn_decode_splitk_reduce_batched(
    const float* split_meta,
    const float* split_out,
    float* out,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t split_count,
    uint32_t* q8_out,
    uint32_t write_q8,
    uint32_t batch
) {
    const uint32_t slot_i = blockIdx.y;
    if (slot_i >= batch) {
        return;
    }
    __shared__ int s_q[4][32];
    const float* meta_slot = split_meta + static_cast<size_t>(slot_i) * n_heads * ACME_FA_MAX_SPLITS * 2u;
    const float* out_split_slot = split_out + static_cast<size_t>(slot_i) * n_heads * ACME_FA_MAX_SPLITS * head_dim;
    float* out_slot = out + static_cast<size_t>(slot_i) * n_heads * head_dim;
    uint32_t* q8_slot = q8_out
        + static_cast<size_t>(slot_i) * (static_cast<size_t>(n_heads) * (head_dim >> 5u)) * ACME_Q8_1_WORDS;
    flash_attn_decode_splitk_reduce_impl(
        s_q, meta_slot, out_split_slot, out_slot, n_heads, head_dim, split_count, q8_slot, write_q8
    );
}

__device__ __forceinline__ uint32_t paged_phys_pos(const uint32_t* block_table, uint32_t logical_pos) {
    const uint32_t phys_blk = __ldg(&block_table[logical_pos >> 4u]);
    return (phys_blk << 4u) | (logical_pos & 15u);
}

// PagedAttention WMMA Tensor Core FlashAttention-2 prefill (head_dim == 64 or 128).
// Each 32-token K/V tile maps to exactly 2 contiguous 16-token physical blocks (`b0`, `b1`).
template <bool OUT_F16, uint32_t HEAD_DIM>
__device__ __forceinline__ void flash_attn_prefill_wmma_paged(
    AcmeFa2WmmaSmem& smem,
    const void* q,
    const uint8_t* k_pool,
    const uint8_t* v_pool,
    const float* k_scales,
    const float* v_scales,
    const uint32_t* block_table,
    void* out,
    uint32_t layer,
    uint32_t pool_tokens,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t kv_type,
    uint32_t q8_group_size,
    uint32_t start_pos,
    uint32_t batch,
    float scale,
    uint32_t q_is_f16
) {
    using namespace nvcuda;
    const uint32_t hkv = blockIdx.x;
    const uint32_t t_tile = (gridDim.y - 1u) - blockIdx.y;
    const uint32_t t_base = t_tile * 32u;
    if (hkv >= n_kv_heads || t_base >= batch) {
        return;
    }

    const float* qf = reinterpret_cast<const float*>(q);
    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(q);
    const uint2* q2 = reinterpret_cast<const uint2*>(q);

    half (&sKV)[32][136] = smem.sKV;
    AcmeFa2WmmaWork (&sWork)[4] = smem.sWork;
    const uint32_t lx = threadIdx.x;
    const uint32_t sg = threadIdx.y;
    const uint32_t tid = sg * 32u + lx;
    const uint32_t g_off = sg >> 1u;
    const uint32_t t_half = sg & 1u;
    const uint32_t r_local = lx >> 1u;
    const uint32_t c_half = lx & 1u;

    const uint32_t group_sz = n_heads / n_kv_heads;
    const uint32_t qh_base = hkv * group_sz;
    const uint32_t q_width = n_heads * HEAD_DIM;
    const uint32_t kv_width = n_kv_heads * HEAD_DIM;
    static constexpr uint32_t N_D_TILES = HEAD_DIM >> 4u;
    static constexpr uint32_t D_SHIFT = (HEAD_DIM == 128u) ? 7u : 6u;
    static constexpr uint32_t D_MASK = HEAD_DIM - 1u;
    const uint32_t tile_last_tok = (t_base + 31u < batch) ? (t_base + 31u) : (batch - 1u);
    const uint32_t tile_max_pos = start_pos + tile_last_tok;

    const bool fast_q8_128 = (HEAD_DIM == 128u) && (kv_type == ACME_KV_Q8) && (q8_group_size == 32u);
    const bool fast_f16_128 = (HEAD_DIM == 128u) && (kv_type == ACME_KV_F16);
    const size_t layer_kv_base = static_cast<size_t>(layer) * pool_tokens * kv_width + hkv * HEAD_DIM;
    const size_t layer_s_base = (static_cast<size_t>(layer) * pool_tokens * n_kv_heads + hkv) * 4u;
    const half zero_h = __float2half(0.0f);
    const float scale_log2 = scale * 1.4426950408889634f;

    for (uint32_t g_base = 0u; g_base < group_sz; g_base += 2u) {
        const uint32_t g = g_base + g_off;
        const bool head_valid = (g < group_sz);
        const uint32_t qh = qh_base + (head_valid ? g : 0u);
        const uint32_t t_warp_base = t_base + t_half * 16u;
        const bool warp_active = head_valid && (t_warp_base < batch);

        wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fragQ[N_D_TILES];
        if (HEAD_DIM == 128u) {
            if (q_is_f16 != 0u) {
                for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
                    const uint32_t r = idx >> 5u;
                    const uint32_t w = idx & 31u;
                    const uint32_t d = w << 2u;
                    const uint32_t gt = t_base + r;
                    if (gt < batch && g_base < group_sz) {
                        const size_t u2_off = ((static_cast<size_t>(gt) * q_width + (qh_base + g_base) * HEAD_DIM) >> 2u) + w;
                        reinterpret_cast<uint2*>(&sKV[r][d])[0] = __ldg(&q2[u2_off]);
                    } else {
                        reinterpret_cast<uint2*>(&sKV[r][d])[0] = make_uint2(0u, 0u);
                    }
                }
            } else {
                for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
                    const uint32_t r = idx >> 5u;
                    const uint32_t w = idx & 31u;
                    const uint32_t d = w << 2u;
                    const uint32_t gt = t_base + r;
                    if (gt < batch && g_base < group_sz) {
                        const float4 qv = __ldg(reinterpret_cast<const float4*>(
                            &qf[static_cast<size_t>(gt) * q_width + (qh_base + g_base) * HEAD_DIM + d]
                        ));
                        reinterpret_cast<uint2*>(&sKV[r][d])[0] = make_uint2(
                            acme_pack_f16x2(qv.x, qv.y),
                            acme_pack_f16x2(qv.z, qv.w)
                        );
                    } else {
                        reinterpret_cast<uint2*>(&sKV[r][d])[0] = make_uint2(0u, 0u);
                    }
                }
            }
        } else if (q_is_f16 != 0u) {
            for (uint32_t idx = tid; idx < (32u << D_SHIFT); idx += 128u) {
                const uint32_t r = idx >> D_SHIFT;
                const uint32_t d = idx & D_MASK;
                const uint32_t gt = t_base + r;
                sKV[r][d] = (gt < batch && g_base < group_sz)
                    ? __ushort_as_half(__ldg(&q16[static_cast<size_t>(gt) * q_width + (qh_base + g_base) * HEAD_DIM + d]))
                    : zero_h;
            }
        } else {
            for (uint32_t idx = tid; idx < (32u << D_SHIFT); idx += 128u) {
                const uint32_t r = idx >> D_SHIFT;
                const uint32_t d = idx & D_MASK;
                const uint32_t gt = t_base + r;
                sKV[r][d] = (gt < batch && g_base < group_sz)
                    ? __float2half_rn(__ldg(&qf[static_cast<size_t>(gt) * q_width + (qh_base + g_base) * HEAD_DIM + d]))
                    : zero_h;
            }
        }
        __syncthreads();
        if (g_off == 0u && warp_active) {
#pragma unroll
            for (uint32_t td = 0u; td < N_D_TILES; ++td) {
                wmma::load_matrix_sync(fragQ[td], &sKV[t_half * 16u][td * 16u], 136u);
            }
        }
        __syncthreads();

        if (g_base + 1u < group_sz) {
            if (HEAD_DIM == 128u) {
                if (q_is_f16 != 0u) {
                    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
                        const uint32_t r = idx >> 5u;
                        const uint32_t w = idx & 31u;
                        const uint32_t d = w << 2u;
                        const uint32_t gt = t_base + r;
                        if (gt < batch) {
                            const size_t u2_off = ((static_cast<size_t>(gt) * q_width + (qh_base + g_base + 1u) * HEAD_DIM) >> 2u) + w;
                            reinterpret_cast<uint2*>(&sKV[r][d])[0] = __ldg(&q2[u2_off]);
                        } else {
                            reinterpret_cast<uint2*>(&sKV[r][d])[0] = make_uint2(0u, 0u);
                        }
                    }
                } else {
                    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
                        const uint32_t r = idx >> 5u;
                        const uint32_t w = idx & 31u;
                        const uint32_t d = w << 2u;
                        const uint32_t gt = t_base + r;
                        if (gt < batch) {
                            const float4 qv = __ldg(reinterpret_cast<const float4*>(
                                &qf[static_cast<size_t>(gt) * q_width + (qh_base + g_base + 1u) * HEAD_DIM + d]
                            ));
                            reinterpret_cast<uint2*>(&sKV[r][d])[0] = make_uint2(
                                acme_pack_f16x2(qv.x, qv.y),
                                acme_pack_f16x2(qv.z, qv.w)
                            );
                        } else {
                            reinterpret_cast<uint2*>(&sKV[r][d])[0] = make_uint2(0u, 0u);
                        }
                    }
                }
            } else if (q_is_f16 != 0u) {
                for (uint32_t idx = tid; idx < (32u << D_SHIFT); idx += 128u) {
                    const uint32_t r = idx >> D_SHIFT;
                    const uint32_t d = idx & D_MASK;
                    const uint32_t gt = t_base + r;
                    sKV[r][d] = (gt < batch)
                        ? __ushort_as_half(__ldg(&q16[static_cast<size_t>(gt) * q_width + (qh_base + g_base + 1u) * HEAD_DIM + d]))
                        : zero_h;
                }
            } else {
                for (uint32_t idx = tid; idx < (32u << D_SHIFT); idx += 128u) {
                    const uint32_t r = idx >> D_SHIFT;
                    const uint32_t d = idx & D_MASK;
                    const uint32_t gt = t_base + r;
                    sKV[r][d] = (gt < batch)
                        ? __float2half_rn(__ldg(&qf[static_cast<size_t>(gt) * q_width + (qh_base + g_base + 1u) * HEAD_DIM + d]))
                        : zero_h;
                }
            }
            __syncthreads();
            if (g_off == 1u && warp_active) {
#pragma unroll
                for (uint32_t td = 0u; td < N_D_TILES; ++td) {
                    wmma::load_matrix_sync(fragQ[td], &sKV[t_half * 16u][td * 16u], 136u);
                }
            }
            __syncthreads();
        }

        const uint32_t my_t = t_warp_base + r_local;
        const bool row_valid = head_valid && (my_t < batch);
        const uint32_t my_pos = start_pos + my_t;
        float m_row = -INFINITY;
        float l_row = 0.0f;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> accO[N_D_TILES];
        if (warp_active) {
#pragma unroll
            for (uint32_t td = 0u; td < N_D_TILES; ++td) {
                wmma::fill_fragment(accO[td], 0.0f);
            }
        }
        bool acc_zero = true;

        for (uint32_t k0 = 0u; k0 <= tile_max_pos; k0 += 32u) {
            const uint32_t tile_len = (tile_max_pos + 1u - k0 < 32u) ? (tile_max_pos + 1u - k0) : 32u;
            const uint32_t b0 = __ldg(&block_table[k0 >> 4u]);
            const uint32_t b1 = (k0 + 16u <= tile_max_pos) ? __ldg(&block_table[(k0 >> 4u) + 1u]) : b0;

            if (fast_q8_128) {
                const int* kc32 = reinterpret_cast<const int*>(k_pool);
                const uint32_t w = lx;
                const uint32_t d = lx << 2u;
                const uint32_t g_q = lx >> 3u;
                for (uint32_t r = sg; r < 32u; r += 4u) {
                    if (r < tile_len) {
                        const uint32_t phys = (((r < 16u) ? b0 : b1) << 4u) | (r & 15u);
                        const int v4 = __ldg(&kc32[(layer_kv_base + static_cast<size_t>(phys) * kv_width + d) >> 2u]);
                        const float ks = __ldg(&k_scales[layer_s_base + static_cast<size_t>(phys) * (n_kv_heads * 4u) + g_q]);
                        const float4 fv = unpack_i8x4_scaled(v4, ks);
                        reinterpret_cast<uint2*>(&sKV[r][d])[0] = make_uint2(
                            acme_pack_f16x2(fv.x, fv.y), acme_pack_f16x2(fv.z, fv.w)
                        );
                    } else {
                        reinterpret_cast<uint2*>(&sKV[r][d])[0] = make_uint2(0u, 0u);
                    }
                }
            } else if (fast_f16_128) {
                const uint2* k2 = reinterpret_cast<const uint2*>(k_pool);
                const uint32_t w = lx;
                const uint32_t d = lx << 2u;
                for (uint32_t r = sg; r < 32u; r += 4u) {
                    if (r < tile_len) {
                        const uint32_t phys = (((r < 16u) ? b0 : b1) << 4u) | (r & 15u);
                        reinterpret_cast<uint2*>(&sKV[r][d])[0] = __ldg(
                            &k2[(layer_kv_base + static_cast<size_t>(phys) * kv_width + d) >> 2u]
                        );
                    } else {
                        reinterpret_cast<uint2*>(&sKV[r][d])[0] = make_uint2(0u, 0u);
                    }
                }
            } else {
                for (uint32_t idx = tid; idx < (32u << D_SHIFT); idx += 128u) {
                    const uint32_t r = idx >> D_SHIFT;
                    const uint32_t d = idx & D_MASK;
                    if (r < tile_len) {
                        const uint32_t phys = (((r < 16u) ? b0 : b1) << 4u) | (r & 15u);
                        sKV[r][d] = __float2half_rn(load_kv_elem(
                            k_pool, k_scales, kv_type, layer, pool_tokens, n_kv_heads, HEAD_DIM, q8_group_size, phys, hkv, d
                        ));
                    } else {
                        sKV[r][d] = zero_h;
                    }
                }
            }
            __syncthreads();

            if (warp_active) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> accS0, accS1;
                wmma::fill_fragment(accS0, 0.0f);
                wmma::fill_fragment(accS1, 0.0f);
#pragma unroll
                for (uint32_t td = 0u; td < N_D_TILES; ++td) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> fragK0, fragK1;
                    wmma::load_matrix_sync(fragK0, &sKV[0][td * 16u], 136u);
                    wmma::mma_sync(accS0, fragQ[td], fragK0, accS0);
                    if (tile_len > 16u) {
                        wmma::load_matrix_sync(fragK1, &sKV[16][td * 16u], 136u);
                        wmma::mma_sync(accS1, fragQ[td], fragK1, accS1);
                    }
                }
                wmma::store_matrix_sync(&sWork[sg].sS[0][0], accS0, 36u, wmma::mem_row_major);
                wmma::store_matrix_sync(&sWork[sg].sS[0][16], accS1, 36u, wmma::mem_row_major);
                __syncwarp();
            }

            // Online softmax (2 lanes per query row, log2/exp2f domain, bank-free float4/uint2).
            float alpha = 0.0f;
            if (warp_active) {
                const uint32_t c_base = c_half * 16u;
                const float4* s_row4 = reinterpret_cast<const float4*>(&sWork[sg].sS[r_local][c_base]);
                const float4 r0 = s_row4[0];
                const float4 r1 = s_row4[1];
                const float4 r2 = s_row4[2];
                const float4 r3 = s_row4[3];
                // Finish all reads from sWork[sg].sS before aliasing writes to sWork[sg].sP.
                __syncwarp();

                float v[16] = {
                    r0.x, r0.y, r0.z, r0.w,
                    r1.x, r1.y, r1.z, r1.w,
                    r2.x, r2.y, r2.z, r2.w,
                    r3.x, r3.y, r3.z, r3.w
                };
                float m_loc = -INFINITY;
                const bool all_causal = __all_sync(
                    ACME_FULL_WARP_MASK,
                    row_valid && (tile_len == 32u) && (k0 + 31u <= my_pos)
                );
                if (all_causal) {
#pragma unroll
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        v[j] *= scale_log2;
                        m_loc = fmaxf(m_loc, v[j]);
                    }
                    const float m_tile = fmaxf(m_loc, __shfl_xor_sync(ACME_FULL_WARP_MASK, m_loc, 1));
                    const float m_new = fmaxf(m_row, m_tile);
                    alpha = (m_row > -1e30f) ? exp2f(m_row - m_new) : 0.0f;
                    float l_loc = 0.0f;
#pragma unroll
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        v[j] = exp2f(v[j] - m_new);
                        l_loc += v[j];
                    }
                    const float l_tile = l_loc + __shfl_xor_sync(ACME_FULL_WARP_MASK, l_loc, 1);
                    l_row = l_row * alpha + l_tile;
                    m_row = m_new;
                } else {
#pragma unroll
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const uint32_t c = c_base + j;
                        const bool valid_k = row_valid && (c < tile_len) && (k0 + c <= my_pos);
                        v[j] = valid_k ? (v[j] * scale_log2) : -INFINITY;
                        m_loc = fmaxf(m_loc, v[j]);
                    }
                    const float m_tile = fmaxf(m_loc, __shfl_xor_sync(ACME_FULL_WARP_MASK, m_loc, 1));
                    const float m_new = fmaxf(m_row, m_tile);
                    alpha = (isfinite(m_row) && isfinite(m_new)) ? exp2f(m_row - m_new) : 0.0f;
                    float l_loc = 0.0f;
#pragma unroll
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        v[j] = (isfinite(v[j]) && isfinite(m_new)) ? exp2f(v[j] - m_new) : 0.0f;
                        l_loc += v[j];
                    }
                    const float l_tile = l_loc + __shfl_xor_sync(ACME_FULL_WARP_MASK, l_loc, 1);
                    l_row = l_row * alpha + l_tile;
                    m_row = m_new;
                }
                uint2* p_row2 = reinterpret_cast<uint2*>(&sWork[sg].sP[r_local][c_base]);
                p_row2[0] = make_uint2(acme_pack_f16x2(v[0], v[1]), acme_pack_f16x2(v[2], v[3]));
                p_row2[1] = make_uint2(acme_pack_f16x2(v[4], v[5]), acme_pack_f16x2(v[6], v[7]));
                p_row2[2] = make_uint2(acme_pack_f16x2(v[8], v[9]), acme_pack_f16x2(v[10], v[11]));
                p_row2[3] = make_uint2(acme_pack_f16x2(v[12], v[13]), acme_pack_f16x2(v[14], v[15]));
                __syncwarp();
            }
            __syncthreads();

            // Cooperative load V[k0..k0+32] -> sKV[32][136]
            if (fast_q8_128) {
                const int* vc32 = reinterpret_cast<const int*>(v_pool);
                const uint32_t d = lx << 2u;
                const uint32_t g_q = lx >> 3u;
                for (uint32_t r = sg; r < 32u; r += 4u) {
                    if (r < tile_len) {
                        const uint32_t phys = (((r < 16u) ? b0 : b1) << 4u) | (r & 15u);
                        const int v4 = __ldg(&vc32[(layer_kv_base + static_cast<size_t>(phys) * kv_width + d) >> 2u]);
                        const float vs = __ldg(&v_scales[layer_s_base + static_cast<size_t>(phys) * (n_kv_heads * 4u) + g_q]);
                        const float4 fv = unpack_i8x4_scaled(v4, vs);
                        reinterpret_cast<uint2*>(&sKV[r][d])[0] = make_uint2(
                            acme_pack_f16x2(fv.x, fv.y), acme_pack_f16x2(fv.z, fv.w)
                        );
                    } else {
                        reinterpret_cast<uint2*>(&sKV[r][d])[0] = make_uint2(0u, 0u);
                    }
                }
            } else if (fast_f16_128) {
                const uint2* v2 = reinterpret_cast<const uint2*>(v_pool);
                const uint32_t d = lx << 2u;
                for (uint32_t r = sg; r < 32u; r += 4u) {
                    if (r < tile_len) {
                        const uint32_t phys = (((r < 16u) ? b0 : b1) << 4u) | (r & 15u);
                        reinterpret_cast<uint2*>(&sKV[r][d])[0] = __ldg(
                            &v2[(layer_kv_base + static_cast<size_t>(phys) * kv_width + d) >> 2u]
                        );
                    } else {
                        reinterpret_cast<uint2*>(&sKV[r][d])[0] = make_uint2(0u, 0u);
                    }
                }
            } else {
                for (uint32_t idx = tid; idx < (32u << D_SHIFT); idx += 128u) {
                    const uint32_t r = idx >> D_SHIFT;
                    const uint32_t d = idx & D_MASK;
                    if (r < tile_len) {
                        const uint32_t phys = (((r < 16u) ? b0 : b1) << 4u) | (r & 15u);
                        sKV[r][d] = __float2half_rn(load_kv_elem(
                            v_pool, v_scales, kv_type, layer, pool_tokens, n_kv_heads, HEAD_DIM, q8_group_size, phys, hkv, d
                        ));
                    } else {
                        sKV[r][d] = zero_h;
                    }
                }
            }
            __syncthreads();

            if (warp_active) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fragP0;
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fragP1;
                wmma::load_matrix_sync(fragP0, &sWork[sg].sP[0][0], 40u);
                wmma::load_matrix_sync(fragP1, &sWork[sg].sP[0][16], 40u);
                // Finish all reads from sWork[sg].sP before aliasing sTile in sWork[sg].sS.
                __syncwarp();
                const bool all_one = !acc_zero && __all_sync(ACME_FULL_WARP_MASK, alpha == 1.0f);
                const bool all_zero = acc_zero || __all_sync(ACME_FULL_WARP_MASK, alpha == 0.0f);
                if (!all_one) {
                    if (all_zero) {
                        if (!acc_zero) {
#pragma unroll
                            for (uint32_t td = 0u; td < N_D_TILES; ++td) {
                                wmma::fill_fragment(accO[td], 0.0f);
                            }
                        }
                    } else {
                        const uint32_t c_base = c_half * 16u;
#pragma unroll
                        for (uint32_t td = 0u; td < N_D_TILES; td += 2u) {
                            wmma::store_matrix_sync(&sWork[sg].sS[0][0], accO[td], 36u, wmma::mem_row_major);
                            wmma::store_matrix_sync(&sWork[sg].sS[0][16], accO[td + 1u], 36u, wmma::mem_row_major);
                            __syncwarp();
                            float4* st4 = reinterpret_cast<float4*>(&sWork[sg].sS[r_local][c_base]);
#pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                float4 a = st4[j];
                                a.x *= alpha; a.y *= alpha; a.z *= alpha; a.w *= alpha;
                                st4[j] = a;
                            }
                            __syncwarp();
                            wmma::load_matrix_sync(accO[td], &sWork[sg].sS[0][0], 36u, wmma::mem_row_major);
                            wmma::load_matrix_sync(accO[td + 1u], &sWork[sg].sS[0][16], 36u, wmma::mem_row_major);
                            __syncwarp();
                        }
                    }
                }
#pragma unroll
                for (uint32_t td = 0u; td < N_D_TILES; ++td) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fragV;
                    wmma::load_matrix_sync(fragV, &sKV[0][td * 16u], 136u);
                    wmma::mma_sync(accO[td], fragP0, fragV, accO[td]);
                    wmma::load_matrix_sync(fragV, &sKV[16][td * 16u], 136u);
                    wmma::mma_sync(accO[td], fragP1, fragV, accO[td]);
                }
                acc_zero = false;
            }
            __syncthreads();
        }

        if (warp_active) {
            float* sTile = &sWork[sg].sS[0][0];
            const uint32_t base_idx = r_local * 20u + c_half * 8u;
            const float inv_l = (row_valid && l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
            if (OUT_F16) {
                uint16_t* oh_row = reinterpret_cast<uint16_t*>(out) + static_cast<size_t>(my_t) * q_width + qh * HEAD_DIM + c_half * 8u;
#pragma unroll
                for (uint32_t td = 0u; td < N_D_TILES; ++td) {
                    wmma::store_matrix_sync(sTile, accO[td], 20u, wmma::mem_row_major);
                    __syncwarp();
                    if (row_valid) {
                        const float4* st4 = reinterpret_cast<const float4*>(&sTile[base_idx]);
                        const float4 a0 = st4[0];
                        const float4 a1 = st4[1];
                        uint2* dst2 = reinterpret_cast<uint2*>(oh_row + td * 16u);
                        dst2[0] = make_uint2(
                            acme_pack_f16x2(a0.x * inv_l, a0.y * inv_l),
                            acme_pack_f16x2(a0.z * inv_l, a0.w * inv_l)
                        );
                        dst2[1] = make_uint2(
                            acme_pack_f16x2(a1.x * inv_l, a1.y * inv_l),
                            acme_pack_f16x2(a1.z * inv_l, a1.w * inv_l)
                        );
                    }
                    __syncwarp();
                }
            } else {
                float* oh_row = reinterpret_cast<float*>(out) + static_cast<size_t>(my_t) * q_width + qh * HEAD_DIM + c_half * 8u;
#pragma unroll
                for (uint32_t td = 0u; td < N_D_TILES; ++td) {
                    wmma::store_matrix_sync(sTile, accO[td], 20u, wmma::mem_row_major);
                    __syncwarp();
                    if (row_valid) {
                        const float4* st4 = reinterpret_cast<const float4*>(&sTile[base_idx]);
                        const float4 a0 = st4[0];
                        const float4 a1 = st4[1];
                        float4* dst4 = reinterpret_cast<float4*>(oh_row + td * 16u);
                        dst4[0] = make_float4(a0.x * inv_l, a0.y * inv_l, a0.z * inv_l, a0.w * inv_l);
                        dst4[1] = make_float4(a1.x * inv_l, a1.y * inv_l, a1.z * inv_l, a1.w * inv_l);
                    }
                    __syncwarp();
                }
            }
        }
        __syncthreads();
    }
}

// PagedAttention FlashAttention-2 prefill (`KV_BLOCK_SIZE = 16`, Direct-F16 Q/O path for head_dim == 64 / 128).
extern "C" __global__ void acme_flash_attn_prefill_paged_f16(
    const void* q,
    const uint8_t* k_pool,
    const uint8_t* v_pool,
    const float* k_scales,
    const float* v_scales,
    const uint32_t* block_table,
    uint16_t* out,
    uint32_t layer,
    uint32_t pool_tokens,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t kv_type,
    uint32_t q8_group_size,
    uint32_t start_pos,
    uint32_t batch,
    float scale,
    uint32_t q_is_f16
) {
    __shared__ __align__(16) AcmeFa2PrefillSmem smem;
    if (blockDim.x == 32u && blockDim.y == 4u) {
        if (head_dim == 128u) {
            flash_attn_prefill_wmma_paged<true, 128u>(
                smem.wmma, q, k_pool, v_pool, k_scales, v_scales, block_table, out,
                layer, pool_tokens, n_heads, n_kv_heads, kv_type, q8_group_size, start_pos, batch, scale, q_is_f16
            );
            return;
        }
        if (head_dim == 64u) {
            flash_attn_prefill_wmma_paged<true, 64u>(
                smem.wmma, q, k_pool, v_pool, k_scales, v_scales, block_table, out,
                layer, pool_tokens, n_heads, n_kv_heads, kv_type, q8_group_size, start_pos, batch, scale, q_is_f16
            );
            return;
        }
    }
}

// PagedAttention FlashAttention-2 prefill (`KV_BLOCK_SIZE = 16`).
// Dispatches WMMA Tensor Core path for `head_dim == 64` / `128` and generic warp online-softmax fallback.
extern "C" __global__ void acme_flash_attn_prefill_paged(
    const float* q,
    const uint8_t* k_pool,
    const uint8_t* v_pool,
    const float* k_scales,
    const float* v_scales,
    const uint32_t* block_table,
    float* out,
    uint32_t layer,
    uint32_t pool_tokens,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t kv_type,
    uint32_t q8_group_size,
    uint32_t start_pos,
    uint32_t batch,
    float scale
) {
    __shared__ __align__(16) AcmeFa2PrefillSmem smem;
    if (blockDim.x == 32u && blockDim.y == 4u) {
        if (head_dim == 128u) {
            flash_attn_prefill_wmma_paged<false, 128u>(
                smem.wmma, q, k_pool, v_pool, k_scales, v_scales, block_table, out,
                layer, pool_tokens, n_heads, n_kv_heads, kv_type, q8_group_size, start_pos, batch, scale, 0u
            );
            return;
        }
        if (head_dim == 64u) {
            flash_attn_prefill_wmma_paged<false, 64u>(
                smem.wmma, q, k_pool, v_pool, k_scales, v_scales, block_table, out,
                layer, pool_tokens, n_heads, n_kv_heads, kv_type, q8_group_size, start_pos, batch, scale, 0u
            );
            return;
        }
    }

    const uint32_t hkv = blockIdx.x;
    const uint32_t t_base = blockIdx.y * blockDim.y;
    const uint32_t lx = threadIdx.x;
    const uint32_t sg = threadIdx.y;
    const uint32_t t = t_base + sg;
    if (hkv >= n_kv_heads || t >= batch || head_dim > 256u) {
        return;
    }
    const uint32_t group_sz = n_heads / n_kv_heads;
    const uint32_t qh_base = hkv * group_sz;
    const uint32_t q_width = n_heads * head_dim;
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
            const uint32_t phys = paged_phys_pos(block_table, p);
            float dot = 0.0f;
#pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t d = lx + k * 32u;
                if (d < head_dim) {
                    dot += q_reg[k] * load_kv_elem(
                        k_pool, k_scales, kv_type, layer, pool_tokens, n_kv_heads, head_dim, q8_group_size, phys, hkv, d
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
                        v_pool, v_scales, kv_type, layer, pool_tokens, n_kv_heads, head_dim, q8_group_size, phys, hkv, d
                    );
                }
            }
        }
        const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t d = lx + k * 32u;
            if (d < head_dim) {
                oh[d] = o_reg[k] * inv_l;
            }
        }
    }
}

// Batched multi-slot PagedAttention Split-K Flash-Decoding Pass 1 (`1` launch for all `B` slots).
// Reads K/V from shared `[n_layers, num_blocks, 16, kv_width]` pool via per-slot `block_table_ptr`.
// Grid: `(n_kv_heads, split_count, batch)`, Block: `(32, 4, 1)`.
extern "C" __global__ void acme_flash_attn_decode_splitk_part_paged_batched(
    const float* q,
    const uint8_t* k_pool,
    const uint8_t* v_pool,
    const float* k_scales,
    const float* v_scales,
    const AcmePagedSlotDesc* slot_descs,
    float* split_meta,
    float* split_out,
    uint32_t layer,
    uint32_t pool_tokens,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t kv_type,
    uint32_t split_count,
    uint32_t batch,
    float scale
) {
    const uint32_t slot_i = blockIdx.z;
    const uint32_t hkv = blockIdx.x;
    const uint32_t split_id = blockIdx.y;
    const uint32_t sc = (split_count > 0u) ? split_count : 1u;
    if (slot_i >= batch || hkv >= n_kv_heads || split_id >= sc || sc > ACME_FA_MAX_SPLITS) {
        return;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][256];

    const AcmePagedSlotDesc desc = slot_descs[slot_i];
    const uint32_t* bt = reinterpret_cast<const uint32_t*>(desc.block_table_ptr);
    const float* q_slot = q + static_cast<size_t>(slot_i) * n_heads * head_dim;
    float* meta_slot = split_meta + static_cast<size_t>(slot_i) * n_heads * ACME_FA_MAX_SPLITS * 2u;
    float* out_slot = split_out + static_cast<size_t>(slot_i) * n_heads * ACME_FA_MAX_SPLITS * head_dim;

    const uint32_t lx = threadIdx.x;
    const uint32_t sg = threadIdx.y;
    const uint32_t n_kv = desc.pos + 1u;
    const uint32_t group_sz = n_heads / n_kv_heads;
    const uint32_t qh_base = hkv * group_sz;
    const uint32_t kv_width = n_kv_heads * head_dim;

    const uint32_t min_per_split = 64u;
    uint32_t active_sc = (n_kv + min_per_split - 1u) / min_per_split;
    if (active_sc < 1u) active_sc = 1u;
    if (active_sc > sc) active_sc = sc;
    if (split_id >= active_sc) {
        if (lx == 0u && sg == 0u) {
            for (uint32_t g = 0u; g < group_sz; ++g) {
                const size_t mb = (static_cast<size_t>(qh_base + g) * ACME_FA_MAX_SPLITS + split_id) * 2u;
                meta_slot[mb + 0u] = -INFINITY;
                meta_slot[mb + 1u] = 0.0f;
            }
        }
        return;
    }

    const uint32_t chunk = (n_kv + active_sc - 1u) / active_sc;
    const uint32_t p_start = (split_id * chunk < n_kv) ? (split_id * chunk) : n_kv;
    const uint32_t p_end = (p_start + chunk < n_kv) ? (p_start + chunk) : n_kv;

    if (kv_type == ACME_KV_Q8 && head_dim == 128u && desc.q8_group_size == 32u && group_sz <= 8u) {
        const uint32_t g_idx = lx >> 3u;
        const uint32_t d0 = lx << 2u;
        const int* kc32 = reinterpret_cast<const int*>(k_pool);
        const int* vc32 = reinterpret_cast<const int*>(v_pool);
        const size_t layer_kv_w = (static_cast<size_t>(layer) * pool_tokens * kv_width + hkv * 128u) >> 2u;
        const size_t kv_stride_w = kv_width >> 2u;
        const size_t layer_s = (static_cast<size_t>(layer) * pool_tokens * n_kv_heads + hkv) * 4u;
        const size_t s_stride = n_kv_heads * 4u;

        // 2-head GQA-fused loop with 2x unrolled p/p+4 and intra-block block_table reuse.
        uint32_t g = 0u;
        for (; g + 1u < group_sz; g += 2u) {
            float dq0 = 0.0f, dq1 = 0.0f;
            const float4 qf0 = reinterpret_cast<const float4*>(q_slot + static_cast<size_t>(qh_base + g + 0u) * 128u)[lx];
            const float4 qf1 = reinterpret_cast<const float4*>(q_slot + static_cast<size_t>(qh_base + g + 1u) * 128u)[lx];
            const int qi0 = quant_q4_subwarp8(qf0, &dq0);
            const int qi1 = quant_q4_subwarp8(qf1, &dq1);
            const float dqs0 = dq0 * scale;
            const float dqs1 = dq1 * scale;
            float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float m0 = -INFINITY, l0 = 0.0f;
            float m1 = -INFINITY, l1 = 0.0f;

            uint32_t p = p_start + sg;
            for (; p + 4u < p_end; p += 8u) {
                const uint32_t b0 = __ldg(&bt[p >> 4u]);
                const uint32_t b1 = ((p & 15u) < 12u) ? b0 : __ldg(&bt[(p + 4u) >> 4u]);
                const uint32_t phys0 = (b0 << 4u) | (p & 15u);
                const uint32_t phys1 = (b1 << 4u) | ((p + 4u) & 15u);
                const size_t w0 = layer_kv_w + static_cast<size_t>(phys0) * kv_stride_w + lx;
                const size_t s0 = layer_s + static_cast<size_t>(phys0) * s_stride + g_idx;
                const size_t w1 = layer_kv_w + static_cast<size_t>(phys1) * kv_stride_w + lx;
                const size_t s1 = layer_s + static_cast<size_t>(phys1) * s_stride + g_idx;

                const int k4_0 = __ldg(&kc32[w0]);
                const float ks_0 = __ldg(&k_scales[s0]);
                const int v4_0 = __ldg(&vc32[w0]);
                const float vs_0 = __ldg(&v_scales[s0]);
                const int k4_1 = __ldg(&kc32[w1]);
                const float ks_1 = __ldg(&k_scales[s1]);
                const int v4_1 = __ldg(&vc32[w1]);
                const float vs_1 = __ldg(&v_scales[s1]);

                {
                    const float sc0 = acme_warp_sum((dqs0 * ks_0) * static_cast<float>(acme_dp4a(k4_0, qi0, 0)));
                    const float sc1 = acme_warp_sum((dqs1 * ks_0) * static_cast<float>(acme_dp4a(k4_0, qi1, 0)));
                    const float mn0 = fmaxf(m0, sc0);
                    const float al0 = isfinite(m0) ? expf(m0 - mn0) : 0.0f;
                    const float pr0 = expf(sc0 - mn0);
                    l0 = l0 * al0 + pr0; m0 = mn0;
                    const float mn1 = fmaxf(m1, sc1);
                    const float al1 = isfinite(m1) ? expf(m1 - mn1) : 0.0f;
                    const float pr1 = expf(sc1 - mn1);
                    l1 = l1 * al1 + pr1; m1 = mn1;
                    const float4 vv = unpack_i8x4_scaled(v4_0, vs_0);
                    o0[0] = o0[0] * al0 + pr0 * vv.x; o0[1] = o0[1] * al0 + pr0 * vv.y;
                    o0[2] = o0[2] * al0 + pr0 * vv.z; o0[3] = o0[3] * al0 + pr0 * vv.w;
                    o1[0] = o1[0] * al1 + pr1 * vv.x; o1[1] = o1[1] * al1 + pr1 * vv.y;
                    o1[2] = o1[2] * al1 + pr1 * vv.z; o1[3] = o1[3] * al1 + pr1 * vv.w;
                }
                {
                    const float sc0 = acme_warp_sum((dqs0 * ks_1) * static_cast<float>(acme_dp4a(k4_1, qi0, 0)));
                    const float sc1 = acme_warp_sum((dqs1 * ks_1) * static_cast<float>(acme_dp4a(k4_1, qi1, 0)));
                    const float mn0 = fmaxf(m0, sc0);
                    const float al0 = isfinite(m0) ? expf(m0 - mn0) : 0.0f;
                    const float pr0 = expf(sc0 - mn0);
                    l0 = l0 * al0 + pr0; m0 = mn0;
                    const float mn1 = fmaxf(m1, sc1);
                    const float al1 = isfinite(m1) ? expf(m1 - mn1) : 0.0f;
                    const float pr1 = expf(sc1 - mn1);
                    l1 = l1 * al1 + pr1; m1 = mn1;
                    const float4 vv = unpack_i8x4_scaled(v4_1, vs_1);
                    o0[0] = o0[0] * al0 + pr0 * vv.x; o0[1] = o0[1] * al0 + pr0 * vv.y;
                    o0[2] = o0[2] * al0 + pr0 * vv.z; o0[3] = o0[3] * al0 + pr0 * vv.w;
                    o1[0] = o1[0] * al1 + pr1 * vv.x; o1[1] = o1[1] * al1 + pr1 * vv.y;
                    o1[2] = o1[2] * al1 + pr1 * vv.z; o1[3] = o1[3] * al1 + pr1 * vv.w;
                }
            }
            if (p < p_end) {
                const uint32_t phys = paged_phys_pos(bt, p);
                const size_t w_off = layer_kv_w + static_cast<size_t>(phys) * kv_stride_w + lx;
                const size_t s_off = layer_s + static_cast<size_t>(phys) * s_stride + g_idx;
                const int k4 = __ldg(&kc32[w_off]);
                const float ks = __ldg(&k_scales[s_off]);
                const int v4 = __ldg(&vc32[w_off]);
                const float vs = __ldg(&v_scales[s_off]);
                const float sc0 = acme_warp_sum((dqs0 * ks) * static_cast<float>(acme_dp4a(k4, qi0, 0)));
                const float sc1 = acme_warp_sum((dqs1 * ks) * static_cast<float>(acme_dp4a(k4, qi1, 0)));
                const float mn0 = fmaxf(m0, sc0);
                const float al0 = isfinite(m0) ? expf(m0 - mn0) : 0.0f;
                const float pr0 = expf(sc0 - mn0);
                l0 = l0 * al0 + pr0; m0 = mn0;
                const float mn1 = fmaxf(m1, sc1);
                const float al1 = isfinite(m1) ? expf(m1 - mn1) : 0.0f;
                const float pr1 = expf(sc1 - mn1);
                l1 = l1 * al1 + pr1; m1 = mn1;
                const float4 vv = unpack_i8x4_scaled(v4, vs);
                o0[0] = o0[0] * al0 + pr0 * vv.x; o0[1] = o0[1] * al0 + pr0 * vv.y;
                o0[2] = o0[2] * al0 + pr0 * vv.z; o0[3] = o0[3] * al0 + pr0 * vv.w;
                o1[0] = o1[0] * al1 + pr1 * vv.x; o1[1] = o1[1] * al1 + pr1 * vv.y;
                o1[2] = o1[2] * al1 + pr1 * vv.z; o1[3] = o1[3] * al1 + pr1 * vv.w;
            }
            s_o[sg][d0 + 0u] = o0[0]; s_o[sg][d0 + 1u] = o0[1]; s_o[sg][d0 + 2u] = o0[2]; s_o[sg][d0 + 3u] = o0[3];
            splitk_merge_4warps(qh_base + g + 0u, split_id, sg, lx, 128u, m0, l0, s_m, s_l, s_o, meta_slot, out_slot);
            s_o[sg][d0 + 0u] = o1[0]; s_o[sg][d0 + 1u] = o1[1]; s_o[sg][d0 + 2u] = o1[2]; s_o[sg][d0 + 3u] = o1[3];
            splitk_merge_4warps(qh_base + g + 1u, split_id, sg, lx, 128u, m1, l1, s_m, s_l, s_o, meta_slot, out_slot);
        }
        if (g < group_sz) {
            float dq0 = 0.0f;
            const float4 qf0 = reinterpret_cast<const float4*>(q_slot + static_cast<size_t>(qh_base + g) * 128u)[lx];
            const int qi0 = quant_q4_subwarp8(qf0, &dq0);
            const float dqs0 = dq0 * scale;
            float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float m0 = -INFINITY, l0 = 0.0f;

            for (uint32_t p = p_start + sg; p < p_end; p += 4u) {
                const uint32_t phys = paged_phys_pos(bt, p);
                const size_t w_off = layer_kv_w + static_cast<size_t>(phys) * kv_stride_w + lx;
                const size_t s_off = layer_s + static_cast<size_t>(phys) * s_stride + g_idx;
                const int k4 = __ldg(&kc32[w_off]);
                const float ks = __ldg(&k_scales[s_off]);
                const int v4 = __ldg(&vc32[w_off]);
                const float vs = __ldg(&v_scales[s_off]);
                const float sc0 = acme_warp_sum((dqs0 * ks) * static_cast<float>(acme_dp4a(k4, qi0, 0)));
                const float mn0 = fmaxf(m0, sc0);
                const float al0 = isfinite(m0) ? expf(m0 - mn0) : 0.0f;
                const float pr0 = expf(sc0 - mn0);
                l0 = l0 * al0 + pr0;
                m0 = mn0;
                const float4 vv = unpack_i8x4_scaled(v4, vs);
                o0[0] = o0[0] * al0 + pr0 * vv.x;
                o0[1] = o0[1] * al0 + pr0 * vv.y;
                o0[2] = o0[2] * al0 + pr0 * vv.z;
                o0[3] = o0[3] * al0 + pr0 * vv.w;
            }
            s_o[sg][d0 + 0u] = o0[0];
            s_o[sg][d0 + 1u] = o0[1];
            s_o[sg][d0 + 2u] = o0[2];
            s_o[sg][d0 + 3u] = o0[3];
            splitk_merge_4warps(qh_base + g, split_id, sg, lx, 128u, m0, l0, s_m, s_l, s_o, meta_slot, out_slot);
        }
        return;
    }

    if (kv_type == ACME_KV_F16 && head_dim == 128u && group_sz <= 8u) {
        const uint2* k2 = reinterpret_cast<const uint2*>(k_pool);
        const uint2* v2 = reinterpret_cast<const uint2*>(v_pool);
        const size_t layer_kv_u2 = (static_cast<size_t>(layer) * pool_tokens * kv_width + hkv * 128u) >> 2u;
        const size_t kv_stride_u2 = kv_width >> 2u;
        const uint32_t d0 = lx << 2u;

        // 2-head GQA-fused loop with 2x unrolled p/p+4 and intra-block block_table reuse.
        uint32_t g = 0u;
        for (; g + 1u < group_sz; g += 2u) {
            const float4 qf0_r = reinterpret_cast<const float4*>(q_slot + static_cast<size_t>(qh_base + g + 0u) * 128u)[lx];
            const float4 qf1_r = reinterpret_cast<const float4*>(q_slot + static_cast<size_t>(qh_base + g + 1u) * 128u)[lx];
            const float4 qf0 = make_float4(qf0_r.x * scale, qf0_r.y * scale, qf0_r.z * scale, qf0_r.w * scale);
            const float4 qf1 = make_float4(qf1_r.x * scale, qf1_r.y * scale, qf1_r.z * scale, qf1_r.w * scale);
            float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float m0 = -INFINITY, l0 = 0.0f;
            float m1 = -INFINITY, l1 = 0.0f;

            uint32_t p = p_start + sg;
            for (; p + 4u < p_end; p += 8u) {
                const uint32_t b0 = __ldg(&bt[p >> 4u]);
                const uint32_t b1 = ((p & 15u) < 12u) ? b0 : __ldg(&bt[(p + 4u) >> 4u]);
                const uint32_t phys0 = (b0 << 4u) | (p & 15u);
                const uint32_t phys1 = (b1 << 4u) | ((p + 4u) & 15u);
                const size_t u0 = layer_kv_u2 + static_cast<size_t>(phys0) * kv_stride_u2 + lx;
                const size_t u1 = layer_kv_u2 + static_cast<size_t>(phys1) * kv_stride_u2 + lx;

                const uint2 kv_u2_0 = __ldg(&k2[u0]);
                const uint2 vv_u2_0 = __ldg(&v2[u0]);
                const uint2 kv_u2_1 = __ldg(&k2[u1]);
                const uint2 vv_u2_1 = __ldg(&v2[u1]);

                {
                    const float4 kv = unpack_f16x4(kv_u2_0);
                    const float d0_acc = qf0.x * kv.x + qf0.y * kv.y + qf0.z * kv.z + qf0.w * kv.w;
                    const float d1_acc = qf1.x * kv.x + qf1.y * kv.y + qf1.z * kv.z + qf1.w * kv.w;
                    const float sc0 = acme_warp_sum(d0_acc);
                    const float sc1 = acme_warp_sum(d1_acc);
                    const float mn0 = fmaxf(m0, sc0);
                    const float al0 = isfinite(m0) ? expf(m0 - mn0) : 0.0f;
                    const float pr0 = expf(sc0 - mn0);
                    l0 = l0 * al0 + pr0; m0 = mn0;
                    const float mn1 = fmaxf(m1, sc1);
                    const float al1 = isfinite(m1) ? expf(m1 - mn1) : 0.0f;
                    const float pr1 = expf(sc1 - mn1);
                    l1 = l1 * al1 + pr1; m1 = mn1;
                    const float4 vv = unpack_f16x4(vv_u2_0);
                    o0[0] = o0[0] * al0 + pr0 * vv.x; o0[1] = o0[1] * al0 + pr0 * vv.y;
                    o0[2] = o0[2] * al0 + pr0 * vv.z; o0[3] = o0[3] * al0 + pr0 * vv.w;
                    o1[0] = o1[0] * al1 + pr1 * vv.x; o1[1] = o1[1] * al1 + pr1 * vv.y;
                    o1[2] = o1[2] * al1 + pr1 * vv.z; o1[3] = o1[3] * al1 + pr1 * vv.w;
                }
                {
                    const float4 kv = unpack_f16x4(kv_u2_1);
                    const float d0_acc = qf0.x * kv.x + qf0.y * kv.y + qf0.z * kv.z + qf0.w * kv.w;
                    const float d1_acc = qf1.x * kv.x + qf1.y * kv.y + qf1.z * kv.z + qf1.w * kv.w;
                    const float sc0 = acme_warp_sum(d0_acc);
                    const float sc1 = acme_warp_sum(d1_acc);
                    const float mn0 = fmaxf(m0, sc0);
                    const float al0 = isfinite(m0) ? expf(m0 - mn0) : 0.0f;
                    const float pr0 = expf(sc0 - mn0);
                    l0 = l0 * al0 + pr0; m0 = mn0;
                    const float mn1 = fmaxf(m1, sc1);
                    const float al1 = isfinite(m1) ? expf(m1 - mn1) : 0.0f;
                    const float pr1 = expf(sc1 - mn1);
                    l1 = l1 * al1 + pr1; m1 = mn1;
                    const float4 vv = unpack_f16x4(vv_u2_1);
                    o0[0] = o0[0] * al0 + pr0 * vv.x; o0[1] = o0[1] * al0 + pr0 * vv.y;
                    o0[2] = o0[2] * al0 + pr0 * vv.z; o0[3] = o0[3] * al0 + pr0 * vv.w;
                    o1[0] = o1[0] * al1 + pr1 * vv.x; o1[1] = o1[1] * al1 + pr1 * vv.y;
                    o1[2] = o1[2] * al1 + pr1 * vv.z; o1[3] = o1[3] * al1 + pr1 * vv.w;
                }
            }
            if (p < p_end) {
                const uint32_t phys = paged_phys_pos(bt, p);
                const size_t u_off = layer_kv_u2 + static_cast<size_t>(phys) * kv_stride_u2 + lx;
                const float4 kv4 = unpack_f16x4(__ldg(&k2[u_off]));
                const float4 vv4 = unpack_f16x4(__ldg(&v2[u_off]));
                const float sc0 = acme_warp_sum(qf0.x * kv4.x + qf0.y * kv4.y + qf0.z * kv4.z + qf0.w * kv4.w);
                const float sc1 = acme_warp_sum(qf1.x * kv4.x + qf1.y * kv4.y + qf1.z * kv4.z + qf1.w * kv4.w);
                const float mn0 = fmaxf(m0, sc0);
                const float al0 = isfinite(m0) ? expf(m0 - mn0) : 0.0f;
                const float pr0 = expf(sc0 - mn0);
                l0 = l0 * al0 + pr0; m0 = mn0;
                const float mn1 = fmaxf(m1, sc1);
                const float al1 = isfinite(m1) ? expf(m1 - mn1) : 0.0f;
                const float pr1 = expf(sc1 - mn1);
                l1 = l1 * al1 + pr1; m1 = mn1;
                o0[0] = o0[0] * al0 + pr0 * vv4.x; o0[1] = o0[1] * al0 + pr0 * vv4.y;
                o0[2] = o0[2] * al0 + pr0 * vv4.z; o0[3] = o0[3] * al0 + pr0 * vv4.w;
                o1[0] = o1[0] * al1 + pr1 * vv4.x; o1[1] = o1[1] * al1 + pr1 * vv4.y;
                o1[2] = o1[2] * al1 + pr1 * vv4.z; o1[3] = o1[3] * al1 + pr1 * vv4.w;
            }
            s_o[sg][d0 + 0u] = o0[0]; s_o[sg][d0 + 1u] = o0[1]; s_o[sg][d0 + 2u] = o0[2]; s_o[sg][d0 + 3u] = o0[3];
            splitk_merge_4warps(qh_base + g + 0u, split_id, sg, lx, 128u, m0, l0, s_m, s_l, s_o, meta_slot, out_slot);
            s_o[sg][d0 + 0u] = o1[0]; s_o[sg][d0 + 1u] = o1[1]; s_o[sg][d0 + 2u] = o1[2]; s_o[sg][d0 + 3u] = o1[3];
            splitk_merge_4warps(qh_base + g + 1u, split_id, sg, lx, 128u, m1, l1, s_m, s_l, s_o, meta_slot, out_slot);
        }
        if (g < group_sz) {
            const float4 qf0 = reinterpret_cast<const float4*>(q_slot + static_cast<size_t>(qh_base + g) * 128u)[lx];
            float o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float m0 = -INFINITY, l0 = 0.0f;
            for (uint32_t p = p_start + sg; p < p_end; p += 4u) {
                const uint32_t phys = paged_phys_pos(bt, p);
                const size_t u_off = layer_kv_u2 + static_cast<size_t>(phys) * kv_stride_u2 + lx;
                const float4 kv4 = unpack_f16x4(__ldg(&k2[u_off]));
                const float4 vv4 = unpack_f16x4(__ldg(&v2[u_off]));
                const float dot = qf0.x * kv4.x + qf0.y * kv4.y + qf0.z * kv4.z + qf0.w * kv4.w;
                const float sc0 = acme_warp_sum(dot) * scale;
                const float mn0 = fmaxf(m0, sc0);
                const float al0 = isfinite(m0) ? expf(m0 - mn0) : 0.0f;
                const float pr0 = expf(sc0 - mn0);
                l0 = l0 * al0 + pr0;
                m0 = mn0;
                o0[0] = o0[0] * al0 + pr0 * vv4.x;
                o0[1] = o0[1] * al0 + pr0 * vv4.y;
                o0[2] = o0[2] * al0 + pr0 * vv4.z;
                o0[3] = o0[3] * al0 + pr0 * vv4.w;
            }
            s_o[sg][d0 + 0u] = o0[0];
            s_o[sg][d0 + 1u] = o0[1];
            s_o[sg][d0 + 2u] = o0[2];
            s_o[sg][d0 + 3u] = o0[3];
            splitk_merge_4warps(qh_base + g, split_id, sg, lx, 128u, m0, l0, s_m, s_l, s_o, meta_slot, out_slot);
        }
        return;
    }

    for (uint32_t g = 0u; g < group_sz; ++g) {
        const uint32_t qh = qh_base + g;
        const float* q_ptr = q_slot + static_cast<size_t>(qh) * head_dim;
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
            const uint32_t phys = paged_phys_pos(bt, p);
            float dot = 0.0f;
#pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t d = lx + k * 32u;
                if (d < head_dim) {
                    dot += q_reg[k] * load_kv_elem(
                        k_pool, k_scales, kv_type, layer, pool_tokens, n_kv_heads, head_dim, desc.q8_group_size, phys, hkv, d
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
                        v_pool, v_scales, kv_type, layer, pool_tokens, n_kv_heads, head_dim, desc.q8_group_size, phys, hkv, d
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
        splitk_merge_4warps(qh, split_id, sg, lx, head_dim, m_run, l_run, s_m, s_l, s_o, meta_slot, out_slot);
    }
}
