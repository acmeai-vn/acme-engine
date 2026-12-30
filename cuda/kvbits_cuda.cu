#include "common.cuh"

#define ACME_KVBITS_MAX_SPLITS 16u

// KVBits (MMKV v1) on CUDA: Split-K dp4a Absorbed Latent Attention + f16x2 E_kv / D_k_t / D_v_t.
// Ports Vulkan v0.8.2 shaders verbatim with device-side `meta_dev` support for CUDA Graphs.

__device__ __forceinline__ uint32_t acme_pick_u4(uint4 v, uint32_t idx) {
    return (idx == 0u) ? v.x : ((idx == 1u) ? v.y : ((idx == 2u) ? v.z : v.w));
}

__device__ __forceinline__ float acme_decode_v_u4(uint4 vw, float sc, uint32_t lane) {
    const uint32_t j = lane & 15u;
    const bool hi = lane >= 16u;
    const uint32_t w = acme_pick_u4(vw, j >> 2u);
    const uint32_t byte_val = (w >> ((j & 3u) * 8u)) & 0xFFu;
    const int q = static_cast<int>(hi ? (byte_val >> 4u) : (byte_val & 0x0Fu)) - 8;
    return static_cast<float>(q) * sc;
}

__device__ __forceinline__ int acme_clamp_i(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

// 1) Encode K/V vectors into group-32 symmetric int4 (+8 bias) + f16x2 scales.
// Reads `start_pos` from `meta_dev[1]` when `use_pos_dev != 0` (CUDA Graphs).
// Grid: `(batch, 2, s_words)`, Block: `(32, 8, 1)`.
extern "C" __global__ void acme_kvbits_encode(
    const float* k_buf,
    const float* v_buf,
    const uint32_t* e_f16,
    uint32_t* kv_k_q4,
    uint32_t* kv_v_q4,
    uint32_t* kv_k_s,
    uint32_t* kv_v_s,
    const uint32_t* meta_dev,
    uint32_t start_pos_imm,
    uint32_t use_pos_dev,
    uint32_t batch,
    uint32_t kv_width,
    uint32_t rank,
    uint32_t layer,
    uint32_t n_ctx
) {
    const uint32_t tok = blockIdx.x;
    const uint32_t is_v = blockIdx.y;
    const uint32_t wg_z = blockIdx.z;
    if (tok >= batch || rank > 256u) {
        return;
    }

    const uint32_t g0 = wg_z * 2u;
    const uint32_t r_base = wg_z * 64u;
    if (r_base >= rank) {
        return;
    }
    const uint32_t r_len = (rank - r_base < 64u) ? (rank - r_base) : 64u;

    __shared__ float u_smem[64];
    __shared__ float sc_smem[2];

    const uint32_t lx = threadIdx.x;
    const uint32_t ly = threadIdx.y;
    const uint32_t kw = kv_width;
    const uint32_t kw2 = kw >> 1u;
    const float* src = (is_v == 0u) ? (k_buf + static_cast<size_t>(tok) * kw)
                                    : (v_buf + static_cast<size_t>(tok) * kw);
    const uint32_t e_base_w = (is_v == 0u) ? 0u : (rank * kw2);

    // 1) u = E_f16 @ x (8 warps share up to 64 latent rows).
    for (uint32_t off = ly; off < r_len; off += 8u) {
        const uint32_t ri = r_base + off;
        const uint32_t row_w = e_base_w + ri * kw2;
        float acc = 0.0f;
        for (uint32_t c2 = lx; c2 < kw2; c2 += 32u) {
            const float2 ev = acme_unpack_f16x2(e_f16[row_w + c2]);
            const uint32_t c = c2 << 1u;
            acc += ev.x * src[c] + ev.y * src[c + 1u];
        }
        const float val = acme_warp_sum(acc);
        if (lx == 0u) {
            u_smem[off] = val;
        }
    }
    if (lx == 0u && ly < 2u) {
        sc_smem[ly] = 0.0f;
    }
    __syncthreads();

    // 2) Compute f16 scale for up to 2 groups of 32 and pack symmetric int4 (+8).
    const uint32_t start_pos = (use_pos_dev != 0u) ? meta_dev[1] : start_pos_imm;
    const uint32_t n_grp = rank >> 5u;
    const uint32_t pos = start_pos + tok;
    const uint32_t q4_words = rank >> 3u;
    const size_t q4_dst_base = (static_cast<size_t>(layer) * n_ctx + pos) * q4_words;
    const uint32_t s_words = (n_grp + 1u) >> 1u;
    const size_t s_dst_base = (static_cast<size_t>(layer) * n_ctx + pos) * s_words;

    if (ly < 2u && (g0 + ly) < n_grp) {
        const float v = u_smem[ly * 32u + lx];
        const float amax = acme_warp_max(fabsf(v));
        const uint16_t hbits = acme_f32_to_f16_bits(amax / 7.0f);
        const float sc = acme_f16_bits_to_f32(hbits);
        if (lx == 0u) {
            sc_smem[ly] = sc;
        }
    }
    __syncthreads();

    if (ly < 2u && (g0 + ly) < n_grp && lx < 4u) {
        const uint32_t g = g0 + ly;
        const float sc = sc_smem[ly];
        const float inv = (sc != 0.0f) ? (1.0f / sc) : 0.0f;
        const uint32_t j0 = lx * 4u;
        const uint32_t ubase = ly * 32u;
        uint32_t packed = 0u;
#pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            const uint32_t j = j0 + b;
            const uint32_t q0 = (sc != 0.0f)
                ? static_cast<uint32_t>(acme_clamp_i(acme_round_away(u_smem[ubase + j] * inv), -7, 7) + 8)
                : 8u;
            const uint32_t q1 = (sc != 0.0f)
                ? static_cast<uint32_t>(acme_clamp_i(acme_round_away(u_smem[ubase + j + 16u] * inv), -7, 7) + 8)
                : 8u;
            packed |= (q0 | (q1 << 4u)) << (b * 8u);
        }
        const size_t dst_idx = q4_dst_base + g * 4u + lx;
        if (is_v == 0u) {
            kv_k_q4[dst_idx] = packed;
        } else {
            kv_v_q4[dst_idx] = packed;
        }
    }

    if (ly == 0u && lx == 0u) {
        const uint32_t sp = acme_pack_f16x2(sc_smem[0], sc_smem[1]);
        if (is_v == 0u) {
            kv_k_s[s_dst_base + wg_z] = sp;
        } else {
            kv_v_s[s_dst_base + wg_z] = sp;
        }
    }
}

__device__ __forceinline__ void kvbits_write_merged_head(
    uint32_t qh,
    uint32_t split_id,
    uint32_t sg,
    uint32_t lx,
    uint32_t r,
    float m_val,
    float l_val,
    float s_m[8][4],
    float s_l[8][4],
    float s_o[4][256],
    float* split_meta,
    float* split_out
) {
    if (lx == 0u) {
        s_m[0][sg] = m_val;
        s_l[0][sg] = l_val;
    }
    __syncthreads();
    if (sg == 0u) {
        const float m0 = s_m[0][0], m1 = s_m[0][1], m2 = s_m[0][2], m3 = s_m[0][3];
        const float l0 = s_l[0][0], l1 = s_l[0][1], l2 = s_l[0][2], l3 = s_l[0][3];
        float mg = -3.402823466e+38f;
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
            const size_t mb = (static_cast<size_t>(qh) * ACME_KVBITS_MAX_SPLITS + split_id) * 2u;
            split_meta[mb + 0u] = mg;
            split_meta[mb + 1u] = lg;
        }
        const size_t obase = (static_cast<size_t>(qh) * ACME_KVBITS_MAX_SPLITS + split_id) * r;
        for (uint32_t ri = lx; ri < r; ri += 32u) {
            split_out[obase + ri] = s_o[0][ri] * w0 + s_o[1][ri] * w1
                                  + s_o[2][ri] * w2 + s_o[3][ri] * w3;
        }
    }
    __syncthreads();
}

// 2) Absorbed Latent Flash-Attention KVBits Decode Pass 1 (Split-K + GQA-grouped + dp4a).
// Total shared memory: 8192 + 2048 + 2048 + 256 + 128 + 128 + 4096 = 16896 bytes (16.5 KB).
// Grid: `(n_kv_heads, split_count, 1)`, Block: `(32, 4, 1)`.
extern "C" __global__ void acme_kvbits_attn_decode_part(
    const float* q_buf,
    const uint32_t* d_k_t,
    const uint4* kv_k_q4_v4,
    const uint4* kv_v_q4_v4,
    const uint32_t* kv_k_s,
    const uint32_t* kv_v_s,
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
    uint32_t rank,
    uint32_t split_count,
    float attn_scale
) {
    const uint32_t kvh = blockIdx.x;
    const uint32_t split_id = blockIdx.y;
    const uint32_t sc = (split_count > 0u) ? split_count : 1u;
    const uint32_t r = rank;
    const uint32_t hd = head_dim;
    const uint32_t group_sz = n_heads / ((n_kv_heads > 0u) ? n_kv_heads : 1u);
    if (kvh >= n_kv_heads || split_id >= sc || sc > ACME_KVBITS_MAX_SPLITS || r > 256u || group_sz > 8u) {
        return;
    }

    __shared__ float s_qlat[8][256];
    __shared__ uint32_t s_q_i8[8][64];
    __shared__ int s_q_bsum4[8][64];
    __shared__ float s_q_dq[8][8];
    __shared__ float s_m[8][4];
    __shared__ float s_l[8][4];
    __shared__ float s_o[4][256];

    const uint32_t lx = threadIdx.x;
    const uint32_t sg = threadIdx.y;
    const uint32_t hd2 = hd >> 1u;
    const uint32_t qh_base = kvh * group_sz;
    const size_t dk_base_w = static_cast<size_t>(kvh) * r * hd2;

    // 1) Coalesced d_k_t (f16x2) @ q -> s_qlat[g][0..r]
    for (uint32_t g = 0u; g < group_sz; ++g) {
        const size_t q_base = static_cast<size_t>(qh_base + g) * hd;
        for (uint32_t ri = sg; ri < r; ri += 4u) {
            const size_t row_w = dk_base_w + ri * hd2;
            float acc = 0.0f;
            for (uint32_t d2 = lx; d2 < hd2; d2 += 32u) {
                const float2 dv = acme_unpack_f16x2(d_k_t[row_w + d2]);
                const uint32_t d = d2 << 1u;
                acc += dv.x * q_buf[q_base + d] + dv.y * q_buf[q_base + d + 1u];
            }
            const float val = acme_warp_sum(acc);
            if (lx == 0u) {
                s_qlat[g][ri] = val * attn_scale;
            }
        }
    }
    __syncthreads();

    // 2) Quantize q_lat -> group-32 int8 matching kv_k_q4 nibble order.
    const uint32_t n_grp = r >> 5u;
    const uint32_t total_g_grp = group_sz * n_grp;
    for (uint32_t gg = sg; gg < total_g_grp; gg += 4u) {
        const uint32_t g = gg / n_grp;
        const uint32_t grp = gg % n_grp;
        const float v = s_qlat[g][grp * 32u + lx];
        const float amax = acme_warp_max(fabsf(v));
        const float d_q = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int qv = (amax > 0.0f) ? acme_clamp_i(acme_round_away(v * inv_d), -127, 127) : 0;
        s_qlat[g][grp * 32u + lx] = static_cast<float>(qv);
        if (lx == 0u) {
            s_q_dq[g][grp] = d_q;
        }
    }
    __syncthreads();

    const uint32_t n_words_q = n_grp * 8u;
    for (uint32_t gg = sg; gg < total_g_grp; gg += 4u) {
        const uint32_t g = gg / n_grp;
        const uint32_t grp = gg % n_grp;
        if (lx < 8u) {
            const uint32_t hi = lx >> 2u;
            const uint32_t w = lx & 3u;
            const uint32_t base_i = grp * 32u + hi * 16u + w * 4u;
            const int q0 = static_cast<int>(s_qlat[g][base_i + 0u]);
            const int q1 = static_cast<int>(s_qlat[g][base_i + 1u]);
            const int q2 = static_cast<int>(s_qlat[g][base_i + 2u]);
            const int q3 = static_cast<int>(s_qlat[g][base_i + 3u]);
            const uint32_t k_idx = grp * 8u + lx;
            s_q_i8[g][k_idx] = static_cast<uint32_t>(acme_pack_i8x4(q0, q1, q2, q3));
            s_q_bsum4[g][k_idx] = q0 + q1 + q2 + q3;
        }
    }
    __syncthreads();

    const uint32_t pos = (use_pos_dev != 0u) ? meta_dev[1] : pos_imm;
    const uint32_t n_kv = pos + 1u;
    const uint32_t chunk = (n_kv + sc - 1u) / sc;
    const uint32_t k_start = (split_id * chunk < n_kv) ? (split_id * chunk) : n_kv;
    const uint32_t k_end = (k_start + chunk < n_kv) ? (k_start + chunk) : n_kv;
    const uint32_t s_words = (n_grp + 1u) >> 1u;
    const size_t layer_v4_base = static_cast<size_t>(layer) * n_ctx * n_grp;
    const size_t layer_s_base = static_cast<size_t>(layer) * n_ctx * s_words;
    const uint32_t n_steps = n_grp;

    if (group_sz == 2u) {
        float o0[8];
        float o1[8];
#pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) { o0[s] = 0.0f; o1[s] = 0.0f; }
        float m0 = -3.402823466e+38f;
        float m1 = -3.402823466e+38f;
        float l0 = 0.0f;
        float l1 = 0.0f;

        for (uint32_t t = k_start + sg; t < k_end; t += 4u) {
            const size_t tok_v4 = layer_v4_base + static_cast<size_t>(t) * n_grp;
            const size_t s_off = layer_s_base + static_cast<size_t>(t) * s_words;
            float d0 = 0.0f;
            float d1 = 0.0f;
            for (uint32_t k_idx = lx; k_idx < n_words_q; k_idx += 32u) {
                const uint32_t grp = k_idx >> 3u;
                const uint32_t hi = (k_idx >> 2u) & 1u;
                const uint32_t w = k_idx & 3u;
                const uint32_t kw = acme_pick_u4(kv_k_q4_v4[tok_v4 + grp], w);
                const int knib = static_cast<int>((kw >> (hi * 4u)) & 0x0F0F0F0Fu);
                const float2 sk = acme_unpack_f16x2(kv_k_s[s_off + (grp >> 1u)]);
                const float sc_k = ((grp & 1u) == 0u) ? sk.x : sk.y;
                d0 += (s_q_dq[0][grp] * sc_k) * static_cast<float>(
                    acme_dp4a(knib, static_cast<int>(s_q_i8[0][k_idx]), 0) - 8 * s_q_bsum4[0][k_idx]
                );
                d1 += (s_q_dq[1][grp] * sc_k) * static_cast<float>(
                    acme_dp4a(knib, static_cast<int>(s_q_i8[1][k_idx]), 0) - 8 * s_q_bsum4[1][k_idx]
                );
            }
            const float sc0 = acme_warp_sum(d0);
            const float sc1 = acme_warp_sum(d1);

            const float mn0 = fmaxf(m0, sc0);
            const float al0 = (l0 == 0.0f) ? 0.0f : expf(m0 - mn0);
            const float pr0 = expf(sc0 - mn0);
            m0 = mn0; l0 = l0 * al0 + pr0;

            const float mn1 = fmaxf(m1, sc1);
            const float al1 = (l1 == 0.0f) ? 0.0f : expf(m1 - mn1);
            const float pr1 = expf(sc1 - mn1);
            m1 = mn1; l1 = l1 * al1 + pr1;

            for (uint32_t s = 0u; s < n_steps; ++s) {
                const uint4 vw = kv_v_q4_v4[tok_v4 + s];
                const float2 sv = acme_unpack_f16x2(kv_v_s[s_off + (s >> 1u)]);
                const float sc_v = ((s & 1u) == 0u) ? sv.x : sv.y;
                const float vv = acme_decode_v_u4(vw, sc_v, lx);
                o0[s] = o0[s] * al0 + pr0 * vv;
                o1[s] = o1[s] * al1 + pr1 * vv;
            }
        }
        for (uint32_t s = 0u; s < n_steps; ++s) { s_o[sg][s * 32u + lx] = o0[s]; }
        kvbits_write_merged_head(qh_base + 0u, split_id, sg, lx, r, m0, l0, s_m, s_l, s_o, split_meta, split_out);
        for (uint32_t s = 0u; s < n_steps; ++s) { s_o[sg][s * 32u + lx] = o1[s]; }
        kvbits_write_merged_head(qh_base + 1u, split_id, sg, lx, r, m1, l1, s_m, s_l, s_o, split_meta, split_out);
        return;
    }

    if (group_sz == 1u) {
        float o0[8];
#pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) { o0[s] = 0.0f; }
        float m0 = -3.402823466e+38f;
        float l0 = 0.0f;

        for (uint32_t t = k_start + sg; t < k_end; t += 4u) {
            const size_t tok_v4 = layer_v4_base + static_cast<size_t>(t) * n_grp;
            const size_t s_off = layer_s_base + static_cast<size_t>(t) * s_words;
            float d0 = 0.0f;
            for (uint32_t k_idx = lx; k_idx < n_words_q; k_idx += 32u) {
                const uint32_t grp = k_idx >> 3u;
                const uint32_t hi = (k_idx >> 2u) & 1u;
                const uint32_t w = k_idx & 3u;
                const uint32_t kw = acme_pick_u4(kv_k_q4_v4[tok_v4 + grp], w);
                const int knib = static_cast<int>((kw >> (hi * 4u)) & 0x0F0F0F0Fu);
                const float2 sk = acme_unpack_f16x2(kv_k_s[s_off + (grp >> 1u)]);
                const float sc_k = ((grp & 1u) == 0u) ? sk.x : sk.y;
                d0 += (s_q_dq[0][grp] * sc_k) * static_cast<float>(
                    acme_dp4a(knib, static_cast<int>(s_q_i8[0][k_idx]), 0) - 8 * s_q_bsum4[0][k_idx]
                );
            }
            const float sc0 = acme_warp_sum(d0);
            const float mn0 = fmaxf(m0, sc0);
            const float al0 = (l0 == 0.0f) ? 0.0f : expf(m0 - mn0);
            const float pr0 = expf(sc0 - mn0);
            m0 = mn0; l0 = l0 * al0 + pr0;

            for (uint32_t s = 0u; s < n_steps; ++s) {
                const uint4 vw = kv_v_q4_v4[tok_v4 + s];
                const float2 sv = acme_unpack_f16x2(kv_v_s[s_off + (s >> 1u)]);
                const float sc_v = ((s & 1u) == 0u) ? sv.x : sv.y;
                const float vv = acme_decode_v_u4(vw, sc_v, lx);
                o0[s] = o0[s] * al0 + pr0 * vv;
            }
        }
        for (uint32_t s = 0u; s < n_steps; ++s) { s_o[sg][s * 32u + lx] = o0[s]; }
        kvbits_write_merged_head(qh_base, split_id, sg, lx, r, m0, l0, s_m, s_l, s_o, split_meta, split_out);
        return;
    }

    // General GQA path (group_sz <= 8).
    for (uint32_t g_base = 0u; g_base < group_sz; ++g_base) {
        float o0[8];
#pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) { o0[s] = 0.0f; }
        float m0 = -3.402823466e+38f;
        float l0 = 0.0f;

        for (uint32_t t = k_start + sg; t < k_end; t += 4u) {
            const size_t tok_v4 = layer_v4_base + static_cast<size_t>(t) * n_grp;
            const size_t s_off = layer_s_base + static_cast<size_t>(t) * s_words;
            float d0 = 0.0f;
            for (uint32_t k_idx = lx; k_idx < n_words_q; k_idx += 32u) {
                const uint32_t grp = k_idx >> 3u;
                const uint32_t hi = (k_idx >> 2u) & 1u;
                const uint32_t w = k_idx & 3u;
                const uint32_t kw = acme_pick_u4(kv_k_q4_v4[tok_v4 + grp], w);
                const int knib = static_cast<int>((kw >> (hi * 4u)) & 0x0F0F0F0Fu);
                const float2 sk = acme_unpack_f16x2(kv_k_s[s_off + (grp >> 1u)]);
                const float sc_k = ((grp & 1u) == 0u) ? sk.x : sk.y;
                d0 += (s_q_dq[g_base][grp] * sc_k) * static_cast<float>(
                    acme_dp4a(knib, static_cast<int>(s_q_i8[g_base][k_idx]), 0) - 8 * s_q_bsum4[g_base][k_idx]
                );
            }
            const float sc0 = acme_warp_sum(d0);
            const float mn0 = fmaxf(m0, sc0);
            const float al0 = (l0 == 0.0f) ? 0.0f : expf(m0 - mn0);
            const float pr0 = expf(sc0 - mn0);
            m0 = mn0; l0 = l0 * al0 + pr0;

            for (uint32_t s = 0u; s < n_steps; ++s) {
                const uint4 vw = kv_v_q4_v4[tok_v4 + s];
                const float2 sv = acme_unpack_f16x2(kv_v_s[s_off + (s >> 1u)]);
                const float sc_v = ((s & 1u) == 0u) ? sv.x : sv.y;
                const float vv = acme_decode_v_u4(vw, sc_v, lx);
                o0[s] = o0[s] * al0 + pr0 * vv;
            }
        }
        for (uint32_t s = 0u; s < n_steps; ++s) { s_o[sg][s * 32u + lx] = o0[s]; }
        kvbits_write_merged_head(qh_base + g_base, split_id, sg, lx, r, m0, l0, s_m, s_l, s_o, split_meta, split_out);
    }
}

// 3) Absorbed Latent Flash-Attention KVBits Decode Pass 2:
// Merge Split-K -> coalesced d_v_t (f16x2) -> write f32 OR directly emit Q8_1 blocks.
// Grid: `(n_heads, 1, 1)`, Block: `(32, 1, 1)`.
extern "C" __global__ void acme_kvbits_attn_decode_reduce(
    uint32_t* q8_out,
    const uint32_t* d_v_t,
    const float* split_meta,
    const float* split_out,
    float* out_f32,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t rank,
    uint32_t split_count,
    uint32_t write_q8
) {
    const uint32_t qh = blockIdx.x;
    const uint32_t sc = (split_count > 0u) ? split_count : 1u;
    const uint32_t r = rank;
    const uint32_t hd = head_dim;
    if (qh >= n_heads || sc > ACME_KVBITS_MAX_SPLITS || r > 256u || hd > 256u) {
        return;
    }

    __shared__ float s_olat[256];
    __shared__ float s_out[256];
    __shared__ int s_q[32];

    const uint32_t tid = threadIdx.x;
    float m_s[ACME_KVBITS_MAX_SPLITS];
    float l_s[ACME_KVBITS_MAX_SPLITS];
    float m_global = -3.402823466e+38f;
    for (uint32_t s = 0u; s < sc; ++s) {
        const size_t mb = (static_cast<size_t>(qh) * ACME_KVBITS_MAX_SPLITS + s) * 2u;
        const float ms = split_meta[mb + 0u];
        const float ls = split_meta[mb + 1u];
        m_s[s] = ms;
        l_s[s] = ls;
        if (ls > 0.0f) {
            m_global = fmaxf(m_global, ms);
        }
    }

    float w_s[ACME_KVBITS_MAX_SPLITS];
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

    for (uint32_t ri = tid; ri < r; ri += 32u) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < sc; ++s) {
            if (w_s[s] > 0.0f) {
                acc += w_s[s] * split_out[(static_cast<size_t>(qh) * ACME_KVBITS_MAX_SPLITS + s) * r + ri];
            }
        }
        s_olat[ri] = acc * inv_l;
    }
    __syncwarp();

    const uint32_t gqa_group = n_heads / ((n_kv_heads > 0u) ? n_kv_heads : 1u);
    const uint32_t kvh = qh / gqa_group;
    const uint32_t hd2 = hd >> 1u;
    const size_t dv_base_w = static_cast<size_t>(kvh) * r * hd2;
    const bool emit_q8 = (write_q8 != 0u) && ((hd & 31u) == 0u);

    for (uint32_t d2 = tid; d2 < hd2; d2 += 32u) {
        float a0 = 0.0f;
        float a1 = 0.0f;
        for (uint32_t ri = 0u; ri < r; ++ri) {
            const float ov = s_olat[ri];
            const float2 dv = acme_unpack_f16x2(d_v_t[dv_base_w + ri * hd2 + d2]);
            a0 += dv.x * ov;
            a1 += dv.y * ov;
        }
        const uint32_t d = d2 << 1u;
        if (emit_q8) {
            s_out[d] = a0;
            s_out[d + 1u] = a1;
        } else {
            out_f32[static_cast<size_t>(qh) * hd + d] = a0;
            out_f32[static_cast<size_t>(qh) * hd + d + 1u] = a1;
        }
    }

    if (!emit_q8) {
        return;
    }
    __syncwarp();

    for (uint32_t d_base = 0u; d_base < hd; d_base += 32u) {
        const float val = s_out[d_base + tid];
        const float amax = acme_warp_max(fabsf(val));
        const float d_x = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int qv = acme_clamp_i(acme_round_away(val * inv_d), -127, 127);
        s_q[tid] = qv;
        const int bsum_lo = acme_warp_sum_i32((tid < 16u) ? qv : 0);
        const int bsum_hi = acme_warp_sum_i32((tid >= 16u) ? qv : 0);
        __syncwarp();

        const size_t blk_off = ((static_cast<size_t>(qh) * hd + d_base) >> 5u) * ACME_Q8_1_WORDS;
        if (tid < 8u) {
            q8_out[blk_off + 2u + tid] = static_cast<uint32_t>(acme_pack_i8x4(
                s_q[tid * 4u + 0u],
                s_q[tid * 4u + 1u],
                s_q[tid * 4u + 2u],
                s_q[tid * 4u + 3u]
            ));
        }
        if (tid == 0u) {
            q8_out[blk_off + 0u] = __float_as_uint(d_x);
            q8_out[blk_off + 1u] = (static_cast<uint32_t>(bsum_lo) & 0xFFFFu)
                                 | ((static_cast<uint32_t>(bsum_hi) & 0xFFFFu) << 16u);
        }
        __syncwarp();
    }
}

// 4) Absorbed Latent Flash-Attention KVBits Prefill (causal GQA + dp4a).
// Uses `__syncwarp()` ONLY so warps with `tok >= batch` can safely return early.
// Total shared memory: 4096 + 2048 + 2048 + 256 + 4096 = 12544 bytes (~12.25 KB).
// Grid: `(div_ceil(batch, 4), n_kv_heads, 1)`, Block: `(32, 4, 1)`.
extern "C" __global__ void acme_kvbits_attn_prefill(
    const float* q_buf,
    const uint32_t* d_k_t,
    const uint32_t* d_v_t,
    const uint4* kv_k_q4_v4,
    const uint4* kv_v_q4_v4,
    const uint32_t* kv_k_s,
    const uint32_t* kv_v_s,
    float* out_f32,
    uint32_t layer,
    uint32_t start_pos,
    uint32_t batch,
    uint32_t n_ctx,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    uint32_t rank,
    float attn_scale
) {
    const uint32_t sg = threadIdx.y;
    const uint32_t lx = threadIdx.x;
    const uint32_t tok = blockIdx.x * 4u + sg;
    const uint32_t kvh = blockIdx.y;
    const uint32_t r = rank;
    const uint32_t hd = head_dim;
    const uint32_t group_sz = n_heads / ((n_kv_heads > 0u) ? n_kv_heads : 1u);
    if (tok >= batch || kvh >= n_kv_heads || r > 256u) {
        return;
    }

    __shared__ float s_qlat[4][256];
    __shared__ uint32_t s_q_i8[4][2][64];
    __shared__ int s_q_bsum4[4][2][64];
    __shared__ float s_q_dq[4][2][8];
    __shared__ float s_out[4][256];

    const uint32_t qw = n_heads * hd;
    const uint32_t hd2 = hd >> 1u;
    const size_t dk_base_w = static_cast<size_t>(kvh) * r * hd2;
    const uint32_t qh_base = kvh * group_sz;
    const uint32_t n_kv = start_pos + tok + 1u;

    const uint32_t n_grp = r >> 5u;
    const uint32_t n_words_q = n_grp * 8u;
    const uint32_t s_words = (n_grp + 1u) >> 1u;
    const size_t layer_v4_base = static_cast<size_t>(layer) * n_ctx * n_grp;
    const size_t layer_s_base = static_cast<size_t>(layer) * n_ctx * s_words;
    const uint32_t n_steps = n_grp;

    for (uint32_t g_base = 0u; g_base < group_sz; g_base += 2u) {
        const uint32_t g_cnt = (group_sz - g_base < 2u) ? (group_sz - g_base) : 2u;

        // 1) Project q_lat & quantize to group-32 int8 for g_cnt heads (1 or 2).
        for (uint32_t gi = 0u; gi < g_cnt; ++gi) {
            const size_t q_base = static_cast<size_t>(tok) * qw + static_cast<size_t>(qh_base + g_base + gi) * hd;
            for (uint32_t ri = 0u; ri < r; ++ri) {
                const size_t row_w = dk_base_w + ri * hd2;
                float acc = 0.0f;
                for (uint32_t d2 = lx; d2 < hd2; d2 += 32u) {
                    const float2 dv = acme_unpack_f16x2(d_k_t[row_w + d2]);
                    const uint32_t d = d2 << 1u;
                    acc += dv.x * q_buf[q_base + d] + dv.y * q_buf[q_base + d + 1u];
                }
                const float val = acme_warp_sum(acc);
                if (lx == 0u) {
                    s_qlat[sg][ri] = val * attn_scale;
                }
            }
            __syncwarp();
            for (uint32_t grp = 0u; grp < n_grp; ++grp) {
                const float v = s_qlat[sg][grp * 32u + lx];
                const float amax = acme_warp_max(fabsf(v));
                const float d_q = amax / 127.0f;
                const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const int qv = (amax > 0.0f) ? acme_clamp_i(acme_round_away(v * inv_d), -127, 127) : 0;
                s_out[sg][grp * 32u + lx] = static_cast<float>(qv);
                if (lx == 0u) {
                    s_q_dq[sg][gi][grp] = d_q;
                }
                __syncwarp();
                if (lx < 8u) {
                    const uint32_t hi = lx >> 2u;
                    const uint32_t w = lx & 3u;
                    const uint32_t bi = grp * 32u + hi * 16u + w * 4u;
                    const int q0 = static_cast<int>(s_out[sg][bi + 0u]);
                    const int q1 = static_cast<int>(s_out[sg][bi + 1u]);
                    const int q2 = static_cast<int>(s_out[sg][bi + 2u]);
                    const int q3 = static_cast<int>(s_out[sg][bi + 3u]);
                    const uint32_t k_idx = grp * 8u + lx;
                    s_q_i8[sg][gi][k_idx] = static_cast<uint32_t>(acme_pack_i8x4(q0, q1, q2, q3));
                    s_q_bsum4[sg][gi][k_idx] = q0 + q1 + q2 + q3;
                }
                __syncwarp();
            }
        }

        // 2) Single KV scan for the head pair (g_cnt == 1 or 2).
        float o0[8];
        float o1[8];
#pragma unroll
        for (uint32_t s = 0u; s < 8u; ++s) { o0[s] = 0.0f; o1[s] = 0.0f; }
        float m0 = -3.402823466e+38f;
        float m1 = -3.402823466e+38f;
        float l0 = 0.0f;
        float l1 = 0.0f;

        for (uint32_t t = 0u; t < n_kv; ++t) {
            const size_t tok_v4 = layer_v4_base + static_cast<size_t>(t) * n_grp;
            const size_t s_off = layer_s_base + static_cast<size_t>(t) * s_words;
            float d0 = 0.0f;
            float d1 = 0.0f;
            for (uint32_t k_idx = lx; k_idx < n_words_q; k_idx += 32u) {
                const uint32_t grp = k_idx >> 3u;
                const uint32_t hi = (k_idx >> 2u) & 1u;
                const uint32_t w = k_idx & 3u;
                const uint32_t kw = acme_pick_u4(kv_k_q4_v4[tok_v4 + grp], w);
                const int knib = static_cast<int>((kw >> (hi * 4u)) & 0x0F0F0F0Fu);
                const float2 sk = acme_unpack_f16x2(kv_k_s[s_off + (grp >> 1u)]);
                const float sc_k = ((grp & 1u) == 0u) ? sk.x : sk.y;
                d0 += (s_q_dq[sg][0][grp] * sc_k) * static_cast<float>(
                    acme_dp4a(knib, static_cast<int>(s_q_i8[sg][0][k_idx]), 0) - 8 * s_q_bsum4[sg][0][k_idx]
                );
                if (g_cnt > 1u) {
                    d1 += (s_q_dq[sg][1][grp] * sc_k) * static_cast<float>(
                        acme_dp4a(knib, static_cast<int>(s_q_i8[sg][1][k_idx]), 0) - 8 * s_q_bsum4[sg][1][k_idx]
                    );
                }
            }
            const float sc0 = acme_warp_sum(d0);
            const float mn0 = fmaxf(m0, sc0);
            const float al0 = (l0 == 0.0f) ? 0.0f : expf(m0 - mn0);
            const float pr0 = expf(sc0 - mn0);
            m0 = mn0; l0 = l0 * al0 + pr0;

            float al1 = 0.0f;
            float pr1 = 0.0f;
            if (g_cnt > 1u) {
                const float sc1 = acme_warp_sum(d1);
                const float mn1 = fmaxf(m1, sc1);
                al1 = (l1 == 0.0f) ? 0.0f : expf(m1 - mn1);
                pr1 = expf(sc1 - mn1);
                m1 = mn1; l1 = l1 * al1 + pr1;
            }

            for (uint32_t s = 0u; s < n_steps; ++s) {
                const uint4 vw = kv_v_q4_v4[tok_v4 + s];
                const float2 sv = acme_unpack_f16x2(kv_v_s[s_off + (s >> 1u)]);
                const float sc_v = ((s & 1u) == 0u) ? sv.x : sv.y;
                const float vv = acme_decode_v_u4(vw, sc_v, lx);
                o0[s] = o0[s] * al0 + pr0 * vv;
                if (g_cnt > 1u) {
                    o1[s] = o1[s] * al1 + pr1 * vv;
                }
            }
        }

        // 3) Coalesced d_v_t (f16x2) projection -> out_f32.
        const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        for (uint32_t s = 0u; s < n_steps; ++s) {
            s_qlat[sg][s * 32u + lx] = o0[s] * inv0;
        }
        __syncwarp();
        const size_t out_base0 = static_cast<size_t>(tok) * qw + static_cast<size_t>(qh_base + g_base) * hd;
        for (uint32_t d2 = lx; d2 < hd2; d2 += 32u) {
            float a0 = 0.0f;
            float a1 = 0.0f;
            for (uint32_t ri = 0u; ri < r; ++ri) {
                const float ov = s_qlat[sg][ri];
                const float2 dv = acme_unpack_f16x2(d_v_t[dk_base_w + ri * hd2 + d2]);
                a0 += dv.x * ov;
                a1 += dv.y * ov;
            }
            const uint32_t d = d2 << 1u;
            out_f32[out_base0 + d] = a0;
            out_f32[out_base0 + d + 1u] = a1;
        }
        __syncwarp();

        if (g_cnt > 1u) {
            const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
            for (uint32_t s = 0u; s < n_steps; ++s) {
                s_qlat[sg][s * 32u + lx] = o1[s] * inv1;
            }
            __syncwarp();
            const size_t out_base1 = static_cast<size_t>(tok) * qw + static_cast<size_t>(qh_base + g_base + 1u) * hd;
            for (uint32_t d2 = lx; d2 < hd2; d2 += 32u) {
                float a0 = 0.0f;
                float a1 = 0.0f;
                for (uint32_t ri = 0u; ri < r; ++ri) {
                    const float ov = s_qlat[sg][ri];
                    const float2 dv = acme_unpack_f16x2(d_v_t[dk_base_w + ri * hd2 + d2]);
                    a0 += dv.x * ov;
                    a1 += dv.y * ov;
                }
                const uint32_t d = d2 << 1u;
                out_f32[out_base1 + d] = a0;
                out_f32[out_base1 + d + 1u] = a1;
            }
            __syncwarp();
        }
    }
}
