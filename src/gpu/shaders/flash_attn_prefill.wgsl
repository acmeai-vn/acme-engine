// Flash-Attention Prefill trên GPU (@workgroup_size(256): 32 KV stripes × 8 vec4-lanes cho K,
// 8 nhóm token × 32 vec4-dims cho V, nhánh fallback scalar khi head_dim % 4 != 0).

struct Params {
    layer: u32,
    start_pos: u32,
    n_tok: u32,
    n_ctx: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_type: u32,
    scale: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q_buf: array<f32>;
@group(0) @binding(2) var<storage, read> kv_k: array<u32>;
@group(0) @binding(3) var<storage, read> kv_v: array<u32>;
@group(0) @binding(4) var<storage, read> kv_ks: array<f32>;
@group(0) @binding(5) var<storage, read> kv_vs: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_buf: array<f32>;

var<workgroup> q_v4: array<vec4<f32>, 64>;
var<workgroup> o_v4: array<vec4<f32>, 64>;
var<workgroup> dot_smem: array<f32, 288>;
var<workgroup> v_part: array<vec4<f32>, 256>;
var<workgroup> shared_meta: array<f32, 3>;

var<workgroup> q_smem: array<f32, 256>;
var<workgroup> o_acc: array<f32, 256>;
var<workgroup> scores: array<f32, 64>;
var<workgroup> probs: array<f32, 64>;
var<workgroup> red_buf: array<f32, 64>;

fn i8_at(w: u32, b: u32) -> f32 {
    return f32(bitcast<i32>(w << ((3u - b) * 8u)) >> 24u);
}

fn q8_group_size(hd: u32) -> u32 {
    if (hd >= 32u && (hd & 31u) == 0u) {
        return 32u;
    }
    if (hd >= 16u && (hd & 15u) == 0u) {
        return 16u;
    }
    return max(hd, 1u);
}

fn load_k_vec4(kv_elem_base: u32, s_idx: u32, d: u32, gs: u32, n_grp: u32) -> vec4<f32> {
    if (p.kv_type == 0u) {
        return vec4<f32>(
            bitcast<f32>(kv_k[kv_elem_base + d]),
            bitcast<f32>(kv_k[kv_elem_base + d + 1u]),
            bitcast<f32>(kv_k[kv_elem_base + d + 2u]),
            bitcast<f32>(kv_k[kv_elem_base + d + 3u]),
        );
    } else if (p.kv_type == 1u) {
        let wb = (kv_elem_base + d) >> 1u;
        let p0 = unpack2x16float(kv_k[wb]);
        let p1 = unpack2x16float(kv_k[wb + 1u]);
        return vec4<f32>(p0.x, p0.y, p1.x, p1.y);
    } else {
        let sc = kv_ks[s_idx * n_grp + (d / gs)];
        return vec4<f32>(unpack4xI8(kv_k[(kv_elem_base + d) >> 2u])) * sc;
    }
}

fn load_v_vec4(kv_elem_base: u32, s_idx: u32, d: u32, gs: u32, n_grp: u32) -> vec4<f32> {
    if (p.kv_type == 0u) {
        return vec4<f32>(
            bitcast<f32>(kv_v[kv_elem_base + d]),
            bitcast<f32>(kv_v[kv_elem_base + d + 1u]),
            bitcast<f32>(kv_v[kv_elem_base + d + 2u]),
            bitcast<f32>(kv_v[kv_elem_base + d + 3u]),
        );
    } else if (p.kv_type == 1u) {
        let wb = (kv_elem_base + d) >> 1u;
        let p0 = unpack2x16float(kv_v[wb]);
        let p1 = unpack2x16float(kv_v[wb + 1u]);
        return vec4<f32>(p0.x, p0.y, p1.x, p1.y);
    } else {
        let sc = kv_vs[s_idx * n_grp + (d / gs)];
        return vec4<f32>(unpack4xI8(kv_v[(kv_elem_base + d) >> 2u])) * sc;
    }
}

fn load_kv_k_dot_scalar(kv_elem_base: u32, s_idx: u32, gs: u32, n_grp: u32) -> f32 {
    var dot: f32 = 0.0;
    if (p.kv_type == 0u) {
        for (var d: u32 = 0u; d < p.head_dim; d += 1u) {
            dot += q_smem[d] * bitcast<f32>(kv_k[kv_elem_base + d]);
        }
    } else if (p.kv_type == 1u) {
        let w_base = kv_elem_base >> 1u;
        let half_hd = p.head_dim >> 1u;
        for (var w: u32 = 0u; w < half_hd; w += 1u) {
            let pk = unpack2x16float(kv_k[w_base + w]);
            let d = w << 1u;
            dot += q_smem[d] * pk.x + q_smem[d + 1u] * pk.y;
        }
    } else {
        let s_base = s_idx * n_grp;
        for (var d: u32 = 0u; d < p.head_dim; d += 1u) {
            let sc = kv_ks[s_base + (d / gs)];
            let elem = kv_elem_base + d;
            dot += q_smem[d] * sc * i8_at(kv_k[elem >> 2u], elem & 3u);
        }
    }
    return dot;
}

fn load_v_elem_scalar(kv_elem_base: u32, s_idx: u32, d: u32, gs: u32, n_grp: u32) -> f32 {
    if (p.kv_type == 0u) {
        return bitcast<f32>(kv_v[kv_elem_base + d]);
    } else if (p.kv_type == 1u) {
        let pk = unpack2x16float(kv_v[(kv_elem_base + d) >> 1u]);
        return select(pk.x, pk.y, (d & 1u) == 1u);
    } else {
        let sc = kv_vs[s_idx * n_grp + (d / gs)];
        let elem = kv_elem_base + d;
        return sc * i8_at(kv_v[elem >> 2u], elem & 3u);
    }
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let pair = wg_id.x;
    if (pair >= p.n_tok * p.n_heads) {
        return;
    }
    let tid = lid.x;
    let q_tok = pair / p.n_heads;
    let head = pair % p.n_heads;
    let group_sz = p.n_heads / p.n_kv_heads;
    let kv_head = head / group_sz;
    let q_width = p.n_heads * p.head_dim;
    let q_stride = select(q_width, p.pad0, p.pad0 > 0u);
    let kv_width = p.n_kv_heads * p.head_dim;
    let n_kv = p.start_pos + q_tok + 1u;
    let gs = q8_group_size(p.head_dim);
    let n_grp = p.head_dim / gs;

    let q_off = q_tok * q_stride + head * p.head_dim;
    let out_off = q_tok * q_width + head * p.head_dim;
    let layer_ctx = p.layer * p.n_ctx;

    if ((p.head_dim & 3u) == 0u) {
        let hd4 = p.head_dim >> 2u;
        if (tid < hd4) {
            let qd = q_off + (tid << 2u);
            q_v4[tid] = vec4<f32>(q_buf[qd], q_buf[qd + 1u], q_buf[qd + 2u], q_buf[qd + 3u]);
            o_v4[tid] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
        workgroupBarrier();

        var m_cur: f32 = -1e30;
        var l_cur: f32 = 0.0;

        let stripe = tid >> 3u;
        let lane = tid & 7u;
        let t_grp = tid >> 5u;
        let d_lane = tid & 31u;

        for (var k0: u32 = 0u; k0 < n_kv; k0 += 32u) {
            let tile_len = min(32u, n_kv - k0);
            var partial: f32 = 0.0;
            if (stripe < tile_len) {
                let k_pos = k0 + stripe;
                let row_idx = layer_ctx + k_pos;
                let k_elem = row_idx * kv_width + kv_head * p.head_dim;
                let s_idx = row_idx * p.n_kv_heads + kv_head;
                var c = lane;
                loop {
                    if (c >= hd4) { break; }
                    partial += dot(q_v4[c], load_k_vec4(k_elem, s_idx, c << 2u, gs, n_grp));
                    c += 8u;
                }
            }
            dot_smem[stripe * 9u + lane] = partial;
            workgroupBarrier();

            if (tid < 32u) {
                let sb = tid * 9u;
                let s_sum = dot_smem[sb] + dot_smem[sb + 1u] + dot_smem[sb + 2u] + dot_smem[sb + 3u]
                          + dot_smem[sb + 4u] + dot_smem[sb + 5u] + dot_smem[sb + 6u] + dot_smem[sb + 7u];
                scores[tid] = select(-1e30, s_sum * p.scale, tid < tile_len);
            }
            workgroupBarrier();

            if (tid == 0u) {
                var tmax: f32 = -1e30;
                for (var t: u32 = 0u; t < tile_len; t += 1u) {
                    tmax = max(tmax, scores[t]);
                }
                let m_new = max(m_cur, tmax);
                let alpha = select(exp(m_cur - m_new), 0.0, l_cur == 0.0);
                shared_meta[0] = m_new;
                shared_meta[1] = alpha;
            }
            workgroupBarrier();

            let m_new = shared_meta[0];
            let alpha = shared_meta[1];
            if (tid < 32u) {
                probs[tid] = select(0.0, exp(scores[tid] - m_new), tid < tile_len);
            }
            workgroupBarrier();

            if (tid == 0u) {
                var psum: f32 = 0.0;
                for (var t: u32 = 0u; t < tile_len; t += 1u) {
                    psum += probs[t];
                }
                shared_meta[2] = psum;
            }

            let t_begin = t_grp << 2u;
            let t_end = min(t_begin + 4u, tile_len);
            for (var c_base: u32 = 0u; c_base < hd4; c_base += 32u) {
                let c = c_base + d_lane;
                var v_acc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
                if (c < hd4) {
                    let d = c << 2u;
                    for (var t: u32 = t_begin; t < t_end; t += 1u) {
                        let row_idx = layer_ctx + k0 + t;
                        let v_elem = row_idx * kv_width + kv_head * p.head_dim;
                        let s_idx = row_idx * p.n_kv_heads + kv_head;
                        v_acc += probs[t] * load_v_vec4(v_elem, s_idx, d, gs, n_grp);
                    }
                }
                v_part[(t_grp << 5u) + d_lane] = v_acc;
                workgroupBarrier();

                if (t_grp == 0u && c < hd4) {
                    let total_v = v_part[d_lane] + v_part[32u + d_lane]
                                + v_part[64u + d_lane] + v_part[96u + d_lane]
                                + v_part[128u + d_lane] + v_part[160u + d_lane]
                                + v_part[192u + d_lane] + v_part[224u + d_lane];
                    o_v4[c] = o_v4[c] * alpha + total_v;
                }
                workgroupBarrier();
            }

            l_cur = l_cur * alpha + shared_meta[2];
            m_cur = m_new;
        }

        let inv_l = select(0.0, 1.0 / l_cur, l_cur > 0.0);
        if (tid < hd4) {
            let out_v = o_v4[tid] * inv_l;
            let od = out_off + (tid << 2u);
            out_buf[od] = out_v.x;
            out_buf[od + 1u] = out_v.y;
            out_buf[od + 2u] = out_v.z;
            out_buf[od + 3u] = out_v.w;
        }
        return;
    }

    var d_i = tid;
    loop {
        if (d_i >= p.head_dim) { break; }
        q_smem[d_i] = q_buf[q_off + d_i];
        o_acc[d_i] = 0.0;
        d_i += 256u;
    }
    workgroupBarrier();

    var m_cur: f32 = -1e30;
    var l_cur: f32 = 0.0;

    for (var k0: u32 = 0u; k0 < n_kv; k0 += 64u) {
        let tile_len = min(64u, n_kv - k0);
        if (tid < 64u) {
            if (tid < tile_len) {
                let row_idx = layer_ctx + k0 + tid;
                let k_elem = row_idx * kv_width + kv_head * p.head_dim;
                let s_idx = row_idx * p.n_kv_heads + kv_head;
                scores[tid] = load_kv_k_dot_scalar(k_elem, s_idx, gs, n_grp) * p.scale;
            } else {
                scores[tid] = -1e30;
            }
            red_buf[tid] = scores[tid];
        }
        workgroupBarrier();

        for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
            if (tid < s) {
                red_buf[tid] = max(red_buf[tid], red_buf[tid + s]);
            }
            workgroupBarrier();
        }
        let m_new = max(m_cur, red_buf[0]);
        let alpha = select(exp(m_cur - m_new), 0.0, l_cur == 0.0);
        if (tid < 64u) {
            let p_val = select(exp(scores[tid] - m_new), 0.0, tid >= tile_len);
            probs[tid] = p_val;
            red_buf[tid] = p_val;
        }
        workgroupBarrier();

        for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
            if (tid < s) {
                red_buf[tid] += red_buf[tid + s];
            }
            workgroupBarrier();
        }
        let l_new = l_cur * alpha + red_buf[0];

        var d_o = tid;
        loop {
            if (d_o >= p.head_dim) { break; }
            var acc = o_acc[d_o] * alpha;
            for (var t: u32 = 0u; t < tile_len; t += 1u) {
                let row_idx = layer_ctx + k0 + t;
                let v_elem = row_idx * kv_width + kv_head * p.head_dim;
                let s_idx = row_idx * p.n_kv_heads + kv_head;
                acc += probs[t] * load_v_elem_scalar(v_elem, s_idx, d_o, gs, n_grp);
            }
            o_acc[d_o] = acc;
            d_o += 256u;
        }
        m_cur = m_new;
        l_cur = l_new;
        workgroupBarrier();
    }

    let inv_l = select(0.0, 1.0 / l_cur, l_cur > 0.0);
    d_i = tid;
    loop {
        if (d_i >= p.head_dim) { break; }
        out_buf[out_off + d_i] = o_acc[d_i] * inv_l;
        d_i += 256u;
    }
}
