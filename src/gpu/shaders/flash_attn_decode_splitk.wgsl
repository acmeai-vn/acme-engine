// Split-K Flash-Attention Decode trên GPU:
// - pass_part (@workgroup_size(256)): lưới (n_heads, split_count, 1), giữ o_v4 chưa chuẩn hoá + (m_s, l_s).
//   Dùng subgroupShuffleXor(4, 2, 1) để gộp dot-product trong thanh ghi (tiết kiệm dot_smem & 1 workgroupBarrier/tile).
// - pass_reduce (@workgroup_size(64)): lưới (n_heads, 1, 1), gộp online softmax qua các split thành out_buf.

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
@group(0) @binding(6) var<storage, read_write> split_meta: array<f32>;
@group(0) @binding(7) var<storage, read_write> split_out: array<f32>;
@group(0) @binding(8) var<storage, read_write> out_buf: array<f32>;

var<workgroup> q_v4: array<vec4<f32>, 64>;
var<workgroup> o_v4: array<vec4<f32>, 64>;
var<workgroup> v_part: array<vec4<f32>, 256>;
var<workgroup> scores: array<f32, 32>;
var<workgroup> probs: array<f32, 32>;
var<workgroup> shared_meta: array<f32, 3>;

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

@compute @workgroup_size(256, 1, 1)
fn pass_part(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let head = wg_id.x;
    let split_id = wg_id.y;
    let split_count = p.pad1;
    if (head >= p.n_heads || split_id >= split_count || (p.head_dim & 3u) != 0u || p.head_dim > 256u) {
        return;
    }

    let tid = lid.x;
    let hd4 = p.head_dim >> 2u;
    let q_off = head * p.head_dim;
    if (tid < hd4) {
        let qd = q_off + (tid << 2u);
        q_v4[tid] = vec4<f32>(q_buf[qd], q_buf[qd + 1u], q_buf[qd + 2u], q_buf[qd + 3u]);
        o_v4[tid] = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    workgroupBarrier();

    let n_kv = p.start_pos + 1u;
    let chunk_raw = (n_kv + split_count - 1u) / split_count;
    let chunk = (chunk_raw + 31u) & ~31u;
    let k_start = min(split_id * chunk, n_kv);
    let k_end = min(k_start + chunk, n_kv);

    let group_sz = p.n_heads / p.n_kv_heads;
    let kv_head = head / group_sz;
    let kv_width = p.n_kv_heads * p.head_dim;
    let gs = q8_group_size(p.head_dim);
    let n_grp = p.head_dim / gs;
    let layer_ctx = p.layer * p.n_ctx;

    var m_cur: f32 = -1e30;
    var l_cur: f32 = 0.0;

    let stripe = tid >> 3u;
    let lane = tid & 7u;
    let t_grp = tid >> 5u;
    let d_lane = tid & 31u;

    for (var k0: u32 = k_start; k0 < k_end; k0 += 32u) {
        let tile_len = min(32u, k_end - k0);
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

        // Gộp 8 lane mỗi stripe ngay trên thanh ghi qua subgroupShuffleXor.
        var s_dot = partial;
        s_dot += subgroupShuffleXor(s_dot, 4u);
        s_dot += subgroupShuffleXor(s_dot, 2u);
        s_dot += subgroupShuffleXor(s_dot, 1u);
        if (lane == 0u) {
            scores[stripe] = select(-1e30, s_dot * p.scale, stripe < tile_len);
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

    let meta_base = (head * 8u + split_id) * 2u;
    if (tid == 0u) {
        split_meta[meta_base] = m_cur;
        split_meta[meta_base + 1u] = l_cur;
    }
    if (tid < hd4) {
        let ov = o_v4[tid];
        let od = (head * 8u + split_id) * p.head_dim + (tid << 2u);
        split_out[od] = ov.x;
        split_out[od + 1u] = ov.y;
        split_out[od + 2u] = ov.z;
        split_out[od + 3u] = ov.w;
    }
}

@compute @workgroup_size(64, 1, 1)
fn pass_reduce(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let head = wg_id.x;
    let split_count = p.pad1;
    if (head >= p.n_heads) {
        return;
    }
    let tid = lid.x;

    var m_s = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    var l_s = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    var m_global: f32 = -1e30;
    for (var s: u32 = 0u; s < split_count; s += 1u) {
        let mb = (head * 8u + s) * 2u;
        let ms = split_meta[mb];
        let ls = split_meta[mb + 1u];
        m_s[s] = ms;
        l_s[s] = ls;
        if (ls > 0.0) {
            m_global = max(m_global, ms);
        }
    }

    var w_s = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    var l_global: f32 = 0.0;
    for (var s: u32 = 0u; s < split_count; s += 1u) {
        if (l_s[s] > 0.0) {
            let w = exp(m_s[s] - m_global);
            w_s[s] = w;
            l_global += l_s[s] * w;
        }
    }
    let inv_l = select(0.0, 1.0 / l_global, l_global > 0.0);

    var d = tid;
    loop {
        if (d >= p.head_dim) { break; }
        var sum_d: f32 = 0.0;
        for (var s: u32 = 0u; s < split_count; s += 1u) {
            if (w_s[s] > 0.0) {
                sum_d += w_s[s] * split_out[(head * 8u + s) * p.head_dim + d];
            }
        }
        out_buf[head * p.head_dim + d] = sum_d * inv_l;
        d += 64u;
    }
}
