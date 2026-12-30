// Fused QK-norm (tuỳ chọn) + RoPE (HalfSplit / Interleaved) cho mọi Q/K head và token.
// - Hoạt động trên cả layout FusedQkv / FusedQkSplitV (K nằm trong q_buf) và Split (K nằm ở k_only_buf).
// - Khi K nằm trong q_buf, caller gắn `dummy_rw` vào k_only_buf để tránh alias hai binding read_write.

struct Params {
    n_tok: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rope_dim: u32,
    q_stride: u32,
    k_stride: u32,
    k_base: u32,
    flags: u32,
    start_pos: i32,
    eps: f32,
    rope_theta: f32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> q_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> k_only_buf: array<f32>;
@group(0) @binding(3) var<storage, read> q_norm_w: array<f32>;
@group(0) @binding(4) var<storage, read> k_norm_w: array<f32>;

var<workgroup> head_smem: array<f32, 256>;
var<workgroup> red_smem: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let r = wg_id.x;
    let heads_tot = p.n_heads + p.n_kv_heads;
    if (r >= heads_tot * p.n_tok || p.head_dim > 256u) {
        return;
    }
    let tid = lid.x;
    let tok = r / heads_tot;
    let h_all = r % heads_tot;
    let is_k = h_all >= p.n_heads;
    let h = select(h_all, h_all - p.n_heads, is_k);

    let layout_kind = p.flags & 1u;
    let k_in_q = (p.flags & 2u) != 0u;
    let has_q_norm = (p.flags & 4u) != 0u;
    let has_k_norm = (p.flags & 8u) != 0u;
    let do_norm = select(has_q_norm, has_k_norm, is_k);
    let use_k_buf = is_k && !k_in_q;

    let base_q = tok * p.q_stride + select(h * p.head_dim, p.k_base + h * p.head_dim, is_k);
    let base_k = tok * p.k_stride + h * p.head_dim;

    var ss: f32 = 0.0;
    var i = tid;
    loop {
        if (i >= p.head_dim) {
            break;
        }
        var v: f32;
        if (use_k_buf) {
            v = k_only_buf[base_k + i];
        } else {
            v = q_buf[base_q + i];
        }
        head_smem[i] = v;
        ss += v * v;
        i += 64u;
    }

    if (do_norm) {
        red_smem[tid] = ss;
        workgroupBarrier();
        for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
            if (tid < s) {
                red_smem[tid] += red_smem[tid + s];
            }
            workgroupBarrier();
        }
        let inv_rms = inverseSqrt(red_smem[0] / f32(p.head_dim) + p.eps);
        i = tid;
        loop {
            if (i >= p.head_dim) {
                break;
            }
            let nw = select(q_norm_w[i], k_norm_w[i], is_k);
            head_smem[i] = head_smem[i] * inv_rms * nw;
            i += 64u;
        }
    }
    workgroupBarrier();

    let half_rope = p.rope_dim >> 1u;
    let pos = p.start_pos + i32(tok);
    var pair_idx = tid;
    loop {
        if (pair_idx >= half_rope) {
            break;
        }
        let freq_exp = -2.0 * f32(pair_idx) / f32(p.rope_dim);
        let inv_freq = exp(freq_exp * log(p.rope_theta));
        let angle = f32(pos) * inv_freq;
        let c = cos(angle);
        let s = sin(angle);

        let i0 = select(pair_idx, pair_idx << 1u, layout_kind != 0u);
        let i1 = select(pair_idx + half_rope, i0 + 1u, layout_kind != 0u);
        let x0 = head_smem[i0];
        let x1 = head_smem[i1];
        let out0 = x0 * c - x1 * s;
        let out1 = x0 * s + x1 * c;
        if (use_k_buf) {
            k_only_buf[base_k + i0] = out0;
            k_only_buf[base_k + i1] = out1;
        } else {
            q_buf[base_q + i0] = out0;
            q_buf[base_q + i1] = out1;
        }
        pair_idx += 64u;
    }

    var tail_i = p.rope_dim + tid;
    loop {
        if (tail_i >= p.head_dim) {
            break;
        }
        let out_v = head_smem[tail_i];
        if (use_k_buf) {
            k_only_buf[base_k + tail_i] = out_v;
        } else {
            q_buf[base_q + tail_i] = out_v;
        }
        tail_i += 64u;
    }
}
