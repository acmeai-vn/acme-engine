// RoPE tại chỗ cho batch hoặc đơn token: hỗ trợ HalfSplit (0) và Interleaved (1).

struct Params {
    n_tok: u32,
    n_heads: u32,
    head_dim: u32,
    rope_dim: u32,
    stride_elems: u32,
    start_pos: i32,
    rope_layout: u32,
    rope_theta: f32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half = p.rope_dim >> 1u;
    let total = p.n_tok * p.n_heads * half;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }

    let pair_idx = idx % half;
    let rem = idx / half;
    let head = rem % p.n_heads;
    let tok = rem / p.n_heads;

    let pos = p.start_pos + i32(tok);
    let freq_exp = -2.0 * f32(pair_idx) / f32(p.rope_dim);
    let inv_freq = exp(freq_exp * log(p.rope_theta));
    let angle = f32(pos) * inv_freq;
    let c = cos(angle);
    let s = sin(angle);

    let layout_kind = p.rope_layout & 1u;
    let base_off = p.rope_layout >> 1u;
    let base = base_off + tok * p.stride_elems + head * p.head_dim;
    var i0: u32;
    var i1: u32;
    if (layout_kind == 0u) {
        i0 = base + pair_idx;
        i1 = base + pair_idx + half;
    } else {
        i0 = base + (pair_idx << 1u);
        i1 = i0 + 1u;
    }

    let x0 = data[i0];
    let x1 = data[i1];
    data[i0] = x0 * c - x1 * s;
    data[i1] = x0 * s + x1 * c;
}
