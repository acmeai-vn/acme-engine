// Dịch cửa sổ KV cho KvMode::Shift trên GPU và xoay lại RoPE delta âm cho phần Key đã dịch.
// Chạy 2 pha để tránh race condition đọc/ghi chồng lấn:
//   phase = 0: copy [src_start .. src_start + moved) vào buffer tạm (tmp_*)
//   phase = 1: xoay RoPE góc delta (-stride) cho K trên tmp_k, ghi kết quả K + V về [sink .. sink + moved)

struct Params {
    layer: u32,
    n_ctx: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rope_dim: u32,
    sink_tokens: u32,
    stride: u32,
    moved: u32,
    kv_type: u32,
    rope_layout: u32,
    phase: u32,
    rope_theta: f32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> kv_k: array<u32>;
@group(0) @binding(2) var<storage, read_write> kv_v: array<u32>;
@group(0) @binding(3) var<storage, read_write> kv_ks: array<f32>;
@group(0) @binding(4) var<storage, read_write> kv_vs: array<f32>;
@group(0) @binding(5) var<storage, read_write> tmp_k: array<u32>;
@group(0) @binding(6) var<storage, read_write> tmp_v: array<u32>;
@group(0) @binding(7) var<storage, read_write> tmp_ks: array<f32>;
@group(0) @binding(8) var<storage, read_write> tmp_vs: array<f32>;

var<workgroup> k_smem: array<f32, 256>;
var<workgroup> inv_arr: array<f32, 16>;

fn q8_group_size(hd: u32) -> u32 {
    if (hd >= 32u && (hd & 31u) == 0u) {
        return 32u;
    }
    if (hd >= 16u && (hd & 15u) == 0u) {
        return 16u;
    }
    return max(hd, 1u);
}

fn i8_at(w: u32, b: u32) -> f32 {
    return f32(bitcast<i32>(w << ((3u - b) * 8u)) >> 24u);
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let pair = wg_id.x;
    if (pair >= p.moved * p.n_kv_heads) {
        return;
    }
    let tid = lid.x;
    let tok = pair / p.n_kv_heads;
    let h = pair % p.n_kv_heads;
    let kvw = p.n_kv_heads * p.head_dim;

    let src_pos = p.sink_tokens + p.stride + tok;
    let dst_pos = p.sink_tokens + tok;

    let src_elem = (p.layer * p.n_ctx + src_pos) * kvw + h * p.head_dim;
    let dst_elem = (p.layer * p.n_ctx + dst_pos) * kvw + h * p.head_dim;
    let tmp_elem = pair * p.head_dim;

    let words_per_head = select(
        select(p.head_dim >> 2u, p.head_dim >> 1u, p.kv_type == 1u),
        p.head_dim,
        p.kv_type == 0u,
    );
    let src_w = select(
        select(src_elem >> 2u, src_elem >> 1u, p.kv_type == 1u),
        src_elem,
        p.kv_type == 0u,
    );
    let dst_w = select(
        select(dst_elem >> 2u, dst_elem >> 1u, p.kv_type == 1u),
        dst_elem,
        p.kv_type == 0u,
    );
    let tmp_w = select(
        select(tmp_elem >> 2u, tmp_elem >> 1u, p.kv_type == 1u),
        tmp_elem,
        p.kv_type == 0u,
    );

    let gs = q8_group_size(p.head_dim);
    let n_grp = p.head_dim / gs;
    let g_count = min(n_grp, 16u);

    if (p.phase == 0u) {
        var w = tid;
        loop {
            if (w >= words_per_head) { break; }
            tmp_k[tmp_w + w] = kv_k[src_w + w];
            tmp_v[tmp_w + w] = kv_v[src_w + w];
            w += 64u;
        }
        if (p.kv_type == 2u && tid < g_count) {
            let s_idx = ((p.layer * p.n_ctx + src_pos) * p.n_kv_heads + h) * g_count + tid;
            tmp_ks[pair * g_count + tid] = kv_ks[s_idx];
            tmp_vs[pair * g_count + tid] = kv_vs[s_idx];
        }
        return;
    }

    // Pha 1: sao chép V từ buffer tạm sang dst_pos và giải nén K sang k_smem.
    var w = tid;
    loop {
        if (w >= words_per_head) { break; }
        kv_v[dst_w + w] = tmp_v[tmp_w + w];
        w += 64u;
    }
    if (p.kv_type == 2u && tid < g_count) {
        let s_dst = ((p.layer * p.n_ctx + dst_pos) * p.n_kv_heads + h) * g_count + tid;
        kv_vs[s_dst] = tmp_vs[pair * g_count + tid];
    }

    var d_i = tid;
    loop {
        if (d_i >= p.head_dim) { break; }
        var val: f32 = 0.0;
        if (p.kv_type == 0u) {
            val = bitcast<f32>(tmp_k[tmp_w + d_i]);
        } else if (p.kv_type == 1u) {
            let pw = unpack2x16float(tmp_k[tmp_w + (d_i >> 1u)]);
            val = select(pw.x, pw.y, (d_i & 1u) == 1u);
        } else {
            let grp = min(d_i / gs, g_count - 1u);
            let d_sc = tmp_ks[pair * g_count + grp];
            val = d_sc * i8_at(tmp_k[tmp_w + (d_i >> 2u)], d_i & 3u);
        }
        k_smem[d_i] = val;
        d_i += 64u;
    }
    workgroupBarrier();

    // Xoay RoPE góc delta âm (-stride).
    let half_rope = p.rope_dim >> 1u;
    var pair_i = tid;
    loop {
        if (pair_i >= half_rope) { break; }
        let freq_exp = -2.0 * f32(pair_i) / f32(p.rope_dim);
        let angle = -f32(p.stride) * exp(freq_exp * log(p.rope_theta));
        let c = cos(angle);
        let s = sin(angle);
        let i0 = select(pair_i << 1u, pair_i, p.rope_layout == 0u);
        let i1 = select(i0 + 1u, pair_i + half_rope, p.rope_layout == 0u);
        let x0 = k_smem[i0];
        let x1 = k_smem[i1];
        k_smem[i0] = x0 * c - x1 * s;
        k_smem[i1] = x0 * s + x1 * c;
        pair_i += 64u;
    }
    workgroupBarrier();

    // Ghi K đã xoay vào dst_pos.
    if (p.kv_type == 0u) {
        var i = tid;
        loop {
            if (i >= p.head_dim) { break; }
            kv_k[dst_w + i] = bitcast<u32>(k_smem[i]);
            i += 64u;
        }
    } else if (p.kv_type == 1u) {
        let half_hd = p.head_dim >> 1u;
        var wi = tid;
        loop {
            if (wi >= half_hd) { break; }
            kv_k[dst_w + wi] = pack2x16float(vec2<f32>(k_smem[wi << 1u], k_smem[(wi << 1u) + 1u]));
            wi += 64u;
        }
    } else {
        if (tid < g_count) {
            let g_off = tid * gs;
            var amax: f32 = 0.0;
            for (var i: u32 = 0u; i < gs; i += 1u) {
                amax = max(amax, abs(k_smem[g_off + i]));
            }
            let sc = amax / 127.0;
            let s_dst = ((p.layer * p.n_ctx + dst_pos) * p.n_kv_heads + h) * g_count + tid;
            kv_ks[s_dst] = sc;
            inv_arr[tid] = select(0.0, 1.0 / sc, sc != 0.0);
        }
        workgroupBarrier();
        let q_words = p.head_dim >> 2u;
        var wi = tid;
        loop {
            if (wi >= q_words) { break; }
            let base = wi << 2u;
            let grp = min(base / gs, g_count - 1u);
            let inv = inv_arr[grp];
            var packed: u32 = 0u;
            for (var b: u32 = 0u; b < 4u; b += 1u) {
                let q = clamp(i32(round(k_smem[base + b] * inv)), -127, 127);
                packed |= (u32(q) & 0xFFu) << (b * 8u);
            }
            kv_k[dst_w + wi] = packed;
            wi += 64u;
        }
    }
}
