// Ghi lô K, V vào GpuKvCache ở định dạng F32 (0), F16 (1), hoặc sub-group Q8_G (2).
// Mỗi workgroup (64 luồng) xử lý một cặp (tok_idx, kv_head).

struct Params {
    layer: u32,
    start_pos: u32,
    n_tok: u32,
    n_ctx: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_type: u32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> k_in: array<f32>;
@group(0) @binding(2) var<storage, read> v_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> kv_k: array<u32>;
@group(0) @binding(4) var<storage, read_write> kv_v: array<u32>;
@group(0) @binding(5) var<storage, read_write> kv_ks: array<f32>;
@group(0) @binding(6) var<storage, read_write> kv_vs: array<f32>;

var<workgroup> inv_k_arr: array<f32, 16>;
var<workgroup> inv_v_arr: array<f32, 16>;

fn q8_group_size(hd: u32) -> u32 {
    if (hd >= 32u && (hd & 31u) == 0u) {
        return 32u;
    }
    if (hd >= 16u && (hd & 15u) == 0u) {
        return 16u;
    }
    return max(hd, 1u);
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let pair = wg_id.x;
    if (pair >= p.n_tok * p.n_kv_heads) {
        return;
    }
    let tid = lid.x;
    let tok = pair / p.n_kv_heads;
    let h = pair % p.n_kv_heads;
    let pos = p.start_pos + tok;

    let kv_width = p.n_kv_heads * p.head_dim;
    let kv_ty = p.kv_type & 3u;
    let v_fused = (p.kv_type & 4u) != 0u;
    var k_in_base = tok * kv_width + h * p.head_dim;
    var v_in_base = k_in_base;
    if (p.pad > 0u) {
        let k_stride = p.pad & 0xFFFFu;
        let k_off = p.pad >> 16u;
        k_in_base = tok * k_stride + k_off + h * p.head_dim;
        if (v_fused) {
            v_in_base = tok * k_stride + k_off + kv_width + h * p.head_dim;
        }
    }
    let dst_elem = (p.layer * p.n_ctx + pos) * kv_width + h * p.head_dim;

    if (kv_ty == 0u) {
        var i = tid;
        loop {
            if (i >= p.head_dim) {
                break;
            }
            kv_k[dst_elem + i] = bitcast<u32>(k_in[k_in_base + i]);
            kv_v[dst_elem + i] = bitcast<u32>(v_in[v_in_base + i]);
            i += 64u;
        }
    } else if (kv_ty == 1u) {
        let half_hd = p.head_dim >> 1u;
        let dst_w = dst_elem >> 1u;
        var w = tid;
        loop {
            if (w >= half_hd) {
                break;
            }
            let ko = k_in_base + (w << 1u);
            let vo = v_in_base + (w << 1u);
            kv_k[dst_w + w] = pack2x16float(vec2<f32>(k_in[ko], k_in[ko + 1u]));
            kv_v[dst_w + w] = pack2x16float(vec2<f32>(v_in[vo], v_in[vo + 1u]));
            w += 64u;
        }
    } else {
        let gs = q8_group_size(p.head_dim);
        let n_grp = p.head_dim / gs;
        let g_count = min(n_grp, 16u);
        if (tid < g_count) {
            let kg_off = k_in_base + tid * gs;
            let vg_off = v_in_base + tid * gs;
            var amax_k: f32 = 0.0;
            var amax_v: f32 = 0.0;
            for (var i: u32 = 0u; i < gs; i += 1u) {
                amax_k = max(amax_k, abs(k_in[kg_off + i]));
                amax_v = max(amax_v, abs(v_in[vg_off + i]));
            }
            let sc_k = amax_k / 127.0;
            let sc_v = amax_v / 127.0;
            let s_idx = ((p.layer * p.n_ctx + pos) * p.n_kv_heads + h) * g_count + tid;
            kv_ks[s_idx] = sc_k;
            kv_vs[s_idx] = sc_v;
            inv_k_arr[tid] = select(0.0, 1.0 / sc_k, sc_k != 0.0);
            inv_v_arr[tid] = select(0.0, 1.0 / sc_v, sc_v != 0.0);
        }
        workgroupBarrier();

        let q_words = p.head_dim >> 2u;
        let dst_w = dst_elem >> 2u;
        var w = tid;
        loop {
            if (w >= q_words) {
                break;
            }
            let elem_off = w << 2u;
            let grp = min(elem_off / gs, g_count - 1u);
            let inv_k = inv_k_arr[grp];
            let inv_v = inv_v_arr[grp];
            let ko = k_in_base + elem_off;
            let vo = v_in_base + elem_off;
            var pk: u32 = 0u;
            var pv: u32 = 0u;
            for (var b: u32 = 0u; b < 4u; b += 1u) {
                let qk = clamp(i32(round(k_in[ko + b] * inv_k)), -127, 127);
                let qv = clamp(i32(round(v_in[vo + b] * inv_v)), -127, 127);
                pk |= (u32(qk) & 0xFFu) << (b * 8u);
                pv |= (u32(qv) & 0xFFu) << (b * 8u);
            }
            kv_k[dst_w + w] = pk;
            kv_v[dst_w + w] = pv;
            w += 64u;
        }
    }
}
