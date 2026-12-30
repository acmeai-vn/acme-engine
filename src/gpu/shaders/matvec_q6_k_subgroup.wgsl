// GEMV Q6_K dùng subgroup 4-row @workgroup_size(256) (212 B = 53 u32 / siêu khối 256 pt):
// 32 lane / siêu khối đọc coalesced 32 word ql cho 4 hàng, giải nén bằng unpack4xU8 + unpack4xI8, rút gọn qua subgroupAdd.

struct Params {
    slab_rows: u32,
    total_out_dim: u32,
    in_dim: u32,
    batch: u32,
    row_offset: u32,
    x_offset: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> w_buf: array<u32>;
@group(0) @binding(2) var<storage, read> x_buf: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

fn q6k_row_lane32(
    row_words_base: u32,
    blk: u32,
    lane: u32,
    n_idx: u32,
    l_quad: u32,
    grp: u32,
    is_idx: u32,
    xv_lo: vec4<f32>,
    xv_hi: vec4<f32>,
) -> f32 {
    let bbase = row_words_base + blk * 53u;
    let d = unpack2x16float(w_buf[bbase + 52u]).x;

    let ql_w = w_buf[bbase + lane];
    let qh_w = w_buf[bbase + 32u + (n_idx << 3u) + grp];
    let sc_base = bbase + 48u + (n_idx << 1u);
    let sc_v0 = vec4<f32>(unpack4xI8(w_buf[sc_base]));
    let sc_v1 = vec4<f32>(unpack4xI8(w_buf[sc_base + 1u]));

    let sc_lo = select(
        select(sc_v0.x, sc_v0.y, is_idx == 1u),
        select(sc_v0.z, sc_v0.w, is_idx == 1u),
        l_quad == 1u,
    );
    let sc_hi = select(
        select(sc_v1.x, sc_v1.y, is_idx == 1u),
        select(sc_v1.z, sc_v1.w, is_idx == 1u),
        l_quad == 1u,
    );

    let sh_lo = l_quad << 1u;
    let sh_hi = sh_lo + 4u;
    let bias = vec4<f32>(32.0, 32.0, 32.0, 32.0);
    let q_lo = vec4<f32>(unpack4xU8((ql_w & 0x0F0F0F0Fu) | (((qh_w >> sh_lo) & 0x03030303u) << 4u))) - bias;
    let q_hi = vec4<f32>(unpack4xU8(((ql_w >> 4u) & 0x0F0F0F0Fu) | (((qh_w >> sh_hi) & 0x03030303u) << 4u))) - bias;

    return d * (sc_lo * dot(q_lo, xv_lo) + sc_hi * dot(q_hi, xv_hi));
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_size) sg_size: u32,
    @builtin(subgroup_id) sg_id: u32,
    @builtin(num_subgroups) num_sg: u32,
) {
    let tile_id = wg_id.y * num_wg.x + wg_id.x;
    let r_base = (tile_id * num_sg + sg_id) * 4u;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    if (r_base < p.slab_rows) {
        let max_r = p.slab_rows - 1u;
        let nb = p.in_dim >> 8u;
        let row_words = nb * 53u;
        let rb0 = r_base * row_words;
        let rb1 = min(r_base + 1u, max_r) * row_words;
        let rb2 = min(r_base + 2u, max_r) * row_words;
        let rb3 = min(r_base + 3u, max_r) * row_words;
        let total_lanes = nb * 32u;

        var lane_idx = sg_lane;
        loop {
            if (lane_idx >= total_lanes) {
                break;
            }
            let blk = lane_idx >> 5u;
            let lane = lane_idx & 31u;
            let n_idx = lane >> 4u;
            let w_half = lane & 15u;
            let l_quad = w_half >> 3u;
            let grp = w_half & 7u;
            let is_idx = grp >> 2u;
            let yb4 = (p.x_offset >> 2u) + (blk << 6u) + (n_idx << 5u) + (l_quad << 3u) + grp;
            let xv_lo = x_buf[yb4];
            let xv_hi = x_buf[yb4 + 16u];

            acc0 += q6k_row_lane32(rb0, blk, lane, n_idx, l_quad, grp, is_idx, xv_lo, xv_hi);
            acc1 += q6k_row_lane32(rb1, blk, lane, n_idx, l_quad, grp, is_idx, xv_lo, xv_hi);
            acc2 += q6k_row_lane32(rb2, blk, lane, n_idx, l_quad, grp, is_idx, xv_lo, xv_hi);
            acc3 += q6k_row_lane32(rb3, blk, lane, n_idx, l_quad, grp, is_idx, xv_lo, xv_hi);
            lane_idx += sg_size;
        }
    }

    let s0 = subgroupAdd(acc0);
    let s1 = subgroupAdd(acc1);
    let s2 = subgroupAdd(acc2);
    let s3 = subgroupAdd(acc3);

    if (sg_lane == 0u) {
        if (r_base < p.slab_rows) { out_buf[p.row_offset + r_base] = s0; }
        if (r_base + 1u < p.slab_rows) { out_buf[p.row_offset + r_base + 1u] = s1; }
        if (r_base + 2u < p.slab_rows) { out_buf[p.row_offset + r_base + 2u] = s2; }
        if (r_base + 3u < p.slab_rows) { out_buf[p.row_offset + r_base + 3u] = s3; }
    }
}
