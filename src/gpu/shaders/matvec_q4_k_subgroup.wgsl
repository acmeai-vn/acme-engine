// GEMV Q4_K dùng subgroup 4-row @workgroup_size(256) (144 B = 36 u32 / siêu khối 256 pt):
// 32 lane / siêu khối đọc coalesced 32 word qs cho 4 hàng, đọc x_buf 1 lần, rút gọn qua subgroupAdd.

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

fn byte_at(w: u32, b: u32) -> u32 {
    return (w >> (b * 8u)) & 0xFFu;
}

fn q4_k_scale_min(s0: u32, s1: u32, s2: u32, j: u32) -> vec2<f32> {
    var sc: u32;
    var mn: u32;
    if (j < 4u) {
        sc = byte_at(s0, j) & 63u;
        mn = byte_at(s1, j) & 63u;
    } else {
        let lo_byte = byte_at(s2, j - 4u);
        let hi_sc = byte_at(s0, j - 4u) >> 6u;
        let hi_mn = byte_at(s1, j - 4u) >> 6u;
        sc = (lo_byte & 0x0Fu) | (hi_sc << 4u);
        mn = (lo_byte >> 4u) | (hi_mn << 4u);
    }
    return vec2<f32>(f32(sc), f32(mn));
}

fn q4k_row_lane32(
    row_words_base: u32,
    blk: u32,
    c: u32,
    sub: u32,
    xv_lo: vec4<f32>,
    xv_hi: vec4<f32>,
    sx_lo: f32,
    sx_hi: f32,
) -> f32 {
    let bbase = row_words_base + blk * 36u;
    let dm = unpack2x16float(w_buf[bbase]);
    let s0 = w_buf[bbase + 1u];
    let s1 = w_buf[bbase + 2u];
    let s2 = w_buf[bbase + 3u];
    let sm_lo = q4_k_scale_min(s0, s1, s2, 2u * c);
    let sm_hi = q4_k_scale_min(s0, s1, s2, 2u * c + 1u);

    let qw = w_buf[bbase + 4u + (c << 3u) + sub];
    let lo = vec4<f32>(unpack4xU8(qw & 0x0F0F0F0Fu));
    let hi = vec4<f32>(unpack4xU8((qw >> 4u) & 0x0F0F0F0Fu));

    return dm.x * (sm_lo.x * dot(lo, xv_lo) + sm_hi.x * dot(hi, xv_hi))
         - dm.y * (sm_lo.y * sx_lo + sm_hi.y * sx_hi);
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
        let row_words = nb * 36u;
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
            let c = lane >> 3u;
            let sub = lane & 7u;
            let xg4 = (p.x_offset >> 2u) + (blk << 6u) + (c << 4u) + sub;
            let xv_lo = x_buf[xg4];
            let xv_hi = x_buf[xg4 + 8u];
            let sx_lo = xv_lo.x + xv_lo.y + xv_lo.z + xv_lo.w;
            let sx_hi = xv_hi.x + xv_hi.y + xv_hi.z + xv_hi.w;

            acc0 += q4k_row_lane32(rb0, blk, c, sub, xv_lo, xv_hi, sx_lo, sx_hi);
            acc1 += q4k_row_lane32(rb1, blk, c, sub, xv_lo, xv_hi, sx_lo, sx_hi);
            acc2 += q4k_row_lane32(rb2, blk, c, sub, xv_lo, xv_hi, sx_lo, sx_hi);
            acc3 += q4k_row_lane32(rb3, blk, c, sub, xv_lo, xv_hi, sx_lo, sx_hi);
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
