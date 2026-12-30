// GEMV Q5_0 dung subgroup 4-row @workgroup_size(256) (24 B = 6 u32 / khoi 32 pt).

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

fn q5_row_word(row_words_base: u32, blk: u32, qi: u32, xlo: vec4<f32>, xhi: vec4<f32>) -> f32 {
    let bbase = row_words_base + blk * 6u;
    let d = unpack2x16float(w_buf[bbase]).x;
    let qh = (w_buf[bbase] >> 16u) | (w_buf[bbase + 1u] << 16u);
    let qw = (w_buf[bbase + 1u + qi] >> 16u) | (w_buf[bbase + 2u + qi] << 16u);
    let sh = qi << 2u;
    let hlo = qh >> sh;
    let hhi = qh >> (16u + sh);
    let lo_u = unpack4xU8(qw & 0x0F0F0F0Fu);
    let hi_u = unpack4xU8((qw >> 4u) & 0x0F0F0F0Fu);
    let lo = vec4<f32>(
        f32(i32(lo_u.x | ((hlo & 1u) << 4u)) - 16),
        f32(i32(lo_u.y | (((hlo >> 1u) & 1u) << 4u)) - 16),
        f32(i32(lo_u.z | (((hlo >> 2u) & 1u) << 4u)) - 16),
        f32(i32(lo_u.w | (((hlo >> 3u) & 1u) << 4u)) - 16),
    );
    let hi = vec4<f32>(
        f32(i32(hi_u.x | ((hhi & 1u) << 4u)) - 16),
        f32(i32(hi_u.y | (((hhi >> 1u) & 1u) << 4u)) - 16),
        f32(i32(hi_u.z | (((hhi >> 2u) & 1u) << 4u)) - 16),
        f32(i32(hi_u.w | (((hhi >> 3u) & 1u) << 4u)) - 16),
    );
    return d * (dot(lo, xlo) + dot(hi, xhi));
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
        let nb = p.in_dim >> 5u;
        let row_words = nb * 6u;
        let rb0 = r_base * row_words;
        let rb1 = min(r_base + 1u, max_r) * row_words;
        let rb2 = min(r_base + 2u, max_r) * row_words;
        let rb3 = min(r_base + 3u, max_r) * row_words;
        let total_lanes = nb * 4u;

        var lane_idx = sg_lane;
        loop {
            if (lane_idx >= total_lanes) {
                break;
            }
            let blk = lane_idx >> 2u;
            let qi = lane_idx & 3u;
            let xb4 = (p.x_offset >> 2u) + (blk << 3u) + qi;
            let xlo = x_buf[xb4];
            let xhi = x_buf[xb4 + 4u];
            acc0 += q5_row_word(rb0, blk, qi, xlo, xhi);
            acc1 += q5_row_word(rb1, blk, qi, xlo, xhi);
            acc2 += q5_row_word(rb2, blk, qi, xlo, xhi);
            acc3 += q5_row_word(rb3, blk, qi, xlo, xhi);
            lane_idx += sg_size;
        }
    }

    let s0 = subgroupAdd(acc0);
    let s1 = subgroupAdd(acc1);
    let s2 = subgroupAdd(acc2);
    let s3 = subgroupAdd(acc3);
    if (sg_lane == 0u && r_base < p.slab_rows) {
        out_buf[p.row_offset + r_base] = s0;
        if (r_base + 1u < p.slab_rows) { out_buf[p.row_offset + r_base + 1u] = s1; }
        if (r_base + 2u < p.slab_rows) { out_buf[p.row_offset + r_base + 2u] = s2; }
        if (r_base + 3u < p.slab_rows) { out_buf[p.row_offset + r_base + 3u] = s3; }
    }
}
