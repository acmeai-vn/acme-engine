// GEMV Q8_0 dùng subgroup 4-row @workgroup_size(256) (36 B = 9 u32 / khối 32 pt):
// 8 lane / khối đọc x_buf 1 lần cho 4 hàng, rút gọn qua subgroupAdd.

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

fn q8_row_word(row_words_base: u32, blk: u32, wi: u32, xv: vec4<f32>) -> f32 {
    let bbase = row_words_base + blk * 9u;
    let d = unpack2x16float(w_buf[bbase]).x;
    let u0 = w_buf[bbase + wi];
    let u1 = w_buf[bbase + wi + 1u];
    let q4 = vec4<f32>(unpack4xI8((u0 >> 16u) | (u1 << 16u)));
    return d * dot(q4, xv);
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
        let row_words = nb * 9u;
        let rb0 = r_base * row_words;
        let rb1 = min(r_base + 1u, max_r) * row_words;
        let rb2 = min(r_base + 2u, max_r) * row_words;
        let rb3 = min(r_base + 3u, max_r) * row_words;
        let total_lanes = nb * 8u;

        var lane_idx = sg_lane;
        loop {
            if (lane_idx >= total_lanes) {
                break;
            }
            let blk = lane_idx >> 3u;
            let wi = lane_idx & 7u;
            let xv = x_buf[(p.x_offset >> 2u) + (blk << 3u) + wi];

            acc0 += q8_row_word(rb0, blk, wi, xv);
            acc1 += q8_row_word(rb1, blk, wi, xv);
            acc2 += q8_row_word(rb2, blk, wi, xv);
            acc3 += q8_row_word(rb3, blk, wi, xv);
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
