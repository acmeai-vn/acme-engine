// GEMV IQ4_NL dung subgroup 4-row @workgroup_size(256) (20 B = 5 u32 / khoi 32 pt).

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

const IQ4_LUT: array<f32, 16> = array<f32, 16>(
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
    1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0,
);

fn iq4_lut4(nib4: u32) -> vec4<f32> {
    return vec4<f32>(
        IQ4_LUT[nib4 & 0x0Fu],
        IQ4_LUT[(nib4 >> 8u) & 0x0Fu],
        IQ4_LUT[(nib4 >> 16u) & 0x0Fu],
        IQ4_LUT[(nib4 >> 24u) & 0x0Fu],
    );
}

fn iq4_row_word(row_words_base: u32, blk: u32, qi: u32, xlo: vec4<f32>, xhi: vec4<f32>) -> f32 {
    let bbase = row_words_base + blk * 5u;
    let d = unpack2x16float(w_buf[bbase]).x;
    let qw = (w_buf[bbase + qi] >> 16u) | (w_buf[bbase + qi + 1u] << 16u);
    let lo = iq4_lut4(qw);
    let hi = iq4_lut4(qw >> 4u);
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
        let row_words = nb * 5u;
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
            acc0 += iq4_row_word(rb0, blk, qi, xlo, xhi);
            acc1 += iq4_row_word(rb1, blk, qi, xlo, xhi);
            acc2 += iq4_row_word(rb2, blk, qi, xlo, xhi);
            acc3 += iq4_row_word(rb3, blk, qi, xlo, xhi);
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
