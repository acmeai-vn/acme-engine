// GEMV F16 dùng subgroup 4-row @workgroup_size(256): mỗi lane đọc x_buf 1 lần cho 4 hàng, giải mã unpack2x16float.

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
        let words_per_row = (p.in_dim + 1u) >> 1u;
        let full_v4 = p.in_dim >> 2u;
        let x4_base = p.x_offset >> 2u;
        let rb0 = r_base * words_per_row;
        let rb1 = min(r_base + 1u, max_r) * words_per_row;
        let rb2 = min(r_base + 2u, max_r) * words_per_row;
        let rb3 = min(r_base + 3u, max_r) * words_per_row;

        var v = sg_lane;
        loop {
            if (v >= full_v4) {
                break;
            }
            let xv = x_buf[x4_base + v];
            let w0 = v << 1u;
            let w1 = w0 + 1u;

            acc0 += dot(unpack2x16float(w_buf[rb0 + w0]), xv.xy) + dot(unpack2x16float(w_buf[rb0 + w1]), xv.zw);
            acc1 += dot(unpack2x16float(w_buf[rb1 + w0]), xv.xy) + dot(unpack2x16float(w_buf[rb1 + w1]), xv.zw);
            acc2 += dot(unpack2x16float(w_buf[rb2 + w0]), xv.xy) + dot(unpack2x16float(w_buf[rb2 + w1]), xv.zw);
            acc3 += dot(unpack2x16float(w_buf[rb3 + w0]), xv.xy) + dot(unpack2x16float(w_buf[rb3 + w1]), xv.zw);
            v += sg_size;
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
