// GEMV F32 dùng subgroup 4-row @workgroup_size(256): đọc x_buf 1 lần cho 4 hàng, rút gọn qua subgroupAdd.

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
@group(0) @binding(1) var<storage, read> w_buf: array<f32>;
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
        let rb0 = r_base * p.in_dim;
        let rb1 = min(r_base + 1u, max_r) * p.in_dim;
        let rb2 = min(r_base + 2u, max_r) * p.in_dim;
        let rb3 = min(r_base + 3u, max_r) * p.in_dim;
        let full_v4 = p.in_dim >> 2u;
        let x4_base = p.x_offset >> 2u;

        var v = sg_lane;
        loop {
            if (v >= full_v4) {
                break;
            }
            let k = v << 2u;
            let xv = x_buf[x4_base + v];
            let wv0 = vec4<f32>(w_buf[rb0 + k], w_buf[rb0 + k + 1u], w_buf[rb0 + k + 2u], w_buf[rb0 + k + 3u]);
            let wv1 = vec4<f32>(w_buf[rb1 + k], w_buf[rb1 + k + 1u], w_buf[rb1 + k + 2u], w_buf[rb1 + k + 3u]);
            let wv2 = vec4<f32>(w_buf[rb2 + k], w_buf[rb2 + k + 1u], w_buf[rb2 + k + 2u], w_buf[rb2 + k + 3u]);
            let wv3 = vec4<f32>(w_buf[rb3 + k], w_buf[rb3 + k + 1u], w_buf[rb3 + k + 2u], w_buf[rb3 + k + 3u]);
            acc0 += dot(wv0, xv);
            acc1 += dot(wv1, xv);
            acc2 += dot(wv2, xv);
            acc3 += dot(wv3, xv);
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
