// Tiled GEMM F32 cho prefill: BM=64, BN=32, BK=32; workgroup 16x16.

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
@group(0) @binding(2) var<storage, read> x_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

var<workgroup> x_tile: array<f32, 1056>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let tid = (ly << 4u) + lx;

    let max_r = p.slab_rows - 1u;
    let row_base = wg_id.x * 64u + ly * 4u;
    let r0 = min(row_base, max_r);
    let r1 = min(row_base + 1u, max_r);
    let r2 = min(row_base + 2u, max_r);
    let r3 = min(row_base + 3u, max_r);

    let col_base = wg_id.y * 32u + lx * 2u;
    let c0 = lx * 2u;
    let c1 = c0 + 1u;

    var a00: f32 = 0.0; var a01: f32 = 0.0;
    var a10: f32 = 0.0; var a11: f32 = 0.0;
    var a20: f32 = 0.0; var a21: f32 = 0.0;
    var a30: f32 = 0.0; var a31: f32 = 0.0;

    let k_load = tid & 31u;
    let c_load_base = tid >> 5u;

    for (var k0: u32 = 0u; k0 < p.in_dim; k0 += 32u) {
        let k_g = k0 + k_load;
        for (var u: u32 = 0u; u < 4u; u += 1u) {
            let c_l = c_load_base + (u << 3u);
            let col_g = wg_id.y * 32u + c_l;
            var xv: f32 = 0.0;
            if (col_g < p.batch && k_g < p.in_dim) {
                xv = x_buf[p.x_offset + col_g * p.in_dim + k_g];
            }
            x_tile[k_load * 33u + c_l] = xv;
        }
        workgroupBarrier();

        let k_end = min(32u, p.in_dim - k0);
        for (var k: u32 = 0u; k < k_end; k += 1u) {
            let xb = k * 33u;
            let x0 = x_tile[xb + c0];
            let x1 = x_tile[xb + c1];
            let wv0 = w_buf[r0 * p.in_dim + k0 + k];
            let wv1 = w_buf[r1 * p.in_dim + k0 + k];
            let wv2 = w_buf[r2 * p.in_dim + k0 + k];
            let wv3 = w_buf[r3 * p.in_dim + k0 + k];
            a00 += wv0 * x0; a01 += wv0 * x1;
            a10 += wv1 * x0; a11 += wv1 * x1;
            a20 += wv2 * x0; a21 += wv2 * x1;
            a30 += wv3 * x0; a31 += wv3 * x1;
        }
        workgroupBarrier();
    }

    let c0_ok = col_base < p.batch;
    let c1_ok = col_base + 1u < p.batch;
    if (row_base < p.slab_rows) {
        if (c0_ok) { out_buf[col_base * p.total_out_dim + p.row_offset + row_base] = a00; }
        if (c1_ok) { out_buf[(col_base + 1u) * p.total_out_dim + p.row_offset + row_base] = a01; }
    }
    if (row_base + 1u < p.slab_rows) {
        if (c0_ok) { out_buf[col_base * p.total_out_dim + p.row_offset + row_base + 1u] = a10; }
        if (c1_ok) { out_buf[(col_base + 1u) * p.total_out_dim + p.row_offset + row_base + 1u] = a11; }
    }
    if (row_base + 2u < p.slab_rows) {
        if (c0_ok) { out_buf[col_base * p.total_out_dim + p.row_offset + row_base + 2u] = a20; }
        if (c1_ok) { out_buf[(col_base + 1u) * p.total_out_dim + p.row_offset + row_base + 2u] = a21; }
    }
    if (row_base + 3u < p.slab_rows) {
        if (c0_ok) { out_buf[col_base * p.total_out_dim + p.row_offset + row_base + 3u] = a30; }
        if (c1_ok) { out_buf[(col_base + 1u) * p.total_out_dim + p.row_offset + row_base + 3u] = a31; }
    }
}
