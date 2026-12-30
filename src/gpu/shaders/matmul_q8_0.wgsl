// Tiled GEMM Q8_0 (36 byte = 9 u32 / khối 32 phần tử): BM=64, BN=64, BK=32 với vec4<f32> w_tile + x_tile (16 KB shared).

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
@group(0) @binding(2) var<storage, read> x_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

var<workgroup> w_tile: array<vec4<f32>, 512>;
var<workgroup> x_tile: array<vec4<f32>, 512>;

fn q8_unpack4(bbase: u32, kq: u32) -> vec4<f32> {
    let d = unpack2x16float(w_buf[bbase]).x;
    let u0 = w_buf[bbase + kq];
    let u1 = w_buf[bbase + kq + 1u];
    return vec4<f32>(unpack4xI8((u0 >> 16u) | (u1 << 16u))) * d;
}

@compute @workgroup_size(16, 8, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let tid = (ly << 4u) + lx;

    let nb = p.in_dim >> 5u;
    let row_words = nb * 9u;
    let max_r = p.slab_rows - 1u;

    let rq = tid >> 3u;
    let kq = tid & 7u;
    let k0 = kq << 2u;
    let r_wg = wg_id.x * 64u + (rq << 2u);
    let rb0 = min(r_wg, max_r) * row_words;
    let rb1 = min(r_wg + 1u, max_r) * row_words;
    let rb2 = min(r_wg + 2u, max_r) * row_words;
    let rb3 = min(r_wg + 3u, max_r) * row_words;
    let c_load = wg_id.y * 64u + (rq << 2u);

    var acc0 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var acc1 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var acc2 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var acc3 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var acc4 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var acc5 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var acc6 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var acc7 = vec4<f32>(0.0, 0.0, 0.0, 0.0);

    for (var blk: u32 = 0u; blk < nb; blk += 1u) {
        let blk_off = blk * 9u;
        let v0 = q8_unpack4(rb0 + blk_off, kq);
        let v1 = q8_unpack4(rb1 + blk_off, kq);
        let v2 = q8_unpack4(rb2 + blk_off, kq);
        let v3 = q8_unpack4(rb3 + blk_off, kq);
        w_tile[(k0 << 4u) + (rq ^ (k0 & 15u))] = vec4<f32>(v0.x, v1.x, v2.x, v3.x);
        w_tile[((k0 + 1u) << 4u) + (rq ^ ((k0 + 1u) & 15u))] = vec4<f32>(v0.y, v1.y, v2.y, v3.y);
        w_tile[((k0 + 2u) << 4u) + (rq ^ ((k0 + 2u) & 15u))] = vec4<f32>(v0.z, v1.z, v2.z, v3.z);
        w_tile[((k0 + 3u) << 4u) + (rq ^ ((k0 + 3u) & 15u))] = vec4<f32>(v0.w, v1.w, v2.w, v3.w);

        let kg = (blk << 5u) + k0;
        var x0 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        var x1 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        var x2 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        var x3 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        if (c_load < p.batch) {
            let bx0 = p.x_offset + c_load * p.in_dim + kg;
            x0 = vec4<f32>(x_buf[bx0], x_buf[bx0 + 1u], x_buf[bx0 + 2u], x_buf[bx0 + 3u]);
        }
        if (c_load + 1u < p.batch) {
            let bx1 = p.x_offset + (c_load + 1u) * p.in_dim + kg;
            x1 = vec4<f32>(x_buf[bx1], x_buf[bx1 + 1u], x_buf[bx1 + 2u], x_buf[bx1 + 3u]);
        }
        if (c_load + 2u < p.batch) {
            let bx2 = p.x_offset + (c_load + 2u) * p.in_dim + kg;
            x2 = vec4<f32>(x_buf[bx2], x_buf[bx2 + 1u], x_buf[bx2 + 2u], x_buf[bx2 + 3u]);
        }
        if (c_load + 3u < p.batch) {
            let bx3 = p.x_offset + (c_load + 3u) * p.in_dim + kg;
            x3 = vec4<f32>(x_buf[bx3], x_buf[bx3 + 1u], x_buf[bx3 + 2u], x_buf[bx3 + 3u]);
        }
        x_tile[(k0 << 4u) + (rq ^ (k0 & 15u))] = vec4<f32>(x0.x, x1.x, x2.x, x3.x);
        x_tile[((k0 + 1u) << 4u) + (rq ^ ((k0 + 1u) & 15u))] = vec4<f32>(x0.y, x1.y, x2.y, x3.y);
        x_tile[((k0 + 2u) << 4u) + (rq ^ ((k0 + 2u) & 15u))] = vec4<f32>(x0.z, x1.z, x2.z, x3.z);
        x_tile[((k0 + 3u) << 4u) + (rq ^ ((k0 + 3u) & 15u))] = vec4<f32>(x0.w, x1.w, x2.w, x3.w);
        workgroupBarrier();

        let ly0 = ly << 1u;
        let ly1 = ly0 + 1u;
        for (var k: u32 = 0u; k < 32u; k += 1u) {
            let base = k << 4u;
            let sw = k & 15u;
            let wv0 = w_tile[base + (ly0 ^ sw)];
            let wv1 = w_tile[base + (ly1 ^ sw)];
            let xv = x_tile[base + (lx ^ sw)];
            acc0 = fma(vec4<f32>(wv0.x), xv, acc0);
            acc1 = fma(vec4<f32>(wv0.y), xv, acc1);
            acc2 = fma(vec4<f32>(wv0.z), xv, acc2);
            acc3 = fma(vec4<f32>(wv0.w), xv, acc3);
            acc4 = fma(vec4<f32>(wv1.x), xv, acc4);
            acc5 = fma(vec4<f32>(wv1.y), xv, acc5);
            acc6 = fma(vec4<f32>(wv1.z), xv, acc6);
            acc7 = fma(vec4<f32>(wv1.w), xv, acc7);
        }
        workgroupBarrier();
    }

    let rb = wg_id.x * 64u + (ly << 3u);
    let cb = wg_id.y * 64u + (lx << 2u);
    let c0_ok = cb < p.batch;
    let c1_ok = cb + 1u < p.batch;
    let c2_ok = cb + 2u < p.batch;
    let c3_ok = cb + 3u < p.batch;

    let accs = array<vec4<f32>, 8>(acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7);
    for (var rr: u32 = 0u; rr < 8u; rr += 1u) {
        let row = rb + rr;
        if (row < p.slab_rows) {
            let av = accs[rr];
            let out_base = p.row_offset + row;
            if (c0_ok) { out_buf[cb * p.total_out_dim + out_base] = av.x; }
            if (c1_ok) { out_buf[(cb + 1u) * p.total_out_dim + out_base] = av.y; }
            if (c2_ok) { out_buf[(cb + 2u) * p.total_out_dim + out_base] = av.z; }
            if (c3_ok) { out_buf[(cb + 3u) * p.total_out_dim + out_base] = av.w; }
        }
    }
}
