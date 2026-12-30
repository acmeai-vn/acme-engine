// Tiled GEMM IQ4_NL (20 byte = 5 u32 / khoi 32 pt): BM=64, BN=64, BK=32 voi vec4<f32> w_tile + x_tile (16 KB shared).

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

const IQ4_LUT: array<f32, 16> = array<f32, 16>(
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
    1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0,
);

var<workgroup> w_tile: array<vec4<f32>, 512>;
var<workgroup> x_tile: array<vec4<f32>, 512>;

fn iq4_lut4(nib4: u32) -> vec4<f32> {
    return vec4<f32>(
        IQ4_LUT[nib4 & 0x0Fu],
        IQ4_LUT[(nib4 >> 8u) & 0x0Fu],
        IQ4_LUT[(nib4 >> 16u) & 0x0Fu],
        IQ4_LUT[(nib4 >> 24u) & 0x0Fu],
    );
}

fn iq4_unpack_lo_hi(bbase: u32, wc: u32) -> mat2x4<f32> {
    let d = unpack2x16float(w_buf[bbase]).x;
    let u0 = w_buf[bbase + wc];
    let u1 = w_buf[bbase + wc + 1u];
    let qw = (u0 >> 16u) | (u1 << 16u);
    let lo = iq4_lut4(qw) * d;
    let hi = iq4_lut4(qw >> 4u) * d;
    return mat2x4<f32>(lo, hi);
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
    let row_words = nb * 5u;
    let max_r = p.slab_rows - 1u;

    let rq_w = tid >> 2u;
    let wc = tid & 3u;
    let klo = wc << 2u;
    let khi = 16u + klo;
    let rw_wg = wg_id.x * 64u + (rq_w << 2u);
    let rb0 = min(rw_wg, max_r) * row_words;
    let rb1 = min(rw_wg + 1u, max_r) * row_words;
    let rb2 = min(rw_wg + 2u, max_r) * row_words;
    let rb3 = min(rw_wg + 3u, max_r) * row_words;

    let cq = tid >> 3u;
    let kq_x = tid & 7u;
    let k0_x = kq_x << 2u;
    let c_load = wg_id.y * 64u + (cq << 2u);

    var acc0 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var acc1 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var acc2 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var acc3 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var acc4 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var acc5 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var acc6 = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    var acc7 = vec4<f32>(0.0, 0.0, 0.0, 0.0);

    for (var blk: u32 = 0u; blk < nb; blk += 1u) {
        if (tid < 64u) {
            let blk_off = blk * 5u;
            let m0 = iq4_unpack_lo_hi(rb0 + blk_off, wc);
            let m1 = iq4_unpack_lo_hi(rb1 + blk_off, wc);
            let m2 = iq4_unpack_lo_hi(rb2 + blk_off, wc);
            let m3 = iq4_unpack_lo_hi(rb3 + blk_off, wc);
            let l0 = m0[0]; let l1 = m1[0]; let l2 = m2[0]; let l3 = m3[0];
            let h0 = m0[1]; let h1 = m1[1]; let h2 = m2[1]; let h3 = m3[1];
            w_tile[(klo << 4u) + (rq_w ^ (klo & 15u))] = vec4<f32>(l0.x, l1.x, l2.x, l3.x);
            w_tile[((klo + 1u) << 4u) + (rq_w ^ ((klo + 1u) & 15u))] = vec4<f32>(l0.y, l1.y, l2.y, l3.y);
            w_tile[((klo + 2u) << 4u) + (rq_w ^ ((klo + 2u) & 15u))] = vec4<f32>(l0.z, l1.z, l2.z, l3.z);
            w_tile[((klo + 3u) << 4u) + (rq_w ^ ((klo + 3u) & 15u))] = vec4<f32>(l0.w, l1.w, l2.w, l3.w);
            w_tile[(khi << 4u) + (rq_w ^ (khi & 15u))] = vec4<f32>(h0.x, h1.x, h2.x, h3.x);
            w_tile[((khi + 1u) << 4u) + (rq_w ^ ((khi + 1u) & 15u))] = vec4<f32>(h0.y, h1.y, h2.y, h3.y);
            w_tile[((khi + 2u) << 4u) + (rq_w ^ ((khi + 2u) & 15u))] = vec4<f32>(h0.z, h1.z, h2.z, h3.z);
            w_tile[((khi + 3u) << 4u) + (rq_w ^ ((khi + 3u) & 15u))] = vec4<f32>(h0.w, h1.w, h2.w, h3.w);
        }
        let kg = (blk << 5u) + k0_x;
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
        x_tile[(k0_x << 4u) + (cq ^ (k0_x & 15u))] = vec4<f32>(x0.x, x1.x, x2.x, x3.x);
        x_tile[((k0_x + 1u) << 4u) + (cq ^ ((k0_x + 1u) & 15u))] = vec4<f32>(x0.y, x1.y, x2.y, x3.y);
        x_tile[((k0_x + 2u) << 4u) + (cq ^ ((k0_x + 2u) & 15u))] = vec4<f32>(x0.z, x1.z, x2.z, x3.z);
        x_tile[((k0_x + 3u) << 4u) + (cq ^ ((k0_x + 3u) & 15u))] = vec4<f32>(x0.w, x1.w, x2.w, x3.w);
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
    for (var i: u32 = 0u; i < 8u; i += 1u) {
        let rr = rb + i;
        if (rr < p.slab_rows) {
            let v = accs[i];
            let gr = p.row_offset + rr;
            if (c0_ok) { out_buf[cb * p.total_out_dim + gr] = v.x; }
            if (c1_ok) { out_buf[(cb + 1u) * p.total_out_dim + gr] = v.y; }
            if (c2_ok) { out_buf[(cb + 2u) * p.total_out_dim + gr] = v.z; }
            if (c3_ok) { out_buf[(cb + 3u) * p.total_out_dim + gr] = v.w; }
        }
    }
}
