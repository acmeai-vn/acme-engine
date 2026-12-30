// Tiled GEMM Q4_K (144 byte = 36 u32 / siêu khối 256): BM=64, BN=64, BK=32 với vec4<f32> w_tile + x_tile (16 KB shared).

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

fn q4k_unpack4(bbase: u32, dm: vec2<f32>, s0: u32, s1: u32, s2: u32, sub: u32, kq: u32) -> vec4<f32> {
    let sm = q4_k_scale_min(s0, s1, s2, sub);
    let d_sc = dm.x * sm.x;
    let d_mn = dm.y * sm.y;
    let cg = sub >> 1u;
    let is_hi = (sub & 1u) == 1u;
    let qw = w_buf[bbase + 4u + (cg << 3u) + kq];
    let nibs = select(qw & 0x0F0F0F0Fu, (qw >> 4u) & 0x0F0F0F0Fu, is_hi);
    return vec4<f32>(unpack4xU8(nibs)) * d_sc - vec4<f32>(d_mn);
}

@compute @workgroup_size(16, 8, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let lx = lid.x;
    let ly = lid.y;
    let tid = (ly << 4u) + lx;

    let nb = p.in_dim >> 8u;
    let row_words = nb * 36u;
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

    for (var sb: u32 = 0u; sb < nb; sb += 1u) {
        let sb_k = sb << 8u;
        let sb_off = sb * 36u;
        let b0 = rb0 + sb_off;
        let b1 = rb1 + sb_off;
        let b2 = rb2 + sb_off;
        let b3 = rb3 + sb_off;
        let dm0 = unpack2x16float(w_buf[b0]);
        let dm1 = unpack2x16float(w_buf[b1]);
        let dm2 = unpack2x16float(w_buf[b2]);
        let dm3 = unpack2x16float(w_buf[b3]);
        let s0_0 = w_buf[b0 + 1u]; let s0_1 = w_buf[b0 + 2u]; let s0_2 = w_buf[b0 + 3u];
        let s1_0 = w_buf[b1 + 1u]; let s1_1 = w_buf[b1 + 2u]; let s1_2 = w_buf[b1 + 3u];
        let s2_0 = w_buf[b2 + 1u]; let s2_1 = w_buf[b2 + 2u]; let s2_2 = w_buf[b2 + 3u];
        let s3_0 = w_buf[b3 + 1u]; let s3_1 = w_buf[b3 + 2u]; let s3_2 = w_buf[b3 + 3u];

        for (var sub: u32 = 0u; sub < 8u; sub += 1u) {
            let k_sub = sb_k + (sub << 5u);
            let v0 = q4k_unpack4(b0, dm0, s0_0, s0_1, s0_2, sub, kq);
            let v1 = q4k_unpack4(b1, dm1, s1_0, s1_1, s1_2, sub, kq);
            let v2 = q4k_unpack4(b2, dm2, s2_0, s2_1, s2_2, sub, kq);
            let v3 = q4k_unpack4(b3, dm3, s3_0, s3_1, s3_2, sub, kq);
            w_tile[(k0 << 4u) + (rq ^ (k0 & 15u))] = vec4<f32>(v0.x, v1.x, v2.x, v3.x);
            w_tile[((k0 + 1u) << 4u) + (rq ^ ((k0 + 1u) & 15u))] = vec4<f32>(v0.y, v1.y, v2.y, v3.y);
            w_tile[((k0 + 2u) << 4u) + (rq ^ ((k0 + 2u) & 15u))] = vec4<f32>(v0.z, v1.z, v2.z, v3.z);
            w_tile[((k0 + 3u) << 4u) + (rq ^ ((k0 + 3u) & 15u))] = vec4<f32>(v0.w, v1.w, v2.w, v3.w);

            let kg = k_sub + k0;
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
