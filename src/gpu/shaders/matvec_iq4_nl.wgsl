// GEMV IQ4_NL (20 byte = 5 u32 / khoi 32 pt: d:f16[2B] + qs[16B] + pad[2B], LUT phi tuyen 16 tam).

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

var<workgroup> smem: array<f32, 64>;

fn iq4_byte_dot(byte_val: u32, xb: u32, off: u32) -> f32 {
    let lo = IQ4_LUT[byte_val & 0x0Fu];
    let hi = IQ4_LUT[(byte_val >> 4u) & 0x0Fu];
    return lo * x_buf[xb + off] + hi * x_buf[xb + 16u + off];
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(num_workgroups) num_wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let r = wg_id.y * num_wg.x + wg_id.x;
    if (r >= p.slab_rows) {
        return;
    }
    let tid = lid.x;
    let nb = p.in_dim >> 5u;
    let row_base = r * nb * 5u;

    var acc: f32 = 0.0;
    var blk = tid;
    loop {
        if (blk >= nb) {
            break;
        }
        let bbase = row_base + blk * 5u;
        let w0 = w_buf[bbase];
        let w1 = w_buf[bbase + 1u];
        let w2 = w_buf[bbase + 2u];
        let w3 = w_buf[bbase + 3u];
        let w4 = w_buf[bbase + 4u];
        let d = unpack2x16float(w0).x;
        let xb = p.x_offset + (blk << 5u);

        var dot: f32 = 0.0;
        dot += iq4_byte_dot((w0 >> 16u) & 0xFFu, xb, 0u);
        dot += iq4_byte_dot((w0 >> 24u) & 0xFFu, xb, 1u);

        dot += iq4_byte_dot(w1 & 0xFFu, xb, 2u);
        dot += iq4_byte_dot((w1 >> 8u) & 0xFFu, xb, 3u);
        dot += iq4_byte_dot((w1 >> 16u) & 0xFFu, xb, 4u);
        dot += iq4_byte_dot((w1 >> 24u) & 0xFFu, xb, 5u);

        dot += iq4_byte_dot(w2 & 0xFFu, xb, 6u);
        dot += iq4_byte_dot((w2 >> 8u) & 0xFFu, xb, 7u);
        dot += iq4_byte_dot((w2 >> 16u) & 0xFFu, xb, 8u);
        dot += iq4_byte_dot((w2 >> 24u) & 0xFFu, xb, 9u);

        dot += iq4_byte_dot(w3 & 0xFFu, xb, 10u);
        dot += iq4_byte_dot((w3 >> 8u) & 0xFFu, xb, 11u);
        dot += iq4_byte_dot((w3 >> 16u) & 0xFFu, xb, 12u);
        dot += iq4_byte_dot((w3 >> 24u) & 0xFFu, xb, 13u);

        dot += iq4_byte_dot(w4 & 0xFFu, xb, 14u);
        dot += iq4_byte_dot((w4 >> 8u) & 0xFFu, xb, 15u);

        acc += d * dot;
        blk += 64u;
    }

    smem[tid] = acc;
    workgroupBarrier();

    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        out_buf[p.row_offset + r] = smem[0];
    }
}
