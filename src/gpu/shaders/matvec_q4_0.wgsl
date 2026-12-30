// GEMV Q4_0 (20 byte = 5 u32 trên mỗi khối 32 phần tử, nibble thấp 0..16, cao 16..32, trừ 8).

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

var<workgroup> smem: array<f32, 64>;

fn q4_byte_dot(byte_val: u32, xb: u32, off: u32) -> f32 {
    let lo = f32(i32(byte_val & 0x0Fu) - 8);
    let hi = f32(i32((byte_val >> 4u) & 0x0Fu) - 8);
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
        dot += q4_byte_dot((w0 >> 16u) & 0xFFu, xb, 0u);
        dot += q4_byte_dot((w0 >> 24u) & 0xFFu, xb, 1u);

        dot += q4_byte_dot(w1 & 0xFFu, xb, 2u);
        dot += q4_byte_dot((w1 >> 8u) & 0xFFu, xb, 3u);
        dot += q4_byte_dot((w1 >> 16u) & 0xFFu, xb, 4u);
        dot += q4_byte_dot((w1 >> 24u) & 0xFFu, xb, 5u);

        dot += q4_byte_dot(w2 & 0xFFu, xb, 6u);
        dot += q4_byte_dot((w2 >> 8u) & 0xFFu, xb, 7u);
        dot += q4_byte_dot((w2 >> 16u) & 0xFFu, xb, 8u);
        dot += q4_byte_dot((w2 >> 24u) & 0xFFu, xb, 9u);

        dot += q4_byte_dot(w3 & 0xFFu, xb, 10u);
        dot += q4_byte_dot((w3 >> 8u) & 0xFFu, xb, 11u);
        dot += q4_byte_dot((w3 >> 16u) & 0xFFu, xb, 12u);
        dot += q4_byte_dot((w3 >> 24u) & 0xFFu, xb, 13u);

        dot += q4_byte_dot(w4 & 0xFFu, xb, 14u);
        dot += q4_byte_dot((w4 >> 8u) & 0xFFu, xb, 15u);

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
