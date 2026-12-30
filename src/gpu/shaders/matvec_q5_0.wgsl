// GEMV Q5_0 (24 byte = 6 u32 / khoi 32 pt: d:f16[2B] + qh:u32[4B] + qs[16B] + pad[2B]).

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

fn q5_byte_dot(byte_val: u32, qh: u32, xb: u32, off: u32) -> f32 {
    let h0 = ((qh >> off) & 1u) << 4u;
    let h1 = ((qh >> (off + 16u)) & 1u) << 4u;
    let lo = f32(i32((byte_val & 0x0Fu) | h0) - 16);
    let hi = f32(i32(((byte_val >> 4u) & 0x0Fu) | h1) - 16);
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
    let row_base = r * nb * 6u;

    var acc: f32 = 0.0;
    var blk = tid;
    loop {
        if (blk >= nb) {
            break;
        }
        let bbase = row_base + blk * 6u;
        let d = unpack2x16float(w_buf[bbase]).x;
        let qh = (w_buf[bbase] >> 16u) | (w_buf[bbase + 1u] << 16u);
        let xb = p.x_offset + (blk << 5u);

        var dot: f32 = 0.0;
        for (var qi: u32 = 0u; qi < 4u; qi += 1u) {
            let qw = (w_buf[bbase + 1u + qi] >> 16u) | (w_buf[bbase + 2u + qi] << 16u);
            let off = qi << 2u;
            dot += q5_byte_dot(qw & 0xFFu, qh, xb, off);
            dot += q5_byte_dot((qw >> 8u) & 0xFFu, qh, xb, off + 1u);
            dot += q5_byte_dot((qw >> 16u) & 0xFFu, qh, xb, off + 2u);
            dot += q5_byte_dot((qw >> 24u) & 0xFFu, qh, xb, off + 3u);
        }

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
