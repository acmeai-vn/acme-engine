// GEMV F16: mỗi word u32 giữ 2 f16 giải mã qua unpack2x16float.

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
    let words_per_row = (p.in_dim + 1u) >> 1u;
    let row_base = r * words_per_row;

    var acc: f32 = 0.0;
    var w = tid;
    loop {
        if (w >= words_per_row) {
            break;
        }
        let pair = unpack2x16float(w_buf[row_base + w]);
        let k = w << 1u;
        acc += pair.x * x_buf[p.x_offset + k];
        if (k + 1u < p.in_dim) {
            acc += pair.y * x_buf[p.x_offset + k + 1u];
        }
        w += 64u;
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
