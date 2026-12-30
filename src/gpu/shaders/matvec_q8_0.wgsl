// GEMV Q8_0 (36 byte = 9 u32 trên mỗi khối 32 phần tử, đệm 2 byte pad cuối).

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

fn i8_at(w: u32, b: u32) -> f32 {
    return f32(bitcast<i32>(w << ((3u - b) * 8u)) >> 24u);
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
    let row_words = nb * 9u;
    let row_base = r * row_words;

    var acc: f32 = 0.0;
    var pair = tid;
    let total_halves = nb * 2u;
    loop {
        if (pair >= total_halves) {
            break;
        }
        let blk = pair >> 1u;
        let half = pair & 1u;
        let bbase = row_base + blk * 9u;
        let w0 = w_buf[bbase];
        let d = unpack2x16float(w0).x;
        let xb = p.x_offset + (blk << 5u);

        var dot: f32 = 0.0;
        if (half == 0u) {
            let w1 = w_buf[bbase + 1u];
            let w2 = w_buf[bbase + 2u];
            let w3 = w_buf[bbase + 3u];
            let w4 = w_buf[bbase + 4u];
            dot += i8_at(w0, 2u) * x_buf[xb + 0u] + i8_at(w0, 3u) * x_buf[xb + 1u];
            dot += i8_at(w1, 0u) * x_buf[xb + 2u] + i8_at(w1, 1u) * x_buf[xb + 3u]
                 + i8_at(w1, 2u) * x_buf[xb + 4u] + i8_at(w1, 3u) * x_buf[xb + 5u];
            dot += i8_at(w2, 0u) * x_buf[xb + 6u] + i8_at(w2, 1u) * x_buf[xb + 7u]
                 + i8_at(w2, 2u) * x_buf[xb + 8u] + i8_at(w2, 3u) * x_buf[xb + 9u];
            dot += i8_at(w3, 0u) * x_buf[xb + 10u] + i8_at(w3, 1u) * x_buf[xb + 11u]
                 + i8_at(w3, 2u) * x_buf[xb + 12u] + i8_at(w3, 3u) * x_buf[xb + 13u];
            dot += i8_at(w4, 0u) * x_buf[xb + 14u] + i8_at(w4, 1u) * x_buf[xb + 15u];
        } else {
            let w4 = w_buf[bbase + 4u];
            let w5 = w_buf[bbase + 5u];
            let w6 = w_buf[bbase + 6u];
            let w7 = w_buf[bbase + 7u];
            let w8 = w_buf[bbase + 8u];
            dot += i8_at(w4, 2u) * x_buf[xb + 16u] + i8_at(w4, 3u) * x_buf[xb + 17u];
            dot += i8_at(w5, 0u) * x_buf[xb + 18u] + i8_at(w5, 1u) * x_buf[xb + 19u]
                 + i8_at(w5, 2u) * x_buf[xb + 20u] + i8_at(w5, 3u) * x_buf[xb + 21u];
            dot += i8_at(w6, 0u) * x_buf[xb + 22u] + i8_at(w6, 1u) * x_buf[xb + 23u]
                 + i8_at(w6, 2u) * x_buf[xb + 24u] + i8_at(w6, 3u) * x_buf[xb + 25u];
            dot += i8_at(w7, 0u) * x_buf[xb + 26u] + i8_at(w7, 1u) * x_buf[xb + 27u]
                 + i8_at(w7, 2u) * x_buf[xb + 28u] + i8_at(w7, 3u) * x_buf[xb + 29u];
            dot += i8_at(w8, 0u) * x_buf[xb + 30u] + i8_at(w8, 1u) * x_buf[xb + 31u];
        }
        acc += d * dot;
        pair += 64u;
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
