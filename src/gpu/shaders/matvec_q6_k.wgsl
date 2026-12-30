// GEMV Q6_K (212 byte = 53 u32 trên mỗi siêu khối 256 phần tử, 2 byte pad cuối).
// Phân phối 16 luồng / siêu khối: n_idx ∈ 0..2, group_l ∈ 0..8 (4 phần tử l liên tiếp).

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
    let nb = p.in_dim >> 8u;
    let row_base = r * nb * 53u;
    let total_lanes = nb * 16u;

    var acc: f32 = 0.0;
    var lane_idx = tid;
    loop {
        if (lane_idx >= total_lanes) {
            break;
        }
        let blk = lane_idx >> 4u;
        let lane = lane_idx & 15u;
        let n_idx = lane >> 3u;     // 0 hoặc 1
        let grp = lane & 7u;        // 0..8 -> 4 giá trị l = grp*4 + b
        let is_idx = grp >> 2u;     // l / 16 (0 khi grp < 4, 1 khi grp >= 4)

        let bbase = row_base + blk * 53u;
        let d = unpack2x16float(w_buf[bbase + 52u]).x;

        let ql_lo_w = w_buf[bbase + n_idx * 16u + grp];
        let ql_hi_w = w_buf[bbase + n_idx * 16u + 8u + grp];
        let qh_w = w_buf[bbase + 32u + n_idx * 8u + grp];
        let sc_w0 = w_buf[bbase + 48u + n_idx * 2u];
        let sc_w1 = w_buf[bbase + 48u + n_idx * 2u + 1u];

        let sc0 = i8_at(sc_w0, is_idx);
        let sc2 = i8_at(sc_w0, is_idx + 2u);
        let sc4 = i8_at(sc_w1, is_idx);
        let sc6 = i8_at(sc_w1, is_idx + 2u);

        let y_base = p.x_offset + (blk << 8u) + (n_idx << 7u) + (grp << 2u);
        var sum_blk: f32 = 0.0;
        for (var b: u32 = 0u; b < 4u; b += 1u) {
            let sh = b * 8u;
            let ql_lo = (ql_lo_w >> sh) & 0xFFu;
            let ql_hi = (ql_hi_w >> sh) & 0xFFu;
            let qh_b = (qh_w >> sh) & 0xFFu;

            let q1 = f32(i32((ql_lo & 0x0Fu) | ((qh_b & 3u) << 4u)) - 32);
            let q2 = f32(i32((ql_hi & 0x0Fu) | (((qh_b >> 2u) & 3u) << 4u)) - 32);
            let q3 = f32(i32((ql_lo >> 4u) | (((qh_b >> 4u) & 3u) << 4u)) - 32);
            let q4 = f32(i32((ql_hi >> 4u) | (((qh_b >> 6u) & 3u) << 4u)) - 32);

            let yo = y_base + b;
            sum_blk += sc0 * q1 * x_buf[yo]
                     + sc2 * q2 * x_buf[yo + 32u]
                     + sc4 * q3 * x_buf[yo + 64u]
                     + sc6 * q4 * x_buf[yo + 96u];
        }
        acc += d * sum_blk;
        lane_idx += 64u;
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
