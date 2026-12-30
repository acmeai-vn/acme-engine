// GEMV Q4_K (144 byte = 36 u32 trên mỗi siêu khối 256 phần tử, 0 byte đệm).
// Phân phối 16 luồng / siêu khối -> 4 siêu khối song song mỗi nhịp (toàn bộ 64 luồng hoạt động).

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
    let row_base = r * nb * 36u;
    let total_lanes = nb * 16u;

    var acc: f32 = 0.0;
    var lane_idx = tid;
    loop {
        if (lane_idx >= total_lanes) {
            break;
        }
        let blk = lane_idx >> 4u;
        let lane = lane_idx & 15u;
        let c = lane >> 2u;       // 0..4 (nhóm 64 pt)
        let sub = lane & 3u;      // 0..4 (cặp k = 2*sub, 2*sub+1)

        let bbase = row_base + blk * 36u;
        let dm = unpack2x16float(w_buf[bbase]);
        let d = dm.x;
        let dmin = dm.y;
        let s0 = w_buf[bbase + 1u];
        let s1 = w_buf[bbase + 2u];
        let s2 = w_buf[bbase + 3u];
        let sm_lo = q4_k_scale_min(s0, s1, s2, 2u * c);
        let sm_hi = q4_k_scale_min(s0, s1, s2, 2u * c + 1u);

        let x_group = p.x_offset + (blk << 8u) + (c << 6u) + (sub << 3u);
        let q_base = bbase + 4u + (c << 3u) + (sub << 1u);

        var q_lo_sum: f32 = 0.0;
        var x_lo_sum: f32 = 0.0;
        var q_hi_sum: f32 = 0.0;
        var x_hi_sum: f32 = 0.0;

        for (var u: u32 = 0u; u < 2u; u += 1u) {
            let qw = w_buf[q_base + u];
            let xo = x_group + (u << 2u);
            for (var b: u32 = 0u; b < 4u; b += 1u) {
                let qbyte = (qw >> (b * 8u)) & 0xFFu;
                let xv_lo = x_buf[xo + b];
                let xv_hi = x_buf[xo + 32u + b];
                q_lo_sum += f32(qbyte & 0x0Fu) * xv_lo;
                x_lo_sum += xv_lo;
                q_hi_sum += f32(qbyte >> 4u) * xv_hi;
                x_hi_sum += xv_hi;
            }
        }

        acc += d * (sm_lo.x * q_lo_sum + sm_hi.x * q_hi_sum)
             - dmin * (sm_lo.y * x_lo_sum + sm_hi.y * x_hi_sum);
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
