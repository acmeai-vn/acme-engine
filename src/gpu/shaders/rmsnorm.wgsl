// RMSNorm, fused residual+RMSNorm, và QK-norm trên GPU.
// mode = 0: out[r, :] = rmsnorm(x[r, :], weight[:], eps)
// mode = 1: res[r, :] += x[r, :]; out[r, :] = rmsnorm(res[r, :], weight[:], eps)
// mode = 2: out[r, :] = rmsnorm(out[r, :], weight[:], eps) (in-place per head cho QK-norm)

struct Params {
    rows: u32,
    dim: u32,
    mode: u32,
    eps: f32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> res_buf: array<f32>;
@group(0) @binding(3) var<storage, read> weight_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;

var<workgroup> smem: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let r = wg_id.x;
    if (r >= p.rows) {
        return;
    }
    let tid = lid.x;
    let mode_kind = p.mode & 3u;
    let packed_heads = p.mode >> 2u;
    var dim = p.dim;
    var base = r * dim;
    if (packed_heads > 0u) {
        let heads_per_tok = packed_heads & 0x3FFFu;
        let base_off = p.mode >> 16u;
        dim = p.dim & 0xFFFFu;
        let tok_stride = p.dim >> 16u;
        let tok = r / heads_per_tok;
        let h = r % heads_per_tok;
        base = tok * tok_stride + base_off + h * dim;
    }

    var ss: f32 = 0.0;
    var i = tid;
    loop {
        if (i >= dim) {
            break;
        }
        var v: f32;
        if (mode_kind == 1u) {
            v = res_buf[base + i] + x_buf[base + i];
            res_buf[base + i] = v;
        } else if (mode_kind == 2u) {
            v = out_buf[base + i];
        } else {
            v = x_buf[base + i];
        }
        ss += v * v;
        i += 64u;
    }
    smem[tid] = ss;
    workgroupBarrier();

    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            smem[tid] += smem[tid + s];
        }
        workgroupBarrier();
    }

    let inv_rms = inverseSqrt(smem[0] / f32(dim) + p.eps);
    i = tid;
    loop {
        if (i >= dim) {
            break;
        }
        var v: f32;
        if (mode_kind == 1u) {
            v = res_buf[base + i];
        } else if (mode_kind == 2u) {
            v = out_buf[base + i];
        } else {
            v = x_buf[base + i];
        }
        out_buf[base + i] = v * inv_rms * weight_buf[i];
        i += 64u;
    }
}
