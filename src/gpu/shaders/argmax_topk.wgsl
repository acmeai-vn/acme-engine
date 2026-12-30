// Rút gọn logits[0..vocab] trên GPU về tối đa top_k <= 128 ứng viên (2 pass trong cùng ComputePass).
// Định dạng output mỗi ứng viên: 2 x u32 = (tok_id, bitcast<u32>(logit_val)).

struct Params {
    vocab: u32,
    top_k: u32,
    n_wg: u32,
    pad0: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> stage_buf: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<u32>;

const INVALID_IDX: u32 = 0xFFFFFFFFu;

var<workgroup> smem_val: array<f32, 256>;
var<workgroup> smem_idx: array<u32, 256>;

fn is_better(va: f32, ia: u32, vb: f32, ib: u32) -> bool {
    if (ia == INVALID_IDX) {
        return false;
    }
    if (ib == INVALID_IDX) {
        return true;
    }
    if (va > vb) {
        return true;
    }
    if (va == vb && ia < ib) {
        return true;
    }
    return false;
}

@compute @workgroup_size(256, 1, 1)
fn pass1(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let wg = wg_id.x;
    let base_idx = wg * 256u + tid;
    let stride = p.n_wg * 256u;
    var picked_mask: u32 = 0u;

    for (var r: u32 = 0u; r < p.top_k; r += 1u) {
        var best_val: f32 = 0.0;
        var best_idx: u32 = INVALID_IDX;
        var best_slot: u32 = 0u;

        var slot: u32 = 0u;
        var idx = base_idx;
        loop {
            if (idx >= p.vocab || slot >= 32u) {
                break;
            }
            if ((picked_mask & (1u << slot)) == 0u) {
                let v = logits[idx];
                if (v == v && is_better(v, idx, best_val, best_idx)) {
                    best_val = v;
                    best_idx = idx;
                    best_slot = slot;
                }
            }
            slot += 1u;
            idx += stride;
        }

        smem_val[tid] = best_val;
        smem_idx[tid] = best_idx;
        workgroupBarrier();

        for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
            if (tid < s) {
                let ov = smem_val[tid + s];
                let oi = smem_idx[tid + s];
                if (is_better(ov, oi, smem_val[tid], smem_idx[tid])) {
                    smem_val[tid] = ov;
                    smem_idx[tid] = oi;
                }
            }
            workgroupBarrier();
        }

        let win_idx = smem_idx[0];
        let win_val = smem_val[0];
        if (tid == 0u) {
            let dst = (wg * p.top_k + r) * 2u;
            stage_buf[dst] = win_idx;
            stage_buf[dst + 1u] = bitcast<u32>(win_val);
        }
        if (win_idx != INVALID_IDX && best_idx == win_idx) {
            picked_mask |= (1u << best_slot);
        }
        workgroupBarrier();
    }
}

@compute @workgroup_size(128, 1, 1)
fn pass2(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var head: u32 = 0u;

    for (var r: u32 = 0u; r < p.top_k; r += 1u) {
        var cand_idx: u32 = INVALID_IDX;
        var cand_val: f32 = 0.0;
        if (tid < p.n_wg && head < p.top_k) {
            let src = (tid * p.top_k + head) * 2u;
            cand_idx = stage_buf[src];
            cand_val = bitcast<f32>(stage_buf[src + 1u]);
        }

        smem_val[tid] = cand_val;
        smem_idx[tid] = cand_idx;
        workgroupBarrier();

        for (var s: u32 = 64u; s > 0u; s = s >> 1u) {
            if (tid < s) {
                let ov = smem_val[tid + s];
                let oi = smem_idx[tid + s];
                if (is_better(ov, oi, smem_val[tid], smem_idx[tid])) {
                    smem_val[tid] = ov;
                    smem_idx[tid] = oi;
                }
            }
            workgroupBarrier();
        }

        let win_idx = smem_idx[0];
        let win_val = smem_val[0];
        if (tid == 0u) {
            out_buf[r * 2u] = win_idx;
            out_buf[r * 2u + 1u] = bitcast<u32>(win_val);
        }
        if (win_idx != INVALID_IDX && cand_idx == win_idx) {
            head += 1u;
        }
        workgroupBarrier();
    }
}
