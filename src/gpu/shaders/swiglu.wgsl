// SwiGLU tại chỗ: gate[i] = silu(gate[i]) * up[i].
// Khi p.pad0 > 0 (ffn_len), up chứa cặp [gate_row, up_row] xen kẽ stride 2*ffn_len, ghi ra gate[i].

struct Params {
    len: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.len) {
        return;
    }
    if (p.pad0 > 0u) {
        let tok = i / p.pad0;
        let col = i % p.pad0;
        let base = tok * (p.pad0 << 1u) + col;
        let g = up[base];
        let u = up[base + p.pad0];
        let silu = g / (1.0 + exp(-g));
        gate[i] = silu * u;
    } else {
        let g = gate[i];
        let silu = g / (1.0 + exp(-g));
        gate[i] = silu * up[i];
    }
}
