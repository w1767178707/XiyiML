struct Params { rows: u32, cols: u32, lr: f32, pad: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> gradient: array<f32>;
@group(0) @binding(2) var<storage, read_write> bias: array<f32>;

@compute @workgroup_size(128)
fn bias_sgd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x + gid.y * 65535u * 128u;
    if col >= p.cols { return; }
    var sum = 0.0;
    for (var i = col; i < p.rows*p.cols; i += p.cols) { sum += gradient[i]; }
    if p.lr > 0.0 { bias[col] -= p.lr * sum; }
    else { bias[col] = sum; }
}
