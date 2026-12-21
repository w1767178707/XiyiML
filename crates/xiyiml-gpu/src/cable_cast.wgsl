enable wgpu_f64;

// Narrow only after the complete time scan, including recurrent gradients.
@group(0) @binding(0) var<uniform> n: u32;
@group(0) @binding(1) var<storage,read> wide: array<f64>;
@group(0) @binding(2) var<storage,read_write> values: array<f32>;
@compute @workgroup_size(64)
fn narrow_result(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x + 65535u*64u*gid.y;
    if i<n { values[i] = f32(wide[i]); }
}
