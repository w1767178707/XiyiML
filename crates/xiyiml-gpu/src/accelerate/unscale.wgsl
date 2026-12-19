struct Config { len: u32, scale: f32 }
@group(0) @binding(0) var<uniform> p: Config;
@group(0) @binding(1) var<storage, read> loss: array<f32>;
@group(0) @binding(2) var<storage, read> gradient: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<storage, read_write> failed: atomic<u32>;

fn nonfinite(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u;
}

@compute @workgroup_size(256)
fn unscale(@builtin(global_invocation_id) tid: vec3u) {
    let i = tid.x + 65535u * 256u * tid.y;
    if i >= p.len { return; }
    let g = gradient[i] / p.scale;
    output[i] = g;
    if nonfinite(g) || (i == 0u && nonfinite(loss[0])) {
        atomicStore(&failed, 0x3f800000u);
    }
}
