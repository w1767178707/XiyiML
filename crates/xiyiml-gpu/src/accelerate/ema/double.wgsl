enable wgpu_f64;

struct Config {
    len: u32,
    averaged_len: u32,
    decay: f64,
    incoming: f64,
    padding: f64,
}
@group(0) @binding(0) var<uniform> cfg: Config;
@group(0) @binding(1) var<storage, read> source: array<f64>;
@group(0) @binding(2) var<storage, read_write> average: array<f64>;

@compute @workgroup_size(256)
fn update(@builtin(global_invocation_id) tid: vec3<u32>) {
    let i = tid.x + 65535u * 256u * tid.y;
    if i >= cfg.len { return; }
    if i >= cfg.averaged_len {
        // A packed running-state buffer ends in two base-2^32 counter digits.
        average[i] = source[i];
    } else if cfg.decay < 1.0 {
        average[i] = cfg.decay * average[i] + cfg.incoming * source[i];
    }
}
