struct Config { len: u32, decay: f32, incoming: f32 }
@group(0) @binding(0) var<uniform> cfg: Config;
@group(0) @binding(1) var<storage, read> source: array<f32>;
@group(0) @binding(2) var<storage, read_write> average: array<f32>;

@compute @workgroup_size(256)
fn update(@builtin(global_invocation_id) tid: vec3u) {
    let i = tid.x + 65535u * 256u * tid.y;
    if i < cfg.len {
        average[i] = fma(cfg.decay, average[i], cfg.incoming * source[i]);
    }
}
