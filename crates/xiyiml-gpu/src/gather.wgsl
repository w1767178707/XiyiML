struct Layout { width: u32, packed: u32, count: u32, outputs: u32 }
@group(0) @binding(0) var<uniform> cfg: Layout;
@group(0) @binding(1) var<storage,read> features: array<u32>;
@group(0) @binding(2) var<storage,read> labels: array<u32>;
@group(0) @binding(3) var<storage,read> indices: array<u32>;
@group(0) @binding(4) var<storage,read> lut: array<f32>;
@group(0) @binding(5) var<storage,read_write> x: array<f32>;
@group(0) @binding(6) var<storage,read_write> y: array<u32>;

fn sample_at(row:u32) -> u32 {
    if (cfg.packed & 2u) != 0u {return indices[0] + row;}
    return indices[row];
}

@compute @workgroup_size(256)
fn gather(@builtin(global_invocation_id) id:vec3u) {
    let i = id.x + id.y * 65535u * 256u;
    if cfg.outputs != 0u {
        let sample = i / cfg.outputs;
        if sample < cfg.count / cfg.width {
            y[i] = labels[sample_at(sample) * cfg.outputs + i % cfg.outputs];
        }
    }
    if i >= cfg.count { return; }
    let row = i / cfg.width;
    let col = i % cfg.width;
    let sample_id = sample_at(row);
    let pos = sample_id * cfg.width + col;
    if (cfg.packed & 1u) != 0u {
        let pixel = (features[pos / 4u] >> ((pos % 4u) * 8u)) & 255u;
        x[i] = lut[pixel];
    } else {
        x[i] = bitcast<f32>(features[pos]);
    }
    if cfg.outputs == 0u && col == 0u { y[row] = labels[sample_id]; }
}
