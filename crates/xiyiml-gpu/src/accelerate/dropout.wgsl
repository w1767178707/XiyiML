struct Params {
    count: u32, stride: u32, extent: u32, spatial: u32,
    cutoff: vec2u, scale: f32, alpha: f32, bias: f32, mode: u32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> seed: array<vec2u>;
@group(0) @binding(2) var<storage, read_write> stream: array<vec2u>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;

@compute @workgroup_size(1)
fn reserve() {
    seed[0] = stream[0];
    stream[0] = advance(stream[0], p.count);
}

@compute @workgroup_size(256)
fn dropout(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x + id.y * 65535u * 256u;
    if i >= arrayLength(&x) { return; }
    var index: u32;
    if p.spatial == 0u {
        // [time, batch, channels] physically, [batch, time, channels] in the RNG stream.
        let row = i / p.stride;
        let steps = p.count / p.stride / p.extent;
        index = ((row % p.extent) * steps + row / p.extent) * p.stride + i % p.stride;
    } else {
        let frame = i / (p.stride * p.extent) * p.stride + i % p.stride;
        index = frame / p.spatial;
    }
    let r = random_bits(advance(seed[0], index + 1u));
    // Compare the same 53 bits as Rng::uniform, including probabilities near a boundary.
    let keep = r.y < p.cutoff.y || (r.y == p.cutoff.y && (r.x >> 11u) < p.cutoff.x);
    // Mode 2 writes the Jacobian diagonal for reuse in both HVP sweeps.
    let value = select(x[i], 1., p.mode == 2u) * f32(keep);
    if p.mode != 0u {
        y[i] = value * p.scale;
    } else {
        y[i] = (value + select(p.alpha, 0., keep)) * p.scale + p.bias;
    }
}
