struct Params {
    count: u32, stride: u32, extent: u32, spatial: u32,
    cutoff: vec2u, scale: f32, alpha: f32, bias: f32, reverse: u32,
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
    let frame = i / (p.stride * p.extent) * p.stride + i % p.stride;
    let r = random_bits(advance(seed[0], frame / p.spatial + 1u));
    // Compare the same 53 bits as Rng::uniform, including probabilities near a boundary.
    let keep = r.y < p.cutoff.y || (r.y == p.cutoff.y && (r.x >> 11u) < p.cutoff.x);
    let value = x[i] * f32(keep);
    if p.reverse != 0u {
        y[i] = value * p.scale;
    } else {
        y[i] = (value + select(p.alpha, 0., keep)) * p.scale + p.bias;
    }
}
