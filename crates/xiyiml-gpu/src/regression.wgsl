struct Params { n: u32, kind: u32, limit: f32, blocks: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> prediction: array<f32>;
@group(0) @binding(2) var<storage, read> targets: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<storage, read> aux: array<f32>;
var<workgroup> partial: array<f32, 128>;

fn penalty(d: f32) -> f32 {
    let a = abs(d);
    switch p.kind {
        case 0u: { return d * d; }
        case 1u: { return a; }
        case 2u: {
            if a < p.limit { return (0.5 * a) * a; }
            return p.limit * (a - 0.5 * p.limit);
        }
        default: {
            if a < p.limit { return (0.5 * a) * (a / p.limit); }
            return a - 0.5 * p.limit;
        }
    }
}

fn slope(d: f32) -> f32 {
    switch p.kind {
        case 0u: { return d; } // Include the factor of two in the reduction scale.
        case 1u: { return sign(d); }
        case 2u: { return clamp(d, -p.limit, p.limit); }
        default: { return clamp(d / p.limit, -1., 1.); }
    }
}

@compute @workgroup_size(128)
fn regression(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let block = id.x + 65535u * id.y;
    if block >= p.blocks { return; }
    var sum = 0.;
    for (var j = 0u; j < 2u; j++) {
        let i = block * 256u + lane + j * 128u;
        if i < p.n { sum += penalty(prediction[i] - targets[i]); }
    }
    partial[lane] = sum;
    for (var step = 64u; step > 0u; step >>= 1u) {
        workgroupBarrier();
        if lane < step { partial[lane] += partial[lane + step]; }
    }
    // The shared final reduction takes a mean, including a possible short block.
    if lane == 0u { output[block] = partial[0] * (f32(p.blocks) / f32(p.n)); }
}

@compute @workgroup_size(256)
fn regression_vjp(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let i = (id.x + 65535u * id.y) * 256u + lane;
    if i < p.n {
        let d = prediction[i] - targets[i];
        let factor = select(1.,2.,p.kind==0u) / f32(p.n);
        output[i] = (aux[0] * factor) * slope(d);
    }
}

// Only the overflow path scales individual terms before multiplication.
// Halving before subtraction also keeps opposite-sign finite inputs in range.
fn normalized(i: u32) -> f32 {
    let x = prediction[i];
    let y = targets[i];
    let a = abs(x - y);
    let inv = 1. / f32(p.n);
    if p.kind == 0u {
        let r = a * sqrt(inv);
        return r * r;
    }
    let scaled = abs(0.5*x - 0.5*y) * inv;
    if p.kind == 1u { return 2. * scaled; }
    if p.kind == 2u {
        if a < p.limit {
            let r = a * sqrt(0.5 * inv);
            return r * r;
        }
        return 2. * (p.limit * (scaled - (0.25*p.limit)*inv));
    }
    if a < p.limit { return scaled * (a / p.limit); }
    return 2. * (scaled - (0.25*p.limit)*inv);
}

var<workgroup> sums: array<f32, 256>;
fn total(lane: u32, sum: f32) -> f32 {
    sums[lane] = sum;
    for (var offset = 128u; offset > 0u; offset >>= 1u) {
        workgroupBarrier();
        if lane < offset { sums[lane] += sums[lane + offset]; }
    }
    return workgroupUniformLoad(&sums[0]);
}

@compute @workgroup_size(256)
fn regression_mean(@builtin(local_invocation_index) lane: u32) {
    var sum = 0.;
    for (var i = lane; i < p.blocks; i += 256u) { sum += aux[i]; }
    let raw = total(lane, sum);
    var result = raw / f32(p.blocks);
    // A non-finite sum may come from an individual square, a tile or the
    // final reduction. Retry in this dispatch without a host synchronization.
    if (bitcast<u32>(raw) & 0x7f800000u) == 0x7f800000u {
        sum = 0.;
        for (var i = lane; i < p.n; i += 256u) { sum += normalized(i); }
        result = total(lane, sum);
    }
    if lane == 0u { output[0] = result; }
}
