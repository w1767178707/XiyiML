struct Params {
    width: u32, k: u32, rows: u32, signed_gate: u32,
    split: f32, cap: f32, sequence: u32, backward: u32,
    pad0: u32, surrogate: u32, alpha: f32, pad1: u32,
    pad2: u32, beta: f32, terms: u32, pad3: u32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage,read> x: array<f32>;
@group(0) @binding(2) var<storage,read> coeff: array<f32>;
@group(0) @binding(3) var<storage,read> grad: array<f32>;
@group(0) @binding(4) var<storage,read_write> dst: array<f32>;

// Each lane owns a scalar drive. Differentiate along K in registers so
// the VJP needs neither a K-frame voltage tape nor a reverse dispatch.
@compute @workgroup_size(128)
fn decode(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x + id.y * 65535u * 128u;
    if i >= p.width { return; }
    var v = x[i];
    if p.sequence != 0u {
        for (var j=1u; j<p.k; j++) { v += x[i + j*p.width]; }
    }
    let size = p.rows * p.k;
    var row = 0u;
    var polarity = 1.;
    var dv = 1.;
    if p.signed_gate != 0u {
        polarity = sign(v);
        v = abs(v);
        if p.cap > 0. {
            dv = select(0., 1., v < p.cap);
            v = min(v, p.cap);
        }
        // The two sign factors in d(sign(x)*decode(abs(x)))/dx cancel
        // except at zero, where the derivative of abs is zero.
        if v == 0. { dv = 0.; }
        row = u32(v > p.split);
    } else {
        var hi = p.rows - 1u;
        while row < hi {
            let mid = (row + hi) / 2u;
            if coeff[3u*size + mid] < v { row = mid + 1u; }
            else { hi = mid; }
        }
    }
    var total = 0.;
    for (var j=0u; j<p.k; j++) {
        let offset = row*p.k + j;
        let theta = coeff[offset];
        let reset = coeff[size + offset];
        let amp = coeff[2u*size + offset];
        let fired = v >= theta;
        let index = i + j*p.width;
        if p.backward != 0u {
            let dz = surrogate_slope(v - theta) * dv;
            total += grad[select(i, index, p.sequence != 0u)] * amp * dz;
            dv -= reset * dz;
        } else {
            let emitted = select(0., amp, fired);
            if p.sequence != 0u { dst[index] = polarity * emitted; }
            else { total += emitted; }
        }
        if fired { v -= reset; }
    }
    if p.backward != 0u {
        let n = select(1u, p.k, p.sequence != 0u);
        for (var j=0u; j<n; j++) { dst[i + j*p.width] = total; }
    } else if p.sequence == 0u {
        dst[i] = polarity * total;
    }
}
