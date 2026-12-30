alias GridReal = f32;
@group(0) @binding(4) var<storage, read> dy: array<f32>;
@group(0) @binding(5) var<storage, read_write> dx: array<atomic<u32>>;

fn nonfinite(v: f32) -> bool {
    return (bitcast<u32>(v) & 0x7fffffffu) >= 0x7f800000u;
}

fn is_nan(v:f32)->bool{ return (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u; }
@compute @workgroup_size(128)
fn grid_sample(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 65535u * 128u;
    if (i >= cfg.batch * cfg.channels * cfg.out_plane) { return; }
    let plane = i / cfg.out_plane;
    let point = plane / cfg.channels * cfg.out_plane + i % cfg.out_plane;
    let ax = axis(point * cfg.dim, cfg.w, false);
    let ay = axis(point * cfg.dim + 1u, cfg.h, false);
    if (cfg.taps == 4u && (nonfinite(ax.x) || nonfinite(ay.x))) {
        dst[i] = bitcast<f32>(0x7fc00000u);
        return;
    }
    var sum = 0.0;
    for (var k = 0u; k < select(1u, cfg.taps, cfg.dim == 3u); k++) {
        let z = depth(point, k, false);
        if (z.index >= cfg.d) { continue; }
        for (var j = 0u; j < cfg.taps; j++) {
            let b = tap(ay, j, cfg.h);
            if (b.index >= cfg.h) { continue; }
            for (var l = 0u; l < cfg.taps; l++) {
                let a = tap(ax, l, cfg.w);
                if (a.index >= cfg.w) { continue; }
                let pos = (z.index * cfg.h + b.index) * cfg.w + a.index;
                sum += x[plane * cfg.in_plane + pos] * a.weight * b.weight * z.weight;
            }
        }
    }
    dst[i] = sum;
}

fn add_gradient(index: u32, value: f32) {
    if (value == 0.0) { return; }
    var old = atomicLoad(&dx[index]);
    loop {
        let next = bitcast<u32>(bitcast<f32>(old) + value);
        let result = atomicCompareExchangeWeak(&dx[index], old, next);
        if (result.exchanged) { break; }
        old = result.old_value;
    }
}

// One thread owns all coordinate derivatives for a point. Only image
// contributions from overlapping neighbourhoods need atomics.
@compute @workgroup_size(128)
fn grid_vjp(@builtin(global_invocation_id) id: vec3<u32>) {
    let point = id.x + id.y * 65535u * 128u;
    if (point >= cfg.batch * cfg.out_plane) { return; }
    let first = point / cfg.out_plane * cfg.channels;
    let ax = axis(point * cfg.dim, cfg.w, true);
    let ay = axis(point * cfg.dim + 1u, cfg.h, true);
    var grad = vec3<f32>(0.0);
    for (var k = 0u; k < select(1u, cfg.taps, cfg.dim == 3u); k++) {
        let z = depth(point, k, true);
        if (z.index >= cfg.d) { continue; }
        for (var j = 0u; j < cfg.taps; j++) {
            let b = tap(ay, j, cfg.h);
            if (b.index >= cfg.h) { continue; }
            for (var l = 0u; l < cfg.taps; l++) {
                let a = tap(ax, l, cfg.w);
                if (a.index >= cfg.w) { continue; }
                let pos = (z.index * cfg.h + b.index) * cfg.w + a.index;
                let weight = a.weight * b.weight * z.weight;
                let slopes = vec3<f32>(a.slope * b.weight * z.weight,
                    a.weight * b.slope * z.weight, a.weight * b.weight * z.slope);
                for (var c = first; c < first + cfg.channels; c++) {
                    let idx = c * cfg.in_plane + pos;
                    let g = dy[c * cfg.out_plane + point % cfg.out_plane];
                    add_gradient(idx, weight * g);
                    if (cfg.taps != 1u) { grad += slopes * (g * x[idx]); }
                }
            }
        }
    }
    if (cfg.taps == 4u && (nonfinite(ax.x) || nonfinite(ay.x))) {
        grad = vec3<f32>(bitcast<f32>(0x7fc00000u));
    }
    for (var j = 0u; j < cfg.dim; j++) { dst[point * cfg.dim + j] = grad[j]; }
}
