struct Params {
    w: u32, h: u32, d: u32, dim: u32,
    batch: u32, channels: u32, out_plane: u32, in_plane: u32,
    taps: u32, pad: u32, corners: u32, unused: u32,
}
@group(0) @binding(0) var<uniform> cfg: Params;
@group(0) @binding(1) var<storage, read> x: array<GridReal>;
@group(0) @binding(2) var<storage, read> grid: array<GridReal>;
@group(0) @binding(3) var<storage, read_write> dst: array<GridReal>;
// Both the sampling position and its local derivative follow the active
// reflection interval. Clipping gives zero slope even exactly on a border.
fn padded(value: GridReal, n: u32) -> vec2<GridReal> {
    var p = value;
    var slope:GridReal = 1.0;
    if (cfg.pad == 2u) {
        let width = GridReal(n - cfg.corners);
        if (width == 0.0) { return vec2<GridReal>(0.0); }
        let lo:GridReal = select(GridReal(-0.5), 0.0, cfg.corners == 1u);
        let distance = abs(value - lo);
        let turns = floor(distance / width);
        let t = distance - turns * width;
        let odd = (u32(turns) & 1u) != 0u;
        p = lo + select(t, width - t, odd);
        slope = select(GridReal(1.0), -1.0, (value < lo) != odd);
    }
    let hi = GridReal(n - 1u);
    if (cfg.pad != 0u && (p <= 0.0 || p >= hi)) {
        return vec2<GridReal>(clamp(p, 0.0, hi), 0.0);
    }
    return vec2<GridReal>(p, slope);
}

fn axis(i: u32, n: u32, backward: bool) -> vec2<GridReal> {
    let scale = 0.5 * GridReal(n - cfg.corners);
    let p = (grid[i] + 1.0) * scale - select(GridReal(0.5), 0.0, cfg.corners == 1u);
    // Bicubic applies padding to the integer neighbours, not the continuous position.
    if (cfg.taps == 4u) { return vec2<GridReal>(p, scale); }
    if (nonfinite(p)) {
        // Native CUDA maps invalid coordinates outside zero-padded images.
        // Border clipping maps NaN to zero, but its backward has no valid tap.
        if (cfg.pad == 2u && scale == 0.) { return vec2<GridReal>(0.); }
        let nan = is_nan(p);
        if (cfg.pad == 0u || (backward && (nan || cfg.pad == 2u))) {
            return vec2<GridReal>(-2., 0.);
        }
        return vec2<GridReal>(select(0., GridReal(n-1u), cfg.pad == 1u && p > 0.), 0.);
    }
    return padded(p, n) * vec2<GridReal>(1.0, scale);
}

struct Tap { index: u32, weight: GridReal, slope: GridReal }

fn tap(a: vec2<GridReal>, i: u32, n: u32) -> Tap {
    var p = floor(a.x) + GridReal(i);
    var weight:GridReal = 1.0;
    var slope:GridReal = 0.0;
    if (cfg.taps == 1u) {
        p = round(a.x);
    } else if (cfg.taps == 2u) {
        let t = a.x - floor(a.x);
        weight = select(1.0 - t, t, i == 1u);
        slope = select(-a.y, a.y, i == 1u);
    } else {
        if (nonfinite(a.x)) {
            if (cfg.pad == 0u) { return Tap(n, 0., 0.); }
            let nan = GridReal(bitcast<f32>(0x7fc00000u));
            return Tap(select(0u, n-1u, cfg.pad == 1u && a.x > 0.), nan, nan);
        }
        p = floor(a.x) + (GridReal(i) - 1.0);
        let delta = (a.x - floor(a.x)) - (GridReal(i) - 1.0);
        let t = abs(delta);
        // Keys cubic convolution with alpha = -0.75.
        if (t <= 1.0) {
            weight = 1.0 + (1.25 * t - 2.25) * t * t;
            slope = (3.75 * t - 4.5) * t;
        } else {
            weight = ((-0.75 * t + 3.75) * t - 6.0) * t + 3.0;
            slope = (-2.25 * t + 7.5) * t - 6.0;
        }
        slope *= sign(delta) * a.y;
        p = padded(p, n).x;
    }
    if (p < 0.0 || p >= GridReal(n)) { return Tap(n, 0.0, 0.0); }
    return Tap(u32(p), weight, slope);
}

fn depth(point: u32, i: u32, backward: bool) -> Tap {
    if (cfg.dim == 2u) { return Tap(0u, 1.0, 0.0); }
    return tap(axis(point * cfg.dim + 2u, cfg.d, backward), i, cfg.d);
}
