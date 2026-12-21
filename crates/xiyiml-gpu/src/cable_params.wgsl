struct Params {
    steps: u32, batch: u32, n: u32, s: u32,
    substeps: u32, solver: u32, readout: u32, flags: u32,
    dt: Real, threshold: Real, alpha: Real, cap: Real,
    g_na: Real, g_k: Real, g_leak: Real, rate_scale: Real,
    initial: R4,
    geometry: u32, iterations: u32, tolerance: Real, reserved: u32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> topology: array<Word>;
fn nan_value() -> Real { return Real(bitcast<f32>(0x7fc00000u)); }
fn finite(x: Real) -> bool {
    return real_finite(x);
}
fn coefficient(i: u32) -> Real { return decode_real(topology[i]); }
// Aitken relaxation estimates a scalar inverse slope from consecutive
// residuals. Only slow or oscillatory iterations need the correction.
// Convergence is always checked on the original, unrelaxed map.
fn damping(omega: Real, prev: Real, change: Real, cross: Real, norm2: Real) -> Real {
    if prev<=0.0 || change<0.25*prev || !(norm2>0.0) { return 1.0; }
    let a = -omega*cross/norm2;
    if !(a>0.0 && finite(a)) { return 0.5; }
    return clamp(a,0.015625,1.0);
}
