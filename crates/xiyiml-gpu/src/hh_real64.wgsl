enable wgpu_f64;

alias Real = f64;
alias R2 = vec2<Real>;
alias R3 = vec3<Real>;
alias R4 = vec4<Real>;

const SOFTWARE_EXP = true;
// Keep truncation of x/expm1(x) near the precision of Real.
const EXPREL_LIMIT: Real = 0.05;
fn real_finite(x: Real) -> bool {
    return abs(x) <= 1.7976931348623157e308;
}

// Vulkan does not expose double-precision exp through GLSL.std.450.
// Reduce to |r|<=ln(2)/2 with a split ln(2). Degree 11 interpolation
// at the 12 Chebyshev roots on that interval has absolute error <5e-18
// before rounding. Evaluate even and odd coefficients independently.
fn real_exp(x: Real) -> Real {
    // Outside the binary64 range, even the residual polynomial can overflow.
    if x <= -746.0 { return 0.0; }
    if x >= 710.0 { return Real(bitcast<f32>(0x7f800000u)); }
    let n = round(x*1.4426950408889634);
    let r = (x-n*0.6931471803691238)-n*1.9082149292705877e-10;
    let z = r*r;
    var a = R2(2.763263963904103e-7,2.5110037605963777e-8);
    a = R2(2.4801485482328494e-5,2.755724091857897e-6)+z*a;
    a = R2(0.0013888888952314775,0.00019841269890047113)+z*a;
    a = R2(0.0416666666664881,0.008333333333319601)+z*a;
    a = R2(0.5000000000000019,0.1666666666666668)+z*a;
    return ldexp(1.0+r*(1.0+r*(a.x+r*a.y)),i32(n));
}
fn real_exp3(x: R3) -> R3 {
    return R3(real_exp(x.x),real_exp(x.y),real_exp(x.z));
}
fn relax(z: R3, decay: R3) -> R3 {
    let small = z*(1.0-z*(0.5-z*(1.0/6.0-z*(1.0/24.0-z/120.0))));
    return select(1.0-decay,small,z<R3(0.001));
}

// Binary64 represents every u32 topology index (including the root sentinel) exactly.
alias Word = f64;
fn index_of(x: Word) -> u32 { return u32(x); }
fn decode_real(x: Word) -> Real { return x; }
fn encode_real(x: Real) -> Word { return x; }
