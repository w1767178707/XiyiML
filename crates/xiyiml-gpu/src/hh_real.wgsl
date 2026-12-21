alias Real = f32;
alias R2 = vec2f;
alias R3 = vec3f;
alias R4 = vec4f;
const SOFTWARE_EXP = false;
// Keep truncation of x/expm1(x) near the precision of Real.
const EXPREL_LIMIT: Real = 0.25;
fn real_finite(x: Real) -> bool {
    return (bitcast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}
fn real_exp(x: Real) -> Real { return exp(x); }
fn real_exp3(x: R3) -> R3 { return exp(x); }
fn relax(z: R3, decay: R3) -> R3 {
    // The first omitted term in -expm1(-z) is below 2.5e-10 for z<1/32.
    let small = z*(1.0-z*(0.5-z*(1.0/6.0-z/24.0)));
    return select(1.0-decay,small,z<R3(0.03125));
}

alias Word = u32;
fn index_of(x: Word) -> u32 { return x; }
fn decode_real(x: Word) -> Real { return bitcast<Real>(x); }
fn encode_real(x: Real) -> Word { return bitcast<Word>(x); }
