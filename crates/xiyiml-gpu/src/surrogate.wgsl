fn sigmoid_slope(z: f32) -> f32 {
    let e = exp(-abs(p.alpha * z));
    return p.alpha * e / ((1.0 + e) * (1.0 + e));
}

fn surrogate_slope(z: f32) -> f32 {
    let a = p.alpha;
    let r = abs(z);
    switch p.surrogate {
        case 0u: { return sigmoid_slope(z); }
        case 1u: {
            let t = z * a * 1.5707963267948966;
            return (0.5 * a) / (1.0 + t * t);
        }
        case 2u: { return 1.0; }
        case 3u: { return a / ((1.0 + r) * (1.0 + r)); }
        case 4u: { return select(0.0, a, r < 0.5 / a); }
        case 5u: {
            if r > 0.5 { return 0.0; }
            let e = exp(-2.0 * a * r);
            return p.beta * (4.0 * e / ((1.0 + e) * (1.0 + e)));
        }
        case 6u: { return a * max(0.0, 1.0 - a * r); }
        case 7u: { return 0.5 * a * exp(-a * r); }
        case 8u: {
            let t = 1.0 + a * r;
            return 0.5 * a / (t * t);
        }
        case 9u: { return a / (1.0 + a * r); }
        case 10u: {
            let t = a * r;
            return a * 0.5641895835477563 * exp(-t * t);
        }
        case 11u: { return select(p.beta, 1.0 / a, r < a); }
        case 18u: { return select(p.beta, 0.5 / a, r < a); }
        case 12u: {
            var sum:f32 = 0.0;
            for (var j = 0u; j < p.terms; j++) {
                sum += cos((2.0 * f32(j) + 1.0) * a * z);
            }
            return sum * p.beta;
        }
        case 13u: {
            if z < 0.0 { return sigmoid_slope(z); }
            return p.beta / (1.0 + z);
        }
        case 14u: { return pow(1.0 + p.beta * r, -a); }
        case 15u: { return select(a, p.beta, z >= 0.0); }
        case 16u: {
            if r == 0.0 { return a; }
            return min(1.0 / r, a);
        }
        default: {
            if z <= 0.0 { return a; }
            if z > 1.0 { return 1.0 / z; }
            return 1.0;
        }
    }
}
