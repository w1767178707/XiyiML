// Channel opening and closing rates and their voltage derivatives, in m,h,n
// order. Wang–Buzsáki uses the same rate functions with offset voltages.
struct GateRates {
    open: R3, close: R3,
    dv_open: R3, dv_close: R3,
}

// x/expm1(x) and its derivative. A local series avoids cancellation near zero.
fn rate_and_slope(x: Real, e: Real) -> R2 {
    if abs(x) < EXPREL_LIMIT {
        let z = x * x;
        return R2(1.0 - 0.5*x + z*(1.0/12.0 - z*(1.0/720.0 - z/30240.0)),
                    -0.5 + x*(1.0/6.0 - z*(1.0/180.0 - z/5040.0)));
    }
    let m = e - 1.0;
    // Avoid squaring a large denominator at hyperpolarized voltages.
    let inv = 1.0/m;
    let ratio = x*inv;
    return R2(ratio,select(Real(0.0),(1.0-ratio*e)*inv,real_finite(e)));
}
fn inverse_exprel(x: Real) -> R2 { return rate_and_slope(x,real_exp(x)); }

fn gate_rates(v: Real, hh: bool) -> GateRates {
    // In F64 each exp is a range reduction and a polynomial. The HH
    // rates use three independent exponential scales instead of six.
    let close_m = 4.0*real_exp(-(v+select(Real(60.0),Real(65.0),hh))/18.0);
    var sodium: R2;
    var potassium: R2;
    var open_h: Real;
    var close_h: Real;
    var close_n: Real;
    if SOFTWARE_EXP && hh {
        let xm = -(v+40.0)/10.0;
        let xn = -(v+55.0)/10.0;
        let em = real_exp(xm);
        let a = real_exp(-(v+65.0)/80.0);
        let aa = a*a;
        sodium = rate_and_slope(xm,em)*R2(1.0,-0.1);
        // x_n = x_m - 1.5 and x_h = x_m + 0.5.
        potassium = rate_and_slope(xn,em*0.22313016014842983)*R2(0.1,-0.01);
        close_h = 1.0/(em*1.6487212707001282+1.0);
        open_h = 0.07*aa*aa;
        close_n = 0.125*a;
    } else {
        sodium = inverse_exprel(-(v+select(Real(35.0),Real(40.0),hh))/10.0)*R2(1.0,-0.1);
        open_h = 0.07*real_exp(-(v+select(Real(58.0),Real(65.0),hh))/20.0);
        close_h = 1.0/(real_exp(-(v+select(Real(28.0),Real(35.0),hh))/10.0)+1.0);
        potassium = inverse_exprel(-(v+select(Real(34.0),Real(55.0),hh))/10.0)*R2(0.1,-0.01);
        close_n = 0.125*real_exp(-(v+select(Real(44.0),Real(65.0),hh))/80.0);
    }
    return GateRates(
        R3(sodium.x,open_h,potassium.x),
        R3(close_m,close_h,close_n),
        R3(sodium.y,-0.05*open_h,potassium.y),
        R3(close_m*(-1.0/18.0),0.1*close_h*(1.0-close_h),close_n*(-1.0/80.0))
    );
}
