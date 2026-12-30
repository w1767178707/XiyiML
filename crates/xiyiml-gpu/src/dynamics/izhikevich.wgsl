// Preserve the unrounded RK stages and reset on adapters with shaderFloat64.
// Both variants keep FP32 storage and saved history. Only the in-register
// solver and adjoint change precision.
alias IzhPair = vec2<IzhReal>;
struct IzhStages {
    next: vec2f,
    voltage: IzhReal,
    fired: bool,
    // The only varying entry in the two-by-two Jacobian is 0.08*v+5.
    voltages: vec4<IzhReal>,
}

fn izh_rhs(x: IzhPair, current: IzhReal, a: IzhReal, b: IzhReal) -> IzhPair {
    let v = x.x;
    return IzhPair(v*v*0.04+v*5.0+140.0-x.y+current,(v*b-x.y)*a);
}

fn izh_adjoint(v: IzhReal, k: IzhPair, a: IzhReal, b: IzhReal) -> IzhPair {
    return IzhPair((0.08*v+5.0)*k.x+a*b*k.y,-k.x-a*k.y);
}

fn izh_integrate(state_in: vec2f, drive: f32) -> IzhStages {
    let x = IzhPair(state_in);
    let current = IzhReal(drive);
    let dt = IzhReal(p.dt)+IzhReal(p.f);
    let a = IzhReal(p.a)+IzhReal(p.g);
    let b = IzhReal(p.b)+IzhReal(p.h);
    let c = IzhReal(p.c)+IzhReal(p.j);
    let d = IzhReal(p.d)+IzhReal(p.k);
    let threshold = IzhReal(p.threshold)+IzhReal(p.l);
    var s: IzhStages;
    var y: IzhPair;
    let k1 = izh_rhs(x,current,a,b);
    s.voltages.x = x.x;
    if solver == 0u {
        y = x+k1*dt;
        if p.e != 0.0 { y.y = x.y+(y.x*b-x.y)*(dt*a); }
    } else {
        let x2 = x+k1*(dt*0.5);
        let k2 = izh_rhs(x2,current,a,b);
        s.voltages.y = x2.x;
        if solver == 1u {
            y = x+k2*dt;
        } else {
            let x3 = x+k2*(dt*0.5);
            let k3 = izh_rhs(x3,current,a,b);
            let x4 = x+k3*dt;
            let k4 = izh_rhs(x4,current,a,b);
            s.voltages.z = x3.x;
            s.voltages.w = x4.x;
            y = x+(k1+k2*2.0+k3*2.0+k4)*(dt/6.0);
        }
    }
    s.voltage = y.x;
    s.fired = y.x>=threshold;
    if s.fired {
        if p.soft != 0u { y.x -= threshold-c; }
        else { y.x = c; }
        y.y += d;
    }
    s.next = vec2f(y);
    return s;
}

fn izh_slope(z: IzhReal) -> IzhReal {
    if p.surrogate == 1u {
        let alpha = IzhReal(p.alpha)+IzhReal(p.initial.z);
        let t = z*alpha*1.5707963267948966;
        return (0.5*alpha)/(1.0+t*t);
    }
    return IzhReal(surrogate_slope(f32(z)));
}

// Return the two state adjoints followed by the input adjoint.
fn izh_pullback(v: vec4<IzhReal>, q: IzhPair) -> vec3<IzhReal> {
    let dt = IzhReal(p.dt)+IzhReal(p.f);
    let a = IzhReal(p.a)+IzhReal(p.g);
    let b = IzhReal(p.b)+IzhReal(p.h);
    if solver == 0u {
        var prior = q;
        var k = q*dt;
        if p.e != 0.0 {
            // Recovery uses the updated voltage for this Euler variant.
            prior.x += q.y*a*dt*b;
            prior.y *= 1.0-a*dt;
            k = IzhPair(prior.x*dt,0.0);
        }
        return vec3<IzhReal>(prior+izh_adjoint(v.x,k,a,b),k.x);
    }
    if solver == 1u {
        let k2 = q*dt;
        let u2 = izh_adjoint(v.y,k2,a,b);
        let k1 = u2*(dt*0.5);
        return vec3<IzhReal>(q+u2+izh_adjoint(v.x,k1,a,b),k1.x+k2.x);
    }
    let k4 = q*(dt/6.0);
    let u4 = izh_adjoint(v.w,k4,a,b);
    let k3 = 2.0*k4+u4*dt;
    let u3 = izh_adjoint(v.z,k3,a,b);
    let k2 = 2.0*k4+u3*(dt*0.5);
    let u2 = izh_adjoint(v.y,k2,a,b);
    let k1 = k4+u2*(dt*0.5);
    return vec3<IzhReal>(q+u4+u3+u2+izh_adjoint(v.x,k1,a,b),k1.x+k2.x+k3.x+k4.x);
}

fn izh_reverse(i: u32) {
    let threshold = IzhReal(p.threshold)+IzhReal(p.l);
    let c = IzhReal(p.c)+IzhReal(p.j);
    let d = IzhReal(p.d)+IzhReal(p.k);
    var q = IzhPair(0.0);
    if p.has_final != 0u && p.output_kind == 2u {
        q = IzhPair(vec2f(final_seed[i],final_seed[p.width+i]));
    }
    for (var t = p.steps; t>0u; t--) {
        let j = (t-1u)*p.width+i;
        if p.has_final != 0u && p.output_kind == 3u {
            q += IzhPair(vec2f(final_seed[j],final_seed[p.steps*p.width+j]));
        }
        var dy: IzhReal;
        if p.rate != 0u { dy = IzhReal(source[i])/IzhReal(p.steps); }
        else { dy = IzhReal(source[j]); }
        var dx = IzhReal(0.0);
        for (var sub = p.substeps; sub>0u; sub--) {
            let step = (t-1u)*p.substeps+(sub-1u);
            let s = izh_integrate(read_state(step,i).xy,currents[j]);
            var event_grad = dy;
            if p.detach_reset == 0u {
                let dv = c-select(s.voltage,threshold,p.soft!=0u);
                event_grad += q.x*dv+q.y*d;
            }
            if p.soft == 0u && s.fired { q.x = 0.0; }
            q.x += event_grad*izh_slope(s.voltage-threshold);
            let back = izh_pullback(s.voltages,q);
            q = back.xy;
            dx += back.z;
        }
        output[j] = f32(dx);
    }
    write_state(i,p.width,vec4f(vec2f(q),0.0,0.0));
}
