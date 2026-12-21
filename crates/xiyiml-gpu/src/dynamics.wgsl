struct Params {
    steps: u32, width: u32, substeps: u32, _solver: u32,
    has_state: u32, has_final: u32, rate: u32, output_kind: u32,
    dt: f32, surrogate: u32, alpha: f32, detach_reset: u32,
    threshold: f32, beta: f32, terms: u32, soft: u32,
    initial: vec4f,
    cap: f32, a: f32, b: f32, c: f32,
    d: f32, e: f32, f: f32, g: f32,
    h: f32, j: f32, k: f32, l: f32,
}
override model: u32;
override solver: u32;
// 0 = fixed coefficients, 1 = learn HH with spikes, 2 = learn HH with voltage.
override hh_mode: u32;
override hh_checkpoint: u32;

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> currents: array<f32>;
// The backward pass binds spike seeds and input/initial gradients in these slots.
@group(0) @binding(2) var<storage, read> source: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<storage, read_write> state: array<f32>;
@group(0) @binding(5) var<storage, read_write> history: array<f32>;
@group(0) @binding(6) var<storage, read> log_gains: array<f32>;
@group(0) @binding(7) var<storage, read> final_seed: array<f32>;
@group(0) @binding(8) var<storage, read_write> grad_log_gains: array<f32>;

fn train_channels() -> bool {
    return model == 5u && hh_mode != 0u;
}

fn conductances() -> vec3f {
    let base = vec3f(p.a,p.b,p.c);
    if !train_channels() { return base; }
    let z = vec3f(log_gains[0],log_gains[1],log_gains[2]);
    let g = base*exp(z);
    let mask = vec3u(0x7f800000u);
    if any((bitcast<vec3u>(z) & mask) == mask) || any((bitcast<vec3u>(g) & mask) == mask) {
        return vec3f(bitcast<f32>(0x7fc00000u));
    }
    return g;
}

fn nstate() -> u32 {
    if model == 5u { return 4u; }
    if model == 3u || model == 6u || model == 7u || model == 9u { return 3u; }
    return 2u;
}

struct Derivative {
    value: vec4f,
    adjoint: mat4x4f,
    // Derivative of the total inward current w.r.t. the three log gains.
    channel: vec3f,
}

fn derivative(v: f32, w: f32, dv: vec2f, dw: vec2f) -> Derivative {
    var r: Derivative;
    r.value = vec4f(v,w,0.0,0.0);
    r.adjoint[0] = vec4f(dv,0.0,0.0);
    r.adjoint[1] = vec4f(dw,0.0,0.0);
    return r;
}

fn gate(r: GateRates, k: u32, variable: f32) -> vec3f {
    let change = vec2f(r.open[k],r.dv_open[k]);
    let decay = vec2f(r.close[k],r.dv_close[k]);
    return vec3f((change*(1.0-variable) - decay*variable)*p.g, -(change.x+decay.x)*p.g);
}

fn ionic(x: vec4f, current: f32, g: vec3f) -> Derivative {
    let hh = model == 5u;
    let v = x.x;
    let h = select(x.y,x.z,hh);
    let n = select(x.z,x.w,hh);
    let rates = gate_rates(v,hh);
    let sum_m = rates.open.x + rates.close.x;
    let m = select(rates.open.x/sum_m,x.y,hh);
    let dm = gate(rates,0u,m);
    let dh = gate(rates,1u,h);
    let dn = gate(rates,2u,n);
    let g_na = m*m*m*h*g.x;
    let g_k = n*n*n*n*g.y;
    let currents_out = vec3f(g_na*(v-p.d),g_k*(v-p.e),(v-p.f)*g.z);
    let dv = (current-currents_out.x-currents_out.y-currents_out.z)/p.cap;
    let jv = -(g_na+g_k+g.z)/p.cap;
    let jm = -3.0*m*m*h*g.x*(v-p.d)/p.cap;
    let jh = -m*m*m*g.x*(v-p.d)/p.cap;
    let jn = -4.0*n*n*n*g.y*(v-p.e)/p.cap;
    var r: Derivative;
    if hh {
        r.channel = -currents_out;
        r.value = vec4f(dv,dm.x,dh.x,dn.x);
        r.adjoint[0] = vec4f(jv,jm,jh,jn);
        r.adjoint[1] = vec4f(dm.y,dm.z,0.0,0.0);
        r.adjoint[2] = vec4f(dh.y,0.0,dh.z,0.0);
        r.adjoint[3] = vec4f(dn.y,0.0,0.0,dn.z);
    } else {
        let dm_inf = (rates.dv_open.x - m*(rates.dv_open.x+rates.dv_close.x)) / sum_m;
        r.value = vec4f(dv,dh.x,dn.x,0.0);
        r.adjoint[0] = vec4f(jv+jm*dm_inf,jh,jn,0.0);
        r.adjoint[1] = vec4f(dh.y,dh.z,0.0,0.0);
        r.adjoint[2] = vec4f(dn.y,0.0,dn.z,0.0);
    }
    return r;
}

fn ml_gate(z: f32, scale: f32, channel: f32, rate: f32) -> vec3f {
    let t = tanh(z);
    let gap = (t+1.0)*0.5-channel;
    let c = cosh(z*0.5);
    let dc = sinh(z*0.5)*0.5;
    return vec3f(gap*c*rate,(0.5*(1.0-t*t)*c+gap*dc)*rate/scale,-c*rate);
}

fn morris_lecar(x: vec4f, current: f32) -> Derivative {
    let v = x.x;
    let full = model == 9u;
    let z = (v-p.g)/p.h;
    let t = tanh(z);
    let m = select(0.5*(t+1.0),x.y,full);
    let n = select(x.y,x.z,full);
    let dn = ml_gate((v-p.j)/p.k,p.k,n,p.l);
    let dv = (current-m*p.a*(v-p.d)-n*p.b*(v-p.e)-(v-p.f)*p.c)/p.cap;
    let jv = -(m*p.a+n*p.b+p.c)/p.cap;
    let jm = -p.a*(v-p.d)/p.cap;
    let jn = -p.b*(v-p.e)/p.cap;
    if !full {
        return derivative(dv,dn.x,vec2f(jv+jm*0.5*(1.0-t*t)/p.h,jn),dn.yz);
    }
    let dm = ml_gate(z,p.h,m,p.initial.w);
    var r: Derivative;
    r.value = vec4f(dv,dm.x,dn.x,0.0);
    r.adjoint[0] = vec4f(jv,jm,jn,0.0);
    r.adjoint[1] = vec4f(dm.y,dm.z,0.0,0.0);
    r.adjoint[2] = vec4f(dn.y,0.0,dn.z,0.0);
    return r;
}

// Columns of adjoint are gradients of individual RHS components.
fn rhs(x: vec4f, current: f32, g: vec3f) -> Derivative {
    let v = x.x;
    let w = x.y;
    if model == 0u {
        let u = min(v,p.threshold);
        let enabled = select(1.0,0.0,v>p.threshold);
        let activation = exp((u-p.c)/p.d)*(p.a*p.d);
        let dv = (current-(u-p.b)*p.a+activation-w)/p.cap;
        return derivative(dv,((u-p.b)*p.f-w)/p.e,
                          vec2f((activation/p.d-p.a)*enabled,-1.0)/p.cap,vec2f(p.f*enabled,-1.0)/p.e);
    }
    if model == 1u {
        return derivative(v*v*0.04+v*5.0+140.0-w+current,(v*p.b-w)*p.a,
                          vec2f(0.08*v+5.0,-1.0),vec2f(p.a*p.b,-p.a));
    }
    if model == 2u {
        let enabled = v>p.e;
        let h = select(0.0,p.c,enabled);
        let dh = select((1.0-w)/p.f,-w/p.g,enabled);
        return derivative((current-(v-p.b)*p.a-w*h*(v-p.d))/p.cap,dh,
                          vec2f(-p.a-w*h,-h*(v-p.d))/p.cap,vec2f(0.0,-1.0/select(p.f,p.g,enabled)));
    }
    var r: Derivative;
    if model == 3u {
        let synaptic = w*(v-p.c)+x.z*(v-p.d);
        r.value = vec4f((current-(v-p.b)*p.a-synaptic)/p.cap,-w/p.e,-x.z/p.f,0.0);
        r.adjoint[0] = vec4f(-p.a-w-x.z,p.c-v,p.d-v,0.0)/p.cap;
        r.adjoint[1][1] = -1.0/p.e;
        r.adjoint[2][2] = -1.0/p.f;
        return r;
    }
    if model == 5u || model == 6u { return ionic(x,current,g); }
    if model == 7u {
        let square = v*v;
        r.value = vec4f(w-square*v*p.a+square*p.b-x.z+current,
                        p.c-square*p.d-w,((v-p.g)*p.f-x.z)*p.e,0.0);
        r.adjoint[0] = vec4f(-3.0*square*p.a+2.0*v*p.b,1.0,-1.0,0.0);
        r.adjoint[1] = vec4f(-2.0*v*p.d,-1.0,0.0,0.0);
        r.adjoint[2] = vec4f(p.f*p.e,0.0,-p.e,0.0);
        return r;
    }
    return morris_lecar(x,current);
}
struct Stages {
    next: vec4f,
    j1: mat4x4f, j2: mat4x4f, j3: mat4x4f, j4: mat4x4f,
    channel: mat4x3f,
}

fn refractory_margin() -> f32 {
    return min(p.b*9.53674316e-7,p.dt*1.0e-4);
}

fn can_fire(x: vec4f) -> bool {
    return model != 4u || x.y < p.dt-refractory_margin();
}

fn integrate(x: vec4f, current: f32, g: vec3f) -> Stages {
    var s: Stages;
    let dt = p.dt;
    if model == 4u {
        if can_fire(x) {
            s.next = vec4f(x.x+(current+p.a)/p.cap*(dt-x.y),0.0,0.0,0.0);
        } else {
            let left = select(0.0,x.y-dt,x.y>dt+refractory_margin());
            s.next = vec4f(x.x,left,0.0,0.0);
        }
        return s;
    }
    let k1 = rhs(x,current,g);
    s.j1 = k1.adjoint;
    s.channel[0] = k1.channel;
    if solver == 0u {
        s.next = x+k1.value*dt;
        if model == 1u && p.e != 0.0 {
            s.next.y = x.y+(s.next.x*p.b-x.y)*(dt*p.a);
        }
        return s;
    }
    let k2 = rhs(x+k1.value*(dt*0.5),current,g);
    s.j2 = k2.adjoint;
    s.channel[1] = k2.channel;
    if solver == 1u {
        s.next = x+k2.value*dt;
        return s;
    }
    let k3 = rhs(x+k2.value*(dt*0.5),current,g);
    let k4 = rhs(x+k3.value*dt,current,g);
    s.j3 = k3.adjoint;
    s.j4 = k4.adjoint;
    s.channel[2] = k3.channel;
    s.channel[3] = k4.channel;
    s.next = x+(k1.value+k2.value*2.0+k3.value*2.0+k4.value)*(dt/6.0);
    return s;
}

struct Pullback {
    state: vec4f,
    current: f32,
    channel: vec3f,
}

// The three HH gates couple to voltage but never directly to each other.
fn apply_adjoint(a: mat4x4f, k: vec4f) -> vec4f {
    if model == 5u {
        let dv = dot(vec3f(a[1].x,a[2].x,a[3].x),k.yzw);
        return a[0]*k.x + vec4f(dv,a[1].y*k.y,a[2].z*k.z,a[3].w*k.w);
    }
    return a*k;
}

// Each stage injects its applied and ionic currents through dv/dt.
fn finish(s: Stages, prior: vec4f, kv: vec4f) -> Pullback {
    var dg = vec3f(0.0);
    if train_channels() { dg = (s.channel*kv)/p.cap; }
    return Pullback(prior,(kv.x+kv.y+kv.z+kv.w)/p.cap,dg);
}

// Reverse the actual Runge–Kutta stages in their discrete order.
fn pullback(s: Stages, q: vec4f, x: vec4f, current: f32) -> Pullback {
    let dt = p.dt;
    if model == 4u {
        if can_fire(x) {
            return Pullback(vec4f(q.x,-q.x*(current+p.a)/p.cap,0.0,0.0),q.x*(dt-x.y)/p.cap,vec3f(0.0));
        }
        return Pullback(vec4f(q.x,select(0.0,q.y,x.y>dt+refractory_margin()),0.0,0.0),0.0,vec3f(0.0));
    }
    if solver == 0u {
        var prior = q;
        var k = q*dt;
        if model == 1u && p.e != 0.0 {
            prior.x += q.y*p.a*dt*p.b;
            prior.y *= 1.0-p.a*dt;
            k = vec4f(prior.x*dt,0.0,0.0,0.0);
        }
        return finish(s,prior+apply_adjoint(s.j1,k),vec4f(k.x,0.0,0.0,0.0));
    }
    if solver == 1u {
        let k2 = q*dt;
        let u2 = apply_adjoint(s.j2,k2);
        let k1 = u2*(dt*0.5);
        return finish(s,q+u2+apply_adjoint(s.j1,k1),vec4f(k1.x,k2.x,0.0,0.0));
    }
    let k4 = q*(dt/6.0);
    let u4 = apply_adjoint(s.j4,k4);
    let k3 = 2.0*k4+u4*dt;
    let u3 = apply_adjoint(s.j3,k3);
    let k2 = 2.0*k4+u3*(dt*0.5);
    let u2 = apply_adjoint(s.j2,k2);
    let k1 = k4+u2*(dt*0.5);
    return finish(s,q+u4+u3+u2+apply_adjoint(s.j1,k1),vec4f(k1.x,k2.x,k3.x,k4.x));
}

fn reset_voltage() -> f32 {
    return select(p.h,p.c,model==1u);
}

fn jump() -> f32 {
    if model == 0u { return p.g; }
    if model == 1u { return p.d; }
    if model == 4u { return p.b; }
    return 0.0;
}

fn valid(x: vec4f) -> bool {
    if any((bitcast<vec4u>(x) & vec4u(0x7f800000u)) == vec4u(0x7f800000u)) { return false; }
    if model == 2u || model == 8u { return x.y>=0.0 && x.y<=1.0; }
    if model == 3u { return x.y>=0.0 && x.z>=0.0; }
    if model == 4u { return x.y>=0.0; }
    if model == 5u || model == 6u || model == 9u {
        return x.y>=0.0 && x.y<=1.0 && x.z>=0.0 && x.z<=1.0 &&
               (model!=5u || (x.w>=0.0 && x.w<=1.0));
    }
    return true;
}

fn write_state(i: u32, stride: u32, x: vec4f) {
    for (var k = 0u; k<nstate(); k++) { state[k*stride+i] = x[k]; }
}

@compute @workgroup_size(128)
fn scan(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x + gid.y*65535u*128u;
    if i >= p.width { return; }
    var x = p.initial;
    if p.has_state != 0u {
        for (var k = 0u; k<nstate(); k++) { x[k] = source[k*p.width+i]; }
    }
    let nan = bitcast<f32>(0x7fc00000u);
    let g = conductances();
    let voltage = model == 5u && hh_mode == 2u;
    var total = 0.0;
    var legal = valid(x);
    for (var t = 0u; t<p.steps; t++) {
        let j = t*p.width + i;
        let base = select(j,j*3u,model==3u);
        let current = currents[base];
        legal = legal && (bitcast<u32>(current) & 0x7f800000u) != 0x7f800000u;
        if model == 3u {
            let exc = currents[base+1u];
            let inh = currents[base+2u];
            legal = legal && exc>=0.0 && inh>=0.0;
            x.y += exc;
            x.z += inh;
        }
        var count = 0.0;
        for (var sub = 0u; sub<p.substeps; sub++) {
            let step = t*p.substeps+sub;
            if p.output_kind >= 2u && (hh_checkpoint == 0u || step%8u == 0u) {
                let start = select(step,step/8u,hh_checkpoint != 0u)*nstate();
                for (var k = 0u; k<nstate(); k++) {
                    history[(start+k)*p.width+i] = select(nan,x[k],legal);
                }
            }
            let next = integrate(x,current,g).next;
            let fire = next.x>=p.threshold && can_fire(x);
            if model < 5u {
                x = next;
                if fire {
                    count += 1.0;
                    let v = reset_voltage();
                    x.x = select(v,x.x-(p.threshold-v),p.soft!=0u);
                    x.y += jump();
                }
            } else {
                if !voltage { count += select(0.0,1.0,fire && x.x<p.threshold); }
                x = next;
            }
            legal = legal && valid(x);
            if !legal { x = vec4f(nan); count = nan; }
        }
        let value = select(count,x.x,voltage);
        if p.rate != 0u { total += value; } else { output[j] = value; }
        if (p.output_kind & 1u) != 0u { write_state(j,p.steps*p.width,x); }
    }
    if (p.output_kind & 1u) == 0u { write_state(i,p.width,x); }
    if p.rate != 0u { output[i] = total/f32(p.steps); }
}

fn read_state(step: u32, lane: u32) -> vec4f {
    var x = vec4f(0.0);
    let start = step*nstate();
    for (var k = 0u; k<nstate(); k++) { x[k] = history[(start+k)*p.width+lane]; }
    return x;
}

@compute @workgroup_size(128)
fn reverse_scan(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x + gid.y*65535u*128u;
    if i >= p.width { return; }
    var carry = vec4f(0.0);
    let g = conductances();
    let voltage = model == 5u && hh_mode == 2u;
    var dg = vec3f(0.0);
    var block: array<vec4f, 8>;
    if p.has_final != 0u && p.output_kind == 2u {
        for (var k = 0u; k<nstate(); k++) { carry[k] = final_seed[k*p.width+i]; }
    }
    for (var t = p.steps; t>0u; t--) {
        let j = (t-1u)*p.width + i;
        if p.has_final != 0u && p.output_kind == 3u {
            for (var k = 0u; k<nstate(); k++) {
                carry[k] += final_seed[k*p.width*p.steps+j];
            }
        }
        let base = select(j,j*3u,model==3u);
        let current = currents[base];
        var dy: f32;
        if p.rate != 0u { dy = source[i]/f32(p.steps); } else { dy = source[j]; }
        // Voltage is sampled once at the frame boundary, not at each substep.
        if voltage { carry.x += dy; }
        var dx = 0.0;
        for (var sub = p.substeps; sub>0u; sub--) {
            let step = (t-1u)*p.substeps + (sub-1u);
            var x: vec4f;
            if hh_checkpoint != 0u {
                // Replay each block once. A block can span several different
                // current frames, and the last one need not contain 8 steps.
                let offset = step%8u;
                if offset==7u || (t==p.steps && sub==p.substeps) {
                    var replay = read_state(step/8u, i);
                    block[0] = replay;
                    for (var k = 0u; k<offset; k++) {
                        let frame = (step-offset+k)/p.substeps;
                        replay = integrate(replay,currents[frame*p.width+i],g).next;
                        if !valid(replay) { replay = vec4f(bitcast<f32>(0x7fc00000u)); }
                        block[k+1u] = replay;
                    }
                }
                x = block[offset];
            } else {
                x = read_state(step,i);
            }
            let stages = integrate(x,current,g);
            let v = stages.next.x;
            let fire = v>=p.threshold && can_fire(x);
            var extra = 0.0;
            if model < 5u {
                var event_grad = dy;
                if p.detach_reset == 0u {
                    let dv = reset_voltage()-select(v,p.threshold,p.soft!=0u);
                    event_grad += carry.x*dv + carry.y*jump();
                }
                if p.soft==0u && fire { carry.x = 0.0; }
                if can_fire(x) { carry.x += event_grad*surrogate_slope(v-p.threshold); }
            } else if !voltage {
                if x.x<p.threshold { carry.x += dy*surrogate_slope(v-p.threshold); }
                if fire { extra = -dy*surrogate_slope(x.x-p.threshold); }
            }
            let back = pullback(stages,carry,x,current);
            carry = back.state;
            carry.x += extra;
            dx += back.current;
            dg += back.channel;
        }
        output[base] = dx;
        if model == 3u {
            output[base+1u] = carry.y;
            output[base+2u] = carry.z;
        }
    }
    write_state(i,p.width,carry);
    if train_channels() {
        grad_log_gains[i] = dg.x;
        grad_log_gains[p.width+i] = dg.y;
        grad_log_gains[2u*p.width+i] = dg.z;
    }
}
