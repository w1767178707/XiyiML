// One invocation owns one tree forest and its recurrent chemical synapses.
// Frames and public states have contiguous compartments. Internal state,
// diagonal and RHS use batch as the fastest axis for coalesced lane access.
override joint: bool = false;
override learn_geometry: bool = false;

@group(0) @binding(2) var<storage, read> channel: array<Io>;
@group(0) @binding(3) var<storage, read> syn_gain: array<Io>;
// Reverse reuses these slots for d(output), d(input), d(final), and per-lane
// gradients of the initial state and parameters, respectively.
@group(0) @binding(4) var<storage, read> source: array<Io>;
@group(0) @binding(5) var<storage, read_write> output: array<Io>;
@group(0) @binding(6) var<storage, read> boundary: array<Io>;
@group(0) @binding(7) var<storage, read_write> work: array<Real>;
@group(0) @binding(8) var<storage, read_write> result: array<Real>;

fn valid(v: Real, gates: R3) -> bool {
    return finite(v) && all(gates >= R3(0.0)) && all(gates <= R3(1.0));
}
fn area(i: u32) -> Real { return coefficient(i*3u+1u); }
fn state_len() -> u32 { return p.n*4u+p.s; }
fn state_base(step: u32, lane: u32) -> u32 {
    let slot = select(step%2u,step,(p.flags & 2u)!=0u);
    return slot*state_len()*p.batch+lane;
}
fn gates(base: u32) -> R3 {
    return R3(work[base+p.batch],work[base+2u*p.batch],work[base+3u*p.batch]);
}

struct Channel {
    max_g: R3,
    reversal: R3,
    cap_dt: Real,
    speed: R3,
}
fn channels(i: u32) -> Channel {
    let j = i*10u;
    let z = R3(Real(channel[j]),Real(channel[j+1u]),Real(channel[j+2u]));
    let reversal = R3(Real(channel[j+3u]),Real(channel[j+4u]),Real(channel[j+5u]));
    let cap = Real(channel[j+6u]);
    let rate = R3(Real(channel[j+7u]),Real(channel[j+8u]),Real(channel[j+9u]));
    // Unmodified channels have zero log-gains. Avoid evaluating seven
    // software binary64 exponentials for the same unit multipliers.
    if SOFTWARE_EXP && cap==0.0 && all(z==R3(0.0)) && all(rate==R3(0.0)) {
        return Channel(R3(p.g_na,p.g_k,p.g_leak),reversal,p.cap/p.dt,R3(p.rate_scale));
    }
    let max_g = R3(p.g_na,p.g_k,p.g_leak)*real_exp3(z);
    let cap_dt = p.cap*real_exp(cap)/p.dt;
    let speed = p.rate_scale*real_exp3(rate);
    return Channel(max_g,reversal,select(nan_value(),cap_dt,finite(z.x)&&finite(z.y)&&finite(z.z)),speed);
}
fn conductance(c: Channel, gate: R3) -> R3 {
    let m3h = gate.x*gate.x*gate.x*gate.y;
    let n2 = gate.z*gate.z;
    return c.max_g*R3(m3h,n2*n2,1.0);
}

struct Gating {
    increment: R3, prev: R3, dv: R3, dlog: R3,
}
// Rush-Larsen or backward Euler with rates frozen at the old voltage.
// Return the discrete derivatives, including rate multipliers in log space.
fn update_gates(v: Real, old: R3, speed: R3) -> Gating {
    let r = gate_rates(v,true);
    let total = r.open + r.close;
    let step = speed*p.dt;
    let z = step*total;
    if joint {
        // (1 + z) next = old + step*open. A single reciprocal per gate
        // suffices for its update and both discrete derivatives. Limit
        // only roundoff at saturated gates, propagating overflow explicitly.
        let prev = 1.0/(1.0+z);
        let scale = step*prev;
        var inc = clamp(scale*(r.open-old*total),-old,1.0-old);
        if !(finite(z.x) && finite(z.y) && finite(z.z)) { inc = R3(nan_value()); }
        let dv = scale*(r.dv_open-(old+inc)*(r.dv_open+r.dv_close));
        return Gating(inc,prev,dv,inc*prev);
    }
    let steady = r.open / total;
    var q: R3;
    var dq: R3;
    var prev: R3;
    if p.solver == 0u {
        let decay = real_exp3(-z);
        q = relax(z,decay);
        dq = z*decay;
        prev = decay;
    } else {
        q = z/(1.0+z);
        prev = 1.0/(1.0+z);
        dq = q*prev;
    }
    if !(finite(z.x) && finite(z.y) && finite(z.z)) { q = R3(nan_value()); }
    let delta = steady-old;
    let dlog = delta*dq;
    let ds = r.dv_open+r.dv_close;
    let dv = (q*(r.dv_open-steady*ds) + dlog*ds)/total;
    return Gating(q*delta,prev,dv,dlog);
}

fn activation_offset(v: Real, dv: Real, edge: u32) -> Real {
    let z = ((v-coefficient(edge+4u))+dv)*coefficient(edge+5u);
    let e = real_exp(-abs(z));
    return select(e,1.0,z>=0.0)/(1.0+e);
}
// A steep inhibitory autapse can have a fixed-point slope below -100.
// Linearize the local release term without losing the positive diagonal.
// Before accepting a solution always recompute the unmodified equation.
fn self_correction(edge: u32, a: Real, strength: Real, v: Real, d: Real) -> Real {
    let slope = a*(1.0-a)*coefficient(edge+5u)*coefficient(edge+6u);
    let gain = strength*slope*(v-coefficient(edge+3u));
    return select(Real(0.0),gain,gain>0.5*d && finite(gain));
}
fn activation(v: Real, edge: u32) -> Real { return activation_offset(v,0.0,edge); }
fn slope(v: Real) -> Real {
    let z = (v-p.threshold)*p.alpha*1.5707963267948966;
    return 0.5*p.alpha/(1.0+z*z);
}

fn synapse_g(edge: u32, i: u32) -> Real {
    let z = Real(syn_gain[i]);
    return select(nan_value(),coefficient(edge+2u)*real_exp(z),finite(z));
}

// Membrane row before external (axial and chemical) coupling.
struct Membrane {
    gate: R3,
    d: Real,
    rhs: Real,
}
fn membrane(c: Channel, v: Real, gate: R3, current: Real) -> Membrane {
    let g = conductance(c,gate);
    let d = c.cap_dt+g.x+g.y+g.z;
    let legal = valid(v,gate) && finite(d) && c.cap_dt>0.0 && all(c.speed>R3(0.0));
    return Membrane(gate,select(nan_value(),d,legal),current+dot(g,c.reversal-v));
}

// Each spike contributes gradients at both ends of the threshold crossing.
// A voltage readout contributes only at the final substep of each frame.
fn event_seed(v: Real, u: Real, dy: Real, last: bool) -> R2 {
    if p.readout==0u { return R2(0.0,select(0.0,dy,last)); }
    return R2(select(0.0,-dy*slope(v),u>=p.threshold),
                 select(0.0,dy*slope(u),v<p.threshold));
}

struct Gradient {
    state: R4,
    max_g: R3,
    reversal: R3,
    cap: Real,
    speed: R3,
}
// For A v_new = b, every coefficient receives lambda*(db-dA*v_new).
fn pullback(c: Channel, x: R4, y: R4, lambda: Real, seed: R3) -> Gradient {
    let gate = update_gates(select(x.x,y.x,joint),x.yzw,c.speed);
    return gate_pullback(c,x,y,lambda,seed,gate);
}
fn gate_pullback(c: Channel, x: R4, y: R4, lambda: Real, seed: R3, gate: Gating) -> Gradient {
    let g = conductance(c,y.yzw);
    let dg = lambda*(c.reversal-y.x);
    let m = y.y;
    let h = y.z;
    let n = y.w;
    let da = dg*c.max_g;
    let q = seed + R3(da.x*3.0*m*m*h,da.x*m*m*m,da.y*4.0*n*n*n);
    let dv = lambda*c.cap_dt+select(dot(q,gate.dv),0.0,joint);
    return Gradient(R4(dv,q*gate.prev),dg*g,lambda*g,lambda*c.cap_dt*(x.x-y.x),q*gate.dlog);
}
fn accumulate(w: u32, grad: Gradient) {
    result[w] += grad.max_g.x;
    result[w+1u] += grad.max_g.y;
    result[w+2u] += grad.max_g.z;
    result[w+3u] += grad.reversal.x;
    result[w+4u] += grad.reversal.y;
    result[w+5u] += grad.reversal.z;
    result[w+6u] += grad.cap;
    result[w+7u] += grad.speed.x;
    result[w+8u] += grad.speed.y;
    result[w+9u] += grad.speed.z;
}
fn read_state(base: u32) -> R4 {
    return R4(work[base],gates(base));
}
fn write_state(base: u32, x: R4) {
    work[base] = x.x;
    work[base+p.batch] = x.y;
    work[base+2u*p.batch] = x.z;
    work[base+3u*p.batch] = x.w;
}
fn initial_lane(lane: u32, fallback: R4) -> R4 {
    if (p.flags&1u)==0u { return fallback; }
    let b = lane*4u;
    return R4(Real(boundary[b]),Real(boundary[b+1u]),Real(boundary[b+2u]),Real(boundary[b+3u]));
}

// Guard 32 machine epsilons relative to the positive membrane diagonal.
// A small residual alone cannot certify an invertible scalar Jacobian.
fn singular_pivot(pivot: Real, d: Real) -> bool {
    let floor = select(Real(3.814697265625e-6),Real(7.105427357601002e-15),SOFTWARE_EXP);
    return !finite(pivot) || abs(pivot)<=floor*d;
}

// Local contribution of voltage-dependent gates to the implicit Jacobian.
fn current_gain(c: Channel, y: R4, dv: R3) -> Real {
    let da = (c.reversal-y.x)*c.max_g;
    let slopes = R3(da.x*3.0*y.y*y.y*y.z,da.x*y.y*y.y*y.y,da.y*4.0*y.w*y.w*y.w);
    return dot(slopes,dv);
}

// Each uncoupled implicit cell has a scalar root between the free voltage
// and the reversal potentials. Keep the bracket in increment coordinates,
// which retain small residuals near the resting potential even in F32.
fn scalar_implicit(c: Channel, x: R4, current: Real) -> R4 {
    let free = current/c.cap_dt;
    let e = c.reversal-x.x;
    var lo = min(min(e.x,e.y),min(e.z,free));
    var hi = max(max(e.x,e.y),max(e.z,free));
    var estimate: Real = 0.0;
    var previous: Real = 0.0;
    var newton = false;
    for (var iter=0u; iter<p.iterations; iter++) {
        let v = x.x+estimate;
        let gate = update_gates(v,x.yzw,c.speed);
        let row = membrane(c,x.x,x.yzw+gate.increment,current);
        let solved = row.rhs/row.d;
        let residual = solved-estimate;
        if !finite(residual) { break; }
        if abs(residual)<=p.tolerance { return R4(x.x+solved,row.gate); }
        if iter!=0u && (abs(residual)>=0.4*previous || iter>=6u) { newton = true; }
        previous = abs(residual);
        if newton {
            if residual>0.0 { lo = estimate; } else { hi = estimate; }
            let gain = current_gain(c,R4(v,row.gate),gate.dv);
            let trial = estimate+residual/(1.0-gain/row.d);
            estimate = select(0.5*lo+0.5*hi,trial,lo<trial && trial<hi);
        } else {
            estimate = solved;
        }
    }
    return R4(nan_value());
}

// A forest without edges or synapses has scalar voltage solves. Hold one
// cell and all of its accumulated parameter gradients in registers.
fn independent(lane: u32) {
    let c = channels(lane%(p.flags>>2u));
    let record = (p.flags&2u)!=0u;
    var x = initial_lane(lane,p.initial);
    if !valid(x.x,x.yzw) { x = R4(nan_value()); }
    // Accumulate small changes separately from the resting state. Rebase
    // every 32 substeps or during rapid excursions to bound cancellation.
    var origin = x;
    var change = R4(0.0);
    if record { write_state(lane,x); }
    for (var t = 0u; t<p.steps; t++) {
        let row = t*p.batch+lane;
        let current = Real(source[row]);
        var spikes: Real = 0.0;
        for (var sub = 0u; sub<p.substeps; sub++) {
            let step = t*p.substeps+sub+1u;
            let before = x.x;
            if joint {
                x = scalar_implicit(c,x,current);
            } else {
                let inc = update_gates(x.x,x.yzw,c.speed).increment;
                change += R4(0.0,inc);
                let raw = origin.yzw+change.yzw;
                let in_bounds = all(raw>=R3(0.0)) && all(raw<=R3(1.0));
                let gate = select(x.yzw+inc,raw,in_bounds);
                let r = membrane(c,x.x,gate,current);
                change.x += r.rhs/r.d;
                let v = origin.x+change.x;
                x = R4(select(nan_value(),v,finite(v)),r.gate);
                if step%32u==0u || !in_bounds || abs(change.x)>8.0 || any(abs(change.yzw)>R3(0.25)) {
                    origin = x;
                    change = R4(0.0);
                }
            }
            spikes += select(Real(0.0),Real(1.0),before<p.threshold && x.x>=p.threshold);
            if record { write_state(state_base(step,lane),x); }
        }
        let value = select(x.x,spikes,p.readout==1u);
        output[row] = Io(select(nan_value(),value,finite(x.x)));
    }
    result[4u*lane] = x.x;
    result[4u*lane+1u] = x.y;
    result[4u*lane+2u] = x.z;
    result[4u*lane+3u] = x.w;
}

fn independent_reverse(lane: u32) {
    let c = channels(lane%(p.flags>>2u));
    var y = read_state(state_base(p.steps*p.substeps,lane));
    var grad: Gradient;
    grad.state = initial_lane(lane,R4(0.0));
    for (var t = p.steps; t>0u; t--) {
        let row = (t-1u)*p.batch+lane;
        let dy = Real(source[row]);
        var dx: Real = 0.0;
        for (var sub = p.substeps; sub>0u; sub--) {
            let step = (t-1u)*p.substeps+(sub-1u);
            let x = read_state(state_base(step,lane));
            let seed = event_seed(x.x,y.x,dy,sub==p.substeps);
            let g = conductance(c,y.yzw);
            let gate = update_gates(select(x.x,y.x,joint),x.yzw,c.speed);
            let d = c.cap_dt+g.x+g.y+g.z;
            let b0 = grad.state.x+seed.y;
            var lambda = b0/d;
            if joint {
                let feedback = current_gain(c,y,gate.dv);
                let b1 = b0+dot(grad.state.yzw,gate.dv);
                let jac = d-feedback;
                lambda = b1/jac;
                if p.iterations==1u {
                    lambda = b1/d;
                    if abs(feedback*lambda)>p.tolerance*abs(b1) { lambda = nan_value(); }
                }
                if singular_pivot(jac,d) || !finite(lambda) { lambda = nan_value(); }
            }
            let b = gate_pullback(c,x,y,lambda,grad.state.yzw,gate);
            grad.state = b.state;
            grad.state.x += seed.x;
            grad.max_g += b.max_g;
            grad.reversal += b.reversal;
            grad.cap += b.cap;
            grad.speed += b.speed;
            dx += lambda;
            y = x;
        }
        output[row] = Io(dx);
    }
    let start = lane*14u;
    result[start] = grad.state.x;
    result[start+1u] = grad.state.y;
    result[start+2u] = grad.state.z;
    result[start+3u] = grad.state.w;
    for (var k = 4u; k<14u; k++) { result[start+k] = 0.0; }
    accumulate(start+4u,grad);
}

// Hines elimination. Diagonals exclude the edge to the parent until that
// node is eliminated. The positive Schur update avoids subtracting almost
// equal conductances on short, strongly coupled branches. The area-scaled
// matrix is symmetric, so the adjoint uses the same solve and no V offsets.
fn solve(diag: u32, rhs: u32, old: u32, adjoint: bool) {
    for (var k = p.n; k>0u; k--) {
        let i = k-1u;
        let parent = index_of(topology[3u*i]);
        let j = i*p.batch;
        let d = work[diag+j];
        let b = work[rhs+j];
        if parent == 0xffffffffu {
            work[rhs+j] = b/d;
            continue;
        }
        let g = coefficient(3u*i+2u);
        let f = g/(d+g);
        let a = parent*p.batch;
        work[diag+a] += f*d;
        work[rhs+a] += f*b;
        if !adjoint {
            work[rhs+a] += (f*d)*(work[old+4u*j]-work[old+4u*a]);
        }
        work[diag+j] = f;
        work[rhs+j] = b/(d+g);
    }
    for (var i = 0u; i<p.n; i++) {
        let parent = index_of(topology[3u*i]);
        if parent != 0xffffffffu {
            let j = i*p.batch;
            let a = parent*p.batch;
            var increment = work[rhs+a];
            if !adjoint { increment += work[old+4u*a]-work[old+4u*j]; }
            work[rhs+j] += work[diag+j]*increment;
        }
    }
}

fn shape_pullback(w: u32, i: u32, darea: Real, resistance: Real) {
    let k = w+3u*i;
    let cylinder = coefficient(3u*p.n+7u*p.s+i)>=0.0;
    if cylinder {
        result[k] += darea+2.0*resistance;
        result[k+1u] += darea-resistance;
    } else {
        result[k] += 2.0*darea;
    }
}

fn axial_pullback(w: u32, next: u32, rhs: u32) {
    for (var i=0u; i<p.n; i++) {
        let j = index_of(topology[3u*i]);
        if j==0xffffffffu { continue; }
        let dv = work[next+4u*i*p.batch]-work[next+4u*j*p.batch];
        let current = coefficient(3u*i+2u)*dv;
        let child = work[rhs+i*p.batch]*current;
        let parent = work[rhs+j*p.batch]*current;
        let dg = parent-child;
        let share = max(0.0,coefficient(3u*p.n+7u*p.s+i));
        result[w+3u*i+2u] += dg;
        shape_pullback(w,i,child,dg*(1.0-share));
        shape_pullback(w,j,-parent,dg*share);
    }
}

// Fixed point adjoint M*lambda = b + D^T*lambda. M is the symmetric
// Hines system. D consists of one diagonal per node and one edge per
// synapse. Cache both once and avoid keeping any iteration tape.
fn implicit_adjoint(lane: u32, old: u32, next: u32, carry: u32, diag: u32, rhs: u32) {
    let span = p.n*p.batch;
    let diag0 = rhs+span;
    let base = diag0+span;
    let last = base+span;
    let gain = last+span;
    let cross_gain = gain+span;
    let previous = cross_gain+p.s*p.batch;
    var omega: Real = 1.0;
    var residual: Real = 0.0;
    for (var i=0u; i<p.n; i++) {
        let j = i*p.batch;
        let x = read_state(old+4u*j);
        let y = read_state(next+4u*j);
        let c = channels(i);
        let gate = update_gates(y.x,x.yzw,c.speed);
        let k = carry+4u*i;
        let seed = R3(result[k+1u],result[k+2u],result[k+3u]);
        work[diag0+j] = work[diag+j];
        work[previous+j] = work[diag+j];
        work[base+j] = work[rhs+j]+dot(seed,gate.dv);
        work[gain+j] = area(i)*current_gain(c,y,gate.dv);
    }
    var direct = true;
    for (var i=0u; i<p.s; i++) {
        let edge = 3u*p.n+7u*i;
        let pre = index_of(topology[edge]);
        let post = index_of(topology[edge+1u]);
        let a = activation(work[next+4u*pre*p.batch],edge);
        let dv = a*(1.0-a)*coefficient(edge+5u)*coefficient(edge+6u);
        work[base+pre*p.batch] += dv*result[carry+4u*p.n+i];
        let e = coefficient(edge+3u)-work[next+4u*post*p.batch];
        let derivative = dv*area(post)*e*synapse_g(edge,i);
        if pre==post { work[gain+pre*p.batch] += derivative; }
        else {
            work[diag+post*p.batch] -= derivative;
            work[previous+post*p.batch] -= abs(derivative);
        }
        direct = direct && (pre==post || derivative==0.0);
        work[cross_gain+i*p.batch] = select(derivative,Real(0.0),pre==post);
    }
    // J applied to a uniform voltage perturbation has no axial terms.
    // Reject a null mode even when the adjoint RHS is compatible.
    var common_null = true;
    var uncertain = false;
    // Absorb safe local feedback into the diagonal. The remaining
    // iteration now only has to handle directed or near-singular terms.
    for (var i=0u; i<p.n; i++) {
        let j = i*p.batch;
        let d = work[diag0+j];
        let a = work[gain+j];
        common_null = common_null && singular_pivot(work[diag+j]-a,d);
        let margin = work[previous+j]-a;
        uncertain = uncertain || margin<=0.0 || singular_pivot(margin,d);
        if p.iterations>1u && d-a>0.0001*d {
            work[diag0+j] = d-a;
            work[gain+j] = 0.0;
        }
        direct = direct && work[gain+j]==0.0;
        work[last+j] = work[base+j];
    }
    if common_null || (uncertain && singular_feedback(lane,diag0,gain,cross_gain,previous)) {
        for (var i=0u; i<p.n; i++) { work[rhs+i*p.batch] = nan_value(); }
        return;
    }
    for (var iter=0u; iter<p.iterations; iter++) {
        for (var i=0u; i<p.n; i++) {
            let j = i*p.batch;
            work[diag+j] = work[diag0+j];
            work[rhs+j] = work[last+j];
        }
        solve(diag,rhs,old,true);
        // When every coupling was absorbed exactly, this tree solve
        // already satisfies the full transposed system.
        if direct {return;}
        for (var i=0u; i<p.n; i++) {
            let j = i*p.batch;
            work[diag+j] = work[base+j]+work[gain+j]*work[rhs+j];
        }
        for (var i=0u; i<p.s; i++) {
            let edge = 3u*p.n+7u*i;
            let pre = index_of(topology[edge]);
            let post = index_of(topology[edge+1u]);
            work[diag+pre*p.batch] += work[cross_gain+i*p.batch]*work[rhs+post*p.batch];
        }
        var change: Real = 0.0;
        var scale: Real = 0.0;
        var cross: Real = 0.0;
        var norm2: Real = 0.0;
        for (var i=0u; i<p.n; i++) {
            let j = i*p.batch;
            let a = work[diag+j];
            let b = work[last+j];
            if !(finite(a) && finite(b)) { change = nan_value(); break; }
            let r = a-b;
            if iter!=0u {
                let before = work[previous+j];
                let delta = r-before;
                cross += before*delta;
                norm2 += delta*delta;
            }
            work[previous+j] = r;
            change = max(change,abs(r));
            scale = max(scale,abs(work[base+j]));
        }
        if !finite(change) { break; }
        if finite(scale) && change<=Real(p.tolerance)*scale { return; }
        omega = damping(omega,residual,change,cross,norm2);
        residual = change;
        for (var i=0u; i<p.n; i++) {
            let j = i*p.batch;
            work[last+j] = select(work[last+j]+omega*work[previous+j],work[diag+j],omega==1.0);
        }
    }
    for (var i=0u; i<p.n; i++) { work[rhs+i*p.batch] = nan_value(); }
}

@compute @workgroup_size(64)
fn scan(@builtin(global_invocation_id) gid: vec3u) {
    let lane = gid.x + gid.y*65535u*64u;
    if lane >= p.batch { return; }
    if (p.flags>>2u)!=0u { independent(lane); return; }
    let len = state_len();
    let frames = select(2u,p.steps*p.substeps+1u,(p.flags&2u)!=0u);
    let diag = frames*len*p.batch+lane;
    let rhs = diag+p.n*p.batch;
    let nan = nan_value();
    for (var i = 0u; i<len; i++) {
        var x = select(0.0,p.initial[i%4u],i<4u*p.n);
        if (p.flags&1u)!=0u { x = Real(boundary[lane*len+i]); }
        if (i>=4u*p.n || (i%4u)!=0u) && !(x>=0.0 && x<=1.0) { x = nan; }
        work[i*p.batch+lane] = x;
    }
    let stride = 4u*p.batch;
    for (var t = 0u; t<p.steps; t++) {
        let row = (t*p.batch+lane)*p.n;
        for (var sub = 0u; sub<p.substeps; sub++) {
            let step = t*p.substeps+sub;
            let old = state_base(step,lane);
            let next = state_base(step+1u,lane);
            var guess = old;
            var iteration = 0u;
            var omega: Real = 1.0;
            var residual: Real = 0.0;
            let previous = rhs+p.n*p.batch;
            // Retain increments separately: at -65 mV a single F32 ulp can
            // otherwise exceed the tolerance after amplification by feedback.
            let estimate = previous+p.n*p.batch;
            var certify = false;
            loop {
                var corrected = false;
                for (var i = 0u; i<p.n; i++) {
                    let vo = old+i*stride;
                    let vn = next+i*stride;
                    let c = channels(i);
                    let x = read_state(vo);
                    let gate = x.yzw+update_gates(work[guess+i*stride],x.yzw,c.speed).increment;
                    let r = membrane(c,x.x,gate,Real(source[row+i]));
                    work[vn+p.batch] = r.gate.x;
                    work[vn+2u*p.batch] = r.gate.y;
                    work[vn+3u*p.batch] = r.gate.z;
                    work[diag+i*p.batch] = area(i)*r.d;
                    work[rhs+i*p.batch] = area(i)*r.rhs;
                }
                // All chemical edges read the same voltage estimate, including
                // reciprocal edges and autapses.
                for (var i = 0u; i<p.s; i++) {
                    let edge = 3u*p.n+7u*i;
                    let pre = index_of(topology[edge]);
                    let post = index_of(topology[edge+1u]);
                    let index = (4u*p.n+i)*p.batch;
                    let s = work[old+index];
                    var dv: Real = 0.0;
                    if joint && iteration!=0u { dv = work[estimate+pre*p.batch]; }
                    let a = activation_offset(work[old+pre*stride],dv,edge);
                    let gate = s + (a-s)*coefficient(edge+6u);
                    work[next+index] = gate;
                    let strength = area(post)*synapse_g(edge,i);
                    let g = strength*gate;
                    let voltage = work[old+post*stride];
                    let j = post*p.batch;
                    work[diag+j] += g;
                    work[rhs+j] += g*(coefficient(edge+3u)-voltage);
                    if joint && pre==post && !certify && p.iterations>1u {
                        let z = self_correction(edge,a,strength,voltage+dv,work[diag+j]);
                        corrected = corrected || z>0.0;
                        work[diag+j] += z;
                        work[rhs+j] += z*dv;
                    }
                }
                solve(diag,rhs,old,false);
                if !joint { break; }
                var change: Real = 0.0;
                var cross: Real = 0.0;
                var norm2: Real = 0.0;
                for (var i=0u; i<p.n; i++) {
                    let j = i*p.batch;
                    if iteration==0u { work[estimate+j] = 0.0; }
                    let r = work[rhs+j]-work[estimate+j];
                    if !finite(r) { change = nan; break; }
                    if iteration!=0u {
                        let before = work[previous+j];
                        let delta = r-before;
                        cross += before*delta;
                        norm2 += delta*delta;
                    }
                    change = max(change,abs(r));
                    work[previous+j] = r;
                }
                iteration++;
                let done = !corrected && change<=Real(p.tolerance);
                if !finite(change) || (!done && iteration>=p.iterations) {
                    for (var i=0u; i<p.n; i++) { work[next+i*stride] = nan; }
                    break;
                }
                if certify && !done {
                    certify = false;
                    continue;
                }
                certify = corrected && change<=p.tolerance;
                omega = select(damping(omega,residual,change,cross,norm2),Real(1.0),corrected);
                residual = change;
                for (var i=0u; i<p.n; i++) {
                    let j = i*p.batch;
                    let relaxed = work[estimate+j]+omega*work[previous+j];
                    let dv = select(relaxed,work[rhs+j],done || omega==1.0);
                    work[estimate+j] = dv;
                    work[next+i*stride] = work[old+i*stride]+dv;
                }
                if done { break; }
                guess = next;
            }
            for (var i = 0u; i<p.n; i++) {
                let v = work[old+i*stride];
                var u: Real;
                if joint {
                    u = work[next+i*stride];
                } else {
                    u = v+work[rhs+i*p.batch];
                    if !finite(u) { u = nan; }
                    work[next+i*stride] = u;
                }
                if p.readout == 1u {
                    var total: Real = 0.0;
                    if sub != 0u { total = Real(output[row+i]); }
                    let fired = v<p.threshold && u>=p.threshold;
                    output[row+i] = Io(select(nan,total+select(Real(0.0),Real(1.0),fired),finite(u)));
                } else if sub+1u==p.substeps {
                    output[row+i] = Io(u);
                }
            }
        }
    }
    let tail = state_base(p.steps*p.substeps,lane);
    for (var i = 0u; i<len; i++) { result[lane*len+i] = work[tail+i*p.batch]; }
}

@compute @workgroup_size(64)
fn reverse_scan(@builtin(global_invocation_id) gid: vec3u) {
    let lane = gid.x + gid.y*65535u*64u;
    if lane >= p.batch { return; }
    if (p.flags>>2u)!=0u { independent_reverse(lane); return; }
    let len = state_len();
    let diag = (p.steps*p.substeps+1u)*len*p.batch+lane;
    let rhs = diag+p.n*p.batch;
    let extra = select(0u,3u*p.n+p.s,learn_geometry);
    let carry = lane*(len+10u*p.n+p.s+extra);
    let weights = carry+len;
    let physical = weights+10u*p.n+p.s;
    for (var i = 0u; i<len; i++) {
        var seed: Real = 0.0;
        if (p.flags&1u)!=0u { seed = Real(boundary[lane*len+i]); }
        result[carry+i] = seed;
    }
    for (var i = 0u; i<10u*p.n+p.s+extra; i++) { result[weights+i] = 0.0; }
    let stride = 4u*p.batch;
    for (var t = p.steps; t>0u; t--) {
        let row = ((t-1u)*p.batch+lane)*p.n;
        for (var sub = p.substeps; sub>0u; sub--) {
            let step = (t-1u)*p.substeps+(sub-1u);
            let old = state_base(step,lane);
            let next = state_base(step+1u,lane);
            for (var i = 0u; i<p.n; i++) {
                let vo = old+i*stride;
                let vn = next+i*stride;
                let c = channels(i);
                let g = conductance(c,gates(vn));
                let j = i*p.batch;
                work[diag+j] = area(i)*(c.cap_dt+g.x+g.y+g.z);
                let seed = event_seed(work[vo],work[vn],Real(source[row+i]),sub==p.substeps);
                work[rhs+j] = result[carry+4u*i]+seed.y;
                result[carry+4u*i] = seed.x;
            }
            for (var i = 0u; i<p.s; i++) {
                let edge = 3u*p.n+7u*i;
                let post = index_of(topology[edge+1u]);
                let gate = work[next+(4u*p.n+i)*p.batch];
                work[diag+post*p.batch] += area(post)*synapse_g(edge,i)*gate;
            }
            if joint { implicit_adjoint(lane,old,next,carry,diag,rhs); }
            else { solve(diag,rhs,old,true); }
            if learn_geometry { axial_pullback(physical,next,rhs); }

            for (var i = 0u; i<p.n; i++) {
                let x = read_state(old+i*stride);
                let y = read_state(next+i*stride);
                let k = carry+4u*i;
                let lambda = area(i)*work[rhs+i*p.batch];
                let seed = R3(result[k+1u],result[k+2u],result[k+3u]);
                let back = pullback(channels(i),x,y,lambda,seed);
                accumulate(weights+10u*i,back);
                result[k] += back.state.x;
                result[k+1u] = back.state.y;
                result[k+2u] = back.state.z;
                result[k+3u] = back.state.w;
                if sub==p.substeps { output[row+i] = Io(lambda); }
                else { output[row+i] += Io(lambda); }
            }
            for (var i = 0u; i<p.s; i++) {
                let edge = 3u*p.n+7u*i;
                let pre = index_of(topology[edge]);
                let post = index_of(topology[edge+1u]);
                let j = 4u*p.n+i;
                let gate = work[next+j*p.batch];
                let lambda = area(post)*work[rhs+post*p.batch];
                let dgate = lambda*(coefficient(edge+3u)-work[next+post*stride])*synapse_g(edge,i);
                result[weights+10u*p.n+i] += dgate*gate;
                let ds = result[carry+j]+dgate;
                let q = coefficient(edge+6u);
                let a = activation(work[select(old,next,joint)+pre*stride],edge);
                if learn_geometry {
                    let dq = coefficient(4u*p.n+7u*p.s+i);
                    result[physical+3u*p.n+i] += ds*dq*(a-work[old+j*p.batch]);
                }
                result[carry+j] = ds*(1.0-q);
                if !joint { result[carry+4u*pre] += ds*q*a*(1.0-a)*coefficient(edge+5u); }
            }
        }
    }
}
