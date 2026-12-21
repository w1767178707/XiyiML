// One workgroup per sample. Each node has a fixed owner (i % BLOCK).
// Chemical gates are owned by the post in the scan and the pre in BPTT.
override has_synapses: bool = false;
override BLOCK: u32 = 128u;
override storage_rows: bool = false;
override shared_nodes: u32 = 1024u;
var<workgroup> rows: array<R2,shared_nodes>;
var<workgroup> voltage: array<Real,shared_nodes>;
var<private> row_offset: u32;
var<private> state_offset: u32;

// Trees exceeding shared memory use the regular Hines scratch after the
// state tape. Only the two row coefficients move to storage. Voltages
// are already available from the old or converged state, respectively.
fn begin_tree(lane: u32) {
    let frames = select(2u,p.steps*p.substeps+1u,(p.flags&2u)!=0u);
    row_offset = frames*state_len()*p.batch+2u*p.n*lane;
}
fn tree_barrier() {
    if storage_rows { storageBarrier(); } else { workgroupBarrier(); }
}
fn read_row(i: u32) -> R2 {
    if !storage_rows { return rows[i]; }
    let j = row_offset+2u*i;
    return R2(work[j],work[j+1u]);
}
fn write_row(i: u32, row: R2) {
    if !storage_rows { rows[i] = row; return; }
    let j = row_offset+2u*i;
    work[j] = row.x;
    work[j+1u] = row.y;
}
fn read_voltage(i: u32) -> Real {
    if !storage_rows { return voltage[i]; }
    return work[state_offset+4u*i*p.batch];
}

// The mutable geometry pass preserves this suffix of the topology.
fn offset(i: u32) -> u32 {
    let base = 3u*p.n+7u*p.s+select(0u,p.n+p.s,learn_geometry);
    return index_of(topology[base+i]);
}

fn incoming(i: u32) -> u32 { return offset(p.n)+i; }
fn outgoing(i: u32) -> u32 { return incoming(i)+p.n+1u+p.s; }

// Maxima of the unrelaxed residual and scale, plus the two inner products
// for Aitken damping. No subgroup features or floating-point atomics.
var<workgroup> metrics: array<R4,BLOCK>;

fn observe(stats: R4, r: Real, prev: Real, scale: Real) -> R4 {
    let delta = r-prev;
    let change = select(Real(bitcast<f32>(0x7f800000u)),abs(r),finite(r));
    return R4(max(stats.xy,R2(change,scale)),stats.zw+delta*R2(prev,delta));
}

fn combine_metrics(id: u32, stats: R4) -> R4 {
    metrics[id] = stats;
    for (var half = BLOCK/2u; half>0u; half/=2u) {
        workgroupBarrier();
        if id<half {
            let a = metrics[id];
            let b = metrics[id+half];
            metrics[id] = R4(max(a.xy,b.xy),a.zw+b.zw);
        }
    }
    return workgroupUniformLoad(&metrics[0]);
}


// On small trees each node keeps its transfer and channel parameters in
// registers. A child mask gives descending sibling order without rereading
// the packed walk at each timestep.
var<private> local_depth: u32;
var<private> local_parent: u32;
var<private> local_children: u32;
var<private> local_g: Real;
var<private> local_channel: Channel;
var<private> local_gate: Gating;
var<private> local_inputs: vec2u;
var<private> local_outputs: vec2u;

fn small_init(id: u32) {
    if id>=p.n { return; }
    local_parent = index_of(topology[3u*id]);
    local_g = coefficient(3u*id+2u);
    local_channel = channels(id);
    var parent = local_parent;
    while parent!=0xffffffffu {
        local_depth++;
        parent = index_of(topology[3u*parent]);
    }
    for (var j = offset(id); j<offset(id+1u); j++) {
        local_children |= 1u<<offset(j);
    }
    if has_synapses {
        let start = incoming(id);
        let end = outgoing(id);
        local_inputs = vec2u(offset(start),offset(start+1u));
        local_outputs = vec2u(offset(end),offset(end+1u));
    }
}
fn row_channel(i: u32) -> Channel {
    if BLOCK==32u || (SOFTWARE_EXP && i<BLOCK) { return local_channel; }
    return channels(i);
}
fn inputs(i: u32) -> vec2u {
    if BLOCK==32u { return local_inputs; }
    let start = incoming(i);
    return vec2u(offset(start),offset(start+1u));
}
fn outputs(i: u32) -> vec2u {
    if BLOCK==32u { return local_outputs; }
    let start = outgoing(i);
    return vec2u(offset(start),offset(start+1u));
}

fn small_solve(id: u32, adjoint: bool) {
    var transfer: R2;
    for (var level = p.reserved; level>0u; level--) {
        workgroupBarrier();
        if id<p.n && local_depth+1u==level {
            var r = rows[id];
            var mask = local_children;
            while mask!=0u {
                let child = firstLeadingBit(mask);
                let update = rows[child];
                r += update;
                if !adjoint { r.y += update.x*(voltage[child]-voltage[id]); }
                mask ^= 1u<<child;
            }
            if level==1u {
                r.y /= r.x;
            } else {
                let f = local_g/(r.x+local_g);
                transfer = R2(f,r.y/(r.x+local_g));
                r *= f;
            }
            rows[id] = r;
        }
    }
    for (var level = 1u; level<p.reserved; level++) {
        workgroupBarrier();
        if id<p.n && local_depth==level {
            var inc = rows[local_parent].y;
            if !adjoint { inc += voltage[local_parent]-voltage[id]; }
            rows[id].y = transfer.y+transfer.x*inc;
        }
    }
    workgroupBarrier();
}

fn solve_parallel(id: u32, adjoint: bool) {
    if BLOCK==32u { small_solve(id,adjoint); return; }
    // Each segment walks from its tip towards its root. Only the parent
    // combines its children's Schur updates, including at multi-way forks.
    for (var level = p.reserved; level>0u; level--) {
        tree_barrier();
        let start = p.n+level;
        for (var seg = offset(start)+id; seg<offset(start+1u); seg+=BLOCK) {
            let first = offset(seg);
            for (var pos = offset(seg+1u); pos>first; pos--) {
                let i = offset(pos-1u);
                var r = read_row(i);
                for (var edge = offset(i); edge<offset(i+1u); edge++) {
                    let j = offset(edge);
                    let child = read_row(j);
                    let g = coefficient(j*3u+2u);
                    let f = g/(child.x+g);
                    r += f*child;
                    if !adjoint { r.y += (f*child.x)*(read_voltage(j)-read_voltage(i)); }
                    write_row(j,R2(f,child.y/(child.x+g)));
                }
                if index_of(topology[i*3u])==0xffffffffu { r.y /= r.x; }
                write_row(i,r);
            }
        }
    }
    // Parents precede children in the forward walk. Siblings therefore
    // read a fully solved, immutable parent even across workgroup waves.
    for (var level = 0u; level<p.reserved; level++) {
        tree_barrier();
        let start = p.n+1u+level;
        for (var seg = offset(start)+id; seg<offset(start+1u); seg+=BLOCK) {
            let end = offset(seg+1u);
            for (var pos = offset(seg); pos<end; pos++) {
                let i = offset(pos);
                let parent = index_of(topology[i*3u]);
                if parent != 0xffffffffu {
                    var inc = read_row(parent).y;
                    if !adjoint { inc += read_voltage(parent)-read_voltage(i); }
                    let r = read_row(i);
                    write_row(i,R2(r.x,r.y+r.x*inc));
                }
            }
        }
    }
    tree_barrier();
}

fn store_boundary(k: u32, x: R4) {
    result[k] = x.x;
    result[k+1u] = x.y;
    result[k+2u] = x.z;
    result[k+3u] = x.w;
}

fn edge_seed(lane: u32, index: u32) -> Real {
    if (p.flags&1u)==0u { return 0.0; }
    return Real(boundary[lane*state_len()+index]);
}

fn node_seed(lane: u32, i: u32, fallback: R4) -> R4 {
    if (p.flags&1u)==0u { return fallback; }
    let k = lane*state_len()+4u*i;
    return R4(Real(boundary[k]),Real(boundary[k+1u]),Real(boundary[k+2u]),Real(boundary[k+3u]));
}

fn forward_system(id: u32, lane: u32, old: u32, next: u32, row: u32) {
    let stride = 4u*p.batch;
    let frames = select(2u,p.steps*p.substeps+1u,(p.flags&2u)!=0u);
    let estimate = (frames*state_len()+select(0u,2u*p.n,storage_rows))*p.batch+lane;
    let previous = estimate+p.n*p.batch;
    var guess = old;
    var iteration = 0u;
    var omega: Real = 1.0;
    var residual: Real = 0.0;
    var certify = false;
    loop {
        var corrected = false;
        // Publish the entire previous voltage estimate before gathering
        // any chemical edges, including recurrent edges and autapses.
        if has_synapses { storageBarrier(); }
        for (var i = id; i<p.n; i+=BLOCK) {
            let c = row_channel(i);
            let x = read_state(old+i*stride);
            let gate = x.yzw+update_gates(work[guess+i*stride],x.yzw,c.speed).increment;
            let r = membrane(c,x.x,gate,Real(source[row+i]));
            let vn = next+i*stride;
            work[vn+p.batch] = r.gate.x;
            work[vn+2u*p.batch] = r.gate.y;
            work[vn+3u*p.batch] = r.gate.z;
            if !storage_rows { voltage[i] = x.x; }
            var system = area(i)*R2(r.d,r.rhs);
            if has_synapses {
                let interval = inputs(i);
                for (var k = interval.x; k<interval.y; k++) {
                    let j = offset(k);
                    let edge = 3u*p.n+7u*j;
                    let pre = index_of(topology[edge]);
                    let slot = (4u*p.n+j)*p.batch;
                    let s = work[old+slot];
                    var dv: Real = 0.0;
                    if joint && iteration!=0u { dv = work[estimate+pre*p.batch]; }
                    let a = activation_offset(work[old+pre*stride],dv,edge);
                    let updated = s+(a-s)*coefficient(edge+6u);
                    work[next+slot] = updated;
                    let strength = area(i)*synapse_g(edge,j);
                    let g = strength*updated;
                    system += R2(g,g*(coefficient(edge+3u)-x.x));
                    if joint && pre==i && !certify && p.iterations>1u {
                        let z = self_correction(edge,a,strength,x.x+dv,system.x);
                        corrected = corrected || z>0.0;
                        system += R2(z,z*dv);
                    }
                }
            }
            write_row(i,system);
        }
        // A subsequent Picard iteration reuses the same voltage slot.
        if has_synapses && joint { storageBarrier(); }
        solve_parallel(id,false);
        if !joint { break; }
        var stats = R4(0.0);
        for (var i = id; i<p.n; i+=BLOCK) {
            let j = i*p.batch;
            if iteration==0u { work[estimate+j] = 0.0; }
            // Compare voltage increments so adding the resting potential
            // cannot hide an unconverged update through rounding.
            let r = read_row(i).y-work[estimate+j];
            let before = select(Real(0.0),work[previous+j],iteration!=0u);
            stats = observe(stats,r,before,select(Real(0.0),Real(1.0),corrected));
            work[previous+j] = r;
        }
        let m = combine_metrics(id,stats);
        iteration++;
        let modified = m.y>0.0;
        let done = !modified && m.x<=p.tolerance;
        if !finite(m.x) || (!done && iteration>=p.iterations) {
            for (var i = id; i<p.n; i+=BLOCK) { work[next+i*stride] = nan_value(); }
            break;
        }
        if certify && !done {
            certify = false;
            continue;
        }
        certify = modified && m.x<=p.tolerance;
        omega = select(damping(omega,residual,m.x,m.z,m.w),Real(1.0),modified);
        residual = m.x;
        for (var i = id; i<p.n; i+=BLOCK) {
            let j = i*p.batch;
            let relaxed = work[estimate+j]+omega*work[previous+j];
            let dv = select(relaxed,read_row(i).y,done || omega==1.0);
            work[estimate+j] = dv;
            work[next+i*stride] = read_voltage(i)+dv;
        }
        if done { break; }
        guess = next;
    }
}

@compute @workgroup_size(BLOCK)
fn scan_parallel(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) id: u32) {
    let lane = group.x;
    if storage_rows { begin_tree(lane); }
    if BLOCK==32u { small_init(id); }
    else if SOFTWARE_EXP && id<p.n { local_channel = channels(id); }
    let stride = 4u*p.batch;
    for (var i = id; i<p.n; i+=BLOCK) {
        var x = node_seed(lane,i,p.initial);
        if !valid(x.x,x.yzw) { x = R4(nan_value()); }
        write_state(lane+i*stride,x);
        if has_synapses {
            let interval = inputs(i);
            for (var k = interval.x; k<interval.y; k++) {
                let j = 4u*p.n+offset(k);
                let s = edge_seed(lane,j);
                work[lane+j*p.batch] = select(nan_value(),s,s>=0.0 && s<=1.0);
            }
        }
    }
    for (var t = 0u; t<p.steps; t++) {
        let row = (t*p.batch+lane)*p.n;
        for (var sub = 0u; sub<p.substeps; sub++) {
            let step = t*p.substeps+sub;
            let old = state_base(step,lane);
            let next = state_base(step+1u,lane);
            if storage_rows { state_offset = old; }
            forward_system(id,lane,old,next,row);
            for (var i = id; i<p.n; i+=BLOCK) {
                let v = read_voltage(i);
                var u: Real;
                if joint {
                    u = work[next+i*stride];
                } else {
                    u = v+read_row(i).y;
                    if !finite(u) { u = nan_value(); }
                    work[next+i*stride] = u;
                }
                if p.readout==1u {
                    var total: Real = 0.0;
                    if sub!=0u { total = Real(output[row+i]); }
                    let fired = v<p.threshold && u>=p.threshold;
                    output[row+i] = Io(select(nan_value(),total+select(Real(0.0),Real(1.0),fired),finite(u)));
                } else if sub+1u==p.substeps {
                    output[row+i] = Io(u);
                }
            }
        }
    }
    let tail = state_base(p.steps*p.substeps,lane);
    let dst = lane*state_len();
    for (var i = id; i<p.n; i+=BLOCK) {
        store_boundary(dst+4u*i,read_state(tail+i*stride));
        if has_synapses {
            let interval = inputs(i);
            for (var k = interval.x; k<interval.y; k++) {
                let j = 4u*p.n+offset(k);
                result[dst+j] = work[tail+j*p.batch];
            }
        }
    }
}

// One owner per pre gathers the transposed synaptic Jacobian. The adjoint
// reuses the regular tape's scratch slots, independent of iteration count.
fn coupled_adjoint(id: u32, lane: u32, old: u32, next: u32, carry: u32) {
    let span = p.n*p.batch;
    let diag = state_base(p.steps*p.substeps+1u,lane)+select(0u,2u*span,storage_rows);
    let base = diag+span;
    let last = base+span;
    let gain = last+span;
    let cross = gain+span;
    let previous = cross+p.s*p.batch;
    let pending = previous+span;
    var omega: Real = 1.0;
    var residual: Real = 0.0;
    var nonzero_row = false;
    var uncertain = false;
    var needs_iteration = false;
    if has_synapses { tree_barrier(); }
    for (var i = id; i<p.n; i+=BLOCK) {
        let j = i*p.batch;
        let x = read_state(old+4u*j);
        let y = read_state(next+4u*j);
        let c = row_channel(i);
        let gate = update_gates(y.x,x.yzw,c.speed);
        if BLOCK==32u { local_gate = gate; }
        let k = carry+4u*i;
        let seed = R3(result[k+1u],result[k+2u],result[k+3u]);
        var local = area(i)*current_gain(c,y,gate.dv);
        var b = read_row(i).y+dot(seed,gate.dv);
        if has_synapses {
            let interval = outputs(i);
            for (var q = interval.x; q<interval.y; q++) {
                let e = offset(q);
                let edge = 3u*p.n+7u*e;
                let post = index_of(topology[edge+1u]);
                let a = activation(y.x,edge);
                let dv = a*(1.0-a)*coefficient(edge+5u)*coefficient(edge+6u);
                b += dv*result[carry+4u*p.n+e];
                let v = coefficient(edge+3u)-read_voltage(post);
                let derivative = dv*area(post)*v*synapse_g(edge,e);
                if i==post { local += derivative; }
                work[cross+e*p.batch] = select(derivative,Real(0.0),i==post);
            }
        }
        // The gate Jacobian and autapses affect only the diagonal.
        // Absorb well-conditioned terms for an exact single Hines solve
        // when no directed feedback remains.
        let d = read_row(i).x;
        let absorb = p.iterations>1u && d-local>0.0001*d;
        work[diag+j] = select(d,d-local,absorb);
        work[gain+j] = select(local,Real(0.0),absorb);
        work[base+j] = b;
        work[last+j] = b;
        needs_iteration = needs_iteration || (!absorb && local!=0.0);
        if !has_synapses {
            nonzero_row = nonzero_row || !singular_pivot(d-local,d);
            uncertain = uncertain || d-local<=0.0 || singular_pivot(d-local,d);
        }
    }
    if has_synapses {
        // Each pre wrote its directed gains. Each post now checks one
        // component of J * ones. The axial currents cancel identically.
        storageBarrier();
        for (var i=id; i<p.n; i+=BLOCK) {
            let j = i*p.batch;
            let d = read_row(i).x;
            var pivot = work[diag+j]-work[gain+j];
            var margin = pivot;
            let interval = inputs(i);
            for (var q=interval.x; q<interval.y; q++) {
                let directed=work[cross+offset(q)*p.batch];
                pivot -= directed;
                margin -= abs(directed);
                needs_iteration = needs_iteration || directed!=0.0;
            }
            uncertain = uncertain || margin<=0.0 || singular_pivot(margin,d);
            nonzero_row = nonzero_row || !singular_pivot(pivot,d);
        }
        tree_barrier();
    }
    // A stable diagonal with no active directed term needs a single
    // Hines solve, without residual traffic or another workgroup reduction.
    let status=combine_metrics(id,R4(Real(nonzero_row),Real(uncertain),Real(needs_iteration),0.0));
    if status.y>0.0 {
        storageBarrier();
        if id==0u {
            metrics[0]=R4(Real(status.x==0.0 || singular_feedback(lane,diag,gain,cross,previous)));
        }
        if workgroupUniformLoad(&metrics[0]).x!=0.0 {
            for(var i=id;i<p.n;i+=BLOCK) {write_row(i,R2(nan_value()));}
            tree_barrier();
            return;
        }
        storageBarrier();
    }
    for (var iter = 0u; iter<p.iterations; iter++) {
        for (var i = id; i<p.n; i+=BLOCK) {
            let j = i*p.batch;
            write_row(i,R2(work[diag+j],work[last+j]));
        }
        solve_parallel(id,true);
        if status.z==0.0 {return;}
        var stats = R4(0.0);
        for (var i = id; i<p.n; i+=BLOCK) {
            let j = i*p.batch;
            var a = work[base+j]+work[gain+j]*read_row(i).y;
            if has_synapses {
                let interval = outputs(i);
                for (var q = interval.x; q<interval.y; q++) {
                    let e = offset(q);
                    let post = index_of(topology[3u*p.n+7u*e+1u]);
                    a += work[cross+e*p.batch]*read_row(post).y;
                }
            }
            let b = work[last+j];
            let r = a-b;
            let before = select(Real(0.0),work[previous+j],iter!=0u);
            stats = observe(stats,r,before,abs(work[base+j]));
            work[previous+j] = r;
            work[pending+j] = a;
        }
        if storage_rows && has_synapses { storageBarrier(); }
        let m = combine_metrics(id,stats);
        if !finite(m.x) { break; }
        if finite(m.y) && m.x<=p.tolerance*m.y { return; }
        omega = damping(omega,residual,m.x,m.z,m.w);
        residual = m.x;
        for (var i = id; i<p.n; i+=BLOCK) {
            let j = i*p.batch;
            let relaxed = work[last+j]+omega*work[previous+j];
            work[last+j] = select(relaxed,work[pending+j],omega==1.0);
        }
    }
    for (var i = id; i<p.n; i+=BLOCK) { write_row(i,R2(nan_value())); }
    tree_barrier();
}

// Gather the contribution from both ends of each axial edge. Parents and
// children can belong to different waves; only write our own shape slots.
fn geometry_node(w: u32, i: u32) {
    let shares = 3u*p.n+7u*p.s;
    let parent = index_of(topology[3u*i]);
    if parent!=0xffffffffu {
        let current = coefficient(3u*i+2u)*(read_voltage(i)-read_voltage(parent));
        let child = read_row(i).y*current;
        let dg = read_row(parent).y*current-child;
        let share = max(0.0,coefficient(shares+i));
        result[w+3u*i+2u] += dg;
        shape_pullback(w,i,child,dg*(1.0-share));
    }
    // Stored in elimination order; accumulate in insertion order.
    for (var k = offset(i+1u); k>offset(i); k--) {
        let j = offset(k-1u);
        let current = coefficient(3u*j+2u)*(read_voltage(j)-read_voltage(i));
        let own = read_row(i).y*current;
        let dg = own-read_row(j).y*current;
        let share = max(0.0,coefficient(shares+j));
        shape_pullback(w,i,-own,dg*share);
    }
}

fn synapse_gradients(i: u32, old: u32, next: u32, carry: u32, weights: u32, physical: u32) {
    let interval = outputs(i);
    for (var k = interval.x; k<interval.y; k++) {
        let e = offset(k);
        let edge = 3u*p.n+7u*e;
        let post = index_of(topology[edge+1u]);
        let j = 4u*p.n+e;
        let lambda = area(post)*read_row(post).y;
        let dgate = lambda*(coefficient(edge+3u)-read_voltage(post))*synapse_g(edge,e);
        result[weights+10u*p.n+e] += dgate*work[next+j*p.batch];
        let ds = result[carry+j]+dgate;
        let q = coefficient(edge+6u);
        let a = activation(work[select(old,next,joint)+4u*i*p.batch],edge);
        if learn_geometry {
            let dq = coefficient(4u*p.n+7u*p.s+e);
            result[physical+3u*p.n+e] += ds*dq*(a-work[old+j*p.batch]);
        }
        result[carry+j] = ds*(1.0-q);
        if !joint { result[carry+4u*i] += ds*q*a*(1.0-a)*coefficient(edge+5u); }
    }
}

@compute @workgroup_size(BLOCK)
fn reverse_parallel(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) id: u32) {
    let lane = group.x;
    if storage_rows { begin_tree(lane); }
    if BLOCK==32u { small_init(id); }
    else if SOFTWARE_EXP && id<p.n { local_channel = channels(id); }
    let stride = 4u*p.batch;
    let extra = select(0u,3u*p.n+p.s,learn_geometry);
    let carry = lane*(state_len()+10u*p.n+p.s+extra);
    let weights = carry+state_len();
    let physical = weights+10u*p.n+p.s;
    for (var i = id; i<p.n; i+=BLOCK) {
        store_boundary(carry+4u*i,node_seed(lane,i,R4(0.0)));
        for (var j = 0u; j<10u; j++) { result[weights+10u*i+j] = 0.0; }
        if learn_geometry {
            for (var j = 0u; j<3u; j++) { result[physical+3u*i+j] = 0.0; }
        }
        if has_synapses {
            let interval = outputs(i);
            for (var k = interval.x; k<interval.y; k++) {
                let e = offset(k);
                let j = 4u*p.n+e;
                result[carry+j] = edge_seed(lane,j);
                result[weights+10u*p.n+e] = 0.0;
                if learn_geometry { result[physical+3u*p.n+e] = 0.0; }
            }
        }
    }
    for (var t = p.steps; t>0u; t--) {
        let row = ((t-1u)*p.batch+lane)*p.n;
        for (var sub = p.substeps; sub>0u; sub--) {
            let step = (t-1u)*p.substeps+(sub-1u);
            let old = state_base(step,lane);
            let next = state_base(step+1u,lane);
            if storage_rows { state_offset = next; }
            for (var i = id; i<p.n; i+=BLOCK) {
                let c = row_channel(i);
                let x = read_state(old+i*stride);
                let y = read_state(next+i*stride);
                let g = conductance(c,y.yzw);
                let seed = event_seed(x.x,y.x,Real(source[row+i]),sub==p.substeps);
                let k = carry+4u*i;
                var d = area(i)*(c.cap_dt+g.x+g.y+g.z);
                if has_synapses {
                    let interval = inputs(i);
                    for (var q = interval.x; q<interval.y; q++) {
                        let e = offset(q);
                        let edge = 3u*p.n+7u*e;
                        let gate = work[next+(4u*p.n+e)*p.batch];
                        d += area(i)*synapse_g(edge,e)*gate;
                    }
                }
                if !storage_rows && (has_synapses || learn_geometry) { voltage[i] = y.x; }
                write_row(i,R2(d,result[k]+seed.y));
                result[k] = seed.x;
            }
            if joint { coupled_adjoint(id,lane,old,next,carry); }
            else { solve_parallel(id,true); }
            for (var i = id; i<p.n; i+=BLOCK) {
                let x = read_state(old+i*stride);
                let y = read_state(next+i*stride);
                let k = carry+4u*i;
                let lambda = area(i)*read_row(i).y;
                let seed = R3(result[k+1u],result[k+2u],result[k+3u]);
                var back: Gradient;
                if BLOCK==32u && joint {
                    back = gate_pullback(local_channel,x,y,lambda,seed,local_gate);
                } else {
                    back = pullback(row_channel(i),x,y,lambda,seed);
                }
                accumulate(weights+10u*i,back);
                store_boundary(k,back.state+R4(result[k],0.0,0.0,0.0));
                if sub==p.substeps { output[row+i] = Io(lambda); }
                else { output[row+i] += Io(lambda); }
                if learn_geometry { geometry_node(physical,i); }
                if has_synapses { synapse_gradients(i,old,next,carry,weights,physical); }
            }
            if has_synapses || learn_geometry { tree_barrier(); }
        }
    }
}
