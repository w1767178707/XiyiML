enable f16;

// Native f16 array indexing preserves odd frame widths and arbitrary time
// strides. There is no word-level read/modify/write between adjacent lanes.
struct Params {
    steps:u32, width:u32, mode:u32, hard:u32,
    threshold:f32, rest:f32, factor:f32, use_state:u32,
    rate:u32, surrogate:u32, alpha:f32, detach_reset:u32,
    use_final:u32, beta:f32, terms:u32, trace:u32,
    save_charge:u32, keep_state:u32, torch_rounding:u32, stride:u32,
}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> current:array<f16>;
@group(0) @binding(2) var<storage,read> initial:array<f16>;
@group(0) @binding(3) var<storage,read> weight:array<f16>;
@group(0) @binding(4) var<storage,read_write> history:array<f16>;
@group(0) @binding(5) var<storage,read_write> spikes:array<f16>;
@group(0) @binding(6) var<storage,read_write> voltage:array<f16>;

fn factor() -> f16 {
    if p.mode < 6u {return f16(p.factor);}
    let w = weight[0];
    if p.mode == 6u {return exp(w);}
    if p.torch_rounding!=0u {return f16(1.0/(1.0+exp(-f32(w))));}
    let e = exp(-abs(w));
    return select(e / (1.h + e), 1.h / (1.h + e), w >= 0.h);
}

fn start(i:u32) -> f16 {
    if p.use_state != 0u {return initial[i];}
    return f16(p.rest);
}

fn offset(i:u32) -> u32 {
    if p.width == p.stride {return i;}
    return (i / p.stride) * (p.steps - 1u) * p.stride + i;
}

fn charge(v:f16, x:f16, k:f16) -> f16 {
    let rest = f16(p.rest);
    switch p.mode {
        case 1u: {return v + (x - (v - rest)) / k;}
        case 2u: {return v * k + x;}
        case 3u: {return (v - (v - rest) / k) + x;}
        case 6u: {return v + x * k;}
        case 7u: {
            let delta=x-(v-rest);
            if p.torch_rounding!=0u {return v+half_product(delta,k);}
            return v+delta*k;
        }
        case 8u: {return v * (1.h - k) + x;}
        case 9u: {
            if p.torch_rounding!=0u {return (v-half_product(v-rest,k))+x;}
            return (v - (v - rest) * k) + x;
        }
        default: {return v + x;}
    }
}

fn reset(h:f16) -> f16 {
    let threshold = f16(p.threshold);
    return select(h,select(h - threshold,f16(p.rest),p.hard != 0u),h >= threshold);
}

@compute @workgroup_size(128)
fn forward(@builtin(global_invocation_id) gid:vec3u) {
    let i = gid.x + gid.y * 65535u * 128u;
    if i >= p.width {return;}
    let base = offset(i);
    let k = factor();
    var v = start(i);
    var count = 0u;
    for (var t=0u;t<p.steps;t++) {
        let j = base + t*p.stride;
        let h = charge(v,current[j],k);
        if p.save_charge != 0u {history[j] = h;}
        let fired = h >= f16(p.threshold);
        if p.rate != 0u {count += u32(fired);}
        else {spikes[j] = f16(fired);}
        v = reset(h);
        if p.trace != 0u {voltage[j] = v;}
    }
    if p.rate != 0u {spikes[i] = f16(f32(count)/f32(p.steps));}
    if p.keep_state != 0u && p.trace == 0u {voltage[i] = v;}
}

fn sigmoid_slope16(z:f16, a:f16) -> f16 {
    // On the negative branch q <= 0.5, so 1-q stays representable even
    // when the positive sigmoid would round to one in half precision.
    let e = exp(-abs(a*z));
    let q = e / (1.h + e);
    return a*q*(1.h-q);
}

fn slope(z:f16) -> f16 {
    let a = f16(p.alpha);
    let b = f16(p.beta);
    let r = abs(z);
    switch p.surrogate {
        case 0u: {return sigmoid_slope16(z,a);}
        case 1u: {
            let t = z * a * 1.57079632679h;
            return (0.5h*a)/(1.h+t*t);
        }
        case 2u: {return 1.h;}
        case 3u: {return a/((1.h+r)*(1.h+r));}
        case 4u: {return select(0.h,a,r < 0.5h/a);}
        case 5u: {
            if r > 0.5h {return 0.h;}
            let e = exp(-2.h*a*r);
            return b*(4.h*e/((1.h+e)*(1.h+e)));
        }
        case 6u: {return a*max(0.h,1.h-a*r);}
        case 7u: {return 0.5h*a*exp(-a*r);}
        case 8u: {let t = 1.h+a*r; return 0.5h*a/(t*t);}
        case 9u: {return a/(1.h+a*r);}
        case 10u: {let t = a*r; return a*0.56418958355h*exp(-t*t);}
        case 11u: {return select(b,1.h/a,r<a);}
        case 12u: {
            var total = 0.h;
            for (var j=0u;j<p.terms;j++) {
                total += cos((2.h*f16(j)+1.h)*a*z);
            }
            return total*b;
        }
        case 13u: {
            if z < 0.h {return sigmoid_slope16(z,a);}
            return b/(1.h+z);
        }
        case 14u: {return pow(1.h+b*r,-a);}
        case 15u: {return select(a,b,z>=0.h);}
        case 16u: {
            if r == 0.h {return a;}
            return min(1.h/r,a);
        }
        case 18u: {return select(b,0.5h/a,r<a);}
        default: {
            if z <= 0.h {return a;}
            if z > 1.h {return 1.h/z;}
            return 1.h;
        }
    }
}

// The backward entry aliases the forward output binding numbers, never
// their buffers. The only writable tape is the private charge history.
@group(0) @binding(5) var<storage,read> seed:array<f16>;
@group(0) @binding(6) var<storage,read> v_seed:array<f16>;
@group(0) @binding(7) var<storage,read_write> grad_initial:array<f16>;
@group(0) @binding(8) var<storage,read_write> partial:array<u32>;

var<workgroup> scratch:array<f32,128>;

fn sum_group(lane:u32, value:f32) -> f32 {
    scratch[lane] = value;
    workgroupBarrier();
    for (var s=64u;s!=0u;s/=2u) {
        if lane < s {scratch[lane] += scratch[lane+s];}
        workgroupBarrier();
    }
    return scratch[0];
}

@compute @workgroup_size(128)
fn backward(@builtin(workgroup_id) group:vec3u, @builtin(local_invocation_index) lane:u32) {
    let block = group.x + group.y * 65535u;
    let i = block * 128u + lane;
    var dw = 0.0;
    if i < p.width {
        let k = factor();
        let base = offset(i);
        let threshold = f16(p.threshold);
        let rest = f16(p.rest);
        var carry = 0.h;
        if p.use_final != 0u && p.trace == 0u {carry = v_seed[i];}
        for (var t=p.steps;t>0u;t--) {
            let j = base + (t-1u)*p.stride;
            let h = history[j];
            var ds = 0.h;
            if p.rate != 0u {ds = f16(f32(seed[i])/f32(p.steps));}
            else {ds = seed[j];}
            if p.trace != 0u {carry += v_seed[j];}
            if p.detach_reset == 0u {ds += carry*select(-threshold,rest-h,p.hard!=0u);}
            let hold = select(carry,0.h,p.hard!=0u && h>=threshold);
            // Keep the local sum unrounded for the scalar reduction. Only
            // the half adjoint crosses the time (or chunk) boundary.
            let total = f32(hold) + f32(ds)*f32(slope(h-threshold));
            let dh = f16(total);
            var previous = rest;
            if p.mode >= 7u {
                if t>1u {previous = reset(history[j-p.stride]);}
                else {previous = start(i);}
            }
            // After this point history[j] is dead. Its slot becomes dx[j].
            var dx = dh;
            switch p.mode {
                case 1u: {dx = dh/k; carry = dh-dx;}
                case 2u: {carry = dh*k;}
                case 3u: {carry = dh-dh/k;}
                case 6u: {dx = dh*k; carry = dh; dw += total*f32(current[j]);}
                case 7u: {
                    dx = dh*k; carry = dh-dx;
                    dw += total*f32(current[j]-(previous-rest));
                }
                case 8u: {carry = dh*(1.h-k); dw -= total*f32(previous);}
                case 9u: {carry = dh-dh*k; dw -= total*f32(previous-rest);}
                default: {carry = dh;}
            }
            history[j] = dx;
        }
        if p.keep_state != 0u {grad_initial[i] = carry;}
        if p.mode == 6u {dw *= f32(k);}
        if p.mode >= 7u {dw *= f32(k*(1.h-k));}
    }
    if p.mode >= 6u {
        let total = sum_group(lane,dw);
        if lane==0u && block*128u < p.width {
            // One group needs no second dispatch. The compact scalar has
            // a full storage word, including its unused upper half.
            if p.width<=128u {partial[0]=pack2x16float(vec2f(total,0.));}
            else {partial[block] = bitcast<u32>(total);}
        }
    }
}

@group(0) @binding(1) var<storage,read> partials:array<f32>;
@group(0) @binding(2) var<storage,read_write> grad_weight:array<f16>;

@compute @workgroup_size(128)
fn reduce_weight(@builtin(local_invocation_index) lane:u32) {
    var sum = 0.0;
    for (var j=lane;j<(p.width+127u)/128u;j+=128u) {sum += partials[j];}
    let total = sum_group(lane,sum);
    if lane==0u {grad_weight[0] = f16(total);}
}

@group(0) @binding(3) var<storage,read_write> updated:array<f16>;

@compute @workgroup_size(1)
fn sgd() {
    updated[0] = current[0] - f16(p.factor)*initial[0];
}

// Prevent contraction across operations that eager stores as separate
// FP16 tensors. Pack/unpack makes those rounding boundaries explicit.
fn half_product(a:f16,b:f16) -> f16 {
    let rounded=pack2x16float(vec2f(f32(a)*f32(b),0.));
    return f16(unpack2x16float(rounded).x);
}

// PyTorch eager creates one scalar sigmoid node before the time loop.
// Each multiplication reduces its broadcast gradient over the frame first.
// Preserve half rounding *between* those additions in reverse time.
@compute @workgroup_size(128)
fn backward_torch(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32) {
    let block = group.x + group.y * 65535u;
    let i = block * 128u + lane;
    let groups = (p.width+127u)/128u;
    let base = offset(i);
    let k = factor();
    let threshold = f16(p.threshold);
    let rest = f16(p.rest);
    var carry = 0.h;
    var total = 0.h;
    if i<p.width && p.use_final != 0u && p.trace == 0u {carry=v_seed[i];}
    for (var t=p.steps;t>0u;t--) {
        var term=0.h;
        if i<p.width {
            let j=base+(t-1u)*p.stride;
            let h=history[j];
            var ds=seed[j];
            if p.trace!=0u {carry+=v_seed[j];}
            if p.detach_reset==0u {ds+=half_product(carry,select(-threshold,rest-h,p.hard!=0u));}
            let hold=select(carry,0.h,p.hard!=0u && h>=threshold);
            let s=f16(1.0/(1.0+exp(-f32(f16(p.alpha)*(h-threshold)))));
            let slope=f16(p.alpha)*s*(1.h-s);
            let dh=hold+half_product(ds,slope);
            var previous=rest;
            if t>1u {previous=reset(history[j-p.stride]);}
            else {previous=start(i);}
            let delta=previous-rest;
            term=dh*select(-delta,current[j]-delta,p.mode==7u);
            let scaled=half_product(dh,k);
            carry=dh-scaled;
            history[j]=select(dh,scaled,p.mode==7u);
        }
        let sum=sum_group(lane,f32(term));
        if lane==0u && block<groups {
            // A single workgroup already has the complete frame sum.
            if groups==1u {total+=f16(sum);}
            else {partial[(t-1u)*groups+block]=bitcast<u32>(sum);}
        }
        workgroupBarrier();
    }
    if i<p.width {grad_initial[i]=carry;}
    if groups==1u && lane==0u {
        let k32=f32(k);
        partial[0]=pack2x16float(vec2f(f32(total)*(1.0-k32)*k32,0.));
    }
}

@group(0) @binding(3) var<storage,read> logit:array<f16>;

@compute @workgroup_size(128)
fn reduce_torch(@builtin(local_invocation_index) lane:u32) {
    let groups=(p.width+127u)/128u;
    var total=0.h;
    for(var t=p.steps;t>0u;t--) {
        var sum=0.0;
        for (var j=lane;j<groups;j+=128u) {sum+=partials[(t-1u)*groups+j];}
        let frame=sum_group(lane,sum);
        if lane==0u {total+=f16(frame);}
        workgroupBarrier();
    }
    if lane==0u {
        let k=f32(f16(1.0/(1.0+exp(-f32(logit[0])))));
        grad_weight[0]=f16(f32(total)*(1.0-k)*k);
    }
}
