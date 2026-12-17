struct Params {
    steps: u32, width: u32, mode: u32, hard: u32,
    threshold: f32, rest: f32, factor: f32, use_state: u32,
    rate: u32, surrogate: u32, alpha: f32, detach_reset: u32, use_final: u32,
    beta: f32, terms: u32, v_rest: f32, critical: f32, scale: f32, updated: u32, stride: u32,
    reserved: vec3u, w: f32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> currents: array<f32>;
@group(0) @binding(2) var<storage, read> initial: array<f32>;
@group(0) @binding(3) var<storage, read_write> fired: array<u32>;
@group(0) @binding(4) var<storage, read_write> voltage: array<f32>;

// 0 and 1 select fixed IF/LIF dynamics. 2 keeps runtime dispatch.
override fixed_mode: u32 = 2u;

fn dynamics() -> u32 {
    return select(p.mode, fixed_mode, fixed_mode < 2u);
}

fn parameter() -> f32 {
    if fixed_mode < 2u { return p.factor; }
    if p.updated == 0u { return p.factor; }
    var w = p.w;
    if p.use_state == 0u {w = initial[0];}
    if p.updated == 2u && bitcast<u32>(w) == p.reserved.x {return p.factor;}
    if p.mode == 6u { return exp(w); }
    if p.mode > 6u {
        let e = exp(-abs(w));
        return select(e / (1.0 + e), 1.0 / (1.0 + e), w >= 0.0);
    }
    return p.factor;
}

fn charge(v: f32, x: f32, k: f32) -> f32 {
    switch dynamics() {
        case 1u: { return v + (x - (v - p.rest)) / p.factor; }
        case 2u: { return v * p.factor + x; }
        case 3u: { return (v - (v - p.rest) / p.factor) + x; }
        case 4u: {
            let drift = p.scale * (v - p.v_rest) * (v - p.critical);
            return v + (x + drift) / p.factor;
        }
        case 5u: {
            let drive = (x + p.v_rest - v) + p.scale * exp((v - p.critical) / p.scale);
            return v + drive / p.factor;
        }
        case 6u: { return v + x * k; }
        case 7u: { return v + (x - (v - p.rest)) * k; }
        case 8u: { return v * (1.0 - k) + x; }
        case 9u: { return (v - (v - p.rest) * k) + x; }
        default: { return v + x; }
    }
}

fn reset(v: f32, fire: bool) -> f32 {
    return select(v, select(v - p.threshold, p.rest, p.hard != 0u), fire);
}

// A lane tracks one neuron across time in the original input layout.
fn first(i:u32) -> u32 {
    if p.stride == p.width {return i;}
    return (i / p.stride) * (p.steps - 1u) * p.stride + i;
}

@compute @workgroup_size(128)
fn spikes(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x + gid.y * 65535u * 128u;
    if i >= p.width { return; }
    let start = first(i);
    let k = parameter();
    var v = p.rest;
    var count = 0u;
    if p.use_state != 0u { v = initial[i]; }
    for (var t = 0u; t < p.steps; t++) {
        let index = t * p.stride + start;
        v = charge(v, currents[index], k);
        let fire = v >= p.threshold;
        if (p.rate & 1u) != 0u { count += select(0u, 1u, fire); }
        else { fired[index] = bitcast<u32>(select(0.0, 1.0, fire)); }
        v = reset(v, fire);
    }
    if (p.rate & 1u) != 0u { fired[i] = bitcast<u32>(f32(count) / f32(p.steps)); }
    if p.rate < 2u { voltage[i] = v; }
}

var<workgroup> lanes: array<u32,128>;

@compute @workgroup_size(128)
fn packed(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lane: u32) {
    let i = gid.x + gid.y * 65535u * 128u;
    let stride = (p.width + 31u) / 32u;
    let word = (i - lane) / 32u + lane % 4u;
    let k = parameter();
    var v = p.rest;
    if p.use_state != 0u && i < p.width { v = initial[i]; }
    for (var base = 0u; base < p.steps; base += 32u) {
        var column = 0u;
        if i < p.width {
            for (var t = base; t < min(base + 32u, p.steps); t++) {
                v = charge(v, currents[t * p.width + i], k);
                let fire = v >= p.threshold;
                column |= select(0u, 1u << (t - base), fire);
                v = reset(v, fire);
            }
        }
        lanes[lane] = column;
        workgroupBarrier();
        // Transpose 32 time bits from each lane into consecutive frame words.
        let bit = lane / 4u;
        if word < stride && base + bit < p.steps {
            var row = 0u;
            for (var j = 0u; j < 32u; j++) {
                row |= ((lanes[(lane % 4u) * 32u + j] >> bit) & 1u) << j;
            }
            fired[(base + bit) * stride + word] = row;
        }
        workgroupBarrier();
    }
    if i < p.width { voltage[i] = v; }
}

@group(0) @binding(5) var<storage, read> spike_seed: array<f32>;
@group(0) @binding(6) var<storage, read> final_seed: array<f32>;
@group(0) @binding(7) var<storage, read_write> dx: array<f32>;
@group(0) @binding(8) var<storage, read_write> dv: array<f32>;

fn slope(z: f32) -> f32 {
    if fixed_mode < 2u { return sigmoid_slope(z); }
    return surrogate_slope(z);
}

// A short IF/LIF trace fits in 16 KiB. Each lane reads only its own history.
var<workgroup> history: array<f32,4096>;

@compute @workgroup_size(128)
fn bptt(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lane: u32) {
    let i = gid.x + gid.y * 65535u * 128u;
    if i >= p.width { return; }
    let start = first(i);
    let k = parameter();
    var v = p.rest;
    if p.use_state != 0u { v = initial[i]; }
    for (var t = 0u; t < p.steps; t++) {
        let j = t * p.stride + start;
        let h = charge(v, currents[j], k);
        let fire = h >= p.threshold;
        if fixed_mode < 2u { history[t * 128u + lane] = h; }
        else { dx[j] = h; }
        if p.rate<2u {fired[j] = bitcast<u32>(select(0.0, 1.0, fire));}
        v = reset(h, fire);
    }
    if p.rate<2u {voltage[i] = v;}
    var carry = 0.0;
    var dw = 0.0;
    if p.use_final != 0u { carry = final_seed[i]; }
    for (var t = p.steps; t > 0u; t--) {
        let j = (t - 1u) * p.stride + start;
        var h: f32;
        if fixed_mode < 2u { h = history[(t - 1u) * 128u + lane]; }
        else { h = dx[j]; }
        var ds = 0.0;
        if (p.rate & 1u) != 0u { ds = spike_seed[i] / f32(p.steps); }
        else { ds = spike_seed[j]; }
        if p.detach_reset == 0u {
            ds += carry * select(-p.threshold, p.rest - h, p.hard != 0u);
        }
        let hold = select(carry, 0.0, p.hard != 0u && h >= p.threshold);
        let dh = hold + ds * slope(h - p.threshold);
        var prior = p.rest;
        if dynamics() >= 4u {
            if t > 1u {
                let previous = dx[j - p.stride];
                prior = reset(previous, previous >= p.threshold);
            } else if p.use_state != 0u { prior = initial[i]; }
        }
        switch dynamics() {
            case 1u: { dx[j] = dh / p.factor; carry = dh - dx[j]; }
            case 2u: { dx[j] = dh; carry = dh * p.factor; }
            case 3u: { dx[j] = dh; carry = dh - dh / p.factor; }
            case 4u: {
                let scaled = dh / p.factor;
                let first = p.scale * (prior - p.v_rest);
                dx[j] = scaled;
                carry = dh + scaled * first + scaled * (prior - p.critical) * p.scale;
            }
            case 5u: {
                let scaled = dh / p.factor;
                dx[j] = scaled;
                carry = dh + scaled * exp((prior - p.critical) / p.scale) - scaled;
            }
            case 6u: {
                dx[j] = dh * k;
                carry = dh;
                dw += dh * currents[j];
            }
            case 7u: {
                dx[j] = dh * k;
                carry = dh - dh * k;
                dw += dh * (currents[j] - (prior - p.rest));
            }
            case 8u: {
                dx[j] = dh;
                carry = dh * (1.0 - k);
                dw -= dh * prior;
            }
            case 9u: {
                dx[j] = dh;
                carry = dh - dh * k;
                dw -= dh * (prior - p.rest);
            }
            default: { dx[j] = dh; carry = dh; }
        }
    }
    if p.rate<2u {dv[i] = carry;}
    if dynamics() >= 6u {
        dv[i + p.width] = dw * select(k * (1.0 - k), k, p.mode == 6u);
    }
}

// Keep a full 32-step IF/LIF trace in lane-local values. Four consecutive
// loads are independent even though the voltage updates must stay ordered.
fn forward4(base:u32, previous:f32) -> vec4f {
    let s=p.stride;
    let x=vec4f(currents[base],currents[base+s],currents[base+2u*s],currents[base+3u*s]);
    let a=charge(previous,x.x,p.factor);
    let b=charge(reset(a,a>=p.threshold),x.y,p.factor);
    let c=charge(reset(b,b>=p.threshold),x.z,p.factor);
    let d=charge(reset(c,c>=p.threshold),x.w,p.factor);
    let h=vec4f(a,b,c,d);
    if p.rate<2u {
        let bits=bitcast<vec4u>(select(vec4f(0.),vec4f(1.),h>=vec4f(p.threshold)));
        fired[base]=bits.x;
        fired[base+s]=bits.y;
        fired[base+2u*s]=bits.z;
        fired[base+3u*s]=bits.w;
    }
    return h;
}

fn reverse_step(j:u32,h:f32,seed:f32,carry:f32) -> f32 {
    var ds=seed;
    if p.detach_reset==0u {ds+=carry*select(-p.threshold,p.rest-h,p.hard!=0u);}
    let hold=select(carry,0.,p.hard!=0u && h>=p.threshold);
    let dh=hold+ds*sigmoid_slope(h-p.threshold);
    if fixed_mode==1u {
        let scaled=dh/p.factor;
        dx[j]=scaled;
        return dh-scaled;
    }
    dx[j]=dh;
    return dh;
}

fn backward4(base:u32,h:vec4f,carry:f32,rate_seed:f32) -> f32 {
    let s=p.stride;
    var seed=vec4f(rate_seed);
    if (p.rate & 1u)==0u {
        seed=vec4f(spike_seed[base],spike_seed[base+s],spike_seed[base+2u*s],spike_seed[base+3u*s]);
    }
    let c=reverse_step(base+3u*s,h.w,seed.w,carry);
    let b=reverse_step(base+2u*s,h.z,seed.z,c);
    let a=reverse_step(base+s,h.y,seed.y,b);
    return reverse_step(base,h.x,seed.x,a);
}

@compute @workgroup_size(128)
fn bptt32(@builtin(global_invocation_id) gid:vec3u) {
    let i=gid.x+gid.y*65535u*128u;
    if i>=p.width {return;}
    let j=first(i);
    let s=p.stride;
    var v=p.rest;
    if p.use_state!=0u {v=initial[i];}
    let h0=forward4(j+0u*s,v);
    let h1=forward4(j+4u*s,reset(h0.w,h0.w>=p.threshold));
    let h2=forward4(j+8u*s,reset(h1.w,h1.w>=p.threshold));
    let h3=forward4(j+12u*s,reset(h2.w,h2.w>=p.threshold));
    let h4=forward4(j+16u*s,reset(h3.w,h3.w>=p.threshold));
    let h5=forward4(j+20u*s,reset(h4.w,h4.w>=p.threshold));
    let h6=forward4(j+24u*s,reset(h5.w,h5.w>=p.threshold));
    let h7=forward4(j+28u*s,reset(h6.w,h6.w>=p.threshold));

    if p.rate<2u {voltage[i]=reset(h7.w,h7.w>=p.threshold);}
    var carry=0.;
    if p.use_final!=0u {carry=final_seed[i];}
    var seed=0.;
    if (p.rate & 1u)!=0u {seed=spike_seed[i]/32.;}
    carry=backward4(j+28u*s,h7,carry,seed);
    carry=backward4(j+24u*s,h6,carry,seed);
    carry=backward4(j+20u*s,h5,carry,seed);
    carry=backward4(j+16u*s,h4,carry,seed);
    carry=backward4(j+12u*s,h3,carry,seed);
    carry=backward4(j+8u*s,h2,carry,seed);
    carry=backward4(j+4u*s,h1,carry,seed);
    carry=backward4(j+0u*s,h0,carry,seed);
    if p.rate<2u {dv[i]=carry;}
}
