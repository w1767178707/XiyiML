struct Params {
    steps: u32, width: u32, mode: u32, hard: u32,
    threshold: f32, rest: f32, factor: f32, use_state: u32,
    rate: u32, surrogate: u32, alpha: f32, detach_reset: u32, use_final: u32,
    beta: f32, terms: u32, v_rest: f32, critical: f32, scale: f32, updated: u32, stride: u32,
    reserved: vec3u, w: f32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> currents: array<f32>;
@group(0) @binding(2) var<storage, read> initial: array<u32>;
@group(0) @binding(3) var<storage, read_write> fired: array<u32>;
@group(0) @binding(4) var<storage, read_write> voltage: array<u32>;

// 0 and 1 select fixed IF/LIF dynamics. 2 keeps runtime dispatch.
override fixed_mode: u32 = 2u;
// The default pipelines specialize all policy checks away. The lazy
// pipelines also support trajectories without using a ninth storage binding.
override flexible_scan: u32 = 0u;

fn saving_trace() -> bool {
    return flexible_scan != 0u && p.reserved.z != 0u;
}
// Unit scale (E8M0 = 127). Saturate infinities just like finite overflow
// and preserve NaNs so invalid states remain visible to training checks.
fn state_byte(x:f32) -> u32 {
    let bits=bitcast<u32>(x);
    if (bits&0x7fffffffu)>0x7f800000u {return 127u;}
    return encode_e4m3(bits,127u);
}
fn stored(x:f32) -> f32 {
    if flexible_scan == 0u {return x;}
    if (p.reserved.y & 3u)==3u {return fp8(state_byte(x),0u);}
    return rounded(x, p.reserved.y & 3u);
}

@group(0) @binding(1) var<storage,read> state_source:array<u32>;
@group(0) @binding(2) var<storage,read_write> state_target:array<u32>;

@compute @workgroup_size(128)
fn pack_state8(@builtin(global_invocation_id) gid:vec3u) {
    let word=gid.x+gid.y*65535u*128u;
    if word*4u>=p.width {return;}
    var bits=0u;
    for(var j=0u;j<4u && word*4u+j<p.width;j++) {
        bits|=state_byte(bitcast<f32>(state_source[4u*word+j]))<<(8u*j);
    }
    state_target[word]=bits;
}

@compute @workgroup_size(128)
fn unpack_state8(@builtin(global_invocation_id) gid:vec3u) {
    let i=gid.x+gid.y*65535u*128u;
    if i>=p.width {return;}
    let byte=(state_source[i/4u]>>((i%4u)*8u))&255u;
    state_target[i]=bitcast<u32>(fp8(byte,0u));
}
fn forward_round(x:f32) -> f32 {
    if flexible_scan == 0u {return x;}
    return rounded(x, (p.reserved.y >> 2u) & 3u);
}
fn backward_round(x:f32) -> f32 {
    if flexible_scan == 0u {return x;}
    return rounded(x, p.reserved.y >> 4u);
}

fn dynamics() -> u32 {
    return select(p.mode, fixed_mode, fixed_mode < 2u);
}

fn parameter() -> f32 {
    if fixed_mode < 2u { return p.factor; }
    if p.updated == 0u { return p.factor; }
    var w = p.w;
    if p.use_state == 0u {w = bitcast<f32>(initial[0]);}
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
        case 9u: { return (v - (v - p.rest) * k) + x; }
        default: { return v + x; }
    }
}

fn reset(v: f32, fire: bool) -> f32 {
    return select(v, select(v - p.threshold, p.rest, p.hard != 0u), fire);
}

fn start_voltage(i:u32) -> f32 {
    if p.use_state != 0u {return stored(bitcast<f32>(initial[i]));}
    return stored(p.rest);
}

fn advance(v:f32, x:f32, k:f32) -> f32 {
    return forward_round(charge(forward_round(v), forward_round(x), k));
}

fn after_reset(h:f32, fire:bool) -> f32 {
    return stored(forward_round(reset(h,fire)));
}

fn pack_voltage(a:f32,b:f32) -> u32 {
    if (p.reserved.y & 3u) == 1u {
        return pack2x16float(vec2f(a,b));
    }
    return (bitcast<u32>(a) >> 16u) | (bitcast<u32>(b) & 0xffff0000u);
}

fn unpack_voltage(word:u32) -> vec2f {
    if (p.reserved.y & 3u) == 1u {return unpack2x16float(word);}
    return bitcast<vec2f>(vec2u(word << 16u, word & 0xffff0000u));
}

// Each lane owns one aligned voltage word. Only the terminal-state mode
// allows an odd width. The trace mode writes whole words within each frame.
@compute @workgroup_size(128)
fn trace_pair(@builtin(global_invocation_id) gid:vec3u) {
    let i = gid.x + gid.y * 65535u * 128u;
    if i >= (p.width + 1u) / 2u {return;}
    let paired = i * 2u + 1u < p.width;
    let k = parameter();
    var a = 0.;
    var b = 0.;
    if p.use_state == 2u {
        let state = unpack_voltage(initial[i]);
        a = state.x;
        if paired {b = state.y;}
    } else {
        a = start_voltage(i * 2u);
        if paired {b = start_voltage(i * 2u + 1u);}
    }
    for (var t=0u; t<p.steps; t++) {
        let j = t * p.width + i * 2u;
        let left = advance(a, currents[j], k);
        let fire_a = left >= p.threshold;
        fired[j] = bitcast<u32>(select(0.0,1.0,fire_a));
        a = after_reset(left,fire_a);
        if paired {
            let right = advance(b, currents[j + 1u], k);
            let fire_b = right >= p.threshold;
            fired[j+1u] = bitcast<u32>(select(0.0,1.0,fire_b));
            b = after_reset(right,fire_b);
        }
        if saving_trace() {voltage[j / 2u] = pack_voltage(a,b);}
    }
    if !saving_trace() {voltage[i] = pack_voltage(a,b);}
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
    var v = start_voltage(i);
    var count = 0u;
    var t = 0u;
    // Dense IF/LIF can fetch four frames before following the dependent
    // voltage chain. Keep mixed precision and voltage traces on the full path.
    if fixed_mode < 2u && flexible_scan == 0u && p.rate==0u {
        for (; t+3u<p.steps; t+=4u) {
            let h=forward4(t*p.stride+start,v);
            v=reset(h.w,h.w>=p.threshold);
        }
    }
    for (; t < p.steps; t++) {
        let index = t * p.stride + start;
        v = advance(v, currents[index], k);
        let fire = v >= p.threshold;
        if (p.rate & 1u) != 0u { count += select(0u, 1u, fire); }
        else { fired[index] = bitcast<u32>(select(0.0, 1.0, fire)); }
        v = after_reset(v, fire);
        if saving_trace() {voltage[t * p.width + i] = bitcast<u32>(v);}
    }
    if (p.rate & 1u) != 0u { fired[i] = bitcast<u32>(f32(count) / f32(p.steps)); }
    if p.rate < 2u && !saving_trace() { voltage[i] = bitcast<u32>(v); }
}

var<workgroup> lanes: array<u32,128>;

@compute @workgroup_size(128)
fn packed(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lane: u32) {
    let i = gid.x + gid.y * 65535u * 128u;
    let stride = (p.width + 31u) / 32u;
    let word = (i - lane) / 32u + lane % 4u;
    let k = parameter();
    var v = p.rest;
    if i < p.width { v = start_voltage(i); }
    for (var base = 0u; base < p.steps; base += 32u) {
        var column = 0u;
        if i < p.width {
            for (var t = base; t < min(base + 32u, p.steps); t++) {
                v = advance(v, currents[t * p.width + i], k);
                let fire = v >= p.threshold;
                column |= select(0u, 1u << (t - base), fire);
                v = after_reset(v, fire);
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
    if i < p.width { voltage[i] = bitcast<u32>(v); }
}

@group(0) @binding(5) var<storage, read> spike_seed: array<f32>;
@group(0) @binding(6) var<storage, read> final_seed: array<f32>;
@group(0) @binding(7) var<storage, read_write> dx: array<f32>;
@group(0) @binding(8) var<storage, read_write> dv: array<f32>;

// Each group owns one row. Pack four successive decisions per input
// in shared memory, then reuse each projection weight for all four frames.
// Voltage and partial sums are always revisited by their original lane.
@group(0) @binding(5) var<storage, read> projection: array<f32>;
@group(0) @binding(6) var<storage, read> projection_bias: array<f32>;

@compute @workgroup_size(128)
fn fused_linear(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let row = group.x + group.y * 65535u;
    let inputs = p.surrogate;
    let outputs = p.detach_reset;
    let rows = p.width / inputs;
    let training = p.rate != 0u;
    if row >= rows { return; }
    let k = parameter();
    let stride = rows * outputs;
    var held = 0.0;
    for (var t = 0u; t < p.steps; t += 4u) {
        let frames = min(p.steps - t, 4u);
        for (var base = 0u; base < inputs; base += 128u) {
            let count = min(inputs - base, 128u);
            if lane < count {
                let i = row * inputs + base + lane;
                if t == 0u { held = start_voltage(i); }
                else if inputs > 128u {
                    if training {
                        let previous=bitcast<f32>(voltage[(t-1u)*p.width+i]);
                        held=after_reset(previous,previous>=p.threshold);
                    } else {held=bitcast<f32>(voltage[i]);}
                }
                var mask = 0u;
                for (var f = 0u; f < frames; f++) {
                    let h = advance(held, currents[(t + f) * p.width + i], k);
                    if training {voltage[(t+f)*p.width+i]=bitcast<u32>(h);}
                    let spike = h >= p.threshold;
                    mask |= u32(spike) << f;
                    held = after_reset(h, spike);
                }
                lanes[lane] = mask;
                if !training && (inputs > 128u || t + frames == p.steps) { voltage[i] = bitcast<u32>(held); }
            }
            workgroupBarrier();
            for (var o = lane; o < outputs; o += 128u) {
                let dst = (t * rows + row) * outputs + o;
                var sums = vec4f(0.0);
                if base != 0u {
                    for (var f = 0u; f < frames; f++) {
                        sums[f] = bitcast<f32>(fired[dst + f * stride]);
                    }
                }
                for (var j = 0u; j < count; j++) {
                    let mask = lanes[j];
                    if mask != 0u {
                        let w = projection[(base + j) * outputs + o];
                        let active_lanes = (vec4u(mask) & vec4u(1u, 2u, 4u, 8u)) != vec4u(0u);
                        sums = select(sums, sums + vec4f(w), active_lanes);
                    }
                }
                if p.use_final != 0u && base + count == inputs { sums += vec4f(projection_bias[o]); }
                for (var f = 0u; f < frames; f++) {
                    fired[dst + f * stride] = bitcast<u32>(sums[f]);
                }
            }
            workgroupBarrier();
        }
    }
}

// One workgroup owns 8 outputs by 16 input channels. Read the unrounded
// threshold decisions from the same pre-reset charges as the neuron VJP.
// Only the first input tile reduces bias. No atomic adds or global bitstream.
var<workgroup> projection_gate:array<u32,256>;
var<workgroup> projection_seed:array<f32,128>;
@compute @workgroup_size(128)
fn fused_weight_grad(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32) {
    let inputs=p.surrogate;
    let outputs=p.detach_reset;
    let rows=p.steps*(p.width/inputs);
    let block=group.x+65535u*group.y;
    let tiles=(inputs+15u)/16u;
    let base_c=(block%tiles)*16u;
    let base_o=(block/tiles)*8u;
    if base_o>=outputs {return;}
    let c=base_c+lane%16u;
    let o=base_o+lane/16u;
    var dw=0.;
    var db=0.;
    for (var start=0u;start<rows;start+=16u) {
        for (var j=lane;j<256u;j+=128u) {
            let row=start+j/16u;
            var gate=0u;
            if row<rows && c<inputs {gate=u32(currents[row*inputs+c]>=p.threshold);}
            projection_gate[j]=gate;
        }
        let f=base_o+lane%8u;
        let row=start+lane/8u;
        var seed=0.;
        if row<rows && f<outputs {seed=bitcast<f32>(initial[row*outputs+f]);}
        projection_seed[lane]=seed;
        workgroupBarrier();
        for (var j=0u;j<16u;j++) {
            let dy=projection_seed[j*8u+lane/16u];
            if projection_gate[j*16u+lane%16u]!=0u {dw+=dy;}
            if p.use_final!=0u && c==0u {db+=dy;}
        }
        workgroupBarrier();
    }
    if c<inputs && o<outputs {
        fired[o*inputs+c]=bitcast<u32>(dw);
        if p.use_final!=0u && c==0u {voltage[o]=bitcast<u32>(db);}
    }
}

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
    let projected = flexible_scan != 0u && (p.rate&8u)!=0u;
    if projected {
        let last = dx[(p.steps-1u)*p.stride+start];
        voltage[i] = bitcast<u32>(after_reset(last,last>=p.threshold));
    } else {
        var v = start_voltage(i);
        for (var t = 0u; t < p.steps; t++) {
            let j = t * p.stride + start;
            let h = advance(v, currents[j], k);
            let fire = h >= p.threshold;
            if fixed_mode < 2u { history[t * 128u + lane] = h; }
            else { dx[j] = h; }
            if p.rate<2u {fired[j] = bitcast<u32>(select(0.0, 1.0, fire));}
            v = after_reset(h, fire);
            if p.rate<2u && saving_trace() { voltage[j] = bitcast<u32>(v); }
        }
        if p.rate<2u && !saving_trace() {voltage[i] = bitcast<u32>(v);}
    }
    var carry = 0.0;
    var dw = 0.0;
    if p.use_final != 0u && !saving_trace() { carry = backward_round(final_seed[i]); }
    for (var t = p.steps; t > 0u; t--) {
        let j = (t - 1u) * p.stride + start;
        var h: f32;
        if fixed_mode < 2u { h = history[(t - 1u) * 128u + lane]; }
        else { h = dx[j]; }
        var ds = 0.0;
        if (p.rate & 1u) != 0u { ds = spike_seed[i] / f32(p.steps); }
        else { ds = spike_seed[j]; }
        ds = backward_round(ds);
        if p.use_final != 0u && saving_trace() {
            // A loss on v[t] contributes before differentiating the reset.
            carry = backward_round(carry + backward_round(final_seed[(t - 1u) * p.width + i]));
        }
        if p.detach_reset == 0u {
            ds += carry * select(-p.threshold, p.rest - h, p.hard != 0u);
        }
        let hold = select(carry, 0.0, p.hard != 0u && h >= p.threshold);
        let dh = backward_round(hold + backward_round(ds) * backward_round(slope(h - p.threshold)));
        var prior = p.rest;
        if dynamics() >= 4u {
            if t > 1u {
                let previous = dx[j - p.stride];
                prior = after_reset(previous, previous >= p.threshold);
            } else { prior = start_voltage(i); }
            prior = forward_round(prior);
        }
        switch dynamics() {
            case 1u: { dx[j] = dh / p.factor; carry = dh - dx[j]; }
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
                dw += dh * forward_round(currents[j]);
            }
            case 7u: {
                dx[j] = dh * k;
                carry = dh - dh * k;
                dw += dh * (forward_round(currents[j]) - (prior - p.rest));
            }
            case 9u: {
                dx[j] = dh;
                carry = dh - dh * k;
                dw -= dh * (prior - p.rest);
            }
            default: { dx[j] = dh; carry = dh; }
        }
        if flexible_scan != 0u {
            dx[j] = backward_round(dx[j]);
            carry = backward_round(carry);
        }
    }
    // Streaming layers request an initial adjoint without a retained raster.
    if p.rate<2u || (p.rate & 4u)!=0u || projected {dv[i] = carry;}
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
    if p.use_state!=0u {v=bitcast<f32>(initial[i]);}
    let h0=forward4(j+0u*s,v);
    let h1=forward4(j+4u*s,reset(h0.w,h0.w>=p.threshold));
    let h2=forward4(j+8u*s,reset(h1.w,h1.w>=p.threshold));
    let h3=forward4(j+12u*s,reset(h2.w,h2.w>=p.threshold));
    let h4=forward4(j+16u*s,reset(h3.w,h3.w>=p.threshold));
    let h5=forward4(j+20u*s,reset(h4.w,h4.w>=p.threshold));
    let h6=forward4(j+24u*s,reset(h5.w,h5.w>=p.threshold));
    let h7=forward4(j+28u*s,reset(h6.w,h6.w>=p.threshold));

    if p.rate<2u {voltage[i]=bitcast<u32>(reset(h7.w,h7.w>=p.threshold));}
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
    if p.rate<2u || (p.rate & 4u)!=0u {dv[i]=carry;}
}
