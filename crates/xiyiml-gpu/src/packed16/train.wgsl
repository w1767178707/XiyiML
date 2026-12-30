// Interleaved (m, v[, max_v]) states. A thread owns two adjacent
// parameters so no storage word is ever shared between invocations.
@group(0) @binding(6) var<storage,read> history16:array<u32>;
@group(0) @binding(7) var<storage,read_write> candidate_history16:array<u32>;

fn load_moment(i:u32)->f32 {
    if p16.n==0u {return bitcast<f32>(history16[i]);}
    if p16.n==2u {return decode_half(history16[i/2u])[i%2u];}
    let bits=history16[i/2u] >> (16u*(i%2u));
    return bitcast<f32>(bits<<16u);
}

fn store_moment(i:u32,value:f32,lo:ptr<function,u32>) {
    if p16.n==0u {
        candidate_history16[i]=bitcast<u32>(value);
        return;
    }
    var bits:u32;
    if p16.n==2u {
        bits=encode_half(vec2f(0.,value));
        if (bits&0x7c000000u)==0x7c000000u {atomicStore(&failed,1u);}
    } else {
        bits=bitcast<u32>(rounded(value,2u));
        if (bits & 0x7f800000u)==0x7f800000u {atomicStore(&failed,1u);}
    }
    if i%2u==0u {
        *lo=bits>>16u;
        if i+1u==p16.count*p16.k {candidate_history16[i/2u]=*lo;}
    } else {
        candidate_history16[i/2u]=*lo | bits;
    }
}

// sqrt(beta2 * v_old + (1 - beta2) * g^2), computed as a scaled
// hypotenuse. Directly squaring g in half loses small gradients and
// overflows for finite gradients above 256.
fn rms_half16(previous:Narrow,g:Narrow)->Narrow {
    let coeff=vec2<Narrow>(bitcast<vec2f>(p16.info[2].xy));
    let a=coeff.x*previous;
    let b=coeff.y*abs(g);
    let high=max(a,b);
    if high==Narrow(0.) {return high;}
    let ratio=min(a,b)/high;
    return high*sqrt(Narrow(1.)+ratio*ratio);
}

// Dividing first avoids overflow for large BF16 gradients and learning
// rates. If epsilon alone sets a tiny denominator (e.g. beta2=0), a
// large retained momentum may instead need the rate applied first.
fn adam_delta16(lr:f32,m:f32,denom:f32)->f32 {
    if denom<1. && abs(m)>1. {return (lr*m)/denom;}
    // A tiny BF16 momentum divided by a large epsilon can underflow
    // before multiplication by an equally large learning rate.
    if denom>1. && abs(m)<1. && lr>1. {return (lr/denom)*m;}
    return lr*(m/denom);
}

// A normal g from a BF16 input or coupled decay can produce a subnormal
// first moment. With no history, combine the scales before multiplying g.
fn corrected_m16(old_m:f32,m:f32,g:f32,weight:f32,scale:f32)->f32 {
    if old_m==0. && abs(m)<bitcast<f32>(0x00800000u) {
        return (weight*scale)*g;
    }
    return m*scale;
}

@compute @workgroup_size(128)
fn adam16(@builtin(global_invocation_id) t:vec3u) {
    let i=index16(t);
    if i*2u>=p16.count {return;}
    let w=pair16(a16[i]);
    let grad=pair16(b16[i])/bitcast<f32>(p16.flags);
    let beta=bitcast<vec4f>(p16.info[0]); // beta1, beta2, 1-beta1, 1-beta2
    let opt=bitcast<vec4f>(p16.info[1]);  // 1/c1, 1/sqrt(c2), epsilon, decay or AdamW factor
    let lr=p16.factor;
    var next=vec2f(0.);
    var lo=0u;
    for(var lane=0u;lane<2u && i*2u+lane<p16.count;lane++) {
        let start=(i*2u+lane)*p16.k;
        var g=grad[lane];
        var base=w[lane];
        if p16.op==1u {base*=opt.w;}
        else {g+=opt.w*base;}
        if p16.n==2u {
            if !finite16(g) || abs(g)>65504. || !finite16(base) {atomicStore(&failed,1u);}
            let old_m=load_moment(start);
            let old_rms=load_moment(start+1u);
            var m=0.;
            var rms=0.;
            // A half decay coefficient rounded to 1 loses history decay.
            // Also avoid intermediate half overflow near the storage limit.
            let wide=beta.x>=0.999755859375 || bitcast<f32>(p16.info[2].x)>=0.999755859375 ||
                max(abs(g),max(abs(old_m),old_rms))>32752.;
            if !wide {
                let h=Narrow(g);
                m=f32(Narrow(beta.x)*Narrow(old_m)+Narrow(beta.z)*h);
                rms=f32(rms_half16(Narrow(old_rms),h));
            }
            // Recompute both moments before rounding if either one is tiny.
            // Otherwise m may vanish despite a normal RMS, or a nonzero m
            // divided by a vanished RMS may amplify the update.
            let active_m=g!=0. || old_m!=0.;
            if wide || (abs(m)<0.00006103515625 && active_m) ||
                (rms<0.00006103515625 && (active_m || old_rms!=0.)) {
                let balanced=select(old_m,0.,old_rms==0. && beta.y>0.);
                m=beta.x*balanced+beta.z*g;
                rms=sqrt(beta.y*old_rms*old_rms+beta.w*g*g);
            }
            // If the RMS cannot be retained, discard its paired momentum
            // together. Preserve beta2=0, where v may legitimately be zero.
            let lost=beta.y>0. && f32(Narrow(rms))==0.;
            store_moment(start,select(m,0.,lost),&lo);
            store_moment(start+1u,rms,&lo);
            if p16.k==3u {
                rms=max(rms,load_moment(start+2u));
                store_moment(start+2u,rms,&lo);
            }
            // The default epsilon of 1e-8 is below half's smallest subnormal.
            // Keep correction and normalization wide, then step in half.
            var corrected_rms=rms*opt.y;
            // Even F32 can lose g² after unscaling or coupled decay.
            // 2^-63 is sqrt(min_normal_f32), below any nonzero F16 peak.
            if rms<bitcast<f32>(0x20000000u) && (old_rms==0. || beta.y==0.) && g!=0. {
                corrected_rms=abs(g)*(bitcast<f32>(p16.info[2].y)*opt.y);
            }
            let denom=corrected_rms+opt.z;
            let corrected=corrected_m16(old_m,m,g,beta.z,opt.x);
            let delta=adam_delta16(lr,corrected,denom);
            if !finite16(denom) || !finite16(delta) || abs(delta)>65504. || abs(base)>65504. {
                atomicStore(&failed,1u);
            }
            next[lane]=f32(Narrow(base)-Narrow(delta));
            continue;
        }
        let old_m=load_moment(start);
        let m=beta.x*old_m+beta.z*g;
        // A finite BF16 seed can overflow its F32 second moment. Detect
        // this before the product as some drivers assume finite arithmetic.
        let prev=beta.y*load_moment(start+1u);
        // Below these bounds prev + g*g stays below 2e38. Reserve the
        // capacity division for values approaching the F32 range limit.
        if abs(g)>1e19 || prev>1e38 {
            let capacity=bitcast<f32>(0x7f7fffffu)-prev;
            if abs(beta.w*g)>capacity/max(abs(g),1.) {atomicStore(&failed,1u);}
        }
        let v=prev+beta.w*g*g;
        if !finite16(g) || !finite16(m) || !finite16(v) {atomicStore(&failed,1u);}
        store_moment(start,m,&lo);
        store_moment(start+1u,v,&lo);
        var peak=0.;
        if p16.k==3u {
            peak=load_moment(start+2u);
            store_moment(start+2u,max(v,peak),&lo);
        }
        // When the second moment underflows, even a nonzero rounded v can
        // distort the step. Apply both scale factors before multiplying g
        // so a normal gradient never has to pass through a subnormal RMS.
        var rms=sqrt(max(v,peak))*opt.y;
        if prev==0. && v<bitcast<f32>(0x00800000u) && g!=0. {
            rms=abs(g)*(sqrt(beta.w)*opt.y);
            if peak>0. {rms=max(rms,sqrt(peak)*opt.y);}
        }
        let denom=rms+opt.z;
        if !finite16(denom) {atomicStore(&failed,1u);}
        let corrected=corrected_m16(old_m,m,g,beta.z,opt.x);
        next[lane]=base-adam_delta16(lr,corrected,denom);
    }
    let bits=encode(next);
    let check=pair16(bits);
    if !finite16(check.x) || !finite16(check.y) ||
        (i==0u && !finite16(bitcast<f32>(extra16[0]))) {atomicStore(&failed,1u);}
    out16[i]=bits;
}

// MSE takes compact predictions and F32 targets. Emit the scaled seed
// directly into a compact tensor, plus one F32 partial loss per block.
@group(0) @binding(4) var<storage,read_write> losses16:array<f32>;
var<workgroup> partial16:array<f32,128>;
@compute @workgroup_size(128)
fn mse16(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let block=group.x+65535u*group.y;
    if block>=p16.m {return;}
    let i=block*128u+lane;
    var sum=0.;
    if 2u*i<p16.count {
        var diff=pair16(a16[i]);
        diff.x-=bitcast<f32>(b16[2u*i]);
        if 2u*i+1u<p16.count {diff.y-=bitcast<f32>(b16[2u*i+1u]);}
        else {diff.y=0.;}
        sum=dot(diff,diff);
        out16[i]=encode(((2./f32(p16.count))*diff)*p16.factor);
    }
    partial16[lane]=sum;
    for(var step=64u;step>0u;step>>=1u) {
        workgroupBarrier();
        if lane<step {partial16[lane]+=partial16[lane+step];}
    }
    if lane==0u {losses16[block]=partial16[0]/f32(p16.count);}
}
