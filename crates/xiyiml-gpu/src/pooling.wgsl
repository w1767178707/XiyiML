@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<storage, read> src: array<f32>;
@group(0) @binding(3) var<storage, read> dy: array<f32>;
@group(0) @binding(4) var<storage, read> aux: array<u32>;

fn pool_input(i:u32)->f32 {return src[i];}
fn pool_seed(i:u32)->f32 {return dy[i];}

@compute @workgroup_size(128)
fn forward(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
    let id=(g.y*65535u+g.x)*128u+lane;
    if id/product(p.output)<p.planes {dst[id]=pool_value(id,(p.flags&SAVE)!=0u);}
}

// A maximum selects a single tangent at the primal winner. Fractional
// pooling records plane-local winners when sampling a window.
@compute @workgroup_size(128)
fn max_jvp(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
    let id=(g.y*65535u+g.x)*128u+lane;
    let plane=id/product(p.output);
    if plane>=p.planes {return;}
    var pos:u32;
    if (p.flags&MAXIMUM)!=0u {
        pos=winner(plane,bounds(coords(id,p.output)));
    } else {
        pos=plane*product(p.input)+aux[id];
    }
    dst[id]=bitcast<u32>(dy[pos]);
}

// Disjoint windows cover every input once, including tied maxima.
@compute @workgroup_size(128)
fn max_partition_dx(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
    let id=(g.y*65535u+g.x)*128u+lane;
    let plane=id/product(p.output);
    if plane>=p.planes {return;}
    let w=bounds(coords(id,p.output));
    let best=winner(plane,w);
    let grad=bitcast<u32>(dy[id]);
    for(var z=w.lo.x;z<w.hi.x;z++) {
        for(var y=w.lo.y;y<w.hi.y;y++) {
            for(var x=w.lo.z;x<w.hi.z;x++) {
                let i=index3(plane,vec3u(z,y,x),p.input);
                dst[i]=select(0u,grad,i==best);
            }
        }
    }
}

@compute @workgroup_size(128)
fn backward(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
    let id=(g.y*65535u+g.x)*128u+lane;
    if id/product(p.input)<p.planes {dst[id]=bitcast<u32>(pool_gradient(id));}
}

// SplitMix64 as low/high limbs so cached dispatches advance the same stream as CPU.
@group(0) @binding(2) var<storage, read_write> stream: array<vec2u>;
@group(0) @binding(4) var<storage, read_write> selected: array<u32>;
var<workgroup> origin: vec2u;
fn uniform53(a:vec2u) -> f32 {
    let z=random_bits(a);
    let lo=z.x&0xfffff800u;
    if z.y==0u {return f32(lo)*0x1p-64;}
    // Preserve sticky bits when rounding the 53-bit CPU uniform to F32.
    let s=countLeadingZeros(z.y);
    let bits=(z.y<<s)|select(0u,lo>>((32u-s)&31u),s!=0u)|u32((lo<<s)!=0u);
    return min(f32(bits)*bitcast<f32>((95u-s)<<23u),0x1.fffffep-1);
}
@compute @workgroup_size(128)
fn fractional_samples(@builtin(local_invocation_index) lane:u32) {
    let count=p.planes*p.divisor;
    if lane==0u {
        origin=stream[0];
        stream[0]=advance(origin,count);
    }
    workgroupBarrier();
    for(var i=lane;i<count;i+=128u) {
        dst[i]=bitcast<u32>(uniform53(advance(origin,i+1u)));
    }
}
fn pool_sample(i:u32)->f32 {return dy[i];}
@compute @workgroup_size(128)
fn fractional_forward(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
    let id=(g.y*65535u+g.x)*128u+lane;
    let plane=id/product(p.output);
    if plane>=p.planes {return;}
    let best=fractional_winner(id,plane);
    dst[id]=bitcast<u32>(src[best]);
    selected[id]=best-plane*product(p.input);
}
@compute @workgroup_size(128)
fn fractional_backward(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
    let id=(g.y*65535u+g.x)*128u+lane;
    if id/product(p.input)<p.planes {dst[id]=bitcast<u32>(fractional_gradient(id));}
}

// Directional derivative of the signed-power pool, including partial ceil windows.
@compute @workgroup_size(128)
fn lp_jvp(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
    let id=(g.y*65535u+g.x)*128u+lane;
    let plane=id/product(p.output);
    if plane>=p.planes {return;}
    let w=bounds(coords(id,p.output));
    var s=0.;
    var ds=0.;
    for(var z=w.lo.x;z<w.hi.x;z++) {
        for(var y=w.lo.y;y<w.hi.y;y++) {
            for(var x=w.lo.z;x<w.hi.z;x++) {
                let at=index3(plane,vec3u(z,y,x),p.input);
                s+=power(src[at],p.exponent);
                ds+=power(src[at],p.exponent-1.)*dy[at];
            }
        }
    }
    let f=f32(product(p.kernel))/f32(product(w.hi-w.lo));
    var value=0.;
    if s!=0. {value=ds*f*power(s*f,1./p.exponent-1.);}
    dst[id]=bitcast<u32>(value);
}

@group(0) @binding(5) var<storage,read> dx: array<f32>;
@group(0) @binding(6) var<storage,read> tangent: array<f32>;
@group(0) @binding(7) var<storage,read> dgrad: array<f32>;

@compute @workgroup_size(128)
fn lp_reverse(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
    let id=(g.y*65535u+g.x)*128u+lane;
    let plane=id/product(p.input);
    if plane>=p.planes {return;}
    let windows=inverse(coords(id,p.input));
    let q=p.exponent;
    let slope=power(src[id],q-1.);
    var dslope=0.;
    if q!=1. {dslope=(q-1.)*power(src[id],q-2.)*dx[id];}
    var sum=0.;
    for(var z=windows.lo.x;z<windows.hi.x;z++) {
        for(var y=windows.lo.y;y<windows.hi.y;y++) {
            for(var x=windows.lo.z;x<windows.hi.z;x++) {
                let pos=vec3u(z,y,x);
                let out=index3(plane,pos,p.output);
                let s=bitcast<f32>(aux[out]);
                if s==0. {continue;}
                let w=bounds(pos);
                let f=f32(product(p.kernel))/f32(product(w.hi-w.lo));
                let a=f*power(s,1./q-1.);
                let da=(1.-q)*f*tangent[out]/s;
                sum+=slope*(dgrad[out]*a+dy[out]*da)+dslope*dy[out]*a;
            }
        }
    }
    dst[id]=bitcast<u32>(sum);
}
