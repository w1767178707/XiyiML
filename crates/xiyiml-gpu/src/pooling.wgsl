struct Params {
    input: vec3u, flags: u32,
    output: vec3u, divisor: u32,
    kernel: vec3u, exponent: f32,
    stride: vec3u, planes: u32,
    pad: vec3u, unused0: u32,
    dilation: vec3u, unused1: u32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<storage, read> src: array<f32>;
@group(0) @binding(3) var<storage, read> dy: array<f32>;
@group(0) @binding(4) var<storage, read> aux: array<u32>;

const MAXIMUM = 1u;
const INCLUDE_PAD = 2u;
const ADAPTIVE = 4u;
const LP = 8u;
const SAVE = 16u;

fn product(v:vec3u) -> u32 { return v.x*v.y*v.z; }
fn coords(id:u32, shape:vec3u) -> vec3u {
    return vec3u(id/(shape.z*shape.y)%shape.x,id/shape.z%shape.y,id%shape.z);
}
fn index3(plane:u32, pos:vec3u, shape:vec3u) -> u32 {
    return ((plane*shape.x+pos.x)*shape.y+pos.y)*shape.z+pos.z;
}
fn ceil_ratio(n:vec3u,d:vec3u) -> vec3u {
    return n/d+select(vec3u(0),vec3u(1),n%d!=vec3u(0));
}
struct Window {
    lo: vec3u, hi: vec3u,
}
fn bounds(i:vec3u) -> Window {
    if (p.flags&ADAPTIVE)!=0u {
        return Window(i*p.input/p.output,ceil_ratio((i+1u)*p.input,p.output));
    }
    let start = i*p.stride;
    let end = start+(p.kernel-1u)*p.dilation+1u;
    let shift = ceil_ratio(max(start,p.pad)-start,p.dilation)*p.dilation;
    return Window(start+shift-p.pad,min(end-p.pad,p.input));
}
fn inverse(i:vec3u) -> Window {
    if (p.flags&ADAPTIVE)!=0u {
        return Window(i*p.output/p.input,ceil_ratio((i+1u)*p.output,p.input));
    }
    let end = i+p.pad+1u;
    let extent = (p.kernel-1u)*p.dilation+1u;
    return Window(ceil_ratio(max(end,extent)-extent,p.stride),min(p.output,ceil_ratio(end,p.stride)));
}
fn divisor(i:vec3u, w:Window) -> f32 {
    if p.divisor!=0u { return f32(p.divisor); }
    if (p.flags&INCLUDE_PAD)!=0u {
        return f32(product(min(p.kernel,p.input+2u*p.pad-i*p.stride)));
    }
    return f32(product(w.hi-w.lo));
}
fn power(x:f32, q:f32) -> f32 {
    if q==0. { return 1.; }
    if q==1. { return x; }
    if q==2. { return x*x; }
    if x==0. {return select(0.,bitcast<f32>(0x7f800000u), q<0.);}
    if x<0. && trunc(q)!=q { return bitcast<f32>(0x7fc00000u); }
    let v=pow(abs(x),q);
    return select(v,-v,x<0. && (u32(abs(q))&1u)!=0u);
}
fn winner(plane:u32,w:Window) -> u32 {
    var best=index3(plane,w.lo,p.input);
    var peak=src[best];
    for(var z=w.lo.x;z<w.hi.x;z+=p.dilation.x) {
        for(var y=w.lo.y;y<w.hi.y;y+=p.dilation.y) {
            for(var x=w.lo.z;x<w.hi.z;x+=p.dilation.z) {
                let id=index3(plane,vec3u(z,y,x),p.input);
                let v=src[id];
                if v>peak || (bitcast<u32>(v)&0x7fffffffu)>0x7f800000u {
                    best=id;
                    peak=v;
                }
            }
        }
    }
    return best;
}
@compute @workgroup_size(128)
fn forward(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
    let id=(g.y*65535u+g.x)*128u+lane;
    let plane=id/product(p.output);
    if plane>=p.planes {return;}
    let pos=coords(id,p.output);
    let w=bounds(pos);
    let save=(p.flags&SAVE)!=0u;
    if (p.flags&MAXIMUM)!=0u {
        let best=winner(plane,w);
        dst[id]=select(bitcast<u32>(src[best]),best,save);
        return;
    }
    let lp=(p.flags&LP)!=0u;
    var sum=0.;
    for(var z=w.lo.x;z<w.hi.x;z++) {
        for(var y=w.lo.y;y<w.hi.y;y++) {
            for(var x=w.lo.z;x<w.hi.z;x++) {
                var v=src[index3(plane,vec3u(z,y,x),p.input)];
                if lp {v=power(v,p.exponent);}
                sum+=v;
            }
        }
    }
    if lp {
        sum*=f32(product(p.kernel))/f32(product(w.hi-w.lo));
        if !save {sum=power(sum,1./p.exponent);}
    } else {
        sum/=divisor(pos,w);
    }
    dst[id]=bitcast<u32>(sum);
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

// Each input gathers its contributions in lexicographic order, without atomics.
@compute @workgroup_size(128)
fn backward(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
    let id=(g.y*65535u+g.x)*128u+lane;
    let plane=id/product(p.input);
    if plane>=p.planes {return;}
    let windows=inverse(coords(id,p.input));
    var sum=0.;
    for(var z=windows.lo.x;z<windows.hi.x;z++) {
        for(var y=windows.lo.y;y<windows.hi.y;y++) {
            for(var x=windows.lo.z;x<windows.hi.z;x++) {
                let pos=vec3u(z,y,x);
                let out=index3(plane,pos,p.output);
                if (p.flags&MAXIMUM)!=0u {
                    if aux[out]==id {sum+=dy[out];}
                } else if (p.flags&LP)!=0u {
                    let s=bitcast<f32>(aux[out]);
                    if s!=0. {
                        let w=bounds(pos);
                        let f=f32(product(p.kernel))/f32(product(w.hi-w.lo));
                        sum+=dy[out]*f*power(s,1./p.exponent-1.)*power(src[id],p.exponent-1.);
                    }
                } else {sum+=dy[out]/divisor(pos,bounds(pos));}
            }
        }
    }
    dst[id]=bitcast<u32>(sum);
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
fn samples_for(plane:u32) -> vec3f {
    let i=plane*p.divisor;
    if p.divisor==2u {return vec3f(0.,dy[i+1u],dy[i]);}
    return vec3f(dy[i],dy[i+1u],dy[i+2u]);
}
fn starts(pos:vec3u, r:vec3f) -> vec3u {
    let alpha=bitcast<vec3f>(p.stride);
    let end=p.input-p.kernel;
    let offset=vec3u((vec3f(pos)+r)*alpha)-vec3u(r*alpha);
    return select(min(offset,end),end,pos+1u==p.output);
}
@compute @workgroup_size(128)
fn fractional_forward(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
    let id=(g.y*65535u+g.x)*128u+lane;
    let plane=id/product(p.output);
    if plane>=p.planes {return;}
    let lo=starts(coords(id,p.output),samples_for(plane));
    let best=winner(plane,Window(lo,lo+p.kernel));
    dst[id]=bitcast<u32>(src[best]);
    selected[id]=best-plane*product(p.input);
}
// First output start at or above each coordinate. Overlaps accumulate in output order.
fn lower_bound(point:vec3u,r:vec3f) -> vec3u {
    var lo=vec3u(0);
    var hi=p.output;
    while any(lo<hi) {
        let mid=(lo+hi)/2u;
        let less=starts(mid,r)<point;
        lo=select(lo,mid+1u,less&(lo<hi));
        hi=select(mid,hi,less);
    }
    return lo;
}
@compute @workgroup_size(128)
fn fractional_backward(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
    let id=(g.y*65535u+g.x)*128u+lane;
    let plane=id/product(p.input);
    if plane>=p.planes {return;}
    let r=samples_for(plane);
    let end=coords(id,p.input)+1u;
    let lo=lower_bound(max(end,p.kernel)-p.kernel,r);
    let hi=lower_bound(end,r);
    let local=id-plane*product(p.input);
    var sum=0.;
    for(var z=lo.x;z<hi.x;z++) {
        for(var y=lo.y;y<hi.y;y++) {
            for(var x=lo.z;x<hi.z;x++) {
                let out=index3(plane,vec3u(z,y,x),p.output);
                if aux[out]==local {sum+=src[out];}
            }
        }
    }
    dst[id]=bitcast<u32>(sum);
}
