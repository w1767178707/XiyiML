struct Params {
    input: vec3u, flags: u32,
    output: vec3u, divisor: u32,
    kernel: vec3u, unused: u32,
    stride: vec3u, planes: u32,
    pad: vec3u, unused0: u32,
    dilation: vec3u, unused1: u32,
    exponent: f64, curvature: u32, unused2: u32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> src: array<f64>;
@group(0) @binding(2) var<storage, read_write> dst: array<f64>;
@group(0) @binding(3) var<storage, read_write> save: array<f64>;
@group(0) @binding(3) var<storage, read> saved: array<f64>;
@group(0) @binding(4) var<storage, read> seed: array<f64>;
@group(0) @binding(5) var<storage, read> dx: array<f64>;
@group(0) @binding(6) var<storage, read> tangent: array<f64>;

@group(0) @binding(4) var<storage, read> forward_seed: array<vec2u>;
@group(0) @binding(7) var<storage, read> backward_seed: array<vec2u>;
const FRACTIONAL = 32u;

fn sample(origin:vec2u, index:u32) -> f64 {
    let z=random_bits(advance(origin,index+1u));
    return f64(z.y)*0x1p-32+f64(z.x>>11u)*0x1p-53;
}
fn samples(origin:vec2u,plane:u32) -> vec3<f64> {
    let i=plane*p.divisor;
    if p.divisor==2u {return vec3<f64>(0.,sample(origin,i+1u),sample(origin,i));}
    return vec3<f64>(sample(origin,i),sample(origin,i+1u),sample(origin,i+2u));
}
fn starts(pos:vec3u,r:vec3<f64>) -> vec3u {
    let end=p.input-p.kernel;
    let alpha=vec3<f64>(end)/vec3<f64>(max(p.output-1u,vec3u(1u)));
    let offset=vec3u((vec3<f64>(pos)+r)*alpha)-vec3u(r*alpha);
    return select(min(offset,end),end,pos+1u==p.output);
}
fn lower_bound(point:vec3u,r:vec3<f64>) -> vec3u {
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
fn forward_window(plane:u32,pos:vec3u) -> Window {
    if (p.flags&FRACTIONAL)!=0u {
        let lo=starts(pos,samples(forward_seed[0],plane));
        return Window(lo,lo+p.kernel);
    }
    return bounds(pos);
}
fn windows_for(plane:u32,pos:vec3u) -> Window {
    if (p.flags&FRACTIONAL)!=0u {
        let r=samples(backward_seed[0],plane);
        let end=pos+1u;
        return Window(lower_bound(max(end,p.kernel)-p.kernel,r),lower_bound(end,r));
    }
    return inverse(pos);
}

fn lp_factor(w:Window) -> f64 {
    return f64(product(p.kernel))/f64(product(w.hi-w.lo));
}

fn winner(plane:u32,w:Window)->u32{
    var best=index3(plane,w.lo,p.input);
    var peak=src[best];
    for(var z=w.lo.x;z<w.hi.x;z+=p.dilation.x) {
        for(var y=w.lo.y;y<w.hi.y;y+=p.dilation.y) {
            for(var x=w.lo.z;x<w.hi.z;x+=p.dilation.z) {
                let i=index3(plane,vec3u(z,y,x),p.input);
                let v=src[i];
                if v>peak || isnan64(v) {best=i;peak=v;}
            }
        }
    }
    return best;
}

@group(0) @binding(3) var<storage, read_write> indices:array<u32>;
@compute @workgroup_size(128)
fn max_with_indices(@builtin(global_invocation_id) gid:vec3u){
    let id=gid.x+gid.y*65535u*128u;
    let plane=id/product(p.output);
    if plane>=p.planes {return;}
    let best=winner(plane,bounds(coords(id,p.output)));
    indices[id]=best;
    dst[id]=src[best];
}

@compute @workgroup_size(128)
fn forward(@builtin(global_invocation_id) gid:vec3u) {
    let id=gid.x+gid.y*65535u*128u;
    let plane=id/product(p.output);
    if plane>=p.planes {return;}
    let pos=coords(id,p.output);
    let w=forward_window(plane,pos);
    let lp=(p.flags&LP)!=0u;
    if (p.flags&MAXIMUM)!=0u {
        let best=winner(plane,w);
        save[id]=f64(best);
        dst[id]=src[best];
        return;
    }
    var acc:f64=0.;
    for(var z=w.lo.x;z<w.hi.x;z++) {
        for(var y=w.lo.y;y<w.hi.y;y++) {
            for(var x=w.lo.z;x<w.hi.z;x++) {
                var v=src[index3(plane,vec3u(z,y,x),p.input)];
                if lp {v=pow64(v,p.exponent);}
                acc+=v;
            }
        }
    }
    if lp {
        acc*=lp_factor(w);
        save[id]=acc;
        acc=pow64(acc,1./p.exponent);
    } else {
        acc/=f64(denominator(pos,w));
    }
    dst[id]=acc;
}

@compute @workgroup_size(128)
fn jvp(@builtin(global_invocation_id) gid:vec3u) {
    let id=gid.x+gid.y*65535u*128u;
    let plane=id/product(p.output);
    if plane>=p.planes {return;}
    if (p.flags&MAXIMUM)!=0u {
        dst[id]=seed[u32(saved[id])];
        return;
    }
    let w=bounds(coords(id,p.output));
    let s=saved[id];
    var ds:f64=0.;
    if s!=0. {
        for(var z=w.lo.x;z<w.hi.x;z++) {
            for(var y=w.lo.y;y<w.hi.y;y++) {
                for(var x=w.lo.z;x<w.hi.z;x++) {
                    let i=index3(plane,vec3u(z,y,x),p.input);
                    ds+=pow64(src[i],p.exponent-1.)*seed[i];
                }
            }
        }
        ds*=lp_factor(w)*pow64(s,1./p.exponent-1.);
    }
    dst[id]=ds;
}

// Gather contributions in window order. No floating point atomics are required.
@compute @workgroup_size(128)
fn backward(@builtin(global_invocation_id) gid:vec3u) {
    let id=gid.x+gid.y*65535u*128u;
    let plane=id/product(p.input);
    if plane>=p.planes {return;}
    let windows=windows_for(plane,coords(id,p.input));
    let q=p.exponent;
    var slope:f64=0.;
    var dslope:f64=0.;
    if (p.flags&LP)!=0u {
        slope=pow64(src[id],q-1.);
        if p.curvature!=0u && q!=1. {
            dslope=(q-1.)*pow64(src[id],q-2.)*dx[id];
        }
    }
    var sum:f64=0.;
    for(var z=windows.lo.x;z<windows.hi.x;z++) {
        for(var y=windows.lo.y;y<windows.hi.y;y++) {
            for(var x=windows.lo.z;x<windows.hi.z;x++) {
                let pos=vec3u(z,y,x);
                let out=index3(plane,pos,p.output);
                if (p.flags&MAXIMUM)!=0u {
                    if u32(saved[out])==id {sum+=seed[out];}
                } else if (p.flags&LP)!=0u {
                    let s=saved[out];
                    if s==0. {continue;}
                    let f=lp_factor(bounds(pos));
                    let a=f*pow64(s,1./q-1.);
                    if p.curvature!=0u {
                        let da=(1.-q)*f*tangent[out]/s;
                        sum+=seed[out]*(slope*da+dslope*a);
                    } else {
                        sum+=seed[out]*slope*a;
                    }
                } else {
                    sum+=seed[out]/f64(denominator(pos,bounds(pos)));
                }
            }
        }
    }
    dst[id]=sum;
}

// Each aligned 2x2 tile has four independent writes. Reuse the original
// (absolute) max index, including ties and NaNs, in the reverse sweep.
@compute @workgroup_size(128)
fn tile_forward(@builtin(global_invocation_id) gid:vec3u) {
    let id=gid.x+gid.y*65535u*128u;
    if id>=p.planes*product(p.output) {return;}
    let i=id/p.output.z*2u*p.input.z+id%p.output.z*2u;
    if (p.flags&MAXIMUM)!=0u {
        var best=i;
        var peak=src[i];
        for(var j=1u;j<4u;j++) {
            let ix=i+(j/2u)*p.input.z+j%2u;
            let v=src[ix];
            if v>peak || isnan64(v) {peak=v;best=ix;}
        }
        save[id]=f64(best);
        dst[id]=peak;
    } else {
        dst[id]=((src[i]+src[i+1u])+src[i+p.input.z]+src[i+p.input.z+1u])*0.25;
    }
}

@compute @workgroup_size(128)
fn tile_backward(@builtin(global_invocation_id) gid:vec3u) {
    let id=gid.x+gid.y*65535u*128u;
    if id>=p.planes*product(p.output) {return;}
    let i=id/p.output.z*2u*p.input.z+id%p.output.z*2u;
    if (p.flags&MAXIMUM)!=0u {
        let best=u32(saved[id]);
        let g=src[id];
        dst[i]=select(0.,g,best==i);
        dst[i+1u]=select(0.,g,best==i+1u);
        dst[i+p.input.z]=select(0.,g,best==i+p.input.z);
        dst[i+p.input.z+1u]=select(0.,g,best==i+p.input.z+1u);
    } else {
        let g=src[id]*0.25;
        dst[i]=g;
        dst[i+1u]=g;
        dst[i+p.input.z]=g;
        dst[i+p.input.z+1u]=g;
    }
}
