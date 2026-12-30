struct Params {
    input: vec3u, flags: u32,
    output: vec3u, divisor: u32,
    kernel: vec3u, exponent: f32,
    stride: vec3u, planes: u32,
    pad: vec3u, format: u32,
    dilation: vec3u, count: u32,
}
@group(0) @binding(0) var<uniform> p: Params;
fn divisor(i:vec3u, w:Window) -> f32 {
    return f32(denominator(i,w));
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
    var peak=pool_input(best);
    for(var z=w.lo.x;z<w.hi.x;z+=p.dilation.x) {
        for(var y=w.lo.y;y<w.hi.y;y+=p.dilation.y) {
            for(var x=w.lo.z;x<w.hi.z;x+=p.dilation.z) {
                let id=index3(plane,vec3u(z,y,x),p.input);
                let v=pool_input(id);
                if v>peak || (bitcast<u32>(v)&0x7fffffffu)>0x7f800000u {
                    best=id;
                    peak=v;
                }
            }
        }
    }
    return best;
}
fn pool_value(id:u32,save:bool)->u32 {
    let plane=id/product(p.output);
    let pos=coords(id,p.output);
    let w=bounds(pos);
    if (p.flags&MAXIMUM)!=0u {
        let best=winner(plane,w);
        return select(bitcast<u32>(pool_input(best)),best,save);
    }
    let lp=(p.flags&LP)!=0u;
    var sum=0.;
    for(var z=w.lo.x;z<w.hi.x;z++) {
        for(var y=w.lo.y;y<w.hi.y;y++) {
            for(var x=w.lo.z;x<w.hi.z;x++) {
                var v=pool_input(index3(plane,vec3u(z,y,x),p.input));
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
    return bitcast<u32>(sum);
}

// Each input gathers its contributions in lexicographic order, without atomics.
fn pool_gradient(id:u32)->f32 {
    let plane=id/product(p.input);
    let windows=inverse(coords(id,p.input));
    var sum=0.;
    for(var z=windows.lo.x;z<windows.hi.x;z++) {
        for(var y=windows.lo.y;y<windows.hi.y;y++) {
            for(var x=windows.lo.z;x<windows.hi.z;x++) {
                let pos=vec3u(z,y,x);
                let out=index3(plane,pos,p.output);
                if (p.flags&MAXIMUM)!=0u {
                    if aux[out]==id {sum+=pool_seed(out);}
                } else if (p.flags&LP)!=0u {
                    let s=bitcast<f32>(aux[out]);
                    if s!=0. {
                        let w=bounds(pos);
                        let f=f32(product(p.kernel))/f32(product(w.hi-w.lo));
                        sum+=pool_seed(out)*f*power(s,1./p.exponent-1.)*power(pool_input(id),p.exponent-1.);
                    }
                } else {sum+=pool_seed(out)/divisor(pos,bounds(pos));}
            }
        }
    }
    return sum;
}
