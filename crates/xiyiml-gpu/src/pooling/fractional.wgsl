fn samples_for(plane:u32) -> vec3f {
    let i=plane*p.divisor;
    if p.divisor==2u {return vec3f(0.,pool_sample(i+1u),pool_sample(i));}
    return vec3f(pool_sample(i),pool_sample(i+1u),pool_sample(i+2u));
}
fn starts(pos:vec3u, r:vec3f) -> vec3u {
    let alpha=bitcast<vec3f>(p.stride);
    let end=p.input-p.kernel;
    let offset=vec3u((vec3f(pos)+r)*alpha)-vec3u(r*alpha);
    return select(min(offset,end),end,pos+1u==p.output);
}
fn fractional_winner(id:u32,plane:u32)->u32 {
    let lo=starts(coords(id,p.output),samples_for(plane));
    return winner(plane,Window(lo,lo+p.kernel));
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
fn fractional_gradient(id:u32)->f32 {
    let plane=id/product(p.input);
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
                if aux[out]==local {sum+=pool_input(out);}
            }
        }
    }
    return sum;
}
