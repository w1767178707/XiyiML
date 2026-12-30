fn vector_inf()->Real{return Real(bitcast<f32>(0x7f800000u));}
struct Config {
    count:u32, width:u32, stride:u32, mode:u32,
    left:u32, right:u32, order:Real, epsilon:Real,
}
@group(0) @binding(0) var<uniform> p: Config;
@group(0) @binding(1) var<storage,read> x:array<Real>;
@group(0) @binding(2) var<storage,read> y:array<Real>;
@group(0) @binding(3) var<storage,read_write> out:array<Real>;
@group(0) @binding(4) var<storage,read> seed:array<Real>;

fn offset(id: vec3u) -> u32 { return id.x + id.y * 65535u * 128u; }
fn triangle(i:u32) -> u32 {
    let j=2u*p.left-i-1u;
    return select((i/2u)*j, i*(j/2u), (i&1u)==1u);
}
fn starts(i:u32) -> vec2u {
    if p.mode<3u { return vec2u((i/p.stride)*p.stride*p.width+i%p.stride,0u); }
    if p.mode==3u {
        var a=0u;
        var b=p.left-1u;
        while b>a+1u {
            let m=(a+b)/2u;
            if triangle(m)<=i {a=m;} else {b=m;}
        }
        return vec2u(a,a+1u+(i-triangle(a)))*p.width;
    }
    let batch=i/(p.left*p.right);
    return vec2u(i/p.right,batch*p.right+i%p.right)*p.width;
}
fn elem(pos:vec2u,j:u32) -> Real {
    let v=x[pos.x+j*p.stride];
    if p.mode<3u { return v; }
    return v-y[pos.y+j];
}
fn infinite() -> bool {return abs(p.order)==vector_inf();}

// Scale by an extreme magnitude before exponentiation, keeping terms in [0,1].
fn norm(pos:vec2u) -> Real {
    var peak=select(0.,vector_inf(),p.order<0.);
    var nz=0u;
    for(var j=0u;j<p.width;j++){
        let v=abs(elem(pos,j));
        if (v!=v && p.order!=0.) {return v;}
        nz+=u32(v!=0.);
        peak=select(max(peak,v),min(peak,v),p.order<0.);
    }
    if p.order==0. {return Real(nz);}
    if infinite() || peak==0. || peak==vector_inf() {return peak;}
    var total:Real=0.;
    for(var j=0u;j<p.width;j++){
        let v=abs(elem(pos,j))/peak;
        if v!=0. { total+=vector_pow(v,p.order); }
    }
    return peak*vector_pow(total,1./p.order);
}
fn slope(v:Real,n:Real) -> Real {
    if p.order==0. || n==0. || v==0. {return 0.;}
    if infinite() {return select(0.,sign(v),abs(v)==n);}
    return sign(v)*vector_pow(abs(v)/n,p.order-1.);
}

@compute @workgroup_size(128)
fn vector(@builtin(global_invocation_id) id:vec3u) {
    let i=offset(id);
    if i>=p.count {return;}
    let pos=starts(i);
    let n=norm(pos);
    if p.mode==0u || p.mode>=3u {out[i]=n; return;}
    for(var j=0u;j<p.width;j++){
        let at=pos.x+j*p.stride;
        out[at]=x[at]/max(n,p.epsilon);
    }
}

@compute @workgroup_size(128)
fn vector_grad(@builtin(global_invocation_id) id:vec3u) {
    let i=offset(id);
    if i>=p.count {return;}
    let pos=starts(i);
    let n=norm(pos);
    let d=max(n,p.epsilon);
    var dot:Real=0.;
    var ties=0u;
    for(var j=0u;j<p.width;j++){
        let at=pos.x+j*p.stride;
        if p.mode!=0u {dot+=seed[at]*(x[at]/d);}
        ties+=u32(abs(x[at])==n);
    }
    for(var j=0u;j<p.width;j++){
        let at=pos.x+j*p.stride;
        var v=slope(x[at],n);
        if infinite() && ties>0u {v/=Real(ties);}
        if p.mode==0u {out[at]=seed[i]*v;}
        else {
            // Cosine similarity records the unclamped norm's derivative.
            if p.mode==1u && n<p.epsilon {v=0.;}
            out[at]=(seed[at]-dot*v)/d;
        }
    }
}

@group(0) @binding(5) var<storage,read> distances:array<Real>;
// Each lane accumulates one input adjoint, with no [batch,P,R,M] temporary.
@compute @workgroup_size(128)
fn distance_grad(@builtin(global_invocation_id) id:vec3u) {
    let i=offset(id);
    if i>=p.count {return;}
    let col=i%p.width;
    let row=(i/p.width)%p.left;
    let batch=i/(p.width*p.left);
    var sum:Real=0.;
    for(var j=0u;j<p.right;j++){
        var at=batch*p.left*p.right+row*p.right+j;
        if p.mode==3u {
            if j==row {continue;}
            at=triangle(min(j,row))+max(j,row)-min(j,row)-1u;
        } else if p.mode==5u {at=batch*p.left*p.right+j*p.left+row;}
        let diff=x[i]-y[(batch*p.right+j)*p.width+col];
        sum+=seed[at]*slope(diff,distances[at]);
    }
    out[i]=sum;
}

@group(0) @binding(3) var<storage,read> stream: array<vec2u>;
@group(0) @binding(1) var<storage,read_write> counter: array<vec2u>;
@compute @workgroup_size(128)
fn advance_rng(@builtin(local_invocation_index) lane:u32){
    if lane==0u {counter[0]=advance(counter[0],p.width);}
}

@group(0) @binding(2) var<storage,read_write> values:array<Real>;
@compute @workgroup_size(128)
fn sample(@builtin(global_invocation_id) id:vec3u) {
    let i=offset(id);
    if i>=p.count {return;}
    if p.mode==0u {
        values[i]=Real(u32(x[i/p.width])==i%p.width);
    } else if p.mode==1u {
        let bits=random_bits(advance(stream[0],i+1u));
        let u=clamp(Real(bits.y)*0x1p-32+Real(bits.x&0xfffff800u)*0x1p-64,0x1p-52,UNIFORM_MAX);
        values[i]=(x[i]-vector_log(-vector_log(u)))/p.epsilon;
    } else {
        let start=(i/p.stride)*p.stride*p.width+i%p.stride;
        var winner=start;
        for(var j=1u;j<p.width;j++){
            let at=start+j*p.stride;
            if x[at]>x[winner] {winner=at;}
        }
        for(var j=0u;j<p.width;j++){
            let at=start+j*p.stride;
            values[at]=Real(at==winner);
        }
    }
}
