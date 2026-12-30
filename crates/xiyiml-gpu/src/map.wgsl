struct Params {
    count:u32, op:u32, rank:u32, backward:u32,
    a:f32, b:f32, pad:vec2u,
    dims:array<vec4u,2>, left:array<vec4u,2>, right:array<vec4u,2>,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage,read> x: array<f32>;
@group(0) @binding(2) var<storage,read> y: array<f32>;
@group(0) @binding(3) var<storage,read_write> result: array<f32>;

fn sigmoid(t:f32)->f32 {
    let e=exp(-abs(t));
    return select(e,1.,t>=0.)/(1.+e);
}
fn softplus(t:f32)->f32 {
    let e=exp(-abs(t));
    let v=1.+e;
    return max(t,0.)+select(log(v)*e/(v-1.),e,v==1.);
}
fn cdf(v:f32)->f32 {
    let t=1./(1.+0.2316419*abs(v));
    let tail=0.3989422804014327*exp(-0.5*v*v)*t*
        (0.31938153+t*(-0.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));
    return select(tail,1.-tail,v>=0.);
}

fn binary_indices(i:u32)->vec2u {
    var l=i;
    var r=i;
    if p.rank!=0u {
        var idx=i;
        l=0u;
        r=0u;
        for (var j=0u; j<p.rank; j++) {
            let n=p.dims[j/4u][j%4u];
            l+=(idx%n)*p.left[j/4u][j%4u];
            r+=(idx%n)*p.right[j/4u][j%4u];
            idx/=n;
        }
    }
    return vec2u(l,r);
}
fn log_one_plus(t:f32)->f32 {
    let u=1.+t;
    if u==1. {return t;}
    if abs(t)<0.5 {return log(u)*(t/(u-1.));}
    return log(u);
}
fn exp_minus_one(t:f32)->f32 {
    if abs(t)<0.1 {return t*(1.+t*(0.5+t*(1./6.+t*(1./24.+t*(1./120.+t/720.)))));}
    return exp(t)-1.;
}
fn signed_asinh(t:f32)->f32 {
    let a=abs(t);
    if a>1e18 {return sign(t)*(log(a)+0.6931471805599453);}
    return sign(t)*log_one_plus(a+a*a/(1.+sqrt(1.+a*a)));
}
fn positive_acosh(t:f32)->f32 {
    if t>1e18 {return log(t)+0.6931471805599453;}
    return log_one_plus(t-1.+sqrt((t-1.)*(t+1.)));
}
fn power(x0:f32,e:f32)->f32 {
    if e==0. {return 1.;}
    if e==1. {return x0;}
    if e==2. {return x0*x0;}
    if e==3. {return x0*x0*x0;}
    if x0<0. && e!=trunc(e) {return bitcast<f32>(0x7fc00000u);}
    let negative=(bitcast<u32>(x0)>>31u)!=0u && abs(e)%2.==1.;
    var value=0.;
    if x0!=0. {value=pow(abs(x0),e);}
    else if e<0. {value=bitcast<f32>(0x7f800000u);}
    return select(value,-value,negative);
}
fn norm_pair(a:f32,b:f32)->f32 {
    let h=max(abs(a),abs(b));
    if h==0. || bitcast<u32>(h)==0x7f800000u {return h;}
    let v=min(abs(a),abs(b))/h;
    return h*sqrt(1.+v*v);
}
fn scalar(t:f32, d:bool, op:u32, pa:f32, pb:f32)->f32 {
    switch op {
        case 0u: {
            // Preserve both signed zeros and NaNs even on drivers that contract
            // a floating select into a maximum operation.
            let bits=bitcast<u32>(t);
            let negative=bits>0x80000000u && bits<=0xff800000u;
            return select(bitcast<f32>(select(bits,0u,negative)),select(1.,0.,t<=0.),d);
        }
        case 1u: { let s=sigmoid(t); return select(s,s*(1.-s),d); }
        case 2u: { let s=tanh(t); return select(s,1.-s*s,d); }
        case 3u: { let s=sigmoid(t); return select(t*s,s*(1.+t*(1.-s)),d); }
        case 4u: {
            let f=cdf(t);
            return select(t*f,f+t*0.3989422804014327*exp(-0.5*t*t),d);
        }
        case 5u: {
            let k=0.7978845608;
            let z=0.044715*t*t;
            let f=tanh(k*t*(1.+z));
            return select(0.5*t*(1.+f),0.5*(1.+f+t*(1.-f*f)*k*(1.+3.*z)),d);
        }
        case 6u: {
            let nan=(bitcast<u32>(t)&0x7fffffffu)>0x7f800000u;
            let bounded=select(clamp(t,pa,pb),t,nan);
            return select(bounded,select(0.,1.,t>pa && t<pb),d);
        }
        case 7u: { let s=select(pa,1.,t>0.); return select(t*s,s,d); }
        case 8u: {
            if t > 0. {return select(t,1.,d)*pb;}
            return pb*pa*select(exp_minus_one(t),exp(t),d);
        }
        case 9u: {
            let v=pa*t;
            if v>pb {return select(t,1.,d);}
            return select(softplus(v)/pa,sigmoid(v),d);
        }
        case 10u: {
            let f=tanh(softplus(t));
            return select(t*f,f+t*sigmoid(t)*(1.-f*f),d);
        }
        case 11u: {return select(clamp(t+3.,0.,6.)/6.,select(0.,1./6.,abs(t)<3.),d);}
        case 12u: {return select(t*clamp(t+3.,0.,6.)/6.,select(select(0.,1.,t>=3.),t/3.+0.5,abs(t)<3.),d);}
        case 13u: {return select(-softplus(-t),sigmoid(-t),d);}
        case 14u: {let a=1.+abs(t); return select(t/a,1./(a*a),d);}
        case 15u: {return t*pa+pb;}
        case 16u: {return abs(t);}
        case 17u: {return t*t;}
        case 18u: {return sqrt(t);}
        case 19u: {return exp(t);}
        case 20u: {return log(t);}
        case 21u: {return sin(t);}
        case 22u: {return cos(t);}
        case 23u: {return select(1./t,-1./(t*t),d);}
        case 24u: {return inverseSqrt(t);}
        case 25u: {return floor(t);}
        case 26u: {return ceil(t);}
        case 27u: {return round(t);}
        case 28u: {return sign(t);}
        case 29u: {
            if t>0. {return select(t,1.,d);}
            let z=t/pa;
            if d {return exp(z);}
            if abs(z)<0.01 {return t*(1.+z*(0.5+z*(1./6.+z/24.)));}
            return pa*(exp(z)-1.);
        }
        case 30u: {return select(select(t,1.,d),select(pb,0.,d),t<=pa);}
        case 31u: {
            if abs(t)<=pa {
                if d || pb==0. {return 0.;}
                return bitcast<f32>(bitcast<u32>(t)&0x80000000u);
            }
            if d {return 1.;}
            if pb==0. {return t;}
            return select(t+pa,t-pa,t>pa);
        }
        case 42u: {return select(trunc(t),0.,d);}
        case 43u: {return select(t-trunc(t),1.,d);}
        case 44u: {return select(-t,-1.,d);}
        case 45u: {return exp2(t)*select(1.,0.6931471805599453,d);}
        case 46u: {return select(log2(t),1.4426950408889634/t,d);}
        case 47u: {return select(log2(t)*0.3010299956639812,0.4342944819032518/t,d);}
        case 48u: {return select(log_one_plus(t),1./(1.+t),d);}
        case 49u: {return select(exp_minus_one(t),exp(t),d);}
        case 50u: {return select(tan(t),1./(cos(t)*cos(t)),d);}
        case 51u: {return select(atan(t),1./(1.+t*t),d);}
        case 52u: {return select(sinh(t),cosh(t),d);}
        case 53u: {return select(cosh(t),sinh(t),d);}
        case 54u: {return select(2.*cdf(t*1.4142135623730951)-1.,1.1283791670955126*exp(-t*t),d);}
        case 55u: {return select(atan2(t,sqrt(1.-t*t)),inverseSqrt(1.-t*t),d);}
        case 56u: {return select(atan2(sqrt(1.-t*t),t),-inverseSqrt(1.-t*t),d);}
        case 57u: {return select(signed_asinh(t),inverseSqrt(1.+t*t),d);}
        case 58u: {return select(positive_acosh(t),inverseSqrt(t*t-1.),d);}
        case 59u: {return select(0.5*(log_one_plus(t)-log_one_plus(-t)),1./(1.-t*t),d);}
        case 62u: {let a=tanh(t);return select(t-a,a*a,d);}
        case 63u: {
            if !d {return power(t,pa);}
            if pa==0. {return 0.;}
            return pa*power(t,pa-1.);
        }
        case 60u: {return select(clamp(t,pa,pb),select(0.,1.,t>=pa && t<=pb),d);}
        default: {return t;}
    }
}

fn unary(t:f32, d:bool)->f32 {
    return scalar(t,d,p.op,p.a,p.b);
}

// The three eight-word fields hold operation ids and both scalar coefficients.
@compute @workgroup_size(256)
fn pointwise(@builtin(global_invocation_id) gid:vec3u) {
    let i=gid.x+gid.y*65535u*256u;
    if i>=p.count {return;}
    var v=x[i];
    var values:array<f32,8>;
    for(var j=0u; j<p.rank; j++){
        if p.backward!=0u {values[j]=v;}
        let k=j/4u;
        let l=j%4u;
        v=scalar(v,false,p.dims[k][l],bitcast<f32>(p.left[k][l]),bitcast<f32>(p.right[k][l]));
    }
    if p.backward==0u {result[i]=v;return;}
    var grad=y[i];
    for(var end=p.rank;end>0u;end--){
        let j=end-1u;
        let k=j/4u;
        let l=j%4u;
        let op=p.dims[k][l];
        let a=bitcast<f32>(p.left[k][l]);
        let t=values[j];
        grad=pullback(t,v,grad,op,a,bitcast<f32>(p.right[k][l]));
        v=t;
    }
    result[i]=grad;
}

@compute @workgroup_size(256)
fn map_values(@builtin(global_invocation_id) gid:vec3u) {
    let i=gid.x+gid.y*65535u*256u;
    if i>=p.count {return;}
    if p.op==39u {
        let left=p.dims[0].x;
        let right=p.dims[0].y;
        let block=i/(left+right);
        let offset=i%(left+right);
        if offset<left {result[i]=x[block*left+offset];}
        else {result[i]=y[block*right+(offset-left)];}
        return;
    }
    if p.op==41u {
        let width=p.dims[0].y;
        let col=i%width;
        let start=p.dims[0].z;
        let count=p.dims[0].x;
        if col>=start && col<start+count {result[i]=x[(i/width)*count+(col-start)];}
        else {result[i]=0.;}
        return;
    }
    if p.op==40u {
        let row=p.dims[0].x;
        result[i]=x[(i/row)*p.dims[0].y+p.dims[0].z+i%row];
        return;
    }
    if p.op==62u || p.op==63u || p.op<32u || (p.op>=42u && p.op<=60u) {
        var value=unary(x[i],p.backward!=0u);
        if p.backward!=0u {
            if p.op>=25u && p.op<=28u {value=0.;}
            else {value*=y[i];}
        }
        result[i]=value;
        return;
    }
    let indices=binary_indices(i);
    let l=indices.x;
    let r=indices.y;
    let a=x[l];
    if p.op==38u {result[i]=a;return;}
    let b=y[r];
    result[i]=pair(a,b,p.op);
}

fn pair(a:f32,b:f32,op:u32)->f32 {
    switch op {
        case 32u: {return a+b;}
        case 33u: {return a-b;}
        case 34u: {return a*b;}
        case 35u: {return a/b;}
        case 36u: {return select(min(a,b),a+b,a!=a || b!=b);}
        case 37u: {return select(max(a,b),a+b,a!=a || b!=b);}
        case 61u: {return atan2(a,b);}
        case 64u,65u: {
            if a==b && abs(a)==bitcast<f32>(0x7f800000u) {return a;}
            let s=select(1.,0.6931471805599453,op==65u);
            return max(a,b)+log_one_plus(exp(-abs(a-b)*s))/s;
        }
        case 66u: {return norm_pair(a,b);}
        default: {return max(a,b);}
    }
}

@group(0) @binding(4) var<storage,read> extra:array<f32>;
@group(0) @binding(5) var<storage,read_write> value_grad:array<f32>;

@compute @workgroup_size(256)
fn gated(@builtin(global_invocation_id) gid:vec3u) {
    let i=gid.x+gid.y*65535u*256u;
    if i>=p.count {return;}
    var v=unary(x[i],false)*y[i];
    if p.rank!=0u { v+=extra[i]; }
    result[i]=v;
}

@compute @workgroup_size(256)
fn gated_vjp(@builtin(global_invocation_id) gid:vec3u) {
    let i=gid.x+gid.y*65535u*256u;
    if i>=p.count {return;}
    let upstream=extra[i];
    result[i]=(upstream*y[i])*unary(x[i],true);
    value_grad[i]=upstream*unary(x[i],false);
}

@compute @workgroup_size(256)
fn binary_vjp(@builtin(global_invocation_id) gid:vec3u) {
    let i=gid.x+gid.y*65535u*256u;
    if i>=p.count {return;}
    let indices=binary_indices(i);
    let a=x[indices.x];
    let b=y[indices.y];
    let g=extra[i];
    let d=pair_grad(a,b,g,p.op);
    result[i]=d.x;
    value_grad[i]=d.y;
}

fn pair_grad(a:f32,b:f32,g:f32,op:u32)->vec2f {
    switch op {
        case 32u: {return vec2f(g);}
        case 33u: {return vec2f(g,-g);}
        case 34u: {return vec2f(g*b,g*a);}
        case 35u: {return vec2f(g/b,-g*(a/b)/b);}
        case 64u,65u: {
            let d=(a-b)*select(1.,0.6931471805599453,op==65u);
            let e=exp(-abs(d));
            let r=g/(1.+e);
            return select(vec2f(r*e,r),vec2f(r,r*e),d>=0.);
        }
        case 66u: {
            let h=norm_pair(a,b);
            return g*(vec2f(a,b)/h);
        }
        case 61u: {
            let radius=a*a+b*b;
            if radius==0. {return vec2f(0.);}
            return (g*vec2f(b,-a))*(1./radius);
        }
        default: {
            if a==b {return vec2f(0.5*g);}
            if a!=a || b!=b {return vec2f(g);}
            return select(vec2f(0.,g),vec2f(g,0.),(a>b)==(op==37u));
        }
    }
}

fn pullback(t:f32,v:f32,seed:f32,op:u32,a:f32,b:f32)->f32 {
    var grad=seed;
    switch op {
        case 15u: {grad*=a;}
        case 16u: {grad*=sign(t);}
        case 17u: {grad=grad*t*2.;}
        case 18u: {grad=grad/v*0.5;}
        case 19u: {grad*=v;}
        case 20u: {grad/=t;}
        case 21u: {grad*=cos(t);}
        case 22u: {grad=grad*sin(t)*(-1.);}
        case 24u: {grad=grad*v/t*(-0.5);}
        case 25u,26u,27u,28u: {grad=0.;}
        default: {grad*=scalar(t,true,op,a,b);}
    }
    return grad;
}

// Forward and reverse of a single-input expression with shared subexpressions.
// A zero right slot denotes a unary instruction, otherwise the slot is biased by one.
@compute @workgroup_size(256)
fn branches(@builtin(global_invocation_id) gid:vec3u) {
    let i=gid.x+gid.y*65535u*256u;
    if i>=p.count {return;}
    var v:array<f32,9>;
    v[0]=x[i];
    for(var j=0u;j<p.rank;j++){
        let inst=p.dims[j/4u][j%4u];
        let op=inst&255u;
        let a=(inst>>8u)&255u;
        let b=inst>>16u;
        if b>0u {
            v[j+1u]=pair(v[a],v[b-1u],op);
        } else {
            v[j+1u]=scalar(v[a],false,op,bitcast<f32>(p.left[j/4u][j%4u]),bitcast<f32>(p.right[j/4u][j%4u]));
        }
    }
    if p.backward==0u {result[i]=v[p.rank];return;}
    var grad:array<f32,9>;
    grad[p.rank]=y[i];
    for(var end=p.rank;end>0u;end--){
        let j=end-1u;
        let inst=p.dims[j/4u][j%4u];
        let op=inst&255u;
        let a=(inst>>8u)&255u;
        let b=inst>>16u;
        if b>0u {
            let d=pair_grad(v[a],v[b-1u],grad[end],op);
            grad[a]+=d.x;
            grad[b-1u]+=d.y;
        } else {
            grad[a]+=pullback(v[a],v[end],grad[end],op,bitcast<f32>(p.left[j/4u][j%4u]),bitcast<f32>(p.right[j/4u][j%4u]));
        }
    }
    result[i]=grad[0];
}
