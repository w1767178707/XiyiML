// Triples are value, first derivative, second derivative. The same formula
// serves forward, JVP, VJP and the nonlinear term of the graph HVP.
fn scalar64(op:u32,t:f64,a:f64,b:f64)->R3 {
    switch op {
        case 64u: {
            let density=real_exp(-0.5*t*t);
            let c=0.5*density*scaled_erfc64(min(abs(t)*0.7071067811865475244,27.25));
            let p=select(c,1.0-c,t>0.0);
            let z=0.39894228040143267794*density;
            return R3(t*p,p+t*z,(2.0-t*t)*z);
        }
        case 65u: {
            let k=f64(0.79788456080286535588);
            let z=0.044715*t*t;
            let h=tanh64(k*t*(1.0+z));
            let d=k*(1.0+3.0*z);
            return R3(0.5*t*(1.0+h),0.5*(1.0+h+t*(1.0-h*h)*d),(1.0-h*h)*(d+3.0*k*z-t*h*d*d));
        }
        case 66u: {
            if isnan64(t){return R3(t,1.0,0.0);}
            return R3(clamp(t,a,b),f64(t>a && t<b),0.0);
        }
        case 67u: {
            let k=f64(1.0507009873554804934);
            let h=k*1.6732632423543772848;
            if t>0.0 {return R3(k*t,k,0.0);}
            return R3(h*expm1_64(t),h*real_exp(t),h*real_exp(t));
        }
        case 68u: {
            let h=tanh64(softplus64(t));
            let s=logistic64(t);
            let u=s*(1.0-h*h);
            return R3(t*h,h+t*u,u*(2.0+t*(1.0-s-2.0*h*s)));
        }
        case 69u: {
            let z=1.0/(1.0+abs(t));
            return R3(t*z,z*z,-2.0*sign(t)*z*z*z);
        }
        case 70u: {let h=tanh64(t);return R3(t-h,h*h,2.0*h*(1.0-h*h));}
        // CUDA PyTorch uses its binary32-rounded reciprocal of six for
        // both forward kernels and hardsigmoid_backward, even for doubles.
        case 71u: {
            if isnan64(t){return R3(t,0.0,0.0);}
            let k=f64(0.16666667163372039794921875);
            return R3(clamp(t+3.0,0.0,6.0)*k,f64(abs(t)<3.0)*k,0.0);
        }
        case 72u: {
            if isnan64(t){return R3(t,1.0,0.0);}
            if t<=-3.0 {return R3(0.0);}
            let y=t*min(t+3.0,6.0)*0.16666667163372039794921875;
            if t>=3.0 {return R3(y,1.0,0.0);}
            return R3(y,t/3.0+0.5,1.0/3.0);
        }
        case 73u: {let s=logistic64(-t);return R3(-softplus64(-t),s,s*(s-1.0));}
        case 74u: {
            if t>0.0 {return R3(t,1.0,0.0);}
            let s=real_exp(t/a);
            return R3(a*expm1_64(t/a),s,s/a);
        }
        case 75u: {
            if t>0.0 {return R3(t,1.0,0.0);}
            let s=a*real_exp(t);
            return R3(a*expm1_64(t),s,s);
        }
        case 76u: {let d=select(a,1.0,t>0.0);return R3(d*t,d,0.0);}
        case 77u: {return R3(select(t,b,t<=a),f64(!(t<=a)),0.0);}
        case 78u: {
            if abs(t)<=a {return R3(0.0);}
            return R3(t-sign(t)*b,1.0,0.0);
        }
        case 79u: {
            if a*t>b {return R3(t,1.0,0.0);}
            let s=logistic64(a*t);
            return R3(softplus64(a*t)/a,s,a*s*(1.0-s));
        }
        case 112u: {return R3(abs(t),sign(t),0.0);}
        case 113u: {return R3(log64(t),1.0/t,-1.0/(t*t));}
        case 114u: {let h=1.0/sqrt(t);return R3(h,-0.5*h/t,0.75*h/(t*t));}
        case 115u: {return R3(1.0/t,-1.0/(t*t),2.0/(t*t*t));}
        case 116u: {return R3(floor(t),0.0,0.0);}
        case 117u: {return R3(ceil(t),0.0,0.0);}
        case 118u: {return R3(round(t),0.0,0.0);}
        case 119u: {return R3(sign(t),0.0,0.0);}
        case 120u: {return R3(trunc(t),0.0,0.0);}
        case 121u: {return R3(t-trunc(t),1.0,0.0);}
        case 122u: {let v=real_exp(t*a);return R3(v,v*a,v*a*a);}
        case 123u: {return R3(a*log64(t),a/t,-a/(t*t));}
        case 124u: {let s=1.0/(1.0+t);return R3(log1p64(t),s,-s*s);}
        case 125u: {return R3(expm1_64(t),real_exp(t),real_exp(t));}
        case 126u: {return R3(select(clamp(t,a,b),t,isnan64(t)),f64(t>=a && t<=b),0.0);}
        case 127u: {
            if a==0.0 {return R3(1.0,0.0,0.0);}
            if a==1.0 {return R3(t,1.0,0.0);}
            return R3(pow64(t,a),a*pow64(t,a-1.0),a*(a-1.0)*pow64(t,a-2.0));
        }
        case 160u: {let v=sincos64(t);return R3(v.x,v.y,-v.x);}
        case 161u: {let v=sincos64(t);return R3(v.y,-v.x,-v.y);}
        case 162u: {let v=sincos64(t);let h=v.x/v.y;let s=1.0+h*h;return R3(h,s,2.0*h*s);}
        case 163u: {let s=1.0/(1.0+t*t);return R3(atan64(t),s,-2.0*t*s*s);}
        case 164u,165u: {
            // exp(t) can overflow even though exp(t)/2 is representable.
            if abs(t)>700.0 {
                let c=real_exp(abs(t)-0.6931471805599453094);
                let h=sign(t)*c;
                return select(R3(h,c,h),R3(c,h,c),op==165u);
            }
            let u=expm1_64(t);
            let v=expm1_64(-t);
            let h=(u-v)*0.5;
            let c=(u+v)*0.5+1.0;
            return select(R3(h,c,h),R3(c,h,c),op==165u);
        }
        case 166u: {
            let s=1.1283791670955125739*real_exp(-t*t);
            return R3(sign(t)*(1.0-erfc_pos64(abs(t))),s,-2.0*t*s);
        }
        case 167u,168u: {
            let v=sqrt((1.0-t)*(1.0+t));
            let h=atan64(t/v);
            let s=select(1.0/v,-1.0/v,op==168u);
            return R3(select(h,1.5707963267948966192-h,op==168u),s,t*s*s*s);
        }
        case 169u,170u: {
            let z=abs(t);
            // For |t|>2^28 the correction to log(2|t|) is below a binary64
            // ulp. Compute reciprocals directly to avoid squaring the input.
            if z>268435456.0 && (t>0.0 || op==169u) {
                let inv=1.0/z;
                return R3(sign(t)*(log64(z)+0.6931471805599453094),inv,-sign(t)*inv*inv);
            }
            if op==170u {
                let v=sqrt((t-1.0)*(t+1.0));
                return R3(log64(t+v),1.0/v,-t/(v*v*v));
            }
            let v=sqrt(1.0+t*t);
            return R3(sign(t)*log1p64(z+z*z/(1.0+v)),1.0/v,-t/(v*v*v));
        }
        case 171u: {let s=1.0/(1.0-t*t);return R3(0.5*(log1p64(t)-log1p64(-t)),s,2.0*t*s*s);}
        case 173u: {
            if t>0.0 {return R3(1.0+t,1.0,0.0);}
            let q=1.0/(1.0-t);
            return R3(q,q*q,2.0*q*q*q);
        }
        case 172u: {
            if abs(t)<a {return R3(0.5*b*t*t,b*t,b);}
            return R3(a*b*(abs(t)-0.5*a),a*b*sign(t),0.0);
        }
        default: {return R3(nan64());}
    }
}

@compute @workgroup_size(64)
fn probability(@builtin(global_invocation_id) gid:vec3u){
    let row=index(gid);
    if row>=cfg.dims.x {return;}
    let stride=cfg.dims.z;
    let n=cfg.dims.y;
    let start=(row/stride)*n*stride+row%stride;
    let s=cfg.scale;
    var peak=s*x[start];
    for(var j=1u;j<n;j++){peak=max(peak,s*x[start+j*stride]);}
    if cfg.dims.w==2u && peak == -inf64() {
        for(var j=0u;j<n;j++){result[start+j*stride]=0.0;}
        return;
    }
    var total:f64=0.0;
    for(var j=0u;j<n;j++){
        let i=start+j*stride;
        let v=s*x[i]-peak;
        let p=real_exp(v);
        result[i]=select(p,v,cfg.dims.w==1u);
        total+=p;
    }
    let l=log64(total);
    for(var j=0u;j<n;j++){
        let i=start+j*stride;
        result[i]=select(result[i]/total,result[i]-l,cfg.dims.w==1u);
    }
}

// Partial derivatives ordered as value, da, db, daa, dab, dbb.
fn pair64(op:u32,a:f64,b:f64,part:u32)->f64 {
    if isnan64(a) || isnan64(b) {
        if op==212u && part==0u && (abs(a)==inf64() || abs(b)==inf64()){return inf64();}
        if op<=209u && part!=0u {return f64(part<3u);}
        return nan64();
    }
    if op<=209u {
        let keep=select((a<b),(a>b),op==209u);
        if part==0u {return select(b,a,keep);}
        if part>2u {return 0.0;}
        if a==b {return 0.5;}
        return f64(keep==(part==1u));
    }
    if op<=211u {
        let k=select(f64(1.0),0.6931471805599453094,op==211u);
        if part==0u {return logadd64(a,b,k);}
        let u=logistic64((a-b)*k);
        let v=logistic64((b-a)*k);
        if part<3u {return select(u,v,part==2u);}
        return select(k,-k,part==4u)*u*v;
    }
    let scale64=max(abs(a),abs(b));
    let t=min(abs(a),abs(b))/scale64;
    let r=select(scale64*sqrt(1.0+t*t),scale64,scale64==0.0 || scale64==inf64());
    let u=a/r;
    let v=b/r;
    if op==212u {
        switch part {
            case 0u:{return r;}
            case 1u:{return u;}
            case 2u:{return v;}
            case 3u:{return v*v/r;}
            case 4u:{return -u*v/r;}
            default:{return u*u/r;}
        }
    }
    switch part {
        case 0u:{
            let angle=select(atan64(abs(a/b)),0.7853981633974483096,abs(a)==inf64() && abs(b)==inf64());
            let pi=f64(3.14159265358979323846);
            let positive=select(angle,pi-angle,(b<0.0 || (b==0.0 && 1.0/b<0.0)));
            let z=select(positive,pi*0.5,b==0.0);
            let value=select(z,select(f64(0.0),pi,1.0/b<0.0),scale64==0.0);
            return select(value,-value,a<0.0 || (a==0.0 && 1.0/a<0.0));
        }
        case 1u:{return v/r;}
        case 2u:{return -u/r;}
        case 3u:{return -2.0*u*v/r/r;}
        case 4u:{return (u*u-v*v)/r/r;}
        default:{return 2.0*u*v/r/r;}
    }
}

// Four warps per group for dense arithmetic. The generic point kernel
// still uses 64 lanes to accommodate its larger scalar switch.
@compute @workgroup_size(128)
fn dense_point64(@builtin(global_invocation_id) gid:vec3u){
    let i=gid.x+65535u*128u*gid.y;
    if i>=cfg.dims.x {return;}
    let op=cfg.dims.y;
    // No broadcast address calculation or general scalar dispatch.
    if op==16u {
        result[i]=select(y[i],0.0,x[i]<=0.0);
        return;
    }
    if op<64u {
        var b:f64=0.0;
        if op>=8u {b=y[i];}
        result[i]=arithmetic64(op,x[i],b);
        return;
    }
    let f=scalar64(64u,x[i],0.0,0.0);
    if cfg.dims.y==64u {result[i]=f.x;}
    else {result[i]=f[(cfg.dims.y-64u)/16u]*y[i];}
}

@group(0) @binding(1) var<storage,read_write> mutable_values64:array<f64>;
@compute @workgroup_size(64)
fn mutate64(@builtin(global_invocation_id) gid:vec3u){
    let i=index(gid);
    if i<cfg.dims.x {
        mutable_values64[i]=scalar64(cfg.dims.y,mutable_values64[i],cfg.scale,cfg.shift).x;
    }
}
