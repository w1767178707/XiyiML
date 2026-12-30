// Value, partials (state, drive), and Hessian (state², mixed, drive²).
struct Jet { d:R3, h:R3 }
fn fixed(x:f64)->Jet {return Jet(R3(x,0.,0.),R3(0.));}
fn plus(a:Jet,b:Jet)->Jet {return Jet(a.d+b.d,a.h+b.h);}
fn minus(a:Jet,b:Jet)->Jet {return Jet(a.d-b.d,a.h-b.h);}
fn times(a:Jet,k:f64)->Jet {return Jet(a.d*k,a.h*k);}
fn cross_terms(a:R2,b:R2)->R3 {return a.xxy*b.xyy;}
fn multiply(a:Jet,b:Jet)->Jet {
    let c=cross_terms(a.d.yz,b.d.yz)+cross_terms(b.d.yz,a.d.yz);
    return Jet(R3(a.d.x*b.d.x,a.d.yz*b.d.x+b.d.yz*a.d.x),a.h*b.d.x+b.h*a.d.x+c);
}
fn divide(a:Jet,b:Jet)->Jet {
    let v=a.d.x/b.d.x;
    let s=(a.d.yz-v*b.d.yz)/b.d.x;
    let c=cross_terms(s,b.d.yz)+cross_terms(b.d.yz,s);
    return Jet(R3(v,s),(a.h-v*b.h-c)/b.d.x);
}
fn compose(a:Jet,v:f64,s:f64,h:f64)->Jet {
    return Jet(R3(v,s*a.d.yz),s*a.h+h*cross_terms(a.d.yz,a.d.yz));
}
fn tangent_h(a:Jet)->Jet {
    let v=tanh64(a.d.x);
    let s=1.-v*v;
    return compose(a,v,s,-2.*v*s);
}
fn exponential(a:Jet)->Jet {
    let v=real_exp(a.d.x);
    return compose(a,v,v,v);
}
fn sine(a:Jet)->Jet {
    let z=sincos64(a.d.x);
    return compose(a,z.x,z.y,-z.x);
}
fn cosine(a:Jet)->Jet {
    let z=sincos64(a.d.x);
    return compose(a,z.y,-z.x,-z.y);
}
fn pick(c:Jet,a:Jet,b:Jet)->Jet {
    if c.d.x>0. {return a;}
    return b;
}

struct Params { count:u32, steps:u32, dt:f64 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> initial:array<f64>;
@group(0) @binding(2) var<storage,read> drive:array<f64>;
@group(0) @binding(3) var<storage,read_write> result:array<f64>;
@group(0) @binding(4) var<storage,read_write> dx:array<f64>;
@group(0) @binding(5) var<storage,read_write> du:array<f64>;
@group(0) @binding(6) var<storage,read_write> dxx:array<f64>;
@group(0) @binding(7) var<storage,read_write> dxu:array<f64>;
@group(0) @binding(8) var<storage,read_write> duu:array<f64>;

fn rhs(x:Jet,u:Jet,t:f64)->Jet {return BODY;}
fn running(x:Jet,u:Jet,t:f64)->bool {return GUARD;}
fn solve(i:u32)->Jet {
    var x=Jet(R3(initial[i],1.,0.),R3(0.));
    let u=Jet(R3(drive[i],0.,1.),R3(0.));
    let h=p.dt;
    for(var j=0u;j<p.steps;j++){
        let t=f64(j)*h;
        if !running(x,u,t){break;}
        let a=rhs(x,u,t);
        ADVANCE
    }
    return x;
}
@compute @workgroup_size(64)
fn integrate(@builtin(global_invocation_id) gid:vec3u) {
    let i=gid.x+gid.y*65535u*64u;
    if i<p.count {result[i]=solve(i).d.x;}
}
@compute @workgroup_size(64)
fn sensitivities(@builtin(global_invocation_id) gid:vec3u) {
    let i=gid.x+gid.y*65535u*64u;
    if i>=p.count {return;}
    let v=solve(i);
    result[i]=v.d.x;
    dx[i]=v.d.y;
    du[i]=v.d.z;
    dxx[i]=v.h.x;
    dxu[i]=v.h.y;
    duu[i]=v.h.z;
}
