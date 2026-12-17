struct Params { count:u32, steps:u32, dt:f32, pad:u32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read> input_drive:array<f32>;
@group(0) @binding(3) var<storage,read_write> result:array<f32>;
@group(0) @binding(4) var<storage,read> seed:array<f32>;
@group(0) @binding(5) var<storage,read_write> ddrive:array<f32>;

// Each lane carries the value and its two local sensitivities.
fn product(a:vec3f,b:vec3f)->vec3f {
    return vec3f(a.x*b.x,a.yz*b.x+b.yz*a.x);
}
fn quotient(a:vec3f,b:vec3f)->vec3f {
    let z=a.x/b.x;
    return vec3f(z,(a.yz-z*b.yz)/b.x);
}
fn th(a:vec3f)->vec3f {
    let z=tanh(a.x);
    return vec3f(z,(1.-z*z)*a.yz);
}
fn ex(a:vec3f)->vec3f {
    let z=exp(a.x);
    return vec3f(z,z*a.yz);
}
fn sn(a:vec3f)->vec3f {return vec3f(sin(a.x),cos(a.x)*a.yz);}
fn cs(a:vec3f)->vec3f {return vec3f(cos(a.x),-sin(a.x)*a.yz);}
fn rhs(s:vec3f,u:vec3f,time:f32)->vec3f {return BODY;}
fn running(s:vec3f,u:vec3f,time:f32)->bool {return TEST;}
fn solve(i:u32)->vec3f {
    var y=vec3f(x[i],1.,0.);
    let drive=vec3f(input_drive[i],0.,1.);
    let h=p.dt;
    for(var j=0u;j<p.steps;j++){
        let time=f32(j)*h;
        if !running(y,drive,time){break;}
        let a=rhs(y,drive,time);
        ADVANCE
    }
    return y;
}

@compute @workgroup_size(256)
fn forward(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x+id.y*65535u*256u;
    if i<p.count {result[i]=solve(i).x;}
}
@compute @workgroup_size(256)
fn backward(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x+id.y*65535u*256u;
    if i<p.count {
        let z=solve(i).yz*seed[i];
        result[i]=z.x;
        ddrive[i]=z.y;
    }
}
