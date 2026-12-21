enable wgpu_f64;
struct Adam {
    count:u32, flags:u32,
    lr:f64, beta1:f64, beta2:f64, eps:f64, wd:f64, c1:f64, c2:f64,
}
@group(0) @binding(0) var<uniform> p:Adam;
@group(0) @binding(1) var<storage,read> w:array<f64>;
@group(0) @binding(2) var<storage,read> grad:array<f64>;
@group(0) @binding(3) var<storage,read> prev:array<f64>;
@group(0) @binding(4) var<storage,read_write> next:array<f64>;
@group(0) @binding(5) var<storage,read_write> updated:array<f64>;

@compute @workgroup_size(128)
fn adam64(@builtin(global_invocation_id) gid:vec3u){
    let i=gid.x+gid.y*65535u*128u;
    if i>=p.count {return;}
    let x=w[i];
    let decoupled=(p.flags&1u)!=0u;
    let g=select(grad[i]+p.wd*x,grad[i],decoupled);
    let m=p.beta1*prev[i]+(1.0-p.beta1)*g;
    let v=p.beta2*prev[i+p.count]+(1.0-p.beta2)*g*g;
    next[i]=m;
    next[i+p.count]=v;
    var variance=v;
    if (p.flags&2u)!=0u {
        variance=max(prev[i+2u*p.count],v);
        next[i+2u*p.count]=variance;
    }
    let base=select(x,x*(1.0-p.lr*p.wd),decoupled);
    updated[i]=base-p.lr*(m/p.c1)/(sqrt(variance/p.c2)+p.eps);
}
