// Paired values are (primal, directional derivative). Save per-channel
// reductions only. Both sweeps read the original [N,C,...] layout.
struct BatchStats {
    mean:vec2f,
    inv:vec2f,
    gain:vec2f,
    projection:vec2f,
    average:vec2f,
}
@group(0) @binding(1) var<storage,read> direction:array<f32>;
@group(0) @binding(7) var<storage,read_write> tape:array<BatchStats>;

fn dual_product(a:vec2f,b:vec2f)->vec2f {
    return vec2f(a.x*b.x,a.x*b.y+a.y*b.x);
}

@compute @workgroup_size(128)
fn batch_stats(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let c=group.x+group.y*65535u;
    if c>=p.channels {return;}
    let stats=statistics(c,lane);
    let inv=inverseSqrt(stats.y+p.eps);
    var d=vec2f(0.);
    if p.mode!=2u {
        for(var i=lane;i<p.samples;i+=128u) {
            let j=offset(c,i);
            d+=aux[j]*vec2f(1.,(x[j]-stats.x)*inv);
        }
        d=sum(lane,d)/f32(p.samples);
    }
    if lane==0u {
        let r=vec2f(inv,-inv*inv*d.y);
        var gain=r;
        if p.affine!=0u {gain=dual_product(r,vec2f(scale[c],direction[c]));}
        tape[c].mean=vec2f(stats.x,d.x);
        tape[c].inv=r;
        tape[c].gain=gain;
    }
}

@group(0) @binding(3) var<storage,read> saved:array<BatchStats>;
@group(0) @binding(5) var<storage,read_write> tangent:array<f32>;

@compute @workgroup_size(128)
fn batch_tangent(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let j=(group.x+group.y*65535u)*128u+lane;
    if j>=p.samples*p.channels {return;}
    let c=j/p.spatial%p.channels;
    let delta=vec2f(x[j],aux[j])-saved[c].mean;
    var value=dual_product(delta,saved[c].gain).y;
    if p.affine!=0u {value+=direction[c];}
    tangent[j]=value;
}

@group(0) @binding(3) var<storage,read> seed:array<f32>;
@group(0) @binding(5) var<storage,read> dseed:array<f32>;
@group(0) @binding(6) var<storage,read_write> second:array<f32>;

@compute @workgroup_size(128)
fn batch_project(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let c=group.x+group.y*65535u;
    if c>=p.channels {return;}
    let mean=tape[c].mean;
    let inv=tape[c].inv;
    var a=vec2f(0.);
    var b=vec2f(0.);
    for(var i=lane;i<p.samples;i+=128u) {
        let j=offset(c,i);
        let z=dual_product(vec2f(x[j],aux[j])-mean,inv);
        let g=vec2f(seed[j],dseed[j]);
        a+=dual_product(z,g);
        b+=g;
    }
    a=sum(lane,a);
    b=sum(lane,b);
    if lane==0u {
        if p.affine!=0u {state[c]=a.y;second[c]=b.y;}
        tape[c].projection=a/f32(p.samples);
        tape[c].average=b/f32(p.samples);
    }
}

@compute @workgroup_size(128)
fn batch_pullback(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let j=(group.x+group.y*65535u)*128u+lane;
    if j>=p.samples*p.channels {return;}
    let c=j/p.spatial%p.channels;
    var g=vec2f(seed[j],dseed[j]);
    if p.mode!=2u {
        let z=dual_product(vec2f(x[j],aux[j])-tape[c].mean,tape[c].inv);
        g-=tape[c].average+dual_product(z,tape[c].projection);
    }
    let grad=dual_product(g,tape[c].gain);
    state[j]=grad.x;
    second[j]=grad.y;
}
