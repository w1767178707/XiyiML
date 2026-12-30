// Only one invocation reads and writes each destination element.
@group(0) @binding(1) var<storage,read_write> mutable_values:array<f32>;
@compute @workgroup_size(256)
fn mutate(@builtin(global_invocation_id) gid:vec3u) {
    let i=gid.x+gid.y*65535u*256u;
    if i<p.count {
        mutable_values[i]=scalar(mutable_values[i],false,p.op,p.a,p.b);
    }
}

// Keep the large scalar switch out of the register allocation for GELU.
@compute @workgroup_size(256)
fn gelu_map(@builtin(global_invocation_id) gid:vec3u) {
    let i=gid.x+gid.y*65535u*256u;
    if i>=p.count {return;}
    let t=x[i];
    let f=cdf(t);
    if p.backward==0u {result[i]=t*f;}
    else {result[i]=y[i]*(f+t*0.3989422804014327*exp(-0.5*t*t));}
}
