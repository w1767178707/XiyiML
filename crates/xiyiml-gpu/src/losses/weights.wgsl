@group(0) @binding(0) var<uniform> p:vec4u;
@group(0) @binding(1) var<storage,read> labels:array<u32>;
@group(0) @binding(2) var<storage,read> weights:array<ClassReal>;
@group(0) @binding(3) var<storage,read_write> rows:array<ClassReal>;
@group(0) @binding(4) var<storage,read> logp:array<ClassReal>;
@group(0) @binding(5) var<storage,read_write> hard:array<ClassReal>;
@compute @workgroup_size(256)
fn loss(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let i=(id.x+65535u*id.y)*256u+lane;
    if i>=p.x {return;}
    let c=labels[i];
    if c==0xffffffffu {
        rows[i]=0.0;
        if p.w!=0u {hard[i]=0.0;}
    } else {
        rows[i]=weights[c];
        if p.w!=0u {
            let pos=(i/p.z*p.y+c)*p.z+i%p.z;
            hard[i]=-weights[c]*logp[pos];
        }
    }
}
