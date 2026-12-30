// Each row belongs to exactly one tail. The scatter therefore has a single
// writer per destination even when the batch contains duplicate class labels.
@group(0) @binding(0) var<uniform> p:vec4u;
@group(0) @binding(1) var<storage,read> src:array<Real>;
@group(0) @binding(2) var<storage,read> indices:array<u32>;
@group(0) @binding(3) var<storage,read_write> dst:array<Real>;

@compute @workgroup_size(256)
fn loss(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let i=(id.x+65535u*id.y)*256u+lane;
    if i>=p.x {return;}
    let j=indices[i/p.y]*p.y+i%p.y;
    if p.z==0u {dst[i]=src[j];}
    else {dst[j]+=src[i];}
}
