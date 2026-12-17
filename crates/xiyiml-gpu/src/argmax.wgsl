struct Params { width:u32, stride:u32, rows:u32, minimum:u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read_write> index:array<atomic<u32>>;
@group(0) @binding(3) var<storage,read> labels:array<u32>;

fn best_index(first:u32,stride:u32,minimum:bool)->u32 {
    var best=x[first];
    var idx=0u;
    for(var i=1u;i<p.width;i++){
        if (bitcast<u32>(best)&0x7fffffffu)>0x7f800000u {break;}
        let v=x[first+i*stride];
        if (bitcast<u32>(v)&0x7fffffffu)>0x7f800000u || select(v>best,v<best,minimum) {idx=i; best=v;}
    }
    return idx;
}

@compute @workgroup_size(128)
fn argmax(@builtin(global_invocation_id) gid:vec3u) {
    let row=gid.x+gid.y*65535u*128u;
    if row>=p.rows {return;}
    let first=(row/p.stride)*p.stride*p.width+row%p.stride;
    atomicStore(&index[row],best_index(first,p.stride,p.minimum!=0u));
}

var<workgroup> hits:atomic<u32>;

@compute @workgroup_size(128)
fn classify(@builtin(global_invocation_id) gid:vec3u,@builtin(local_invocation_index) lane:u32) {
    let row=gid.x+gid.y*65535u*128u;
    if row<p.rows {
        let class_id=best_index(row*p.width,1u,false);
        if p.minimum==0u {
            atomicStore(&index[p.stride+row],class_id);
        } else if class_id==labels[row] {
            atomicAdd(&hits,1u);
        }
    }
    workgroupBarrier();
    if p.minimum!=0u && lane==0u {atomicAdd(&index[0],atomicLoad(&hits));}
}
