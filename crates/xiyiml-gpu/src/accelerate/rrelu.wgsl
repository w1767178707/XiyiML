struct Config { n:u32, blocks:u32, lower:f32, span:f32 }
@group(0) @binding(0) var<uniform> cfg:Config;
@group(0) @binding(1) var<storage,read_write> offsets:array<u32>;
@group(0) @binding(2) var<storage,read_write> slopes:array<u32>;
@group(0) @binding(3) var<storage,read> x:array<f32>;
@group(0) @binding(4) var<storage,read_write> y:array<f32>;
@group(0) @binding(2) var<storage,read_write> stream:array<vec2u>;
var<workgroup> partial:array<u32,256>;

fn inclusive(lane:u32, count:u32) -> u32 {
    var v=count;
    partial[lane]=v;
    workgroupBarrier();
    for(var step=1u;step<256u;step<<=1u){
        if lane>=step {v+=partial[lane-step];}
        workgroupBarrier();
        partial[lane]=v;
        workgroupBarrier();
    }
    return v;
}

// The CPU draws a random slope only for values outside the positive branch.
@compute @workgroup_size(256)
fn count_slopes(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let block=group.x+group.y*65535u;
    let i=block*256u+lane;
    var count=0u;
    if i<cfg.n {count=u32(!(x[i]>0.));}
    let rank=inclusive(lane,count);
    if i<cfg.n {slopes[i]=rank;}
    if lane==255u && block<cfg.blocks {offsets[block]=rank;}
}

@compute @workgroup_size(256)
fn reserve_slopes(@builtin(local_invocation_index) lane:u32){
    let span=(cfg.blocks+255u)/256u;
    let start=span*lane;
    let end=min(cfg.blocks,start+span);
    var n=0u;
    for(var i=start;i<end;i++){n+=offsets[i];}
    let rank=inclusive(lane,n);
    var base=rank-n;
    for(var i=start;i<end;i++){
        let size=offsets[i];
        offsets[i]=base;
        base+=size;
    }
    if lane==255u {
        let initial=stream[0];
        offsets[cfg.blocks]=initial.x;
        offsets[cfg.blocks+1u]=initial.y;
        stream[0]=advance(initial,rank);
    }
}

@compute @workgroup_size(256)
fn apply_slopes(@builtin(global_invocation_id) id:vec3u){
    let i=id.x+id.y*65535u*256u;
    if i>=cfg.n {return;}
    var a=1.;
    if !(x[i]>0.) {
        let initial=vec2u(offsets[cfg.blocks],offsets[cfg.blocks+1u]);
        let z=random_bits(advance(initial,offsets[i/256u]+slopes[i]));
        let r=f32(z.y)*0x1p-32+f32(z.x>>11u)*0x1p-53;
        a=cfg.lower+cfg.span*r;
    }
    slopes[i]=bitcast<u32>(a);
    y[i]=x[i]*a;
}
