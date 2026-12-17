struct Layout { steps:u32, batch:u32, count:u32, epoch:u32 }
@group(0) @binding(0) var<uniform> p:Layout;
@group(0) @binding(1) var<storage,read> losses:array<f32>;
@group(0) @binding(2) var<storage,read_write> history:array<f32>;
var<workgroup> sums:array<f32,128>;

@compute @workgroup_size(128)
fn average(@builtin(local_invocation_index) lane:u32){
    var sum=0.;
    for(var i=lane;i<p.steps;i+=128u) {
        let n=min(p.batch,p.count-i*p.batch);
        sum+=losses[i]*(f32(n)/f32(p.count));
    }
    sums[lane]=sum;
    for(var offset=64u;offset>0u;offset>>=1u){
        workgroupBarrier();
        if lane<offset {sums[lane]+=sums[lane+offset];}
    }
    if lane==0u {history[p.epoch]=sums[0];}
}
