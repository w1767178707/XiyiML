enable wgpu_f64;

struct Config { count: u32, groups: u32, rate: f64 }
@group(0) @binding(0) var<uniform> cfg: Config;
@group(0) @binding(1) var<storage,read> x: array<f64>;
@group(0) @binding(3) var<storage,read> y: array<f64>;
@group(0) @binding(2) var<storage,read_write> out: array<f64>;
@group(0) @binding(4) var<storage,read_write> sums: array<f64>;
var<workgroup> partial: array<f64,128>;

fn sum_group(id:u32, value:f64)->f64 {
    partial[id]=value;
    for(var size=64u;size!=0u;size/=2u) {
        workgroupBarrier();
        if id<size { partial[id]+=partial[id+size]; }
    }
    workgroupBarrier();
    return partial[0];
}

@compute @workgroup_size(128)
fn mse(@builtin(workgroup_id) group:vec3u, @builtin(local_invocation_index) id:u32){
    var value:f64=0.0;
    for(var i=group.x*128u+id;i<cfg.count;i+=cfg.groups*128u) {
        let d=x[i]-y[i];
        out[i]=2.0*d/f64(cfg.count);
        value+=d*d;
    }
    let total=sum_group(id,value);
    if id==0u { sums[group.x]=total; }
}

@compute @workgroup_size(128)
fn finish_mse(@builtin(local_invocation_index) id:u32) {
    var value:f64=0.0;
    for(var i=id;i<cfg.groups;i+=128u) { value+=x[i]; }
    let total=sum_group(id,value);
    if id==0u { out[0]=total/f64(cfg.count); }
}

@compute @workgroup_size(64)
fn step_sgd(@builtin(global_invocation_id) gid:vec3u) {
    let i=gid.x+gid.y*65535u*64u;
    if i<cfg.count { out[i]=x[i]-cfg.rate*y[i]; }
}
