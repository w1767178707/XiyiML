struct Params {
    count:u32, src:u32, dst:u32, stride:u32,
}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> x:array<f64>;
@group(0) @binding(2) var<storage,read> table:array<u32>;
@group(0) @binding(3) var<storage,read> weights:array<f64>;
@group(0) @binding(4) var<storage,read_write> y:array<f64>;

@compute @workgroup_size(128)
fn resample(@builtin(global_invocation_id) gid:vec3u){
    let i=gid.x+gid.y*65535u*128u;
    if i>=p.count {return;}
    let row=(i/p.stride)%p.dst;
    let start=i/p.stride/p.dst*p.stride*p.src+i%p.stride;
    var sum:f64=0.;
    for(var j=table[row];j<table[row+1u];j+=2u){
        sum+=x[start+table[j]*p.stride]*weights[table[j+1u]];
    }
    y[i]=sum;
}
