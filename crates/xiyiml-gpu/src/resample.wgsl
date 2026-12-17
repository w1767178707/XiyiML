struct Layout {count:u32, source:u32, width:u32, stride:u32}
@group(0) @binding(0) var<uniform> p:Layout;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read> taps:array<u32>;
@group(0) @binding(3) var<storage,read_write> y:array<f32>;

@compute @workgroup_size(256)
fn resample(@builtin(global_invocation_id) gid:vec3u) {
    let i=gid.x+gid.y*65535u*256u;
    if i>=p.count {return;}
    let sample=i/p.stride;
    let row=sample%p.width;
    let base=(sample/p.width)*p.source*p.stride+i%p.stride;
    let end=taps[row+1u];
    var value=0.;
    for(var it=taps[row];it<end;it+=2u){
        value+=x[base+taps[it]*p.stride]*bitcast<f32>(taps[it+1u]);
    }
    y[i]=value;
}
