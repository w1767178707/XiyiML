struct Params { len:u32, rounding:u32, channels:u32, spatial:u32, relu:u32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> src:array<f32>;
@group(0) @binding(2) var<storage,read_write> dst:array<f32>;
@group(0) @binding(3) var<storage,read> bias:array<f32>;

@compute @workgroup_size(128)
fn cast_precision(@builtin(global_invocation_id) tid:vec3u) {
    let i=tid.x+65535u*128u*tid.y;
    if i>=p.len {return;}
    var result=rounded(src[i],p.rounding);
    // PyTorch CUDA convolutions add bias to the rounded result. Keep both
    // rounding points, even when convolution and activation form one layer.
    if p.channels>0u {
        let channel=(i/p.spatial)%p.channels;
        result=rounded(result+rounded(bias[channel],p.rounding),p.rounding);
    }
    if p.relu!=0u && result<0.0 {result=0.0;}
    dst[i]=result;
}
