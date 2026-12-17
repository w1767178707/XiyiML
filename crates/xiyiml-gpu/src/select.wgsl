@group(0) @binding(0) var<uniform> count:vec4u;
@group(0) @binding(1) var<storage,read> mask:array<f32>;
@group(0) @binding(2) var<storage,read> yes:array<f32>;
@group(0) @binding(3) var<storage,read_write> output:array<f32>;
@group(0) @binding(4) var<storage,read> no:array<f32>;
@group(0) @binding(4) var<storage,read_write> second:array<f32>;

@compute @workgroup_size(256)
fn choose(@builtin(global_invocation_id) id:vec3u){
    let i=id.x+id.y*65535u*256u;
    if i<count.x { output[i]=select(no[i],yes[i],mask[i]>0.); }
}

@compute @workgroup_size(256)
fn route(@builtin(global_invocation_id) id:vec3u){
    let i=id.x+id.y*65535u*256u;
    if i<count.x {
        let v=yes[i];
        output[i]=select(0.,v,mask[i]>0.);
        second[i]=select(v,0.,mask[i]>0.);
    }
}
