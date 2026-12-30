// The dense frame excludes the sequence axis. Insert it at the requested
// position using a device counter, optionally traversing the axis backwards.
struct Params { elements:u32, inner:u32, frames:u32, reverse:u32 }
@group(0) @binding(0) var<uniform> cfg:Params;
@group(0) @binding(1) var<storage,read> counter:array<f32>;
@group(0) @binding(2) var<storage,read> src:array<u32>;
@group(0) @binding(3) var<storage,read_write> dst:array<u32>;

fn position(i:u32) -> u32 {
    let j=u32(counter[0]);
    let k=select(j,cfg.frames-1u-j,cfg.reverse!=0u);
    return (i/cfg.inner*cfg.frames+k)*cfg.inner+i%cfg.inner;
}

@compute @workgroup_size(128)
fn gather_frame(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x + id.y*65535u*128u;
    if i<cfg.elements { dst[i]=src[position(i)]; }
}

@compute @workgroup_size(128)
fn emit_frame(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x + id.y*65535u*128u;
    if i<cfg.elements { dst[position(i)]=src[i]; }
}
