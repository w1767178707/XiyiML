struct Config { n:u32, blocks:u32, lower:f32, span:f32 }
@group(0) @binding(0) var<uniform> cfg:Config;
@group(0) @binding(1) var<storage,read_write> offsets:array<u32>;
@group(0) @binding(2) var<storage,read_write> slopes:array<u32>;
@group(0) @binding(3) var<storage,read> x:array<f32>;
@group(0) @binding(4) var<storage,read_write> y:array<f32>;
@group(0) @binding(2) var<storage,read_write> stream:array<vec2u>;
alias SlopeStorage=u32;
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
