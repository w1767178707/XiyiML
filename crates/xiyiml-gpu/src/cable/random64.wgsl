alias SlopeStorage=f64;
struct Config { n:u32, blocks:u32, lower:f64, span:f64 }
@group(0) @binding(0) var<uniform> cfg:Config;
@group(0) @binding(1) var<storage,read_write> offsets:array<u32>;
@group(0) @binding(2) var<storage,read_write> slopes:array<f64>;
@group(0) @binding(3) var<storage,read> x:array<f64>;
@group(0) @binding(4) var<storage,read_write> y:array<f64>;
@group(0) @binding(2) var<storage,read_write> stream:array<vec2u>;

@compute @workgroup_size(256)
fn apply_slopes(@builtin(global_invocation_id) id:vec3u){
    let i=id.x+id.y*65535u*256u;
    if i>=cfg.n {return;}
    var a:f64=1.;
    if !(x[i]>0.) {
        a=cfg.lower;
        if cfg.blocks>0u {
            let initial=vec2u(offsets[cfg.blocks],offsets[cfg.blocks+1u]);
            let z=random_bits(advance(initial,offsets[i/256u]+u32(slopes[i])));
            let r=f64(z.y)*0x1p-32+f64(z.x>>11u)*0x1p-53;
            a+=cfg.span*r;
        }
    }
    slopes[i]=a;
    y[i]=x[i]*a;
}

struct Params {
    count:u32, stride:u32, extent:u32, spatial:u32,
    cutoff:vec2u, scale:f64, alpha:f64, bias:f64,
}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> seed:array<vec2u>;

@compute @workgroup_size(256)
fn dropout64(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x+id.y*65535u*256u;
    if i>=arrayLength(&x) {return;}
    var index:u32;
    if p.spatial==0u {
        // Match the CPU's batch-first draw order without transposing the data.
        let row=i/p.stride;
        let steps=p.count/p.stride/p.extent;
        index=((row%p.extent)*steps+row/p.extent)*p.stride+i%p.stride;
    }else{
        let frame=i/(p.stride*p.extent)*p.stride+i%p.stride;
        index=frame/p.spatial;
    }
    let r=random_bits(advance(seed[0],index+1u));
    let keep=r.y<p.cutoff.y || (r.y==p.cutoff.y && (r.x>>11u)<p.cutoff.x);
    slopes[i]=select(0.,p.scale,keep);
    let masked=x[i]*select(f64(0.),f64(1.),keep);
    y[i]=(masked+select(p.alpha,0.,keep))*p.scale+p.bias;
}
