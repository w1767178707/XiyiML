struct Params { count:u32, width:u32, units:u32, steps:u32, spikes:u32, }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read> mu:array<f32>;
@group(0) @binding(3) var<storage,read> sigma:array<f32>;
@group(0) @binding(4) var<storage,read_write> out:array<f32>;
@group(0) @binding(5) var<storage,read> seed:array<f32>;
@group(0) @binding(6) var<storage,read_write> ds:array<f32>;

fn offset(i:u32)->f32 {
    let j=i%p.width;
    let scale=sigma[j];
    if !(scale>0.) {return bitcast<f32>(0x7fc00000u);}
    return (x[i/p.units]-mu[j])/scale;
}
@compute @workgroup_size(128)
fn encode(@builtin(global_invocation_id) id:vec3u){
    let i=id.x+id.y*128u*65535u;
    if i>=p.count {return;}
    let z=offset(i);
    let rate=exp(-0.5*z*z);
    let start=(i/p.width)*p.width*p.steps+i%p.width;
    var v=0.;
    for(var t=0u;t<p.steps;t++){
        var a=rate;
        if p.spikes!=0u {
            v+=rate;
            a=select(0.,1.,v>=0.999);
            v-=0.999*a;
        }
        out[start+t*p.width]=a;
    }
}
// The host draws in [T,B,F*P] order and returns a batch-major view.
// Compare the same 53 random bits as Rng::uniform to the F32 tuning rate.
@group(0) @binding(5) var<storage,read> base:array<vec2u>;
@compute @workgroup_size(128)
fn poisson(@builtin(global_invocation_id) id:vec3u){
    let i=id.x+id.y*128u*65535u;
    if i>=p.count {return;}
    var rate:f32;
    if p.spikes==2u {
        rate=clamp(x[i],0.,1.);
    } else {
        let z=offset(i);
        rate=exp(-0.5*z*z);
    }
    let hi=rate*4294967296.;
    let lo=u32(ceil(fract(hi)*2097152.));
    let start=(i/p.width)*p.width*p.steps+i%p.width;
    for(var t=0u;t<p.steps;t++){
        let bits=random_bits(advance(base[0],t*p.count+i+1u));
        let hit=rate>=1. || bits.y<u32(hi) || (bits.y==u32(hi) && (bits.x >> 11u)<lo);
        out[start+t*p.width]=select(rate,f32(hit),rate>=0.);
    }
}

@compute @workgroup_size(128)
fn derive(@builtin(global_invocation_id) id:vec3u){
    let i=id.x+id.y*128u*65535u;
    if i>=p.count {return;}
    let start=(i/p.width)*p.width*p.steps+i%p.width;
    var grad=0.;
    var dv=0.;
    for(var t=p.steps;t>0u;t--){
        let g=seed[start+(t-1u)*p.width];
        dv=select(g,dv+g,p.spikes!=0u);
        grad+=dv;
    }
    let z=offset(i);
    let dm=grad*exp(-0.5*z*z)*z/sigma[i%p.width];
    out[i]=dm;
    ds[i]=dm*z;
}
