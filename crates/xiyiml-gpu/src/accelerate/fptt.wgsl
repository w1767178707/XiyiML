struct Config { n:u32, alpha:f32, step:f32, probe:u32, has_grad:u32 }
@group(0) @binding(0) var<uniform> p:Config;
@group(0) @binding(1) var<storage,read_write> w:array<f32>;
@group(0) @binding(2) var<storage,read_write> avg:array<f32>;
@group(0) @binding(3) var<storage,read_write> previous:array<f32>;
@group(0) @binding(4) var<storage,read> grad:array<f32>;
@group(0) @binding(5) var<storage,read> loss:array<f32>;
@group(0) @binding(6) var<storage,read_write> failed:atomic<u32>;

fn invalid_float(x:f32)->bool {return (bitcast<u32>(x)&0x7f800000u)==0x7f800000u;}
@compute @workgroup_size(256)
fn update(@builtin(global_invocation_id) tid:vec3u){
    let i=tid.x+65535u*256u*tid.y;
    if i>=p.n {return;}
    var g=0.;
    if p.has_grad!=0u {g=grad[i];}
    let scale=0.5/p.alpha;
    var v=0.;
    if p.probe==0u {
        let center=avg[i]+previous[i]*scale;
        let penalty=(w[i]-center)*(p.alpha/f32(p.n));
        v=w[i]-p.step*(g+penalty);
        w[i]=v;
    }else{
        v=(w[i]+avg[i])*0.5-g*scale;
        avg[i]=v;
        previous[i]=g;
    }
    if invalid_float(v)||invalid_float(g)||(i==0u&&invalid_float(loss[0])) {
        atomicStore(&failed,0x3f800000u);
    }
}
