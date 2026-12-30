struct Params {
    n:u32, classes:u32, inner:u32, soft:u32,
    weighted:u32, normalize:u32, sample_stride:u32, samples:u32,
    smoothing:ClassReal, factor:ClassReal,
}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> logp:array<ClassReal>;
@group(0) @binding(2) var<storage,read> labels:array<u32>;
@group(0) @binding(3) var<storage,read> weights:array<ClassReal>;
@group(0) @binding(4) var<storage,read_write> values:array<ClassReal>;
@group(0) @binding(5) var<storage,read_write> grad:array<ClassReal>;
@group(0) @binding(6) var<storage,read> denominator:array<ClassReal>;

@group(0) @binding(7) var<storage,read> probabilities:array<ClassReal>;

fn weight(i:u32)->ClassReal{
    if p.weighted!=0u {return weights[i];}
    return 1.0;
}
@compute @workgroup_size(256)
fn loss(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let i=(id.x+65535u*id.y)*256u+lane;
    if i>=p.n {return;}
    var frame=i/(p.classes*p.inner);
    var target_index=i;
    if p.samples!=0u {
        // Broadcast a single target per sample over its time axis.
        let width=p.classes*p.inner;
        frame=(frame/p.sample_stride)%p.samples;
        target_index=frame*width+i%width;
    }
    let row=frame*p.inner+i%p.inner;
    let c=(i/p.inner)%p.classes;
    var y:ClassReal=0.0;
    if p.soft!=0u {
        y=probabilities[target_index];
    } else {
        let index=labels[row];
        if index==0xffffffffu || (index!=c && p.smoothing==0.0) {
            values[i]=0.0;
            grad[i]=0.0;
            return;
        }
        y=ClassReal(index==c);
    }
    let g=-weight(c)*(y*(1.0-p.smoothing)+p.smoothing/ClassReal(p.classes));
    if p.normalize==2u {
        values[i]=-logp[i]*weight(c);
        if denominator[0]==0.0 {grad[i]=ClassReal(bitcast<f32>(0x7fc00000u));}
        else {grad[i]=g/denominator[0];}
    } else {
        if p.normalize!=0u {grad[i]=g/denominator[0];}
        else {grad[i]=g*p.factor;}
        values[i]=logp[i]*g;
    }
}
