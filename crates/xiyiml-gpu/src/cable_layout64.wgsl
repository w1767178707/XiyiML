enable wgpu_f64;
// Convert [outer,T,inner] to time-major and back. Rate reduction and
// expansion are exact transposes, including the 1/T factor.
struct Layout { steps:u32, outer:u32, inner:u32, op:u32 }
@group(0) @binding(0) var<uniform> p:Layout;
@group(0) @binding(1) var<storage,read> x:array<f64>;
@group(0) @binding(2) var<storage,read_write> y:array<f64>;
@compute @workgroup_size(64)
fn arrange(@builtin(global_invocation_id) id:vec3u){
    let i=id.x+id.y*65535u*64u;
    let size=p.outer*p.inner;
    if p.op==2u {
        if i>=size { return; }
        var sum:f64=0.0;
        for(var j=0u;j<p.steps;j++){sum+=x[j*size+i];}
        y[i]=sum/f64(p.steps);
        return;
    }
    if i>=size*p.steps {return;}
    if p.op==3u {y[i]=x[i%size]/f64(p.steps);return;}
    let j=((i/p.inner%p.outer)*p.steps+i/size)*p.inner+i%p.inner;
    if p.op==0u {y[i]=x[j];} else {y[j]=x[i];}
}
