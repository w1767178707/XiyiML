struct Config {
    channels:u32, spatial:u32, samples:u32, affine:u32,
    eps:f32, momentum:f32, mode:u32, need_dx:u32,
}
@group(0) @binding(0) var<uniform> p:Config;
// Forward uses the batch counter here. Reverse writes the scale gradient.
@group(0) @binding(1) var<storage,read_write> state:array<f32>;
@group(0) @binding(2) var<storage,read> x:array<f32>;
@group(0) @binding(3) var<storage,read> scale:array<f32>;
@group(0) @binding(4) var<storage,read> aux:array<f32>;
@group(0) @binding(5) var<storage,read_write> running_mean:array<f32>;
@group(0) @binding(6) var<storage,read_write> running_var:array<f32>;
@group(0) @binding(7) var<storage,read_write> out:array<f32>;
@group(0) @binding(8) var<storage,read_write> db:array<f32>;

// Four base-65536 digits preserve a nonnegative I64 through FP32 readback.
@compute @workgroup_size(1)
fn advance() {
    var carry=1u;
    for(var i=0u;i<4u;i++){
        let v=u32(state[i])+carry;
        state[i]=f32(v & 65535u);
        carry=v>>16u;
    }
    var count=state[3];
    for(var i=3u;i>0u;i--){count=count*65536.+state[i-1u];}
    state[4]=select(p.momentum,1./count,p.momentum<0.);
    if state[3]>=32768. {state[4]=bitcast<f32>(0x7fc00000u);}
}

var<workgroup> partial:array<vec2f,128>;
fn sum(lane:u32, v:vec2f)->vec2f {
    partial[lane]=v;
    workgroupBarrier();
    for(var step=64u;step>0u;step>>=1u) {
        if lane<step {partial[lane]+=partial[lane+step];}
        workgroupBarrier();
    }
    let result=partial[0];
    workgroupBarrier();
    return result;
}

fn offset(c:u32,i:u32)->u32{
    return (i/p.spatial*p.channels+c)*p.spatial+i%p.spatial;
}

fn statistics(c:u32, lane:u32)->vec2f{
    if p.mode==2u {return vec2f(running_mean[c],running_var[c]);}
    let pivot=x[c*p.spatial];
    var acc=0.;
    for(var i=lane;i<p.samples;i+=128u) {acc+=x[offset(c,i)]-pivot;}
    let mean=pivot+sum(lane,vec2f(acc,0.)).x/f32(p.samples);
    var sq=0.;
    for(var i=lane;i<p.samples;i+=128u){
        let v=x[offset(c,i)]-mean;
        sq+=v*v;
    }
    return vec2f(mean,sum(lane,vec2f(sq,0.)).x/f32(p.samples));
}

@compute @workgroup_size(128)
fn batch_forward(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let row=group.x+group.y*65535u;
    if p.mode==2u {
        let i=row*128u+lane;
        if i>=p.samples*p.channels {return;}
        let c=i/p.spatial%p.channels;
        var value=(x[i]-running_mean[c])*inverseSqrt(running_var[c]+p.eps);
        if p.affine!=0u {value=value*scale[c]+aux[c];}
        out[i]=value;
        return;
    }
    if row>=p.channels {return;}
    let stats=statistics(row,lane);
    var gain=inverseSqrt(stats.y+p.eps);
    var shift=0.;
    if p.affine!=0u {gain*=scale[row];shift=aux[row];}
    if p.mode==1u && lane==0u {
        let m=state[4];
        running_mean[row]=(1.-m)*running_mean[row]+m*stats.x;
        let unbiased=stats.y*(f32(p.samples)/f32(p.samples-1u));
        running_var[row]=(1.-m)*running_var[row]+m*unbiased;
    }
    for(var i=lane;i<p.samples;i+=128u){
        let j=offset(row,i);
        out[j]=(x[j]-stats.x)*gain+shift;
    }
}

@compute @workgroup_size(128)
fn batch_reverse(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let c=group.x+group.y*65535u;
    if c>=p.channels {return;}
    let stats=statistics(c,lane);
    let inv=inverseSqrt(stats.y+p.eps);
    var v=vec2f(0.);
    for(var i=lane;i<p.samples;i+=128u){
        let j=offset(c,i);
        let z=(x[j]-stats.x)*inv;
        v+=vec2f(aux[j]*z,aux[j]);
    }
    let totals=sum(lane,v);
    if p.affine!=0u && lane==0u {state[c]=totals.x;db[c]=totals.y;}
    if p.need_dx!=0u {
        let coeff=totals/f32(p.samples);
        var gain=inv;
        if p.affine!=0u {gain*=scale[c];}
        for(var i=lane;i<p.samples;i+=128u){
            let j=offset(c,i);
            var g=aux[j];
            if p.mode!=2u {g-=coeff.y+(x[j]-stats.x)*inv*coeff.x;}
            out[j]=g*gain;
        }
    }
}
