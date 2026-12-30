struct Params {
    n: u32, stride: u32, width: u32, reverse: u32,
    window: u32, alpha: f32, beta: f32, k: f32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage,read> x: array<f32>;
@group(0) @binding(2) var<storage,read> dy: array<f32>;
@group(0) @binding(3) var<storage,read_write> dst: array<f32>;
@group(0) @binding(4) var<storage,read> aux: array<f32>;
@group(0) @binding(5) var<storage,read> scale: array<f32>;

fn offset(id:vec3u) -> u32 {return id.x + id.y * 65535u * 256u;}

@compute @workgroup_size(256)
fn glu(@builtin(global_invocation_id) id:vec3u) {
    let i=offset(id);
    if i>=p.n {return;}
    let a=i+i/p.stride*p.stride;
    let b=a+p.stride;
    let z=x[b];
    // Some adapters flush subnormal gate values before multiplying by a large input.
    if z < -87.33655 {
        let units=round(exp2(fma(z,1.4426950408889634,149.)));
        let factor=units*0x1p-74;
        if p.reverse==0u {dst[i]=(x[a]*0x1p-75)*factor;}
        else {
            dst[a]=(dy[i]*0x1p-75)*factor;
            dst[b]=((dy[i]*x[a])*0x1p-75)*factor;
        }
        return;
    }
    let e=exp(-abs(z));
    let s=select(e,1.,z>=0.)/(1.+e);
    if p.reverse==0u {dst[i]=x[a]*s;}
    else {
        dst[a]=dy[i]*s;
        dst[b]=(dy[i]*x[a])*s*(1.-s);
    }
}

@compute @workgroup_size(256)
fn prelu(@builtin(global_invocation_id) id:vec3u) {
    let i=offset(id);
    if i>=p.n {return;}
    let slope=select(aux[(i/p.stride)%p.width],1.,x[i]>0.);
    if p.reverse==0u {dst[i]=x[i]*slope;}
    else {dst[i]=dy[i]*slope;}
}

var<workgroup> partial:array<f32,256>;
@compute @workgroup_size(256)
fn prelu_grad(@builtin(workgroup_id) group:vec3u, @builtin(local_invocation_index) lane:u32) {
    let block=group.x+group.y*65535u;
    if block>=p.width*p.window {return;}
    let c=block%p.width;
    var value=0.;
    for(var i=lane+block/p.width*256u;i<p.n/p.width;i+=p.window*256u){
        let j=(i/p.stride*p.width+c)*p.stride+i%p.stride;
        if !(x[j]>0.) {value+=dy[j]*x[j];}
    }
    partial[lane]=value;
    for(var step=128u;step>0u;step>>=1u) {
        workgroupBarrier();
        if lane<step {partial[lane]+=partial[lane+step];}
    }
    if lane==0u {dst[block]=partial[0];}
}

@group(0) @binding(2) var<storage,read_write> norm_out: array<f32>;
@compute @workgroup_size(256)
fn local_norm(@builtin(global_invocation_id) id:vec3u) {
    let i=offset(id);
    if i>=p.n {return;}
    let c=(i/p.stride)%p.width;
    let base=i-c*p.stride;
    let left=p.window/2u;
    let end=c+min(p.width-c,p.window-left);
    var value=0.;
    for(var j=c-min(c,left);j<end;j++){
        let v=x[base+j*p.stride];
        value+=v*v;
    }
    let norm=p.k+p.alpha*value;
    if p.reverse!=0u {norm_out[i]=norm;}
    else {norm_out[i]=x[i]/pow(norm,p.beta);}
}

@compute @workgroup_size(256)
fn local_grad(@builtin(global_invocation_id) id:vec3u) {
    let i=offset(id);
    if i>=p.n {return;}
    let c=(i/p.stride)%p.width;
    let base=i-c*p.stride;
    // A forward window of even size extends farther to the left.
    let right=p.window/2u;
    let end=c+min(p.width-c,right+1u);
    var sum=0.;
    for(var j=c-min(c,p.window-right-1u);j<end;j++){
        let k=base+j*p.stride;
        sum+=(dy[k]/scale[k])*aux[k];
    }
    dst[i]=dy[i]/pow(scale[i],p.beta)-2.*p.alpha*p.beta*x[i]*sum;
}

// The transpose of an even channel window exchanges its left and right radii.
@compute @workgroup_size(256)
fn channel_sum(@builtin(global_invocation_id) id:vec3u) {
    let i=offset(id);
    if i>=p.n {return;}
    let c=(i/p.stride)%p.width;
    let base=i-c*p.stride;
    let left=select(p.window/2u,(p.window-1u)/2u,p.reverse!=0u);
    let end=c+min(p.width-c,p.window-left);
    var value=0.;
    for(var j=c-min(c,left);j<end;j++){value+=x[base+j*p.stride];}
    norm_out[i]=value;
}
