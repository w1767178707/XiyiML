// Config also describes local response normalization. For that operation
// rows counts elements, width is the channel window, eps is alpha/width,
// momentum is beta, and k is the positive additive offset.
struct Config {
    rows:u32, width:u32, channels:u32, stride:u32,
    batch:u32, center:u32, fixed:u32, params:u32,
    eps:f64, momentum:f64, k:f64, curved:u32, unused:u32,
}
@group(0) @binding(0) var<uniform> p: Config;
@group(0) @binding(1) var<storage, read> raw: array<f64>;
@group(0) @binding(2) var<storage, read_write> unit: array<f64>;
@group(0) @binding(3) var<storage, read_write> stats: array<f64>;
@group(0) @binding(4) var<storage, read> state: array<f64>;
@group(0) @binding(5) var<storage, read> scale: array<f64>;
@group(0) @binding(6) var<storage, read> bias: array<f64>;
@group(0) @binding(7) var<storage, read_write> output: array<f64>;

var<workgroup> parts:array<R3,64>;
fn total(lane:u32,v:R3)->R3 {
    parts[lane]=v;
    workgroupBarrier();
    for(var step=32u;step>0u;step>>=1u){
        if lane<step {parts[lane]+=parts[lane+step];}
        workgroupBarrier();
    }
    let r=parts[0];
    workgroupBarrier();
    return r;
}
fn row_index(g:vec3u)->u32 {return g.x+g.y*65535u;}
fn at(r:u32,j:u32)->u32 {
    if p.batch==0u {return r*p.width+j;}
    return (j/p.stride*p.channels+r)*p.stride+j%p.stride;
}

@compute @workgroup_size(64)
fn normalize(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
    let r=row_index(g);
    if r>=p.rows {return;}
    var mean:f64=0.0;
    var variance:f64=0.0;
    let n=f64(p.width);
    if p.fixed!=0u {
        mean=state[r%p.channels];
        variance=state[p.channels+r%p.channels];
    } else {
        if p.center!=0u {
            // Subtract a pivot before reducing to retain low-order bits at high offsets.
            let pivot=raw[at(r,0u)];
            var t:f64=0.0;
            for(var j=lane;j<p.width;j+=64u){t+=raw[at(r,j)]-pivot;}
            mean=pivot+total(lane,R3(t,0.0,0.0)).x/n;
        }
        var sq:f64=0.0;
        for(var j=lane;j<p.width;j+=64u){
            let d=raw[at(r,j)]-mean;
            sq+=d*d;
        }
        variance=total(lane,R3(sq,0.0,0.0)).x/n;
    }
    let inv=1.0/sqrt(variance+p.eps);
    if lane==0u {
        stats[3u*r]=inv;
        stats[3u*r+1u]=mean;
        stats[3u*r+2u]=variance;
    }
    for(var j=lane;j<p.width;j+=64u){
        let i=at(r,j);
        let c=(i/p.stride)%p.channels;
        var v=(raw[i]-mean)*inv;
        unit[i]=v;
        if p.params!=0u {v*=scale[c];}
        if p.params==2u {v+=bias[c];}
        output[i]=v;
    }
}

@group(0) @binding(1) var<storage,read> moments:array<f64>;
@group(0) @binding(2) var<storage,read_write> running:array<f64>;

// One workgroup owns the counter and all channels. InstanceNorm updates
// average unbiased per-instance variances but never increments the counter.
@compute @workgroup_size(64)
fn update(@builtin(local_invocation_index) lane:u32){
    let offset=2u*p.channels;
    let low=running[offset]+1.0;
    let high=running[offset+1u]+select(f64(0),f64(1),low==4294967296.0);
    let digit=select(low,0.0,low==4294967296.0);
    let count=high*4294967296.0+digit;
    let m=select(p.momentum,1.0/count,p.momentum<0.0);
    let n=f64(p.rows/p.channels);
    for(var c=lane;c<p.channels;c+=64u){
        var value=R2(0.0);
        for(var r=c;r<p.rows;r+=p.channels){
            value+=R2(moments[3u*r+1u],moments[3u*r+2u]);
        }
        let j=p.channels+c;
        let var_unbiased=value.y/n*(f64(p.width)/f64(p.width-1u));
        running[c]=(1.0-m)*running[c]+m*(value.x/n);
        running[j]=(1.0-m)*running[j]+m*var_unbiased;
    }
    storageBarrier();
    if lane==0u && p.batch!=0u {
        running[offset]=digit;
        running[offset+1u]=high;
    }
}

@group(0) @binding(1) var<storage,read> z:array<f64>;
@group(0) @binding(2) var<storage,read> saved:array<f64>;
@group(0) @binding(3) var<storage,read> vec:array<f64>;
@group(0) @binding(4) var<storage,read_write> dst:array<f64>;
@group(0) @binding(5) var<storage,read> dx:array<f64>;
@group(0) @binding(6) var<storage,read> dz:array<f64>;

// The normalization Jacobian before any learned scale is symmetric.
fn projection(r:u32,lane:u32)->R2 {
    if p.fixed!=0u {return R2(0.0);}
    var s=R3(0.0);
    for(var j=lane;j<p.width;j+=64u){
        let i=at(r,j);
        s+=R3(vec[i],z[i]*vec[i],0.0);
    }
    let t=total(lane,s)/f64(p.width);
    return R2(select(0.0,t.x,p.center!=0u),t.y);
}

@compute @workgroup_size(64)
fn jacobian(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
    let r=row_index(g);
    if r>=p.rows {return;}
    let sums=projection(r,lane);
    for(var j=lane;j<p.width;j+=64u){
        let i=at(r,j);
        dst[i]=saved[3u*r]*(vec[i]-sums.x-z[i]*sums.y);
    }
}

@compute @workgroup_size(64)
fn curvature(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
    let r=row_index(g);
    if r>=p.rows {return;}
    let sums=projection(r,lane);
    var terms=R3(0.0);
    for(var j=lane;j<p.width;j+=64u){
        let i=at(r,j);
        terms+=R3(z[i]*dx[i],dz[i]*vec[i],0.0);
    }
    let dots=total(lane,terms)/f64(p.width);
    let inv=saved[3u*r];
    for(var j=lane;j<p.width;j+=64u){
        let i=at(r,j);
        let adj=inv*(vec[i]-sums.x-z[i]*sums.y);
        dst[i]=-inv*(adj*dots.x+dz[i]*sums.y+z[i]*dots.y);
    }
}

fn lane_index(id:vec3u)->u32 {return id.x+id.y*65535u*64u;}
fn window(i:u32,reverse:bool)->vec3u {
    let c=i/p.stride%p.channels;
    let left=select(p.width/2u,(p.width-1u)/2u,reverse);
    return vec3u(i-c*p.stride,c-min(c,left),c+min(p.channels-c,p.width-left));
}

@compute @workgroup_size(64)
fn local(@builtin(global_invocation_id) id:vec3u){
    let i=lane_index(id);
    if i>=p.rows {return;}
    let w=window(i,false);
    var s:f64=0.0;
    for(var c=w.y;c<w.z;c++){
        let x=raw[w.x+c*p.stride];
        s+=x*x;
    }
    let base=p.k+p.eps*s;
    let gain=pow64(base,-p.momentum);
    stats[2u*i]=gain;
    stats[2u*i+1u]=1.0/base;
    unit[i]=raw[i]*gain;
}

@group(0) @binding(5) var<storage,read_write> dbase:array<f64>;
@compute @workgroup_size(64)
fn local_jvp(@builtin(global_invocation_id) id:vec3u){
    let i=lane_index(id);
    if i>=p.rows {return;}
    let w=window(i,false);
    var s:f64=0.0;
    for(var c=w.y;c<w.z;c++){
        let j=w.x+c*p.stride;
        s+=raw[j]*vec[j];
    }
    let u=2.0*p.eps*s*saved[2u*i+1u];
    dbase[i]=u;
    dst[i]=saved[2u*i]*(vec[i]-p.momentum*raw[i]*u);
}
@group(0) @binding(7) var<storage,read> dlog:array<f64>;
@group(0) @binding(8) var<storage,read> input_raw:array<f64>;
@compute @workgroup_size(64)
fn local_vjp(@builtin(global_invocation_id) id:vec3u){
    let i=lane_index(id);
    if i>=p.rows {return;}
    let w=window(i,true);
    var s=R2(0.0);
    for(var c=w.y;c<w.z;c++){
        let j=w.x+c*p.stride;
        let factor=vec[j]*saved[2u*j+1u];
        s.x+=factor*z[j];
        if p.curved!=0u {s.y+=factor*(dz[j]-z[j]*dlog[j]);}
    }
    let a=vec[i]*saved[2u*i];
    let b=2.0*p.eps*p.momentum;
    if p.curved!=0u {
        dst[i]=-p.momentum*a*dlog[i]-b*(dx[i]*s.x+input_raw[i]*s.y);
    } else {dst[i]=a-b*input_raw[i]*s.x;}
}
