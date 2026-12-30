struct Config {
    channels:u32, steps:u32, spatial:u32, samples:u32,
    mode:u32, affine:u32, need_dx:u32, eps:f32,
    momentum:f32,
}
@group(0) @binding(0) var<uniform> p:Config;
@group(0) @binding(1) var<storage,read> x:array<f32>;
// The merge kernel uses these two slots for the shared affine gradients.
@group(0) @binding(2) var<storage,read_write> first:array<f32>;
@group(0) @binding(3) var<storage,read_write> second:array<f32>;
@group(0) @binding(4) var<storage,read_write> records:array<f32>;
@group(0) @binding(5) var<storage,read> weight:array<f32>;
@group(0) @binding(6) var<storage,read> aux:array<f32>;
@group(0) @binding(7) var<storage,read_write> out:array<f32>;

var<workgroup> partial:array<vec2f,128>;
fn sum(lane:u32, value:vec2f)->vec2f {
    partial[lane]=value;
    workgroupBarrier();
    for(var n=64u;n>0u;n>>=1u) {
        if lane<n { partial[lane]+=partial[lane+n]; }
        workgroupBarrier();
    }
    let result=partial[0];
    workgroupBarrier();
    return result;
}

fn index(row:u32,i:u32)->u32 {
    return (i/p.spatial*p.steps*p.channels+row)*p.spatial+i%p.spatial;
}

fn statistics(row:u32,lane:u32)->vec2f {
    let c=row%p.channels;
    if p.mode==2u {return vec2f(first[c],second[c]);}
    let pivot=x[row*p.spatial];
    var acc=0.;
    for(var i=lane;i<p.samples;i+=128u) {acc+=x[index(row,i)]-pivot;}
    let mean=pivot+sum(lane,vec2f(acc,0.)).x/f32(p.samples);
    var sq=0.;
    for(var i=lane;i<p.samples;i+=128u) {
        let z=x[index(row,i)]-mean;
        sq+=z*z;
    }
    return vec2f(mean,sum(lane,vec2f(sq,0.)).x/f32(p.samples));
}

@compute @workgroup_size(128)
fn forward(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32) {
    let row=group.x+group.y*65535u;
    if row>=p.steps*p.channels {return;}
    let c=row%p.channels;
    let stats=statistics(row,lane);
    if p.mode==1u && lane==0u {
        records[2u*row]=stats.x;
        records[2u*row+1u]=stats.y;
    }
    var gain=inverseSqrt(stats.y+p.eps);
    var shift=0.;
    if p.affine!=0u {gain*=weight[c];shift=aux[c];}
    for(var i=lane;i<p.samples;i+=128u) {
        let j=index(row,i);
        out[j]=(x[j]-stats.x)*gain+shift;
    }
}

// One group updates the shared counter once and then processes channels
// independently in chronological order, including cumulative-mean momentum.
var<workgroup> previous:f32;
@compute @workgroup_size(128)
fn update(@builtin(local_invocation_index) lane:u32) {
    if lane==0u {
        var count=records[3];
        for(var i=3u;i>0u;i--) {count=count*65536.+records[i-1u];}
        previous=count;
        var carry=p.steps;
        for(var i=0u;i<4u;i++) {
            let v=u32(records[i])+(carry & 65535u);
            records[i]=f32(v & 65535u);
            carry=(carry>>16u)+(v>>16u);
        }
        records[4]=select(p.momentum,1./(count+f32(p.steps)),p.momentum<0.);
    }
    workgroupBarrier();
    for(var c=lane;c<p.channels;c+=128u) {
        var mean=first[c];
        var variance=second[c];
        for(var t=0u;t<p.steps;t++) {
            let m=select(p.momentum,1./(previous+f32(t+1u)),p.momentum<0.);
            let row=t*p.channels+c;
            mean=(1.-m)*mean+m*x[2u*row];
            let unbiased=x[2u*row+1u]*(f32(p.samples)/f32(p.samples-1u));
            variance=(1.-m)*variance+m*unbiased;
        }
        first[c]=mean;
        second[c]=variance;
    }
}

@compute @workgroup_size(128)
fn reverse(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32) {
    let row=group.x+group.y*65535u;
    if row>=p.steps*p.channels {return;}
    let stats=statistics(row,lane);
    let inv=inverseSqrt(stats.y+p.eps);
    var local=vec2f(0.);
    for(var i=lane;i<p.samples;i+=128u) {
        let j=index(row,i);
        local+=vec2f(aux[j]*(x[j]-stats.x)*inv,aux[j]);
    }
    let totals=sum(lane,local);
    if p.affine!=0u && lane==0u {
        records[2u*row]=totals.x;
        records[2u*row+1u]=totals.y;
    }
    if p.need_dx!=0u {
        let coeff=totals/f32(p.samples);
        var gain=inv;
        if p.affine!=0u {gain*=weight[row%p.channels];}
        for(var i=lane;i<p.samples;i+=128u) {
            let j=index(row,i);
            var g=aux[j];
            if p.mode!=2u {g-=coeff.y+(x[j]-stats.x)*inv*coeff.x;}
            out[j]=g*gain;
        }
    }
}

@compute @workgroup_size(128)
fn merge(@builtin(global_invocation_id) gid:vec3u) {
    let c=gid.x+gid.y*65535u*128u;
    if c>=p.channels {return;}
    var total=vec2f(0.);
    for(var t=p.steps;t>0u;t--) {
        let offset=2u*((t-1u)*p.channels+c);
        total+=vec2f(x[offset],x[offset+1u]);
    }
    first[c]=total.x;
    second[c]=total.y;
}
