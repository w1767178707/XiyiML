struct Params {
    op:u32, count:u32, steps:u32, heads:u32,
    groups:u32, freq:u32, ranks:u32, width:u32,
}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> x:array<f32>;
@group(0) @binding(2) var<storage,read> y:array<f32>;
@group(0) @binding(3) var<storage,read> z:array<f32>;
@group(0) @binding(4) var<storage,read_write> dst:array<f32>;
@group(0) @binding(5) var<storage,read> dy:array<f32>;
@group(0) @binding(6) var<storage,read_write> gy:array<f32>;
@group(0) @binding(7) var<storage,read_write> gz:array<f32>;
const PI:f32=3.141592653589793;

fn sigmoid(v:f32)->f32 {
    let e=exp(-abs(v));
    return select(e,1.,v>=0.)/(1.+e);
}

fn velocity_index(row:u32,f:u32)->u32 {
    return (row/(p.heads/p.groups))*p.freq+f;
}

struct RotaryPair {
    first:u32, distance:u32, angle:u32, has_angle:bool, c:f32, s:f32,
}

fn rotary_pair(i:u32)->RotaryPair {
    let half_width=p.width/2u;
    let pair=i%half_width;
    let row=i/half_width;
    let first=row*p.ranks*p.width+select(2u*pair,pair,p.op==4u);
    let distance=select(1u,half_width,p.op==4u);
    var rot=RotaryPair(first,distance,row*p.freq+pair,pair<p.freq,1.,0.);
    if rot.has_angle {
        let theta=y[rot.angle];
        rot.c=cos(theta);
        rot.s=sin(theta);
    }
    return rot;
}

@compute @workgroup_size(128)
fn mamba_forward(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x+id.y*65535u*128u;
    if i>=p.count {return;}
    if p.op==0u {
        let v=x[i];
        if v>=0. {dst[i]=1.+v;} else {dst[i]=1./(1.-v);}
    } else if p.op==1u {
        let f=i%p.freq;
        let head=i/p.freq;
        let start=(head/p.heads)*p.steps*p.heads+head%p.heads;
        var theta=0.;
        if p.ranks!=0u {theta=z[i];}
        for(var t=0u;t<p.steps;t++) {
            let row=start+t*p.heads;
            theta+=tanh(x[velocity_index(row,f)])*y[row]*PI;
            dst[row*p.freq+f]=theta;
        }
    } else if p.op==2u {
        let alpha=exp(x[i]);
        let gate=sigmoid(z[i]);
        dst[3u*i]=alpha;
        dst[3u*i+1u]=(1.-gate)*y[i]*alpha;
        dst[3u*i+2u]=gate*y[i];
    } else {
        let rot=rotary_pair(i);
        for(var r=0u;r<p.ranks;r++){
            let a=rot.first+r*p.width;
            let b=a+rot.distance;
            dst[a]=x[a]*rot.c-x[b]*rot.s;
            dst[b]=x[b]*rot.c+x[a]*rot.s;
        }
    }
}

@compute @workgroup_size(128)
fn mamba_vjp(@builtin(global_invocation_id) id:vec3u){
    let i=id.x+id.y*65535u*128u;
    if i>=p.count {return;}
    if p.op==0u {
        let v=1.-min(x[i],0.);
        dst[i]=dy[i]/(v*v);
    } else if p.op==1u {
        let f=i%p.freq;
        let head=i/p.freq;
        let start=(head/p.heads)*p.steps*p.heads+head%p.heads;
        var carry=0.;
        for(var t=p.steps;t>0u;t--) {
            let row=start+(t-1u)*p.heads;
            let j=row*p.freq+f;
            carry+=dy[j];
            let v=tanh(x[velocity_index(row,f)]);
            dst[j]=(carry*PI*y[row])*(1.-v*v);
            gy[j]=carry*PI*v;
        }
        if p.ranks!=0u {gz[i]=carry;}
    } else if p.op==2u {
        let alpha=exp(x[i]);
        let gate=sigmoid(z[i]);
        let db=dy[3u*i+1u]*alpha;
        let dc=dy[3u*i+2u];
        dst[i]=(dy[3u*i]+dy[3u*i+1u]*(1.-gate)*y[i])*alpha;
        gy[i]=db*(1.-gate)+dc*gate;
        gz[i]=(dc-db)*y[i]*gate*(1.-gate);
    } else {
        let rot=rotary_pair(i);
        var dtheta=0.;
        for(var r=0u;r<p.ranks;r++){
            let a=rot.first+r*p.width;
            let b=a+rot.distance;
            dst[a]=dy[a]*rot.c+dy[b]*rot.s;
            dst[b]=dy[b]*rot.c-dy[a]*rot.s;
            dtheta+=dst[b]*x[a]-dst[a]*x[b];
        }
        if rot.has_angle {gy[rot.angle]=dtheta;}
    }
}
