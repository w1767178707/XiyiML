struct Params { rows:u32, fan:u32, eps:f32, gain:u32 }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> weight:array<f32>;
@group(0) @binding(2) var<storage,read> gains:array<f32>;
@group(0) @binding(3) var<storage,read_write> output:array<f32>;
@group(0) @binding(4) var<storage,read> dy:array<f32>;
@group(0) @binding(5) var<storage,read_write> dg:array<f32>;

var<workgroup> scratch:array<vec4f,128>;
fn reduce(value:vec4f, lane:u32)->vec4f {
    scratch[lane]=value;
    workgroupBarrier();
    for(var stride=64u;stride!=0u;stride>>=1u) {
        if lane<stride { scratch[lane]+=scratch[lane+stride]; }
        workgroupBarrier();
    }
    let total=scratch[0];
    workgroupBarrier();
    return total;
}

fn center(base:u32,lane:u32)->f32 {
    let anchor=weight[base];
    var sum=0.;
    for(var j=lane;j<p.fan;j+=128u) { sum+=weight[base+j]-anchor; }
    return anchor+reduce(vec4f(sum),lane).x/f32(p.fan);
}

fn gain(row:u32)->f32 {
    if p.gain!=0u { return gains[row]; }
    return 1.;
}

@compute @workgroup_size(128)
fn standardize(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32) {
    let row=group.x+65535u*group.y;
    if row>=p.rows {return;}
    let base=row*p.fan;
    let mean=center(base,lane);
    var sum=0.;
    for(var j=lane;j<p.fan;j+=128u) {
        let c=weight[base+j]-mean;
        sum+=c*c;
    }
    let norm=sqrt(reduce(vec4f(sum),lane).x*(f32(p.fan)/f32(p.fan-1u))+p.eps);
    for(var j=lane;j<p.fan;j+=128u) {
        output[base+j]=(weight[base+j]-mean)/norm*gain(row);
    }
}

@compute @workgroup_size(128)
fn standardize_vjp(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32) {
    let row=group.x+65535u*group.y;
    if row>=p.rows {return;}
    let base=row*p.fan;
    let mean=center(base,lane);
    var sum=vec4f(0.);
    for(var j=lane;j<p.fan;j+=128u) {
        let c=weight[base+j]-mean;
        let g=dy[base+j];
        sum+=vec4f(c*c,c*g,g,c);
    }
    let a=reduce(sum,lane);
    let k=f32(p.fan)/f32(p.fan-1u);
    let norm=sqrt(a.x*k+p.eps);
    if lane==0u {dg[row]=a.y/norm;}
    let alpha=k*(a.y/norm)/norm;
    let offset=(a.z-alpha*a.w)/f32(p.fan);
    for(var j=lane;j<p.fan;j+=128u) {
        let i=base+j;
        output[i]=(dy[i]-alpha*(weight[i]-mean)-offset)*gain(row)/norm;
    }
}
