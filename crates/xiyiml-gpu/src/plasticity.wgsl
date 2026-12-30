struct Layout {
    steps:u32, batch:u32, inputs:u32, outputs:u32,
    rule:u32, stride:u32, lane:u32, flags:u32,
    decay_pre:f32, decay_post:f32, decay_e:f32, tau_e:f32,
    depress:vec2f, potentiate:vec2f,
    raw_shape:vec4u, padded_shape:vec4u, windows:vec4u, taps:vec4u,
    strides:vec4u, dilation:vec4u, before:vec4u,
}
@group(0) @binding(0) var<uniform> p:Layout;
@group(0) @binding(1) var<storage,read> pre:array<f32>;
@group(0) @binding(2) var<storage,read> post:array<f32>;
@group(0) @binding(3) var<storage,read> first:array<f32>;
@group(0) @binding(4) var<storage,read> second:array<f32>;
@group(0) @binding(5) var<storage,read_write> traces:array<f32>;
@group(0) @binding(6) var<storage,read_write> pairs:array<f32>;
@group(0) @binding(7) var<storage,read_write> history:array<f32>;
@group(0) @binding(8) var<storage,read_write> delta:array<f32>;
@group(0) @binding(2) var<storage,read_write> padded_frames:array<f32>;

fn coords(i:u32,d:vec3u) -> vec3u {
    return vec3u(i%d.x,(i/d.x)%d.y,i/(d.x*d.y));
}

fn offset3(c:vec3u,d:vec3u) -> u32 {
    return c.x+d.x*(c.y+d.y*c.z);
}

fn remap(x:i32,n:i32) -> u32 {
    if x>=0 && x<n {return u32(x);}
    if p.before.w==1u {
        if x<0 {return u32(-x);}
        return u32((n-1)-(x-(n-1)));
    }
    if p.before.w==3u {
        if x<0 {return u32(x+n);}
        return u32(x-n);
    }
    return u32(clamp(x,0,n-1));
}

@compute @workgroup_size(128)
fn pad_frames(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x+id.y*65535u*128u;
    if i>=p.steps*p.batch*p.inputs {return;}
    let c=vec3i(coords(i%p.padded_shape.w,p.padded_shape.xyz))-vec3i(p.before.xyz);
    let n=vec3i(p.raw_shape.xyz);
    if p.before.w==0u && (any(c<vec3i(0)) || any(c>=n)) {
        padded_frames[i]=0.;
        return;
    }
    let src=vec3u(remap(c.x,n.x),remap(c.y,n.y),remap(c.z,n.z));
    padded_frames[i]=pre[(i/p.padded_shape.w)*p.raw_shape.w+offset3(src,p.raw_shape.xyz)];
}

fn modulation(i:u32, weights:u32) -> vec2f {
    if (p.flags&2u)!=0u {return vec2f(first[i],first[i+weights]);}
    return first[i]*vec2f(p.depress.x,p.potentiate.x)+vec2f(p.depress.y,p.potentiate.y);
}

fn reward_credit(j:u32,t:u32,l:u32,update:f32) -> f32 {
    var credit=pairs[j];
    if p.rule==2u {
        credit=history[j]*p.decay_e+credit/p.tau_e;
        history[j]=credit;
    }
    pairs[j]=update;
    return credit*second[t*p.stride+l*p.lane];
}

// Each time slice stores the entire presynaptic frame followed by the postsynaptic frame.
@compute @workgroup_size(128)
fn spike_traces(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x+id.y*65535u*128u;
    let nx=p.inputs*p.batch;
    let ny=p.outputs*p.batch;
    if i>=nx+ny {return;}
    var trace=0.;
    if (p.flags&1u)!=0u {
        if i<nx {trace=first[i];} else {trace=second[i-nx];}
    }
    let decay=select(p.decay_post,p.decay_pre,i<nx);
    for(var t=0u;t<p.steps;t++) {
        var z=0.;
        if i<nx {z=pre[t*nx+i];} else {z=post[t*ny+i-nx];}
        if p.rule==0u {trace=trace-trace/decay+z;} else {trace=trace*decay+z;}
        traces[t*(nx+ny)+i]=trace;
    }
}

// One invocation owns its complete synaptic update and per-sample eligibility.
@compute @workgroup_size(128)
fn synapse_pairs(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x+id.y*65535u*128u;
    let weights=p.inputs*p.outputs;
    if i>=weights {return;}
    let nx=p.inputs*p.batch;
    let ny=p.outputs*p.batch;
    let f=modulation(i,weights);
    let a=f.x;
    let b=f.y;
    var sum=0.;
    for(var t=0u;t<p.steps;t++) {
        let start=t*(nx+ny);
        for(var l=0u;l<p.batch;l++) {
            let x=l*p.inputs+i%p.inputs;
            let y=l*p.outputs+i/p.inputs;
            let update=b*(traces[start+x]*post[t*ny+y])-a*(traces[start+nx+y]*pre[t*nx+x]);
            if p.rule==0u {
                sum+=update;
            } else {
                sum+=reward_credit(l*weights+i,t,l,update);
            }
        }
    }
    delta[i]=sum;
}

var<workgroup> partials:array<vec2f,128>;
fn reduce_windows(lane:u32,v:vec2f) -> vec2f {
    partials[lane]=v;
    for(var d=64u;d>0u;d/=2u) {
        workgroupBarrier();
        if lane<d {partials[lane]+=partials[lane+d];}
    }
    // Only lane zero consumes the result. Each lane reads its own slot before reuse.
    workgroupBarrier();
    return partials[lane];
}

// One workgroup per shared weight, with parallel reduction over spatial windows.
@compute @workgroup_size(128)
fn conv_pairs(@builtin(workgroup_id) group_id:vec3u,@builtin(local_invocation_index) lane:u32) {
    let i=group_id.x+group_id.y*65535u;
    let sites=p.windows.w;
    let filters=p.outputs/sites;
    let per_filter=p.taps.w*p.strides.w;
    let weights=filters*per_filter;
    if i>=weights {return;}
    let o=i/per_filter;
    let c=(o/p.dilation.w)*p.strides.w+(i%per_filter)/p.taps.w;
    let tap=coords(i%p.taps.w,p.taps.xyz)*p.dilation.xyz;
    let x0=c*p.padded_shape.w+offset3(tap,p.padded_shape.xyz);
    let y0=o*sites;
    let nx=p.inputs*p.batch;
    let ny=p.outputs*p.batch;
    let f=modulation(i,weights);
    let a=f.x;
    let b=f.y;
    var sum=0.;
    var total=vec2f(0.);
    for(var t=0u;t<p.steps;t++) {
        let start=t*(nx+ny);
        for(var l=0u;l<p.batch;l++) {
            var local=vec2f(0.);
            for(var j=lane;j<sites;j+=128u) {
                let base=coords(j,p.windows.xyz)*p.strides.xyz;
                let x=l*p.inputs+x0+offset3(base,p.padded_shape.xyz);
                let y=l*p.outputs+y0+j;
                local+=vec2f(traces[start+x]*post[t*ny+y],traces[start+nx+y]*pre[t*nx+x]);
            }
            if p.rule==0u {
                total+=local;
            } else {
                let v=reduce_windows(lane,local);
                if lane==0u {sum+=reward_credit(l*weights+i,t,l,b*v.x-a*v.y);}
            }
        }
    }
    if p.rule==0u {
        let v=reduce_windows(lane,total);
        sum=b*v.x-a*v.y;
    }
    if lane==0u {delta[i]=sum;}
}
