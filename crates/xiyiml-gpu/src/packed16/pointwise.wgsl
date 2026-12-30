// The F32 and compact entry points share the scalar rules in map.wgsl.
// Only the local register values are widened, never the source buffers.
@compute @workgroup_size(128)
fn unary16(@builtin(global_invocation_id) id:vec3u){
    let i=index16(id);
    if i*2u>=p16.count {return;}
    let src=pair16(a16[i]);
    let beta=bitcast<f32>(p16.m);
    var dst=vec2f(0.);
    for(var lane=0u;lane<2u && i*2u+lane<p16.count;lane++){
        let t=src[lane];
        let value=scalar(t,false,p16.op,p16.factor,beta);
        dst[lane]=value;
        if p16.flags!=0u {
            dst[lane]=pullback(t,value,pair16(b16[i])[lane],p16.op,p16.factor,beta);
        }
    }
    out16[i]=encode(dst);
}

// An instruction has one source slot, plus an optional second slot biased by
// one. All intermediates of a fused expression live in F32 registers.
fn expression16(t:f32, seed:f32)->f32 {
    var values:array<f32,9>;
    values[0]=t;
    for(var j=0u;j<p16.op;j++){
        let inst=p16.info[j/4u][j%4u];
        let op=inst&255u;
        let a=(inst>>8u)&255u;
        let b=inst>>16u;
        if b>0u {
            values[j+1u]=pair(values[a],values[b-1u],op);
        } else {
            let s=bitcast<f32>(p16.info[2u+j/4u][j%4u]);
            let u=bitcast<f32>(p16.info[4u+j/4u][j%4u]);
            values[j+1u]=scalar(values[a],false,op,s,u);
        }
    }
    if p16.flags==0u {return values[p16.op];}
    var grad:array<f32,9>;
    grad[p16.op]=seed;
    for(var end=p16.op;end>0u;end--){
        let j=end-1u;
        let inst=p16.info[j/4u][j%4u];
        let op=inst&255u;
        let a=(inst>>8u)&255u;
        let b=inst>>16u;
        if b>0u {
            let d=pair_grad(values[a],values[b-1u],grad[end],op);
            grad[a]+=d.x;
            grad[b-1u]+=d.y;
        } else {
            let s=bitcast<f32>(p16.info[2u+j/4u][j%4u]);
            let u=bitcast<f32>(p16.info[4u+j/4u][j%4u]);
            grad[a]+=pullback(values[a],values[end],grad[end],op,s,u);
        }
    }
    return grad[0];
}

@compute @workgroup_size(128)
fn expr16(@builtin(global_invocation_id) id:vec3u){
    let i=index16(id);
    if i*2u>=p16.count {return;}
    let src=pair16(a16[i]);
    var seed=vec2f(0.);
    if p16.flags!=0u {seed=pair16(b16[i]);}
    var v=vec2f(expression16(src.x,seed.x),0.);
    if i*2u+1u<p16.count {v.y=expression16(src.y,seed.y);}
    out16[i]=encode(v);
}


// Same-shape activation(x) * value + optional residual. No intermediate
// rounding between the activation and the product.
@compute @workgroup_size(128)
fn gate16(@builtin(global_invocation_id) id:vec3u){
    let i=index16(id);
    if i*2u>=p16.count {return;}
    let x=pair16(a16[i]);
    let v=pair16(b16[i]);
    let b=bitcast<f32>(p16.m);
    let gate=vec2f(scalar(x.x,false,p16.op,p16.factor,b),scalar(x.y,false,p16.op,p16.factor,b));
    var y=gate*v;
    if p16.flags!=0u {y+=pair16(extra16[i]);}
    if i*2u+1u==p16.count {y.y=0.;}
    out16[i]=encode(y);
}

@group(0) @binding(5) var<storage,read_write> value_grad16:array<u32>;
@compute @workgroup_size(128)
fn gate_grad16(@builtin(global_invocation_id) id:vec3u){
    let i=index16(id);
    if i*2u>=p16.count {return;}
    let x=pair16(a16[i]);
    let v=pair16(b16[i]);
    let dy=pair16(extra16[i]);
    let b=bitcast<f32>(p16.m);
    var dx=vec2f(0.);
    var dv=vec2f(0.);
    for(var lane=0u;lane<2u && 2u*i+lane<p16.count;lane++){
        dx[lane]=(dy[lane]*v[lane])*scalar(x[lane],true,p16.op,p16.factor,b);
        dv[lane]=dy[lane]*scalar(x[lane],false,p16.op,p16.factor,b);
    }
    out16[i]=encode(dx);
    value_grad16[i]=encode(dv);
}
