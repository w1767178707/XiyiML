// Dims and masks together describe three right-aligned broadcast inputs.
// The stride of a missing/singleton axis is zero. Backward reconstructs
// one output index from the kept and the reduced coordinates.
fn broadcast16_indices(dst:u32,rep:u32,back:bool)->vec4u {
    var at=vec4u(0u);
    var stride=vec4u(1u);
    var retained=dst;
    var reduced=rep;
    for(var j=0u;j<p16.k;j++){
        let width=p16.info[j/4u][j%4u];
        let mask=p16.info[2u+j/4u][j%4u];
        var index=retained%width;
        if back && (mask&(1u<<p16.flags))==0u {
            index=reduced%width;
            reduced/=width;
        }else{retained/=width;}
        let keep=vec4u(vec3u(mask) & vec3u(1u,2u,4u),1u)!=vec4u(0u);
        at+=select(vec4u(0u),stride*index,keep);
        stride*=select(vec4u(1u),vec4u(width),keep);
    }
    return at;
}
fn broadcast16_value(i:u32)->f32{
    let at=broadcast16_indices(i,0u,false);
    let a=left16(at.x);
    if p16.op==38u {return a;}
    let b=right16(at.y);
    if p16.op<256u {return pair(a,b,p16.op);}
    var value=scalar(a,false,p16.op-256u,p16.factor,bitcast<f32>(p16.m))*b;
    if p16.flags!=0u {value+=extra_value16(at.z);}
    return value;
}
@compute @workgroup_size(128)
fn broadcast16(@builtin(global_invocation_id) t:vec3u){
    let word=index16(t);
    let i=2u*word;
    if i>=p16.count {return;}
    var v=vec2f(broadcast16_value(i),0.);
    if i+1u<p16.count {v.y=broadcast16_value(i+1u);}
    out16[word]=encode(v);
}
fn broadcast16_sum(i:u32,lane:u32,step:u32,half:bool)->f32 {
    if i>=p16.count {return 0.;}
    var total=0.;
    for(var j=lane;j<p16.n;j+=step){
        let at=broadcast16_indices(i,j,true);
        let g=extra_value16(at.w);
        var term=g;
        if p16.op!=38u && p16.flags!=2u {
            let a=left16(at.x);
            let b=right16(at.y);
            if p16.op<256u {
                term=pair_grad(a,b,g,p16.op)[p16.flags];
            }else if p16.flags==0u {
                term=(g*b)*scalar(a,true,p16.op-256u,p16.factor,bitcast<f32>(p16.m));
            }else{
                term=g*scalar(a,false,p16.op-256u,p16.factor,bitcast<f32>(p16.m));
            }
        }
        total=add_sum16(total,term,half);
    }
    return total;
}
@compute @workgroup_size(128)
fn broadcast16_grad(@builtin(global_invocation_id) t:vec3u){
    let word=index16(t);
    if 2u*word>=p16.count {return;}
    let half=half_sum16(p16.info[5].w!=0u,p16.n,1u);
    out16[word]=encode(vec2f(broadcast16_sum(word*2u,0u,1u,half),broadcast16_sum(word*2u+1u,0u,1u,half)));
}
@compute @workgroup_size(128)
fn broadcast16_fold(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
    let word=g.x+g.y*65535u;
    if 2u*word>=p16.count {return;}
    let half=half_sum16(p16.info[5].w!=0u,p16.n,128u);
    let sx=broadcast16_sum(word*2u,lane,128u,half);
    let sy=broadcast16_sum(word*2u+1u,lane,128u,half);
    let sums=reduce_pair16(lane,vec2f(sx,sy),half);
    if lane==0u {out16[word]=encode(sums);}
}
