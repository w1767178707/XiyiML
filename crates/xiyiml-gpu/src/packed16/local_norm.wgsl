// m = channels, k = spatial stride, n = window. Compute channel scales
// in F32, including when the packed inputs contain large finite F16 values.
@compute @workgroup_size(128)
fn local16(@builtin(global_invocation_id) t:vec3u) {
    let word=index16(t);
    if word*2u>=p16.count {return;}
    let left=p16.n/2u;
    let beta=bitcast<f32>(p16.info[0].x);
    let bias=bitcast<f32>(p16.info[0].y);
    var value=vec2f(0.);
    for(var lane=0u;lane<2u && 2u*word+lane<p16.count;lane++){
        let i=2u*word+lane;
        let c=(i/p16.k)%p16.m;
        let base=i-c*p16.k;
        let end=c+min(p16.m-c,p16.n-left);
        var sum=0.;
        for(var j=c-min(c,left);j<end;j++){
            let x=left16(base+j*p16.k);
            sum+=x*x;
        }
        let scale=bias+p16.factor*sum;
        if p16.op!=0u {out16[i]=bitcast<u32>(scale);}
        else {value[lane]=left16(i)/pow(scale,beta);}
    }
    if p16.op==0u {out16[word]=encode(value);}
}

@group(0) @binding(5) var<storage,read> local_scale16:array<f32>;

@compute @workgroup_size(128)
fn local_grad16(@builtin(global_invocation_id) t:vec3u) {
    let word=index16(t);
    if word*2u>=p16.count {return;}
    // Transpose the channel window; even windows are asymmetric.
    let right=p16.n/2u;
    let beta=bitcast<f32>(p16.info[0].x);
    var value=vec2f(0.);
    for(var lane=0u;lane<2u && 2u*word+lane<p16.count;lane++){
        let i=2u*word+lane;
        let c=(i/p16.k)%p16.m;
        let base=i-c*p16.k;
        let end=c+min(p16.m-c,right+1u);
        var sum=0.;
        for(var j=c-min(c,p16.n-right-1u);j<end;j++){
            let k=base+j*p16.k;
            sum+=(right16(k)/local_scale16[k])*pair16(extra16[k/2u])[k%2u];
        }
        value[lane]=right16(i)/pow(local_scale16[i],beta)-2.*p16.factor*beta*left16(i)*sum;
    }
    out16[word]=encode(value);
}
