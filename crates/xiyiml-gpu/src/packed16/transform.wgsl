// One writer per pair. Active dimensions carry (input length, output
// length, input stride, output stride). Skip unchanged runs even when
// they separate two resized axes, e.g. depth and width.
fn unchanged16(i:u32, first:u32, step:u32, count:u32)->u32 {
    var src=1u; var dst=1u; var base=0u;
    for(var a=0u;a<count;a++){
        let d=p16.info[first+step*a];
        base+=(i%d.w)/dst*src;
        src=d.x*d.z;
        dst=d.y*d.w;
    }
    return base+i/dst*src;
}

// A reverse edge is either a contiguous range (replication) or a list
// of up to three reflected / wrapped positions.
struct PadEdges16 { offsets:vec3u, count:u32, stride:u32 }
fn pad_edges16(i:u32, axis:u32)->PadEdges16 {
    if axis>=p16.m {return PadEdges16(vec3u(0u),1u,0u);}
    let d=p16.info[2u*axis];
    let spec=vec4i(p16.info[2u*axis+1u]);
    let j=i32((i/d.w)%d.y)-spec.x;
    let n=spec.y;
    var edges:PadEdges16;
    if j<0 || j>=n {return edges;}
    let mid=j+spec.z;
    if p16.op==2u {
        let first=select(max(0,mid),0,j==0);
        let last=select(min(i32(d.x)-1,mid),i32(d.x)-1,j==n-1);
        return PadEdges16(vec3u(u32(first)*d.z),u32(max(0,last-first+1)),d.z);
    }
    var candidates=vec3i(-1,mid,-1);
    if p16.op==1u {
        if j>0 {candidates.x=spec.z-j;}
        if j<n-1 {candidates.z=spec.z+2*n-2-j;}
    } else if p16.op==3u {
        candidates=vec3i(mid-n,mid,mid+n);
    }
    for(var k=0u;k<3u;k++){
        let v=candidates[k];
        if v>=0 && v<i32(d.x) {
            edges.offsets[edges.count]=u32(v)*d.z;
            edges.count++;
        }
    }
    return edges;
}
fn edge16(e:PadEdges16,j:u32)->u32 {
    if e.stride>0u {return e.offsets.x+e.stride*j;}
    return e.offsets[j];
}
fn pad_value16(i:u32)->f32 {
    var base=unchanged16(i,0u,2u,p16.m);
    if p16.k==0u {
        for(var a=0u;a<p16.m;a++){
            let d=p16.info[2u*a];
            let spec=vec4i(p16.info[2u*a+1u]);
            let n=spec.y;
            var j=i32((i/d.w)%d.y)-spec.z;
            if j<0 || j>=n {
                switch p16.op {
                    case 1u: {j=select(2*n-2-j,-j,j<0);}
                    case 2u: {j=clamp(j,0,n-1);}
                    case 3u: {j=select(j-n,j+n,j<0);}
                    default: {return p16.factor;}
                }
            }
            base+=u32(j+spec.x)*d.z;
        }
        return left16(base);
    }
    let x=pad_edges16(i,0u);
    let y=pad_edges16(i,1u);
    let z=pad_edges16(i,2u);
    var sum=0.;
    for(var a=0u;a<z.count;a++){
        let plane=base+edge16(z,a);
        for(var b=0u;b<y.count;b++){
            let row=plane+edge16(y,b);
            for(var c=0u;c<x.count;c++){sum+=left16(row+edge16(x,c));}
        }
    }
    return sum;
}
@compute @workgroup_size(128)
fn pad16(@builtin(global_invocation_id) t:vec3u){
    let i=2u*index16(t);
    if i>=p16.count {return;}
    var v=vec2f(pad_value16(i),0.);
    if i+1u<p16.count {v.y=pad_value16(i+1u);}
    out16[i/2u]=encode(v);
}

// CSR tables describe either forward weights or their transpose.
// Accumulate in F32 across all axes and round only on the final store.
@group(0) @binding(5) var<storage,read> filter16:array<u32>;
fn filter_x16(i:u32,base:u32)->f32 {
    let d=p16.info[0];
    let row=(i/d.w)%d.y;
    var sum=0.;
    for(var j=b16[row];j<b16[row+1u];j+=2u){
        sum+=left16(base+b16[j]*d.z)*bitcast<f32>(b16[j+1u]);
    }
    return sum;
}
fn filter_y16(i:u32,base:u32)->f32 {
    if p16.op<2u {return filter_x16(i,base);}
    let d=p16.info[1];
    let row=(i/d.w)%d.y;
    var sum=0.;
    for(var j=extra16[row];j<extra16[row+1u];j+=2u){
        sum+=filter_x16(i,base+extra16[j]*d.z)*bitcast<f32>(extra16[j+1u]);
    }
    return sum;
}
fn resize_value16(i:u32)->f32 {
    let base=unchanged16(i,3u,1u,p16.op);
    if p16.op<3u {return filter_y16(i,base);}
    let d=p16.info[2];
    let row=(i/d.w)%d.y;
    var sum=0.;
    for(var j=filter16[row];j<filter16[row+1u];j+=2u){
        sum+=filter_y16(i,base+filter16[j]*d.z)*bitcast<f32>(filter16[j+1u]);
    }
    return sum;
}
@compute @workgroup_size(128)
fn resize16(@builtin(global_invocation_id) t:vec3u){
    let i=2u*index16(t);
    if i>=p16.count {return;}
    var v=vec2f(resize_value16(i),0.);
    if i+1u<p16.count {v.y=resize_value16(i+1u);}
    out16[i/2u]=encode(v);
}

// Share map.wgsl's permutation layout and index calculation. One invocation
// owns a whole output word, including pairs that cross a row boundary.
@compute @workgroup_size(128)
fn permute16(@builtin(global_invocation_id) t:vec3u) {
    let word=index16(t);
    let i=word*2u;
    if i>=p.count {return;}
    let lo=binary_indices(i).x;
    if p.left[0].x==1u && p.dims[0].x%2u==0u {
        out16[word]=a16[lo/2u];
        return;
    }
    var bits=(a16[lo/2u]>>(16u*(lo%2u)))&65535u;
    if i+1u<p.count {
        let hi=binary_indices(i+1u).x;
        bits|=(a16[hi/2u]>>(16u*(hi%2u)))<<16u;
    }
    out16[word]=bits;
}
