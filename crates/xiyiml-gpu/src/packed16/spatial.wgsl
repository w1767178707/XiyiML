// Spatial grids use depth, height, width, channels. Unit axes are
// inserted on the left so all ranks share one convolution and its adjoint.
fn volume16(shape:vec3u)->u32 {return shape.x*shape.y*shape.z;}
fn flatten16(q:vec3u,s:vec3u)->u32 {return (q.x*s.y+q.y)*s.z+q.z;}
fn coord16(i:u32,s:vec3u)->vec3u {return vec3u(i/s.z/s.y%s.x,i/s.z%s.y,i%s.z);}
fn extra_value16(i:u32)->f32 {return pair16(extra16[i/2u])[i%2u];}

fn conv_value16(i:u32)->f32 {
    let transposed=p16.op==1u;
    let from_grid=select(p16.info[0],p16.info[1],transposed);
    let to_grid=select(p16.info[1],p16.info[0],transposed);
    let kernel=p16.info[2].xyz;
    let stride=p16.info[3].xyz;
    let pad=p16.info[4].xyz;
    let dilation=p16.info[5].xyz;
    let in_group=select(p16.k,p16.n,transposed);
    let out_group=select(p16.n,p16.k,transposed);
    let half=half_sum16(p16.info[5].w!=0u,in_group*volume16(kernel),1u);
    let plane=i/volume16(to_grid.xyz);
    let pos=coord16(i,to_grid.xyz);
    let batch=plane/to_grid.w;
    let ch=plane%to_grid.w;
    let first=ch/out_group*in_group;
    var sum=0.;
    var fresh=true;
    for(var c=0u;c<in_group;c++){
        let base=(batch*from_grid.w+first+c)*volume16(from_grid.xyz);
        let weight=select(ch*in_group+c,(first+c)*out_group+ch%out_group,transposed)*volume16(kernel);
        for(var z=0u;z<kernel.x;z++){
            for(var y=0u;y<kernel.y;y++){
                for(var x=0u;x<kernel.z;x++){
                    let tap=vec3u(z,y,x);
                    var loc=pos*stride+tap*dilation-pad;
                    if transposed {
                        let q=pos+pad-tap*dilation;
                        if any(q%stride!=vec3u(0u)) {continue;}
                        loc=q/stride;
                    }
                    // Wrapped negative indices also fail this unsigned bound.
                    if all(loc<from_grid.xyz) {
                        let a=left16(base+flatten16(loc,from_grid.xyz));
                        let b=right16(weight+flatten16(tap,kernel));
                        if half {
                            // Preserve cancellation in the serial convolution
                            // dot before the two raw products are rounded.
                            let term=a*b;
                            if fresh && abs(sum+term)<=max(abs(sum),abs(term))*0.0009765625 {
                                sum+=term;
                            } else {
                                fresh=fresh && (sum==0. || term==0.);
                                sum=add_sum16(sum,term,true);
                            }
                        } else {sum+=a*b;}
                    }
                }
            }
        }
    }
    if (p16.flags&1u)!=0u {sum+=extra_value16(ch);}
    return select(sum,0.,(p16.flags&2u)!=0u && sum<0.);
}

@compute @workgroup_size(128)
fn conv16(@builtin(global_invocation_id) id:vec3u){
    let word=index16(id);
    if word*2u>=p16.count {return;}
    var pair=vec2f(conv_value16(word*2u),0.);
    if word*2u+1u<p16.count {pair.y=conv_value16(word*2u+1u);}
    out16[word]=encode(pair);
}

// Each workgroup owns two adjacent gradients. No atomics, even for
// overlapping windows and weights shared across all items of a batch.
@compute @workgroup_size(128)
fn conv_dw16(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let word=group.x+65535u*group.y;
    if word*2u>=p16.count {return;}
    let a=p16.info[0];
    let b=p16.info[1];
    let kernel=p16.info[2].xyz;
    let pixels=volume16(b.xyz);
    let half=half_sum16(p16.info[5].w!=0u,p16.m*pixels,128u);
    var sums=vec2f(0.);
    for(var j=0u;j<2u;j++){
        let i=word*2u+j;
        if i>=p16.count {break;}
        let channel_pair=i/volume16(kernel);
        let oc=channel_pair/p16.k;
        let ic=oc/p16.n*p16.k+channel_pair%p16.k;
        let delta=coord16(i,kernel)*p16.info[5].xyz-p16.info[4].xyz;
        for(var r=lane;r<p16.m*pixels;r+=128u){
            let loc=coord16(r,b.xyz)*p16.info[3].xyz+delta;
            if all(loc<a.xyz) {
                let batch=r/pixels;
                let src=(batch*a.w+ic)*volume16(a.xyz)+flatten16(loc,a.xyz);
                let dst=(batch*b.w+oc)*pixels+r%pixels;
                sums[j]=add_sum16(sums[j],left16(src)*right16(dst),half);
            }
        }
    }
    let total=reduce_pair16(lane,sums,half);
    if lane==0u {out16[word]=encode(total);}
}

@compute @workgroup_size(128)
fn conv_db16(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let word=group.x+65535u*group.y;
    if word*2u>=p16.count {return;}
    let half=half_sum16(p16.info[5].w!=0u,p16.m*p16.k,128u);
    var sums=vec2f(0.);
    for(var i=lane;i<p16.m*p16.k;i+=128u){
        let src=(i/p16.k*p16.count+word*2u)*p16.k+i%p16.k;
        sums.x=add_sum16(sums.x,left16(src),half);
        if word*2u+1u<p16.count {sums.y=add_sum16(sums.y,left16(src+p16.k),half);}
    }
    let total=reduce_pair16(lane,sums,half);
    if lane==0u {out16[word]=encode(total);}
}

// k consecutive elements share one affine feature, n features per
// sample. For layer/RMS normalization k=1. For channel normalization
// it is the spatial volume. The row width is independent of both.
@group(0) @binding(5) var<storage,read_write> norm_stats16:array<f32>;
@group(0) @binding(6) var<storage,read> stored_mean16:array<f32>;
@group(0) @binding(7) var<storage,read> stored_var16:array<f32>;
// BatchNorm groups one channel across all N samples. The other
// normalizations reduce consecutive rows.
fn norm_index16(row:u32,j:u32)->u32{
    if (p16.flags&64u)!=0u {return (j/p16.k*p16.n+row)*p16.k+j%p16.k;}
    return row*p16.info[0].x+j;
}
fn norm_feature16(i:u32)->u32 {return i/p16.k%p16.n;}
fn norm_weight16(i:u32)->f32 {
    if (p16.flags&1u)!=0u {return right16(norm_feature16(i));}
    return 1.;
}
fn normalized16(i:u32,mean:f32,inv:f32,center:f32,proj:f32)->f32 {
    let z=(left16(i)-mean)*inv;
    let w=norm_weight16(i);
    if p16.op==1u {return inv*(extra_value16(i)*w-center-z*proj);}
    var y=z*w;
    if (p16.flags&2u)!=0u {y+=extra_value16(norm_feature16(i));}
    return y;
}

@compute @workgroup_size(128)
fn norm16(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let row=group.x+65535u*group.y;
    if row>=p16.m {return;}
    let rms=(p16.flags&4u)!=0u;
    let width=p16.info[0].x;
    let start=row*width;
    let size=f32(width);
    let frozen=(p16.flags&256u)!=0u;
    let batch=(p16.flags&64u)!=0u;
    var mean=0.;
    var variance=0.;
    if frozen {
        mean=stored_mean16[row%p16.n];
        variance=stored_var16[row%p16.n];
    }else{
        if !rms {
            var pivot=0.;
            if batch {pivot=left16(norm_index16(row,0u));}
            for(var j=lane;j<width;j+=128u){mean+=left16(norm_index16(row,j))-pivot;}
            mean=pivot+combine16(lane,mean,false)/size;
        }
        var ss=0.;
        for(var j=lane;j<width;j+=128u){
            let x=left16(norm_index16(row,j))-mean;
            ss+=x*x;
        }
        variance=combine16(lane,ss,false)/size;
        if p16.op==0u && (p16.flags&128u)!=0u && lane==0u {
            norm_stats16[2u*row]=mean;
            norm_stats16[2u*row+1u]=variance;
        }
    }
    let inv=inverseSqrt(variance+p16.factor);
    var center=0.;
    var proj=0.;
    if p16.op==1u {
        if (p16.flags&16u)!=0u && lane==0u {
            norm_stats16[2u*row]=mean;
            norm_stats16[2u*row+1u]=inv;
        }
        if (p16.flags&8u)==0u {return;}
        if !frozen {
            for(var j=lane;j<width;j+=128u){
                let i=norm_index16(row,j);
                let g=extra_value16(i)*norm_weight16(i);
                center+=g;
                proj+=g*((left16(i)-mean)*inv);
            }
            if rms {center=0.;}
            else {center=combine16(lane,center,false)/size;}
            proj=combine16(lane,proj,false)/size;
        }
    }
    if batch {
        // Odd planes may share a word with the adjacent channel.
        if p16.k%2u!=0u {
            for(var j=lane;j<width;j+=128u){
                let i=norm_index16(row,j);
                var pair_out=vec2f(0.);
                pair_out[i%2u]=normalized16(i,mean,inv,center,proj);
                atomicOr(&row_out16[i/2u],encode(pair_out));
            }
        }else{
            for(var j=2u*lane;j<width;j+=256u){
                let i=norm_index16(row,j);
                let x=normalized16(i,mean,inv,center,proj);
                let y=normalized16(i+1u,mean,inv,center,proj);
                atomicStore(&row_out16[i/2u],encode(vec2f(x,y)));
            }
        }
        return;
    }
    // Use full-word stores except for words straddling two rows.
    let end=start+width;
    for(var word=start/2u+lane;word*2u<end;word+=128u){
        let i=word*2u;
        if i<start {
            let y=normalized16(i+1u,mean,inv,center,proj);
            atomicOr(&row_out16[word],encode(vec2f(0.,y)));
        } else if i+1u==end {
            let x=normalized16(i,mean,inv,center,proj);
            atomicOr(&row_out16[word],encode(vec2f(x,0.)));
        } else {
            let x=normalized16(i,mean,inv,center,proj);
            let y=normalized16(i+1u,mean,inv,center,proj);
            atomicStore(&row_out16[word],encode(vec2f(x,y)));
        }
    }
}

@group(0) @binding(4) var<storage,read> norm_cache16:array<f32>;
@compute @workgroup_size(128)
fn norm_affine16(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let word=group.x+65535u*group.y;
    if word*2u>=p16.n {return;}
    var dw=vec2f(0.);
    var db=vec2f(0.);
    let weight=(p16.flags&16u)!=0u;
    let bias_grad=(p16.flags&32u)!=0u;
    let half=half_sum16(p16.info[5].w!=0u,p16.count/p16.n,128u);
    for(var r=lane;r<p16.count/p16.n;r+=128u) {
        for(var j=0u;j<2u;j++){
            let f=word*2u+j;
            if f>=p16.n {break;}
            let i=(r/p16.k*p16.n+f)*p16.k+r%p16.k;
            let grad=right16(i);
            if weight {
                let row=select(i/p16.info[0].x,f,(p16.flags&64u)!=0u);
                let z=(left16(i)-norm_cache16[2u*row])*norm_cache16[2u*row+1u];
                dw[j]=add_sum16(dw[j],z*grad,half);
            }
            if bias_grad {db[j]=add_sum16(db[j],grad,half);}
        }
    }
    if weight {
        let total=reduce_pair16(lane,dw,half);
        if lane==0u {out16[word]=encode(total);}
    }
    if bias_grad {
        let total=reduce_pair16(lane,db,half);
        if lane==0u {value_grad16[word]=encode(total);}
    }
}

// Only channel-sized running history and paired row statistics use F32.
// InstanceNorm averages unbiased per-instance variance, not pooled variance.
@group(0) @binding(1) var<storage,read> observed16:array<f32>;
@group(0) @binding(2) var<storage,read_write> mean16:array<f32>;
@group(0) @binding(3) var<storage,read_write> variance16:array<f32>;
@group(0) @binding(4) var<storage,read> counter16:array<f32>;
@compute @workgroup_size(128)
fn running16(@builtin(global_invocation_id) gid:vec3u){
    let c=index16(gid);
    if c>=p16.n {return;}
    var momentum=bitcast<f32>(p16.info[0].y);
    if (p16.flags&64u)!=0u {momentum=counter16[4];}
    let width=f32(p16.info[0].x);
    var sample=vec2f(0.);
    for(var row=c;row<p16.m;row+=p16.n){
        sample+=vec2f(observed16[row*2u],observed16[row*2u+1u]);
    }
    sample/=f32(p16.m/p16.n);
    sample.y*=width/(width-1.);
    let next=(1.-momentum)*vec2f(mean16[c],variance16[c])+momentum*sample;
    if p16.info[0].z!=0u && (!finite16(next.x)||!finite16(next.y)){atomicStore(&failed,1u);}
    mean16[c]=next.x;
    variance16[c]=next.y;
}
