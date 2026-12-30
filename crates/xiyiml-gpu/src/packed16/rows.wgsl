// One group per normalization row. Adjacent logical values can belong to
// different rows on odd widths or strided axes. Contiguous even rows
// instead write both halves in one store without a preceding clear.
@group(0) @binding(2) var<storage,read_write> row_out16:array<atomic<u32>>;
var<workgroup> scratch16:array<f32,128>;

// Keep the serial part of a sum short enough to avoid F16 stagnation
// (e.g. adding ones stops advancing at 2048). Tree sums use 128 lanes.
fn half_sum16(requested:bool,width:u32,lanes:u32)->bool {
    return requested && width<=512u*lanes;
}

// Bound the two inputs before conversion, including products computed
// in F32. Large intermediate sums may cancel before final packing.
fn add_sum16(x:f32,y:f32,half:bool)->f32 {
    if !half {return x+y;}
    let a=abs(x);
    let b=abs(y);
    if max(a,b)<=32752. && min(a,b)>=0.00006103515625 {
        // Round both partials before combining them. Mixing a previously
        // rounded sum with its unrounded opposite creates false residuals.
        return f32(Narrow(x)+Narrow(y));
    }
    return x+y;
}

fn add_pair16(a:vec2f,b:vec2f,half:bool)->vec2f {
    if !half {return a+b;}
    // Keep the two lanes independent. Mask out unsafe operands before
    // narrowing; selecting the result alone would still convert them.
    let use_half=(max(abs(a),abs(b))<=vec2f(32752.)) &
                 (min(abs(a),abs(b))>=vec2f(0.00006103515625));
    let x=vec2<Narrow>(select(vec2f(0.),a,use_half));
    let y=vec2<Narrow>(select(vec2f(0.),b,use_half));
    return select(a+b,vec2f(x+y),use_half);
}

// Both components of a packed output follow the same tree. Only lane 0
// consumes the result. A final barrier permits reuse by the next pair.
var<workgroup> pair_scratch16:array<vec2f,128>;
fn reduce_pair16(lane:u32,values:vec2f,half:bool)->vec2f {
    var total=values;
    pair_scratch16[lane]=total;
    for(var step=64u;step>0u;step>>=1u) {
        workgroupBarrier();
        if lane<step {
            total=add_pair16(total,pair_scratch16[lane+step],half);
            pair_scratch16[lane]=total;
        }
    }
    workgroupBarrier();
    return total;
}

fn combine16(lane:u32, value:f32, peak:bool)->f32 {
    return reduce_row16(lane,value,peak,false);
}

fn reduce_row16(lane:u32, value:f32, peak:bool, half:bool)->f32 {
    scratch16[lane]=value;
    for(var step=64u;step>0u;step>>=1u) {
        workgroupBarrier();
        if lane<step {
            let x=scratch16[lane];
            let y=scratch16[lane+step];
            if peak {
                scratch16[lane]=max(x,y);
            } else {
                scratch16[lane]=add_sum16(x,y,half);
            }
        }
    }
    workgroupBarrier();
    let total=scratch16[0];
    workgroupBarrier();
    return total;
}

@compute @workgroup_size(128)
fn rows16(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let row=group.x+65535u*group.y;
    if row>=p16.m {return;}
    let width=p16.n;
    let stride=p16.k;
    let start=(row/stride)*stride*width+row%stride;
    let log_mode=p16.op==1u;
    let sign=select(1.,-1.,p16.op==2u);
    let backward=(p16.flags&1u)!=0u;
    let half=half_sum16((p16.flags&2u)!=0u,width,128u);
    var peak=0.;
    var sum=0.;
    if backward {
        for(var j=lane;j<width;j+=128u){
            let idx=start+j*stride;
            let term=select(left16(idx)*right16(idx),right16(idx),log_mode);
            sum=add_sum16(sum,term,half);
        }
    } else {
        peak=bitcast<f32>(0xff800000u);
        for(var j=lane;j<width;j+=128u){peak=max(peak,sign*left16(start+j*stride));}
        peak=combine16(lane,peak,true);
        for(var j=lane;j<width;j+=128u){
            let term=exp(sign*left16(start+j*stride)-peak);
            sum=add_sum16(sum,term,half);
        }
    }
    sum=reduce_row16(lane,sum,false,half);
    var label=0u;
    if p16.op==3u {
        label=b16[row];
        if lane==0u {losses16[row]=peak-left16(start+label*stride)+log(sum);}
    }
    if stride==1u && width%2u==0u {
        for(var j=2u*lane;j<width;j+=256u) {
            let idx=start+j;
            let a=row_element16(idx,j,peak,sum,label);
            let b=row_element16(idx+1u,j+1u,peak,sum,label);
            atomicStore(&row_out16[idx/2u],encode(vec2f(a,b)));
        }
    } else {
        for(var j=lane;j<width;j+=128u) {
            let idx=start+j*stride;
            let v=row_element16(idx,j,peak,sum,label);
            let bits=encode(vec2f(v,0.))&65535u;
            atomicOr(&row_out16[idx/2u],bits<<((idx%2u)*16u));
        }
    }
}

fn row_element16(idx:u32,j:u32,peak:f32,sum:f32,label:u32)->f32 {
    let x=left16(idx);
    let sign=select(1.,-1.,p16.op==2u);
    if (p16.flags&1u)!=0u {
        let g=right16(idx);
        if p16.op==1u {return g-exp(x)*sum;}
        return sign*x*(g-sum);
    }
    if p16.op==1u {return x-peak-log(sum);}
    let v=exp(sign*x-peak)/sum;
    if p16.op==3u {return (v-select(0.,1.,j==label))/f32(p16.m)*p16.factor;}
    return v;
}

// Each lane handles at most ceil(width/128) terms before the tree.
// Keep the same opt-in and per-lane limits as other parallel reductions.
@compute @workgroup_size(128)
fn fold_axis16(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32) {
    let word=group.x+65535u*group.y;
    let j=word*2u;
    if j>=p16.count {return;}
    let width=p16.m;
    let stride=p16.k;
    let half=half_sum16(p16.flags!=0u,width,128u);
    var sums=vec2f(0.);
    if stride%2u==0u {
        // Adjacent outputs share the same reduction coordinates.
        let first=(j/stride)*width*stride+j%stride;
        for(var r=lane;r<width;r+=128u) {
            sums=add_pair16(sums,pair16(a16[(first+r*stride)/2u]),half);
        }
    } else if stride==1u && width%2u==0u {
        // Both rows begin on word boundaries. Read two terms at a time.
        let first=word*width;
        for(var r=lane;r<width/2u;r+=128u) {
            let a=pair16(a16[first+r]);
            var terms=vec2f(add_sum16(a.x,a.y,half),0.);
            if j+1u<p16.count {
                let b=pair16(a16[first+width/2u+r]);
                terms.y=add_sum16(b.x,b.y,half);
            }
            sums=add_pair16(sums,terms,half);
        }
    } else {
        // Keep independent scalar offsets: the second output may cross
        // an outer slice, and the final storage word can lack a high half.
        let first=(j/stride)*width*stride+j%stride;
        let second=((j+1u)/stride)*width*stride+(j+1u)%stride;
        for(var r=lane;r<width;r+=128u) {
            var terms=vec2f(left16(first+r*stride),0.);
            if j+1u<p16.count {terms.y=left16(second+r*stride);}
            sums=add_pair16(sums,terms,half);
        }
    }
    let total=reduce_pair16(lane,sums,half);
    if lane==0u {out16[word]=encode(total*p16.factor);}
}
