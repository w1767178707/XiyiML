// Two adjacent logical elements per storage word. An odd tensor has
// exactly one unused lane, even when a row crosses a word boundary.
struct Config16 {
    count:u32, format:u32, op:u32, factor:f32,
    m:u32, k:u32, n:u32, flags:u32,
    info:array<vec4u,6>,
}
@group(0) @binding(0) var<uniform> p16: Config16;
@group(0) @binding(1) var<storage,read> a16:array<u32>;
@group(0) @binding(2) var<storage,read_write> out16:array<u32>;
@group(0) @binding(3) var<storage,read> b16:array<u32>;
@group(0) @binding(4) var<storage,read> extra16:array<u32>;
@group(0) @binding(5) var<storage,read_write> failed:atomic<u32>;

fn pair16(bits:u32)->vec2f {
    if p16.format==1u {return decode_half(bits);}
    return bitcast<vec2f>(vec2u(bits<<16u,bits & 0xffff0000u));
}
fn encode(v:vec2f)->u32 {
    let x=rounded(v.x,p16.format);
    let y=rounded(v.y,p16.format);
    if p16.format==1u {return encode_half(vec2f(x,y));}
    return (bitcast<u32>(x)>>16u) | (bitcast<u32>(y) & 0xffff0000u);
}
fn left16(i:u32)->f32 {return pair16(a16[i/2u])[i%2u];}
fn right16(i:u32)->f32 {return pair16(b16[i/2u])[i%2u];}
fn index16(t:vec3u)->u32 {return t.x+t.y*65535u*128u;}

@compute @workgroup_size(128)
fn narrow16(@builtin(global_invocation_id) t:vec3u) {
    let i=index16(t);
    if i*2u>=p16.count {return;}
    var v=vec2f(bitcast<f32>(a16[i*2u]),0.);
    if i*2u+1u<p16.count {v.y=bitcast<f32>(a16[i*2u+1u]);}
    out16[i]=encode(v*p16.factor);
}
@compute @workgroup_size(128)
fn widen16(@builtin(global_invocation_id) t:vec3u) {
    let i=index16(t);
    if i*2u>=p16.count {return;}
    let v=bitcast<vec2u>(pair16(a16[i]));
    out16[i*2u]=v.x;
    if i*2u+1u<p16.count {out16[i*2u+1u]=v.y;}
}

// These single operations end at an F16 storage boundary. Check biased
// exponents before computing so neither inputs nor nonzero results can
// be flushed to zero, even on devices that flush half subnormals.
fn safe_pair16(a:u32,b:u32,op:u32)->bool {
    let x=vec2u(a>>10u,a>>26u)&vec2u(31u);
    let y=vec2u(b>>10u,b>>26u)&vec2u(31u);
    if op==2u {
        // 2^-14 <= abs(product) <= (2-2^-10)^2 * 2^14 < 65504.
        return all(min(x,y)>vec2u(0u)) && all(max(x,y)<vec2u(31u)) &&
               all(x+y>=vec2u(16u)) && all(x+y<=vec2u(44u));
    }
    // Each operand is a multiple of 2^-14 and at most 32752.
    return all(min(x,y)>=vec2u(11u)) && all(max(x,y)<=vec2u(29u));
}

@compute @workgroup_size(128)
fn point16(@builtin(global_invocation_id) t:vec3u) {
    let i=index16(t);
    if i*2u>=p16.count {return;}
    if p16.op<=2u && p16.flags!=0u && i*2u+1u<p16.count && safe_pair16(a16[i],b16[i],p16.op) {
        let a=vec2<Narrow>(decode_half(a16[i]));
        let b=vec2<Narrow>(decode_half(b16[i]));
        var result:vec2<Narrow>;
        switch p16.op {
            case 0u:{result=a+b;}
            case 1u:{result=a-b;}
            default:{result=a*b;}
        }
        out16[i]=encode_half(vec2f(result));
        return;
    }
    let x=pair16(a16[i]);
    var v=vec2f(0.);
    switch p16.op {
        case 0u:{v=x+pair16(b16[i]);}
        case 1u:{v=x-pair16(b16[i]);}
        case 2u:{v=x*pair16(b16[i]);}
        case 3u:{v=x/pair16(b16[i]);}
        case 4u:{v=x*p16.factor;}
        case 5u:{v=select(x,vec2f(0.),x<vec2f(0.));}
        case 6u:{v=select(vec2f(0.),pair16(b16[i]),x>vec2f(0.));}
        case 8u:{v=x-p16.factor*pair16(b16[i]);}
        case 10u,11u: {
            // Own both output lanes even if the GLU split crosses a word.
            let half_width=p16.k;
            for(var lane=0u;lane<2u && 2u*i+lane<p16.count;lane++){
                let j=2u*i+lane;
                if p16.op==10u {
                    let l=j+(j/half_width)*half_width;
                    v[lane]=left16(l)*sigmoid(left16(l+half_width));
                } else {
                    let block=j/(2u*half_width);
                    let l=block*2u*half_width+j%half_width;
                    let gate=sigmoid(left16(l+half_width));
                    let upstream=right16(block*half_width+j%half_width);
                    v[lane]=upstream*gate;
                    if j!=l {v[lane]*=left16(l)*(1.-gate);}
                }
            }
        }
        default:{ // expand a reduction seed, skipping the reduced axis
            for(var lane=0u;lane<2u && 2u*i+lane<p16.count;lane++){
                let j=2u*i+lane;
                v[lane]=right16((j/p16.k/p16.m)*p16.k+j%p16.k)*p16.factor;
            }
        }
    }
    if i*2u+1u==p16.count {v.y=0.;}
    out16[i]=encode(v);
}

@compute @workgroup_size(128)
fn reduce16(@builtin(global_invocation_id) t:vec3u) {
    let i=index16(t);
    if i*2u>=p16.count {return;}
    var sums=vec2f(0.);
    let half=half_sum16(p16.flags!=0u,p16.m,1u);
    if p16.k%2u==0u {
        // Aligned feature pairs share one word on every reduction step.
        let stride=p16.k/2u;
        let first=(i/stride)*p16.m*stride+i%stride;
        for(var r=0u;r<p16.m;r++) {
            sums=add_pair16(sums,pair16(a16[first+r*stride]),half);
        }
    } else {
        for(var lane=0u;lane<2u && 2u*i+lane<p16.count;lane++){
            let j=i*2u+lane;
            let start=(j/p16.k)*p16.m*p16.k+j%p16.k;
            for(var r=0u;r<p16.m;r++) {
                sums[lane]=add_sum16(sums[lane],left16(start+r*p16.k),half);
            }
        }
    }
    out16[i]=encode(sums*p16.factor);
}

fn finite16(v:f32)->bool {return (bitcast<u32>(v)&0x7f800000u)!=0x7f800000u;}
@compute @workgroup_size(128)
fn candidate16(@builtin(global_invocation_id) t:vec3u) {
    let i=index16(t);
    if i*2u>=p16.count {return;}
    let grad=pair16(b16[i])/bitcast<f32>(p16.flags);
    // Unscale in F32. A valid gradient scale (e.g. 65536) can exceed F16.
    var bits:u32;
    if p16.op!=0u {
        let w=vec2<Narrow>(pair16(a16[i]));
        bits=encode(vec2f(w-Narrow(p16.factor)*vec2<Narrow>(grad)));
    } else {
        bits=encode(pair16(a16[i])-p16.factor*grad);
    }
    let next=pair16(bits);
    let ok=finite16(next.x) && finite16(grad.x) &&
        (i*2u+1u==p16.count || (finite16(next.y) && finite16(grad.y)));
    if !ok || (i==0u && !finite16(bitcast<f32>(extra16[0]))) {atomicStore(&failed,1u);}
    out16[i]=bits;
}

fn mat_a(r:u32,k:u32)->f32 {
    return left16(select(r*p16.k+k,k*p16.m+r,(p16.flags & 1u)!=0u));
}
fn mat_b(k:u32,c:u32)->f32 {
    return right16(select(k*p16.n+c,c*p16.k+k,(p16.flags & 2u)!=0u));
}
fn plus_bias(x:f32,c:u32)->f32 {
    var v=x;
    if (p16.flags & 4u)!=0u {
        if (p16.flags & 32u)!=0u {v=rounded(v,p16.format);}
        v+=pair16(extra16[c/2u])[c%2u];
    }
    if (p16.flags & 8u)!=0u && v<0. {v=0.;}
    return v;
}
fn update_sum(s:vec2f,v:f32,w:vec2f)->vec2f {
    if (p16.flags & 16u)!=0u {return accumulate_half(s,v,w);}
    return s+v*w;
}

// A 16 x 16 result tile, including the transpose modes for dX and dW.
var<workgroup> tile_a:array<array<vec2f,9>,16>;
var<workgroup> tile_b:array<array<vec2f,9>,16>;
fn product_tile16(t:vec3u,r:u32,c:u32,odd:bool)->vec2f {
    var sums=vec2f(0.);
    for(var base=0u;base<p16.k;base+=16u){
        let j=base+t.x*2u;
        let i=base+t.y;
        var u=vec2f(0.);
        var v=vec2f(0.);
        if r<p16.m && j<p16.k {
            if (p16.flags & 1u)==0u && p16.k%2u==0u {u=pair16(a16[(r*p16.k+j)/2u]);}
            else {
                u.x=mat_a(r,j);
                if j+1u<p16.k {u.y=mat_a(r,j+1u);}
            }
        }
        if odd && i<p16.k {
            // An odd tile advances by 14 columns. The last pair supplies
            // the overlap column and column zero for the next row.
            if c<p16.n {v.x=mat_b(i,c);}
            if t.x==7u {v.y=mat_b(i,0u);}
            else if c+1u<p16.n {v.y=mat_b(i,c+1u);}
        } else if c<p16.n && i<p16.k {
            if (p16.flags & 2u)==0u {v=pair16(b16[(i*p16.n+c)/2u]);}
            else {v=vec2f(mat_b(i,c),mat_b(i,c+1u));}
        }
        tile_a[t.y][t.x]=u;
        tile_b[t.y][t.x]=v;
        workgroupBarrier();
        for(var z=0u;z<8u;z++){
            let uv=tile_a[t.y][z];
            sums=update_sum(sums,uv.x,tile_b[z*2u][t.x]);
            sums=update_sum(sums,uv.y,tile_b[z*2u+1u][t.x]);
        }
        workgroupBarrier();
    }
    return sums;
}

@compute @workgroup_size(8,16)
fn product16(@builtin(local_invocation_id) t:vec3u,@builtin(workgroup_id) g:vec3u) {
    let tiles=(p16.n+15u)/16u;
    let tile=g.x+g.y*65535u;
    let r=(tile/tiles)*16u+t.y;
    let c=(tile%tiles)*16u+t.x*2u;
    let sums=product_tile16(t,r,c,false);
    if r<p16.m && c<p16.n {
        out16[(r*p16.n+c)/2u]=encode(vec2f(plus_bias(sums.x,c),plus_bias(sums.y,c+1u)));
    }
}

// In odd-width matrices each even row ends in a word shared with
// the next row. Exchange halves in workgroup memory so exactly one
// invocation writes each word. No atomics, output clear or dense copy.
fn product_odd16(t:vec3u,tile:u32) {
    let tiles=(p16.n+12u)/14u;
    let r=(tile/tiles)*16u+t.y;
    let c=(tile%tiles)*14u+t.x*2u;
    let sums=product_tile16(t,r,c,true);
    tile_a[t.y][t.x]=sums;
    workgroupBarrier();
    if r>=p16.m {return;}
    if c==p16.n-1u && (r&1u)==0u {
        var next=0.;
        if r+1u<p16.m {next=plus_bias(tile_a[t.y+1u][7].y,0u);}
        out16[(r*p16.n+c)/2u]=encode(vec2f(plus_bias(sums.x,c),next));
    } else if t.x<7u && c<p16.n-1u {
        let col=c+(r&1u);
        var pair=sums;
        if (r&1u)!=0u {pair=vec2f(sums.y,tile_a[t.y][t.x+1u].x);}
        out16[(r*p16.n+col)/2u]=encode(vec2f(plus_bias(pair.x,col),plus_bias(pair.y,col+1u)));
    }
}

@compute @workgroup_size(128)
fn tails16(@builtin(global_invocation_id) t:vec3u){
    let i=index16(t);
    if p16.op!=0u {
        product_odd16(vec3u(i%8u,(i/8u)%16u,0u),i/128u);
        return;
    }
    if i*2u>=p16.count {return;}
    var result=vec2f(0.);
    for(var lane=0u;lane<2u && i*2u+lane<p16.count;lane++){
        let index=i*2u+lane;
        let row=index/p16.n;
        let col=index%p16.n;
        var sum=vec2f(0.);
        for(var k=0u;k<p16.k;k++){
            sum=update_sum(sum,mat_a(row,k),vec2f(mat_b(k,col)));
        }
        result[lane]=plus_bias(sum.x,col);
    }
    out16[i]=encode(result);
}
