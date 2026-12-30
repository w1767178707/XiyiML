struct Params {
    count:u32, src:u32, dst:u32, stride:u32,
    kind:u32, fill:PadFill, reverse:u32, start:i32, extent:i32, left:i32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage,read> x:array<PadReal>;
@group(0) @binding(2) var<storage,read_write> y:array<PadReal>;

fn at(base:u32, j:i32)->PadReal {
    if j<0 || j>=i32(p.src) {return 0.;}
    return x[base+u32(j)*p.stride];
}


@compute @workgroup_size(256)
fn pad_axis(@builtin(global_invocation_id) id:vec3u){
    let i=id.x+id.y*65535u*256u;
    if i>=p.count {return;}
    let row=i/p.stride;
    let coord=i32(row%p.dst);
    let base=row/p.dst*p.src*p.stride+i%p.stride;
    let n=p.extent;
    if p.reverse==0u {
        var t=coord-p.left;
        if t<0 || t>=n {
            switch p.kind {
                case 1u: {t=select(2*n-2-t,-t,t<0);}
                case 2u: {t=clamp(t,0,n-1);}
                case 3u: {t=select(t-n,t+n,t<0);}
                default: {y[i]=PadReal(p.fill);return;}
            }
        }
        y[i]=at(base,t+p.start);
        return;
    }
    // Each input owns its sum, including overlapping border contributions.
    let j=coord-p.start;
    if j<0 || j>=n {y[i]=0.;return;}
    let q=j+p.left;
    var sum:PadReal=0.;
    switch p.kind {
        case 1u: {
            if j>0 {sum+=at(base,p.left-j);}
            sum+=at(base,q);
            if j<n-1 {sum+=at(base,p.left+2*n-2-j);}
        }
        case 2u: {
            let first=select(max(0,q),0,j==0);
            let last=select(min(q,i32(p.src)-1),i32(p.src)-1,j==n-1);
            for(var s=first;s<=last;s++){sum+=at(base,s);}
        }
        case 3u: {sum=at(base,q-n)+at(base,q)+at(base,q+n);}
        default: {sum=at(base,q);}
    }
    y[i]=sum;
}
