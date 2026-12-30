// Appended to hh_real64.wgsl. No f32 conversions in graph math.
struct Config { dims:vec4u, extra:vec4u, scale:f64, shift:f64,
    shape:array<vec4u,2>,lhs:array<vec4u,2>,rhs:array<vec4u,2> }
@group(0) @binding(0) var<uniform> cfg:Config;
@group(0) @binding(1) var<storage,read> x:array<f64>;
@group(0) @binding(2) var<storage,read_write> result:array<f64>;
@group(0) @binding(3) var<storage,read> y:array<f64>;
@group(0) @binding(4) var<storage,read_write> aux:array<f64>;

fn index(id:vec3u)->u32 {return id.x+65535u*64u*id.y;}
fn sigmoid64(a:f64)->f64 {
    let v=real_exp(-abs(a));
    return select(v,1.0,a>=0.0)/(1.0+v);
}

fn arithmetic64(op:u32,a:f64,b:f64)->f64 {
    switch op {
        case 0u: {return select(a,0.0,a<0.0);}
        case 4u: {return a*cfg.scale+cfg.shift;}
        case 5u: {return a*a;}
        case 8u: {return a+b;}
        case 9u: {return a-b;}
        case 10u: {return a*b;}
        case 11u: {return a/b;}
        default: {return -a*b;}
    }
}

@compute @workgroup_size(64)
fn point(@builtin(global_invocation_id) id:vec3u){
    let i=index(id);
    if i>=cfg.dims.x {return;}
    var ia=i;
    var ib=i;
    if cfg.extra.x!=0u {
        var remaining=i;
        ia=0u;
        ib=0u;
        for(var d=0u;d<cfg.extra.x;d++){
            let width=cfg.shape[d/4u][d%4u];
            let c=remaining%width;
            remaining/=width;
            ia+=c*cfg.lhs[d/4u][d%4u];
            ib+=c*cfg.rhs[d/4u][d%4u];
        }
    }
    let a=x[ia];
    if cfg.dims.y==14u {result[i]=a;return;}
    let b=y[ib];
    let op=cfg.dims.y;
    var v:f64;
    switch op {
        case 0u,4u,5u,8u,9u,10u,11u,12u: {v=arithmetic64(op,a,b);}
        case 1u: {v=sigmoid64(a);}
        case 2u: {
            if abs(a)<0.0001 {v=a*(1.0-a*a/3.0);}
            else {let e=real_exp(-2.0*abs(a));v=sign(a)*(1.0-e)/(1.0+e);}
        }
        case 3u: {v=a*sigmoid64(a);}
        case 6u: {v=real_exp(a);}
        case 7u: {v=sqrt(a);}
        case 13u: {v=select(b,0.0,a>0.0);}
        // A where mask uses a strictly positive test. CUDA ReLU backward
        // clears the seed for a <= 0, so a NaN primal keeps the seed.
        case 15u: {v=select(0.0,b,a>0.0);}
        case 16u: {v=select(b,0.0,a<=0.0);}
        case 17u: {v=b*a*(1.0-a);}
        case 18u: {v=b*(1.0-a*a);}
        case 19u: {let s=sigmoid64(a);v=b*s*(1.0+a*(1.0-s));}
        case 20u: {v=b*cfg.scale;}
        case 21u: {v=b*2.0*a;}
        case 22u: {v=b*a;}
        case 23u: {v=0.5*b/a;}
        // Local curvature times the tangent times the original adjoint.
        case 33u: {v=b*a*(1.0-a)*(1.0-2.0*a);}
        case 34u: {v=-2.0*b*a*(1.0-a*a);}
        case 35u: {let s=sigmoid64(a); v=b*s*(1.0-s)*(2.0+a*(1.0-2.0*s));}
        case 37u: {v=2.0*b;}
        case 38u: {v=a*b;}
        case 39u: {v=-0.25*b/(a*a*a);}
        case 208u,209u,210u,211u,212u,213u: {v=pair64(op,a,b,u32(cfg.scale));}
        default: {
            let order=((op-64u)%48u)/16u;
            let values=scalar64(op-16u*order,a,cfg.scale,cfg.shift);
            v=select(values[order]*b,values.x,order==0u);
        }
    }
    result[i]=v;
}

// Tiles are shared across the forward product and both transpose products.
var<workgroup> left:array<f64,256>;
var<workgroup> right:array<f64,256>;
@compute @workgroup_size(16,16)
fn product(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_id) t:vec3u){
    let m=cfg.dims.x;
    let n=cfg.dims.y;
    let k=cfg.dims.z;
    let flags=cfg.dims.w;
    var tile=group.x+group.y*65535u;
    let cols=(n+15u)/16u;
    let tiles=cols*((m+15u)/16u);
    if tile>=tiles*cfg.extra.x {return;}
    var start_a=0u;
    var start_b=0u;
    var start_out=0u;
    if cfg.extra.x>1u {
        let batch=tile/tiles;
        tile%=tiles;
        start_out=batch*m*n;
        var ia=batch;
        var ib=batch;
        if cfg.extra.y>0u {
            ia=0u;
            ib=0u;
            var linear=batch;
            for(var d=0u;d<cfg.extra.y;d++){
                let width=cfg.shape[d/4u][d%4u];
                let coord=linear%width;
                linear/=width;
                ia+=coord*cfg.lhs[d/4u][d%4u];
                ib+=coord*cfg.rhs[d/4u][d%4u];
            }
        }
        start_a=ia*m*k;
        start_b=ib*k*n;
    }
    let row=tile/cols*16u+t.y;
    let col=tile%cols*16u+t.x;
    var total:f64=0.0;
    // A short contraction or a narrow matrix wastes most lanes in a 16x16
    // tile. Read the live terms directly in the same order, without barriers.
    if k<=8u || ((m<=4u || n<=4u) && k<=64u) {
        if row<m && col<n {
            for(var i=0u;i<k;i++) {
                let a=x[start_a+select(row*k+i,i*m+row,(flags&1u)!=0u)];
                let b=y[start_b+select(i*n+col,col*k+i,(flags&2u)!=0u)];
                total=fma(a,b,total);
            }
            if (flags&4u)!=0u {total+=aux[col];}
            result[start_out+row*n+col]=total;
        }
        return;
    }
    let slot=t.y*16u+t.x;
    for(var offset=0u;offset<k;offset+=16u){
        let j=offset+t.x;
        let i=offset+t.y;
        var a:f64=0.0;
        var b:f64=0.0;
        if row<m && j<k { a=x[start_a+select(row*k+j,j*m+row,(flags&1u)!=0u)]; }
        if col<n && i<k { b=y[start_b+select(i*n+col,col*k+i,(flags&2u)!=0u)]; }
        left[slot]=a;
        right[slot]=b;
        workgroupBarrier();
        for(var r=0u;r<16u;r++){total=fma(left[t.y*16u+r],right[r*16u+t.x],total);}
        workgroupBarrier();
    }
    if row<m && col<n {
        if (flags&4u)!=0u {total+=aux[col];}
        result[start_out+row*n+col]=total;
    }
}

var<workgroup> partial:array<f64,64>;
@compute @workgroup_size(64)
fn reduce_axis(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) lane:u32){
    let block=group.x+65535u*group.y;
    let width=cfg.dims.y;
    let inner=cfg.dims.z;
    // One output per lane for short axes. Preserve the old tree's 4,2,1
    // pairing (including zero padding), so cancellation behaves consistently.
    if width<=8u {
        let row=block*64u+lane;
        if row>=cfg.dims.x {return;}
        let start=row/inner*inner*width+row%inner;
        var a=x[start];
        var b=x[start+inner]; // width one is a host-side view
        var c:f64=0.0;
        var d:f64=0.0;
        if width>=3u {c=x[start+2u*inner];}
        if width>=4u {d=x[start+3u*inner];}
        if width>=5u {a+=x[start+4u*inner];}
        if width>=6u {b+=x[start+5u*inner];}
        if width>=7u {c+=x[start+6u*inner];}
        if width==8u {d+=x[start+7u*inner];}
        result[row]=(0.0+((a+c)+(b+d)))*cfg.scale;
        return;
    }
    let row=block;
    if row>=cfg.dims.x {return;}
    let start=row/inner*inner*width+row%inner;
    var sum:f64=0.0;
    for(var j=lane;j<width;j+=64u){sum+=x[start+j*inner];}
    partial[lane]=sum;
    for(var r=32u;r>0u;r/=2u){
        workgroupBarrier();
        if lane<r {partial[lane]+=partial[lane+r];}
    }
    if lane==0u {result[row]=partial[0]*cfg.scale;}
}

@compute @workgroup_size(64)
fn reorder(@builtin(global_invocation_id) id:vec3u){
    let i=index(id);
    if i>=cfg.dims.x {return;}
    let width=cfg.dims.y;
    let inner=cfg.dims.z;
    if cfg.dims.w==0u {
        result[i]=x[i/inner/width*inner+i%inner]*cfg.scale;
    } else if cfg.dims.w>=2u {
        let j=i/inner*width+cfg.extra.x+i%inner;
        if cfg.dims.w==2u {result[i]=x[j];} else {result[j]=x[i];}
    } else {
        let second=cfg.extra.x;
        let mid=cfg.extra.y;
        let a=i/inner/second/mid%width;
        let b=i/inner%second;
        let base=i/inner/second/mid/width*width*mid*second;
        let j=base+(b*mid+(i/inner/second%mid))*width+a;
        result[j*inner+i%inner]=x[i];
    }
}

// log(sum) for a stabilized softmax, where 1 <= sum <= class count.
// Reduce to [sqrt(1/2),sqrt(2)] before the odd atanh series.
fn log_sum(value:f64)->f64{
    var v=value;
    var n:f64=0.0;
    while v>1.4142135623730951 && n<32.0 {v*=0.5;n+=1.0;}
    let t=(v-1.0)/(v+1.0);
    var r:f64=0.0;
    for(var j=23i;j>=1;j-=2){r=1.0/f64(j)+t*t*r;}
    return n*0.6931471805599453+2.0*t*r;
}
@compute @workgroup_size(64)
fn classify(@builtin(global_invocation_id) id:vec3u){
    let i=index(id);
    let rows=cfg.dims.x;
    if i>=rows {return;}
    let cols=cfg.dims.y;
    let start=i*cols;
    var maximum=x[start];
    for(var j=1u;j<cols;j++){maximum=max(maximum,x[start+j]);}
    var sum:f64=0.0;
    for(var j=0u;j<cols;j++){
        let a=real_exp(x[start+j]-maximum);
        sum+=a;
        result[start+j]=a;
    }
    let label=u32(y[i]);
    aux[i]=(maximum-x[start+label])+log_sum(sum);
    for(var j=0u;j<cols;j++){
        result[start+j]=(result[start+j]/sum-select(f64(0),f64(1),j==label))/f64(rows);
    }
}

// A mask may be [batch,1] while both state branches are [batch,features].
// Select the branch without multiplying unselected NaNs by zero.
struct Choice {
    dims:vec4u, shape:array<vec4u,2>, strides:array<vec4u,6>
}
@group(0) @binding(0) var<uniform> choice:Choice;
@group(0) @binding(4) var<storage,read> other:array<f64>;

fn choice_index(i:u32,j:u32)->u32 {
    if (choice.dims.z & (1u<<j))==0u {return i;}
    var pos=i;
    var addr=0u;
    for(var d=0u;d<choice.dims.y;d++){
        let width=choice.shape[d/4u][d%4u];
        addr+=pos%width*choice.strides[j*2u+d/4u][d%4u];
        pos/=width;
    }
    return addr;
}
@compute @workgroup_size(64)
fn choose64(@builtin(global_invocation_id) id:vec3u){
    let i=index(id);
    if i>=choice.dims.x{return;}
    result[i]=select(other[choice_index(i,2u)],y[choice_index(i,1u)],x[choice_index(i,0u)]>0.0);
}
