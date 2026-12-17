struct Layout {
    m:u32, n:u32, k:u32, rank:u32, ta:u32, tb:u32, tiles:u32, pad:u32,
    dims:array<vec4u,2>, a_stride:array<vec4u,2>, b_stride:array<vec4u,2>,
}
@group(0) @binding(0) var<uniform> p:Layout;
@group(0) @binding(1) var<storage,read> a:array<f32>;
@group(0) @binding(2) var<storage,read> b:array<f32>;
@group(0) @binding(3) var<storage,read_write> dst:array<f32>;
// Transpose gradient panels in shared memory, padding rows to avoid bank conflicts.
var<workgroup> atile:array<array<f32,17>,16>;
var<workgroup> btile:array<array<f32,17>,16>;

@compute @workgroup_size(16,16)
fn batch_product(@builtin(workgroup_id) group:vec3u, @builtin(local_invocation_id) t:vec3u) {
    product_tile(group, t, false);
}

@compute @workgroup_size(16,16)
fn reduced_product(@builtin(workgroup_id) group:vec3u, @builtin(local_invocation_id) t:vec3u) {
    product_tile(group, t, true);
}

fn product_tile(group:vec3u, t:vec3u, reduce:bool) {
    let tile=group.x+group.y*65535u;
    if tile>=p.tiles {return;}
    let width=(p.n+15u)/16u;
    let height=(p.m+15u)/16u;
    let first_row=tile/width%height*16u;
    let first_col=tile%width*16u;
    let row=first_row+t.y;
    let col=first_col+t.x;
    let batch=tile/width/height;
    var rem=batch;
    var ia=0u;
    var ib=0u;
    for(var j=0u;j<p.rank;j++) {
        let size=p.dims[j/4u][j%4u];
        let i=rem%size;
        ia+=i*p.a_stride[j/4u][j%4u];
        ib+=i*p.b_stride[j/4u][j%4u];
        rem/=size;
    }
    var acc=0.;
    for(var base=0u;base<p.k;base+=16u) {
        let x=base+t.x;
        let y=base+t.y;
        var av=0.;
        var bv=0.;
        if p.ta!=0u {
            let r=first_row+t.x;
            if y<p.k && r<p.m {av=a[ia+y*p.m+r];}
            atile[t.x][t.y]=av;
        } else {
            if row<p.m && x<p.k {av=a[ia+row*p.k+x];}
            atile[t.y][t.x]=av;
        }
        if p.tb!=0u {
            let c=first_col+t.y;
            if c<p.n && x<p.k {bv=b[ib+c*p.k+x];}
            btile[t.x][t.y]=bv;
        } else {
            if col<p.n && y<p.k {bv=b[ib+y*p.n+col];}
            btile[t.y][t.x]=bv;
        }
        workgroupBarrier();
        for(var d=0u;d<16u;d++) {acc+=atile[t.y][d]*btile[d][t.x];}
        workgroupBarrier();
    }
    if !reduce {
        if row<p.m && col<p.n {dst[(batch*p.m+row)*p.n+col]=acc;}
        return;
    }
    // Match rows.wgsl's reduction tree for a single tile of at most 16 rows.
    atile[t.y][t.x]=select(0.,acc,row<p.m);
    workgroupBarrier();
    for(var d=8u;d>0u;d>>=1u) {
        if t.y<d {atile[t.y][t.x]+=atile[t.y+d][t.x];}
        workgroupBarrier();
    }
    if t.y==0u && col<p.n {
        let total=atile[0][t.x];
        dst[batch*p.n+col]=select(total,total/f32(p.m),p.pad!=0u);
    }
}
