struct Shape {
    batch:u32, time:u32, heads:u32, rank:u32,
    state:u32, width:u32, first:u32, count:u32,
}
@group(0) @binding(0) var<uniform> s: Shape;
@group(0) @binding(1) var<storage,read> a:array<f32>;
@group(0) @binding(2) var<storage,read> b:array<f32>;
@group(0) @binding(3) var<storage,read> c:array<f32>;
@group(0) @binding(4) var<storage,read> d:array<f32>;
@group(0) @binding(5) var<storage,read> e:array<f32>;
@group(0) @binding(6) var<storage,read_write> y:array<f32>;
@group(0) @binding(7) var<storage,read_write> z:array<f32>;
@group(0) @binding(3) var<storage,read_write> dst:array<f32>;
@group(0) @binding(5) var<storage,read_write> tmp:array<f32>;

fn source(row:u32)->u32 {
    return ((row/s.heads/s.count)*s.time+s.first+row/s.heads%s.count)*s.heads+row%s.heads;
}
fn linear(id:vec3u)->u32 {return id.x+id.y*65535u*128u;}
fn outer(row:u32, cell:u32)->f32 {
    var sum=0.;
    for(var r=0u;r<s.rank;r++){
        let i=row*s.rank+r;
        sum+=a[i*s.state+cell%s.state]*b[i*s.width+cell/s.state];
    }
    return sum;
}

// K, V, coefficients, preceding outer product, incoming state.
@compute @workgroup_size(128)
fn scan(@builtin(global_invocation_id) id:vec3u){
    let lane=linear(id);
    let size=s.width*s.state;
    let bh=lane/size;
    if bh>=s.batch*s.heads {return;}
    let cell=lane%size;
    let start=bh/s.heads*s.count*s.heads+bh%s.heads;
    var value=e[lane];
    var prev=0.;
    if s.first==0u {prev=d[lane];}
    else {prev=outer(source(start)-s.heads,cell);}
    for(var t=0u;t<s.count;t++){
        let slot=start+t*s.heads;
        let j=source(slot);
        let curr=outer(j,cell);
        value=c[j*3u]*value+c[j*3u+1u]*prev+c[j*3u+2u]*curr;
        y[slot*size+cell]=value;
        prev=curr;
    }
    z[lane]=value;
}

// The same contraction computes Y from Q and S, and dV from K and d(VᵀK).
@compute @workgroup_size(128)
fn read_state(@builtin(global_invocation_id) id:vec3u){
    let lane=linear(id);
    let local=lane/s.width;
    let slot=local/s.rank;
    if slot>=s.batch*s.heads*s.count {return;}
    let row=source(slot)*s.rank+local%s.rank;
    let start=(slot*s.width+lane%s.width)*s.state;
    var sum=0.;
    for(var n=0u;n<s.state;n++){sum+=a[row*s.state+n]*b[start+n];}
    dst[row*s.width+lane%s.width]=sum;
}

// Q, dY, coefficients, terminal seed, inter-block adjoint, dS, d(VᵀK).
@compute @workgroup_size(128)
fn adjoint(@builtin(global_invocation_id) id:vec3u){
    let lane=linear(id);
    let size=s.width*s.state;
    let bh=lane/size;
    if bh>=s.batch*s.heads {return;}
    let cell=lane%size;
    let start=bh/s.heads*s.count*s.heads+bh%s.heads;
    var carry=0.;
    if s.first+s.count<s.time {carry=tmp[lane];}
    for(var t=s.count;t>0u;t--){
        let slot=start+(t-1u)*s.heads;
        let j=source(slot);
        var grad=0.;
        var next=0.;
        if s.first+t==s.time {grad=d[lane];}
        else {
            grad=c[(j+s.heads)*3u]*carry;
            next=c[(j+s.heads)*3u+1u]*carry;
        }
        grad+=outer(j,cell);
        y[slot*size+cell]=grad;
        z[slot*size+cell]=next+c[j*3u+2u]*grad;
        carry=grad;
    }
    tmp[lane]=carry;
}

// dY, V, saved states, outer adjoints, dQ and dK.
@group(0) @binding(6) var<storage,read_write> dk:array<f32>;
@compute @workgroup_size(128)
fn qk_grad(@builtin(global_invocation_id) id:vec3u){
    let lane=linear(id);
    let slot=lane/s.state/s.rank;
    if slot>=s.batch*s.heads*s.count {return;}
    let row=source(slot)*s.rank+lane/s.state%s.rank;
    var q=0.;
    var k=0.;
    for(var p=0u;p<s.width;p++){
        let h=(slot*s.width+p)*s.state+lane%s.state;
        q+=a[row*s.width+p]*c[h];
        k+=b[row*s.width+p]*d[h];
    }
    tmp[row*s.state+lane%s.state]=q;
    dk[row*s.state+lane%s.state]=k;
}

// K, V, S, preceding outer product, initial state, dS, dABC.
var<workgroup> dots:array<vec3f,128>;
@compute @workgroup_size(128)
fn parameter_grad(@builtin(workgroup_id) id:vec3u, @builtin(local_invocation_index) lane:u32){
    let slot=id.x+id.y*65535u;
    if slot>=s.batch*s.heads*s.count {return;}
    let size=s.width*s.state;
    let row=source(slot);
    let t=slot/s.heads%s.count;
    let bh=slot/s.heads/s.count*s.heads+slot%s.heads;
    var sum=vec3f(0.);
    for(var cell=lane;cell<size;cell+=128u){
        var last=0.;
        var prev=0.;
        if t==0u {last=e[bh*size+cell];}
        else {last=c[(slot-s.heads)*size+cell];}
        if s.first+t==0u {prev=d[bh*size+cell];}
        else {prev=outer(row-s.heads,cell);}
        sum+=y[slot*size+cell]*vec3f(last,prev,outer(row,cell));
    }
    dots[lane]=sum;
    workgroupBarrier();
    for(var jump=64u;jump>0u;jump/=2u){
        if lane<jump {dots[lane]+=dots[lane+jump];}
        workgroupBarrier();
    }
    if lane==0u {
        z[3u*row]=dots[0u].x;
        z[3u*row+1u]=dots[0u].y;
        z[3u*row+2u]=dots[0u].z;
    }
}
