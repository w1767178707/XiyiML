// Full 64x128 blocks. Each lane advances two 4x8 row groups in K order.
var<workgroup> wide_a: array<array<vec4f, 64>, 4>;
var<workgroup> wide_b: array<array<vec4f, 32>, 16>;

struct WideAcc { lo0: mat4x4f, lo1: mat4x4f, hi0: mat4x4f, hi1: mat4x4f }

// Fixed matrix indices keep the 8x8 accumulator in registers.
fn wide_step(s:WideAcc, tid:vec3u, k:u32) -> WideAcc {
    var acc=s;
    let r0=tid.y*4u+0u;
    let a0=mat4x4f(wide_a[k/4u][r0+0u],wide_a[k/4u][r0+1u],wide_a[k/4u][r0+2u],wide_a[k/4u][r0+3u]);
    let r1=tid.y*4u+32u;
    let a1=mat4x4f(wide_a[k/4u][r1+0u],wide_a[k/4u][r1+1u],wide_a[k/4u][r1+2u],wide_a[k/4u][r1+3u]);
    let b0_0=wide_b[k+0u][tid.x+0u];
    acc.lo0[0]+=a0[0][0]*b0_0;
    acc.lo0[1]+=a0[1][0]*b0_0;
    acc.lo0[2]+=a0[2][0]*b0_0;
    acc.lo0[3]+=a0[3][0]*b0_0;
    acc.hi0[0]+=a1[0][0]*b0_0;
    acc.hi0[1]+=a1[1][0]*b0_0;
    acc.hi0[2]+=a1[2][0]*b0_0;
    acc.hi0[3]+=a1[3][0]*b0_0;
    let b1_0=wide_b[k+0u][tid.x+16u];
    acc.lo1[0]+=a0[0][0]*b1_0;
    acc.lo1[1]+=a0[1][0]*b1_0;
    acc.lo1[2]+=a0[2][0]*b1_0;
    acc.lo1[3]+=a0[3][0]*b1_0;
    acc.hi1[0]+=a1[0][0]*b1_0;
    acc.hi1[1]+=a1[1][0]*b1_0;
    acc.hi1[2]+=a1[2][0]*b1_0;
    acc.hi1[3]+=a1[3][0]*b1_0;
    let b0_1=wide_b[k+1u][tid.x+0u];
    acc.lo0[0]+=a0[0][1]*b0_1;
    acc.lo0[1]+=a0[1][1]*b0_1;
    acc.lo0[2]+=a0[2][1]*b0_1;
    acc.lo0[3]+=a0[3][1]*b0_1;
    acc.hi0[0]+=a1[0][1]*b0_1;
    acc.hi0[1]+=a1[1][1]*b0_1;
    acc.hi0[2]+=a1[2][1]*b0_1;
    acc.hi0[3]+=a1[3][1]*b0_1;
    let b1_1=wide_b[k+1u][tid.x+16u];
    acc.lo1[0]+=a0[0][1]*b1_1;
    acc.lo1[1]+=a0[1][1]*b1_1;
    acc.lo1[2]+=a0[2][1]*b1_1;
    acc.lo1[3]+=a0[3][1]*b1_1;
    acc.hi1[0]+=a1[0][1]*b1_1;
    acc.hi1[1]+=a1[1][1]*b1_1;
    acc.hi1[2]+=a1[2][1]*b1_1;
    acc.hi1[3]+=a1[3][1]*b1_1;
    let b0_2=wide_b[k+2u][tid.x+0u];
    acc.lo0[0]+=a0[0][2]*b0_2;
    acc.lo0[1]+=a0[1][2]*b0_2;
    acc.lo0[2]+=a0[2][2]*b0_2;
    acc.lo0[3]+=a0[3][2]*b0_2;
    acc.hi0[0]+=a1[0][2]*b0_2;
    acc.hi0[1]+=a1[1][2]*b0_2;
    acc.hi0[2]+=a1[2][2]*b0_2;
    acc.hi0[3]+=a1[3][2]*b0_2;
    let b1_2=wide_b[k+2u][tid.x+16u];
    acc.lo1[0]+=a0[0][2]*b1_2;
    acc.lo1[1]+=a0[1][2]*b1_2;
    acc.lo1[2]+=a0[2][2]*b1_2;
    acc.lo1[3]+=a0[3][2]*b1_2;
    acc.hi1[0]+=a1[0][2]*b1_2;
    acc.hi1[1]+=a1[1][2]*b1_2;
    acc.hi1[2]+=a1[2][2]*b1_2;
    acc.hi1[3]+=a1[3][2]*b1_2;
    let b0_3=wide_b[k+3u][tid.x+0u];
    acc.lo0[0]+=a0[0][3]*b0_3;
    acc.lo0[1]+=a0[1][3]*b0_3;
    acc.lo0[2]+=a0[2][3]*b0_3;
    acc.lo0[3]+=a0[3][3]*b0_3;
    acc.hi0[0]+=a1[0][3]*b0_3;
    acc.hi0[1]+=a1[1][3]*b0_3;
    acc.hi0[2]+=a1[2][3]*b0_3;
    acc.hi0[3]+=a1[3][3]*b0_3;
    let b1_3=wide_b[k+3u][tid.x+16u];
    acc.lo1[0]+=a0[0][3]*b1_3;
    acc.lo1[1]+=a0[1][3]*b1_3;
    acc.lo1[2]+=a0[2][3]*b1_3;
    acc.lo1[3]+=a0[3][3]*b1_3;
    acc.hi1[0]+=a1[0][3]*b1_3;
    acc.hi1[1]+=a1[1][3]*b1_3;
    acc.hi1[2]+=a1[2][3]*b1_3;
    acc.hi1[3]+=a1[3][3]*b1_3;
    return acc;
}

struct Prefetch { a:vec4f, b:vec4f, c:vec4f }
fn wide_load(ai:u32, bi:u32, base:u32) -> Prefetch {
    let right=bi+base*(p.n/4u);
    return Prefetch(a[ai+base/4u],b[right],b[right+p.n]);
}

fn wide_stage(x:Prefetch,lane:u32,tile:u32) {
    wide_a[tile/4u+lane%2u][lane/2u]=x.a;
    wide_b[tile+lane/32u][lane%32u]=x.b;
    wide_b[tile+lane/32u+4u][lane%32u]=x.c;
}

fn wide_advance(acc:WideAcc,tid:vec3u,tile:u32) -> WideAcc {
    workgroupBarrier();
    return wide_step(wide_step(acc,tid,tile),tid,tile+4u);
}

@compute @workgroup_size(16, 8)
fn wide_product(@builtin(workgroup_id) gid: vec3u, @builtin(local_invocation_id) tid: vec3u,
          @builtin(local_invocation_index) lane: u32) {
    var group = gid.xy;
    if ((p.m | p.n) & 511u) == 0u && p.k>=256u {
        group=vec2u(gid.x/4u+(gid.y%4u)*(p.n/512u),gid.y/4u*4u+gid.x%4u);
    }
    var row=group.y*64u;
    let col=group.x*128u;
    var batch=0u;
    if p.batch_rows!=0u {
        batch=group.y/p.batch_rows;
        row=(group.y%p.batch_rows)*64u;
    }
    let left=stream_offset(batch,p.m*p.k/4u,true);
    let right=stream_offset(batch,p.n*p.k/4u,false);
    let ai=left+(row+lane/2u)*(p.k/4u)+lane%2u;
    let bi=right+(lane/32u)*(p.n/4u)+col/4u+lane%32u;
    var acc:WideAcc;
    var panel_data=wide_load(ai,bi,0u);
    // Start with K mod 32 so the main loop can use constant offsets into both panels.
    let first=p.k%32u;
    for (var k=0u;k<first;k+=8u) {
        let tile=(first-k)&8u;
        wide_stage(panel_data,lane,tile);
        panel_data=wide_load(ai,bi,k+8u);
        acc=wide_advance(acc,tid,tile);
    }
    for (var base=first;base<p.k;base+=32u) {
        wide_stage(panel_data,lane,0u);
        panel_data=wide_load(ai,bi,base+8u);
        acc=wide_advance(acc,tid,0u);
        wide_stage(panel_data,lane,8u);
        panel_data=wide_load(ai,bi,base+16u);
        acc=wide_advance(acc,tid,8u);
        wide_stage(panel_data,lane,0u);
        panel_data=wide_load(ai,bi,base+24u);
        acc=wide_advance(acc,tid,0u);
        wide_stage(panel_data,lane,8u);
        if base+32u<p.k {panel_data=wide_load(ai,bi,base+32u);}
        acc=wide_advance(acc,tid,8u);
    }
    let x=col/4u+tid.x;
    let y=row+tid.y*4u;
    store(batch,y,x,acc.lo0[0]);
    store(batch,y+1u,x,acc.lo0[1]);
    store(batch,y+2u,x,acc.lo0[2]);
    store(batch,y+3u,x,acc.lo0[3]);
    store(batch,y,x+16u,acc.lo1[0]);
    store(batch,y+1u,x+16u,acc.lo1[1]);
    store(batch,y+2u,x+16u,acc.lo1[2]);
    store(batch,y+3u,x+16u,acc.lo1[3]);
    store(batch,y+32u,x,acc.hi0[0]);
    store(batch,y+33u,x,acc.hi0[1]);
    store(batch,y+34u,x,acc.hi0[2]);
    store(batch,y+35u,x,acc.hi0[3]);
    store(batch,y+32u,x+16u,acc.hi1[0]);
    store(batch,y+33u,x+16u,acc.hi1[1]);
    store(batch,y+34u,x+16u,acc.hi1[2]);
    store(batch,y+35u,x+16u,acc.hi1[3]);
}
