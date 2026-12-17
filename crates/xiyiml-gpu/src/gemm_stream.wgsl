// Each lane stages two vectors of each operand.
// A is stored by groups of four K values, preserving coalesced reads.
var<workgroup> stream_a: array<array<vec4f, 66>, 8>;

fn stream_rows(t: u32, y: u32) -> mat4x4f {
    let a = mat4x4f(stream_a[t][y], stream_a[t][y+1u], stream_a[t][y+2u], stream_a[t][y+3u]);
    if mode == 3u { return a; }
    return transpose(a);
}

struct Acc { low: mat4x4f, high: mat4x4f }

fn stream_columns(t: u32, x: u32) -> mat4x4f {
    let panel = mat4x4f(rhs[t][x], rhs[t+1u][x], rhs[t+2u][x], rhs[t+3u][x]);
    if mode == 1u { return transpose(panel); }
    return panel;
}

fn stream_accum(s: Acc, tid: vec3u, j: u32) -> Acc {
    var sums = s;
    let lo = stream_rows(j/4u, tid.y*4u);
    let hi = stream_rows(j/4u, tid.y*4u+32u);
    let bv = stream_columns(j, tid.x);
    let b0 = bv[0];
    sums.low[0] += lo[0].x*b0;
    sums.low[1] += lo[0].y*b0;
    sums.low[2] += lo[0].z*b0;
    sums.low[3] += lo[0].w*b0;
    sums.high[0] += hi[0].x*b0;
    sums.high[1] += hi[0].y*b0;
    sums.high[2] += hi[0].z*b0;
    sums.high[3] += hi[0].w*b0;
    let b1 = bv[1];
    sums.low[0] += lo[1].x*b1;
    sums.low[1] += lo[1].y*b1;
    sums.low[2] += lo[1].z*b1;
    sums.low[3] += lo[1].w*b1;
    sums.high[0] += hi[1].x*b1;
    sums.high[1] += hi[1].y*b1;
    sums.high[2] += hi[1].z*b1;
    sums.high[3] += hi[1].w*b1;
    let b2 = bv[2];
    sums.low[0] += lo[2].x*b2;
    sums.low[1] += lo[2].y*b2;
    sums.low[2] += lo[2].z*b2;
    sums.low[3] += lo[2].w*b2;
    sums.high[0] += hi[2].x*b2;
    sums.high[1] += hi[2].y*b2;
    sums.high[2] += hi[2].z*b2;
    sums.high[3] += hi[2].w*b2;
    let b3 = bv[3];
    sums.low[0] += lo[3].x*b3;
    sums.low[1] += lo[3].y*b3;
    sums.low[2] += lo[3].z*b3;
    sums.low[3] += lo[3].w*b3;
    sums.high[0] += hi[3].x*b3;
    sums.high[1] += hi[3].y*b3;
    sums.high[2] += hi[3].z*b3;
    sums.high[3] += hi[3].w*b3;
    return sums;
}

fn stream_offset(batch: u32, size: u32, left: bool) -> u32 {
    if p.broadcast >= 4u {
        let width = p.broadcast >> 1u;
        let inner = left == ((p.broadcast & 1u) != 0u);
        return select(batch / width, batch % width, inner) * size;
    }
    return select(0u, batch * size, (p.broadcast & select(2u,1u,left)) == 0u);
}

fn stream_left(i: u32, k: u32) -> vec4f {
    if edges && k >= p.k { return vec4f(); }
    return a[i];
}

fn stream_right(i: u32, k: u32) -> vec4f {
    if edges && k >= p.k { return vec4f(); }
    return b[i];
}

struct StreamOffsets {
    at:u32, bt:u32, step:u32, stride:u32, k0:u32, k1:u32,
}

fn stream_load(d:StreamOffsets, y:u32, base:u32) -> mat4x4f {
    let left = d.at + base/16u*d.step;
    if mode == 1u {
        let right = d.bt + base/4u;
        return mat4x4f(a[left],a[left+d.stride],b[right],b[right+8u*p.k]);
    }
    let right = d.bt + base*(p.n/4u);
    return mat4x4f(stream_left(left,base+d.k0),stream_left(left+d.stride,base+d.k1),
                   stream_right(right,base+y),stream_right(right+2u*p.n,base+8u+y));
}

fn stream_stage(v:mat4x4f, tid:vec3u, lane:u32, tile:u32) {
    let t = tile/4u + select(lane%4u, tid.y/4u, mode==3u);
    let iy = select(lane/4u, tid.x*4u+tid.y%4u, mode==3u);
    stream_a[t][iy] = v[0];
    stream_a[t+select(0u,2u,mode==3u)][iy+select(32u,0u,mode==3u)] = v[1];
    if mode == 1u {
        let k = t*4u+iy%4u;
        rhs[k][iy/4u] = v[2];
        rhs[k][iy/4u+8u] = v[3];
    } else {
        rhs[tile+tid.y][tid.x] = v[2];
        rhs[tile+tid.y+8u][tid.x] = v[3];
    }
}

fn stream_advance(acc:Acc, tid:vec3u, tile:u32) -> Acc {
    workgroupBarrier();
    var sums = stream_accum(acc,tid,tile);
    sums = stream_accum(sums,tid,tile+4u);
    sums = stream_accum(sums,tid,tile+8u);
    return stream_accum(sums,tid,tile+12u);
}

@compute @workgroup_size(16, 8)
fn stream(@builtin(workgroup_id) gid: vec3u, @builtin(local_invocation_id) tid: vec3u,
          @builtin(local_invocation_index) lane: u32) {
    var group = gid.xy;
    if !edges && ((p.m | p.n) & 255u) == 0u && p.k >= 256u {
        group = vec2u(gid.x/4u + (gid.y%4u)*(p.n/256u), gid.y/4u*4u + gid.x%4u);
    }
    var row = group.y*64u;
    let col = group.x*64u;
    var batch = 0u;
    if p.batch_rows != 0u {
        batch = group.y/p.batch_rows;
        row = (group.y%p.batch_rows)*64u;
    }
    let left = stream_offset(batch, p.k*p.m/4u, true);
    let right = stream_offset(batch, p.k*p.n/4u, false);
    // Only K tails contribute to valid outputs. Clamp discarded rows and columns once.
    var ar = row+lane/4u;
    var ar2 = ar+32u;
    var ax = row/4u+tid.x;
    var bx = col/4u+tid.x;
    if edges {
        ar = min(ar,p.m-1u);
        ar2 = min(ar2,p.m-1u);
        ax = min(ax,p.m/4u-1u);
        bx = min(bx,p.n/4u-1u);
    }
    let at = left + select(ar*(p.k/4u)+lane%4u, tid.y*(p.m/4u)+ax, mode==3u);
    let bt = right + select(tid.y*(p.n/4u)+bx,(col+lane/4u)*(p.k/4u)+lane%4u,mode==1u);
    let gap = select(8u*p.k,(ar2-ar)*(p.k/4u),edges);
    let stride = select(gap,2u*p.m,mode==3u);
    let step = select(4u, 4u*p.m, mode==3u);
    let ai = select((lane%4u)*4u,tid.y,mode==3u);
    let offs = StreamOffsets(at,bt,step,stride,ai,ai+select(0u,8u,mode==3u));
    var data = stream_load(offs,tid.y,0u);
    var sums: Acc;
    // Start with the odd panel. Constant offsets alternate the two shared buffers.
    let first = (p.k+15u)&16u;
    if first!=0u {
        stream_stage(data,tid,lane,16u);
        if p.k>16u { data=stream_load(offs,tid.y,16u); }
        sums=stream_advance(sums,tid,16u);
    }
    for (var base=first; base<p.k; base+=32u) {
        stream_stage(data,tid,lane,0u);
        data=stream_load(offs,tid.y,base+16u);
        sums=stream_advance(sums,tid,0u);
        stream_stage(data,tid,lane,16u);
        if base+32u<p.k { data=stream_load(offs,tid.y,base+32u); }
        sums=stream_advance(sums,tid,16u);
    }
    let y = row+tid.y*4u;
    let x = col/4u+tid.x;
    store(batch, y+0u, x, sums.low[0]);
    store(batch, y+1u, x, sums.low[1]);
    store(batch, y+2u, x, sums.low[2]);
    store(batch, y+3u, x, sums.low[3]);
    store(batch, y+32u, x, sums.high[0]);
    store(batch, y+33u, x, sums.high[1]);
    store(batch, y+34u, x, sums.high[2]);
    store(batch, y+35u, x, sums.high[3]);
}
