override mode: u32;
override edges: bool = false;
struct Params {
    m: u32, n: u32, k: u32, has_bias: u32,
    relu: u32, lr: f32, batch_rows: u32, broadcast: u32,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> a: array<vec4f>;
@group(0) @binding(2) var<storage, read> b: array<vec4f>;
@group(0) @binding(3) var<storage, read> aux: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> dst: array<vec4f>;

var<workgroup> lhs: array<array<vec4f, 17>, depth>;
var<workgroup> rhs: array<array<vec4f, 17>, depth>;

fn store(batch: u32, row: u32, col: u32, dot: vec4f) {
    if edges && (row >= p.m || col >= p.n/4u) { return; }
    let index = (batch*p.m+row) * (p.n/4u) + col;
    var value = dot;
    switch mode {
        case 1u: {
            if p.has_bias != 0u { value += aux[col]; }
            if p.relu != 0u { value = max(vec4f(0.), value); }
        }
        case 2u: { value = select(vec4f(0.), value, aux[index] > vec4f(0.)); }
        case 3u: {
            if p.lr > 0.0 { value = dst[index] - p.lr * value; }
        }
        default: {}
    }
    dst[index] = value;
}

// Each half of the workgroup loads one operand in contiguous four-float chunks.
fn panel(offset: u32, start: u32, inner: u32, left: bool) -> mat4x4f {
    if edges && (inner >= p.k || start >= select(p.n,p.m,left)) { return mat4x4f(); }
    if left {
        if mode == 3u {
            let at = offset + (inner*p.m + start)/4u;
            if edges && inner+3u >= p.k {
                var tile: mat4x4f;
                for (var h=0u; h<4u && inner+h<p.k; h++) { tile[h] = a[at+h*(p.m/4u)]; }
                return tile;
            }
            return mat4x4f(a[at],a[at+p.m/4u],a[at+p.m/2u],a[at+3u*p.m/4u]);
        }
        let at = offset + (start*p.k + inner)/4u;
        if edges && start+3u >= p.m {
            var tile: mat4x4f;
            for (var h=0u; h<4u && start+h<p.m; h++) { tile[h] = a[at+h*(p.k/4u)]; }
            return transpose(tile);
        }
        return transpose(mat4x4f(a[at],a[at+p.k/4u],a[at+p.k/2u],a[at+3u*p.k/4u]));
    }
    if mode == 1u {
        let at = offset + (start*p.k + inner)/4u;
        return transpose(mat4x4f(b[at],b[at+p.k/4u],b[at+p.k/2u],b[at+3u*p.k/4u]));
    }
    let at = offset + (inner*p.n + start)/4u;
    if edges && mode == 3u && inner+3u >= p.k {
        var tile: mat4x4f;
        for (var h=0u; h<4u && inner+h<p.k; h++) { tile[h] = b[at+h*(p.n/4u)]; }
        return tile;
    }
    return mat4x4f(b[at],b[at+p.n/4u],b[at+p.n/2u],b[at+3u*p.n/4u]);
}

fn accumulate(s: array<vec4f, 8>, tid: vec3u, j: u32) -> array<vec4f, 8> {
    var sums = s;
    let v = rhs[j][tid.x];
    let lo = lhs[j][tid.y];
    let hi = lhs[j][tid.y+8u];
    sums[0] += lo.x*v;
    sums[1] += lo.y*v;
    sums[2] += lo.z*v;
    sums[3] += lo.w*v;
    sums[4] += hi.x*v;
    sums[5] += hi.y*v;
    sums[6] += hi.z*v;
    sums[7] += hi.w*v;
    return sums;
}

@compute @workgroup_size(16, 8)
fn gemm(@builtin(workgroup_id) gid: vec3u, @builtin(local_invocation_id) tid: vec3u,
        @builtin(local_invocation_index) lane: u32) {
    var group = gid.xy;
    // Schedule four tile rows together to reuse the same RHS panels in cache.
    if !edges && p.batch_rows == 0u && mode != 1u && (mode == 0u || p.m >= 512u)
        && ((p.m | p.n) & 255u) == 0u && p.k >= 256u {
        group = vec2u(gid.x/4u + (gid.y%4u)*(p.n/256u), gid.y/4u*4u + gid.x%4u);
    }
    var row = group.y * 64u;
    let col = group.x * 64u;
    let left = lane < 64u;
    var batch = 0u;
    var offset = 0u;
    if p.batch_rows != 0u {
        batch = group.y / p.batch_rows;
        row = (group.y % p.batch_rows) * 64u;
        if p.broadcast >= 4u {
            let width = p.broadcast >> 1u;
            let inner = left == ((p.broadcast & 1u) != 0u);
            let slice = select(batch / width, batch % width, inner);
            offset = slice * (p.k*select(p.n,p.m,left)/4u);
        } else if (p.broadcast & select(2u,1u,left)) == 0u {
            offset = batch * (p.k*select(p.n,p.m,left)/4u);
        }
    }
    let transposed = select(mode == 1u, mode != 3u, left);
    let r = select(lane%16u, lane%64u/4u, transposed);
    let t = select(lane%64u/16u, lane%4u, transposed);
    let start = select(col,row,left) + r*4u;
    var sums: array<vec4f, 8>;
    var data = panel(offset, start, t*4u, left);
    for (var base=0u; base<p.k; base+=16u) {
        // Alternate shared panels on wide devices. The next load cannot race the current tile.
        let tile = base & (depth - 1u);
        if left {
            for (var i=0u; i<4u; i++) { lhs[tile+t*4u+i][r] = data[i]; }
        } else {
            for (var i=0u; i<4u; i++) { rhs[tile+t*4u+i][r] = data[i]; }
        }
        // Prefetch into registers before consuming the current shared tile.
        if base+16u < p.k { data = panel(offset, start, base+16u+t*4u, left); }
        workgroupBarrier();
        // Fixed indices let the compiler unroll the ordered reduction without spilling.
        sums = accumulate(sums,tid,tile+0u);
        sums = accumulate(sums,tid,tile+1u);
        sums = accumulate(sums,tid,tile+2u);
        sums = accumulate(sums,tid,tile+3u);
        sums = accumulate(sums,tid,tile+4u);
        sums = accumulate(sums,tid,tile+5u);
        sums = accumulate(sums,tid,tile+6u);
        sums = accumulate(sums,tid,tile+7u);
        sums = accumulate(sums,tid,tile+8u);
        sums = accumulate(sums,tid,tile+9u);
        sums = accumulate(sums,tid,tile+10u);
        sums = accumulate(sums,tid,tile+11u);
        sums = accumulate(sums,tid,tile+12u);
        sums = accumulate(sums,tid,tile+13u);
        sums = accumulate(sums,tid,tile+14u);
        sums = accumulate(sums,tid,tile+15u);
        if depth == 16u { workgroupBarrier(); }
    }
    let y = row + tid.y*4u;
    let x = col/4u + tid.x;
    store(batch, y+0u, x, sums[0]);
    store(batch, y+1u, x, sums[1]);
    store(batch, y+2u, x, sums[2]);
    store(batch, y+3u, x, sums[3]);
    store(batch, y+32u, x, sums[4]);
    store(batch, y+33u, x, sums[5]);
    store(batch, y+34u, x, sums[6]);
    store(batch, y+35u, x, sums[7]);
}
