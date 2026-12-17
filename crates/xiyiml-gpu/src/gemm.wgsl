override mode: u32;
struct Params {
    m: u32, n: u32, k: u32, has_bias: u32,
    relu: u32, lr: f32, pad: vec2u,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> aux: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;

var<workgroup> lhs: array<array<f32, 17>, 16>;
var<workgroup> rhs: array<array<f32, 17>, 16>;

fn store(row: u32, col: u32, dot: f32) {
    if row >= p.m || col >= p.n { return; }
    let index = row * p.n + col;
    var value = dot;
    switch mode {
        case 1u: {
            if p.has_bias != 0u { value += aux[col]; }
            if p.relu != 0u { value = max(0.0, value); }
        }
        case 2u: { value = select(0.0, value, aux[index] > 0.0); }
        case 3u: {
            if p.lr > 0.0 { value = dst[index] - p.lr * value; }
        }
        default: {}
    }
    dst[index] = value;
}

// Scalar loads also support row lengths that are not multiples of four.
var<workgroup> left_tile: array<array<vec4f, 17>, 16>;
var<workgroup> right_tile: array<array<vec4f, 17>, 16>;

struct Panel {
    rows: vec4u, cols: vec4u, left: vec2u, right: vec2u,
}
struct Chunk { left: vec4f, right: vec4f }

fn fetch(panel: Panel, base: u32) -> Chunk {
    let i = base+panel.left.x;
    let j = base+panel.right.x;
    var data: Chunk;
    if i < p.k {
        let ix = panel.rows+select(i, i*p.m, mode==3u);
        data.left = vec4f(a[ix.x], a[ix.y], a[ix.z], a[ix.w]);
    }
    if j < p.k {
        let ix = panel.cols+select(j*p.n, j, mode==1u);
        data.right = vec4f(b[ix.x], b[ix.y], b[ix.z], b[ix.w]);
    }
    return data;
}

fn stage(data: Chunk, panel: Panel, base: u32) {
    left_tile[base+panel.left.x][panel.left.y] = data.left;
    right_tile[base+panel.right.x][panel.right.y] = data.right;
}

alias Sums = array<vec4f, 8>;

fn add_tile(s: Sums, tid: vec3u, j: u32) -> Sums {
    var sums = s;
    let l = left_tile[j][tid.y];
    let h = left_tile[j][tid.y+8u];
    let b4 = right_tile[j][tid.x];
    sums[0] += l.x*b4;
    sums[1] += l.y*b4;
    sums[2] += l.z*b4;
    sums[3] += l.w*b4;
    sums[4] += h.x*b4;
    sums[5] += h.y*b4;
    sums[6] += h.z*b4;
    sums[7] += h.w*b4;
    return sums;
}

fn advance(s: Sums, tid: vec3u, base: u32) -> Sums {
    workgroupBarrier();
    var sums = add_tile(s, tid, base);
    sums = add_tile(sums, tid, base+1u);
    sums = add_tile(sums, tid, base+2u);
    sums = add_tile(sums, tid, base+3u);
    sums = add_tile(sums, tid, base+4u);
    sums = add_tile(sums, tid, base+5u);
    sums = add_tile(sums, tid, base+6u);
    return add_tile(sums, tid, base+7u);
}

fn store_row(row: u32, col: u32, x: vec4f) {
    store(row, col, x.x);
    store(row, col+16u, x.y);
    store(row, col+32u, x.z);
    store(row, col+48u, x.w);
}

@compute @workgroup_size(16, 8)
fn gemm(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) tid: vec3u,
        @builtin(local_invocation_index) lane: u32) {
    let row = group.y*64u;
    let col = group.x*64u+tid.x;
    let off = vec4u(0u, 16u, 32u, 48u);
    // The contiguous axis loads adjacent scalars. Extra rows and columns never reach store.
    let by_k = vec2u(lane%8u, lane/8u);
    let left = select(by_k, tid.yx, mode==3u);
    let right = select(tid.yx, by_k, mode==1u);
    let ar = min(row+left.y+off, vec4u(p.m-1u))*select(p.k, 1u, mode==3u);
    let bc = min(group.x*64u+right.y+off, vec4u(p.n-1u))*select(1u, p.k, mode==1u);
    let panel = Panel(ar, bc, left, right);
    var sums: Sums;

    var data = fetch(panel, 0u);
    // Alternate two eight-deep panels, prefetching the next while consuming the current one.
    let first = (p.k+7u)&8u;
    if first != 0u {
        stage(data, panel, 8u);
        if p.k > 8u { data = fetch(panel, 8u); }
        sums = advance(sums, tid, 8u);
    }
    for (var base = first; base < p.k; base += 16u) {
        stage(data, panel, 0u);
        data = fetch(panel, base+8u);
        sums = advance(sums, tid, 0u);
        stage(data, panel, 8u);
        if base+16u < p.k { data = fetch(panel, base+16u); }
        sums = advance(sums, tid, 8u);
    }

    let y = row+tid.y;
    store_row(y, col, sums[0]);
    store_row(y+16u, col, sums[1]);
    store_row(y+32u, col, sums[2]);
    store_row(y+48u, col, sums[3]);
    store_row(y+8u, col, sums[4]);
    store_row(y+24u, col, sums[5]);
    store_row(y+40u, col, sums[6]);
    store_row(y+56u, col, sums[7]);
}

@group(0) @binding(1) var<storage, read> features: array<vec4f>;
@group(0) @binding(2) var<storage, read> weights: array<vec4f>;

fn accumulate4(sum: f32, i: u32, j: u32) -> f32 {
    let x = features[i];
    let w = weights[j];
    return sum + x.x*w.x + x.y*w.y + x.z*w.z + x.w*w.w;
}

// The contiguous reduction axis permits vector loads even for odd output widths.
@compute @workgroup_size(4,8)
fn small_linear(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x >= p.n || gid.y >= p.m { return; }
    let width = p.k/4u;
    var i = gid.y*width;
    var j = gid.x*width;
    let end = i+width;
    var sum = 0.;
    while i+7u < end {
        sum = accumulate4(sum, i, j);
        sum = accumulate4(sum, i+1u, j+1u);
        sum = accumulate4(sum, i+2u, j+2u);
        sum = accumulate4(sum, i+3u, j+3u);
        sum = accumulate4(sum, i+4u, j+4u);
        sum = accumulate4(sum, i+5u, j+5u);
        sum = accumulate4(sum, i+6u, j+6u);
        sum = accumulate4(sum, i+7u, j+7u);
        i += 8u;
        j += 8u;
    }
    while i < end {
        sum = accumulate4(sum, i, j);
        i++;
        j++;
    }
    store(gid.y, gid.x, sum);
}

fn term(row: u32, col: u32, k: u32) -> f32 {
    let left = select(row*p.k+k, k*p.m+row, mode==3u);
    let right = select(k*p.n+col, col*p.k+k, mode==1u);
    return a[left]*b[right];
}

// One result per lane avoids mostly empty 64x64 tiles for narrow projections.
@compute @workgroup_size(16,16)
fn narrow(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) tid: vec3u) {
    let col = group.x * 16u + tid.x;
    let row = group.y * 16u + tid.y;
    var sum = 0.0;
    if mode != 1u && ((p.k <= 64u && p.m*p.n <= 16384u) || (mode == 3u && p.m*p.n <= 2048u)) {
        if row >= p.m || col >= p.n { return; }
        var k = 0u;
        for (; k+7u < p.k; k+=8u) {
            sum += term(row,col,k);
            sum += term(row,col,k+1u);
            sum += term(row,col,k+2u);
            sum += term(row,col,k+3u);
            sum += term(row,col,k+4u);
            sum += term(row,col,k+5u);
            sum += term(row,col,k+6u);
            sum += term(row,col,k+7u);
        }
        for (; k < p.k; k++) { sum += term(row,col,k); }
        store(row,col,sum);
        return;
    }
    for (var base = 0u; base < p.k; base += 16u) {
        var left = 0.0;
        if mode == 3u {
            let r = group.y * 16u + tid.x;
            if r < p.m && base + tid.y < p.k { left = a[(base+tid.y)*p.m + r]; }
            lhs[tid.y][tid.x] = left;
        } else {
            if row < p.m && base + tid.x < p.k { left = a[row*p.k + base+tid.x]; }
            lhs[tid.x][tid.y] = left;
        }
        var right = 0.0;
        if mode == 1u {
            let c = group.x * 16u + tid.y;
            if c < p.n && base + tid.x < p.k { right = b[c*p.k + base+tid.x]; }
            rhs[tid.x][tid.y] = right;
        } else {
            if col < p.n && base + tid.y < p.k { right = b[(base+tid.y)*p.n + col]; }
            rhs[tid.y][tid.x] = right;
        }
        workgroupBarrier();
        for (var j = 0u; j < 16u; j++) { sum += lhs[j][tid.y] * rhs[j][tid.x]; }
        workgroupBarrier();
    }
    store(row, col, sum);
}
