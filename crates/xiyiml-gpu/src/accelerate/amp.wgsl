// One 64 x 64 output tile per workgroup. Import F32 master weights and
// activations in the requested precision, keep all reductions and stores in F32.
struct Product {
    m: u32, n: u32, k: u32, has_bias: u32,
    relu: u32, mode: u32, rounding: u32,
}
@group(0) @binding(0) var<uniform> p: Product;
@group(0) @binding(1) var<storage, read> left: array<f32>;
@group(0) @binding(2) var<storage, read> right: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;
var<workgroup> a_tile: array<array<Tile,17>,16>;
var<workgroup> b_tile: array<array<Tile,17>,16>;

@compute @workgroup_size(16,16)
fn half_gemm(@builtin(local_invocation_id) tid: vec3u, @builtin(workgroup_id) gid: vec3u) {
    let row = gid.y * 64u + tid.y * 4u;
    let col = gid.x * 64u + tid.x * 4u;
    var sums: array<vec4f,4>;
    for (var base = 0u; base < p.k; base += 16u) {
        let x = base + tid.x;
        let y = base + tid.y;
        var a = Tile(0.);
        var b = Tile(0.);
        for (var j = 0u; j < 4u; j++) {
            let r = row + j;
            let c = col + j;
            if r < p.m && x < p.k {
                a[j] = operand(left[select(r * p.k + x, x * p.m + r, p.mode == 3u)]);
            }
            if c < p.n && y < p.k {
                b[j] = operand(right[select(y * p.n + c, c * p.k + y, p.mode == 1u)]);
            }
        }
        a_tile[tid.x][tid.y] = a;
        b_tile[tid.y][tid.x] = b;
        workgroupBarrier();
        for (var k = 0u; k < 16u; k++) {
            let av = a_tile[k][tid.y];
            let bv = b_tile[k][tid.x];
            for (var i = 0u; i < 4u; i++) {
                if p.rounding == 0u {
                    sums[i] += vec4f(av[i] * bv);
                } else {
                    sums[i] += f32(av[i]) * vec4f(bv);
                }
            }
        }
        workgroupBarrier();
    }
    for (var i = 0u; i < 4u && row + i < p.m; i++) {
        for (var j = 0u; j < 4u && col + j < p.n; j++) {
            var value = sums[i][j];
            if p.has_bias != 0u { value += rounded(bias[col + j], p.rounding); }
            if p.relu != 0u { value = max(value, 0.); }
            output[(row + i) * p.n + col + j] = rounded(value, p.rounding);
        }
    }
}
