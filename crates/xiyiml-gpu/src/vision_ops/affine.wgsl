struct Params {
    w: u32, h: u32, z: u32, dim: u32,
    plane: u32, batch: u32, corners: u32, unused: u32,
}
@group(0) @binding(0) var<uniform> cfg: Params;
@group(0) @binding(1) var<storage, read> src: array<SpatialReal>;
@group(0) @binding(2) var<storage, read_write> dst: array<SpatialReal>;

fn coord(i: u32, n: u32) -> SpatialReal {
    if (n == 1u) { return 0.0; }
    return (2.0 * SpatialReal(i) - SpatialReal(n-1u)) / SpatialReal(n-cfg.corners);
}

fn homogeneous(i: u32) -> vec4<SpatialReal> {
    let x = coord(i % cfg.w, cfg.w);
    let y = coord(i / cfg.w % cfg.h, cfg.h);
    let z = select(1.0, coord(i / (cfg.w * cfg.h), cfg.z), cfg.dim == 3u);
    return vec4<SpatialReal>(x, y, z, 1.0);
}

@compute @workgroup_size(128)
fn affine_grid(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 65535u * 128u;
    if (i >= cfg.batch * cfg.plane) { return; }
    let v = homogeneous(i % cfg.plane);
    for (var k = 0u; k < cfg.dim; k++) {
        let a = (i / cfg.plane * cfg.dim + k) * (cfg.dim + 1u);
        var result = dot(v.xyz, vec3<SpatialReal>(src[a],src[a+1u],src[a+2u]));
        if (cfg.dim == 3u) { result += src[a+3u]; }
        dst[i * cfg.dim + k] = result;
    }
}

var<workgroup> partial: array<SpatialReal, 128>;
@compute @workgroup_size(128)
fn affine_vjp(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = group.x + group.y * 65535u;
    if (i >= cfg.batch * cfg.dim * (cfg.dim + 1u)) { return; }
    let row = i / (cfg.dim + 1u);
    let col = i % (cfg.dim + 1u);
    let offset = row / cfg.dim * cfg.plane * cfg.dim + row % cfg.dim;
    var sum: SpatialReal = 0.0;
    for (var j = lane; j < cfg.plane; j += 128u) {
        sum += src[offset + j * cfg.dim] * homogeneous(j)[col];
    }
    partial[lane] = sum;
    for (var half_size = 64u; half_size > 0u; half_size >>= 1u) {
        workgroupBarrier();
        if (lane < half_size) { partial[lane] += partial[lane + half_size]; }
    }
    if (lane == 0u) { dst[i] = partial[0]; }
}
