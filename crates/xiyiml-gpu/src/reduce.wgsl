@group(0) @binding(0) var<uniform> rows: u32;
@group(0) @binding(1) var<storage, read> losses: array<f32>;
@group(0) @binding(2) var<storage, read_write> mean: array<f32>;
var<workgroup> sums: array<f32, 256>;

@compute @workgroup_size(256)
fn reduce(@builtin(local_invocation_index) lane: u32) {
    var sum = 0.0;
    for (var row = lane; row < rows; row += 256u) { sum += losses[row]; }
    sums[lane] = sum;
    for (var offset = 128u; offset > 0u; offset >>= 1u) {
        workgroupBarrier();
        if lane < offset { sums[lane] += sums[lane + offset]; }
    }
    if lane == 0u { mean[0] = sums[0] / f32(rows); }
}
