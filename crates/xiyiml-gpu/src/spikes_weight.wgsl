struct Params { width: u32, lr: f32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> grads: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;
var<workgroup> sums: array<f32, 256>;

@compute @workgroup_size(256)
fn spike_weight(@builtin(local_invocation_index) lane: u32) {
    if p.width == 0u {
        if lane == 0u { result[0] -= p.lr * grads[0]; }
        return;
    }
    // The upper half of the initial-state scratch holds one dw per channel.
    var sum = 0.0;
    for (var i = lane; i < p.width; i += 256u) { sum += grads[p.width + i]; }
    sums[lane] = sum;
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        workgroupBarrier();
        if lane < stride { sums[lane] += sums[lane + stride]; }
    }
    if lane == 0u {
        if p.lr > 0. {result[0] -= p.lr * sums[0];}
        else {result[0] = sums[0];}
    }
}
