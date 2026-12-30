// The final word is the class stride for CE, or the number of MSE blocks.
struct Params { rows: u32, cols: u32, classes: u32, span: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> prediction: array<f32>;
@group(0) @binding(2) var<storage, read> targets: array<u32>;
@group(0) @binding(3) var<storage, read_write> gradient: array<f32>;
@group(0) @binding(4) var<storage, read_write> losses: array<f32>;

@compute @workgroup_size(128)
fn objective(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x + gid.y*65535u*128u;
    if row >= p.rows { return; }
    var sum = 0.0;
    if p.classes != 0u {
        let start = (row/p.span)*p.span*p.cols + row%p.span;
        let label = start + targets[row]*p.span;
        var peak = prediction[start];
        for (var c = 1u; c < p.cols; c++) { peak = max(peak, prediction[start+c*p.span]); }
        for (var c = 0u; c < p.cols; c++) { sum += exp(prediction[start+c*p.span] - peak); }
        for (var c = 0u; c < p.cols; c++) {
            let i = start+c*p.span;
            let prob = exp(prediction[i] - peak) / sum;
            gradient[i] = (prob - select(0.0, 1.0, i == label)) / f32(p.rows);
        }
        losses[row] = (peak - prediction[label]) + log(sum);
    } else {
        let start = row * p.cols;
        let end = start + p.cols;
        for (var i = start; i < end; i++) {
            let diff = prediction[i] - bitcast<f32>(targets[i]);
            sum += diff * diff;
            gradient[i] = (2.0 / f32(p.rows * p.cols)) * diff;
        }
        losses[row] = sum / f32(p.cols);
    }
}

var<workgroup> partial: array<f32, 128>;

// A block covers 256 consecutive elements, independent of row boundaries.
// Emit the backward seed while the prediction and target are in registers.
@compute @workgroup_size(128)
fn mse(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let block = id.x + 65535u * id.y;
    if block >= p.span { return; }
    let n = p.rows * p.cols;
    let base = block * 256u + lane;
    var sum = 0.;
    for (var j = 0u; j < 2u; j++) {
        let i = base + j*128u;
        if i < n {
            let diff = prediction[i] - bitcast<f32>(targets[i]);
            sum += diff * diff;
            gradient[i] = (2. / f32(n)) * diff;
        }
    }
    partial[lane] = sum;
    for (var step = 64u; step > 0u; step >>= 1u) {
        workgroupBarrier();
        if lane < step { partial[lane] += partial[lane + step]; }
    }
    if lane == 0u {
        // reduce() averages the blocks. Weight a short tail by its actual size.
        losses[block] = partial[0] * (f32(p.span) / f32(n));
    }
}
