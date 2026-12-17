struct Params { rows: u32, cols: u32, classes: u32, pad: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> prediction: array<f32>;
@group(0) @binding(2) var<storage, read> targets: array<u32>;
@group(0) @binding(3) var<storage, read_write> gradient: array<f32>;
@group(0) @binding(4) var<storage, read_write> losses: array<f32>;

@compute @workgroup_size(128)
fn objective(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if row >= p.rows { return; }
    let start = row * p.cols;
    let end = start + p.cols;
    var sum = 0.0;
    if p.classes != 0u {
        let label = start + targets[row];
        var peak = prediction[start];
        for (var i = start + 1u; i < end; i++) { peak = max(peak, prediction[i]); }
        for (var i = start; i < end; i++) { sum += exp(prediction[i] - peak); }
        for (var i = start; i < end; i++) {
            let prob = exp(prediction[i] - peak) / sum;
            gradient[i] = (prob - select(0.0, 1.0, i == label)) / f32(p.rows);
        }
        losses[row] = (peak - prediction[label]) + log(sum);
    } else {
        for (var i = start; i < end; i++) {
            let diff = prediction[i] - bitcast<f32>(targets[i]);
            sum += diff * diff;
            gradient[i] = 2.0 * diff / f32(p.rows * p.cols);
        }
        losses[row] = sum / f32(p.cols);
    }
}
