struct Params {
    tokens: u32, depth: u32, width: u32, capacity: u32,
    prefix: u32, group_size: u32, splits: u32, scale: f32,
    planes: u32,
}
@group(0) @binding(0) var<uniform> p: Params;

@group(0) @binding(1) var<storage, read> new_keys: array<f32>;
@group(0) @binding(2) var<storage, read> new_values: array<f32>;
@group(0) @binding(3) var<storage, read_write> key_cache: array<f32>;
@group(0) @binding(4) var<storage, read_write> value_cache: array<f32>;

// Scatter just the new rows. The stride between KV heads stays constant.
@compute @workgroup_size(128)
fn append_kv(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let i = (id.x + 65535u * id.y) * 128u + lane;
    let stride = max(p.depth, p.width);
    let row = i / stride;
    if row >= p.planes * p.tokens { return; }
    let dst = row / p.tokens * p.capacity + p.prefix + row % p.tokens;
    let d = i % stride;
    if d < p.depth { key_cache[dst*p.depth+d] = new_keys[row*p.depth+d]; }
    if d < p.width { value_cache[dst*p.width+d] = new_values[row*p.width+d]; }
}

@group(0) @binding(1) var<storage, read> queries: array<f32>;
@group(0) @binding(2) var<storage, read> keys: array<f32>;
@group(0) @binding(3) var<storage, read> values: array<f32>;
@group(0) @binding(4) var<storage, read_write> partials: array<f32>;
var<workgroup> dots: array<f32, 128>;
var<workgroup> scores: array<f32, 16>;
var<workgroup> weights: array<f32, 16>;

// One 128-lane workgroup per query and contiguous partition of the visible
// prefix. Eight lanes contract a key, then each lane owns a value dimension.
@compute @workgroup_size(128)
fn decode_kv(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let row = id.x;
    let head = row / p.tokens / p.group_size;
    let visible = p.prefix + row % p.tokens + 1u;
    let extent = visible / p.splits;
    let extra = visible % p.splits;
    let start = id.y * extent + min(id.y, extra);
    let end = start + extent + u32(id.y < extra);
    let first = head * p.capacity;
    var peak = -3.402823466e+38f;
    var total = 0.;
    var acc = 0.;
    for (var base = start; base < end; base += 16u) {
        let count = min(16u, end - base);
        let token = base + lane / 8u;
        var term = 0.;
        if token < end {
            for (var d = lane % 8u; d < p.depth; d += 8u) {
                term += queries[row*p.depth+d] * keys[(first+token)*p.depth+d];
            }
        }
        dots[lane] = term;
        workgroupBarrier();
        if lane < count {
            var score = 0.;
            for (var d = 0u; d < 8u; d++) { score += dots[lane*8u+d]; }
            scores[lane] = score * p.scale;
        }
        workgroupBarrier();
        var next = peak;
        for (var j = 0u; j < count; j++) { next = max(next, scores[j]); }
        let correction = exp(peak - next);
        peak = next;
        if lane < count { weights[lane] = exp(scores[lane] - peak); }
        workgroupBarrier();
        total *= correction;
        acc *= correction;
        for (var j = 0u; j < count; j++) {
            let weight = weights[j];
            total += weight;
            if lane < p.width {
                acc += weight * values[(first+base+j)*p.width+lane];
            }
        }
        workgroupBarrier();
    }
    if p.splits == 1u {
        if lane < p.width { partials[row*p.width+lane] = acc / total; }
    } else {
        let dst = (row*p.splits+id.y) * (p.width+2u);
        if lane < p.width { partials[dst+lane] = acc; }
        if lane == 0u {
            partials[dst+p.width] = peak;
            partials[dst+p.width+1u] = total;
        }
    }
}

@group(0) @binding(1) var<storage, read> pieces: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

// Merge partial numerators and denominators at the same logit scale.
@compute @workgroup_size(128)
fn merge_kv(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    if lane >= p.width { return; }
    var peak = -3.402823466e+38f;
    var total = 0.;
    var acc = 0.;
    for (var i = 0u; i < p.splits; i++) {
        let base = (id.x*p.splits+i) * (p.width+2u);
        let m = pieces[base+p.width];
        let next = max(peak, m);
        let a = exp(peak-next);
        let b = exp(m-next);
        total = a*total + b*pieces[base+p.width+1u];
        acc = a*acc + b*pieces[base+lane];
        peak = next;
    }
    output[id.x*p.width+lane] = acc / total;
}
