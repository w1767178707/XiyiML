// Packed attention. Row ranges contain no padding and use absolute token IDs.
// For cache inference a compact page lookup follows the query ranges.
struct Config {
    queries: u32, qheads: u32, keys: u32, kheads: u32,
    dim: u32, width: u32, pad: u32, paged: u32,
    rows: u32, blocks: u32, kv: u32, with_dlse: u32,
    scale: Real,
}
@group(0) @binding(0) var<uniform> cfg: Config;
@group(0) @binding(1) var<storage, read> q: array<Real>;
@group(0) @binding(2) var<storage, read> k: array<Real>;
@group(0) @binding(3) var<storage, read> v: array<Real>;
@group(0) @binding(4) var<storage, read> spans: array<u32>;
@group(0) @binding(5) var<storage, read_write> out: array<Real>;
@group(0) @binding(6) var<storage, read_write> lse: array<Real>;

var<workgroup> window: vec2<u32>;
var<workgroup> scores: array<Real,64>;
var<workgroup> gradients: array<Real,64>;
var<workgroup> positions: array<u32,64>;
var<workgroup> temp: array<Real,64>;

fn score(qrow: u32, krow: u32) -> Real {
    var dot: Real = 0.;
    for (var d = 0u; d < cfg.dim; d++) {
        dot += q[qrow * cfg.dim + d] * k[krow * cfg.dim + d];
    }
    return dot * cfg.scale;
}
fn log_index(row: u32) -> u32 {
    return row % cfg.qheads * cfg.queries + row / cfg.qheads;
}
fn reduce(lane: u32, x: Real, maximum: bool) -> Real {
    temp[lane] = x;
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        workgroupBarrier();
        if (lane < stride) {
            let a = temp[lane];
            let b = temp[lane + stride];
            temp[lane] = select(a + b, max(a,b), maximum);
        }
    }
    return workgroupUniformLoad(&temp[0]);
}

@compute @workgroup_size(64)
fn packed_forward(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane:u32) {
    let id = group.y * 65535u + group.x;
    let row = id / cfg.blocks;
    if (row >= cfg.rows) { return; }
    let col = (id % cfg.blocks) * 64u + lane;
    let t = row / cfg.qheads;
    let head = (row % cfg.qheads) / (cfg.qheads / cfg.kheads);
    if (lane == 0u) { window = vec2u(spans[2u*t], spans[2u*t+1u]); }
    let limits = workgroupUniformLoad(&window);
    let neg_inf = Real(bitcast<f32>(0xff800000u));
    var peak = neg_inf;
    var denom: Real = 0.;
    var accum: Real = 0.;
    for (var base = limits.x; base < limits.y; base += 64u) {
        var s = neg_inf;
        if (base + lane < limits.y) {
            var token = base + lane;
            if (cfg.paged != 0u) { token = spans[cfg.queries*2u + token]; }
            let pos = token * cfg.kheads + head;
            positions[lane] = pos;
            s = score(row,pos);
        }
        let next = max(peak, reduce(lane,s,true));
        let factor = real_exp(peak-next);
        let weight = real_exp(s-next);
        scores[lane] = weight;
        denom = denom * factor + reduce(lane, weight, false);
        peak = next;
        accum *= factor;
        if (col < cfg.width) {
            for (var i=0u; i<min(64u,limits.y-base); i++) {
                accum += scores[i] * v[positions[i]*cfg.width + col];
            }
        }
        workgroupBarrier();
    }
    if (col < cfg.width) {
        out[row * cfg.width + col] = select(0., accum / denom, denom > 0.);
    }
    if (col == 0u) {
        lse[log_index(row)] = select(neg_inf, peak + packed_log(denom), denom > 0.);
    }
}

@group(0) @binding(1) var<storage, read> y: array<Real>;
@group(0) @binding(2) var<storage, read> seed: array<Real>;
@group(0) @binding(3) var<storage, read> logs: array<Real>;
@group(0) @binding(4) var<storage, read> dlse: array<Real>;
@group(0) @binding(5) var<storage, read_write> stat_out: array<R2>;

@compute @workgroup_size(128)
fn packed_stats(@builtin(global_invocation_id) id: vec3u) {
    let row = id.x + id.y * 65535u * 128u;
    if (row >= cfg.rows) { return; }
    let idx = log_index(row);
    var corr: Real = 0.;
    if (cfg.with_dlse != 0u) { corr = dlse[idx]; }
    for (var i = 0u; i < cfg.width; i++) {
        let j = row * cfg.width + i;
        corr -= seed[j] * y[j];
    }
    stat_out[row] = R2(logs[idx],corr);
}

@group(0) @binding(5) var<storage, read> stats: array<R2>;
@group(0) @binding(6) var<storage, read> dy: array<Real>;
@group(0) @binding(7) var<storage, read_write> dqk: array<Real>;
@group(0) @binding(8) var<storage, read_write> dv: array<Real>;

// dQ gathers keys; dK and dV gather queries over the inverse window, including
// all query heads sharing that KV head. No gradient atomics or dense score matrix.
@compute @workgroup_size(64)
fn packed_backward(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane:u32) {
    let id = group.y * 65535u + group.x;
    let row = id / cfg.blocks;
    if (row >= cfg.rows) { return; }
    let col = (id % cfg.blocks) * 64u + lane;
    let kv = cfg.kv != 0u;
    let groups = cfg.qheads / cfg.kheads;
    let head = select((row % cfg.qheads) / groups, row % cfg.kheads, kv);
    let t = select(row / cfg.qheads, cfg.queries + row / cfg.kheads, kv);
    if (lane == 0u) { window = vec2u(spans[2u*t], spans[2u*t+1u]); }
    let limits = workgroupUniformLoad(&window) * select(1u, groups, kv);
    var g: Real = 0.;
    var gv: Real = 0.;
    for (var base = limits.x; base < limits.y; base += 64u) {
        let i = base + lane;
        if (i < limits.y) {
            let qr = select(row, (i/groups) * cfg.qheads + head*groups + i%groups, kv);
            let kr = select(i*cfg.kheads + head, row, kv);
            positions[lane] = select(kr,qr,kv);
            let s = stats[qr];
            let prob = real_exp(score(qr,kr) - s.x);
            var dot = s.y;
            for (var j=0u; j<cfg.width; j++) {
                dot += dy[qr*cfg.width+j] * v[kr*cfg.width+j];
            }
            scores[lane] = prob;
            gradients[lane] = prob * dot * cfg.scale;
        }
        workgroupBarrier();
        for (var j=0u; j<min(64u,limits.y-base); j++) {
            let pos = positions[j];
            if (col < cfg.dim) {
                let idx = pos * cfg.dim + col;
                if (kv) { g += gradients[j] * q[idx]; }
                else { g += gradients[j] * k[idx]; }
            }
            if (kv && col < cfg.width) {
                gv += scores[j] * dy[pos*cfg.width+col];
            }
        }
        workgroupBarrier();
    }
    if (col < cfg.dim) { dqk[row*cfg.dim + col] = g; }
    if (kv && col < cfg.width) { dv[row*cfg.width + col] = gv; }
}
