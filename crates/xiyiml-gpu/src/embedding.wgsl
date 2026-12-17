struct Config {
    count: u32, width: u32, rows: u32, bag: u32,
    mode: u32, pad: u32, scale: u32, reserved: u32,
    limit: f32, power: f32, unused: vec2u,
}
@group(0) @binding(0) var<uniform> p: Config;
@group(0) @binding(1) var<storage,read> ids: array<f32>;
@group(0) @binding(2) var<storage,read> table: array<f32>;
@group(0) @binding(3) var<storage,read_write> result: array<f32>;

fn index(g: vec3u) -> u32 { return g.x + g.y * 65535u * 128u; }

@compute @workgroup_size(128)
fn lookup(@builtin(global_invocation_id) gid: vec3u) {
    let i = index(gid);
    if i >= arrayLength(&result) { return; }
    let col = i % p.width;
    let start = i / p.width * p.bag;
    if p.mode == 0u {
        result[i] = table[u32(ids[start]) * p.width + col];
        return;
    }
    var value = 0.0;
    var valid = 0u;
    for (var j = start; j < start + p.bag; j++) {
        let id = u32(ids[j]);
        if id == p.pad { continue; }
        let v = table[id * p.width + col];
        if p.mode == 3u {
            if valid == 0u || v > value { value = v; }
        } else {
            value += v;
        }
        valid++;
    }
    if p.mode == 2u && valid > 0u { value /= f32(valid); }
    result[i] = value;
}

@group(0) @binding(2) var<storage,read_write> links: array<u32>;
@group(0) @binding(3) var<storage,read_write> weights: array<f32>;

// One lane owns each row. Lists use 1-based positions so zero is the end.
@compute @workgroup_size(128)
fn build_index(@builtin(local_invocation_index) lane: u32) {
    for (var r = lane; r < p.rows; r += 128u) {
        links[r] = 0u;
        links[p.rows + r] = 0u;
    }
    for (var n = p.count; n > 0u; n--) {
        let id = u32(ids[n - 1u]);
        if (id % 128u) == lane {
            links[2u * p.rows + n - 1u] = links[id];
            links[id] = n;
            links[p.rows + id]++;
        }
    }
}

@compute @workgroup_size(128)
fn clip(@builtin(global_invocation_id) gid: vec3u) {
    let i = index(gid);
    if i >= p.count { return; }
    let id = u32(ids[i]);
    if links[id] != i + 1u { return; }
    let start = id * p.width;
    var peak = 0.0;
    for (var j = start; j < start + p.width; j++) {
        peak = max(peak, abs(weights[j]));
    }
    if peak == 0.0 { return; }
    var total = 0.0;
    for (var j = start; j < start + p.width; j++) {
        total += pow(abs(weights[j]) / peak, p.power);
    }
    let norm = peak * pow(total, 1.0 / p.power);
    if norm > p.limit {
        let factor = p.limit / (norm + 1e-7);
        for (var j = start; j < start + p.width; j++) { weights[j] *= factor; }
    }
}

@compute @workgroup_size(128)
fn summary(@builtin(global_invocation_id) gid: vec3u) {
    let i = index(gid);
    let base = 2u * p.rows + p.count;
    if i >= arrayLength(&links) - base { return; }
    let start = select(i, i / p.width, p.mode == 3u) * p.bag;
    var valid = 0u;
    var winner = 0u;
    var best = 0.0;
    for (var j = start; j < start + p.bag; j++) {
        let id = u32(ids[j]);
        if id == p.pad { continue; }
        if p.mode == 3u {
            let v = weights[id * p.width + i % p.width];
            if valid == 0u || v > best {
                best = v;
                winner = j;
            }
        }
        valid++;
    }
    links[base + i] = select(valid, winner, p.mode == 3u);
}

@group(0) @binding(1) var<storage,read> positions: array<u32>;
@group(0) @binding(2) var<storage,read> dy: array<f32>;

@compute @workgroup_size(128)
fn gradient(@builtin(global_invocation_id) gid: vec3u) {
    let i = index(gid);
    if i >= arrayLength(&result) { return; }
    let row = i / p.width;
    let base = 2u * p.rows + p.count;
    var total = 0.0;
    if row != p.pad {
        let freq = select(1u, positions[p.rows + row], p.scale != 0u);
        var pos = positions[row];
        while pos != 0u {
            let j = pos - 1u;
            let bag = j / p.bag;
            let at = bag * p.width + i % p.width;
            var v = dy[at] / f32(freq);
            if p.mode == 2u { v /= f32(positions[base + bag]); }
            if p.mode != 3u || positions[base + at] == j { total += v; }
            pos = positions[2u * p.rows + j];
        }
    }
    result[i] = total;
}
