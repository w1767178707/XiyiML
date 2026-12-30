struct Config {
    count: u32, width: u32, rows: u32, bag: u32,
    mode: u32, pad: u32, scale: u32, weighted: u32,
    limit: Real, power: Real, bags: u32, unused: u32,
}
@group(0) @binding(0) var<uniform> p: Config;
@group(0) @binding(1) var<storage,read> ids: array<Real>;
@group(0) @binding(2) var<storage,read> table: array<Real>;
@group(0) @binding(3) var<storage,read_write> result: array<Real>;

@group(0) @binding(4) var<storage,read> offsets: array<u32>;
@group(0) @binding(5) var<storage,read> factors: array<Real>;

fn boundary(b: u32) -> u32 {
    if p.bags == 0u { return b * p.bag; }
    return offsets[b];
}

// Upper bound handles consecutive empty bags without a per-token lookup table.
fn bag_for(j: u32) -> u32 {
    if p.bags == 0u { return j / p.bag; }
    var low = 0u;
    var high = p.bags;
    while low + 1u < high {
        let m = (low + high) / 2u;
        if offsets[m] <= j { low = m; } else { high = m; }
    }
    return low;
}

fn index(g: vec3u) -> u32 { return g.x + g.y * 65535u * 128u; }

@compute @workgroup_size(128)
fn lookup(@builtin(global_invocation_id) gid: vec3u) {
    let i = index(gid);
    if i >= arrayLength(&result) { return; }
    let col = i % p.width;
    let bag = i / p.width;
    let start = boundary(bag);
    if p.mode == 0u {
        result[i] = table[u32(ids[start]) * p.width + col];
        return;
    }
    var value: Real = 0.0;
    var winner = 0u;
    var valid = 0u;
    for (var j = start; j < boundary(bag+1u); j++) {
        let id = u32(ids[j]);
        if id == p.pad { continue; }
        let v = table[id * p.width + col];
        if p.mode == 3u {
            if valid == 0u || v > value { value = v; winner = id; }
        } else {
            if p.weighted != 0u { value += v * factors[j]; } else { value += v; }
        }
        valid++;
    }
    if p.mode == 2u && valid > 0u { value /= Real(valid); }
    // A max-bag tangent gathers the direction at each primal winner.
    if p.mode == 3u && p.weighted == 2u && valid > 0u {
        value = factors[winner * p.width + col];
    }
    result[i] = value;
}

@group(0) @binding(2) var<storage,read_write> links: array<u32>;
@group(0) @binding(3) var<storage,read_write> weights: array<Real>;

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
    // CUDA embedding_renorm_ specializes p=1 and p=2. Other powers
    // operate on signed entries. A negative fractional base makes the
    // sum NaN and the row remains unchanged. This differs from vector_norm.
    let q = p.power;
    let inf = embedding_inf();
    var norm: Real = 1.0;
    if q == 0.0 {
        if p.width > 1u { norm = inf; }
    } else if abs(q) < inf {
        var total: Real = 0.0;
        for (var j = start; j < start + p.width; j++) {
            let v = weights[j];
            if q == 2.0 { total += v*v; }
            else if q == 1.0 { total += abs(v); }
            else if v == 0.0 {
                if q < 0.0 { total = inf; break; }
            } else {
                if v < 0.0 && trunc(q) != q { return; }
                let a = embedding_pow(abs(v),q);
                total += select(a,-a,v < 0.0 && (u32(abs(q)) & 1u) != 0u);
            }
        }
        if q == 2.0 { norm = sqrt(total); }
        else if q == 1.0 { norm = total; }
        else if total == 0.0 { norm = select(0.0,inf,q < 0.0); }
        else if total < 0.0 {
            if q != -1.0 { return; }
            norm = 1.0/total;
        } else if total == inf && q < 0.0 { norm = 0.0; }
        else { norm = embedding_pow(total,1.0/q); }
    }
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
    let bag = select(i, i / p.width, p.mode == 3u);
    let start = boundary(bag);
    var valid = 0u;
    var winner = 0u;
    var best: Real = 0.0;
    for (var j = start; j < boundary(bag+1u); j++) {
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
@group(0) @binding(2) var<storage,read> dy: array<Real>;

@compute @workgroup_size(128)
fn gradient(@builtin(global_invocation_id) gid: vec3u) {
    let i = index(gid);
    if i >= arrayLength(&result) { return; }
    let row = i / p.width;
    let base = 2u * p.rows + p.count;
    var total: Real = 0.0;
    if row != p.pad {
        let freq = select(1u, positions[p.rows + row], p.scale != 0u);
        var pos = positions[row];
        while pos != 0u {
            let j = pos - 1u;
            let bag = bag_for(j);
            let at = bag * p.width + i % p.width;
            var v = dy[at] / Real(freq);
            if p.weighted != 0u { v *= factors[j]; }
            if p.mode == 2u { v /= Real(positions[base + bag]); }
            if p.mode != 3u || positions[base + at] == j { total += v; }
            pos = positions[2u * p.rows + j];
        }
    }
    result[i] = total;
}


// The frequency adjustment affects the table only. Here factors holds dy.
@compute @workgroup_size(128)
fn sample_gradient(@builtin(global_invocation_id) gid: vec3u) {
    let i = index(gid);
    if i >= p.count { return; }
    let id = u32(ids[i]);
    let b = bag_for(i);
    var v: Real = 0.0;
    if id != p.pad {
        for (var c = 0u; c < p.width; c++) {
            v += factors[b * p.width + c] * table[id * p.width + c];
        }
    }
    result[i] = v;
}
