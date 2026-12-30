@group(0) @binding(0) var<uniform> cfg: vec4<u32>;
@group(0) @binding(1) var<storage, read> x: array<SpatialReal>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read_write> y: array<SpatialReal>;

@compute @workgroup_size(128)
fn unpool(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 65535u * 128u;
    if (i < cfg.x && indices[i] != 0xffffffffu) { y[indices[i]] = x[i]; }
}

@compute @workgroup_size(128)
fn unpool_vjp(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 65535u * 128u;
    if (i >= cfg.x) { return; }
    if (indices[i] == 0xffffffffu) { y[i] = 0.0; }
    else { y[i] = x[indices[i]]; }
}

// Resolve collisions once when binding dynamic indices from overlapping windows.
@group(0) @binding(1) var<storage, read_write> ids: array<u32>;
@group(0) @binding(2) var<storage, read_write> owners: array<atomic<u32>>;

@compute @workgroup_size(128)
fn choose_owner(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 65535u * 128u;
    if (i < cfg.x) { atomicMax(&owners[ids[i]], i); }
}

@compute @workgroup_size(128)
fn filter_collisions(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x + id.y * 65535u * 128u;
    if (i < cfg.x && atomicLoad(&owners[ids[i]]) != i) { ids[i] = 0xffffffffu; }
}
