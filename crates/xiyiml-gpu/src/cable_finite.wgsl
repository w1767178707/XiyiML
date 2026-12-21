// Inspect individual values. A reduction by addition can overflow on
// finite values, and transfers of the full state are unnecessary.
@group(0) @binding(0) var<uniform> len: u32;
@group(0) @binding(1) var<storage, read> values: array<Real>;
@group(0) @binding(2) var<storage, read_write> failed: atomic<u32>;

@compute @workgroup_size(64)
fn check_values(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x + gid.y * 65535u * 64u;
    if i < len && !real_finite(values[i]) { atomicStore(&failed, 1u); }
}
