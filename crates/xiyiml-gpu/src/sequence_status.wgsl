// DeviceRun status contains two u32 words. One invocation follows each
// inner loop, so updates to the shared total are ordered by dispatch.
@group(0) @binding(0) var<uniform> check_limit: u32;
@group(0) @binding(1) var<storage, read> child: array<u32>;
@group(0) @binding(2) var<storage, read_write> total: array<u32>;

@compute @workgroup_size(1)
fn collect() {
    // Status 3 means the predicate is still true at the bound. An ONNX
    // trip count can terminate there, but a safety limit cannot.
    total[0] += child[0];
    if child[1] > 1u && !(child[1] == 3u && check_limit == 0u) {
        total[1] = 1u;
    }
}
