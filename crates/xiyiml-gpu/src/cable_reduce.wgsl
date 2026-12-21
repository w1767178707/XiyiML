// Undo independent-neuron flattening while gathering the adjoint. All
// additions take place in Real, with one final conversion per output.
struct Layout {
    lanes: u32, state: u32, weights: u32, width: u32,
    batch: u32, columns: u32, rows: u32, reserved: u32,
}
@group(0) @binding(0) var<uniform> layout_info: Layout;
@group(0) @binding(1) var<storage, read> packed: array<Real>;
@group(0) @binding(2) var<storage, read_write> initial: array<Io>;
@group(0) @binding(3) var<storage, read_write> grad: array<Io>;

var<workgroup> partial: array<Real,64>;

@compute @workgroup_size(64)
fn unpack(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x + gid.y*65535u*64u;
    let p = layout_info;
    let stride = p.state+p.weights;
    if i<p.lanes*p.state {
        initial[i] = Io(packed[(i/p.state)*stride + i%p.state]);
    }
    // For large batches, eight rows gather consecutive columns, then
    // reduce within a workgroup. Small batches need no barriers.
    let row = (i / 8u) % p.rows;
    let col = (i / (8u*p.rows))*8u + i%8u;
    var value: Real = 0.0;
    // Geometry gradients of completely isolated cells are identically zero.
    if col<p.weights*p.width {
        let index = (col/p.weights)*stride+p.state+col%p.weights;
        for (var j=row; j<p.batch; j+=p.rows) {
            value += packed[index+j*stride*p.width];
        }
    }
    if p.rows>1u {
        let id = i%64u;
        partial[id] = value;
        for(var width=32u; width>=8u; width/=2u) {
            workgroupBarrier();
            if id<width { partial[id]+=partial[id+width]; }
        }
        if row!=0u {return;}
        value = partial[id];
    }
    if col<p.columns {grad[col]=Io(value);}
}
