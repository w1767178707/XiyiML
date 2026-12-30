// A selection is a stable, one-based rank within each block and a block
// offset. Zero ranks discard a row. Counts are exact u32 values, including
// when the payload is F64. No floating-point conversion of lengths is needed.
struct Config { rows: u32, words: u32, blocks: u32, inverse: u32 }
@group(0) @binding(0) var<uniform> cfg: Config;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read> state: array<u32>;
@group(0) @binding(3) var<storage, read_write> dst: array<u32>;
@group(0) @binding(4) var<storage, read_write> sizes: array<u32>;
var<workgroup> scan: array<u32,128>;

fn inclusive(value: u32, lane: u32) -> u32 {
    scan[lane] = value;
    workgroupBarrier();
    for (var stride = 1u; stride < 128u; stride *= 2u) {
        var add = 0u;
        if lane >= stride { add = scan[lane - stride]; }
        workgroupBarrier();
        scan[lane] += add;
        workgroupBarrier();
    }
    return scan[lane];
}

fn positive(row:u32) -> bool {
    let lo = src[row*cfg.words];
    if cfg.words == 1u {
        return lo > 0u && lo <= 0x7f800000u;
    }
    let hi = src[row*2u+1u];
    return (hi|lo) != 0u && (hi < 0x7ff00000u || (hi == 0x7ff00000u && lo == 0u));
}

@compute @workgroup_size(128)
fn rank_rows(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane:u32) {
    let block = group.x + group.y*65535u;
    let row = block*128u+lane;
    let keep = row < cfg.rows - state[0] && positive(row);
    let rank = inclusive(u32(keep), lane);
    if row < cfg.rows { dst[row] = select(0u, rank, keep); }
    if lane==127u && block < cfg.blocks {
        // For a single block sizes is the final removed counter.
        sizes[block] = select(rank, cfg.rows - rank, cfg.blocks == 1u);
    }
}

@group(0) @binding(1) var<storage, read_write> offsets: array<u32>;
@group(0) @binding(2) var<storage, read_write> removed: array<u32>;

// One workgroup scans block counts. Each lane handles a contiguous range,
// so the scan also works when there are more than 128 blocks.
@compute @workgroup_size(128)
fn rank_blocks(@builtin(local_invocation_index) lane:u32) {
    let width = (cfg.blocks + 127u)/128u;
    let first = lane*width;
    let end = min(first+width, cfg.blocks);
    var subtotal = 0u;
    for(var i=first; i<end; i++) { subtotal += offsets[i]; }
    let total = inclusive(subtotal, lane);
    var base = total - subtotal;
    for(var i=first; i<end; i++) {
        let size = offsets[i];
        offsets[i] = base;
        base += size;
    }
    if lane==127u { removed[0] = cfg.rows-total; }
}

@group(0) @binding(4) var<storage, read> bases: array<u32>;
@group(0) @binding(5) var<storage, read> dropped: array<u32>;

@compute @workgroup_size(128)
fn move_rows(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x + id.y*65535u*128u;
    let row = i / cfg.words;
    if row >= cfg.rows {return;}
    let rank = state[row];
    if rank != 0u {
        var base = 0u;
        if cfg.rows > 128u { base = bases[row/128u]; }
        let j = (base+rank-1u)*cfg.words + i%cfg.words;
        if cfg.inverse != 0u { dst[i] = src[j]; }
        else { dst[j] = src[i]; }
    } else if cfg.inverse != 0u {
        dst[i] = 0u;
    }
    // Only ranks in the live prefix write above. All other destinations must
    // also be overwritten on every replay, including an empty selection.
    // In this entry point cfg.blocks carries the physical output row count.
    if cfg.inverse == 0u && row < cfg.blocks && row >= cfg.rows - dropped[0] {
        dst[i] = 0u;
    }
}

@group(0) @binding(2) var<storage, read_write> predicate: array<u32>;
@compute @workgroup_size(1)
fn more_rows() {
    let yes = cfg.rows-src[0] > cfg.blocks;
    if cfg.words == 2u { predicate[0] = 0u; }
    predicate[cfg.words-1u] = select(0u, select(0x3f800000u, 0x3ff00000u, cfg.words==2u), yes);
}
