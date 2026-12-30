// The physical layout stays fixed during a replay. Offsets and lengths
// are evaluated on every execution. All subscripts are integer arithmetic,
// including for F64 models where conversion to F32 could change an index.
struct Bounds {
    rank: u32,
    first: u32,
    stride: u32,
    prefix: u32,
    dims: array<vec4u, 15>,
}
@group(0) @binding(0) var<uniform> cfg: Bounds;
@group(0) @binding(1) var<storage, read> starts: array<u32>;
@group(0) @binding(2) var<storage, read> lengths: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_dims: array<u32>;

fn index_of(low:u32, high:u32, limit:u32) -> u32 {
    if cfg.stride == 1u {
        if low < 0x3f800000u || low > 0x7f800000u {return 0u;}
        if low >= 0x4f800000u {return limit;}
        return min(u32(bitcast<f32>(low)),limit);
    }
    let exponent = high >> 20u;
    if exponent < 1023u || high > 0x7ff00000u || (high == 0x7ff00000u && low != 0u) {return 0u;}
    if exponent >= 1055u {return limit;}
    let top = (high&0xfffffu)|0x100000u;
    if exponent <= 1043u {return min(top>>(1043u-exponent),limit);}
    let shift = exponent-1043u;
    return min((top<<shift)|(low>>(32u-shift)),limit);
}

@compute @workgroup_size(64)
fn window_bounds(@builtin(local_invocation_index) lane:u32) {
    let axis = cfg.first+lane;
    if lane>=60u || axis >= cfg.rank {return;}
    let n=cfg.dims[lane/4u][lane%4u];
    let i=axis*cfg.stride;
    let j=i+cfg.stride-1u;
    var start=0u;
    if cfg.prefix==0u {start=index_of(starts[i],starts[j],n);}
    out_dims[axis]=index_of(lengths[i],lengths[j],n-start);
    out_dims[cfg.rank+axis]=start;
    out_dims[2u*cfg.rank+axis]=n;
}

struct Config { words:u32, width:u32, rank:u32, mode:u32 }
@group(0) @binding(0) var<uniform> args:Config;
@group(0) @binding(1) var<storage, read> src:array<u32>;
@group(0) @binding(2) var<storage, read> dims:array<u32>;
@group(0) @binding(3) var<storage, read_write> dst:array<u32>;
@group(0) @binding(4) var<storage, read_write> removed:array<u32>;

// Crop into a zero-padded tensor or gather its adjoint. In the reverse
// direction padded gradients must be ignored, even if they contain NaNs.
@compute @workgroup_size(128)
fn window_copy(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x+id.y*65535u*128u;
    if i>=args.words {return;}
    // Modes 0 and 3 crop into padded and exact storage, respectively.
    // Mode 4 compacts an already cropped window with known live shape.
    // Modes 1 and 2 scatter from padded and packed cotangents.
    let reverse=args.mode==1u || args.mode==2u;
    var k=i/args.width;
    var stride=args.width;
    var source=i%args.width;
    for (var a=args.rank; a>0u; a--) {
        let axis=a-1u;
        let n=dims[args.rank*2u+axis];
        let offset=select(dims[args.rank+axis],0u,args.mode==4u);
        let extent=select(n,max(1u,dims[axis]),args.mode>=3u);
        let index=k%extent;
        k/=extent;
        let pos=select(index,index-offset,reverse);
        if pos>=dims[axis] {dst[i]=0u;return;}
        source+=stride*select(index+offset,pos,reverse);
        stride*=select(n,dims[axis],args.mode==2u);
    }
    dst[i]=src[source];
}

// Pack a padded window contiguously. The unused tail is cleared on every
// replay, so shrinking an earlier result cannot leak stale values.
@compute @workgroup_size(128)
fn window_pack(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x+id.y*65535u*128u;
    if i>=args.words {return;}
    var k=i/args.width;
    var stride=args.width;
    var source=i%args.width;
    var count=1u;
    for (var a=args.rank; a>0u; a--) {
        let axis=a-1u;
        let n=dims[axis];
        count*=n;
        source+=stride*(k%max(1u,n));
        k/=max(1u,n);
        stride*=dims[args.rank*2u+axis];
    }
    if i==0u {removed[0]=args.words/args.width-count;}
    if i/args.width<count {dst[i]=src[source];}
    else {dst[i]=0u;}
}

@group(0) @binding(2) var<storage, read_write> predicate:array<u32>;
@compute @workgroup_size(1)
fn window_test() {
    let yes = src[args.words] > args.rank;
    if args.width == 2u { predicate[0] = 0u; }
    predicate[args.width-1u] = select(0u, select(0x3f800000u, 0x3ff00000u, args.width==2u), yes);
}

// The reservations execute in input order. Each consumes at most the
// remaining capacity so even the sum of many large windows cannot wrap.
@group(0) @binding(2) var<storage, read_write> boundaries:array<u32>;
@group(0) @binding(3) var<storage, read_write> unused:array<u32>;
@group(0) @binding(4) var<storage, read_write> truncated:array<u32>;
@group(0) @binding(5) var<storage, read_write> grids:array<u32>;

@compute @workgroup_size(1)
fn window_reserve() {
    let slot=args.mode;
    if slot==0u {boundaries[0]=0u;}
    let base=boundaries[slot];
    var count=1u;
    for (var a=0u; a<args.rank; a++) {count*=src[a];}
    let kept=min(count,args.words-base);
    boundaries[slot+1u]=base+kept;
    unused[0]=args.words-base-kept;
    if slot==0u || kept<count {
        let one=select(0x3f800000u,0x3ff00000u,args.width==2u);
        if args.width==2u {truncated[0]=0u;}
        truncated[args.width-1u]=select(0u,one,kept<count);
    }
    let words=kept*args.width;
    let groups=words/128u+u32(words%128u!=0u);
    grids[3u*slot]=min(groups,65535u);
    grids[3u*slot+1u]=max(1u,(groups+65534u)/65535u);
    grids[3u*slot+2u]=1u;
}

@group(0) @binding(4) var<storage, read> offsets:array<u32>;

// Forward reads from the already cropped padded window. The adjoint goes
// straight back to the original coordinates, adding the start on each axis.
@compute @workgroup_size(128)
fn window_transfer(@builtin(global_invocation_id) id:vec3u) {
    let base=offsets[args.mode];
    let words=(offsets[args.mode+1u]-base)*args.width;
    // Reject surplus workgroups in the last row before adding the column.
    // Otherwise a grid near the u32 addressing limit could wrap to row zero.
    let row=id.y*65535u*128u;
    if row>=words || id.x>=words-row {return;}
    let i=id.x+row;
    let inverse=args.words!=0u;
    var k=i/args.width;
    var stride=args.width;
    var pos=i%args.width;
    for (var a=args.rank; a>0u; a--) {
        let axis=a-1u;
        let n=dims[axis];
        pos+=stride*(k%n+select(0u,dims[args.rank+axis],inverse));
        k/=n;
        stride*=dims[args.rank*2u+axis];
    }
    let packed=base*args.width+i;
    if inverse {dst[pos]=src[packed];}
    else {dst[packed]=src[pos];}
}

// One reservation dispatch for the complete batch. Each lane owns a
// consecutive range of samples and scans its local part in source order.
// The host checks that batch * steps fits u32, so these sums cannot wrap.
@group(0) @binding(5) var<storage, read_write> segment_flag:array<u32>;
var<workgroup> segment_totals:array<u32,128>;
@compute @workgroup_size(128)
fn segment_reserve(@builtin(local_invocation_index) lane:u32) {
    let batch=cfg.rank;
    let steps=cfg.first;
    let capacity=cfg.dims[0].x;
    let chunk=(batch+127u)/128u;
    let begin=lane*chunk;
    let end=min(batch,begin+chunk);
    var total=0u;
    for (var b=begin; b<end; b++) {
        let i=b*cfg.stride;
        let j=i+cfg.stride-1u;
        var start=0u;
        if cfg.prefix==0u {start=index_of(starts[i],starts[j],steps);}
        let n=index_of(lengths[i],lengths[j],steps-start);
        out_dims[3u*b]=start;
        out_dims[3u*b+1u]=n;
        total+=n;
    }
    segment_totals[lane]=total;
    workgroupBarrier();
    for (var stride=1u; stride<128u; stride*=2u) {
        var partial=0u;
        if lane>=stride {partial=segment_totals[lane-stride];}
        workgroupBarrier();
        segment_totals[lane]+=partial;
        workgroupBarrier();
    }
    var base=min(capacity,segment_totals[lane]-total);
    for (var b=begin; b<end; b++) {
        let n=min(out_dims[3u*b+1u],capacity-base);
        out_dims[3u*b+1u]=n;
        out_dims[3u*b+2u]=base;
        base+=n;
    }
    if lane==127u {
        let count=segment_totals[lane];
        removed[0]=capacity-min(capacity,count);
        let one=select(0x3f800000u,0x3ff00000u,cfg.stride==2u);
        if cfg.stride==2u {segment_flag[0]=0u;}
        segment_flag[cfg.stride-1u]=select(0u,one,count>capacity);
    }
}

// Each range is disjoint in both directions. Copy complete storage words
// so that a double never passes through f32, even for very small values.
@compute @workgroup_size(128)
fn segment_copy(@builtin(workgroup_id) group:vec3u,
                @builtin(local_invocation_index) lane:u32) {
    let block=group.x+group.y*65535u;
    let sample=block/args.rank;
    if sample>=arrayLength(&dims)/3u {return;}
    let start=dims[sample*3u];
    let length=dims[sample*3u+1u]*args.words;
    let dense=(sample*args.width+start)*args.words;
    let flat=dims[sample*3u+2u]*args.words;
    let stride=args.rank*128u;
    var i=(block%args.rank)*128u+lane;
    while i<length {
        if args.mode==0u {dst[flat+i]=src[dense+i];}
        else {dst[dense+i]=src[flat+i];}
        if length-i<=stride {break;}
        i+=stride;
    }
}
