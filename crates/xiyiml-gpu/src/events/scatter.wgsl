// One list entry per nonzero input. The indirect grid is built on the GPU.
// Convolution geometry follows conv_direct.wgsl. For compaction only, the
// first three fields hold logical length, frame stride, and packed word count.
struct Params {
    batch:u32, channels:u32, h:u32, w:u32,
    filters:u32, rows:u32, cols:u32, kh:u32,
    kw:u32, sy:u32, sx:u32, py:u32,
    px:u32, dy:u32, dx:u32, cin:u32,
    cout:u32, groups:u32, bias:u32, kind:u32,
    h3:u32, rows3:u32, kh3:u32, sz:u32, pz:u32, dz:u32,
}
struct List { count:atomic<u32>, ids:array<u32> }
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read_write> events:List;
@group(0) @binding(2) var<storage,read_write> dst:array<atomic<u32>>;
@group(0) @binding(3) var<storage,read> src:array<f32>;

fn block(g:vec3u)->u32 { return g.y*65535u+g.x; }

@compute @workgroup_size(1)
fn reset() { atomicStore(&events.count, p.batch); }

// Each invocation owns a word and a disjoint span of the output list.
fn emit_ids(base:u32, word_bits:u32, first:u32) {
    var bits=word_bits;
    var slot=first;
    while bits!=0u {
        events.ids[slot]=base+firstTrailingBit(bits);
        bits &= bits-1u;
        slot+=1u;
    }
}

fn valid_word(word:u32, valid:u32)->u32 {
    return atomicLoad(&dst[word]) & (0xffffffffu>>(32u-valid));
}

fn emit_word(word:u32, base:u32, valid:u32)->u32 {
    let bits=valid_word(word,valid);
    if bits!=0u {emit_ids(base,bits,atomicAdd(&events.count,countOneBits(bits)));}
    return bits;
}

@compute @workgroup_size(128)
fn compact(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
    let word=block(g)*128u+lane;
    if word>=p.h {return;}
    let frame=select(p.channels,p.batch,p.channels==0u);
    let words=(frame-1u)/32u+1u;
    let local=(word%words)*32u;
    let base=(word/words)*frame+local;
    _=emit_word(word,base,min(32u,frame-local));
}

// Only dense, immutable, contiguous uploads have a projection bitmap.
// Large rasters use a global counter so the scan stays linear.
@group(0) @binding(3) var<storage,read_write> mask_words:array<u32>;
@compute @workgroup_size(128)
fn compact_mask(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
    let word=block(g)*128u+lane;
    if word>=p.h {return;}
    let base=word*32u;
    mask_words[word]=emit_word(word,base,min(32u,p.batch-base));
}

var<workgroup> cursor:atomic<u32>;
@group(0) @binding(2) var<storage,read> raster:array<u32>;

@compute @workgroup_size(128)
fn compact_tiles(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
    // Each group owns eight words. Count preceding whole words to find
    // its first ID slot. All lanes must reach the barrier, even in a tail.
    let start=block(g)*8u;
    let word=start+lane/16u;
    let shift=(lane%16u)*2u;
    var bits=0u;
    if word<p.h {
        let value=raster[word] & (0xffffffffu>>(32u-min(32u,p.batch-word*32u)));
        if shift==0u {mask_words[word]=value;}
        bits=(value>>shift)&3u;
    }
    if start==0u && lane==0u {atomicStore(&events.count,p.filters);}
    var earlier=0u;
    for(var i=lane;i<start;i+=128u){earlier+=countOneBits(raster[i]);}
    if earlier!=0u {_=atomicAdd(&cursor,earlier);}
    workgroupBarrier();
    if bits!=0u {emit_ids(word*32u+shift,bits,atomicAdd(&cursor,countOneBits(bits)));}
}

// For a short sparse list one group can scan all words and emit IDs.
@compute @workgroup_size(256)
fn compact_local(@builtin(local_invocation_index) lane:u32) {
    if lane==0u {atomicStore(&events.count,p.filters);}
    for(var word=lane;word<p.h;word+=256u){
        let base=word*32u;
        let bits=valid_word(word,min(32u,p.batch-base));
        if bits!=0u {emit_ids(base,bits,atomicAdd(&cursor,countOneBits(bits)));}
    }
}

@compute @workgroup_size(1)
fn sizes() {
    let n=min(atomicLoad(&events.count),p.batch);
    atomicStore(&dst[0],min(65535u,n));
    atomicStore(&dst[1],max(1u,(n+65534u)/65535u));
    atomicStore(&dst[2],1u);
}

// One integer OR per active index. Useful when many events would otherwise
// contend for the same output across a large fan-out.
@compute @workgroup_size(128)
fn event_words(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
    let i=block(g)*128u+lane;
    if i>=min(p.batch,atomicLoad(&events.count)) {return;}
    let index=events.ids[i];
    atomicOr(&dst[index>>5u],1u<<(index&31u));
}

fn accumulate(index:u32,value:f32){
    if value==0.0 {return;}
    var old=atomicLoad(&dst[index]);
    loop {
        let result=atomicCompareExchangeWeak(&dst[index],old,bitcast<u32>(bitcast<f32>(old)+value));
        if result.exchanged {break;}
        old=result.old_value;
    }
}

// This entry reads the original [out,in] packed weights or packed dY,
// with one workgroup per event. Only the shared atomic destination is F32.
@group(0) @binding(3) var<storage,read> values16:array<u32>;
fn compact_value(i:u32)->f32 {
    let pair=values16[i/2u];
    if p.batch==1u {return unpack2x16float(pair)[i%2u];}
    return bitcast<f32>((pair>>((i%2u)*16u))<<16u);
}
@compute @workgroup_size(64)
fn scatter16(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32) {
    let id=block(g);
    if id>=atomicLoad(&events.count) {return;}
    let index=events.ids[id];
    let row=(index/p.channels)*p.filters;
    let c=index%p.channels;
    for(var f=lane;f<p.filters;f+=64u) {
        let w=f*p.channels+c;
        if p.kind==2u {accumulate(row+f,compact_value(w));}
        else {accumulate(w,compact_value(row+f));}
    }
}

// Consecutive indices (or the bits of a compacted word) frequently
// contribute to one row. Coalesce those contributions before the CAS.
// Row changes inside a tile are legal even for an unordered device list.
fn project_tile(tile:u32, lane:u32, count:u32) {
    // Check the grid index before multiplying, even for very large lists.
    if tile>(count-1u)/16u {return;}
    let start=tile*16u;
    let end=min(start+16u,count);
    let first=events.ids[start];
    for (var f=lane; f<p.filters; f+=64u) {
        var row=first/p.channels;
        var sum=src[(first%p.channels)*p.filters+f];
        for (var i=start+1u; i<end; i++) {
            let index=events.ids[i];
            let next=index/p.channels;
            if next!=row {
                accumulate(row*p.filters+f,sum);
                row=next;
                sum=0.0;
            }
            sum+=src[(index%p.channels)*p.filters+f];
        }
        accumulate(row*p.filters+f,sum);
    }
}

// One row of active columns fits in workgroup memory. Filter once per row,
// then let each lane own output columns, including those of silent rows.
// p.batch holds the list length and p.rows holds the number of input rows.
var<workgroup> row_len:atomic<u32>;
var<workgroup> columns:array<u32,512>;
@group(0) @binding(4) var<storage,read> bias:array<f32>;
@compute @workgroup_size(128)
fn project_rows(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
    let row=block(g);
    if row>=p.rows {return;}
    let start=row*p.channels;
    for(var i=lane;i<p.batch;i+=128u){
        let column=events.ids[i]-start;
        if column<p.channels {
            columns[atomicAdd(&row_len,1u)]=column;
        }
    }
    workgroupBarrier();
    let n=atomicLoad(&row_len);
    for(var f=lane;f<p.filters;f+=128u){
        var sum=0.;
        for(var i=0u;i<n;i++){sum+=src[columns[i]*p.filters+f];}
        if p.bias!=0u {sum+=bias[f];}
        atomicStore(&dst[row*p.filters+f],bitcast<u32>(sum));
    }
}

// kind 0/1 = Conv forward/dW. kind 2/3/4 = Linear forward/dW/dW-transposed.
@compute @workgroup_size(64)
fn scatter(@builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
    let id=block(g);
    let count=atomicLoad(&events.count);
    if id>=count {return;}
    if p.kind==2u && count>=512u {
        project_tile(id,lane,count);
        return;
    }
    let index=events.ids[id];
    if p.kind>=2u {
        let base=(index/p.channels)*p.filters;
        let c=index%p.channels;
        for(var f=lane;f<p.filters;f+=64u){
            let w=c*p.filters+f;
            if p.kind==2u {accumulate(base+f,src[w]);}
            else {accumulate(select(f*p.channels+c,w,p.kind==4u),src[base+f]);}
        }
        return;
    }
    let n=index/(p.w*p.h*p.channels);
    let c=(index/(p.w*p.h))%p.channels;
    let x=index%p.w+p.px;
    let y=index/p.w%p.h3+p.py;
    let z=index/p.w/p.h3%(p.h/p.h3)+p.pz;
    let kernel=p.kw*p.kh;
    for(var j=lane;j<kernel*p.cout;j+=64u){
        let k=j/p.cout;
        let f=(c/p.cin)*p.cout+j%p.cout;
        let ax=x-(k%p.kw)*p.dx;
        let ay=y-(k/p.kw%p.kh3)*p.dy;
        let az=z-(k/p.kw/p.kh3)*p.dz;
        if ax>x || ay>y || az>z || ax%p.sx!=0u || ay%p.sy!=0u || az%p.sz!=0u {continue;}
        let ox=ax/p.sx;
        let oy=ay/p.sy;
        let oz=az/p.sz;
        if ox>=p.cols || oy>=p.rows3 || oz>=p.rows/p.rows3 {continue;}
        let out=((n*p.filters+f)*p.rows+oz*p.rows3+oy)*p.cols+ox;
        let w=(f*p.cin+c%p.cin)*kernel+k;
        if p.kind==0u {accumulate(out,src[w]);}
        else {accumulate(w,src[out]);}
    }
}
