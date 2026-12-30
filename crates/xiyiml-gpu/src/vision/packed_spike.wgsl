alias ConvReal=f32;
@group(0) @binding(1) var<storage,read_write> dst:array<f32>;
@group(0) @binding(2) var<storage,read> bits:array<u32>;
@group(0) @binding(3) var<storage,read> b:array<f32>;
@group(0) @binding(4) var<storage,read> bias:array<f32>;

// Uploaded spike streams are contiguous. Device scans align every time
// frame to a word boundary and supply the number of useful bits per frame.
fn read_value(i:u32)->f32 {
    let frame=p.groups;
    var offset=0u;
    var bit=i;
    if frame!=0u {
        offset=(i/frame)*((frame-1u)/32u+1u);
        bit=i%frame;
    }
    return f32((bits[offset+(bit>>5u)]>>(bit&31u))&1u);
}
fn write_value(i:u32,v:f32) {dst[i]=v;}

// Valid 3x3 at unit stride. Six adjacent bits cover four overlapping
// outputs. The last tile may touch the final partial word of a frame.
fn packed_row(bit:u32, tap:u32, previous:vec4f)->vec4f {
    let word=bit>>5u;
    let shift=bit&31u;
    var row=bits[word]>>shift;
    if shift>26u && word+1u<arrayLength(&bits) {
        row|=bits[word+1u]<<(32u-shift);
    }
    let windows=vec4u(row)>>vec4u(0u,1u,2u,3u);
    var sum=previous;
    sum+=vec4f(windows&vec4u(1u))*b[tap];
    sum+=vec4f((windows>>vec4u(1u))&vec4u(1u))*b[tap+1u];
    sum+=vec4f((windows>>vec4u(2u))&vec4u(1u))*b[tap+2u];
    return sum;
}

@compute @workgroup_size(128)
fn conv3x3_cols(@builtin(workgroup_id) g:vec3u, @builtin(local_invocation_index) lane:u32) {
    let id=block(g)*128u+lane;
    let tiles=(p.cols+3u)>>2u;
    let col=(id%tiles)*4u;
    let row=(id/tiles)%p.rows;
    let f=id/(tiles*p.rows);
    let n=f/p.filters;
    if n>=p.batch {return;}
    let channel=f%p.filters;
    let plane=p.h*p.w;
    var sample=n*p.channels*plane;
    // A frame contains an integral number of images.
    if p.groups!=0u {sample+=(sample/p.groups)*((32u-p.groups%32u)%32u);}
    let src=sample+(channel/p.cout)*p.cin*plane+row*p.w+col;
    var sums=vec4f(0.);
    for(var c=0u;c<p.cin;c++){
        let start=src+c*plane;
        let w=(channel*p.cin+c)*9u;
        sums=packed_row(start,w,sums);
        sums=packed_row(start+p.w,w+3u,sums);
        sums=packed_row(start+2u*p.w,w+6u,sums);
    }
    let pixel=row*p.cols+col;
    emit(n,channel,pixel,sums.x);
    if col+1u<p.cols {emit(n,channel,pixel+1u,sums.y);}
    if col+2u<p.cols {emit(n,channel,pixel+2u,sums.z);}
    if col+3u<p.cols {emit(n,channel,pixel+3u,sums.w);}
}
