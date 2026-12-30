struct Layout { count:u32, inputs:u32, outputs:u32, bias:u32, frame:u32, transposed:u32, reserved:vec2u }
@group(0) @binding(0) var<uniform> p:Layout;
@group(0) @binding(1) var<storage,read_write> histogram:array<atomic<u32>>;
@group(0) @binding(2) var<storage,read> indices:array<u32>;

fn index(id:vec3u)->u32 { return id.x + id.y*65535u*128u; }

@compute @workgroup_size(128)
fn accumulate(@builtin(global_invocation_id) id:vec3u) {
    let i=index(id);
    if i<p.count { atomicAdd(&histogram[indices[i]],1u); }
}

@compute @workgroup_size(128)
fn as_float(@builtin(global_invocation_id) id:vec3u) {
    let i=index(id);
    if i<p.inputs {
        let total=atomicLoad(&histogram[i]);
        atomicStore(&histogram[i],bitcast<u32>(f32(total)));
    }
}

@group(0) @binding(1) var<storage,read> spikes:array<u32>;
@group(0) @binding(2) var<storage,read_write> dst:array<f32>;
@group(0) @binding(3) var<storage,read> weight:array<f32>;
@group(0) @binding(4) var<storage,read> bias:array<f32>;

@compute @workgroup_size(128)
fn unpack_spikes(@builtin(global_invocation_id) id:vec3u) {
    let i=index(id);
    if i>=p.count {return;}
    var base=0u;
    var bit=i;
    if p.frame!=0u {
        base=(i/p.frame)*((p.frame+31u)>>5u);
        bit=i%p.frame;
    }
    dst[i]=f32((spikes[base+(bit>>5u)]>>(bit&31u))&1u);
}

// Rows share partial words when the feature width is not divisible by 32.
@compute @workgroup_size(128)
fn spike_linear(@builtin(global_invocation_id) id:vec3u) {
    let i=index(id);
    if i>=p.count {return;}
    let output=i%p.outputs;
    var start=(i/p.outputs)*p.inputs;
    var offset=0u;
    if p.frame!=0u {
        offset=(start/p.frame)*((p.frame+31u)>>5u);
        start%=p.frame;
    }
    let end=start+p.inputs;
    var sum=0.;
    for(var word=start>>5u;word<=((end-1u)>>5u);word++) {
        let base=word*32u;
        var bits=spikes[offset+word];
        if base<start { bits&=0xffffffffu<<(start-base); }
        if end-base<32u { bits&=(1u<<(end-base))-1u; }
        while bits!=0u {
            let input=base+firstTrailingBit(bits)-start;
            sum+=weight[select(output*p.inputs+input,input*p.outputs+output,p.transposed!=0u)];
            bits&=bits-1u;
        }
    }
    if p.bias!=0u {sum+=bias[output];}
    dst[i]=sum;
}

// Read two selected columns per iteration while preserving the order of
// additions and avoiding even a speculative weight load for silent inputs.
fn add_word(mask:u32,base:u32,output:u32,initial:f32)->f32 {
    var bits=mask;
    var sum=initial;
    while bits!=0u {
        let a=weight[(base+firstTrailingBit(bits))*p.outputs+output];
        bits&=bits-1u;
        if bits==0u {sum+=a;break;}
        let b=weight[(base+firstTrailingBit(bits))*p.outputs+output];
        bits&=bits-1u;
        sum+=a;
        sum+=b;
    }
    return sum;
}

// The host selects this entry only for sparse, 128-bit aligned input rows.
@group(0) @binding(1) var<storage,read> packs:array<vec4u>;
@compute @workgroup_size(128)
fn spike_linear_sparse(@builtin(global_invocation_id) id:vec3u) {
    let i=index(id);
    if i>=p.count {return;}
    let output=i%p.outputs;
    let groups=p.inputs>>7u;
    let start=(i/p.outputs)*groups;
    var sums=vec4f(0.);
    for(var j=0u;j<groups;j++){
        let v=packs[start+j];
        if !any(v!=vec4u(0u)){continue;}
        let base=j*128u;
        sums.x=add_word(v.x,base,output,sums.x);
        sums.y=add_word(v.y,base+32u,output,sums.y);
        sums.z=add_word(v.z,base+64u,output,sums.z);
        sums.w=add_word(v.w,base+96u,output,sums.w);
    }
    // Same four partial sums as the workgroup version below.
    var sum=(sums.x+sums.y)+(sums.z+sums.w);
    if p.bias!=0u {sum+=bias[output];}
    dst[i]=sum;
}

// Word-aligned [rows,K] and [K,N]. Each set bit reads 32 adjacent weights.
// Split K into four stripes so even a row of all ones has short dependency chains.
var<workgroup> sums:array<f32,128>;
@compute @workgroup_size(128)
fn spike_linear_wide(@builtin(workgroup_id) group:vec3u, @builtin(local_invocation_index) lane:u32) {
    let tile=(group.x+group.y*65535u)*32u;
    if tile>=p.count {return;}
    let i=tile+(lane&31u);
    let output=i%p.outputs;
    let words=p.inputs>>5u;
    let start=(i/p.outputs)*words;
    var sum=0.;
    for(var word=lane>>5u;word<words;word+=4u) {
        sum=add_word(spikes[start+word],word*32u,output,sum);
    }
    sums[lane]=sum;
    workgroupBarrier();
    if lane<32u {
        sum=(sum+sums[lane+32u])+(sums[lane+64u]+sums[lane+96u]);
        if p.bias!=0u {sum+=bias[output];}
        dst[i]=sum;
    }
}

// Each invocation owns eight input weights for one output. Read an output
// gradient only for nonempty groups. Frame padding differs from flat uploads.
@compute @workgroup_size(128)
fn packed_weight_grad(@builtin(global_invocation_id) id:vec3u) {
    let i=index(id);
    let column=(i/p.outputs)*8u;
    if column>=p.inputs {return;}
    let output=i%p.outputs;
    let width=min(p.inputs-column,8u);
    var total:array<f32,8>;
    for(var row=0u;row<p.count;row++){
        var start=row*p.inputs+column;
        var offset=0u;
        if p.frame!=0u {
            offset=(start/p.frame)*((p.frame+31u)>>5u);
            start%=p.frame;
        }
        let word=offset+(start>>5u);
        let shift=start&31u;
        var bits=spikes[word]>>shift;
        if shift+width>32u { bits|=spikes[word+1u]<<(32u-shift); }
        bits&=(1u<<width)-1u;
        if bits!=0u {
            let dy=weight[row*p.outputs+output];
            while bits!=0u {
                let j=firstTrailingBit(bits);
                total[j]+=dy;
                bits&=bits-1u;
            }
        }
    }
    for(var j=0u;j<width;j++){
        let input=column+j;
        dst[select(output*p.inputs+input,input*p.outputs+output,p.transposed!=0u)]=total[j];
    }
}
