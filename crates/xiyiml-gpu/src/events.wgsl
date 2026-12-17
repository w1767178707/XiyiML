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
