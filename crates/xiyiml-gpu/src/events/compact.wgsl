// p16.m = rows, k = input width, n = output width, flags = unpadded
// frame width (zero for continuous host bitstreams). A word may span rows.
fn spike_window16(start:u32, width:u32)->u32 {
    var bit=start;
    var base=0u;
    if p16.flags!=0u {
        base=(start/p16.flags)*((p16.flags+31u)>>5u);
        bit%=p16.flags;
    }
    let word=base+(bit>>5u);
    let shift=bit&31u;
    var mask=a16[word]>>shift;
    if shift+width>32u {mask|=a16[word+1u]<<(32u-shift);}
    return mask & (0xffffffffu>>(32u-width));
}

// Add compact bias to the F32 event accumulator before the only rounding.
@compute @workgroup_size(128)
fn spike_bias16(@builtin(global_invocation_id) id:vec3u) {
    let i=index16(id);
    if i*2u>=p16.count {return;}
    var v=vec2f(0.);
    for(var l=0u;l<2u && i*2u+l<p16.count;l++) {
        let j=i*2u+l;
        v[l]=bitcast<f32>(a16[j])+right16(j%p16.n);
    }
    out16[i]=encode(v);
}

fn project16_run(j:u32,two:bool)->vec2f {
    let output=j%p16.n;
    let start=(j/p16.n)*p16.k;
    var sums=vec2f(0.);
    for(var col=0u;col<p16.k;col+=32u) {
        var bits=spike_window16(start+col,min(32u,p16.k-col));
        while bits!=0u {
            let w=output*p16.k+col+firstTrailingBit(bits);
            sums.x+=right16(w);
            if two {sums.y+=right16(w+p16.k);}
            bits&=bits-1u;
        }
    }
    if p16.op!=0u {
        sums.x+=pair16(extra16[output/2u])[output%2u];
        if two {sums.y+=pair16(extra16[(output+1u)/2u])[(output+1u)%2u];}
    }
    return sums;
}

@compute @workgroup_size(128)
fn spike_linear16(@builtin(global_invocation_id) id:vec3u) {
    let pair=index16(id);
    let j=pair*2u;
    if j>=p16.count {return;}
    // Adjacent outputs share event lookups, except across odd row seams.
    let same_row=j%p16.n+1u<p16.n;
    var sums=project16_run(j,same_row);
    if !same_row && j+1u<p16.count {sums.y=project16_run(j+1u,false).x;}
    out16[pair]=encode(sums);
}

// Own a contiguous run of up to eight weights, splitting it at row seams
// so odd input widths never require an atomic half-word read/modify/write.
@compute @workgroup_size(128)
fn spike_dw16(@builtin(global_invocation_id) id:vec3u) {
    let start=index16(id)*8u;
    if start>=p16.count {return;}
    let length=min(8u,p16.count-start);
    var sums:array<f32,8>;
    var i=0u;
    while i<length {
        let col=(start+i)%p16.k;
        let output=(start+i)/p16.k;
        let width=min(length-i,p16.k-col);
        for(var row=0u;row<p16.m;row++){
            var bits=spike_window16(row*p16.k+col,width);
            if bits!=0u {
                let dy=right16(row*p16.n+output);
                while bits!=0u {
                    sums[i+firstTrailingBit(bits)]+=dy;
                    bits&=bits-1u;
                }
            }
        }
        i+=width;
    }
    for(var j=0u;j<length;j+=2u) {
        out16[(start+j)/2u]=encode(vec2f(sums[j],sums[j+1u]));
    }
}
