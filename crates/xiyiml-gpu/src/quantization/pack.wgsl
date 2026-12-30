struct Pack {
    m:u32, k:u32, height:u32, swizzle:u32,
    transposed:u32, unused:u32, unused2:u32, unused3:u32,
}
@group(0) @binding(0) var<uniform> p:Pack;
@group(0) @binding(1) var<storage,read> input_bits:array<u32>;
@group(0) @binding(2) var<storage,read_write> packed:array<u32>;
@group(0) @binding(3) var<storage,read_write> scales:array<u32>;
var<workgroup> maxima:array<u32,128>;

fn source(r:u32,k:u32)->u32 {
    return input_bits[select(r*p.k+k,k*p.m+r,p.transposed!=0u)];
}

// ceil(log2(max / 448)) in E8M0. Comparing the mantissa to 1.75 avoids
// flushing tiny scale candidates to zero on devices without denorm support.
fn exponent(magnitude:u32)->u32 {
    if magnitude>=0x7f800000u {return 255u;}
    let e=magnitude>>23u;
    if e<8u {return 0u;}
    return e-8u+select(0u,1u,(magnitude & 0x7fffffu)>0x600000u);
}

// Four independent 32-lane reductions per group. In square-block mode each
// lane reduces a column and the shared exponent is repeated for every row.
@compute @workgroup_size(128)
fn pack_mxfp8(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_index) i:u32) {
    let task=(group.x+group.y*65535u)*4u+i/32u;
    let columns=p.k/32u;
    let row=task/columns*p.height;
    let block=task%columns;
    let lane=i%32u;
    var top=0u;
    if row<p.m {
        for(var r=0u;r<p.height;r++) {
            top=max(top,source(row+r,block*32u+lane)&0x7fffffffu);
        }
    }
    maxima[i]=top;
    workgroupBarrier();
    for (var step=16u;step!=0u;step>>=1u) {
        if lane<step {maxima[i]=max(maxima[i],maxima[i+step]);}
        workgroupBarrier();
    }
    if row>=p.m || lane>=8u {return;}
    let scale=exponent(maxima[i-lane]);
    for(var r=row;r<row+p.height;r++){
        if lane==0u {
            var index=r*columns+block;
            if p.swizzle==1u {
                index=(r/128u*((columns+3u)/4u)+block/4u)*512u
                    +(r%32u)*16u+(r%128u)/32u*4u+block%4u;
            }
            scales[index]=scale;
        }
        let k=block*32u+lane*4u;
        var word=0u;
        for(var j=0u;j<4u;j++){
            word|=encode_e4m3(source(r,k+j),scale)<<(8u*j);
        }
        packed[(r*p.k+k)/4u]=word;
    }
}
