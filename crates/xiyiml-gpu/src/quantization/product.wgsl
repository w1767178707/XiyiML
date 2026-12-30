struct Operand {
    block_height:u32, block_width:u32, columns:u32, swizzle:u32,
    encoding:u32, transposed:u32, scale_encoding:u32, multiplier:f32,
}
struct Params {
    m:u32, n:u32, k:u32, add:u32,
    alpha:f32, beta:f32, rounding:u32, unused:u32,
    a:Operand, b:Operand,
    k_start:u32, k_end:u32, out_offset:u32, padding:u32,
}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> a:array<u32>;
@group(0) @binding(2) var<storage,read> scale_a:array<u32>;
@group(0) @binding(3) var<storage,read_write> out:array<f32>;
@group(0) @binding(4) var<storage,read> b:array<u32>;
@group(0) @binding(5) var<storage,read> scale_b:array<u32>;
@group(0) @binding(6) var<storage,read> addend:array<f32>;

fn scale_at(desc:Operand,outer:u32,k:u32)->u32 {
    let r=outer/desc.block_height;
    let c=k/desc.block_width;
    if desc.swizzle==1u {
        return (r/128u*((desc.columns+3u)/4u)+c/4u)*512u
            +(r%32u)*16u+(r%128u)/32u*4u+c%4u;
    }
    if desc.swizzle==2u {
        return (r/32u*((desc.columns+7u)/8u)+c/8u)*256u
            +(c%4u)*64u+(r%16u)*4u+(c%8u)/4u*2u+(r%32u)/16u;
    }
    return r*desc.columns+c;
}

fn decode(word:u32,index:u32,factor:u32,desc:Operand)->f32 {
    var value=0.0;
    if desc.encoding==2u {
        let v=(word>>((index%8u)*4u)) & 15u;
        let lut=array<f32,8>(0.,0.5,1.,1.5,2.,3.,4.,6.);
        value=select(1.,-1.,v>=8u)*lut[v & 7u];
    } else {
        value=fp8((word>>((index%4u)*8u)) & 255u,desc.encoding);
    }
    if desc.scale_encoding==0u {return value*bitcast<f32>(factor)*desc.multiplier;}
    if desc.scale_encoding==2u {return value*fp8(factor,0u)*desc.multiplier;}
    if factor==255u {return bitcast<f32>(0x7fc00000u);}
    if factor==0u {return (value*0.5)*bitcast<f32>(0x00800000u)*desc.multiplier;}
    return value*bitcast<f32>(factor<<23u)*desc.multiplier;
}

@compute @workgroup_size(128)
fn decode_matrix(@builtin(global_invocation_id) id:vec3u) {
    let i=id.x+65535u*128u*id.y;
    if i>=p.m*p.n {return;}
    let r=i/p.n;
    let c=i%p.n;
    let offset=select(i,c*p.m+r,p.a.transposed!=0u);
    let si=scale_at(p.a,select(c,r,p.k!=0u),select(r,c,p.k!=0u));
    out[i]=decode(a[offset/select(4u,8u,p.a.encoding==2u)],offset,scale_a[si],p.a);
}

// Each workgroup decodes two tiles into shared memory. No full-size F32
// expansion or intermediate addition buffer is needed.
var<workgroup> tile_a: array<f32,256>;
var<workgroup> tile_b: array<f32,256>;
@compute @workgroup_size(16,16)
fn scaled_gemm(@builtin(workgroup_id) group:vec3u,@builtin(local_invocation_id) t:vec3u) {
    let tile=group.x+group.y*65535u;
    let cols=(p.n+15u)/16u;
    let r=tile/cols*16u+t.y;
    let c=tile%cols*16u+t.x;
    let slot=t.y*16u+t.x;
    var sum=0.0;
    if p.alpha!=0. {
        for (var start=p.k_start; start<p.k_end; start+=16u) {
            let ak=start+t.x;
            let bk=start+t.y;
            var av=0.0;
            var bv=0.0;
            if r<p.m && ak<p.k_end {
                let ai=select(r*p.k+ak,ak*p.m+r,p.a.transposed!=0u);
                av=decode(a[ai/select(4u,8u,p.a.encoding==2u)],ai,scale_a[scale_at(p.a,r,ak)],p.a);
            }
            if c<p.n && bk<p.k_end {
                let bi=select(bk*p.n+c,c*p.k+bk,p.b.transposed!=0u);
                bv=decode(b[bi/select(4u,8u,p.b.encoding==2u)],bi,scale_b[scale_at(p.b,c,bk)],p.b);
            }
            tile_a[slot]=av;
            tile_b[slot]=bv;
            workgroupBarrier();
            for (var j=0u;j<16u;j++) {
                sum+=tile_a[16u*t.y+j]*tile_b[16u*j+t.x];
            }
            workgroupBarrier();
        }
        sum*=p.alpha;
    }
    if r<p.m && c<p.n {
        let pos=r*p.n+c;
        if p.add==1u {sum+=addend[c];}
        if p.add==2u && p.beta!=0. {sum+=p.beta*addend[pos];}
        out[p.out_offset+pos]=rounded(sum,p.rounding);
    }
}
