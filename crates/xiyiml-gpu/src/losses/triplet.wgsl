struct Params {n:u32, swap:u32, pad0:vec2u, pad1:vec2u, margin:Real, factor:Real}
@group(0) @binding(0) var<uniform> p:Params;
@group(0) @binding(1) var<storage,read> ap:array<Real>;
@group(0) @binding(2) var<storage,read> an:array<Real>;
@group(0) @binding(3) var<storage,read> pn:array<Real>;
@group(0) @binding(4) var<storage,read_write> values:array<Real>;
@group(0) @binding(5) var<storage,read_write> dap:array<Real>;
@group(0) @binding(6) var<storage,read_write> dan:array<Real>;
@group(0) @binding(7) var<storage,read_write> dpn:array<Real>;

@compute @workgroup_size(256)
fn loss(@builtin(workgroup_id) id:vec3u,@builtin(local_invocation_index) lane:u32){
    let i=(id.x+65535u*id.y)*256u+lane;
    if i>=p.n {return;}
    var neg=an[i];
    var ratio:Real=0.0;
    if p.swap!=0u {
        neg=min(an[i],pn[i]);
        ratio=Real(pn[i]<an[i]);
        if pn[i]==an[i] {ratio=0.5;}
    }
    let z=p.margin+ap[i]-neg;
    var g=select(0.0,p.factor,z>0.0);
    values[i]=max(0.0,z);
    if ap[i]<0.0 || neg<0.0 {
        g=Real(bitcast<f32>(0x7fc00000u));
        values[i]=g;
    }
    dap[i]=g;
    dan[i]=g*(ratio-1.0);
    dpn[i]=-g*ratio;
}
