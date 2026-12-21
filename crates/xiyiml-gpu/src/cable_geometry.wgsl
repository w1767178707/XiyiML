// Rebuild only the geometry-dependent part of the tree once per model call.
// The solver binds the resulting buffer in place of the fixed topology.
struct Params {
    header: vec4u, config: vec4u, membrane: vec4f, rates: vec4f, initial: vec4f, options: vec4u,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> original: array<Word>;
@group(0) @binding(2) var<storage, read> gain: array<Io>;
@group(0) @binding(3) var<storage, read_write> effective: array<Word>;

fn half_resistance(base: u32, i: u32) -> Real {
    let r = decode_real(original[base+i]);
    if r==0.0 { return 0.0; }
    return r*real_exp(Real(gain[3u*i+1u])-2.0*Real(gain[3u*i]));
}
@compute @workgroup_size(64)
fn build_geometry(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x+65535u*64u*gid.y;
    let n = p.header.z;
    let s = p.header.w;
    let base = 3u*n+7u*s;
    // An optional parallel schedule follows the mutable coefficients.
    let width = max(n,s);
    if i>=width { return; }
    for (var j=base+n+s+i; j<arrayLength(&original); j+=width) {
        effective[j] = original[j];
    }
    if i<n {
        let j = i*3u;
        let parent = original[j];
        let cylinder = decode_real(original[base+i])!=0.0;
        let area_gain = Real(gain[j])+select(Real(gain[j]),Real(gain[j+1u]),cylinder);
        let a = decode_real(original[j+1u])*real_exp(area_gain);
        var axial = decode_real(original[j+2u]);
        var share: Real = select(Real(-1.0),Real(0.0),cylinder);
        if index_of(parent)!=0xffffffffu {
            if cylinder {
                let rp = half_resistance(base,index_of(parent));
                let total = rp+half_resistance(base,i);
                share = rp/total;
                axial = 1e8/total;
            }
            axial *= real_exp(Real(gain[j+2u]));
        }
        effective[j] = parent;
        effective[j+1u] = encode_real(a);
        effective[j+2u] = encode_real(axial);
        effective[base+i] = encode_real(share);
    }
    if i<s {
        let k = 3u*n+7u*i;
        for(var j=0u;j<6u;j++){effective[k+j] = original[k+j];}
        let z = decode_real(original[base+n+i])*real_exp(-Real(gain[3u*n+i]));
        var q: Real;
        var slope: Real;
        if p.config.y==2u {
            q = z/(1.0+z);
            slope = -q/(1.0+z);
        } else {
            let decay = real_exp(-z);
            q = relax(R3(z),R3(decay)).x;
            slope = -z*decay;
        }
        effective[k+6u] = encode_real(q);
        effective[base+n+i] = encode_real(slope);
    }
}
