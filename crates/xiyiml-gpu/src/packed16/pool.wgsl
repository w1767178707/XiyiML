// The same window bounds, winners, divisors and inverse windows as F32.
// Only storage conversion and assignment differ. Each lane owns a full word.
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@group(0) @binding(3) var<storage, read> dy: array<u32>;
@group(0) @binding(4) var<storage, read> aux: array<u32>;

fn unpack_pool(word:u32, i:u32)->f32 {
    if p.format==1u {return unpack2x16float(word)[i%2u];}
    return bitcast<f32>((word>>(16u*(i%2u)))<<16u);
}
fn pool_input(i:u32)->f32 {return unpack_pool(src[i/2u],i);}
fn pool_seed(i:u32)->f32 {return unpack_pool(dy[i/2u],i);}
fn pack_pool(v:vec2f)->u32 {
    let x=rounded(v.x,p.format);
    let y=rounded(v.y,p.format);
    if p.format==1u {return pack2x16float(vec2f(x,y));}
    return (bitcast<u32>(x)>>16u) | (bitcast<u32>(y)&0xffff0000u);
}

@compute @workgroup_size(128)
fn pool16_forward(@builtin(global_invocation_id) t:vec3u){
    let word=t.x+t.y*65535u*128u;
    let i=2u*word;
    if i>=p.count {return;}
    var v=vec2f(bitcast<f32>(pool_value(i,false)),0.);
    if i+1u<p.count {v.y=bitcast<f32>(pool_value(i+1u,false));}
    dst[word]=pack_pool(v);
}

@compute @workgroup_size(128)
fn pool16_cache(@builtin(global_invocation_id) t:vec3u){
    let i=t.x+t.y*65535u*128u;
    if i/product(p.output)<p.planes {dst[i]=pool_value(i,true);}
}

@compute @workgroup_size(128)
fn pool16_reverse(@builtin(global_invocation_id) t:vec3u){
    let word=t.x+t.y*65535u*128u;
    let i=2u*word;
    if i>=p.count {return;}
    var v=vec2f(pool_gradient(i),0.);
    if i+1u<p.count {v.y=pool_gradient(i+1u);}
    dst[word]=pack_pool(v);
}

// Stochastic intervals use the same F32 samples as the ordinary GPU graph.
// Each window records a plane-local u32 winner, even for a tied maximum.
@group(0) @binding(4) var<storage, read_write> selected: array<u32>;
fn pool_sample(i:u32)->f32 {return bitcast<f32>(dy[i]);}
fn fractional_value16(i:u32)->f32 {
    let plane=i/product(p.output);
    let best=fractional_winner(i,plane);
    selected[i]=best-plane*product(p.input);
    return pool_input(best);
}
@compute @workgroup_size(128)
fn fractional16_forward(@builtin(global_invocation_id) t:vec3u){
    let word=t.x+t.y*65535u*128u;
    let i=2u*word;
    if i>=p.count {return;}
    var v=vec2f(fractional_value16(i),0.);
    if i+1u<p.count {v.y=fractional_value16(i+1u);}
    dst[word]=pack_pool(v);
}
@compute @workgroup_size(128)
fn fractional16_reverse(@builtin(global_invocation_id) t:vec3u){
    let word=t.x+t.y*65535u*128u;
    let i=2u*word;
    if i>=p.count {return;}
    var v=vec2f(fractional_gradient(i),0.);
    if i+1u<p.count {v.y=fractional_gradient(i+1u);}
    dst[word]=pack_pool(v);
}
