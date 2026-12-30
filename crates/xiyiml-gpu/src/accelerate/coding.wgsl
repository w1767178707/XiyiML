struct Params {
    work: vec4u,
    val: vec4f,
    dims: array<vec4u,2>, left: array<vec4u,2>, right: array<vec4u,2>
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage,read> x: array<f32>;
@group(0) @binding(2) var<storage,read> param: array<f32>;
@group(0) @binding(3) var<storage,read_write> dst: array<f32>;
@group(0) @binding(4) var<storage,read> aux: array<f32>;
@group(0) @binding(5) var<storage,read> grad: array<f32>;
@group(0) @binding(6) var<storage,read_write> dw: array<f32>;

fn flat(id:vec3u)->u32 {
    return id.x + id.y * 65535u * 128u;
}

@compute @workgroup_size(128)
fn quant(@builtin(global_invocation_id) id:vec3u) {
    let i = flat(id);
    if i >= p.work.x {return;}
    var left = i;
    var right = i;
    if p.work.z != 0u {
        var index = i;
        left = 0u;
        right = 0u;
        for (var j=0u; j<p.work.z; j++) {
            let size = p.dims[j/4u][j%4u];
            let k = index%size;
            left += k * p.left[j/4u][j%4u];
            right += k * p.right[j/4u][j%4u];
            index /= size;
        }
    }
    if p.work.w == 2u {
        dst[i] = round(x[left] / p.val.x) * p.val.x;
        return;
    }
    let v = round(x[left]*p.val.x)/p.val.x;
    dst[i] = select(v*param[right]+aux[right],v,p.work.w != 0u);
}

fn tune(i:u32, k:u32)->vec2f {
    let j = (i/p.work.z%p.work.y)*p.work.w+k;
    let sigma = sqrt(aux[j]);
    let z = (x[i]-param[j])/sigma;
    let response = exp(-0.5*z*z);
    let t = (1.-response)*p.val.x;
    let silent = t>=p.val.x;
    return vec2f(select(t,bitcast<f32>(0x7f800000u),silent),
                 select(p.val.x*response*z/sigma,0.,silent));
}

@compute @workgroup_size(128)
fn tuning(@builtin(global_invocation_id) id:vec3u) {
    let i = flat(id);
    if i>=p.work.x {return;}
    dst[i] = tune(i/p.work.w,i%p.work.w).x;
}

@compute @workgroup_size(128)
fn tuning_grad(@builtin(global_invocation_id) id:vec3u) {
    let i = flat(id);
    if i>=p.work.x {return;}
    var sum = 0.;
    for (var k=0u;k<p.work.w;k++) {
        sum += grad[i*p.work.w+k]*tune(i,k).y;
    }
    dst[i]=sum;
}

// One thread owns a full trajectory. Address all layouts directly.
fn base_index(i:u32)->u32 {
    return (i/p.work.z)*p.work.y*p.work.z+i%p.work.z;
}

@compute @workgroup_size(128)
fn dsr(@builtin(global_invocation_id) id:vec3u) {
    let i = flat(id);
    if i>=p.work.x {return;}
    let rate = (p.work.w&1u)!=0u;
    let lif = (p.work.w&2u)!=0u;
    let threshold = max(param[0],p.val.y);
    let fire = threshold*p.val.x;
    let amp = threshold/p.val.w;
    let decay = bitcast<vec4f>(p.dims[0]);
    var v = 0.;
    var sum = 0.;
    for (var t=0u;t<p.work.y;t++) {
        let j = base_index(i)+p.work.z*t;
        let h = select(v+x[j],v*decay.x+x[j]*decay.y,lif);
        let fired = h>=fire;
        v = select(h,h-threshold,fired);
        let valid = abs(h)<=bitcast<f32>(0x7f7fffffu) && fire>0.;
        let value = select(bitcast<f32>(0x7fc00000u),select(0.,amp,fired),valid);
        if rate {sum+=value;} else {dst[j]=value;}
    }
    if rate {dst[i]=sum/f32(p.work.y);}
}

@compute @workgroup_size(128)
fn dsr_grad(@builtin(global_invocation_id) id:vec3u) {
    let i = flat(id);
    if i>=p.work.x {return;}
    let rate = (p.work.w&1u)!=0u;
    let lif = (p.work.w&2u)!=0u;
    let raw = param[0];
    let limit = max(raw,p.val.y)/p.val.w*p.val.z;
    let constants = bitcast<vec4f>(p.dims[0]);
    var accum = 0.;
    var coded = 0.;
    for (var t=0u;t<p.work.y;t++) {
        let j = base_index(i)+p.work.z*t;
        accum += x[j]*aux[t];
        if !rate {coded+=grad[j]*aux[t];}
    }
    if rate {coded=grad[i]/f32(p.work.y);} else {coded/=constants.w;}
    let r = accum/constants.w;
    let in_range = select(r>=0. && r<=limit,r>0. && r<limit,lif);
    let dx = select(0.,coded/p.val.z,in_range);
    dw[i] = select(0.,coded*constants.z,r>limit && raw>=p.val.y);
    for (var t=0u;t<p.work.y;t++) {
        dst[base_index(i)+p.work.z*t]=dx;
    }
}
