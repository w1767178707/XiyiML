struct Adam {
    lr: f32, beta1: f32, beta2: f32, eps: f32,
    corr1: f32, corr2: f32, decay: f32, decoupled: u32,
    amsgrad: u32, one_minus_beta1: f32, one_minus_beta2: f32, pad: u32,
}
@group(0) @binding(0) var<uniform> cfg: Adam;
@group(0) @binding(1) var<storage, read> grad: array<f32>;
@group(0) @binding(2) var<storage, read_write> values: array<f32>;
@group(0) @binding(3) var<storage, read_write> first: array<f32>;
@group(0) @binding(4) var<storage, read_write> second: array<f32>;
@group(0) @binding(5) var<storage, read_write> maxima: array<f32>;

@compute @workgroup_size(256)
fn adam(@builtin(global_invocation_id) id: vec3u) {
    let i = id.x + id.y * 65535u * 256u;
    if i >= arrayLength(&values) { return; }
    let w = values[i];
    let g = select(grad[i] + cfg.decay*w, grad[i], cfg.decoupled != 0u);
    let m = cfg.beta1*first[i] + cfg.one_minus_beta1*g;
    var v = cfg.beta2*second[i] + cfg.one_minus_beta2*g*g;
    first[i] = m;
    second[i] = v;
    if cfg.amsgrad != 0u {
        v = max(maxima[i],v);
        maxima[i] = v;
    }
    let base = select(w,w*(1.0 - cfg.lr*cfg.decay),cfg.decoupled != 0u);
    values[i] = base - cfg.lr*(m / cfg.corr1)/(sqrt(v / cfg.corr2)+cfg.eps);
}
