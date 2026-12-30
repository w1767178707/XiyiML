// The previous slot may be absent on the first update. A single dispatch
// computes the candidate parameter and the packed rows of its next history.
struct Config {
    count: u32, first: u32, kind: u32, flags: u32,
    rate: Real, decay: Real, momentum: Real, coefficient: Real,
    eps: Real, correct1: Real, correct2: Real, padding: Real,
}
@group(0) @binding(0) var<uniform> cfg: Config;
@group(0) @binding(1) var<storage,read> weight: array<Real>;
@group(0) @binding(2) var<storage,read> grad: array<Real>;
@group(0) @binding(3) var<storage,read> history: array<Real>;
@group(0) @binding(4) var<storage,read_write> output: array<Real>;
@group(0) @binding(5) var<storage,read_write> next: array<Real>;

fn prev(i: u32) -> Real {
    if cfg.first == 1u { return 0.; }
    return history[i];
}

@compute @workgroup_size(128)
fn optimizer_step(@builtin(global_invocation_id) id:vec3u) {
    let i = id.x + id.y * 65535u * 128u;
    let n = cfg.count;
    if i >= n { return; }
    let w = weight[i];
    let mu = cfg.momentum;
    let k = cfg.coefficient;
    let lr = cfg.rate;
    let eps = cfg.eps;
    let g = grad[i] + cfg.decay * w;
    switch cfg.kind {
        case 0u: { // SGD
            var v = g;
            if cfg.first == 0u && mu != 0.0 {
                v = mu * history[i] + (1.0 - k) * g;
            }
            next[i] = v;
            let delta = select(v, g + mu * v, cfg.flags != 0u);
            output[i] = w - lr * delta;
        }
        case 1u: { // Adam, AdamW, AMSGrad
            let decoupled = (cfg.flags & 1u) != 0u;
            let d = select(g, grad[i], decoupled);
            let base = select(w, w * (1. - lr * cfg.decay), decoupled);
            let m = mu * prev(i) + (1. - mu) * d;
            let v = k * prev(i+n) + (1. - k) * d * d;
            next[i] = m;
            next[i+n] = v;
            var variance = v;
            if (cfg.flags & 2u) != 0u {
                variance = max(prev(i+2u*n), v);
                next[i+2u*n] = variance;
            }
            output[i] = base - lr * (m / cfg.correct1) / (sqrt(variance / cfg.correct2) + eps);
        }
        case 2u: { // RMSprop
            let square = k * prev(i) + (1. - k) * g * g;
            next[i] = square;
            var variance = square;
            if cfg.flags != 0u {
                let mean = k * prev(i+2u*n) + (1. - k) * g;
                variance -= mean * mean;
                next[i+2u*n] = mean;
            }
            var delta = g / (sqrt(max(variance, 0.)) + eps);
            var velocity = prev(i+n);
            if mu != 0. {
                velocity = mu * velocity + delta;
                delta = velocity;
            }
            next[i+n] = velocity;
            output[i] = w - lr * delta;
        }
        case 3u: { // Adagrad, incorporating step decay in cfg.rate
            let initial = select(prev(i), k, cfg.first == 1u);
            let square = initial + g * g;
            next[i] = square;
            output[i] = w - lr * g / (sqrt(square) + eps);
        }
        case 4u: { // Adadelta
            let square = k * prev(i) + (1. - k) * g * g;
            let delta = sqrt((prev(i+n) + eps) / (square + eps)) * g;
            next[i] = square;
            next[i+n] = k * prev(i+n) + (1. - k) * delta * delta;
            output[i] = w - lr * delta;
        }
        default: { // Adamax
            let m = mu * prev(i) + (1. - mu) * g;
            let v = max(k * prev(i+n), abs(g) + eps);
            next[i] = m;
            next[i+n] = v;
            output[i] = w - lr * m / cfg.correct1 / v;
        }
    }
}
