//! Mamba-3 mixing on the F64 tape. The standalone layer and the public graph
//! functions share the same grouped angle integration and rotary layout.
use super::*;

#[derive(Debug, Clone)]
pub(super) enum Spec {
    Angles,
    Coefficients,
    Rotary(bool),
    Mixer(nn::Mamba3Config, Vec<String>),
}

impl Spec {
    pub(super) fn operation(self) -> Op<'static> {
        Op::Local(Box::new(local::Block {
            kind: local::Kind::Mamba(self),
            weights: vec![],
            dropout: None,
        }))
    }

    pub(super) fn layer(gpu: &Gpu, layer: &nn::Mamba3) -> Result<Op<'static>> {
        let params = layer.named_parameters();
        let weights = params
            .iter()
            .map(|(_, t)| gpu.upload_cable_f64(t))
            .collect::<Result<Vec<_>>>()?;
        let names = params.into_iter().map(|(name, _)| name).collect();
        let kind = local::Kind::Mamba(Self::Mixer(layer.config(), names));
        Ok(Op::Local(Box::new(local::Block {
            kind,
            weights,
            dropout: None,
        })))
    }

    pub(super) fn expand(&self, p: &mut Model64, inputs: &mut Vec<V>) -> Result<usize> {
        p.inputs = inputs.len();
        match self {
            Self::Angles => {
                let (&[b, t, g, f], &[bb, tt, h]) = (inputs[0].shape(), inputs[1].shape()) else {
                    return Err(invalid(
                        "Mamba-3 expects angles [B,T,G,F] and steps [B,T,H]",
                    ));
                };
                if (b, t) != (bb, tt)
                    || g == 0
                    || !h.is_multiple_of(g)
                    || inputs.get(2).is_some_and(|a| a.shape() != [b, h, f])
                {
                    return Err(invalid("incompatible Mamba-3 angles, groups or prior"));
                }
                angles(p, 0, 1, (inputs.len() == 3).then_some(2), [b, t, g, h, f])
            }
            Self::Coefficients => {
                if inputs.iter().any(|t| t.shape() != inputs[0].shape()) {
                    return Err(invalid(
                        "Mamba-3 ADT, DT and trap logits must have equal shapes",
                    ));
                }
                let parts = coefficients(p, 0, 1, 2)?;
                let axis = inputs[0].shape().len();
                let mut out = p.one(parts[0], Op::Unsqueeze(-1))?;
                for &part in &parts[1..] {
                    let v = p.one(part, Op::Unsqueeze(-1))?;
                    out = p.two(out, v, Op::Concat(axis))?;
                }
                Ok(out)
            }
            Self::Rotary(mimo) => {
                let (&[b, t, h, r, n], &[bb, tt, hh, f]) = (inputs[0].shape(), inputs[1].shape())
                else {
                    return Err(invalid("Mamba-3 rotary expects [B,T,H,R,N] and [B,T,H,F]"));
                };
                if (b, t, h) != (bb, tt, hh) || n % 2 != 0 || f == 0 || f > n / 2 {
                    return Err(invalid("invalid Mamba-3 rotary shape"));
                }
                let trig = trigonometry(p, 1)?;
                rotate(p, 0, trig, [b, t, h, r, n, f], *mimo)
            }
            Self::Mixer(cfg, names) => mixer(p, inputs, cfg, names),
        }
    }
}

fn angles(
    p: &mut Model64,
    raw: usize,
    dt: usize,
    prior: Option<usize>,
    [b, t, g, h, f]: [usize; 5],
) -> Result<usize> {
    let omega = p.one(raw, Op::Point(2, 0., 0.))?;
    let omega = p.one(omega, Op::Unsqueeze(3))?;
    let dt = p.reshape(dt, &[b, t, g, h / g, 1])?;
    let delta = p.two(omega, dt, Op::Binary(10))?;
    let delta = p.reshape(delta, &[b, t, h, f])?;
    let mut delta = p.one(delta, Op::Point(4, std::f64::consts::PI, 0.))?;
    if let Some(prior) = prior {
        let first = p.one(prior, Op::Unsqueeze(1))?;
        delta = p.two(first, delta, Op::Concat(1))?;
    }
    let sum = p.one(delta, rows::Row::lower(7, 1, true, 0))?;
    if prior.is_some() {
        p.one(sum, Op::Narrow(1, 1, t))
    } else {
        Ok(sum)
    }
}

fn coefficients(p: &mut Model64, adt: usize, dt: usize, trap: usize) -> Result<[usize; 3]> {
    let alpha = p.one(adt, Op::Point(6, 0., 0.))?;
    let gate = p.one(trap, Op::Point(1, 0., 0.))?;
    let prev = p.one(gate, Op::Point(4, -1., 1.))?;
    let prev = p.two(prev, dt, Op::Binary(10))?;
    let beta = p.two(prev, alpha, Op::Binary(10))?;
    let gamma = p.two(gate, dt, Op::Binary(10))?;
    Ok([alpha, beta, gamma])
}

fn trigonometry(p: &mut Model64, angles: usize) -> Result<[usize; 2]> {
    let a = p.one(angles, Op::Unsqueeze(3))?;
    Ok([
        p.one(a, Op::Point(161, 0., 0.))?,
        p.one(a, Op::Point(160, 0., 0.))?,
    ])
}

fn rotate(
    p: &mut Model64,
    x: usize,
    [cos, sin]: [usize; 2],
    [b, t, h, r, n, f]: [usize; 6],
    mimo: bool,
) -> Result<usize> {
    let width = n / 2;
    let (pair, feature, shape) = if mimo {
        (4, 5, [b, t, h, r, 2, width])
    } else {
        (5, 4, [b, t, h, r, width, 2])
    };
    let x = p.reshape(x, &shape)?;
    let prefix = if f == width {
        x
    } else {
        p.one(x, Op::Narrow(feature, 0, f))?
    };
    let a = p.one(prefix, Op::Select(pair as isize, 0))?;
    let b1 = p.one(prefix, Op::Select(pair as isize, 1))?;
    let ac = p.two(a, cos, Op::Binary(10))?;
    let bs = p.two(b1, sin, Op::Binary(10))?;
    let real = p.two(ac, bs, Op::Binary(9))?;
    let bc = p.two(b1, cos, Op::Binary(10))?;
    let asine = p.two(a, sin, Op::Binary(10))?;
    let imag = p.two(bc, asine, Op::Binary(8))?;
    let left = p.one(real, Op::Unsqueeze(pair as isize))?;
    let right = p.one(imag, Op::Unsqueeze(pair as isize))?;
    let mut out = p.two(left, right, Op::Concat(pair))?;
    if f < width {
        let tail = p.one(x, Op::Narrow(feature, f, width - f))?;
        out = p.two(out, tail, Op::Concat(feature))?;
    }
    p.reshape(out, &[b, t, h, r, n])
}

fn normalize(p: &mut Model64, x: usize) -> Result<usize> {
    let squares = p.one(x, Op::Point(5, 0., 0.))?;
    let rms = p.one(squares, Op::Reduce(-1, true, true))?;
    let stabilized = p.one(rms, Op::Point(4, 1., 1e-5))?;
    let inv = p.one(stabilized, Op::Point(114, 0., 0.))?;
    p.two(x, inv, Op::Binary(10))
}

fn mixer(
    p: &mut Model64,
    inputs: &mut Vec<V>,
    cfg: &nn::Mamba3Config,
    names: &[String],
) -> Result<usize> {
    let &[b, t, d] = inputs[0].shape() else {
        return Err(invalid("Mamba-3 expects [B,T,D]"));
    };
    if d != cfg.d_model || b == 0 || t == 0 {
        return Err(invalid("invalid Mamba-3 input dimensions"));
    }
    let inner = d * cfg.expand;
    let (n, g, width) = (cfg.d_state, cfg.ngroups, cfg.headdim);
    let (h, r) = (inner / width, cfg.mimo_rank.unwrap_or(1));
    let mimo = cfg.mimo_rank.is_some();
    let f = if cfg.rope_fraction == 1. {
        n / 2
    } else {
        n / 4
    };
    let bc = r * g * n;
    let weight = |name: &str| {
        names
            .iter()
            .position(|k| k == name)
            .map(|i| i + 1)
            .ok_or_else(|| invalid("missing Mamba-3 parameter"))
    };
    let zero = inputs.len();
    inputs.push(V::allocate(&p.gpu, &[b, h, width, n])?);
    p.inputs = inputs.len();
    let wi = p.one(weight("in_proj.weight")?, Op::Transpose(0, 1))?;
    let projected = p.two(0, wi, Op::Matrix)?;
    let mut parts = [0; 8];
    let mut offset = 0;
    for (part, len) in parts.iter_mut().zip([inner, inner, bc, bc, h, h, h, f]) {
        *part = p.one(projected, Op::Narrow(2, offset, len))?;
        offset += len;
    }
    let [z, v, key, query, delta, decay, trap, angle] = parts;
    let delta = p.two(delta, weight("dt_bias")?, Op::Binary(8))?;
    let dt = p.one(delta, Op::Point(79, 1., 20.))?;
    let decay = p.one(decay, Op::Point(173, 0., 0.))?;
    let decay = p.one(decay, Op::Point(126, cfg.a_floor, f64::INFINITY))?;
    let decay = p.one(decay, Op::Point(4, -1., 0.))?;
    let adt = p.two(decay, dt, Op::Binary(10))?;
    let factors = coefficients(p, adt, dt, trap)?;
    let angle = p.one(angle, Op::Unsqueeze(2))?;
    let theta = angles(p, angle, dt, None, [b, t, 1, h, f])?;
    let trig = trigonometry(p, theta)?;
    let mut project = |x, norm: &str, bias: &str| {
        let x = p.reshape(x, &[b, t, r, g, n])?;
        let x = normalize(p, x)?;
        let x = p.two(x, weight(norm)?, Op::Binary(10))?;
        let x = p.one(x, Op::Transpose(2, 3))?;
        let x = p.one(x, Op::Unsqueeze(3))?;
        let x = p.one(x, Op::Shape(F::Expand(vec![b, t, g, h / g, r, n])))?;
        let x = p.reshape(x, &[b, t, h, r, n])?;
        let x = p.two(x, weight(bias)?, Op::Binary(8))?;
        rotate(p, x, trig, [b, t, h, r, n, f], mimo)
    };
    let k = project(key, "B_norm.weight", "B_bias")?;
    let q = project(query, "C_norm.weight", "C_bias")?;
    let expand = |p: &mut Model64, x, name: &str| {
        let x = p.reshape(x, &[b, t, h, 1, width])?;
        if mimo {
            p.two(x, weight(name)?, Op::Binary(10))
        } else {
            Ok(x)
        }
    };
    let v = expand(p, v, "mimo_x")?;
    let y = scan(p, [q, k, v], factors, zero, [b, t, h])?;
    let skip = p.reshape(weight("D")?, &[h, 1, 1])?;
    let skip = p.two(v, skip, Op::Binary(10))?;
    let mut y = p.two(y, skip, Op::Binary(8))?;
    if cfg.outproj_norm {
        let norm = p.reshape(weight("norm.weight")?, &[h, 1, width])?;
        let x = normalize(p, y)?;
        y = p.two(x, norm, Op::Binary(10))?;
    }
    let z = expand(p, z, "mimo_z")?;
    let gate = p.one(z, Op::Point(3, 0., 0.))?;
    y = p.two(y, gate, Op::Binary(10))?;
    if mimo {
        y = p.two(y, weight("mimo_o")?, Op::Binary(10))?;
        y = p.one(y, Op::Reduce(3, false, false))?;
    }
    let y = p.reshape(y, &[b, t, inner])?;
    let wo = p.one(weight("out_proj.weight")?, Op::Transpose(0, 1))?;
    p.two(y, wo, Op::Matrix)
}

fn scan(
    p: &mut Model64,
    [q, k, v]: [usize; 3],
    mut factors: [usize; 3],
    zero: usize,
    [b, t, h]: [usize; 3],
) -> Result<usize> {
    // Use private time-major views. Each frame owns disjoint adjoint ranges,
    // while the original projected V also feeds the skip branch.
    let q = p.one(q, Op::Transpose(0, 1))?;
    let k = p.one(k, Op::Transpose(0, 1))?;
    let v = p.one(v, Op::Transpose(0, 1))?;
    for f in &mut factors {
        let view = p.reshape(*f, &[b, t, h, 1, 1])?;
        *f = p.one(view, Op::Transpose(0, 1))?;
    }
    let mut state = zero;
    let mut prev = zero;
    let mut frames = Vec::with_capacity(t);
    for i in 0..t {
        let frame = Op::Select(0, i as isize);
        let q = p.one(q, frame.clone())?;
        let k = p.one(k, frame.clone())?;
        let v = p.one(v, frame.clone())?;
        let vt = p.one(v, Op::Transpose(2, 3))?;
        let kv = p.two(vt, k, Op::Matrix)?;
        let alpha = p.one(factors[0], frame.clone())?;
        let beta = p.one(factors[1], frame.clone())?;
        let gamma = p.one(factors[2], frame)?;
        let old = p.two(state, alpha, Op::Binary(10))?;
        let left = p.two(prev, beta, Op::Binary(10))?;
        let right = p.two(kv, gamma, Op::Binary(10))?;
        let history = p.two(old, left, Op::Binary(8))?;
        state = p.two(history, right, Op::Binary(8))?;
        let st = p.one(state, Op::Transpose(2, 3))?;
        frames.push(p.two(q, st, Op::Matrix)?);
        prev = kv;
    }
    p.streams = p.inputs + p.steps.len();
    let y = p.one(frames[0], Op::Stack(frames))?;
    p.one(y, Op::Transpose(0, 1))
}
