//! Mamba-3 mixer, using batch-first sequences and explicit per-stream state.
mod scan;
use super::{
    Linear, Module, checked_elements,
    functional::{RotaryLayout, rms_norm, rotary_embedding},
};
use crate::{DType, Error, Result, Tensor, func::FunctionalState, random::Rng};
pub use scan::mamba3_scan;

fn invalid(s: &str) -> Error {
    Error::InvalidArgument(format!("Mamba-3: {s}"))
}

/// Positive data-dependent decay magnitude with derivative one at the origin.
pub fn heavy_tail_activation(x: &Tensor) -> Result<Tensor> {
    if !x.dtype().is_floating() {
        return Err(invalid("activation requires floating input"));
    }
    let a = x.clone();
    let b = x.clone();
    Tensor::operation_with_graph(
        x.data()
            .into_iter()
            .map(|v| if v >= 0. { 1. + v } else { (1. - v).recip() })
            .collect(),
        x.shape(),
        vec![x.clone()],
        move |g| {
            Ok(vec![
                a.data()
                    .into_iter()
                    .zip(g)
                    .map(|(v, &d)| {
                        if v >= 0. {
                            d
                        } else {
                            d / ((1. - v) * (1. - v))
                        }
                    })
                    .collect(),
            ])
        },
        move |g| {
            let t = b.clamp(f64::NEG_INFINITY, 0.)?.neg()?.add_scalar(1.)?;
            Ok(vec![g.div(&t.square()?)?])
        },
    )
}

/// Integrate angular velocity `[B,T,H or 1,F]` using positive steps `[B,T,H]`.
pub fn mamba3_angles(raw: &Tensor, dt: &Tensor, prior: Option<&Tensor>) -> Result<Tensor> {
    let [b, t, h] = dt.shape()[..] else {
        return Err(invalid("expected [B,T,H] steps"));
    };
    let [bb, tt, hh, f] = raw.shape()[..] else {
        return Err(invalid("expected [B,T,H or 1,F] angles"));
    };
    if b != bb
        || t != tt
        || [b, t, h, f].contains(&0)
        || (hh != 1 && hh != h)
        || !dt.dtype().is_floating()
        || dt.dtype() != raw.dtype()
        || prior.is_some_and(|a| a.shape() != [b, h, f] || a.dtype() != raw.dtype())
    {
        return Err(invalid("incompatible angular state or input"));
    }
    checked_elements(&[b, t, h, f])?;
    let increments = raw
        .tanh()?
        .mul(&dt.unsqueeze(-1)?)?
        .scale(std::f64::consts::PI)?;
    match prior {
        Some(a) => Tensor::concat(&[a.unsqueeze(1)?, increments], 1)?
            .cumsum(1)?
            .narrow(1, 1, t),
        None => increments.cumsum(1),
    }
}

/// Alpha, beta and gamma for the exponential trapezoidal update.
/// The trap input is a logit, and adt is A multiplied by the step size.
pub fn mamba3_coefficients(adt: &Tensor, dt: &Tensor, trap: &Tensor) -> Result<Tensor> {
    if !dt.dtype().is_floating()
        || [adt, trap]
            .iter()
            .any(|x| x.dtype() != dt.dtype() || x.shape() != dt.shape())
    {
        return Err(invalid(
            "expected matching floating ADT, DT and trapezoid logits",
        ));
    }
    let alpha = adt.exp()?;
    let gate = trap.sigmoid()?;
    let beta = gate.neg()?.add_scalar(1.)?.mul(dt)?.mul(&alpha)?;
    let gamma = gate.mul(dt)?;
    Tensor::stack(&[alpha, beta, gamma], dt.ndim())
}

/// MIMO pairs channels in opposite halves, even when only half of them rotate.
pub fn mamba3_rotary(x: &Tensor, angles: &Tensor, mimo: bool) -> Result<Tensor> {
    let [b, t, h, _, n] = x.shape()[..] else {
        return Err(invalid("expected [B,T,H,R,N]"));
    };
    let [bb, tt, hh, f] = angles.shape()[..] else {
        return Err(invalid("expected [B,T,H,F] angles"));
    };
    if (b, t, h) != (bb, tt, hh)
        || n % 2 != 0
        || f == 0
        || f > n / 2
        || angles.dtype() != x.dtype()
        || !x.dtype().is_floating()
    {
        return Err(invalid("incompatible rotary dimensions"));
    }
    let a = angles.unsqueeze(3)?;
    if !mimo {
        return rotary_embedding(x, &a.cos()?, &a.sin()?, RotaryLayout::Interleaved);
    }
    let padded = if f == n / 2 {
        a
    } else {
        Tensor::concat(
            &[a, Tensor::full(&[b, t, h, 1, n / 2 - f], 0., x.dtype())?],
            4,
        )?
    };
    rotary_embedding(x, &padded.cos()?, &padded.sin()?, RotaryLayout::SplitHalf)
}

#[derive(Debug, Clone, Copy)]
pub struct Mamba3Config {
    pub d_model: usize,
    pub d_state: usize,
    pub expand: usize,
    pub headdim: usize,
    pub ngroups: usize,
    pub rope_fraction: f64,
    pub dt_min: f64,
    pub dt_max: f64,
    pub dt_init_floor: f64,
    pub a_floor: f64,
    pub outproj_norm: bool,
    /// None selects SISO. Some(rank) selects MIMO, including its split-half RoPE.
    pub mimo_rank: Option<usize>,
}

impl Mamba3Config {
    /// Choose the largest power-of-two head width up to 64 dividing the expanded width.
    pub fn new(d_model: usize) -> Self {
        Self {
            d_model,
            d_state: 128,
            expand: 2,
            headdim: 2 << d_model.trailing_zeros().min(5),
            ngroups: 1,
            rope_fraction: 0.5,
            dt_min: 0.001,
            dt_max: 0.1,
            dt_init_floor: 1e-4,
            a_floor: 1e-4,
            outproj_norm: false,
            mimo_rank: None,
        }
    }
    fn validate(self) -> Result<Layout> {
        let r = self.mimo_rank.unwrap_or(1);
        let (n, g, p) = (self.d_state, self.ngroups, self.headdim);
        if [self.d_model, self.expand, n, g, p, r].contains(&0)
            || !n.is_multiple_of(2)
            || !matches!(self.rope_fraction, 0.5 | 1.0)
            || [self.dt_min, self.dt_max, self.dt_init_floor, self.a_floor]
                .iter()
                .any(|q| !q.is_finite() || *q <= 0.)
            || self.dt_min > self.dt_max
        {
            return Err(invalid(
                "invalid dimensions, rotary fraction or decay configuration",
            ));
        }
        let inner = checked_elements(&[self.d_model, self.expand])?;
        let h = inner / p;
        let f = if self.rope_fraction == 0.5 {
            n / 4
        } else {
            n / 2
        };
        if f == 0 || !inner.is_multiple_of(p) || !h.is_multiple_of(g) {
            return Err(invalid(
                "inner width must divide into heads and groups and RoPE needs at least one pair",
            ));
        }
        let bc = checked_elements(&[r, g, n])?;
        checked_elements(&[h, r, n])?;
        checked_elements(&[h, r, p])?;
        let projection = 2 * inner + 2 * bc + 3 * h + f;
        checked_elements(&[projection, self.d_model])?;
        Ok(Layout {
            h,
            r,
            p,
            n,
            g,
            f,
            inner,
            bc,
            projection,
        })
    }
}
#[derive(Debug, Clone, Copy)]
struct Layout {
    h: usize,
    r: usize,
    p: usize,
    n: usize,
    g: usize,
    f: usize,
    inner: usize,
    bc: usize,
    projection: usize,
}

/// Cache shapes are `[B,H,F]`, `[B,H,P,N]`, `[B,H,R,N]`, `[B,H,P]`.
#[derive(Debug, Clone)]
pub struct Mamba3State {
    pub angle: Tensor,
    pub ssm: Tensor,
    pub key: Tensor,
    pub value: Tensor,
}
impl Mamba3State {
    pub fn detach(&self) -> Self {
        Self {
            angle: self.angle.detach(),
            ssm: self.ssm.detach(),
            key: self.key.detach(),
            value: self.value.detach(),
        }
    }
}

#[derive(Debug)]
pub struct Mamba3 {
    config: Mamba3Config,
    layout: Layout,
    in_proj: Linear,
    out_proj: Linear,
    weights: Vec<(&'static str, Tensor)>,
}

impl Mamba3 {
    pub fn new(config: Mamba3Config, rng: &mut Rng) -> Result<Self> {
        let layout = config.validate()?;
        let Layout {
            h,
            r,
            p,
            n,
            inner,
            projection,
            ..
        } = layout;
        let in_proj = Linear::new(config.d_model, projection, false, rng)?;
        let dt = (0..h)
            .map(|_| {
                let v = (config.dt_min.ln()
                    + rng.uniform() * (config.dt_max.ln() - config.dt_min.ln()))
                .exp()
                .max(config.dt_init_floor);
                v + (-(-v).exp_m1()).ln()
            })
            .collect();
        let mut weights = vec![("dt_bias", Tensor::parameter(dt, [h])?)];
        let mut param = |key, shape: &[usize], v| -> Result<()> {
            weights.push((
                key,
                Tensor::parameter(vec![v; checked_elements(shape)?], shape)?,
            ));
            Ok(())
        };
        param("B_bias", &[h, r, n], 1.)?;
        param("C_bias", &[h, r, n], 1.)?;
        param("B_norm.weight", &[n], 1.)?;
        param("C_norm.weight", &[n], 1.)?;
        if config.mimo_rank.is_some() {
            param("mimo_x", &[h, r, p], 1. / r as f64)?;
            param("mimo_z", &[h, r, p], 1.)?;
            param("mimo_o", &[h, r, p], 1. / r as f64)?;
        }
        param("D", &[h], 1.)?;
        if config.outproj_norm {
            param("norm.weight", &[inner], 1.)?;
        }
        let out_proj = Linear::new(inner, config.d_model, false, rng)?;
        Ok(Self {
            config,
            layout,
            in_proj,
            out_proj,
            weights,
        })
    }
    pub fn config(&self) -> Mamba3Config {
        self.config
    }
    pub fn initial_state(&self, batch: usize) -> Result<Mamba3State> {
        self.zeros(batch, self.in_proj.weight.dtype())
    }
    fn zeros(&self, b: usize, dtype: DType) -> Result<Mamba3State> {
        if b == 0 {
            return Err(invalid("empty batch"));
        }
        let Layout { h, r, p, n, f, .. } = self.layout;
        let zeros = |s: &[usize]| {
            checked_elements(s)?;
            Tensor::full(s, 0., dtype)
        };
        Ok(Mamba3State {
            angle: zeros(&[b, h, f])?,
            ssm: zeros(&[b, h, p, n])?,
            key: zeros(&[b, h, r, n])?,
            value: zeros(&[b, h, p])?,
        })
    }
    pub fn forward_sequence(
        &self,
        x: &Tensor,
        state: Option<&Mamba3State>,
    ) -> Result<(Tensor, Mamba3State)> {
        self.run(x, state, None)
    }
    /// Consume one `[B,D]` token. Use no_grad to keep cache memory bounded during inference.
    pub fn step(&self, x: &Tensor, state: Option<&Mamba3State>) -> Result<(Tensor, Mamba3State)> {
        if x.ndim() != 2 {
            return Err(invalid("step expects [B,D]"));
        }
        let (y, next) = self.forward_sequence(&x.unsqueeze(1)?, state)?;
        Ok((y.squeeze(Some(1))?, next))
    }
    /// Each pair of successive offsets delimits an independent sequence in `[tokens,D]`.
    pub fn forward_packed(
        &self,
        x: &Tensor,
        offsets: &[usize],
    ) -> Result<(Tensor, Vec<Mamba3State>)> {
        if x.ndim() != 2
            || offsets.len() < 2
            || offsets[0] != 0
            || offsets.last() != x.shape().first()
            || offsets.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(invalid(
                "packed offsets must strictly increase from zero to token count",
            ));
        }
        let mut ys = Vec::new();
        let mut states = Vec::new();
        for w in offsets.windows(2) {
            let (y, state) =
                self.forward_sequence(&x.narrow(0, w[0], w[1] - w[0])?.unsqueeze(0)?, None)?;
            ys.push(y.squeeze(Some(0))?);
            states.push(state);
        }
        Ok((Tensor::concat(&ys, 0)?, states))
    }

    fn run(
        &self,
        x: &Tensor,
        prior: Option<&Mamba3State>,
        external: Option<&FunctionalState<'_>>,
    ) -> Result<(Tensor, Mamba3State)> {
        let [b, t, d] = x.shape()[..] else {
            return Err(invalid("expected [B,T,D]"));
        };
        let Layout {
            h,
            r,
            p,
            n,
            g,
            f,
            inner,
            bc,
            projection,
        } = self.layout;
        let dtype = x.dtype();
        if b == 0
            || t == 0
            || d != self.config.d_model
            || !matches!(dtype, DType::F32 | DType::F64)
            || dtype != self.in_proj.weight.dtype()
        {
            return Err(invalid(
                "expected nonempty [B,T,d_model] matching model F32/F64 precision",
            ));
        }
        checked_elements(&[b, t, projection])?;
        checked_elements(&[b, t, h, r, n])?;
        checked_elements(&[b, t, h, r, p])?;
        checked_elements(&[b, h, p, n])?;
        if let Some(s) = prior
            && (s.angle.shape() != [b, h, f]
                || s.ssm.shape() != [b, h, p, n]
                || s.key.shape() != [b, h, r, n]
                || s.value.shape() != [b, h, p]
                || [&s.angle, &s.ssm, &s.key, &s.value]
                    .iter()
                    .any(|x| x.dtype() != dtype))
        {
            return Err(invalid("cache shape or dtype mismatch"));
        }
        if crate::amp::is_autocast_enabled() {
            return crate::amp::disabled(|| self.run(x, prior, external));
        }
        let param = |name: &str| -> Result<&Tensor> {
            match external {
                Some(state) => state.get(name),
                None => self
                    .weights
                    .iter()
                    .find(|w| w.0 == name)
                    .map(|w| &w.1)
                    .ok_or_else(|| invalid("missing mixer parameter")),
            }
        };
        let project = |layer: &Linear, key: &str, input: &Tensor| match external {
            Some(s) => layer.forward_with_state(input, &s.child(key)),
            None => layer.forward(input),
        };
        let proj = project(&self.in_proj, "in_proj", x)?;
        let parts = proj.split_with_sizes(&[inner, inner, bc, bc, h, h, h, f], -1)?;
        let [z, v, key, query, delta, decay, trap, angle] = parts.as_slice() else {
            unreachable!()
        };
        let dt = delta.add(param("dt_bias")?)?.softplus(1., 20.)?;
        let adt = heavy_tail_activation(decay)?
            .clamp(self.config.a_floor, f64::INFINITY)?
            .neg()?
            .mul(&dt)?;
        let coefficients = mamba3_coefficients(&adt, &dt, trap)?;
        let angles = mamba3_angles(&angle.unsqueeze(2)?, &dt, prior.map(|s| &s.angle))?;
        let mimo = self.config.mimo_rank.is_some();
        let rotate = |x: &Tensor, norm: &str, bias: &str| -> Result<Tensor> {
            let a = rms_norm(
                &x.reshape(&[b, t, r, g, n])?,
                &[n],
                Some(param(norm)?),
                Some(1e-5),
            )?;
            let a = a
                .transpose(2, 3)?
                .unsqueeze(3)?
                .expand(&[b, t, g, h / g, r, n])?
                .reshape(&[b, t, h, r, n])?;
            mamba3_rotary(&a.add(param(bias)?)?, &angles, mimo)
        };
        let k = rotate(key, "B_norm.weight", "B_bias")?;
        let q = rotate(query, "C_norm.weight", "C_bias")?;
        let expand = |x: &Tensor, name: &str| -> Result<Tensor> {
            let a = x.unsqueeze(-2)?;
            if mimo { a.mul(param(name)?) } else { Ok(a) }
        };
        let v = v.reshape(&[b, t, h, p])?;
        let projected = expand(&v, "mimo_x")?;
        let zero;
        let (initial, prev) = match prior {
            Some(s) => (
                &s.ssm,
                expand(&s.value, "mimo_x")?
                    .transpose(2, 3)?
                    .matmul(&s.key)?,
            ),
            None => {
                zero = Tensor::full(&[b, h, p, n], 0., dtype)?;
                (&zero, zero.clone())
            }
        };
        let (y, ssm) = mamba3_scan(&q, &k, &projected, &coefficients, initial, &prev)?;
        let mut y = y.add(&projected.mul(&param("D")?.reshape(&[h, 1, 1])?)?)?;
        if self.config.outproj_norm {
            y = rms_norm(&y, &[p], None, Some(1e-5))?
                .mul(&param("norm.weight")?.reshape(&[h, 1, p])?)?;
        }
        let gate = expand(&z.reshape(&[b, t, h, p])?, "mimo_z")?.silu()?;
        let y = y.mul(&gate)?;
        let y = if mimo {
            y.mul(param("mimo_o")?)?.sum_dim(3, false)?
        } else {
            y.squeeze(Some(3))?
        };
        let out = project(&self.out_proj, "out_proj", &y.reshape(&[b, t, inner])?)?;
        let last = |a: &Tensor| a.select(1, (t - 1) as isize).map(|s| s.copy());
        Ok((
            out,
            Mamba3State {
                angle: last(&angles)?,
                ssm,
                key: last(&k)?,
                value: last(&v)?,
            },
        ))
    }
}

impl Module for Mamba3 {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.forward_sequence(x, None)?.0)
    }
    fn forward_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
        Ok(self.run(x, None, Some(s))?.0)
    }
    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            ("in_proj".into(), &self.in_proj),
            ("out_proj".into(), &self.out_proj),
        ]
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![("in_proj.weight".into(), self.in_proj.weight.clone())];
        p.extend(self.weights.iter().map(|(k, v)| (k.to_string(), v.clone())));
        p.push(("out_proj.weight".into(), self.out_proj.weight.clone()));
        p
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters().into_iter().map(|p| p.1).collect()
    }
    fn reusable_inference_replica(&self) -> bool {
        true
    }
}
