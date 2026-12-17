mod packed;
use super::{scan::Scan, *};
pub use packed::GpuMamba3PackedVjp;
use xiyiml::nn::{Mamba3, Mamba3Config, Mamba3State, Module};

const DELTA_ACTIVATION: Activation = Activation::Softplus {
    beta: 1.,
    threshold: 20.,
};

#[derive(Clone, Debug)]
pub struct GpuMamba3State {
    pub angle: GpuTensor,
    pub ssm: GpuTensor,
    pub key: GpuTensor,
    pub value: GpuTensor,
}

impl GpuMamba3State {
    pub fn from_cpu(gpu: &Gpu, s: &Mamba3State) -> Result<Self> {
        Ok(Self {
            angle: gpu.upload(&s.angle)?,
            ssm: gpu.upload(&s.ssm)?,
            key: gpu.upload(&s.key)?,
            value: gpu.upload(&s.value)?,
        })
    }

    pub fn to_cpu(&self) -> Result<Mamba3State> {
        Ok(Mamba3State {
            angle: self.angle.to_cpu()?,
            ssm: self.ssm.to_cpu()?,
            key: self.key.to_cpu()?,
            value: self.value.to_cpu()?,
        })
    }
}

#[derive(Debug)]
pub struct GpuMamba3Vjp {
    pub output: GpuTensor,
    pub state: GpuMamba3State,
    pub grad_input: GpuTensor,
    pub grad_initial: GpuMamba3State,
    /// Matches Mamba3::named_parameters, including optional MIMO and output normalization.
    pub grad_parameters: Vec<GpuTensor>,
}

#[derive(Debug, Clone)]
pub struct GpuMamba3 {
    gpu: Gpu,
    config: Mamba3Config,
    params: Vec<GpuTensor>,
}

#[derive(Debug, Clone)]
pub(super) struct Tape {
    x: GpuTensor,
    initial: GpuMamba3State,
    z: GpuTensor,
    v: GpuTensor,
    key: GpuTensor,
    query: GpuTensor,
    delta: GpuTensor,
    decay: GpuTensor,
    trap: GpuTensor,
    omega: GpuTensor,
    dt: GpuTensor,
    magnitude: GpuTensor,
    adt: GpuTensor,
    theta: GpuTensor,
    b: GpuTensor,
    c: GpuTensor,
    projected: GpuTensor,
    scan: Scan,
    y: GpuTensor,
    norm: GpuTensor,
    gate: GpuTensor,
    mixed: GpuTensor,
}

fn prior_term(x: &GpuTensor, g: &GpuTensor) -> Result<GpuTensor> {
    let t = x.shape()[1];
    if t == 1 {
        return x.add(&g.reshape(x.shape())?);
    }
    let mut shape = x.shape().to_vec();
    shape[1] = 1;
    x.add(&g.reshape(&shape)?.narrow_vjp(1, t - 1, t)?)
}
fn last(x: &GpuTensor) -> Result<GpuTensor> {
    let mut shape = x.shape().to_vec();
    let t = shape.remove(1);
    x.narrow(1, t - 1, 1)?.reshape(&shape)
}
fn sum_tokens(x: &GpuTensor) -> Result<GpuTensor> {
    let dims = &x.shape()[2..];
    x.reshape(&[x.shape()[0] * x.shape()[1], dims.iter().product()])?
        .sum_dim(0, false)?
        .reshape(dims)
}

fn rms_vjp(x: &GpuTensor, u: &GpuTensor, g: &GpuTensor) -> Result<GpuTensor> {
    let inv = x.square()?.mean_dim(-1, true)?.affine(1., 1e-5)?.rsqrt()?;
    g.sub(&u.mul(&g.mul(u)?.mean_dim(-1, true)?)?)?.mul(&inv)
}

impl GpuMamba3 {
    pub fn from_cpu(gpu: &Gpu, layer: &Mamba3) -> Result<Self> {
        let config = layer.config();
        if !(config.a_floor as f32).is_finite() || config.a_floor as f32 <= 0. {
            return Err(invalid("Mamba3 a_floor must be a positive F32"));
        }
        let params = layer
            .parameters()
            .iter()
            .map(|w| gpu.upload(w))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            gpu: gpu.clone(),
            config,
            params,
        })
    }

    pub fn config(&self) -> Mamba3Config {
        self.config
    }
    pub fn parameters(&self) -> &[GpuTensor] {
        &self.params
    }
    fn heads(&self) -> usize {
        self.config.d_model * self.config.expand / self.config.headdim
    }
    fn rank(&self) -> usize {
        self.config.mimo_rank.unwrap_or(1)
    }
    fn freq(&self) -> usize {
        self.config.d_state
            / if self.config.rope_fraction == 0.5 {
                4
            } else {
                2
            }
    }
    fn skip(&self) -> usize {
        if self.config.mimo_rank.is_some() {
            9
        } else {
            6
        }
    }

    fn shapes(&self, b: usize) -> [Vec<usize>; 4] {
        let (h, r, n, p) = (
            self.heads(),
            self.rank(),
            self.config.d_state,
            self.config.headdim,
        );
        [
            vec![b, h, self.freq()],
            vec![b, h, p, n],
            vec![b, h, r, n],
            vec![b, h, p],
        ]
    }

    fn check(&self, state: &GpuMamba3State, b: usize) -> Result<()> {
        for (v, shape) in [&state.angle, &state.ssm, &state.key, &state.value]
            .into_iter()
            .zip(self.shapes(b))
        {
            self.gpu.check(v)?;
            if v.shape() != shape || v.tokens.is_some() {
                return Err(invalid("invalid Mamba3 state shape"));
            }
        }
        Ok(())
    }

    pub fn initial_state(&self, b: usize) -> Result<GpuMamba3State> {
        let [angle, ssm, key, value] = self.shapes(b);
        Ok(GpuMamba3State {
            angle: self.gpu.allocate(&angle)?,
            ssm: self.gpu.allocate(&ssm)?,
            key: self.gpu.allocate(&key)?,
            value: self.gpu.allocate(&value)?,
        })
    }

    pub fn forward(&self, x: &GpuTensor) -> Result<GpuTensor> {
        self.gpu.segment(|| Ok(self.pass(x, None, false)?.0))
    }

    pub fn forward_sequence(
        &self,
        x: &GpuTensor,
        initial: Option<&GpuMamba3State>,
    ) -> Result<(GpuTensor, GpuMamba3State)> {
        self.gpu.segment(|| {
            let (y, state, _) = self.pass(x, initial, false)?;
            Ok((y, state))
        })
    }

    pub fn step(
        &self,
        x: &GpuTensor,
        initial: Option<&GpuMamba3State>,
    ) -> Result<(GpuTensor, GpuMamba3State)> {
        let &[b, d] = x.shape() else {
            return Err(invalid("expected Mamba3 input [B,D]"));
        };
        let (y, state) = self.forward_sequence(&x.reshape(&[b, 1, d])?, initial)?;
        Ok((y.reshape(&[b, d])?, state))
    }

    fn expand(&self, x: &GpuTensor, index: usize) -> Result<GpuTensor> {
        let mut shape = x.shape().to_vec();
        shape.insert(shape.len() - 1, 1);
        let x = x.reshape(&shape)?;
        if self.config.mimo_rank.is_some() {
            x.mul(&self.params[index])
        } else {
            Ok(x)
        }
    }

    pub(super) fn pass(
        &self,
        x: &GpuTensor,
        prior: Option<&GpuMamba3State>,
        capture: bool,
    ) -> Result<(GpuTensor, GpuMamba3State, Tape)> {
        self.gpu.check(x)?;
        let &[batch, t, d] = x.shape() else {
            return Err(invalid("Mamba3 requires [B,T,D]"));
        };
        if d != self.config.d_model || x.tokens.is_some() {
            return Err(invalid("Mamba3 input feature mismatch"));
        }
        let (h, r, g, n, p, f) = (
            self.heads(),
            self.rank(),
            self.config.ngroups,
            self.config.d_state,
            self.config.headdim,
            self.freq(),
        );
        let (inner, bc, mimo) = (h * p, r * g * n, self.config.mimo_rank.is_some());
        let initial = if let Some(s) = prior {
            self.check(s, batch)?;
            s.clone()
        } else {
            self.initial_state(batch)?
        };
        let w = &self.params;
        let proj = x.linear(&w[0], None)?;
        let mut start = 0;
        let mut take = |width| {
            let result = proj.narrow(2, start, width);
            start += width;
            result
        };
        let z = take(inner)?.reshape(&[batch, t, h, p])?;
        let v = take(inner)?.reshape(&[batch, t, h, p])?;
        let key = take(bc)?.reshape(&[batch, t, r, g, n])?;
        let query = take(bc)?.reshape(&[batch, t, r, g, n])?;
        let delta = take(h)?.add(&w[1])?;
        let decay = take(h)?;
        let trap = take(h)?;
        let omega = take(f)?.reshape(&[batch, t, 1, f])?;
        let dt = delta.activate(DELTA_ACTIVATION)?;
        let magnitude = decay.heavy_tail_activation()?;
        let rate = magnitude.clamp_bounds(self.config.a_floor as f32, f32::MAX)?;
        let adt = rate.mul(&dt)?.neg()?;
        let abc = adt.mamba3_coefficients(&dt, &trap)?;
        let theta = omega.mamba3_angles(&dt, prior.map(|s| &s.angle))?;
        let rotate = |u: &GpuTensor, i: usize| -> Result<(GpuTensor, GpuTensor)> {
            let a = u
                .rms_norm(&[n], Some(&w[i + 2]), 1e-5)?
                .transpose(2, 3)?
                .reshape(&[batch, t, g, 1, r, n])?
                .broadcast_to(&[batch, t, g, h / g, r, n])?
                .reshape(&[batch, t, h, r, n])?
                .add(&w[i])?;
            let rotated = a.mamba3_rotary(&theta, mimo)?;
            Ok((a, rotated))
        };
        let (b, k) = rotate(&key, 2)?;
        let (c, q) = rotate(&query, 3)?;
        let projected = self.expand(&v, 6)?;
        let prev = if prior.is_some() {
            self.expand(&initial.value, 6)?
                .transpose(2, 3)?
                .matmul(&initial.key)?
        } else {
            initial.ssm.clone()
        };
        let (scan, raw, ssm) = Scan::run(
            [
                q,
                k.clone(),
                projected.clone(),
                abc,
                initial.ssm.clone(),
                prev,
            ],
            capture,
        )?;
        let y = raw.add(&projected.mul(&w[self.skip()].reshape(&[h, 1, 1])?)?)?;
        let norm = if self.config.outproj_norm {
            y.rms_norm(&[p], None, 1e-5)?
                .mul(&w[self.skip() + 1].reshape(&[h, 1, p])?)?
        } else {
            y.clone()
        };
        let gate = self.expand(&z, 7)?;
        let mixed = norm.mul(&gate.silu()?)?;
        let mixed = if mimo {
            mixed.mul(&w[8])?.sum_dim(3, false)?
        } else {
            mixed
        }
        .reshape(&[batch, t, inner])?;
        let out = mixed.linear(w.last().unwrap(), None)?;
        let state = GpuMamba3State {
            angle: last(&theta)?,
            ssm,
            key: last(&k)?,
            value: last(&v)?,
        };
        Ok((
            out,
            state,
            Tape {
                x: x.clone(),
                initial,
                z,
                v,
                key,
                query,
                delta,
                decay,
                trap,
                omega,
                dt,
                magnitude,
                adt,
                theta,
                b,
                c,
                projected,
                scan,
                y,
                norm,
                gate,
                mixed,
            },
        ))
    }

    pub fn vjp(
        &self,
        x: &GpuTensor,
        initial: Option<&GpuMamba3State>,
        grad: &GpuTensor,
        grad_final: Option<&GpuMamba3State>,
    ) -> Result<GpuMamba3Vjp> {
        self.gpu.segment(|| {
            let (output, state, tape) = self.pass(x, initial, true)?;
            let (grad_input, grad_initial, grad_parameters) =
                self.reverse(tape, grad, grad_final)?;
            Ok(GpuMamba3Vjp {
                output,
                state,
                grad_input,
                grad_initial,
                grad_parameters,
            })
        })
    }

    pub(super) fn reverse(
        &self,
        tape: Tape,
        grad: &GpuTensor,
        terminal: Option<&GpuMamba3State>,
    ) -> Result<(GpuTensor, GpuMamba3State, Vec<GpuTensor>)> {
        let x = &tape.x;
        let initial = &tape.initial;
        self.gpu.check(grad)?;
        if grad.shape() != x.shape() || grad.tokens.is_some() {
            return Err(invalid("bad Mamba3 gradient"));
        }
        let [batch, t, d] = x.shape()[..] else {
            unreachable!()
        };
        if let Some(s) = terminal {
            self.check(s, batch)?;
        }
        let (h, r, g, n, p) = (
            self.heads(),
            self.rank(),
            self.config.ngroups,
            self.config.d_state,
            self.config.headdim,
        );
        let (inner, bc, mimo) = (h * p, r * g * n, self.config.mimo_rank.is_some());
        let rows = batch * t;
        let w = &self.params;
        let dy = grad.reshape(&[rows, d])?;
        let out_weight = dy.matrix_product(&tape.mixed.reshape(&[rows, inner])?, true, false)?;
        let mut dm = dy
            .matmul(w.last().unwrap())?
            .reshape(&[batch, t, h, 1, p])?;
        let silu = tape.gate.silu()?;
        let mut extra = Vec::new();
        if mimo {
            extra.push(sum_tokens(&dm.mul(&silu)?.mul(&tape.norm)?)?);
            dm = dm.mul(&w[8])?;
        }
        let mut dz = tape
            .gate
            .activation_vjp(Activation::Silu, &dm.mul(&tape.norm)?)?;
        if mimo {
            extra.push(sum_tokens(
                &dz.mul(&tape.z.reshape(&[batch, t, h, 1, p])?)?,
            )?);
            dz = dz.mul(&w[7])?.sum_dim(3, false)?;
        }
        let mut dy = dm.mul(&silu)?;
        let mut tail = Vec::new();
        if self.config.outproj_norm {
            let u = tape.y.rms_norm(&[p], None, 1e-5)?;
            tail.push(
                sum_tokens(&dy.mul(&u)?)?
                    .sum_dim(1, false)?
                    .reshape(&[inner])?,
            );
            dy = rms_vjp(
                &tape.y,
                &u,
                &dy.mul(&w[self.skip() + 1].reshape(&[h, 1, p])?)?,
            )?;
        }
        let skip = sum_tokens(&dy.mul(&tape.projected)?)?
            .sum_dim(-1, false)?
            .sum_dim(-1, false)?;
        let adj = tape.scan.backward(&dy, terminal.map(|s| &s.ssm))?;
        let mut dv = adj.v.add(&dy.mul(&w[self.skip()].reshape(&[h, 1, 1])?)?)?;
        let mut dk = adj.k;
        if let Some(s) = terminal {
            dk = prior_term(&dk, &s.key)?;
        }
        let prior_value = self.expand(&initial.value, 6)?;
        let prior_k = prior_value.matmul(&adj.prev)?;
        let mut prior_v = initial.key.matmul(&adj.prev.transpose(2, 3)?)?;
        if mimo {
            let current = sum_tokens(&dv.mul(&tape.v.reshape(&[batch, t, h, 1, p])?)?)?;
            let previous = prior_v
                .mul(&initial.value.reshape(&[batch, h, 1, p])?)?
                .sum_dim(0, false)?;
            extra.push(current.add(&previous)?);
            dv = dv.mul(&w[6])?.sum_dim(3, false)?;
            prior_v = prior_v.mul(&w[6])?.sum_dim(2, false)?;
        }
        dv = dv.reshape(tape.v.shape())?;
        if let Some(s) = terminal {
            dv = prior_term(&dv, &s.value)?;
        }
        let rotate =
            |raw: &GpuTensor, u: &GpuTensor, i: usize, up: &GpuTensor| -> Result<[GpuTensor; 4]> {
                let (da, dtheta) = u.mamba3_rotary_vjp(&tape.theta, mimo, up)?;
                let bias = sum_tokens(&da)?;
                let da = da
                    .reshape(&[batch, t, g, h / g, r, n])?
                    .sum_dim(3, false)?
                    .transpose(2, 3)?;
                let unit = raw.rms_norm(&[n], None, 1e-5)?;
                let weight = da
                    .mul(&unit)?
                    .reshape(&[rows * r * g, n])?
                    .sum_dim(0, false)?;
                let dx = rms_vjp(raw, &unit, &da.mul(&w[i + 2])?)?;
                Ok([dx.reshape(&[batch, t, bc])?, bias, weight, dtheta])
            };
        let [dkey, bb, bw, bt] = rotate(&tape.key, &tape.b, 2, &dk)?;
        let [dquery, cb, cw, ct] = rotate(&tape.query, &tape.c, 3, &adj.q)?;
        let mut dtheta = bt.add(&ct)?;
        if let Some(s) = terminal {
            dtheta = prior_term(&dtheta, &s.angle)?;
        }
        let (domega, dtime, dprior) =
            tape.omega
                .mamba3_angles_vjp(&tape.dt, Some(&initial.angle), &dtheta)?;
        let (dadt, ddt, dtrap) = tape
            .adt
            .mamba3_coefficients_vjp(&tape.dt, &tape.trap, &adj.abc)?;
        let floor = self.config.a_floor as f32;
        let rate = tape.magnitude.clamp_bounds(floor, f32::MAX)?;
        let drate = tape
            .magnitude
            .map(60, floor, f32::MAX, Some(&dadt.mul(&tape.dt)?.neg()?))?;
        let ddecay = tape.decay.heavy_tail_activation_vjp(&drate)?;
        let ddelta = tape
            .delta
            .activation_vjp(DELTA_ACTIVATION, &ddt.add(&dtime)?.sub(&dadt.mul(&rate)?)?)?;
        let dt_bias = sum_tokens(&ddelta)?;
        let mut dproj = dz.reshape(&[batch, t, inner])?;
        for part in [
            dv.reshape(&[batch, t, inner])?,
            dkey,
            dquery,
            ddelta,
            ddecay,
            dtrap,
            domega.reshape(&[batch, t, self.freq()])?,
        ] {
            dproj = dproj.concat(&part, 2)?;
        }
        let dx = dproj.matmul(&w[0])?;
        let in_weight = dproj.reshape(&[rows, w[0].shape()[0]])?.matrix_product(
            &x.reshape(&[rows, d])?,
            true,
            false,
        )?;
        let mut grads = vec![in_weight, dt_bias, bb, cb, bw, cw];
        grads.extend(extra.into_iter().rev());
        grads.push(skip);
        grads.extend(tail);
        grads.push(out_weight);
        let state = GpuMamba3State {
            angle: dprior.unwrap(),
            ssm: adj.initial,
            key: prior_k,
            value: prior_v.reshape(initial.value.shape())?,
        };
        Ok((dx, state, grads))
    }
}
