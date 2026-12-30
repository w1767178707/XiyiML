//! Row-wise F64 normalization, including the adjoint's directional derivative.
//! The channel stride also describes unbatched inputs and multi-axis LayerNorm.
use super::*;

#[derive(Debug, Clone)]
enum Kind {
    Trailing(Vec<usize>, bool),
    Group(usize),
    Batch(usize),
    Instance(usize),
    Local(nn::LocalResponseNorm),
}

#[derive(Debug, Clone)]
struct Running {
    mean: Tensor,
    variance: Tensor,
    counter: Tensor,
    // mean, variance and two exactly representable base-2^32 counter digits.
    state: V,
    // None freezes the buffers. A negative value chooses a cumulative average.
    momentum: Option<f64>,
}

impl Running {
    fn upload(
        gpu: &Gpu,
        c: usize,
        mean: &Tensor,
        variance: &Tensor,
        counter: &Tensor,
        momentum: Option<f64>,
        increments: bool,
    ) -> Result<Self> {
        if [mean, variance]
            .iter()
            .any(|t| t.dtype() != DType::F64 || !t.is_leaf() || t.shape() != [c])
        {
            return Err(invalid("expected F64 channel-shaped running statistics"));
        }
        let mut values = mean.data();
        values.extend(variance.data());
        if !counter.is_leaf() || counter.dtype() != DType::I64 || !counter.shape().is_empty() {
            return Err(invalid("batch counter must be an I64 scalar leaf"));
        }
        let n = counter.data_i64()?[0];
        if n < 0 || (increments && momentum.is_some() && n == i64::MAX) {
            return Err(invalid("invalid or overflowing batch counter"));
        }
        values.extend([(n as u32) as f64, (n >> 32) as f64]);
        let state = gpu.upload_cable_f64(&Tensor::new(values, vec![2 * c + 2])?)?;
        Ok(Self {
            mean: mean.clone(),
            variance: variance.clone(),
            counter: counter.clone(),
            state,
            momentum,
        })
    }

    fn sync(&self, c: usize) -> Result<()> {
        let values = self.state.to_cpu()?.data();
        if values[2 * c + 1] >= 2147483648.0 {
            return Err(invalid("batch counter overflows I64"));
        }
        let n = ((values[2 * c + 1] as i64) << 32) | values[2 * c] as i64;
        self.counter
            .assign_tensor(&Tensor::from_i64(vec![n], vec![])?)?;
        self.mean.assign(&values[..c])?;
        self.variance.assign(&values[c..2 * c])
    }
}

#[derive(Debug, Clone)]
pub(super) struct Norm {
    kind: Kind,
    channels: usize,
    eps: f64,
    pub(super) params: Vec<V>,
    running: Option<Running>,
}

fn kernels(gpu: &Gpu) -> Result<&[ComputePipeline; 7]> {
    gpu.cached_program(
        &gpu.0.norm64,
        [
            "normalize",
            "update",
            "jacobian",
            "curvature",
            "local",
            "local_jvp",
            "local_vjp",
        ],
        &[],
        concat!(
            include_str!("../../hh_real64.wgsl"),
            "\n",
            include_str!("../math64.wgsl"),
            "\n",
            include_str!("norm.wgsl")
        ),
    )
}

fn grid(n: u32) -> [u32; 2] {
    [n.min(65535), n.div_ceil(65535)]
}

impl Norm {
    pub(super) fn lower(gpu: &Gpu, any: &dyn Any) -> Result<Option<Self>> {
        let sync = any.downcast_ref::<nn::SyncBatchNorm>();
        if sync.is_some_and(|s| s.process_group().world_size() > 1 && s.is_training()) {
            return Err(invalid("F64 SyncBatchNorm training requires a single rank"));
        }
        let batch = any
            .downcast_ref::<nn::BatchNorm1d>()
            .or_else(|| any.downcast_ref::<nn::BatchNorm2d>().map(|l| &**l))
            .or_else(|| any.downcast_ref::<nn::BatchNorm3d>().map(|l| &**l))
            .or_else(|| sync.map(nn::SyncBatchNorm::local_norm));
        let instance = any
            .downcast_ref::<nn::InstanceNorm>()
            .or_else(|| any.downcast_ref::<nn::InstanceNorm1d>().map(|l| &**l))
            .or_else(|| any.downcast_ref::<nn::InstanceNorm2d>().map(|l| &**l))
            .or_else(|| any.downcast_ref::<nn::InstanceNorm3d>().map(|l| &**l));
        let mut running = None;
        let (kind, channels, eps, params) = if let Some(l) = batch {
            let c = l.num_features();
            if l.tracks_running_stats() {
                running = Some(Running::upload(
                    gpu,
                    c,
                    &l.running_mean,
                    &l.running_var,
                    &l.num_batches_tracked,
                    l.is_training()
                        .then_some(l.running_momentum().unwrap_or(-1.)),
                    true,
                )?);
            }
            (
                Kind::Batch(if sync.is_some() { 0 } else { l.dimensions() }),
                c,
                l.eps(),
                l.parameters(),
            )
        } else if let Some(l) = instance {
            if l.tracks_running_stats() {
                running = Some(Running::upload(
                    gpu,
                    l.channels(),
                    &l.running_mean,
                    &l.running_var,
                    &l.num_batches_tracked,
                    l.is_training().then_some(l.running_momentum()),
                    false,
                )?);
            }
            (
                Kind::Instance(l.dimensions()),
                l.channels(),
                l.eps(),
                l.parameters(),
            )
        } else if let Some(l) = any.downcast_ref::<nn::GroupNorm>() {
            (
                Kind::Group(l.groups()),
                l.channels(),
                l.eps(),
                l.parameters(),
            )
        } else if let Some(l) = any.downcast_ref::<nn::LayerNorm>() {
            let shape = l.normalized_shape();
            (
                Kind::Trailing(shape.to_vec(), true),
                shape.iter().product(),
                l.eps(),
                l.parameters(),
            )
        } else if let Some(l) = any.downcast_ref::<nn::RmsNorm>() {
            let shape = l.normalized_shape();
            (
                Kind::Trailing(shape.to_vec(), false),
                shape.iter().product(),
                l.eps(),
                l.parameters(),
            )
        } else if let Some(l) = any.downcast_ref::<nn::LocalResponseNorm>() {
            (Kind::Local(*l), 0, 0., Vec::new())
        } else {
            return Ok(None);
        };
        let expected = match &kind {
            Kind::Trailing(shape, _) => shape.as_slice(),
            _ => std::slice::from_ref(&channels),
        };
        let params = params
            .iter()
            .map(|p| {
                if p.shape() != expected || !p.is_leaf() {
                    return Err(invalid("invalid F64 normalization parameter"));
                }
                gpu.upload_cable_f64(p)
            })
            .collect::<Result<_>>()?;
        Ok(Some(Self {
            kind,
            channels,
            eps,
            params,
            running,
        }))
    }

    pub(super) fn checkpoint_config(&self) -> String {
        let running = self.running.as_ref().map(|r| r.momentum);
        format!(
            "norm/{:?}/{}/{}/{running:?}",
            self.kind, self.channels, self.eps
        )
    }

    pub(super) fn ema_buffer(&self) -> Option<([usize; 3], &V)> {
        self.running
            .as_ref()
            .map(|r| ([r.mean.id(), r.variance.id(), r.counter.id()], &r.state))
    }

    pub(super) fn checkpoint_state(&self) -> Option<&V> {
        self.running.as_ref().map(|r| &r.state)
    }

    pub(super) fn validate_state(&self, values: &[f64]) -> Result<()> {
        let c = self.channels;
        if values.len() != 2 * c + 2
            || values[c..2 * c].iter().any(|x| *x < 0.)
            || values[2 * c..]
                .iter()
                .any(|v| *v < 0. || *v > u32::MAX as f64 || v.fract() != 0.)
            || values[2 * c + 1] > i32::MAX as f64
            || (matches!(self.kind, Kind::Batch(_))
                && self.mutable_state().is_some()
                && values[2 * c + 1] == i32::MAX as f64
                && values[2 * c] == u32::MAX as f64)
        {
            return Err(invalid("invalid running statistics or batch counter"));
        }
        Ok(())
    }
    pub(super) fn mutable_state(&self) -> Option<&Buffer> {
        self.running
            .as_ref()
            .filter(|r| r.momentum.is_some())
            .map(|r| r.state.buffer())
    }

    pub(super) fn sync(&self) -> Result<()> {
        // A checkpoint can replace running statistics even in evaluation mode.
        if let Some(r) = &self.running {
            r.sync(self.channels)?;
        }
        Ok(())
    }

    fn config(&self, x: &V) -> Result<[u32; 16]> {
        let shape = x.shape();
        let rank = shape.len();
        let n = x.numel();
        let mut c = self.channels;
        let batch = matches!(self.kind, Kind::Batch(_));
        let center = !matches!(self.kind, Kind::Trailing(_, false));
        let momentum = self.running.as_ref().and_then(|r| r.momentum);
        let fixed = self.running.is_some() && momentum.is_none();
        let mut coeffs = [self.eps, momentum.unwrap_or_default(), 0.0];
        let (rows, width, stride) = match &self.kind {
            Kind::Trailing(t, _) if shape.ends_with(t) => (n / c, c, 1),
            Kind::Group(g) if shape.get(1) == Some(&c) => {
                if n / g == 1 {
                    return Err(invalid(
                        "group norm requires more than one value per group across the batch",
                    ));
                }
                let rows = shape[0] * g;
                (rows, n / rows, n / shape[0] / c)
            }
            Kind::Batch(d)
                if shape.get(1) == Some(&c)
                    && (*d == 0 || (*d == 1 && rank == 2) || rank == d + 2) =>
            {
                (c, n / c, n / shape[0] / c)
            }
            Kind::Instance(d) if rank == d + 2 && shape[1] == c => {
                let rows = shape[0] * c;
                (rows, n / rows, n / rows)
            }
            Kind::Instance(d) if rank == d + 1 && shape[0] == c => (c, n / c, n / c),
            Kind::Local(l) if rank >= 3 => {
                let (size, alpha, beta, k) = l.config();
                coeffs = [alpha / size as f64, beta, k];
                c = shape[1];
                (n, size.min(u32::MAX as usize), n / shape[0] / c)
            }
            _ => {
                return Err(invalid(format!(
                    "invalid F64 normalization input shape {shape:?}"
                )));
            }
        };
        if matches!(self.kind, Kind::Batch(_) | Kind::Instance(_)) && !fixed && width < 2 {
            return Err(invalid(
                "F64 channel normalization requires two samples for input statistics",
            ));
        }
        let mut p = [0; 16];
        p[..8].copy_from_slice(&[
            rows as u32,
            width as u32,
            c as u32,
            stride as u32,
            batch as u32,
            center as u32,
            fixed as u32,
            self.params.len() as u32,
        ]);
        p[8..14].copy_from_slice(bytemuck::cast_slice(&coeffs));
        Ok(p)
    }

    pub(super) fn forward(&self, x: &V) -> Result<(V, Sample)> {
        let cfg = self.config(x)?;
        let gpu = x.gpu();
        let k = kernels(gpu)?;
        let local = matches!(self.kind, Kind::Local(_));
        let unit = V::allocate(gpu, x.shape())?;
        let stats = V::allocate(gpu, &[cfg[0] as usize, if local { 2 } else { 3 }])?;
        let out = if local {
            unit.clone()
        } else {
            V::allocate(gpu, x.shape())?
        };
        gpu.record(|enc| {
            if local {
                return gpu.dispatch(
                    enc,
                    &k[4],
                    &cfg,
                    &[x.buffer(), unit.buffer(), stats.buffer()],
                    grid(cfg[0].div_ceil(64)),
                );
            }
            let empty = &gpu.0.dummy;
            let running = self.running.as_ref().map_or(empty, |r| r.state.buffer());
            let weight = self.params.first().map_or(empty, CableTensor::buffer);
            let bias = self.params.get(1).map_or(empty, CableTensor::buffer);
            gpu.dispatch(
                enc,
                &k[0],
                &cfg,
                &[
                    x.buffer(),
                    unit.buffer(),
                    stats.buffer(),
                    running,
                    weight,
                    bias,
                    out.buffer(),
                ],
                grid(cfg[0]),
            )?;
            if let Some(state) = self.mutable_state() {
                gpu.dispatch(enc, &k[1], &cfg, &[stats.buffer(), state], [1, 1])?;
            }
            Ok(())
        })?;
        Ok((out, Sample { unit, stats, cfg }))
    }

    pub(super) fn jvp(
        &self,
        x: &V,
        s: &Sample,
        dx: &V,
        dw: Option<&V>,
        db: Option<&V>,
    ) -> Result<V> {
        if matches!(self.kind, Kind::Local(_)) {
            return Ok(s.local_jvp(x, dx)?.0);
        }
        let mut dy = s.project(dx, None)?;
        if let Some(w) = self.params.first() {
            dy = s.affine(&dy, w, 10)?;
        }
        if let Some(dw) = dw {
            dy = dy.binary(8, &s.affine(&s.unit, dw, 10)?)?;
        }
        if let Some(db) = db {
            dy = s.affine(&dy, db, 8)?;
        }
        Ok(dy)
    }

    // With a direction, compute only D(J^T)[dx,dw] g. The enclosing graph
    // already propagates J^T dg through its ordinary pullback.
    pub(super) fn reverse(
        &self,
        x: &V,
        s: &Sample,
        g: &V,
        direction: Option<(&V, Option<&V>)>,
        active: [bool; 2],
        param: &mut impl FnMut(usize, V) -> Result<()>,
    ) -> Result<V> {
        if matches!(self.kind, Kind::Local(_)) {
            return s.local_reverse(x, g, direction.map(|(dx, _)| dx));
        }
        let scaled = || match self.params.first() {
            Some(w) => s.affine(g, w, 10),
            None => Ok(g.clone()),
        };
        if let Some((dx, dw)) = direction {
            let dz = s.project(dx, None)?;
            if active[0] {
                param(0, s.sum(&g.binary(10, &dz)?, &self.params[0])?)?;
            }
            let mut adj = if s.cfg[6] != 0 {
                V::allocate(g.gpu(), g.shape())?
            } else {
                s.project(&scaled()?, Some((dx, &dz)))?
            };
            if let Some(dw) = dw {
                adj = adj.binary(8, &s.project(&s.affine(g, dw, 10)?, None)?)?;
            }
            Ok(adj)
        } else {
            if active[0] {
                param(0, s.sum(&g.binary(10, &s.unit)?, &self.params[0])?)?;
            }
            if active[1] {
                param(1, s.sum(g, &self.params[1])?)?;
            }
            s.project(&scaled()?, None)
        }
    }
}

pub(super) struct Sample {
    unit: V,
    stats: V,
    cfg: [u32; 16],
}

impl Sample {
    fn broadcast(&self) -> [usize; 3] {
        let c = self.cfg[2] as usize;
        let stride = self.cfg[3] as usize;
        [self.unit.numel() / c / stride, c, stride]
    }
    fn affine(&self, v: &V, p: &V, op: usize) -> Result<V> {
        let dims = self.broadcast();
        v.reshape(&dims)?
            .binary(op, &p.reshape(&[1, dims[1], 1])?)?
            .reshape(v.shape())
    }
    fn sum(&self, v: &V, p: &V) -> Result<V> {
        let dims = self.broadcast();
        v.reshape(&dims)?
            .fold_to(&[1, dims[1], 1])?
            .reshape(p.shape())
    }
    fn project(&self, v: &V, direction: Option<(&V, &V)>) -> Result<V> {
        let gpu = v.gpu();
        let k = kernels(gpu)?;
        let out = V::allocate(gpu, v.shape())?;
        let mut args = vec![
            self.unit.buffer(),
            self.stats.buffer(),
            v.buffer(),
            out.buffer(),
        ];
        if let Some((dx, dz)) = direction {
            args.extend([dx.buffer(), dz.buffer()]);
        }
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &k[if direction.is_some() { 3 } else { 2 }],
                &self.cfg,
                &args,
                grid(self.cfg[0]),
            )
        })?;
        Ok(out)
    }
    fn local_jvp(&self, x: &V, dx: &V) -> Result<(V, V)> {
        let gpu = x.gpu();
        let k = kernels(gpu)?;
        let dz = V::allocate(gpu, x.shape())?;
        let dlog = V::allocate(gpu, x.shape())?;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &k[5],
                &self.cfg,
                &[
                    x.buffer(),
                    self.stats.buffer(),
                    dx.buffer(),
                    dz.buffer(),
                    dlog.buffer(),
                ],
                grid(self.cfg[0].div_ceil(64)),
            )
        })?;
        Ok((dz, dlog))
    }
    fn local_reverse(&self, x: &V, g: &V, dx: Option<&V>) -> Result<V> {
        let gpu = x.gpu();
        let k = kernels(gpu)?;
        let out = V::allocate(gpu, x.shape())?;
        let mut p = self.cfg;
        let tangent = dx.map(|v| self.local_jvp(x, v)).transpose()?;
        p[14] = dx.is_some() as u32;
        let empty = &gpu.0.dummy;
        let (dz, dlog) = tangent
            .as_ref()
            .map_or((empty, empty), |(z, l)| (z.buffer(), l.buffer()));
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &k[6],
                &p,
                &[
                    self.unit.buffer(),
                    self.stats.buffer(),
                    g.buffer(),
                    out.buffer(),
                    dx.map_or(empty, CableTensor::buffer),
                    dz,
                    dlog,
                    x.buffer(),
                ],
                grid(p[0].div_ceil(64)),
            )
        })?;
        Ok(out)
    }
}
