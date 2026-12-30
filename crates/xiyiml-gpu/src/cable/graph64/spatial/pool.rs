use super::*;
use crate::pooling::PoolOp;

#[derive(Debug, Clone)]
pub(in crate::cable::graph64) struct Pool<'a> {
    pub(super) op: PoolOp<'a>,
    power: Option<f64>,
}

impl<'a> Pool<'a> {
    pub(super) fn lower(gpu: &Gpu, any: &'a dyn Any) -> Result<Option<Self>> {
        macro_rules! lp {
            ($($name:ident),*) => {$(
                if let Some(m)=any.downcast_ref::<nn::$name>() {
                    return Ok(Some(Self {op:PoolOp::lp_geometry(m)?, power:Some(m.p())}));
                }
            )*};
        }
        lp!(LpPoolNd, LpPool1d, LpPool2d, LpPool3d);
        let op = if let Some(m) = any.downcast_ref::<nn::MaxPool2d>() {
            let (k, s, p) = m.pool_config();
            let mut cfg = nn::PoolConfig::new(k);
            cfg.stride = s.to_vec();
            cfg.padding = p.to_vec();
            PoolOp::standard(&nn::PoolNd::max(cfg)?)?
        } else if let Some(m) = any.downcast_ref::<nn::AvgPool2d>() {
            let (k, s, p, count) = m.pool_config();
            let mut cfg = nn::PoolConfig::new(k);
            cfg.stride = s.to_vec();
            cfg.padding = p.to_vec();
            cfg.count_include_pad = count;
            PoolOp::standard(&nn::PoolNd::avg(cfg)?)?
        } else if let Some(m) = any.downcast_ref::<nn::AdaptiveMaxPool2d>() {
            PoolOp::adaptive(&nn::AdaptivePoolNd::new(m.output_size().to_vec(), true)?)?
        } else if let Some(m) = any.downcast_ref::<nn::AdaptiveAvgPool2d>() {
            PoolOp::adaptive(&nn::AdaptivePoolNd::new(m.output_size().to_vec(), false)?)?
        } else if let Some(m) = PoolOp::lower(gpu, any)? {
            m
        } else {
            return Ok(None);
        };
        Ok(Some(Self { op, power: None }))
    }
    pub(super) fn average(size: Vec<usize>) -> Result<Self> {
        let op = PoolOp::adaptive(&nn::AdaptivePoolNd::new(size, false)?)?;
        Ok(Self { op, power: None })
    }
    pub(super) fn kernels(gpu: &Gpu) -> Result<&[ComputePipeline; 6]> {
        gpu.cached_program(
            &gpu.0.pool64,
            [
                "forward",
                "jvp",
                "backward",
                "max_with_indices",
                "tile_forward",
                "tile_backward",
            ],
            &[],
            concat!(
                include_str!("../../../hh_real64.wgsl"),
                "\n",
                include_str!("../../math64.wgsl"),
                "\n",
                include_str!("../../../splitmix.wgsl"),
                "\n",
                include_str!("../../../pool_geometry.wgsl"),
                "\n",
                include_str!("pool.wgsl")
            ),
        )
    }
    pub(super) fn layout(&self, x: &V) -> Result<([u32; 28], Vec<usize>)> {
        let (words, shape, _) = self.op.layout(x.shape())?;
        let mut p = [0u32; 28];
        p[..24].copy_from_slice(&words);
        if self.op.is_fractional() {
            // The divisor field carries spatial rank for fractional windows.
            p[3] = 1 | 32;
        }
        p[24..26].copy_from_slice(bytemuck::cast_slice(&[self.power.unwrap_or(1.)]));
        Ok((p, shape))
    }
    fn tile(p: &[u32; 28]) -> bool {
        p[3] & !3 == 0
            && p[7] == 0
            && p[8..11] == [1, 2, 2]
            && p[12..15] == [1, 2, 2]
            && p[16..19] == [0; 3]
            && p[20..23] == [1; 3]
            && p[1].is_multiple_of(2)
            && p[2].is_multiple_of(2)
    }
    pub(super) fn forward(&self, x: &V, history: &mut Saved) -> Result<V> {
        let gpu = x.gpu();
        let (p, shape) = self.layout(x)?;
        let y = V::allocate(gpu, &shape)?;
        let kernels = Self::kernels(gpu)?;
        let dummy = &gpu.0.dummy;
        let aux = if p[3] & 1 != 0 || self.power.is_some() {
            let t = V::allocate(gpu, &shape)?;
            *history = Saved::Tensor(t.clone());
            t.buffer().clone()
        } else {
            dummy.clone()
        };
        let mut seed = x.buffer().clone();
        if let Some(stream) = self.op.fractional_stream() {
            let Saved::Tensor(selected) = history else {
                unreachable!()
            };
            seed = (*gpu.allocate(&[2])?.buffer).clone();
            let mut cfg = [0u32; 12];
            cfg[0] = p[15]
                .checked_mul(p[7])
                .ok_or_else(|| invalid("fractional sample count overflow"))?;
            gpu.record(|e| gpu.dispatch(e, &gpu.0.dropout[0], &cfg, &[&seed, stream], [1, 1]))?;
            *history = Saved::Fractional(selected.clone(), seed.clone());
        }
        gpu.record(|e| {
            if Self::tile(&p) {
                return gpu.dispatch(
                    e,
                    &kernels[4],
                    &p,
                    &[x.buffer(), y.buffer(), &aux],
                    grid_128(y.numel()),
                );
            }
            gpu.dispatch(
                e,
                &kernels[0],
                &p,
                &[x.buffer(), y.buffer(), &aux, &seed],
                grid_128(y.numel()),
            )
        })?;
        Ok(y)
    }

    pub(super) fn jvp(&self, x: &V, dx: &V, history: &Saved) -> Result<V> {
        let (Saved::Tensor(aux) | Saved::Fractional(aux, _)) = history else {
            return self.forward(dx, &mut Saved::None);
        };
        let gpu = x.gpu();
        let (p, shape) = self.layout(x)?;
        let y = V::allocate(gpu, &shape)?;
        let kernels = Self::kernels(gpu)?;
        gpu.record(|e| {
            gpu.dispatch(
                e,
                &kernels[1],
                &p,
                &[x.buffer(), y.buffer(), aux.buffer(), dx.buffer()],
                grid_128(y.numel()),
            )
        })?;
        Ok(y)
    }

    pub(super) fn reverse(
        &self,
        x: &V,
        g: &V,
        history: &Saved,
        curvature: Option<(&V, &V)>,
    ) -> Result<V> {
        let gpu = x.gpu();
        let (mut p, _) = self.layout(x)?;
        let y = V::allocate(gpu, x.shape())?;
        let dummy = &gpu.0.dummy;
        let (aux, origin) = match history {
            Saved::Tensor(saved) => (saved.buffer(), dummy),
            Saved::Fractional(saved, seed) => (saved.buffer(), seed),
            _ => (dummy, dummy),
        };
        let (dx, dy) = curvature.map_or((dummy, dummy), |(i, o)| (i.buffer(), o.buffer()));
        p[26] = curvature.is_some() as u32;
        let kernels = Self::kernels(gpu)?;
        gpu.record(|e| {
            if Self::tile(&p) {
                return gpu.dispatch(
                    e,
                    &kernels[5],
                    &p,
                    &[g.buffer(), y.buffer(), aux],
                    grid_128(g.numel()),
                );
            }
            gpu.dispatch(
                e,
                &kernels[2],
                &p,
                &[x.buffer(), y.buffer(), aux, g.buffer(), dx, dy, origin],
                grid_128(y.numel()),
            )
        })?;
        Ok(y)
    }
    pub(super) fn nonlinear(&self) -> bool {
        self.power.is_some_and(|v| v != 1.)
    }
}
