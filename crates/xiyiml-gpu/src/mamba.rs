use super::*;
mod layer;
mod scan;
pub use layer::{GpuMamba3, GpuMamba3PackedVjp, GpuMamba3State, GpuMamba3Vjp};

#[derive(Debug, Clone)]
pub(super) struct Layer {
    pub op: GpuMamba3,
    saved: Option<std::cell::RefCell<Vec<(Buffer, layer::Tape)>>>,
}
impl Layer {
    pub(super) fn new(op: GpuMamba3) -> Self {
        Self { op, saved: None }
    }
    pub(super) fn capture(&mut self) {
        self.saved = Some(Default::default());
    }
    pub(super) fn forward(&self, x: &GpuTensor) -> Result<GpuTensor> {
        let Some(list) = &self.saved else {
            return self.op.forward(x);
        };
        let (out, _, tape) = self.op.pass(x, None, true)?;
        list.borrow_mut().push(((*out.buffer).clone(), tape));
        Ok(out)
    }
    pub(super) fn reverse(
        &self,
        y: &GpuTensor,
        g: &GpuTensor,
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        let mut list = self
            .saved
            .as_ref()
            .ok_or_else(|| invalid("Mamba3 requires training tape"))?
            .borrow_mut();
        let i = list
            .iter()
            .rposition(|(buf, _)| *buf == y.buffer)
            .ok_or_else(|| invalid("missing Mamba3 pass"))?;
        let (dx, _, dw) = self.op.reverse(list.swap_remove(i).1, g, None)?;
        Ok((dx, dw))
    }
}

struct Op<'a> {
    x: &'a GpuTensor,
    y: Option<&'a GpuTensor>,
    z: Option<&'a GpuTensor>,
    shape: Vec<usize>,
    args: [u32; 8],
}

impl<'a> Op<'a> {
    fn heavy(x: &'a GpuTensor) -> Self {
        Self {
            x,
            y: None,
            z: None,
            shape: x.shape.clone(),
            args: [0, x.numel() as u32, 0, 0, 0, 0, 0, 0],
        }
    }
    fn angles(x: &'a GpuTensor, dt: &'a GpuTensor, prior: Option<&'a GpuTensor>) -> Result<Self> {
        let (&[b, t, g, f], &[bb, tt, h]) = (x.shape(), dt.shape()) else {
            return Err(invalid("angles expect [B,T,G,F] and [B,T,H]"));
        };
        if b != bb
            || t != tt
            || !h.is_multiple_of(g)
            || prior.is_some_and(|v| v.shape() != [b, h, f])
        {
            return Err(invalid("incompatible Mamba angle groups or prior"));
        }
        let shape = vec![b, t, h, f];
        x.gpu.bytes(&shape)?;
        Ok(Self {
            x,
            y: Some(dt),
            z: prior,
            shape,
            args: [
                1,
                (b * h * f) as u32,
                t as u32,
                h as u32,
                g as u32,
                f as u32,
                prior.is_some() as u32,
                0,
            ],
        })
    }
    fn coefficients(x: &'a GpuTensor, dt: &'a GpuTensor, trap: &'a GpuTensor) -> Result<Self> {
        if dt.shape() != x.shape() || trap.shape() != x.shape() {
            return Err(invalid("incompatible ADT, DT and trapezoid logits"));
        }
        let mut shape = x.shape.clone();
        shape.push(3);
        Ok(Self {
            x,
            y: Some(dt),
            z: Some(trap),
            shape,
            args: [2, x.numel() as u32, 0, 0, 0, 0, 0, 0],
        })
    }
    fn rotary(x: &'a GpuTensor, angle: &'a GpuTensor, mimo: bool) -> Result<Self> {
        let (&[b, t, h, r, n], &[bb, tt, hh, f]) = (x.shape(), angle.shape()) else {
            return Err(invalid("rotary expects [B,T,H,R,N] and [B,T,H,F]"));
        };
        if [b, t, h] != [bb, tt, hh] || n % 2 != 0 || f > n / 2 {
            return Err(invalid("incompatible rotary dimensions"));
        }
        Ok(Self {
            x,
            y: Some(angle),
            z: None,
            shape: x.shape.clone(),
            args: [
                3 + u32::from(mimo),
                (x.numel() / r / 2) as u32,
                0,
                0,
                0,
                f as u32,
                r as u32,
                n as u32,
            ],
        })
    }

    fn dispatch(&self, out: &GpuTensor, extra: &[&GpuTensor]) -> Result<()> {
        let gpu = &self.x.gpu;
        let mut buffers: Vec<&Buffer> = vec![&self.x.buffer];
        for v in [self.y, self.z] {
            if let Some(v) = v {
                gpu.check(v)?;
            }
            buffers.push(v.map_or(&gpu.0.dummy, |v| &v.buffer));
        }
        buffers.push(&out.buffer);
        for v in extra {
            gpu.check(v)?;
            buffers.push(&v.buffer);
        }
        let grid = self.args[1].div_ceil(128);
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &gpu.0.mamba[usize::from(!extra.is_empty())],
                &self.args,
                &buffers,
                [grid.min(65535), grid.div_ceil(65535)],
            )
        })
    }

    fn forward(&self) -> Result<GpuTensor> {
        let out = self.x.gpu.allocate(&self.shape)?;
        self.dispatch(&out, &[])?;
        Ok(out)
    }

    fn vjp(&self, dy: &GpuTensor) -> Result<(GpuTensor, GpuTensor, GpuTensor)> {
        if dy.shape() != self.shape {
            return Err(invalid("invalid Mamba upstream gradient shape"));
        }
        let gpu = &self.x.gpu;
        let angles = self.args[0] == 1;
        let mut dx = gpu.allocate(if angles { &self.shape } else { self.x.shape() })?;
        let mut gy = gpu.allocate(if angles {
            &self.shape
        } else {
            self.y.map_or(&[][..], GpuTensor::shape)
        })?;
        let gz = gpu.allocate(self.z.map_or(&[][..], GpuTensor::shape))?;
        gpu.segment(|| {
            self.dispatch(&dx, &[dy, &gy, &gz])?;
            if angles {
                let [b, t, h, f] = self.shape[..] else {
                    unreachable!()
                };
                let g = self.x.shape[2];
                if g != h {
                    dx = dx.reshape(&[b, t, g, h / g, f])?.sum_dim(3, false)?;
                }
                gy = gy.sum_dim(3, false)?;
            }
            Ok((dx, gy, gz))
        })
    }
}

impl GpuTensor {
    pub fn heavy_tail_activation(&self) -> Result<Self> {
        Op::heavy(self).forward()
    }
    pub fn heavy_tail_activation_vjp(&self, dy: &Self) -> Result<Self> {
        Ok(Op::heavy(self).vjp(dy)?.0)
    }

    /// Integrate `[B,T,G,F]` velocities with `[B,T,H]` steps and optional `[B,H,F]` prior.
    /// Each group is shared by H/G consecutive heads.
    pub fn mamba3_angles(&self, dt: &Self, prior: Option<&Self>) -> Result<Self> {
        Op::angles(self, dt, prior)?.forward()
    }

    /// Return velocity, step and optional prior gradients.
    pub fn mamba3_angles_vjp(
        &self,
        dt: &Self,
        prior: Option<&Self>,
        dy: &Self,
    ) -> Result<(Self, Self, Option<Self>)> {
        let (dx, gy, gz) = Op::angles(self, dt, prior)?.vjp(dy)?;
        Ok((dx, gy, prior.map(|_| gz)))
    }

    /// Stack alpha, beta and gamma on a new final dimension. Self holds A times DT.
    pub fn mamba3_coefficients(&self, dt: &Self, trap: &Self) -> Result<Self> {
        Op::coefficients(self, dt, trap)?.forward()
    }
    pub fn mamba3_coefficients_vjp(
        &self,
        dt: &Self,
        trap: &Self,
        dy: &Self,
    ) -> Result<(Self, Self, Self)> {
        Op::coefficients(self, dt, trap)?.vjp(dy)
    }

    /// Rotate `[B,T,H,R,N]` using `[B,T,H,F]` angles. MIMO pairs opposite halves.
    pub fn mamba3_rotary(&self, angles: &Self, mimo: bool) -> Result<Self> {
        Op::rotary(self, angles, mimo)?.forward()
    }
    pub fn mamba3_rotary_vjp(&self, angles: &Self, mimo: bool, dy: &Self) -> Result<(Self, Self)> {
        let (dx, da, _) = Op::rotary(self, angles, mimo)?.vjp(dy)?;
        Ok((dx, da))
    }
}
