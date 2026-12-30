//! The same scalar and derivative rules as map.wgsl, with one reduction
//! per destination value. No full broadcasted gradient is materialized.
use super::*;

#[derive(Debug)]
pub(crate) enum Map16 {
    Binary(u32),
    Expand(Vec<usize>),
    Gate(Activation),
}

struct Layout {
    cfg: [u32; 32],
    shape: Vec<usize>,
}

impl Map16 {
    fn layout(&self, args: &[&GpuTensor16]) -> Result<Layout> {
        let x = args[0];
        let mut shape = x.shape.clone();
        for v in &args[1..] {
            v.check(&x.gpu, x.dtype)?;
            shape = map::broadcast_params(0, &shape, v.shape())?.0;
            x.gpu.bytes(&shape)?;
        }
        let mut cfg = match self {
            Self::Binary(op) => x.config(*op, 0.),
            Self::Expand(target) => {
                // Validate before the shared stride builder multiplies the
                // target dimensions, including for explicit user shapes.
                x.gpu.bytes(target)?;
                if map::broadcast_params(0, &shape, target)?.0 != *target {
                    return Err(invalid("invalid compact broadcast target"));
                }
                shape.clone_from(target);
                x.config(38, 0.)
            }
            Self::Gate(act) => {
                let mut cfg = x.gate_config(*act)?;
                cfg[2] += 256;
                cfg
            }
        };
        // Dims run from innermost to outermost. One bit mask per operand
        // describes which coordinates are present in that operand.
        if shape.len() > 8 {
            if args.iter().any(|v| v.shape != shape) {
                return Err(invalid("compact broadcast supports up to eight axes"));
            }
            cfg[5] = 1;
            cfg[8] = x.numel() as u32;
            cfg[16] = 7;
        } else {
            cfg[5] = shape.len() as u32;
            for (axis, &dim) in shape.iter().rev().enumerate() {
                cfg[8 + axis] = dim as u32;
                for (operand, v) in args.iter().enumerate() {
                    if v.shape.iter().rev().nth(axis).copied().unwrap_or(1) > 1 {
                        cfg[16 + axis] |= 1 << operand;
                    }
                }
            }
        }
        cfg[7] = u32::from(args.len() == 3);
        Ok(Layout { cfg, shape })
    }

    pub(crate) fn forward(&self, args: &[&GpuTensor16]) -> Result<GpuTensor16> {
        let x = args[0];
        if args.iter().all(|v| v.shape == x.shape) {
            match self {
                Self::Binary(op @ 32..=35) => return x.binary(args[1], *op - 32, 0.),
                Self::Gate(act) => return x.gate(*act, args[1], args.get(2).copied()),
                Self::Expand(shape) if x.shape == *shape => return Ok(x.clone()),
                _ => {}
            }
        }
        let Layout { mut cfg, shape } = self.layout(args)?;
        let out = GpuTensor16::allocate(&x.gpu, &shape, x.dtype)?;
        cfg[0] = out.numel() as u32;
        out.encode(
            19,
            &cfg,
            &[
                &x.buffer,
                &out.buffer,
                &args.get(1).unwrap_or(&x).buffer,
                &args.get(2).unwrap_or(&x).buffer,
            ],
            grid_128(out.numel().div_ceil(2)),
        )?;
        Ok(out)
    }

    pub(crate) fn backward(
        &self,
        args: &[&GpuTensor16],
        dy: &GpuTensor16,
        half_reduce: bool,
        needs: impl Fn(usize) -> bool,
        mut feed: impl FnMut(usize, GpuTensor16) -> Result<()>,
    ) -> Result<()> {
        let x = args[0];
        if let Self::Gate(act) = self
            && args.iter().all(|v| v.shape == dy.shape)
        {
            if needs(0) || needs(1) {
                let (dx, dv) = x.gate_vjp(*act, args[1], dy)?;
                if needs(0) {
                    feed(0, dx)?;
                }
                if needs(1) {
                    feed(1, dv)?;
                }
            }
            if args.len() == 3 && needs(2) {
                feed(2, dy.clone())?;
            }
            return Ok(());
        }
        let Layout { mut cfg, shape } = self.layout(args)?;
        if shape != dy.shape {
            return Err(invalid("compact broadcast seed shape mismatch"));
        }
        cfg[31] = u32::from(half_reduce);
        for (i, dst) in args.iter().enumerate() {
            if !needs(i) {
                continue;
            }
            if dst.shape == dy.shape {
                match self {
                    Self::Binary(32) | Self::Expand(_) => {
                        feed(i, dy.clone())?;
                        continue;
                    }
                    Self::Binary(33) => {
                        feed(i, if i == 0 { dy.clone() } else { dy.scale(-1.)? })?;
                        continue;
                    }
                    Self::Binary(34) => {
                        feed(i, dy.mul(args[1 - i])?)?;
                        continue;
                    }
                    Self::Gate(_) if i == 2 => {
                        feed(i, dy.clone())?;
                        continue;
                    }
                    _ => {}
                }
            }
            let grad = GpuTensor16::allocate(&x.gpu, dst.shape(), x.dtype)?;
            cfg[0] = grad.numel() as u32;
            cfg[6] = (dy.numel() / grad.numel()) as u32;
            cfg[7] = i as u32;
            let words = cfg[0].div_ceil(2);
            let (kernel, grid) = if cfg[6] >= 64 {
                (21, [words.min(65535), words.div_ceil(65535)])
            } else {
                (20, grid_128(words as usize))
            };
            grad.encode(
                kernel,
                &cfg,
                &[
                    &x.buffer,
                    &grad.buffer,
                    &args.get(1).unwrap_or(&x).buffer,
                    &dy.buffer,
                ],
                grid,
            )?;
            feed(i, grad)?;
        }
        Ok(())
    }
}

impl GpuTensor16 {
    /// Expand singleton or omitted leading axes, as in the F32 graph.
    pub fn broadcast_to(&self, shape: &[usize]) -> Result<Self> {
        Map16::Expand(shape.to_vec()).forward(&[self])
    }
}
