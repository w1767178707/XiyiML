use super::*;

#[derive(Clone, Debug)]
pub(super) struct Scan {
    q: GpuTensor,
    k: GpuTensor,
    v: GpuTensor,
    abc: GpuTensor,
    prev: GpuTensor,
    tile: usize,
    saved: Vec<GpuTensor>,
    history: GpuTensor,
}

pub(super) struct Derivatives {
    pub q: GpuTensor,
    pub k: GpuTensor,
    pub v: GpuTensor,
    pub abc: GpuTensor,
    pub initial: GpuTensor,
    pub prev: GpuTensor,
}

impl Scan {
    fn dispatch(&self, op: usize, block: usize, args: &[&GpuTensor]) -> Result<()> {
        let [b, t, h, r, n] = self.q.shape()[..] else {
            unreachable!()
        };
        let p = self.v.shape()[4];
        let first = block * self.tile;
        let count = (t - first).min(self.tile);
        let grid = match op {
            0 | 2 => (b * h * p * n).div_ceil(128),
            1 => (b * count * h * r * p).div_ceil(128),
            3 => (b * count * h * r * n).div_ceil(128),
            _ => b * count * h,
        } as u32;
        let gpu = &self.q.gpu;
        let buffers = args.iter().map(|t| &*t.buffer).collect::<Vec<_>>();
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &gpu.0.mamba_scan[op],
                &[b, t, h, r, n, p, first, count].map(|v| v as u32),
                &buffers,
                [grid.min(65535), grid.div_ceil(65535)],
            )
        })
    }

    fn advance(&self, i: usize, before: &GpuTensor, last: &GpuTensor) -> Result<()> {
        self.dispatch(
            0,
            i,
            &[
                &self.k,
                &self.v,
                &self.abc,
                &self.prev,
                before,
                &self.history,
                last,
            ],
        )
    }

    pub(super) fn run(
        [q, k, v, abc, initial, prev]: [GpuTensor; 6],
        capture: bool,
    ) -> Result<(Self, GpuTensor, GpuTensor)> {
        let [b, t, h, r, n] = q.shape()[..] else {
            return Err(invalid("expected [B,T,H,R,N]"));
        };
        let &[bb, tt, hh, rr, p] = v.shape() else {
            return Err(invalid("expected [B,T,H,R,P]"));
        };
        let gpu = q.gpu.clone();
        let shape = [b, h, p, n];
        if [b, t, h, r] != [bb, tt, hh, rr]
            || k.shape() != q.shape()
            || abc.shape() != [b, t, h, 3]
            || initial.shape() != shape
            || prev.shape() != shape
        {
            return Err(invalid("invalid Mamba3 scan dimensions"));
        }
        for x in [&q, &k, &v, &abc, &initial, &prev] {
            gpu.check(x)?;
            if x.tokens.is_some() {
                return Err(invalid("Mamba3 requires dense FP32 operands"));
            }
        }
        // Only one block of states is materialized. Training checkpoints are
        // independent of the temporary buffer used for adjoint recomputation.
        let bytes = gpu.bytes(&shape)?;
        let capacity = (gpu.0.limit.min(32 << 20) / bytes).max(1) as usize;
        let tile = if capture && t > 32 {
            t.isqrt().max(16)
        } else {
            t
        }
        .min(capacity);
        let history = gpu.allocate(&[b, tile, h, p, n])?;
        let out = gpu.allocate(v.shape())?;
        let mut scan = Self {
            q,
            k,
            v,
            abc,
            prev,
            tile,
            saved: vec![],
            history,
        };
        let mut last = initial;
        let mut spare = None;
        for i in 0..t.div_ceil(tile) {
            let next = if let Some(x) = spare.take() {
                x
            } else {
                gpu.allocate(&shape)?
            };
            scan.advance(i, &last, &next)?;
            scan.dispatch(1, i, &[&scan.q, &scan.history, &out])?;
            if capture {
                scan.saved.push(last);
            } else if i > 0 {
                spare = Some(last);
            }
            last = next;
        }
        Ok((scan, out, last))
    }

    pub(super) fn backward(
        &self,
        dy: &GpuTensor,
        terminal: Option<&GpuTensor>,
    ) -> Result<Derivatives> {
        let gpu = &self.q.gpu;
        let shape = self.prev.shape();
        let seed = match terminal {
            Some(seed) => seed.clone(),
            None => gpu.allocate(shape)?,
        };
        let carry = gpu.allocate(shape)?;
        let ds = gpu.allocate(self.history.shape())?;
        let dkv = gpu.allocate(self.history.shape())?;
        let dq = gpu.allocate(self.q.shape())?;
        let dk = gpu.allocate(self.k.shape())?;
        let dv = gpu.allocate(self.v.shape())?;
        let dc = gpu.allocate(self.abc.shape())?;
        let last = self.saved.len() - 1;
        for (i, before) in self.saved.iter().enumerate().rev() {
            if i != last {
                self.advance(i, before, &self.saved[i + 1])?;
            }
            self.dispatch(2, i, &[&self.q, dy, &self.abc, &seed, &carry, &ds, &dkv])?;
            self.dispatch(3, i, &[dy, &self.v, &self.history, &dkv, &dq, &dk])?;
            self.dispatch(1, i, &[&self.k, &dkv, &dv])?;
            self.dispatch(
                4,
                i,
                &[
                    &self.k,
                    &self.v,
                    &self.history,
                    &self.prev,
                    before,
                    &ds,
                    &dc,
                ],
            )?;
        }
        let first = self.abc.narrow(1, 0, 1)?;
        let factor = |col| {
            first
                .narrow(3, col, 1)?
                .reshape(&[shape[0], shape[1], 1, 1])
        };
        Ok(Derivatives {
            q: dq,
            k: dk,
            v: dv,
            abc: dc,
            initial: carry.mul(&factor(0)?)?,
            prev: carry.mul(&factor(1)?)?,
        })
    }
}

impl GpuTensor {
    /// Rotate Q and K before calling this trapezoidal SSM scan. Input order follows nn::mamba3_scan.
    pub fn mamba3_scan(
        &self,
        k: &Self,
        v: &Self,
        abc: &Self,
        initial: &Self,
        previous_kv: &Self,
    ) -> Result<(Self, Self)> {
        self.gpu.segment(|| {
            let (_, y, last) = Scan::run(
                [self, k, v, abc, initial, previous_kv].map(Clone::clone),
                false,
            )?;
            Ok((y, last))
        })
    }
}
