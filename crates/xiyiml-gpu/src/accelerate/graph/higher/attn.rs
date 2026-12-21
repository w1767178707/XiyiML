//! Attention forward-over-reverse. Grouped heads use a broadcast axis so
//! that no repeated K/V tensors or physical matrix transposes are needed.
use super::*;

pub(super) struct Attention {
    q: Dual,
    k: Dual,
    v: Dual,
    p: Dual,
    scale: f32,
    packed: usize,
    groups: usize,
}

impl Dual {
    fn matrix(&self, rhs: &Self, ta: bool, tb: bool) -> Result<Self> {
        let mm = |a: &GpuTensor, b: &GpuTensor| a.matrix_product(b, ta, tb);
        Ok(Self(
            mm(&self.0, &rhs.0)?,
            mm(&self.1, &rhs.0)?.add(&mm(&self.0, &rhs.1)?)?,
        ))
    }

    fn unpack(&self, packed: usize) -> Result<Self> {
        if packed > 0 {
            self.map(|t| t.split_heads(packed))
        } else {
            Ok(self.clone())
        }
    }

    fn grouped(self, groups: usize, kv: bool) -> Result<Self> {
        if groups == 1 {
            Ok(self)
        } else if kv {
            self.map(|t| t.unsqueeze(-3))
        } else {
            self.map(|t| t.unflatten(-3, &[-1, groups as isize]))
        }
    }

    fn restore_heads(self, groups: usize, packed: usize) -> Result<Self> {
        let mut out = self;
        if groups > 1 {
            out = out.map(|t| t.flatten_range(-4, -3))?;
        }
        if packed > 0 {
            out = out.map(GpuTensor::merge_heads)?;
        }
        Ok(out)
    }
}

impl Attention {
    pub(super) fn forward(
        q: &Dual,
        k: &Dual,
        v: &Dual,
        options: nn::AttentionOptions,
        packed: usize,
        mask: Option<&GpuTensor>,
    ) -> Result<(Dual, Self)> {
        let q = q.unpack(packed)?;
        let k = k.unpack(packed)?;
        let v = v.unpack(packed)?;
        let (p, dp, scale) =
            q.0.gpu
                .attention_probability_jvp([&q.0, &k.0, &v.0], [&q.1, &k.1], mask, options)?;
        let heads = |x: &Dual| x.0.shape()[x.0.shape().len() - 3];
        let groups = if options.enable_gqa {
            heads(&q) / heads(&k)
        } else {
            1
        };
        let p = Dual(p, dp).grouped(groups, false)?;
        let q = q.grouped(groups, false)?;
        let k = k.grouped(groups, true)?;
        let v = v.grouped(groups, true)?;
        let y = p.matrix(&v, false, false)?.restore_heads(groups, packed)?;
        Ok((
            y,
            Self {
                q,
                k,
                v,
                p,
                scale,
                packed,
                groups,
            },
        ))
    }

    pub(super) fn backward(self, g: Dual) -> Result<[Dual; 3]> {
        let Self {
            q,
            k,
            v,
            p,
            scale,
            packed,
            groups,
        } = self;
        let g = g.unpack(packed)?.grouped(groups, false)?;
        let gp = g.matrix(&v, false, true)?;
        let gs = p.softmax_pullback(&gp, scale)?;
        let restore = |grad: Dual, x: &Dual| {
            grad.map(|t| t.fold_to(x.0.shape()))?
                .restore_heads(groups, packed)
        };
        Ok([
            restore(gs.matrix(&k, false, false)?, &q)?,
            restore(gs.matrix(&q, true, false)?, &k)?,
            restore(p.matrix(&g, true, false)?, &v)?,
        ])
    }
}
