use super::*;

#[derive(Clone, Copy, PartialEq)]
enum Mapping {
    Repeat(usize),
    Flip,
    Shift(usize),
}

struct Span {
    outer: usize,
    width: usize,
    mapping: Mapping,
}

// Each nontrivial source axis is at least two wide, or increases the
// destination size by at least two. Unit axes cannot inflate recursion depth.
fn write<T: Copy>(
    base: usize,
    size: usize,
    dst: &mut [T],
    plan: &[Span],
    copy: &impl Fn(usize, &mut [T], bool),
) {
    let Some((span, tail)) = plan.split_first() else {
        copy(base, dst, false);
        return;
    };
    let repeats = match span.mapping {
        Mapping::Repeat(n) => n,
        _ => 1,
    };
    let size = size / span.outer;
    let output = dst.len() / span.outer;
    let period = output / repeats;
    let block = size / span.width;
    for (row, dst) in dst.chunks_exact_mut(output).enumerate() {
        let base = base + row * size;
        let first = &mut dst[..period];
        match span.mapping {
            Mapping::Repeat(_) if tail.is_empty() => copy(base, first, false),
            Mapping::Shift(k) if tail.is_empty() => {
                let split = k * block;
                copy(base + size - split, &mut first[..split], false);
                copy(base, &mut first[split..], false);
            }
            Mapping::Flip if block == 1 && tail.is_empty() => {
                copy(base, first, true);
            }
            mapping => {
                for (i, out) in first.chunks_exact_mut(period / span.width).enumerate() {
                    let position = match mapping {
                        Mapping::Shift(k) if i < k => span.width - k + i,
                        Mapping::Shift(k) => i - k,
                        Mapping::Flip => span.width - i - 1,
                        Mapping::Repeat(_) => i,
                    };
                    write(base + position * block, block, out, tail, copy);
                }
            }
        }
        let mut filled = period;
        while filled < dst.len() {
            let n = filled.min(dst.len() - filled);
            dst.copy_within(..n, filled);
            filled += n;
        }
    }
}

impl Tensor {
    fn reindex(&self, axes: Vec<Mapping>) -> Result<Self> {
        let mut shape = Vec::with_capacity(axes.len());
        shape.resize(axes.len() - self.ndim(), 1);
        shape.extend_from_slice(self.shape_ref());
        let mut plan: Vec<Span> = Vec::new();
        let mut contiguous = 1usize;
        for (n, op) in shape.iter_mut().zip(axes) {
            let width = *n;
            if let Mapping::Repeat(r) = op {
                *n = n
                    .checked_mul(r)
                    .ok_or_else(|| Error::InvalidShape("repeat overflow".into()))?;
            }
            if matches!(op, Mapping::Shift(0) | Mapping::Repeat(1))
                || width == 1 && op == Mapping::Flip
            {
                contiguous = contiguous.saturating_mul(width);
                continue;
            }
            // Reversing adjacent axes is one reversal of the flattened span.
            if op == Mapping::Flip
                && contiguous == 1
                && let Some(previous) = plan.last_mut()
                && previous.mapping == op
            {
                previous.width = previous.width.saturating_mul(width);
                continue;
            }
            plan.push(Span {
                outer: contiguous,
                width,
                mapping: op,
            });
            contiguous = 1;
        }
        let n = elements(&shape)?;
        if n == 0 {
            return self.take_map(Vec::new(), shape);
        }
        if self.dtype() == DType::F32 && (!is_grad_enabled() || !self.requires_grad()) {
            return Self::cpu_f32_destination(shape, |dst| {
                self.with_f32_data(|src| {
                    write(0, src.len(), dst, &plan, &|base, part, rev| {
                        let chunk = &src[base..][..part.len()];
                        if rev {
                            for (y, &v) in part.iter_mut().zip(chunk.iter().rev()) {
                                *y = v;
                            }
                        } else {
                            part.copy_from_slice(chunk);
                        }
                    })
                })
            });
        }
        let mut map = vec![0; n];
        write(0, self.numel(), &mut map, &plan, &|base, part, rev| {
            let len = part.len();
            for (idx, slot) in part.iter_mut().enumerate() {
                *slot = base + if rev { len - 1 - idx } else { idx };
            }
        });
        self.take_map(map, shape)
    }

    pub fn flip(&self, dims: &[isize]) -> Result<Self> {
        let mut axes = vec![Mapping::Shift(0); self.ndim()];
        for &dim in dims {
            let d = axis(dim, self.ndim())?;
            if axes[d] == Mapping::Flip {
                return Err(Error::InvalidArgument(
                    "flip dimensions must be unique".into(),
                ));
            }
            axes[d] = Mapping::Flip;
        }
        self.reindex(axes)
    }

    /// Empty dims flatten the tensor first. Repeated axes combine their shifts.
    pub fn roll(&self, shifts: &[isize], dims: &[isize]) -> Result<Self> {
        if dims.is_empty() {
            if shifts.len() != 1 {
                return Err(Error::InvalidArgument(
                    "flattened roll needs one shift".into(),
                ));
            }
            return self.flatten()?.roll(shifts, &[0])?.reshape(&self.shape());
        }
        if shifts.len() != dims.len() {
            return Err(Error::InvalidArgument("roll shifts/dims differ".into()));
        }
        let mut offsets = vec![0; self.ndim()];
        let shape = self.shape();
        for (&shift, &dim) in shifts.iter().zip(dims) {
            let a = axis(dim, self.ndim())?;
            if self.numel() != 0 {
                offsets[a] = (offsets[a] + shift.rem_euclid(shape[a] as isize) as usize) % shape[a];
            }
        }
        self.reindex(offsets.into_iter().map(Mapping::Shift).collect())
    }

    pub fn repeat(&self, repeats: &[usize]) -> Result<Self> {
        if repeats.len() < self.ndim() {
            return Err(Error::InvalidShape("repeat rank too small".into()));
        }
        self.reindex(repeats.iter().copied().map(Mapping::Repeat).collect())
    }
}
