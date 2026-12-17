use super::*;

impl GpuTensor {
    fn slots(&self, n: usize) -> Result<usize> {
        if self.tokens.is_some() || self.shape.is_empty() || n == 0 {
            return Err(invalid("expected time-major F32 input and nonzero slots"));
        }
        Ok(self.shape[0])
    }

    /// Sum consecutive time bins, retaining a partial last bin.
    pub fn temporal_bin_sum(&self, slots: usize) -> Result<Self> {
        self.bin_slots(slots, false)
    }

    fn bin_slots(&self, slots: usize, average: bool) -> Result<Self> {
        let t = self.slots(slots)?;
        if slots == 1 {
            return Ok(self.clone());
        }
        if slots >= t {
            return if average {
                self.mean_dim(0, true)
            } else {
                self.sum_dim(0, true)
            };
        }
        let mut shape = self.shape.clone();
        shape[0] = t.div_ceil(slots);
        let mut p = [0; 40];
        p[1] = if average { 6 } else { 5 };
        p[2] = t as u32;
        p[3] = (self.numel() / t) as u32;
        p[4] = slots as u32;
        self.layout_result(&shape, p, None)
    }

    pub fn temporal_bin_sum_vjp(&self, slots: usize, grad: &Self) -> Result<Self> {
        let t = self.slots(slots)?;
        self.check_bins(grad, t.div_ceil(slots))?;
        grad.expand_slices(0, slots.min(t), Some(t), false)
    }

    /// Expand finite counts into consecutive binary slots in time-major order.
    pub fn spike_count_to_binary(&self, slots: usize) -> Result<Self> {
        self.slots(slots)?;
        if slots > 1 << 24 {
            return Err(invalid("slot indices exceed F32 precision"));
        }
        self.expand_slices(0, slots, None, true)
    }

    /// The straight-through derivative is the mean over each group of slots.
    pub fn spike_count_to_binary_vjp(&self, slots: usize, grad: &Self) -> Result<Self> {
        let t = self.slots(slots)?;
        if slots > 1 << 24 {
            return Err(invalid("slot indices exceed F32 precision"));
        }
        self.check_bins(
            grad,
            t.checked_mul(slots)
                .ok_or_else(|| invalid("slot count overflow"))?,
        )?;
        grad.bin_slots(slots, true)
    }

    fn check_bins(&self, grad: &Self, n: usize) -> Result<()> {
        self.gpu.check(grad)?;
        if grad.tokens.is_some()
            || grad.shape.first() != Some(&n)
            || self.shape[1..] != grad.shape[1..]
        {
            return Err(invalid("invalid time bin gradient"));
        }
        Ok(())
    }

    /// Saturating round-to-even counts for finite F32 inputs.
    pub fn multi_level_spike_count(&self, maximum: usize) -> Result<Self> {
        self.levels(maximum, None, None)
    }
    pub fn multi_level_spike_count_vjp(
        &self,
        maximum: usize,
        window: Option<(f64, f64)>,
        grad: &Self,
    ) -> Result<Self> {
        self.levels(maximum, window, Some(grad))
    }

    pub(super) fn levels(
        &self,
        maximum: usize,
        window: Option<(f64, f64)>,
        grad: Option<&Self>,
    ) -> Result<Self> {
        let (lo, hi) = window.unwrap_or((0., maximum as f64));
        if !(1..=1 << 24).contains(&maximum) || !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(invalid("invalid F32 spike count or gradient window"));
        }
        let mut p = [0; 40];
        p[1] = if grad.is_some() { 8 } else { 7 };
        p[4] = maximum as u32;
        // Round inward so an F32 sample just outside an F64 bound stays outside.
        let (a, b) = (lo as f32, hi as f32);
        p[5] = if f64::from(a) < lo { a.next_up() } else { a }.to_bits();
        p[6] = if f64::from(b) > hi { b.next_down() } else { b }.to_bits();
        self.layout_result(self.shape(), p, grad)
    }
}
