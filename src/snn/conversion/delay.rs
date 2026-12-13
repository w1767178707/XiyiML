use super::{Converted, Pass, invalid, storage_scalar, validate};
use crate::{Result, Tensor, no_grad};

impl Converted<'_> {
    /// Estimate the readout start by probing clipped analogue activations.
    /// A short horizon keeps the last five frames, matching SpikingJelly.
    /// Probes do not consume or reset any streaming voltages.
    pub fn estimate_delay_start(&self, batches: &[Tensor], steps: usize) -> Result<usize> {
        self.check()?;
        if steps == 0 {
            return Err(invalid("delay estimation requires a positive time horizon"));
        }
        if batches.is_empty() {
            return Ok(0);
        }
        no_grad(|| {
            let mut ratios = vec![0.; self.scales.len()];
            for batch in batches {
                let mut slots = self.prepare(batch)?;
                self.execute(Pass::All, &mut slots, |i, x, capped| {
                    let dtype = x.dtype();
                    let round = |v| storage_scalar(v, dtype);
                    let mut data = x.data();
                    if data.is_empty() {
                        return Err(invalid("empty delay probe activation"));
                    }
                    let mut peak = 0f64;
                    let mut charge = 0f64;
                    let scalar = self.scales[i].1;
                    let inverse = scalar.recip();
                    let (stride, gains, scales, required) = if let Some(tables) = &self.channels {
                        let c = &tables[i];
                        (c.stride(x)?, c.gains.as_slice(), c.scales.as_slice(), 0.5)
                    } else {
                        (
                            x.numel(),
                            std::slice::from_ref(&inverse),
                            std::slice::from_ref(&scalar),
                            1.,
                        )
                    };
                    let n = scales.len();
                    let mut sums = vec![0.; n];
                    let count = (data.len() / n) as f64;
                    for (j, row) in data.chunks_exact_mut(stride).enumerate() {
                        let ch = j % n;
                        let gain = gains[ch];
                        let scale = round(scales[ch]);
                        charge = charge.max(round(required * scale));
                        for v in row {
                            if !v.is_finite() {
                                return Err(invalid("nonfinite delay probe input"));
                            }
                            let raw = if capped { v.clamp(0., 6.) } else { v.max(0.) };
                            let u = round(raw * gain);
                            let y = round(u * scale);
                            if !y.is_finite() {
                                return Err(invalid("nonfinite delay probe activation"));
                            }
                            sums[ch] += y;
                            *v = round(u.min(1.) * scale);
                        }
                    }
                    for sum in sums {
                        peak = peak.max(round(sum / count));
                    }
                    if peak > 0. {
                        ratios[i] += round(charge / peak);
                    }
                    Tensor::new_with_dtype(data, x.shape(), dtype)
                })?;
                validate(slots[self.output].as_ref().expect("graph output"))?;
            }
            let raw = ratios
                .into_iter()
                .map(|v| v / batches.len() as f64)
                .sum::<f64>()
                .ceil() as usize;
            Ok(if raw.saturating_add(4) > steps {
                steps.saturating_sub(5)
            } else {
                raw.min(steps - 1)
            })
        })
    }
}
