use super::{HhCable, HhConfig};
use crate::{DType, Error, Result};

/// Physical channel parameters of a single compartment. Conductance densities
/// are in mS/cm², reversal potentials in mV and capacitance in µF/cm². The
/// dimensionless rate multipliers scale both opening and closing of each gate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HhMembrane {
    pub g_na: f64,
    pub g_k: f64,
    pub g_leak: f64,
    pub e_na: f64,
    pub e_k: f64,
    pub e_leak: f64,
    pub capacitance: f64,
    pub rate_m: f64,
    pub rate_h: f64,
    pub rate_n: f64,
}

impl HhMembrane {
    fn decode(base: &HhConfig, row: &[f64; 10]) -> Self {
        Self {
            g_na: base.g_na * row[0].exp(),
            g_k: base.g_k * row[1].exp(),
            g_leak: base.g_leak * row[2].exp(),
            e_na: row[3],
            e_k: row[4],
            e_leak: row[5],
            capacitance: base.capacitance * row[6].exp(),
            rate_m: base.rate_scale * row[7].exp(),
            rate_h: base.rate_scale * row[8].exp(),
            rate_n: base.rate_scale * row[9].exp(),
        }
    }

    fn encode(self, base: &HhConfig, dtype: DType) -> Result<[f64; 10]> {
        let gain = |value: f64, reference: f64| {
            if reference == 0. && value == 0. {
                0.
            } else {
                (value / reference).ln()
            }
        };
        let row = [
            gain(self.g_na, base.g_na),
            gain(self.g_k, base.g_k),
            gain(self.g_leak, base.g_leak),
            self.e_na,
            self.e_k,
            self.e_leak,
            gain(self.capacitance, base.capacitance),
            gain(self.rate_m, base.rate_scale),
            gain(self.rate_h, base.rate_scale),
            gain(self.rate_n, base.rate_scale),
        ];
        if row
            .iter()
            .any(|&v| !v.is_finite() || (dtype == DType::F32 && !(v as f32).is_finite()))
        {
            return Err(Error::InvalidArgument("HH membrane requires finite voltages and positive gains. Disabled base channels must stay zero".into()));
        }
        Ok(row)
    }
}

impl HhCable {
    /// Read the current physical parameters in morphology order. After device
    /// training, synchronize the model before inspecting the host parameters.
    pub fn membranes(&self) -> Vec<HhMembrane> {
        self.channels
            .data()
            .as_chunks::<10>()
            .0
            .iter()
            .map(|row| HhMembrane::decode(self.base(), row))
            .collect()
    }

    /// Edit by compartment index in physical units. All rows are checked before
    /// assigning a single new value. Unedited entries retain their exact bits.
    pub fn edit_membranes(&self, mut edit: impl FnMut(usize, &mut HhMembrane)) -> Result<()> {
        let mut values = self.channels.data();
        let mut changed = false;
        for (index, row) in values.as_chunks_mut::<10>().0.iter_mut().enumerate() {
            let before = HhMembrane::decode(self.base(), row);
            let mut after = before;
            edit(index, &mut after);
            if before != after {
                let new = after.encode(self.base(), self.channels.dtype())?;
                let old = before.encode(self.base(), self.channels.dtype())?;
                for i in 0..10 {
                    if old[i] != new[i] {
                        row[i] = new[i];
                        changed = true;
                    }
                }
            }
        }
        if changed {
            self.channels.assign(&values)?;
        }
        Ok(())
    }
}
