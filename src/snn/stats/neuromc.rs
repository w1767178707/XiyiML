//! NeuroMC-style 32 nm compute and data movement estimates. Each explicit
//! fragment describes one forward, gradient or optimizer stage. Costs use
//! the paper configuration, excluding DRAM, NoC and SRAM high-side accesses.
use super::{Result, Signal, invalid, overflow};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Forward,
    Backward,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SynapsePass {
    Forward { reuse_weights: bool },
    InputGradient,
    WeightGradient,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Update {
    Adam,
    AdamW,
    Sgd {
        momentum: bool,
        weight_decay: bool,
        momentum_buffer: bool,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct Geometry {
    pub batch: u64,
    pub steps: u64,
    pub in_channels: u64,
    pub out_channels: u64,
    pub input: [u64; 2],
    pub output: [u64; 2],
    pub kernel: [u64; 2],
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Access {
    pub bits: u64,
    pub energy_pj: f64,
}
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Traffic {
    pub read_high_to_low: Access,
    pub write_high_to_low: Access,
    pub read_low_to_high: Access,
    pub write_low_to_high: Access,
}
impl Traffic {
    pub fn energy_pj(&self) -> f64 {
        self.read_high_to_low.energy_pj
            + self.write_high_to_low.energy_pj
            + self.read_low_to_high.energy_pj
            + self.write_low_to_high.energy_pj
    }
    fn accumulate(&mut self, other: Self) -> Result<()> {
        for (a, b) in [
            (&mut self.read_high_to_low, other.read_high_to_low),
            (&mut self.write_high_to_low, other.write_high_to_low),
            (&mut self.read_low_to_high, other.read_low_to_high),
            (&mut self.write_low_to_high, other.write_low_to_high),
        ] {
            super::add(&mut a.bits, b.bits, 1)?;
            a.energy_pj += b.energy_pj;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Estimate {
    pub mac: u64,
    pub mux: u64,
    pub add: u64,
    pub mul: u64,
    pub compare: u64,
    pub sqrt: u64,
    pub mac_pj: f64,
    pub registers: Traffic,
    pub sram: Traffic,
}

fn checked(v: u128) -> Result<u64> {
    u64::try_from(v).map_err(|_| overflow())
}
fn product(values: &[u64]) -> Result<u128> {
    if values.contains(&0) {
        return Err(invalid("NeuroMC loop extents must be positive"));
    }
    values
        .iter()
        .try_fold(1u64, |a, &b| a.checked_mul(b).ok_or_else(overflow))
        .map(u128::from)
}
fn traffic(bits: [u128; 4], energy: [f64; 4]) -> Result<Traffic> {
    let access = |i: usize| -> Result<Access> {
        Ok(Access {
            bits: checked(bits[i])?,
            energy_pj: energy[i],
        })
    };
    Ok(Traffic {
        read_high_to_low: access(0)?,
        write_high_to_low: access(1)?,
        read_low_to_high: access(2)?,
        write_low_to_high: access(3)?,
    })
}
fn registers(bits: [u128; 4]) -> Result<Traffic> {
    traffic(bits, bits.map(|b| b as f64 * 0.00901 * 2. / 7.1))
}
fn memory(read: u128, write: u128, read_pj: f64, write_pj: f64) -> Result<Traffic> {
    traffic([read, 0, 0, write], [read_pj, 0., 0., write_pj])
}
fn sram(read: u128, write: u128, r_cost: f64, w_cost: f64) -> Result<Traffic> {
    memory(
        read,
        write,
        read as f64 / 256. * r_cost,
        write as f64 / 256. * w_cost,
    )
}
const WEIGHT: f64 = 5.302477904;
const ACTIVATION: f64 = 5.792676768;
const SPIKE: f64 = 0.44854798;
const MEMBRANE: f64 = 92.68282828 / 16.;
const MASK: f64 = 7.176767677 / 16.;
const WEIGHT_CAPACITY_BITS: u128 = 18432 * 256;

impl Geometry {
    pub fn linear(batch: u64, steps: u64, in_channels: u64, out_channels: u64) -> Self {
        Self {
            batch,
            steps,
            in_channels,
            out_channels,
            input: [1; 2],
            output: [1; 2],
            kernel: [1; 2],
        }
    }
    pub fn synapse(self, pass: SynapsePass, signal: Signal) -> Result<Estimate> {
        let Self {
            batch,
            steps,
            in_channels: c,
            out_channels: k,
            input: [ih, iw],
            output: [oh, ow],
            kernel: [kh, kw],
        } = self;
        let n = product(&[batch, steps, c, k, oh, ow, kh, kw])?;
        let w = product(&[c, k, kh, kw])?;
        let x = product(&[batch, steps, c, ih, iw])?;
        let binary = signal == Signal::Spikes && pass != SynapsePass::InputGradient;
        let i = if binary { 1 } else { 16 };
        let mut estimate = Estimate {
            mac: n as u64,
            mac_pj: n as f64 * (0.548 + if binary { 0.548 / 16. } else { 0.812 }),
            ..Default::default()
        };
        if pass == SynapsePass::WeightGradient {
            let inputs = n.div_ceil(cmp16(k));
            let weights = n.div_ceil(cmp16(c));
            estimate.registers =
                registers([n * (i + 16) + (n - w) * 16, n * (i + 16), w * 16, n * 16])?;
            let read_pj = inputs as f64 * if binary { SPIKE } else { ACTIVATION }
                + weights as f64 * ACTIVATION;
            estimate.sram = memory(
                inputs * i + weights * 16,
                w * 16,
                read_pj,
                w as f64 * WEIGHT,
            )?;
        } else {
            let backward = pass == SynapsePass::InputGradient;
            let out = if backward {
                x
            } else {
                product(&[batch, steps, k, oh, ow])?
            };
            let reduction = if backward { k } else { c };
            let chunks = product(&[reduction.div_ceil(16), kh, kw])?;
            let stream = u128::from(checked(out * chunks)?);
            let partial = stream - out;
            let weights = if matches!(
                pass,
                SynapsePass::Forward {
                    reuse_weights: true
                }
            ) && w * 16 <= WEIGHT_CAPACITY_BITS
            {
                0
            } else {
                w
            };
            estimate.registers = registers([
                n * i + weights * 16 + n.saturating_sub(out) * 16,
                n * i + weights * 16 + n * 16,
                n * 16,
                partial * 16,
            ])?;
            let input_cost = if backward {
                ACTIVATION
            } else if binary {
                SPIKE
            } else {
                WEIGHT
            };
            estimate.sram = memory(
                weights * 16 + stream * i + partial * 16,
                stream * 16,
                weights as f64 * WEIGHT + stream as f64 * input_cost + partial as f64 * ACTIVATION,
                stream as f64 * ACTIVATION,
            )?;
        }
        Ok(estimate)
    }

    fn sites(self, phase: Phase) -> Result<(u128, u128)> {
        let (channels, [h, w]) = match phase {
            Phase::Forward => (self.out_channels, self.output),
            Phase::Backward => (self.in_channels, self.input),
        };
        Ok((
            product(&[self.batch, self.steps, channels, h, w])?,
            product(&[self.steps, channels])?,
        ))
    }
    pub fn soma(self, phase: Phase) -> Result<Estimate> {
        let (n, _) = self.sites(phase)?;
        let forward = phase == Phase::Forward;
        let (read, write, r_energy, w_energy) = if forward {
            (
                33,
                34,
                ACTIVATION + MEMBRANE + MASK,
                ACTIVATION + MEMBRANE + 2. * MASK,
            )
        } else {
            (50, 16, ACTIVATION + 2. * MEMBRANE + 2. * MASK, MEMBRANE)
        };
        Ok(Estimate {
            mux: checked(n)?,
            add: checked(n * if forward { 1 } else { 2 })?,
            mul: checked(n * if forward { 1 } else { 4 })?,
            compare: if forward { checked(n * 3)? } else { 0 },
            registers: registers([n * read, 0, 0, n * write])?,
            sram: memory(
                n * read,
                n * write,
                n as f64 * r_energy,
                n as f64 * w_energy,
            )?,
            ..Default::default()
        })
    }

    pub fn batch_norm(self, phase: Phase) -> Result<Estimate> {
        let (n, t) = self.sites(phase)?;
        let (add, mul, sqrt, reads, writes) = match phase {
            Phase::Forward => (
                3 * n + 2 * t,
                3 * n + 4 * t,
                t,
                2 * n + 6 * t,
                2 * n + 3 * t,
            ),
            Phase::Backward => (7 * n, 3 * n + 22 * t, 0, 8 * n + 8 * t, 2 * n + 5 * t),
        };
        Ok(Estimate {
            add: checked(add)?,
            mul: checked(mul)?,
            sqrt: checked(sqrt)?,
            registers: registers([16 * reads, 0, 0, 16 * writes])?,
            sram: sram(16 * reads, 16 * writes, 46.976, 45.96)?,
            ..Default::default()
        })
    }
}

fn cmp16(v: u64) -> u128 {
    u128::from(v.min(16))
}

impl Estimate {
    pub fn primitive_pj(&self) -> f64 {
        self.mux as f64 * (0.548 / 16.)
            + self.add as f64 * 0.548
            + self.mul as f64 * 0.812
            + self.compare as f64 * 0.056
            + self.sqrt as f64 * 0.514
    }
    pub fn total_pj(&self) -> f64 {
        self.mac_pj + self.primitive_pj() + self.registers.energy_pj() + self.sram.energy_pj()
    }
    pub fn accumulate(&mut self, rhs: Self) -> Result<()> {
        let mut result = *self;
        for (v, n) in [
            (&mut result.mac, rhs.mac),
            (&mut result.mux, rhs.mux),
            (&mut result.add, rhs.add),
            (&mut result.mul, rhs.mul),
            (&mut result.compare, rhs.compare),
            (&mut result.sqrt, rhs.sqrt),
        ] {
            super::add(v, n, 1)?;
        }
        result.mac_pj += rhs.mac_pj;
        result.registers.accumulate(rhs.registers)?;
        result.sram.accumulate(rhs.sram)?;
        if !result.total_pj().is_finite() {
            return Err(overflow());
        }
        *self = result;
        Ok(())
    }
    /// `channels` and `weights` correspond to NeuroMC optimizer loop extents KT and FYFXKC.
    /// The Adam family models paired per-channel scale and bias variables.
    pub fn optimizer(update: Update, channels: u64, weights: u64) -> Result<Self> {
        let c = u128::from(channels);
        let w = u128::from(weights);
        let mut estimate = Self::default();
        let (reads, writes) = match update {
            Update::Adam | Update::AdamW => {
                let n = 2 * c + w;
                estimate.add = checked(4 * n)?;
                estimate.mul = checked(11 * n)?;
                estimate.sqrt = checked(n)?;
                estimate.registers = registers([6 * n * 32, 0, 0, 5 * n * 32])?;
                (6 * n * 32, 5 * n * 32)
            }
            Update::Sgd {
                momentum,
                weight_decay,
                momentum_buffer,
            } => {
                if momentum_buffer && !momentum {
                    return Err(invalid("SGD momentum buffer requires momentum"));
                }
                let n = c + w;
                let operations = 1 + u128::from(weight_decay) + u128::from(momentum_buffer);
                estimate.add = checked(n * operations)?;
                estimate.mul = estimate.add;
                (
                    (2 + u128::from(momentum_buffer)) * n * 32,
                    (1 + u128::from(momentum)) * n * 32,
                )
            }
        };
        estimate.sram = sram(reads, writes, 458.1830181, 375.0422185)?;
        Ok(estimate)
    }
}
