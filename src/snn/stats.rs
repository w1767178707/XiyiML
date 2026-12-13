//! Forward workload counters. Observed activity, logical operations and estimated
//! energy are distinct from measured wall time and CPU hardware counters.
mod conv;
pub mod neuromc;
mod operations;
pub use operations::Operations;
mod sequential;
pub use sequential::{Inspector, When};
pub mod spikesim;

use crate::{DType, Error, Result, Tensor, nn};
use std::time::{Duration, Instant};

fn invalid(msg: &str) -> Error {
    Error::InvalidArgument(msg.into())
}

fn overflow() -> Error {
    invalid("SNN workload count overflow")
}

fn add(target: &mut u64, count: u64, factor: u64) -> Result<()> {
    *target = count
        .checked_mul(factor)
        .and_then(|v| target.checked_add(v))
        .ok_or_else(overflow)?;
    Ok(())
}

fn bytes(t: &Tensor) -> u64 {
    t.numel() as u64 * t.dtype().element_size() as u64
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Signal {
    /// Signed integer event counts. A burst contributes its absolute multiplicity.
    Spikes,
    /// Finite continuous values, including currents before the first spiking layer.
    Analog,
}

#[derive(Clone, Copy, Default)]
struct Site {
    active: u64,
    events: u64,
}

// Fold leading batch/time axes once. Work on the connection graph then depends
// only on spatial extent and channel count, independent of sequence length.
fn activity(input: &Tensor, sites: usize, signal: Signal) -> Result<Vec<Site>> {
    let mut result = vec![Site::default(); sites];
    if input.dtype() == DType::I64 {
        for (i, v) in input.data_i64()?.into_iter().enumerate() {
            let site = &mut result[i % sites];
            site.active += u64::from(v != 0);
            if signal == Signal::Spikes {
                add(&mut site.events, v.unsigned_abs(), 1)?;
            }
        }
    } else {
        for (i, v) in input.data().into_iter().enumerate() {
            if !v.is_finite() {
                return Err(invalid("nonfinite SNN activity"));
            }
            let site = &mut result[i % sites];
            site.active += u64::from(v != 0.);
            if signal == Signal::Spikes {
                if v.fract() != 0. || v.abs() >= u64::MAX as f64 {
                    return Err(invalid("spikes must be integer counts in range"));
                }
                add(&mut site.events, v.abs() as u64, 1)?;
            }
        }
    }
    Ok(result)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerStats {
    /// Synapse input sites, excluding neuron inputs to avoid re-counting currents.
    pub input_sites: u64,
    pub active_inputs: u64,
    pub spike_input_sites: u64,
    pub input_events: u64,
    pub emission_sites: u64,
    pub active_emissions: u64,
    pub emitted_events: u64,
    pub weights: u64,
    pub nonzero_weights: u64,
    /// Dense reference including padded zeros.
    pub dense_macs: u64,
    /// Real input-to-output edges including zero-valued weights.
    pub valid_connections: u64,
    /// Edges with nonzero weights, including silent input sites.
    pub nonzero_connections: u64,
    /// Edges with both nonzero weights and nonzero inputs, before burst expansion.
    pub active_connections: u64,
    /// Event-driven accumulations, including repeated events within a frame.
    pub synaptic_acs: u64,
    /// Nonzero input-weight pairs on analog layers only.
    pub active_macs: u64,
    pub bias_adds: u64,
    pub neuron_updates: u64,
    /// Logical bytes per invocation. Shared parameters count once per call.
    pub parameter_bytes: u64,
    pub input_bytes: u64,
    pub output_bytes: u64,
    /// State footprint for one frame, summed across calls in a profile.
    pub state_bytes: u64,
    /// One state read and write per integration substep.
    pub state_traffic_bytes: u64,
}

impl LayerStats {
    fn synapse(
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        out_channels: usize,
        outputs: usize,
        sites: &[Site],
        signal: Signal,
    ) -> Result<Self> {
        if !weight.dtype().is_floating()
            || bias.is_some_and(|b| {
                b.dtype() != weight.dtype()
                    || b.shape() != [out_channels]
                    || b.data().iter().any(|v| !v.is_finite())
            })
        {
            return Err(invalid("invalid synapse parameters"));
        }
        let mut stats = Self {
            weights: weight.numel() as u64,
            input_sites: input.numel() as u64,
            spike_input_sites: if signal == Signal::Spikes {
                input.numel() as u64
            } else {
                0
            },
            bias_adds: if bias.is_some() { outputs as u64 } else { 0 },
            input_bytes: bytes(input),
            output_bytes: (outputs as u64)
                .checked_mul(weight.dtype().element_size() as u64)
                .ok_or_else(overflow)?,
            parameter_bytes: bytes(weight) + bias.map_or(0, bytes),
            ..Self::default()
        };
        for s in sites {
            stats.active_inputs += s.active;
            add(&mut stats.input_events, s.events, 1)?;
        }
        Ok(stats)
    }

    fn connect(&mut self, site: Site, fanout: u64, signal: Signal) -> Result<()> {
        add(&mut self.active_connections, site.active, fanout)?;
        match signal {
            Signal::Spikes => add(&mut self.synaptic_acs, site.events, fanout),
            Signal::Analog => add(&mut self.active_macs, site.active, fanout),
        }
    }

    /// Accepts [..., in_features]. Leading dimensions share the same weights.
    pub fn linear(input: &Tensor, layer: &nn::Linear, signal: Signal) -> Result<Self> {
        let (n, m) = (layer.in_features(), layer.out_features());
        if input.numel() == 0 || input.shape().last() != Some(&n) || layer.weight.shape() != [m, n]
        {
            return Err(invalid(
                "linear statistics require nonempty [..., in_features]",
            ));
        }
        let rows = input.numel() / n;
        let sites = activity(input, n, signal)?;
        let outputs = rows.checked_mul(m).ok_or_else(overflow)?;
        let mut stats = Self::synapse(
            input,
            &layer.weight,
            layer.bias.as_ref(),
            m,
            outputs,
            &sites,
            signal,
        )?;
        let mut fanout = vec![0u64; n];
        for row in layer.weight.data().chunks_exact(n) {
            for (&w, count) in row.iter().zip(&mut fanout) {
                if !w.is_finite() {
                    return Err(invalid("nonfinite synapse weight"));
                }
                *count += u64::from(w != 0.);
            }
        }
        for (site, degree) in sites.into_iter().zip(fanout) {
            stats.nonzero_weights += degree;
            stats.connect(site, degree, signal)?;
        }
        add(&mut stats.dense_macs, rows as u64, stats.weights)?;
        stats.valid_connections = stats.dense_macs;
        add(
            &mut stats.nonzero_connections,
            rows as u64,
            stats.nonzero_weights,
        )?;
        Ok(stats)
    }

    /// Time-major spike output, one equally sized current input and uniform state dtype.
    pub fn neuron(spikes: &Tensor, states: usize, substeps: usize) -> Result<Self> {
        if states == 0 || !spikes.dtype().is_floating() {
            return Err(invalid(
                "neuron statistics need floating spikes and positive state count",
            ));
        }
        let width = (states as u64)
            .checked_mul(spikes.dtype().element_size() as u64)
            .ok_or_else(overflow)?;
        Self::neuron_counts(spikes, bytes(spikes), width, substeps)
    }

    /// Use actual input and final-state tensors for multi-channel or mixed-precision cells.
    pub fn neuron_with_state(
        input: &Tensor,
        spikes: &Tensor,
        state: &[Tensor],
        substeps: usize,
    ) -> Result<Self> {
        let dims = spikes.shape();
        let inputs = input.shape();
        if dims.is_empty()
            || !inputs.starts_with(&dims)
            || inputs.len() > dims.len() + 1
            || input.numel() == 0
            || !input.dtype().is_floating()
            || !spikes.dtype().is_floating()
            || state.is_empty()
            || state
                .iter()
                .any(|s| !s.dtype().is_floating() || s.shape() != dims[1..])
        {
            return Err(invalid("neuron state must match one output frame"));
        }
        let width = state.iter().map(|s| s.dtype().element_size() as u64).sum();
        Self::neuron_counts(spikes, bytes(input), width, substeps)
    }

    fn neuron_counts(
        spikes: &Tensor,
        input_bytes: u64,
        state_width: u64,
        substeps: usize,
    ) -> Result<Self> {
        if spikes.ndim() == 0 || spikes.numel() == 0 || substeps == 0 {
            return Err(invalid(
                "expected nonempty time-major spikes and positive substeps",
            ));
        }
        let site = activity(spikes, 1, Signal::Spikes)?[0];
        let mut stats = Self {
            emission_sites: spikes.numel() as u64,
            active_emissions: site.active,
            emitted_events: site.events,
            input_bytes,
            output_bytes: bytes(spikes),
            ..Self::default()
        };
        add(
            &mut stats.neuron_updates,
            stats.emission_sites,
            substeps as u64,
        )?;
        add(
            &mut stats.state_bytes,
            stats.emission_sites / spikes.shape()[0] as u64,
            state_width,
        )?;
        add(
            &mut stats.state_traffic_bytes,
            stats.neuron_updates,
            state_width.checked_mul(2).ok_or_else(overflow)?,
        )?;
        Ok(stats)
    }

    /// Counts per neuron per frame. Rates can exceed one for bursts.
    pub fn firing_rate(&self) -> Option<f64> {
        (self.emission_sites > 0).then(|| self.emitted_events as f64 / self.emission_sites as f64)
    }
    pub fn input_rate(&self) -> Option<f64> {
        (self.spike_input_sites > 0)
            .then(|| self.input_events as f64 / self.spike_input_sites as f64)
    }
    pub fn checked_add(self, rhs: Self) -> Result<Self> {
        macro_rules! sum {
            ($($field:ident),*) => {
                Self { $($field: self.$field.checked_add(rhs.$field).ok_or_else(overflow)?),* }
            }
        }
        Ok(sum!(
            input_sites,
            active_inputs,
            spike_input_sites,
            input_events,
            emission_sites,
            active_emissions,
            emitted_events,
            weights,
            nonzero_weights,
            dense_macs,
            valid_connections,
            nonzero_connections,
            active_connections,
            synaptic_acs,
            active_macs,
            bias_adds,
            neuron_updates,
            parameter_bytes,
            input_bytes,
            output_bytes,
            state_bytes,
            state_traffic_bytes
        ))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Execution {
    Dense,
    /// Ideal zero skipping. Analog layers use MACs and spike layers use signed additions.
    EventDriven,
}

#[derive(Clone, Copy, Debug)]
pub struct EnergyModel {
    pub mac_pj: f64,
    pub ac_pj: f64,
    pub update_pj: f64,
    pub byte_pj: f64,
}

impl Default for EnergyModel {
    /// SpikingJelly simple-energy comparison costs. Cell arithmetic requires calibration.
    fn default() -> Self {
        Self {
            mac_pj: 4.6,
            ac_pj: 0.9,
            update_pj: 0.,
            byte_pj: 24.96,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EnergyEstimate {
    pub synapse_pj: f64,
    pub bias_pj: f64,
    pub neuron_pj: f64,
    pub memory_pj: f64,
}
impl EnergyEstimate {
    pub fn total_pj(self) -> f64 {
        self.synapse_pj + self.bias_pj + self.neuron_pj + self.memory_pj
    }
}

impl LayerStats {
    /// Both models use one logical pass over inputs, outputs and parameters plus state traffic.
    pub fn estimate(&self, execution: Execution, model: EnergyModel) -> Result<EnergyEstimate> {
        if [model.mac_pj, model.ac_pj, model.update_pj, model.byte_pj]
            .iter()
            .any(|v| !v.is_finite() || *v < 0.)
        {
            return Err(invalid("energy costs must be finite and nonnegative"));
        }
        let synapse_pj = match execution {
            Execution::Dense => self.dense_macs as f64 * model.mac_pj,
            Execution::EventDriven => {
                self.active_macs as f64 * model.mac_pj + self.synaptic_acs as f64 * model.ac_pj
            }
        };
        let estimate = EnergyEstimate {
            synapse_pj,
            bias_pj: self.bias_adds as f64 * model.ac_pj,
            neuron_pj: self.neuron_updates as f64 * model.update_pj,
            memory_pj: (self.input_bytes as f64
                + self.output_bytes as f64
                + self.parameter_bytes as f64
                + self.state_traffic_bytes as f64)
                * model.byte_pj,
        };
        if !estimate.total_pj().is_finite() {
            return Err(invalid("energy estimate overflow"));
        }
        Ok(estimate)
    }
}

#[derive(Clone, Debug)]
pub struct Observation {
    pub name: String,
    pub stats: LayerStats,
    pub elapsed: Option<Duration>,
}

/// Per-invocation forward observations in execution order. No tensors or graphs are retained.
#[derive(Clone, Debug, Default)]
pub struct Profile {
    layers: Vec<Observation>,
    total: LayerStats,
}

impl Profile {
    pub fn layers(&self) -> &[Observation] {
        &self.layers
    }
    pub fn total(&self) -> LayerStats {
        self.total
    }
    pub fn clear(&mut self) {
        self.layers.clear();
        self.total = LayerStats::default();
    }
    fn push(
        &mut self,
        name: impl Into<String>,
        stats: LayerStats,
        elapsed: Option<Duration>,
    ) -> Result<()> {
        self.total = self.total.checked_add(stats)?;
        self.layers.push(Observation {
            name: name.into(),
            stats,
            elapsed,
        });
        Ok(())
    }
    pub fn record(&mut self, name: impl Into<String>, stats: LayerStats) -> Result<()> {
        self.push(name, stats, None)
    }
    /// Time only the supplied operation. Failed operations and invalid counters are not recorded.
    pub fn measure<T>(
        &mut self,
        name: impl Into<String>,
        run: impl FnOnce() -> Result<T>,
        count: impl FnOnce(&T) -> Result<LayerStats>,
    ) -> Result<T> {
        let start = Instant::now();
        let output = run()?;
        let elapsed = start.elapsed();
        self.push(name, count(&output)?, Some(elapsed))?;
        Ok(output)
    }
    pub fn linear(
        &mut self,
        name: impl Into<String>,
        input: &Tensor,
        layer: &nn::Linear,
        signal: Signal,
    ) -> Result<()> {
        self.record(name, LayerStats::linear(input, layer, signal)?)
    }
    pub fn conv<const D: usize>(
        &mut self,
        name: impl Into<String>,
        input: &Tensor,
        layer: &nn::ConfiguredConv<D>,
        signal: Signal,
    ) -> Result<()> {
        self.record(name, LayerStats::conv(input, layer, signal)?)
    }
    pub fn conv2d(
        &mut self,
        name: impl Into<String>,
        input: &Tensor,
        layer: &nn::Conv2d,
        signal: Signal,
    ) -> Result<()> {
        self.record(name, LayerStats::conv2d(input, layer, signal)?)
    }
    pub fn neuron(
        &mut self,
        name: impl Into<String>,
        spikes: &Tensor,
        states: usize,
        substeps: usize,
    ) -> Result<()> {
        self.record(name, LayerStats::neuron(spikes, states, substeps)?)
    }
}
