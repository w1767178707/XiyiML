//! Calibrated conversion of evaluation-mode sequential and branched networks.
//! Each ReLU becomes input scaling, soft-reset IF and output scaling.
mod calibration;
mod delay;
mod external;
mod graph;
pub use external::ExternalAnn;
mod plan;
mod quantized;
pub mod transformer;
use super::{
    NeuronConfig, Reset,
    charge::{Charge, Factor},
    storage_scalar,
};
use crate::{
    DType, Error, Result, Tensor,
    nn::{Module, Sequential},
    no_grad,
};
use calibration::Channels;
pub use calibration::{Calibrator, ChannelVoltageScaler};
pub use graph::{ConversionGraph, Node};
use plan::{Instruction, Op, Pass};
pub use quantized::{QcfsStatistics, SignedQcfsSequenceEncoder, Stbif, StbifState};

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

#[derive(Debug, Clone, Copy, Default)]
pub enum Calibration {
    #[default]
    Max,
    /// A percentile in (0,100], with linear interpolation.
    Percentile(f64),
    /// A multiplier in (0,1] applied to the maximum.
    MaxRatio(f64),
    /// Per-channel thresholds updated by twice the mean positive overflow.
    /// Uses half-threshold initial voltage. The momentum argument is unused.
    LocalThresholdBalancing { channel_dim: isize, eps: f64 },
}

impl Calibration {
    fn observe(self, activation: &Tensor) -> Result<f64> {
        let mut a = activation.data();
        if a.is_empty() || a.iter().any(|x| !x.is_finite()) {
            return Err(invalid(
                "ReLU calibration requires finite, nonempty activations",
            ));
        }
        match self {
            Self::Max => Ok(a.into_iter().fold(0., f64::max)),
            Self::MaxRatio(r) if r > 0. && r <= 1. => Ok(r * a.into_iter().fold(0., f64::max)),
            Self::Percentile(q) if q > 0. && q <= 100. => {
                let pos = (q / 100.) * (a.len() - 1) as f64;
                let (_, lower, tail) = a.select_nth_unstable_by(pos as usize, f64::total_cmp);
                if pos.fract() == 0. {
                    return Ok(*lower);
                }
                let upper = tail.iter().copied().fold(f64::INFINITY, f64::min);
                Ok(*lower + pos.fract() * (upper - *lower))
            }
            _ => Err(invalid("invalid activation calibration range")),
        }
    }
}

#[derive(Debug, Clone)]
enum Lanes {
    F32(Vec<f32>),
    Wide(Vec<f64>),
}

#[derive(Debug, Clone)]
struct Voltage {
    shape: Vec<usize>,
    dtype: DType,
    values: Lanes,
}

struct Scaling<'a> {
    stride: usize,
    gains: &'a [f64],
    scales: &'a [f64],
}

impl Scaling<'_> {
    fn apply<T>(&self, data: &mut [T], factors: &[f64], mut transform: impl FnMut(&mut [T], f64)) {
        for (row, &gain) in data
            .chunks_exact_mut(self.stride)
            .zip(factors.iter().cycle())
        {
            transform(row, gain);
        }
    }
}

impl Voltage {
    fn snapshot(&self) -> Tensor {
        match &self.values {
            Lanes::F32(values) => Tensor::from_f32_values(values.clone(), self.shape.clone()),
            Lanes::Wide(values) => {
                Tensor::new_with_dtype(values.clone(), self.shape.clone(), self.dtype)
            }
        }
        .expect("validated voltage shape")
    }
    fn advance(
        &mut self,
        current: &Tensor,
        scale: f64,
        channels: Option<&Channels>,
        capped: bool,
    ) -> Result<Tensor> {
        if self.shape != current.shape() || self.dtype != current.dtype() {
            return Err(invalid("voltage shape or dtype changed; reset the stream"));
        }
        let dtype = self.dtype;
        let scale_out = storage_scalar(scale, dtype);
        if !scale_out.is_finite() || scale_out <= 0. {
            return Err(invalid(
                "activation scale is outside the current dtype range",
            ));
        }
        let norm = scale.recip();
        let scaling = if let Some(channels) = channels {
            Scaling {
                stride: channels.stride(current)?,
                gains: &channels.gains,
                scales: &channels.scales,
            }
        } else {
            Scaling {
                stride: current.numel(),
                gains: std::slice::from_ref(&norm),
                scales: std::slice::from_ref(&scale_out),
            }
        };
        let normalize = |x: f64, norm: f64| {
            if capped && x > 6. && x.is_finite() {
                6. * norm
            } else {
                x * norm
            }
        };
        // Share the ordinary neuron scan, retaining voltage in place between frames.
        let config = NeuronConfig {
            reset: Reset::Soft,
            ..Default::default()
        };
        let charge = Charge::<Factor<f64>>::Integrate;
        match &mut self.values {
            Lanes::F32(v) => {
                let bits = current.data_f32_bits()?;
                let mut data: Vec<_> = if channels.is_none() {
                    bits.into_iter()
                        .map(|x| normalize(f32::from_bits(x) as f64, norm) as f32)
                        .collect()
                } else {
                    let mut values = Vec::with_capacity(bits.len());
                    for (row, &gain) in bits
                        .chunks_exact(scaling.stride)
                        .zip(scaling.gains.iter().cycle())
                    {
                        values.extend(
                            row.iter()
                                .map(|&x| normalize(f32::from_bits(x) as f64, gain) as f32),
                        );
                    }
                    values
                };
                charge.scan(&mut data, v, config, |x| x, |_, _, _| {});
                if v.iter().fold(false, |bad, x| bad | !x.is_finite()) {
                    return Err(super::charge::invalid_voltage());
                }
                scaling.apply(&mut data, scaling.scales, |row, s| {
                    for x in row {
                        *x *= s as f32;
                    }
                });
                Tensor::from_f32_values(data, self.shape.clone())
            }
            Lanes::Wide(v) => {
                let mut data = current.data();
                if dtype == DType::F64 {
                    scaling.apply(&mut data, scaling.gains, |row, gain| {
                        for x in row {
                            *x = normalize(*x, gain);
                        }
                    });
                    charge.scan(&mut data, v, config, |x| x, |_, _, _| {});
                } else {
                    scaling.apply(&mut data, scaling.gains, |row, gain| {
                        for x in row {
                            *x = storage_scalar(normalize(*x, gain), dtype);
                        }
                    });
                    charge.scan(
                        &mut data,
                        v,
                        config,
                        |x| storage_scalar(x, dtype),
                        |_, _, _| {},
                    );
                }
                if v.iter().fold(false, |bad, x| bad | !x.is_finite()) {
                    return Err(super::charge::invalid_voltage());
                }
                scaling.apply(&mut data, scaling.scales, |row, s| {
                    for x in row {
                        *x *= s;
                    }
                });
                Tensor::new_with_dtype(data, self.shape.clone(), dtype)
            }
        }
    }
}

/// Read-only CPU inference. Calibrate again after changing source weights.
/// Streaming methods carry voltage across calls. Rate evaluation starts from reset.
#[derive(Debug)]
pub struct Converted<'a> {
    ops: Vec<Instruction<'a>>,
    last_user: Vec<usize>,
    cache: Vec<bool>,
    output: usize,
    scales: Vec<(String, f64)>,
    channels: Option<Vec<Channels>>,
    versions: Vec<(Tensor, u64)>,
    state: Vec<Voltage>,
}

impl<'a> Converted<'a> {
    pub fn new(model: &'a Sequential, samples: &Tensor, mode: Calibration) -> Result<Self> {
        Self::from_batches(model, std::slice::from_ref(samples), mode, 1.)
    }

    /// The first batch initializes each scale. Later batches use an exponential
    /// moving average for scalar scales. Local balancing updates each channel separately.
    pub fn from_batches(
        model: &'a Sequential,
        batches: &[Tensor],
        mode: Calibration,
        momentum: f64,
    ) -> Result<Self> {
        Self::calibrator(model, mode, momentum)?.finish_with(batches)
    }
    fn register(&mut self, module: &dyn Module) -> Result<()> {
        module.validate_initialized()?;
        for tensor in module.state_dict().into_values() {
            let version = tensor.version();
            self.versions.push((tensor, version));
        }
        Ok(())
    }
    /// Compile an evaluation network once, then supply batches incrementally.
    pub fn calibrator(
        model: &'a Sequential,
        mode: Calibration,
        momentum: f64,
    ) -> Result<Calibrator<'a>> {
        Calibrator::new(mode, momentum, |net| {
            net.register(model)?;
            net.sequential(model, "", 0)
        })
    }

    /// Individual local thresholds at each activation site, indexed as in scales().
    pub fn channel_scales(&self, index: usize) -> Option<&[f64]> {
        self.channels
            .as_ref()?
            .get(index)
            .map(|c| c.scales.as_slice())
    }

    /// One scale per activation site. Locally balanced sites report their largest threshold.
    pub fn scales(&self) -> &[(String, f64)] {
        &self.scales
    }
    /// Independent snapshots in the same order as scales().
    pub fn voltages(&self) -> Option<Vec<Tensor>> {
        (!self.state.is_empty()).then(|| self.state.iter().map(Voltage::snapshot).collect())
    }
    pub fn reset(&mut self) {
        self.state.clear();
    }
    fn check(&self) -> Result<()> {
        if self.versions.iter().any(|(t, v)| t.version() != *v) {
            return Err(invalid(
                "source parameters changed; recalibrate the network",
            ));
        }
        Ok(())
    }
    fn prepare(&self, input: &Tensor) -> Result<Vec<Option<Tensor>>> {
        validate(input)?;
        let mut slots = vec![None; self.ops.len() + 1];
        slots[0] = Some(input.clone());
        Ok(slots)
    }
    fn step(
        &self,
        slots: &mut [Option<Tensor>],
        state: &mut Vec<Voltage>,
        pass: Pass,
    ) -> Result<Tensor> {
        self.execute(pass, slots, |i, x, capped| {
            if x.numel() == 0 || !x.dtype().is_floating() {
                return Err(invalid("expected nonempty floating activations"));
            }
            if state.len() == i {
                let initial = if self.channels.is_some() { 0.5 } else { 0. };
                state.push(Voltage {
                    values: if x.dtype() == DType::F32 {
                        Lanes::F32(vec![initial as f32; x.numel()])
                    } else {
                        Lanes::Wide(vec![initial; x.numel()])
                    },
                    shape: x.shape(),
                    dtype: x.dtype(),
                });
            }
            state[i].advance(
                x,
                self.scales[i].1,
                self.channels.as_ref().map(|c| &c[i]),
                capped,
            )
        })?;
        let output = slots[self.output].take().expect("graph output");
        if pass == Pass::All {
            validate(&output)?;
        }
        Ok(output)
    }
    pub fn single_step(&mut self, x: &Tensor) -> Result<Tensor> {
        self.check()?;
        no_grad(|| {
            let mut state = self.state.clone();
            let y = self.step(&mut self.prepare(x)?, &mut state, Pass::All)?;
            self.state = state;
            Ok(y)
        })
    }
    /// Time-major sequence. Only commit streaming state after all frames succeed.
    pub fn multi_step(&mut self, input: &Tensor) -> Result<Tensor> {
        self.check()?;
        if input.ndim() < 2 || input.shape()[0] == 0 {
            return Err(invalid("expected [T,B,...] with T>0"));
        }
        no_grad(|| {
            let mut state = self.state.clone();
            let mut outputs = Vec::new();
            for t in 0..input.shape()[0] {
                let mut slots = self.prepare(&input.select(0, t as isize)?)?;
                outputs.push(self.step(&mut slots, &mut state, Pass::All)?);
            }
            let y = Tensor::stack(&outputs, 0)?;
            self.state = state;
            Ok(y)
        })
    }
    /// Mean network output for repeated static input, independent of the stream.
    pub fn rate(&self, x: &Tensor, steps: usize) -> Result<Tensor> {
        self.rate_after(x, steps, 0)
    }

    /// Mean output after simulating and discarding `start` warm-up frames.
    pub fn rate_after(&self, x: &Tensor, steps: usize, start: usize) -> Result<Tensor> {
        self.check()?;
        if start >= steps {
            return Err(invalid("rate evaluation needs at least one step"));
        }
        no_grad(|| {
            let mut slots = self.prepare(x)?;
            self.execute(Pass::Static, &mut slots, |_, _, _| {
                unreachable!("spikes are temporal")
            })?;
            let mut state = Vec::with_capacity(self.scales.len());
            for _ in 0..start {
                validate(&self.step(&mut slots, &mut state, Pass::Temporal)?)?;
            }
            let first = self.step(&mut slots, &mut state, Pass::Temporal)?;
            let values = |t: &Tensor| -> Result<Vec<f64>> {
                let data = t.data();
                if data.is_empty() || data.iter().fold(false, |bad, x| bad | !x.is_finite()) {
                    return Err(invalid("nonfinite or empty converted output"));
                }
                Ok(data)
            };
            let mut total = values(&first)?;
            for _ in 1..steps - start {
                let y = self.step(&mut slots, &mut state, Pass::Temporal)?;
                for (sum, value) in total.iter_mut().zip(values(&y)?) {
                    *sum += value;
                }
            }
            let scale = 1. / (steps - start) as f64;
            for value in &mut total {
                *value *= scale;
            }
            let mean = Tensor::new_with_dtype(total, first.shape(), first.dtype())?;
            validate(&mean)?;
            Ok(mean)
        })
    }
}

fn validate(x: &Tensor) -> Result<()> {
    if x.ndim() == 0
        || x.numel() == 0
        || !x.dtype().is_floating()
        || x.data().iter().any(|v| !v.is_finite())
    {
        return Err(invalid(
            "conversion requires finite floating nonempty batches",
        ));
    }
    Ok(())
}
