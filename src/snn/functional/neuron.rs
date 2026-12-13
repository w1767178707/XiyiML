use super::super::{NeuronConfig, Reset};
use crate::{DType, Error, Result, Tensor};

fn invalid() -> Error {
    Error::InvalidArgument("invalid neuron parameters, state or frame".into())
}

fn check(x: &Tensor, v: &Tensor) -> Result<()> {
    if x.shape() != v.shape()
        || !x.dtype().is_floating()
        || v.dtype() != x.dtype()
        || x.numel() == 0
    {
        return Err(invalid());
    }
    Ok(())
}

pub fn lif_charge(
    x: &Tensor,
    v: &Tensor,
    tau: f64,
    decay_input: bool,
    reset: Reset,
) -> Result<Tensor> {
    check(x, v)?;
    if !tau.is_finite() || tau <= 0. || !reset.resting().is_finite() {
        return Err(invalid());
    }
    let leak = v.add_scalar(-reset.resting())?;
    let time = Tensor::full(&[], tau, v.dtype())?;
    if time.item()? <= 0. || !time.item()?.is_finite() {
        return Err(invalid());
    }
    if decay_input {
        v.add(&x.sub(&leak)?.div(&time)?)
    } else {
        v.sub(&leak.div(&time)?)?.add(x)
    }
}

pub fn voltage_reset(voltage: &Tensor, spike: &Tensor, config: NeuronConfig) -> Result<Tensor> {
    check(voltage, spike)?;
    if !config.threshold.is_finite() || !config.reset.resting().is_finite() {
        return Err(invalid());
    }
    let s = if config.detach_reset {
        spike.detach()
    } else {
        spike.clone()
    };
    match config.reset {
        Reset::Soft => voltage.sub(&s.scale(config.threshold)?),
        Reset::Hard(r) => s
            .scale(r)?
            .add(&s.scale(-1.)?.add_scalar(1.)?.mul(voltage)?),
    }
}

/// Generalized quadratic cell with recovery driven by the charged potential.
#[derive(Debug, Clone, Copy)]
pub struct QuadraticRecovery {
    pub tau: f64,
    pub a0: f64,
    pub v_rest: f64,
    pub v_c: f64,
    pub tau_w: f64,
    pub a: f64,
    pub b: f64,
    pub neuron: NeuronConfig,
}
impl Default for QuadraticRecovery {
    fn default() -> Self {
        Self {
            tau: 2.,
            a0: 1.,
            v_rest: 0.,
            v_c: 0.8,
            tau_w: 2.,
            a: 0.1,
            b: 0.2,
            neuron: NeuronConfig::default(),
        }
    }
}
#[derive(Debug)]
pub struct QuadraticOutput {
    pub spikes: Tensor,
    pub voltage: Tensor,
    pub recovery: Tensor,
    pub voltage_sequence: Option<Tensor>,
    pub recovery_sequence: Option<Tensor>,
}

struct Coefficients {
    c: QuadraticRecovery,
    tau: Tensor,
    tau_w: Tensor,
}
impl Coefficients {
    fn new(c: QuadraticRecovery, dtype: DType) -> Result<Self> {
        if !dtype.is_floating()
            || ![
                c.tau,
                c.a0,
                c.v_rest,
                c.v_c,
                c.tau_w,
                c.a,
                c.b,
                c.neuron.threshold,
                c.neuron.reset.resting(),
            ]
            .into_iter()
            .all(|v| v.is_finite() && dtype.can_represent_finite(v))
            || super::super::storage_scalar(c.tau, dtype) <= 0.
            || super::super::storage_scalar(c.tau_w, dtype) <= 0.
        {
            return Err(invalid());
        }
        Ok(Self {
            c,
            tau: Tensor::full(&[], c.tau, dtype)?,
            tau_w: Tensor::full(&[], c.tau_w, dtype)?,
        })
    }
    fn step(&self, x: &Tensor, v: &Tensor, w: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let c = self.c;
        let current = v
            .add_scalar(-c.v_rest)?
            .scale(c.a0)?
            .mul(&v.add_scalar(-c.v_c)?)?;
        let h = v.add(&x.add(&current)?.sub(w)?.div(&self.tau)?)?;
        let spike = c
            .neuron
            .surrogate
            .spike(&h.add_scalar(-c.neuron.threshold)?)?;
        let drive = h
            .add_scalar(-c.v_rest)?
            .scale(c.a)?
            .sub(w)?
            .div(&self.tau_w)?;
        let recovery = w.add(&drive)?.add(&spike.scale(c.b)?)?;
        let voltage = voltage_reset(&h, &spike, c.neuron)?;
        Ok((spike, voltage, recovery))
    }
}
pub fn izhikevich_step(
    x: &Tensor,
    v: &Tensor,
    w: &Tensor,
    config: QuadraticRecovery,
) -> Result<(Tensor, Tensor, Tensor)> {
    check(v, w)?;
    check(x, v)?;
    Coefficients::new(config, x.dtype())?.step(x, v, w)
}

pub fn izhikevich_multi_step(
    x: &Tensor,
    v: &Tensor,
    w: &Tensor,
    config: QuadraticRecovery,
    store_state_seq: bool,
) -> Result<QuadraticOutput> {
    check(v, w)?;
    if x.shape().get(1..) != Some(v.shape().as_slice()) || x.dtype() != v.dtype() {
        return Err(invalid());
    }
    let c = Coefficients::new(config, x.dtype())?;
    let (mut voltage, mut recovery) = (v.clone(), w.clone());
    let (mut vs, mut ws) = (Vec::new(), Vec::new());
    let spikes = super::map_frames(x, 0, false, |frame| {
        let (s, next_v, next_w) = c.step(frame, &voltage, &recovery)?;
        voltage = next_v;
        recovery = next_w;
        if store_state_seq {
            vs.push(voltage.clone());
            ws.push(recovery.clone());
        }
        Ok(s)
    })?;
    Ok(QuadraticOutput {
        spikes,
        voltage,
        recovery,
        voltage_sequence: store_state_seq.then(|| Tensor::stack(&vs, 0)).transpose()?,
        recovery_sequence: store_state_seq.then(|| Tensor::stack(&ws, 0)).transpose()?,
    })
}

fn pack(data: &[f64], mask: impl Fn(f64) -> bool, out: &mut Vec<u8>) {
    out.extend(data.chunks(8).map(|part| {
        part.iter()
            .enumerate()
            .fold(0u8, |byte, (i, &x)| byte | (u8::from(mask(x)) << i))
    }));
}

/// Boolean conversion followed by little-endian packing across all dimensions.
pub fn bit_spike_compress(x: &Tensor) -> Vec<u8> {
    let mut out = Vec::with_capacity(x.numel().div_ceil(8));
    pack(&x.data(), |v| v != 0., &mut out);
    out
}

pub fn bit_spike_decompress(bytes: &[u8], shape: &[usize], dtype: DType) -> Result<Tensor> {
    let n = shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(invalid)?;
    if n > isize::MAX as usize / size_of::<f64>() || bytes.len() != n.div_ceil(8) {
        return Err(invalid());
    }
    let bits = (0..n).map(|i| (bytes[i / 8] >> (i % 8)) & 1);
    match dtype {
        DType::Bool => Tensor::from_bool(bits.map(|v| v != 0).collect(), shape.to_vec()),
        DType::I64 => Tensor::from_i64(bits.map(i64::from).collect(), shape.to_vec()),
        _ => Tensor::new_with_dtype(bits.map(f64::from).collect(), shape.to_vec(), dtype),
    }
}

/// Dense row layout. Each row starts on a byte boundary and uses a strict 0.5 threshold.
pub fn bit_pack_spike_dense(x: &Tensor) -> Result<Vec<u8>> {
    let [rows, cols] = *x.shape().as_array::<2>().ok_or_else(invalid)?;
    if cols == 0 || rows == 0 {
        return Ok(vec![]);
    }
    let mut bytes = Vec::with_capacity(rows * cols.div_ceil(8));
    for row in x.data().chunks_exact(cols) {
        pack(row, |v| v > 0.5, &mut bytes);
    }
    Ok(bytes)
}
