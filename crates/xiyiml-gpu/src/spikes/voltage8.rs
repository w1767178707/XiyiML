//! E4M3FN state buffers. Quantization is part of the recurrence, with a
//! straight-through derivative. The threshold and charge remain independent.
use super::*;

#[derive(Debug, Clone)]
pub struct GpuVoltage8 {
    words: GpuTensor,
    shape: Vec<usize>,
}

impl GpuVoltage8 {
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn storage_bytes(&self) -> u64 {
        self.words.buffer.size()
    }

    fn convert(&self, dense: &GpuTensor, pack: bool) -> Result<()> {
        let gpu = &self.words.gpu;
        let mut p = [0; 24];
        p[1] = dense.numel() as u32;
        let (kernel, src, dst) = if pack {
            (5, dense, &self.words)
        } else {
            (6, &self.words, dense)
        };
        let pipeline = &gpu.precise_scan_program()?[kernel];
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                pipeline,
                &p,
                &[&src.buffer, &dst.buffer],
                grid_128(dst.numel()),
            )
        })
    }

    /// Expand a state or trace on its original device.
    pub fn to_f32(&self) -> Result<GpuTensor> {
        let dense = self.words.gpu.allocate(&self.shape)?;
        self.convert(&dense, false)?;
        Ok(dense)
    }
}

impl GpuTensor {
    /// E4M3FN voltage with unit scale. Values saturate at +/-448.
    pub fn pack_voltage8(&self) -> Result<GpuVoltage8> {
        if self.tokens.is_some() {
            return Err(invalid("voltage must be floating point"));
        }
        let packed = GpuVoltage8 {
            shape: self.shape().to_vec(),
            words: self.gpu.allocate(&[self.numel().div_ceil(4)])?,
        };
        packed.convert(self, true)?;
        Ok(packed)
    }
}

impl GpuNeuron {
    fn state8(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuVoltage8>,
    ) -> Result<(Self, Option<GpuTensor>)> {
        let (_, frame) = self.scan_params(input, None, None)?;
        if let Some(v) = initial {
            self.gpu.check(&v.words)?;
            if v.shape() != frame {
                return Err(invalid("FP8 voltage must match one frame"));
            }
        }
        let mut cell = self.clone();
        // Storage code 3 selects E4M3FN, preserving forward/adjoint flags.
        cell.params[21] |= 3;
        Ok((cell, initial.map(GpuVoltage8::to_f32).transpose()?))
    }

    /// Quantize after every reset. Retain the terminal voltage on the device
    /// as four E4M3FN values per word, including partial words.
    pub fn multi_step_with_state8(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuVoltage8>,
    ) -> Result<(GpuTensor, GpuVoltage8)> {
        self.gpu.segment(|| {
            let (cell, start) = self.state8(input, initial)?;
            let (spikes, v) = cell.multi_step_with_state(input, start.as_ref())?;
            Ok((spikes, v.pack_voltage8()?))
        })
    }

    /// Post-reset E4M3FN trace with the shape of the input sequence.
    pub fn multi_step_trace8(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuVoltage8>,
    ) -> Result<(GpuTensor, GpuVoltage8)> {
        self.gpu.segment(|| {
            let (cell, start) = self.state8(input, initial)?;
            let (spikes, v) = cell.multi_step_trace(input, start.as_ref())?;
            Ok((spikes, v.pack_voltage8()?))
        })
    }

    /// BPTT with a straight-through estimator for voltage quantization.
    /// Seeds, charge scratch, parameter reductions and gradient outputs use
    /// F32 buffers. Pass grad_initial to the previous chunk as grad_final.
    pub fn spikes_vjp8(
        &self,
        input: &GpuTensor,
        initial: Option<&GpuVoltage8>,
        seed: &GpuTensor,
        grad_final: Option<&GpuTensor>,
    ) -> Result<SpikeVjp<GpuVoltage8>> {
        self.gpu.segment(|| {
            let (cell, start) = self.state8(input, initial)?;
            let g = cell.spikes_vjp(input, start.as_ref(), seed, grad_final)?;
            Ok(SpikeVjp {
                spikes: g.spikes,
                voltage: g.voltage.pack_voltage8()?,
                grad_input: g.grad_input,
                grad_initial: g.grad_initial,
                grad_w: g.grad_w,
            })
        })
    }
}
