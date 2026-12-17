use super::*;
use xiyiml::nn::PackedSequence;

#[derive(Clone, Debug)]
pub struct GpuPackedSequence {
    data: GpuTensor,
    layout: Arc<PackedLayout>,
}

#[derive(Debug)]
struct PackedLayout {
    schedule: Buffer,
    sizes: Vec<usize>,
    sorted: Option<Vec<usize>>,
    unsorted: Option<Vec<usize>>,
}

impl Gpu {
    /// Upload only valid rows. The schedule is shared by all following layers.
    pub fn upload_packed(&self, x: &PackedSequence) -> Result<GpuPackedSequence> {
        x.validate()?;
        let batch = x.batch_size();
        let count = batch
            .checked_mul(2)
            .and_then(|n| n.checked_add(x.time_steps()))
            .ok_or_else(|| invalid("packed schedule too large"))?;
        self.bytes(&[count])?;
        let data = self.upload(&x.data)?;
        let lengths = x.lengths()?;
        let mut words = Vec::with_capacity(count);
        for i in 0..batch {
            words.push(x.sorted_indices.as_ref().map_or(i, |p| p[i]) as u32);
        }
        for i in 0..batch {
            words.push(lengths[words[i] as usize] as u32);
        }
        let mut first = 0;
        for &n in &x.batch_sizes {
            words.push(first as u32);
            first += n;
        }
        Ok(GpuPackedSequence {
            data,
            layout: Arc::new(PackedLayout {
                schedule: self.init(&words, Usage::COPY_SRC),
                sizes: x.batch_sizes.clone(),
                sorted: x.sorted_indices.clone(),
                unsorted: x.unsorted_indices.clone(),
            }),
        })
    }
}

impl GpuPackedSequence {
    pub fn data(&self) -> &GpuTensor {
        &self.data
    }
    pub fn sorted_indices(&self) -> Option<&[usize]> {
        self.layout.sorted.as_deref()
    }
    pub fn unsorted_indices(&self) -> Option<&[usize]> {
        self.layout.unsorted.as_deref()
    }
    pub fn batch_sizes(&self) -> &[usize] {
        &self.layout.sizes
    }
    pub fn with_data(&self, data: GpuTensor) -> Result<Self> {
        self.data.gpu.check(&data)?;
        if data.tokens.is_some() || data.shape.first() != self.data.shape.first() {
            return Err(invalid("packed operation must preserve the sample axis"));
        }
        Ok(Self {
            data,
            layout: self.layout.clone(),
        })
    }

    pub fn to_cpu(&self) -> Result<PackedSequence> {
        PackedSequence::new(
            self.data.to_cpu()?,
            self.layout.sizes.clone(),
            self.layout.sorted.clone(),
            self.layout.unsorted.clone(),
        )
    }
}

impl GpuRecurrent {
    fn packed_shape(&self, x: &GpuPackedSequence) -> Result<Shape> {
        self.gpu.check(x.data())?;
        if self.cell || x.data.shape.len() != 2 || x.data.shape[1] != self.config.input_size {
            return Err(invalid(
                "packed recurrent layer expects [valid rows, input size]",
            ));
        }
        let batch = x.batch_sizes()[0];
        let rows = x.data.shape[0];
        Ok(Shape {
            batch,
            rows,
            time: x.batch_sizes().len(),
            schedule: Some(x.layout.schedule.clone()),
            output: vec![rows, self.dirs() * self.width()],
            hidden: vec![self.cells(), batch, self.width()],
            memory: (self.memory() != 0).then(|| vec![self.cells(), batch, self.memory()]),
        })
    }

    /// Hidden and cell states stay in the original input order.
    pub fn forward_packed(
        &self,
        x: &GpuPackedSequence,
        initial: Option<&RecurrentState>,
    ) -> Result<(GpuPackedSequence, RecurrentState)> {
        let s = self.packed_shape(x)?;
        self.gpu.segment(|| {
            let pass = self.pass(x.data(), &s, initial, false)?;
            Ok((x.with_data(pass.output)?, self.unpack(&s, pass.state)?))
        })
    }

    /// Output and input gradients use compact, timestep-major rows.
    pub fn vjp_packed(
        &self,
        x: &GpuPackedSequence,
        initial: Option<&RecurrentState>,
        grad: &GpuTensor,
        grad_final: Option<&RecurrentState>,
    ) -> Result<RecurrentVjp> {
        let s = self.packed_shape(x)?;
        self.gpu.segment(|| {
            let pass = self.pass(x.data(), &s, initial, true)?;
            let (grad_input, grad_parameters, states) =
                self.backward(&s, x.data(), grad, grad_final, &pass.tape)?;
            Ok(RecurrentVjp {
                output: pass.output,
                state: self.unpack(&s, pass.state)?,
                grad_input,
                grad_parameters,
                grad_initial: self.unpack(&s, states)?,
            })
        })
    }
}
