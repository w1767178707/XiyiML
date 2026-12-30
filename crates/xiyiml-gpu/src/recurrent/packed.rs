use super::*;
use xiyiml::nn::PackedSequence;

#[derive(Clone, Debug)]
pub struct GpuPackedSequence<T = GpuTensor> {
    data: T,
    layout: Arc<PackedLayout>,
}

pub type GpuPackedSequence64 = GpuPackedSequence<GpuTensor64>;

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
        self.upload_packed_impl(x)
    }
    /// Upload only valid double-precision rows and their time-major schedule.
    pub fn upload_packed_f64(&self, x: &PackedSequence) -> Result<GpuPackedSequence64> {
        self.upload_packed_impl(x)
    }
    fn upload_packed_impl<T: CableTensor>(
        &self,
        x: &PackedSequence,
    ) -> Result<GpuPackedSequence<T>> {
        x.validate()?;
        let batch = x.batch_size();
        let count = batch
            .checked_mul(2)
            .and_then(|n| n.checked_add(x.time_steps()))
            .ok_or_else(|| invalid("packed schedule too large"))?;
        self.bytes(&[count, if T::DOUBLE { 2 } else { 1 }])?;
        let data = T::upload(self, &x.data)?;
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
        // The schedule is copied into the tail of each state buffer. F64
        // stores u32 coordinates as exact doubles, F32 stores the raw bits.
        let schedule = if T::DOUBLE {
            let indices = words.into_iter().map(f64::from).collect::<Vec<_>>();
            self.init(bytemuck::cast_slice(&indices), Usage::COPY_SRC)
        } else {
            self.init(&words, Usage::COPY_SRC)
        };
        Ok(GpuPackedSequence {
            data,
            layout: Arc::new(PackedLayout {
                schedule,
                sizes: x.batch_sizes.clone(),
                sorted: x.sorted_indices.clone(),
                unsorted: x.unsorted_indices.clone(),
            }),
        })
    }
}

impl<T: CableTensor> GpuPackedSequence<T> {
    pub fn data(&self) -> &T {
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
    pub fn with_data(&self, data: T) -> Result<Self> {
        data.check(self.data.gpu())?;
        if data.token_info().is_some() || data.shape().first() != self.data.shape().first() {
            return Err(invalid("packed operation must preserve the sample axis"));
        }
        Ok(Self {
            data,
            layout: self.layout.clone(),
        })
    }

    pub fn to_cpu(&self) -> Result<PackedSequence> {
        PackedSequence::new(
            T::download(self.data.gpu(), &[&self.data])?.remove(0),
            self.layout.sizes.clone(),
            self.layout.sorted.clone(),
            self.layout.unsorted.clone(),
        )
    }
}

impl<T: RecurrentOps> DeviceRecurrent<T> {
    fn packed_shape(&self, x: &GpuPackedSequence<T>) -> Result<Shape> {
        x.data().check(&self.gpu)?;
        if self.cell || x.data.shape().len() != 2 || x.data.shape()[1] != self.config.input_size {
            return Err(invalid(
                "packed recurrent layer expects [valid rows, input size]",
            ));
        }
        let batch = x.batch_sizes()[0];
        let rows = x.data.shape()[0];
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
        x: &GpuPackedSequence<T>,
        initial: Option<&RecurrentState<T>>,
    ) -> Result<(GpuPackedSequence<T>, RecurrentState<T>)> {
        let s = self.packed_shape(x)?;
        self.gpu.segment(|| {
            let pass = self.pass(x.data(), &s, initial, false)?;
            Ok((x.with_data(pass.output)?, self.unpack(&s, pass.state)?))
        })
    }

    /// Output and input gradients use compact, timestep-major rows.
    pub fn vjp_packed(
        &self,
        x: &GpuPackedSequence<T>,
        initial: Option<&RecurrentState<T>>,
        grad: &T,
        grad_final: Option<&RecurrentState<T>>,
    ) -> Result<RecurrentVjp<T>> {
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
