use super::{PackedSpikes, Source, invalid};
use crate::{
    DType, Result, Tensor, amp,
    func::FunctionalState,
    is_grad_enabled,
    nn::{
        self, ConfiguredConvOptions as Options, ConvPadding, ConvPaddingMode, Module,
        functional::{self, ConvTransposeOptions as Transpose},
    },
    no_grad,
    random::Rng,
};

type Dense<const D: usize> = fn(&Tensor, &Tensor, Option<&Tensor>, Options<D>) -> Result<Tensor>;
type Adjoint<const D: usize> =
    fn(&Tensor, &Tensor, Option<&Tensor>, Transpose<D>) -> Result<Tensor>;

struct Geometry<const D: usize> {
    output: Vec<usize>,
    input: [usize; D],
    kernel: [usize; D],
    before: [usize; D],
    transpose: Transpose<D>,
    inputs_per_group: usize,
    outputs_per_group: usize,
    in_plane: usize,
    out_plane: usize,
    taps: usize,
}

impl<const D: usize> Geometry<D> {
    // Unsupported and invalid layouts go through the configured convolution's checks.
    fn new(shape: &[usize], w: &Tensor, b: Option<&Tensor>, opts: Options<D>) -> Option<Self> {
        let ws = w.shape();
        let axis = shape.len().checked_sub(D + 1)?;
        if axis > 1
            || ws.len() != D + 2
            || ws.contains(&0)
            || shape.contains(&0)
            || opts.groups == 0
            || !ws[0].is_multiple_of(opts.groups)
            || ws[1].checked_mul(opts.groups)? != shape[axis]
            || opts.padding_mode != ConvPaddingMode::Zeros
            || opts.stride.contains(&0)
            || opts.dilation.contains(&0)
            || (opts.padding == ConvPadding::Same && opts.stride != [1; D])
            || b.is_some_and(|v| v.shape() != [ws[0]] || v.dtype() != w.dtype())
        {
            return None;
        }
        let mut transpose = Transpose {
            stride: opts.stride,
            dilation: opts.dilation,
            groups: opts.groups,
            ..Default::default()
        };
        let input: [usize; D] = shape[axis + 1..].try_into().ok()?;
        let kernel: [usize; D] = ws[2..].try_into().ok()?;
        let mut output = shape.to_vec();
        output[axis] = ws[0];
        let mut padded = shape.to_vec();
        let mut before = [0; D];
        for i in 0..D {
            let span = opts.dilation[i].checked_mul(kernel[i] - 1)?;
            let [left, right] = match opts.padding {
                ConvPadding::Valid => [0, 0],
                ConvPadding::Same => [span / 2, span - span / 2],
                ConvPadding::Symmetric(p) => [p[i]; 2],
                ConvPadding::Explicit(p) => p[i],
            };
            let extent = left.checked_add(input[i])?.checked_add(right)?;
            let last = extent.checked_sub(span)?.checked_sub(1)?;
            padded[axis + 1 + i] = extent;
            output[axis + 1 + i] = last / opts.stride[i] + 1;
            transpose.output_padding[i] = last % opts.stride[i];
            transpose.padding[i] = left.min(right);
            before[i] = left;
        }
        for dims in [&padded, &output] {
            dims.iter()
                .try_fold(1usize, |n, &v| n.checked_mul(v))
                .filter(|&n| n <= isize::MAX as usize / 8)?;
        }
        let out_plane = output[axis + 1..].iter().product();
        let taps = kernel.iter().product();
        if out_plane > u32::MAX as usize || ws[1] * taps > u32::MAX as usize {
            return None;
        }
        Some(Self {
            output,
            input,
            kernel,
            before,
            transpose,
            inputs_per_group: ws[1],
            outputs_per_group: ws[0] / opts.groups,
            in_plane: input.iter().product(),
            out_plane,
            taps,
        })
    }

    fn input_gradient(&self, g: &[f64], w: &Tensor, adjoint: Adjoint<D>) -> Result<Vec<f64>> {
        // Every input has a derivative, including silent sites. The transposed
        // kernel accumulates in f64. Crop only the asymmetric part of padding.
        let seed = Tensor::new(g.to_vec(), self.output.clone())?;
        let mut dx = adjoint(&seed, &w.to_dtype(DType::F64)?, None, self.transpose)?;
        let start = self.output.len() - D;
        for i in 0..D {
            if dx.shape()[start + i] != self.input[i] {
                dx = dx.narrow(
                    start + i,
                    self.before[i] - self.transpose.padding[i],
                    self.input[i],
                )?;
            }
        }
        Ok(dx.data())
    }

    fn unit_taps(&self, point: [usize; D], base: usize, list: &mut Vec<[u32; 2]>) {
        // Unit stride/dilation give contiguous ranges of valid taps on each axis.
        let mut ranges = [0..1, 0..1, 0..1];
        let mut pos = [0; 3];
        let mut out = [1; 3];
        let mut kernel = [1; 3];
        for i in 0..D {
            let j = 3 - D + i;
            pos[j] = point[i];
            out[j] = self.output[self.output.len() - D + i];
            kernel[j] = self.kernel[i];
            ranges[j] = pos[j].saturating_sub(out[j] - 1)..kernel[j].min(pos[j] + 1);
        }
        let [depth, height, width] = ranges;
        for z in depth {
            for y in height.clone() {
                let tap = base + (z * kernel[1] + y) * kernel[2];
                let row = ((pos[0] - z) * out[1] + pos[1] - y) * out[2];
                for x in width.clone() {
                    list.push([(tap + x) as u32, (row + pos[2] - x) as u32]);
                }
            }
        }
    }

    fn connections(&self, indices: impl Iterator<Item = usize>, count: usize) -> Connections {
        let fan_in = self.inputs_per_group * self.taps;
        let group_size = self.inputs_per_group * self.in_plane;
        let groups =
            self.output.iter().product::<usize>() / self.out_plane / self.outputs_per_group;
        let mut offsets = Vec::with_capacity(groups + 1);
        let mut list = Vec::with_capacity(count * self.taps);
        let unit = self.transpose.stride == [1; D] && self.transpose.dilation == [1; D];
        offsets.push(0);
        for event in indices {
            let group = event / group_size;
            offsets.resize(group + 1, list.len());
            let base = event % group_size / self.in_plane * self.taps;
            let mut pos = event % self.in_plane;
            let mut point = [0; D];
            for i in (0..D).rev() {
                point[i] = pos % self.input[i] + self.before[i];
                pos /= self.input[i];
            }
            if unit {
                self.unit_taps(point, base, &mut list);
                continue;
            }
            'tap: for k in 0..self.taps {
                let mut tap = k;
                let mut out = 0;
                let mut pitch = 1;
                for i in (0..D).rev() {
                    let step = self.transpose.stride[i];
                    let d = (tap % self.kernel[i]) * self.transpose.dilation[i];
                    let Some(origin) = point[i].checked_sub(d) else {
                        continue 'tap;
                    };
                    let bound = self.output[self.output.len() - D + i];
                    if !origin.is_multiple_of(step) || origin / step >= bound {
                        continue 'tap;
                    }
                    out += origin / step * pitch;
                    pitch *= bound;
                    tap /= self.kernel[i];
                }
                list.push([(base + k) as u32, out as u32]);
            }
        }
        offsets.resize(groups + 1, list.len());
        Connections {
            offsets,
            list,
            fan_in,
            plane: self.out_plane,
            channels: self.outputs_per_group * self.transpose.groups,
            per_group: self.outputs_per_group,
        }
    }
}

// One table per batch/group, shared across all output channels in that group.
// Sorted inputs imply increasing tap order for a fixed output and increasing
// spatial order for a fixed tap, preserving the dense kernel's reductions.
struct Connections {
    offsets: Vec<usize>,
    list: Vec<[u32; 2]>,
    fan_in: usize,
    plane: usize,
    channels: usize,
    per_group: usize,
}

impl Connections {
    fn edges(&self, plane: usize) -> &[[u32; 2]] {
        let group = plane / self.per_group;
        &self.list[self.offsets[group]..self.offsets[group + 1]]
    }
    fn forward(&self, w: &[f64], b: Option<&[f64]>) -> Vec<f64> {
        let mut data = vec![0.; (self.offsets.len() - 1) * self.per_group * self.plane];
        for (i, y) in data.chunks_exact_mut(self.plane).enumerate() {
            let oc = i % self.channels;
            if let Some(b) = b {
                y.fill(b[oc]);
            }
            let filter = &w[oc * self.fan_in..(oc + 1) * self.fan_in];
            for &[k, o] in self.edges(i) {
                y[o as usize] += filter[k as usize];
            }
        }
        data
    }
    fn weight_gradient(&self, g: &[f64]) -> Vec<f64> {
        let mut dw = vec![0.; self.channels * self.fan_in];
        for (i, dy) in g.chunks_exact(self.plane).enumerate() {
            let oc = i % self.channels;
            let filter = &mut dw[oc * self.fan_in..(oc + 1) * self.fan_in];
            let edges = self.edges(i);
            for &[k, o] in edges {
                filter[k as usize] += dy[o as usize];
            }
            // An omitted zero multiplied by Inf or NaN must still yield NaN.
            let n = dy.iter().filter(|v| !v.is_finite()).count();
            if n > 0 {
                let mut hits = vec![0; self.fan_in];
                for &[k, o] in edges {
                    hits[k as usize] += usize::from(!dy[o as usize].is_finite());
                }
                for (v, h) in filter.iter_mut().zip(hits) {
                    if h != n {
                        *v = f64::NAN;
                    }
                }
            }
        }
        dw
    }
    fn bias_gradient(&self, g: &[f64]) -> Vec<f64> {
        let mut db = vec![0.; self.channels];
        for (i, dy) in g.chunks_exact(self.plane).enumerate() {
            let sum = &mut db[i % self.channels];
            for &v in dy {
                *sum += v;
            }
        }
        db
    }
}

fn convolution<const D: usize>(
    source: Source<'_>,
    w: &Tensor,
    b: Option<&Tensor>,
    opts: Options<D>,
    dense: Dense<D>,
    adjoint: Adjoint<D>,
) -> Result<Tensor> {
    let fallback = || dense(&source.materialize(w.dtype())?, w, b, opts);
    let (shape, data, input, count) = match source {
        Source::Input(x) => {
            let values = x.data();
            let (count, bad) = values.iter().fold((0, false), |(n, bad), &v| {
                (n + usize::from(v == 1.), bad | ((v != 1.) & (v != 0.)))
            });
            if bad {
                return Err(invalid("expected binary spikes"));
            }
            if x.dtype() != w.dtype() || count > values.len() / 8 {
                drop(values);
                return fallback();
            }
            (x.shape(), values, Some(x), count)
        }
        Source::Bits(x) => (x.shape.clone(), vec![], None, x.count()),
    };
    if amp::is_autocast_enabled() || !matches!(w.dtype(), DType::F32 | DType::F64) {
        return fallback();
    }
    let Some(geometry) = Geometry::new(&shape, w, b, opts) else {
        return fallback();
    };
    let size = shape.iter().product::<usize>();
    let training = is_grad_enabled()
        && (input.is_some_and(Tensor::requires_grad)
            || w.requires_grad()
            || b.is_some_and(Tensor::requires_grad));
    // Prefer dense arithmetic at high firing rates and cap the edge table at 64 MiB.
    let crossover = if !training
        && input.is_some()
        && (opts.stride != [1; D] || opts.dilation != [1; D])
        && matches!(
            (D, opts.padding),
            (1, ConvPadding::Valid) | (2, ConvPadding::Same)
        ) {
        10
    } else {
        8
    };
    if count > size / crossover || count.saturating_mul(geometry.taps) > 8_388_608 {
        drop(data);
        return fallback();
    }
    let weights = w.data();
    if weights.iter().any(|v| !v.is_finite()) {
        return fallback();
    }
    let links = match source {
        Source::Input(_) => geometry.connections(
            data.iter()
                .enumerate()
                .filter_map(|(i, &x)| (x == 1.).then_some(i)),
            count,
        ),
        Source::Bits(x) => geometry.connections(x.events(), count),
    };
    drop(data);
    let output = links.forward(&weights, b.map(Tensor::data).as_deref());
    if !training {
        return Tensor::new_with_dtype(output, geometry.output, w.dtype());
    }
    let mut parents = Vec::new();
    parents.extend(input.cloned());
    parents.push(w.clone());
    parents.extend(b.cloned());
    let bias = b.is_some();
    let needs = [
        input.is_some_and(Tensor::requires_grad),
        w.requires_grad(),
        b.is_some_and(Tensor::requires_grad),
    ];
    let weight = w.clone();
    let packed = match source {
        Source::Bits(bits) => Some(bits.clone()),
        Source::Input(_) => None,
    };
    let has_input = packed.is_none();
    let graph_parents = parents.clone();
    Tensor::operation_with_optional_vjp(
        output,
        geometry.output.clone(),
        w.dtype(),
        parents,
        move |g| {
            let mut result = Vec::new();
            if has_input {
                result.push(
                    needs[0]
                        .then(|| no_grad(|| geometry.input_gradient(g, &weight, adjoint)))
                        .transpose()?,
                );
            }
            result.push(needs[1].then(|| links.weight_gradient(g)));
            if bias {
                result.push(needs[2].then(|| links.bias_gradient(g)));
            }
            Ok(result)
        },
        move |g| {
            // Distinct views make the local graph VJP valid for aliased parameters.
            let params = graph_parents
                .iter()
                .map(|p| p.reshape(&p.shape()))
                .collect::<Result<Vec<_>>>()?;
            let i = usize::from(has_input);
            let w = &params[i];
            let x = match &packed {
                Some(bits) => bits.unpack_as(w.dtype())?,
                None => params[0].clone(),
            };
            let out = dense(&x, w, params.get(i + 1), opts)?;
            let targets = params
                .iter()
                .filter(|t| t.requires_grad())
                .cloned()
                .collect::<Vec<_>>();
            let mut grads = out.gradients(&targets, Some(g), true)?.into_iter();
            Ok(params
                .iter()
                .map(|p| {
                    if p.requires_grad() {
                        grads.next()
                    } else {
                        None
                    }
                })
                .collect())
        },
    )
}

/// Binary convolution with automatic event dispatch for sparse inputs.
#[derive(Debug)]
pub struct SpikeConv<const D: usize>(pub nn::ConfiguredConv<D>);

impl<const D: usize> SpikeConv<D> {
    pub fn new(
        input: usize,
        output: usize,
        kernel: [usize; D],
        options: Options<D>,
        bias: bool,
        rng: &mut Rng,
    ) -> Result<Self> {
        nn::ConfiguredConv::new(input, output, kernel, options, bias, rng).map(Self)
    }
    pub fn from_parameters(
        weight: Tensor,
        bias: Option<Tensor>,
        options: Options<D>,
    ) -> Result<Self> {
        nn::ConfiguredConv::from_parameters(weight, bias, options).map(Self)
    }
}

macro_rules! layers {
    ($name:ident,$packed:ident,$layer:ident,$dense:ident,$transpose:ident,$d:literal) => {
        /// Differentiable binary convolution. Silent sites retain input gradients.
        pub fn $name(
            x: &Tensor,
            w: &Tensor,
            b: Option<&Tensor>,
            options: Options<$d>,
        ) -> Result<Tensor> {
            convolution(
                Source::Input(x),
                w,
                b,
                options,
                functional::$dense,
                functional::$transpose,
            )
        }
        impl PackedSpikes {
            /// Convolve set bits in the weight dtype. The bitstream is detached.
            pub fn $packed(
                &self,
                w: &Tensor,
                b: Option<&Tensor>,
                options: Options<$d>,
            ) -> Result<Tensor> {
                convolution(
                    Source::Bits(self),
                    w,
                    b,
                    options,
                    functional::$dense,
                    functional::$transpose,
                )
            }
        }
        pub type $layer = SpikeConv<$d>;
        impl SpikeConv<$d> {
            pub fn forward_packed(&self, x: &PackedSpikes) -> Result<Tensor> {
                x.$packed(&self.0.weight, self.0.bias.as_ref(), self.0.options())
            }
        }
        impl Module for SpikeConv<$d> {
            fn forward(&self, x: &Tensor) -> Result<Tensor> {
                $name(x, &self.0.weight, self.0.bias.as_ref(), self.0.options())
            }
            fn forward_with_state(
                &self,
                x: &Tensor,
                state: &FunctionalState<'_>,
            ) -> Result<Tensor> {
                let w = state.get("weight")?;
                if w.shape() != self.0.weight.shape() {
                    return Err(invalid("spike convolution weight shape changed"));
                }
                let b = self
                    .0
                    .bias
                    .as_ref()
                    .map(|_| state.get("bias"))
                    .transpose()?;
                $name(x, w, b, self.0.options())
            }
            fn parameters(&self) -> Vec<Tensor> {
                self.0.parameters()
            }
            fn named_parameters(&self) -> Vec<(String, Tensor)> {
                self.0.named_parameters()
            }
            fn train(&mut self) {
                self.0.train();
            }
            fn eval(&mut self) {
                self.0.eval();
            }
            fn is_training(&self) -> bool {
                self.0.is_training()
            }
        }
    };
}
layers!(
    spike_conv1d,
    conv1d,
    SpikeConv1d,
    conv1d_configured,
    conv_transpose1d,
    1
);
layers!(
    spike_conv2d,
    conv2d,
    SpikeConv2d,
    conv2d_configured,
    conv_transpose2d,
    2
);
layers!(
    spike_conv3d,
    conv3d,
    SpikeConv3d,
    conv3d_configured,
    conv_transpose3d,
    3
);
