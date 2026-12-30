//! Graph checkpoints retain exact parameter order, shared slots, training masks,
//! per-layer random streams and running statistics. Stage the whole restore before
//! replacing any buffer referenced by an existing executable.
use super::*;
use crate::{
    GpuTrainingState,
    accelerate::resume::{
        Extras, Records, decode_adam, encode_adam, integers, read, read_ints, take,
    },
};
use std::path::Path;
use xiyiml::checkpoint::save_named_tensors;

impl Kernel<'_> {
    fn stream(&self) -> Option<&Buffer> {
        match &self.op {
            Op::Spatial(m) => m.stream(),
            op => op.random().map(|r| r.stream()),
        }
    }

    // Compare configurations, never device handles, current weights or RNG values.
    // Pack UTF-8 labels without hashing so different arguments cannot collide.
    fn describe(&self, layout: &mut Vec<i64>) -> Result<()> {
        let name = match &self.op {
            Op::Weight(_) => "weight".into(),
            Op::Linear(_, bias) => format!("linear/{}", bias.is_some()),
            Op::Flex(m) => m.checkpoint_config(layout)?,
            Op::Conv(c) => c.checkpoint_config(),
            Op::Cable(h) => {
                let c = h.source().cell();
                format!(
                    "hh/{:?}/{}/{:?}/{:?}/{:?}/{:?}/{}/{}/{}/{:?}/{}",
                    h.mode,
                    h.source().is_rate(),
                    c.base(),
                    c.morphology(),
                    c.synapses(),
                    c.solver(),
                    c.substeps(),
                    c.iterations(),
                    c.tolerance(),
                    c.readout(),
                    c.surrogate_alpha()
                )
            }
            Op::Local(b) => match &b.kind {
                local::Kind::Bilinear => "bilinear".into(),
                local::Kind::Recurrent(spec) => format!("recurrent/{spec:?}"),
                local::Kind::Mamba(spec) => format!("mamba/{spec:?}"),
                local::Kind::Attention(spec) => {
                    let (tag, mask) = spec.checkpoint_config();
                    layout.push(i64::from(mask.is_some()));
                    if let Some(mask) = mask {
                        label(layout, &format!("{:?}", mask.shape()));
                        // Additive masks can contain negative infinity.
                        layout.extend(
                            mask.to_cpu()?
                                .data()
                                .into_iter()
                                .map(|v| v.to_bits() as i64),
                        );
                    }
                    tag
                }
            },
            Op::Embedding(e) => e.checkpoint_config(),
            Op::Norm(n) => n.checkpoint_config(),
            Op::Random(_) => "random".into(),
            Op::Spatial(m) => m.checkpoint_config(),
            Op::Flow(f) => format!("flow/{:?}", f.definition),
            op @ (Op::Point(..)
            | Op::Binary(_)
            | Op::Softmax(..)
            | Op::Softmax2d
            | Op::MaskedSoftmax
            | Op::Half(..)
            | Op::Channels
            | Op::Rows(_)
            | Op::Choose
            | Op::Grid(_)
            | Op::Stack(_)
            | Op::Matrix
            | Op::Reshape(_)
            | Op::Shape(_)
            | Op::Flatten(_)
            | Op::Transpose(..)
            | Op::Reduce(..)
            | Op::Select(..)
            | Op::Narrow(..)
            | Op::Concat(_)
            | Op::Unsqueeze(_)
            | Op::Squeeze(_)
            | Op::Detach
            | Op::Mse) => format!("{op:?}"),
        };
        label(layout, &name);
        if let Some(random) = self.op.random() {
            let options = match random {
                random64::Random::Drop(d) => d.checkpoint_stream().1,
                random64::Random::Relu(r, _) => {
                    format!("rrelu/{:?}/{}", r.bounds(), r.is_training())
                }
            };
            label(layout, &options);
        } else {
            label(layout, "");
        }
        Ok(())
    }
}

fn label(layout: &mut Vec<i64>, text: &str) {
    layout.push(text.len() as i64);
    for chunk in text.as_bytes().chunks(8) {
        let mut bytes = [0u8; 8];
        bytes[..chunk.len()].copy_from_slice(chunk);
        layout.push(i64::from_le_bytes(bytes));
    }
}

fn moments(t: &Tensor, shape: &[usize]) -> Result<()> {
    let values = checked(t, shape)?;
    let n = shape[1];
    let (second, maximum) = values[n..].split_at(n);
    if second.iter().any(|&v| v < 0.) || second.iter().zip(maximum).any(|(v, m)| m < v) {
        return Err(invalid(
            "invalid F64 Adam second moment or AMSGrad running maximum",
        ));
    }
    Ok(())
}

fn checked(t: &Tensor, shape: &[usize]) -> Result<Vec<f64>> {
    if t.dtype() != DType::F64 || t.shape() != shape {
        return Err(invalid("F64 checkpoint shape or precision mismatch"));
    }
    let data = t.data();
    if !data.iter().all(|v| v.is_finite()) {
        return Err(invalid("non-finite F64 checkpoint data"));
    }
    Ok(data)
}

impl Model64<'_> {
    fn layout(&self) -> Result<Tensor> {
        self.check_flags()?;
        let mut layout = vec![
            2,
            i64::from(self.source.is_training()),
            self.inputs as i64,
            self.outputs.len() as i64,
            self.params.len() as i64,
            self.kernels.len() as i64,
        ];
        label(
            &mut layout,
            &format!(
                "{:?}/{:?}/{:?}/{}",
                self.scan, self.lengths, self.state_shapes, self.streams
            ),
        );
        layout.extend(self.outputs.iter().map(|&i| i as i64));
        layout.extend(self.active.iter().map(|&v| i64::from(v)));
        let mut streams = Vec::new();
        for k in &self.kernels {
            k.describe(&mut layout)?;
            // Preserve sharing when one dropout is used by multiple attention nodes.
            let stream = k.stream().map_or(-1, |v| {
                if let Some(i) = streams.iter().position(|&s| s == v) {
                    i as i64
                } else {
                    streams.push(v);
                    (streams.len() - 1) as i64
                }
            });
            layout.extend([stream, k.slots.len() as i64]);
            layout.extend(k.slots.iter().map(|&i| i as i64));
        }
        for step in &self.steps {
            layout.extend([
                step.kernel as i64,
                step.x as i64,
                step.y.map_or(-1, |v| v as i64),
                step.z.map_or(-1, |v| v as i64),
            ]);
        }
        integers(layout)
    }

    fn checkpoint_keys(&self) -> Vec<String> {
        let named = self.source.named_parameters();
        self.params
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let name = named
                    .iter()
                    .find(|(_, w)| w.id() == p.id())
                    .map_or("", |(s, _)| s.as_str());
                format!("graph64/weight/{i}/{name}")
            })
            .collect()
    }

    pub(crate) fn save_training(
        &self,
        path: &Path,
        state: &GpuTrainingState,
        adam: Option<&GpuCableAdam64>,
        extras: &[(String, Tensor)],
    ) -> Result<()> {
        let mut records = Records::new();
        state.encode(&mut records, Some(self), adam.is_some(), extras)?;
        records.insert("graph64/layout".into(), self.layout()?);
        let weights = self.weights();
        for ((key, t), w) in self
            .checkpoint_keys()
            .into_iter()
            .zip(download(&self.gpu, &weights)?)
            .zip(weights)
        {
            checked(&t, w.shape())?;
            records.insert(key, t);
        }
        let mut written = Vec::new();
        for (i, k) in self.kernels.iter().enumerate() {
            if let Op::Norm(n) = &k.op
                && let Some(t) = n.checkpoint_state()
            {
                let v = t.to_cpu()?;
                n.validate_state(&checked(&v, t.shape())?)?;
                records.insert(format!("graph64/stats/{i}"), v);
            }
            if let Some(stream) = k.stream()
                && !written.contains(&stream)
            {
                written.push(stream);
                let value = self.gpu.readback(
                    8,
                    |enc, buf| enc.copy_buffer_to_buffer(stream, 0, buf, 0, 8),
                    |bytes| Ok(i64::from_le_bytes(bytes.try_into().map_err(backend)?)),
                )?;
                records.insert(format!("graph64/rng/{i}"), integers(vec![value])?);
            }
        }
        if let Some(opt) = adam {
            encode_adam(&mut records, opt.config(), opt.steps())?;
            for (i, v) in opt.moments.iter().enumerate() {
                let t = v.to_cpu()?;
                moments(&t, v.shape())?;
                records.insert(format!("graph64/moment/{i}"), t);
            }
        }
        save_named_tensors(path, &records.into_iter().collect::<Vec<_>>())
    }

    pub(crate) fn load_training<T>(
        &mut self,
        path: &Path,
        adam: Option<&mut GpuCableAdam64>,
        check: impl FnOnce(Extras) -> Result<T>,
    ) -> Result<(GpuTrainingState, T)> {
        let mut records = read(path)?;
        let result = GpuTrainingState::decode(&mut records, Some(&*self), adam.is_some(), check)?;
        let layout = take(&mut records, "graph64/layout")?;
        if layout.shape() != [layout.numel()] || layout.data_i64()? != self.layout()?.data_i64()? {
            return Err(invalid("different F64 graph layout or trainability"));
        }
        let mut weights = vec![];
        for (name, w) in self.checkpoint_keys().into_iter().zip(self.weights()) {
            let t = take(&mut records, &name)?;
            checked(&t, w.shape())?;
            weights.push(self.gpu.upload_f64(&t)?);
        }
        let mut copies = vec![];
        let mut restored = Vec::new();
        for (i, k) in self.kernels.iter().enumerate() {
            if let Op::Norm(n) = &k.op
                && let Some(t) = n.checkpoint_state()
            {
                let v = take(&mut records, &format!("graph64/stats/{i}"))?;
                n.validate_state(&checked(&v, t.shape())?)?;
                copies.push((
                    self.gpu.upload_f64(&v)?.buffer().clone(),
                    t.buffer().clone(),
                ));
            }
            if let Some(stream) = k.stream()
                && !restored.contains(&stream)
            {
                restored.push(stream);
                let [seed] = read_ints(&mut records, &format!("graph64/rng/{i}"))?;
                let buffer = self
                    .gpu
                    .init(&[seed as u32, (seed >> 32) as u32], Usage::COPY_SRC);
                copies.push((buffer, stream.clone()));
            }
        }
        let next = if adam.is_some() {
            let (cfg, step) = decode_adam(&mut records)?;
            let mut new = GpuCableAdam64::new(&self.gpu, &weights.iter().collect::<Vec<_>>(), cfg)?;
            new.step = step;
            for (i, v) in new.moments.iter_mut().enumerate() {
                let t = take(&mut records, &format!("graph64/moment/{i}"))?;
                moments(&t, v.shape())?;
                *v = self.gpu.upload_f64(&t)?;
            }
            Some(new)
        } else {
            None
        };
        if !records.is_empty() {
            return Err(invalid("unexpected F64 checkpoint data"));
        }
        if !copies.is_empty() {
            self.gpu.record(|enc| {
                for (src, dst) in &copies {
                    enc.copy_buffer_to_buffer(src, 0, dst, 0, src.size());
                }
                Ok(())
            })?;
        }
        self.install_weights(&weights);
        if let (Some(opt), Some(new)) = (adam, next) {
            *opt = new;
        }
        Ok(result)
    }
}
