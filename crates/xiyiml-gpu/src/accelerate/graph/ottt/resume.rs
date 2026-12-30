use super::*;
use std::{collections::BTreeMap, path::Path};

// Two graphs with identical weight and carry shapes can still use different
// leakage, reset or surrogate rules. Include the ordered cell configuration.
pub(super) fn dynamics(net: &OtttSequential) -> Result<Vec<i64>> {
    use xiyiml::snn::{NeuronDynamics, Reset, online::OnlineLif};
    let mut words = vec![1];
    let layers = net.layers();
    for (i, _) in layers.iter().enumerate() {
        let Some(lif) = layers.get_as::<OnlineLif>(i) else {
            continue;
        };
        let neuron = lif.neuron();
        let NeuronDynamics::Leaky { tau, decay_input } = *neuron.dynamics() else {
            return Err(invalid("expected an online LIF cell"));
        };
        let config = neuron.config();
        let (hard, rest) = match config.reset {
            Reset::Hard(v) => (1, v),
            Reset::Soft => (0, 0.),
        };
        let mut surrogate = [0; 15];
        crate::spikes::set_surrogate(&mut surrogate, config.surrogate)?;
        words.extend([
            i as i64,
            i64::from(lif.tracks_trace()),
            tau.to_bits() as i64,
            i64::from(decay_input),
            config.threshold.to_bits() as i64,
            hard,
            rest.to_bits() as i64,
            i64::from(config.detach_reset),
        ]);
        words.extend(surrogate[9..].iter().copied().map(i64::from));
    }
    Ok(words)
}

impl GpuOttt<'_> {
    /// Save weights, dropout streams, pending membrane voltages, traces and
    /// locked masks at a frame boundary, including immediately after reset.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>, state: &GpuTrainingState) -> Result<()> {
        self.save_training(path.as_ref(), state, None)
    }

    pub(super) fn save_training(
        &self,
        path: &Path,
        state: &GpuTrainingState,
        optimizer: Option<&mlp::AdamState>,
    ) -> Result<()> {
        let mut header = vec![1_i64];
        if let Some(dims) = &self.shape {
            header.extend(dims.iter().map(|&n| n as i64));
        }
        let n = header.len();
        let mut extras = vec![("ottt/frame".into(), Tensor::from_i64(header, vec![n])?)];
        extras.push((
            "ottt/dynamics".into(),
            Tensor::from_i64(self.dynamics.clone(), vec![self.dynamics.len()])?,
        ));
        let values = self
            .model
            .gpu
            .download(&self.state.iter().collect::<Vec<_>>())?;
        for (i, value) in values.into_iter().enumerate() {
            extras.push((format!("ottt/state/{i}"), value));
        }
        self.model.save_training(path, state, optimizer, &extras)
    }

    /// Resume before the next frame. A mismatched or incomplete state must not
    /// replace either the existing weights or the running stream.
    pub fn load_checkpoint(&mut self, path: impl AsRef<Path>) -> Result<GpuTrainingState> {
        Ok(self.load_training(path.as_ref(), false)?.0)
    }

    pub(super) fn load_training(
        &mut self,
        path: &Path,
        adam: bool,
    ) -> Result<(GpuTrainingState, Option<mlp::AdamState>)> {
        let gpu = self.model.gpu.clone();
        let Plan::Graph(layers, _) = &self.model.plan else {
            unreachable!()
        };
        let layers = layers.clone();
        let first = &self.first;
        let (training, optimizer, (shape, state)) =
            self.model.load_training(path, adam, |extras| {
                let mut records = extras.into_iter().collect::<BTreeMap<_, _>>();
                let cells = records
                    .remove("ottt/dynamics")
                    .ok_or_else(|| invalid("missing OTTT dynamics"))?;
                if cells.ndim() != 1 || cells.data_i64()? != self.dynamics {
                    return Err(invalid("OTTT cell dynamics differ"));
                }
                let meta = records
                    .remove("ottt/frame")
                    .ok_or_else(|| invalid("missing OTTT frame header"))?;
                let header = meta.data_i64()?;
                if meta.ndim() != 1 || header.first() != Some(&1) {
                    return Err(invalid("invalid OTTT frame header"));
                }
                if header.len() == 1 && records.is_empty() {
                    return Ok((None, Vec::new()));
                }
                if header.len() < 2 || records.len() != first.state_slots.len() {
                    return Err(invalid("incomplete OTTT frame state"));
                }
                let shape = header[1..]
                    .iter()
                    .map(|&n| usize::try_from(n).map_err(|_| invalid("invalid frame shape")))
                    .collect::<Result<Vec<_>>>()?;
                // Infer every carry shape using the compiled first frame. Discard
                // the encoder, so this cannot draw a mask or update a running value.
                let input = gpu.allocate(&shape)?;
                let (_, expected) = gpu.capture(|| {
                    let tape = first.evaluate(&layers, &[&input])?;
                    Ok(first
                        .state_slots
                        .iter()
                        .map(|&i| tape[i].shape().to_vec())
                        .collect::<Vec<_>>())
                })?;
                let mut state = Vec::with_capacity(expected.len());
                for (i, dims) in expected.iter().enumerate() {
                    let value = records
                        .remove(&format!("ottt/state/{i}"))
                        .ok_or_else(|| invalid("missing OTTT state"))?;
                    if value.shape() != *dims
                        || !value.cpu_read(|v| v.iter().all(|x| x.is_finite()), |_| false)?
                    {
                        return Err(invalid("invalid OTTT state"));
                    }
                    state.push(gpu.upload(&value)?);
                }
                Ok((Some(shape), state))
            })?;
        self.shape = shape;
        self.state = state;
        Ok((training, optimizer))
    }
}
