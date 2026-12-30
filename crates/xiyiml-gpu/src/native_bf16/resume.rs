//! Portable, batch-independent worker checkpoints. All validation happens
//! before a single request replaces resident parameters and optimizer state.
use super::*;
use crate::accelerate::resume::{Records, integers, read_ints, records_checksum, take};
use xiyiml::checkpoint::{
    decode_named_tensors, encode_named_tensors, load_named_tensors, save_named_tensors,
};

type Entries = Vec<(String, Tensor)>;

impl NativeBf16Optimizer {
    fn from_settings(kind: i64, values: [f32; 4]) -> Result<Self> {
        let [beta1, beta2, epsilon, weight_decay] = values;
        let opt = match kind {
            0 => Self::Sgd,
            1 => Self::Momentum { momentum: beta1 },
            2 => Self::Adam {
                beta1,
                beta2,
                epsilon,
            },
            3 => Self::AdamW {
                beta1,
                beta2,
                epsilon,
                weight_decay,
            },
            _ => return Err(invalid("unknown native BF16 optimizer")),
        };
        if opt.settings()?.1 != values {
            return Err(invalid("invalid native BF16 optimizer settings"));
        }
        Ok(opt)
    }
}

impl NativeBf16Model {
    fn signature(&self) -> Vec<i64> {
        let mut data = vec![1, self.layout.len() as i64];
        for layer in &self.layout {
            data.extend([
                layer.activation as i64,
                layer.bias as i64,
                layer.train_weight as i64,
                layer.train_bias as i64,
                layer.original.len() as i64,
            ]);
            data.extend(layer.owners.map(i64::from));
            data.extend(layer.original.iter().map(|&n| n as i64));
        }
        self.program.signature(&mut data);
        data
    }

    // Same encounter order as Model::parameters in worker.cu. Emit only one
    // entry for a tied parameter, and no optimizer planes for frozen tensors.
    fn fields(layers: &[Layout], kind: u32) -> Vec<(String, Vec<usize>, usize)> {
        let mut fields = Vec::new();
        for (i, l) in layers.iter().enumerate() {
            for (slot, name, train) in [(0, "weight", l.train_weight), (1, "bias", l.train_bias)] {
                if l.owners[slot] != 0 || (slot == 1 && !l.bias) {
                    continue;
                }
                let shape = if slot == 0 {
                    l.original.clone()
                } else {
                    vec![l.weight[0]]
                };
                fields.push((
                    format!("layer/{i}/{name}"),
                    shape,
                    if train { kind.min(2) as usize } else { 0 },
                ));
            }
        }
        fields
    }

    fn records(&mut self) -> Result<Entries> {
        self.worker.require_version(5)?;
        let (kind, settings) = self.optimizer.settings()?;
        let mut data = vec![
            ("architecture".into(), integers(self.signature())?),
            (
                "optimizer".into(),
                integers(vec![kind as i64, self.steps as i64])?,
            ),
            (
                "settings".into(),
                Tensor::from_f32_values(settings.to_vec(), vec![4])?,
            ),
        ];
        let fields = Self::fields(&self.layout, kind);
        self.worker.request([11, 0, 0], &[], |r| {
            for (key, shape, count) in fields {
                data.push((key.clone(), read_tensor(r, &shape)?));
                for index in 0..count {
                    let mut values = vec![0f32; shape.iter().product()];
                    r.read_exact(bytemuck::cast_slice_mut(&mut values))?;
                    let tensor =
                        Tensor::from_f32_values(values, shape.clone()).map_err(io::Error::other)?;
                    data.push((format!("{key}/moment/{index}"), tensor));
                }
            }
            Ok(())
        })?;
        data.push(("checksum".into(), integers(vec![records_checksum(&data)?])?));
        Ok(data)
    }

    fn restore_records(&mut self, mut data: Entries) -> Result<()> {
        self.worker.require_version(5)?;
        let index = data
            .iter()
            .position(|(name, _)| name == "checksum")
            .ok_or_else(|| invalid("missing BF16 checkpoint checksum"))?;
        let (_, checksum) = data.swap_remove(index);
        if checksum.shape() != [1] || checksum.data_i64()? != [records_checksum(&data)?] {
            return Err(invalid("native BF16 checkpoint checksum mismatch"));
        }
        let mut records: Records = data.into_iter().collect();
        let arch = take(&mut records, "architecture")?;
        let signature = self.signature();
        if arch.shape() != [signature.len()] || arch.data_i64()? != signature {
            return Err(invalid(
                "native BF16 checkpoint architecture or parameter sharing mismatch",
            ));
        }
        let [kind, steps] = read_ints(&mut records, "optimizer")?;
        let settings = take(&mut records, "settings")?;
        if settings.shape() != [4] {
            return Err(invalid("invalid BF16 optimizer settings shape"));
        }
        let bits: [u32; 4] = settings
            .data_f32_bits()?
            .try_into()
            .map_err(|_| invalid("missing BF16 settings"))?;
        let optimizer = NativeBf16Optimizer::from_settings(kind, bits.map(f32::from_bits))?;
        let mut payload: Vec<u16> = bytemuck::cast_slice(&bits).to_vec();
        payload.extend_from_slice(bytemuck::cast_slice(&[steps]));
        for (key, shape, count) in Self::fields(&self.layout, kind as u32) {
            let tensor = take(&mut records, &key)?;
            if tensor.dtype() != DType::BF16 || tensor.shape() != shape {
                return Err(invalid(format!(
                    "invalid native BF16 checkpoint parameter {key}"
                )));
            }
            payload.extend(packed(&tensor)?);
            for index in 0..count {
                let moment = take(&mut records, &format!("{key}/moment/{index}"))?;
                if moment.shape() != shape || moment.dtype() != DType::F32 {
                    return Err(invalid("invalid native BF16 optimizer moment"));
                }
                let values = moment.data_f32_bits()?;
                if values.iter().any(|&bits| {
                    let v = f32::from_bits(bits);
                    !v.is_finite() || (index == 1 && v < 0.)
                }) {
                    return Err(invalid("invalid native BF16 optimizer moment value"));
                }
                payload.extend_from_slice(bytemuck::cast_slice(&values));
            }
        }
        if !records.is_empty() {
            return Err(invalid("unexpected native BF16 checkpoint entries"));
        }
        self.worker
            .request([12, kind as u32, 0], &[&payload], |_| Ok(()))?;
        self.optimizer = optimizer;
        self.steps = steps as u64;
        Ok(())
    }

    /// Encode BF16 weights, F32 optimizer state, configuration and step count.
    /// The input batch and per-call learning rate belong to the caller.
    pub fn checkpoint(&mut self) -> Result<Vec<u8>> {
        encode_named_tensors(&self.records()?)
    }

    /// Restore into an identical architecture, keeping any bound batch.
    pub fn restore_checkpoint(&mut self, bytes: &[u8]) -> Result<()> {
        self.restore_records(decode_named_tensors(bytes)?)
    }

    /// Atomically save a resumable checkpoint using XiyiML named tensors.
    pub fn save_checkpoint(&mut self, path: impl AsRef<Path>) -> Result<()> {
        save_named_tensors(path, &self.records()?)
    }

    /// Validate the entire checkpoint before replacing weights and optimizer.
    pub fn load_checkpoint(&mut self, path: impl AsRef<Path>) -> Result<()> {
        self.restore_records(load_named_tensors(path)?)
    }
}

impl NativeBf16Linear {
    /// Access the full optimizer, snapshot and checkpoint API.
    pub fn model_mut(&mut self) -> &mut NativeBf16Model {
        &mut self.0
    }
}
