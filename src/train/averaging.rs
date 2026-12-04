//! SWA/EMA snapshots independent of model ownership and autograd identities.
use crate::{DType, Error, Result, Tensor, checkpoint, nn::Module};
use std::{collections::BTreeMap, path::Path};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AveragingStrategy {
    Stochastic,
    Exponential { decay: f64 },
}
#[derive(Debug)]
pub struct ModelAverager {
    strategy: AveragingStrategy,
    use_buffers: bool,
    count: u64,
    parameters: BTreeMap<String, Tensor>,
    buffers: BTreeMap<String, Tensor>,
}
fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}
fn named_map(tensors: Vec<(String, Tensor)>) -> Result<BTreeMap<String, Tensor>> {
    let mut map = BTreeMap::new();
    for (name, tensor) in tensors {
        if map.insert(name, tensor).is_some() {
            return Err(invalid("duplicate averaging state name"));
        }
    }
    Ok(map)
}
fn validate_strategy(strategy: AveragingStrategy) -> Result<()> {
    if let AveragingStrategy::Exponential { decay } = strategy
        && (!decay.is_finite() || !(0.0..=1.0).contains(&decay))
    {
        return Err(invalid("EMA decay must be finite and in [0,1]"));
    }
    Ok(())
}
fn checked_values(tensor: &Tensor) -> Result<()> {
    if tensor.dtype().is_floating() && tensor.data().iter().any(|v| !v.is_finite()) {
        return Err(invalid("model averaging requires finite floating values"));
    }
    Ok(())
}
impl ModelAverager {
    pub fn new(strategy: AveragingStrategy, use_buffers: bool) -> Result<Self> {
        validate_strategy(strategy)?;
        Ok(Self {
            strategy,
            use_buffers,
            count: 0,
            parameters: BTreeMap::new(),
            buffers: BTreeMap::new(),
        })
    }
    pub fn num_averaged(&self) -> u64 {
        self.count
    }
    pub fn strategy(&self) -> AveragingStrategy {
        self.strategy
    }
    pub fn use_buffers(&self) -> bool {
        self.use_buffers
    }
    fn average_map(
        &self,
        previous: &BTreeMap<String, Tensor>,
        source: BTreeMap<String, Tensor>,
        average: bool,
    ) -> Result<BTreeMap<String, Tensor>> {
        if self.count > 0
            && (previous.len() != source.len()
                || source.iter().any(|(n, t)| {
                    previous
                        .get(n)
                        .is_none_or(|p| p.shape() != t.shape() || p.dtype() != t.dtype())
                }))
        {
            return Err(invalid("averaged model names, shape or dtype changed"));
        }
        let mut out = BTreeMap::new();
        for (name, tensor) in source {
            checked_values(&tensor)?;
            let value = if self.count == 0 || !average || !tensor.dtype().is_floating() {
                tensor.detach().copy()
            } else {
                let old = previous[&name].data();
                let current = tensor.data();
                let factor = match self.strategy {
                    AveragingStrategy::Stochastic => 1.0 / (self.count as f64 + 1.0),
                    AveragingStrategy::Exponential { decay } => 1.0 - decay,
                };
                let values: Vec<_> = old
                    .iter()
                    .zip(current)
                    .map(|(&a, b)| (1.0 - factor) * a + factor * b)
                    .collect();
                if values
                    .iter()
                    .any(|&v| !tensor.dtype().can_represent_finite(v))
                {
                    return Err(invalid("averaged values overflow"));
                }
                Tensor::new_with_dtype(values, tensor.shape(), tensor.dtype())?
            };
            out.insert(name, value);
        }
        Ok(out)
    }
    /// First update copies values. Later updates average floating parameters;
    /// integer/bool buffers always copy the newest source value.
    pub fn update(&mut self, model: &(impl Module + ?Sized)) -> Result<()> {
        model.validate_initialized()?;
        let next = self
            .count
            .checked_add(1)
            .ok_or_else(|| invalid("model averaging counter overflow"))?;
        let parameters =
            self.average_map(&self.parameters, named_map(model.named_parameters())?, true)?;
        let buffers = self.average_map(
            &self.buffers,
            named_map(model.named_buffers())?,
            self.use_buffers,
        )?;
        self.parameters = parameters;
        self.buffers = buffers;
        self.count = next;
        Ok(())
    }
    /// Copy snapshots to an explicitly constructed evaluation model. This does
    /// not copy RNG/modes or recreate the model architecture, and preserves IDs.
    pub fn copy_to(&self, model: &(impl Module + ?Sized)) -> Result<()> {
        model.validate_initialized()?;
        if self.count == 0 {
            return Err(invalid("cannot copy an uninitialized model average"));
        }
        let mut expected = Vec::new();
        expected.extend(
            model
                .named_parameters()
                .into_iter()
                .map(|(n, t)| (format!("parameter/{n}"), t)),
        );
        expected.extend(
            model
                .named_buffers()
                .into_iter()
                .map(|(n, t)| (format!("buffer/{n}"), t)),
        );
        let saved = self.model_tensors();
        let candidate = self
            .parameters
            .iter()
            .chain(&self.buffers)
            .map(|(n, t)| (n.clone(), t.clone()))
            .collect();
        checkpoint::restore_named_tensors_with_validation(&expected, &saved, || {
            model.validate_state_dict(&candidate)
        })
    }
    fn model_tensors(&self) -> Vec<(String, Tensor)> {
        self.parameters
            .iter()
            .map(|(n, t)| (format!("parameter/{n}"), t.clone()))
            .chain(
                self.buffers
                    .iter()
                    .map(|(n, t)| (format!("buffer/{n}"), t.clone())),
            )
            .collect()
    }
    /// Owned detached snapshots; mutations of returned tensors cannot alter the average.
    pub fn state_dict(&self) -> Result<Vec<(String, Tensor)>> {
        let mut state = self
            .model_tensors()
            .into_iter()
            .map(|(n, t)| (n, t.detach().copy()))
            .collect::<Vec<_>>();
        state.push((
            "averager/count".into(),
            Tensor::from_i64(
                vec![
                    (self.count as u32) as i64,
                    ((self.count >> 32) as u32) as i64,
                ],
                vec![2],
            )?,
        ));
        let (kind, decay) = match self.strategy {
            AveragingStrategy::Stochastic => (0.0, 0.0),
            AveragingStrategy::Exponential { decay } => (1.0, decay),
        };
        state.push((
            "averager/config".into(),
            Tensor::new(vec![kind, decay, f64::from(self.use_buffers)], vec![3])?,
        ));
        Ok(state)
    }
    pub fn from_state_dict(state: Vec<(String, Tensor)>) -> Result<Self> {
        let mut state = named_map(state)?;
        let config = state
            .remove("averager/config")
            .ok_or_else(|| invalid("missing averaging configuration"))?;
        let count = state
            .remove("averager/count")
            .ok_or_else(|| invalid("missing averaging count"))?;
        if config.shape() != [3]
            || config.dtype() != DType::F64
            || count.shape() != [2]
            || count.dtype() != DType::I64
        {
            return Err(invalid("invalid averaging metadata schema"));
        }
        let config = config.data();
        let count = count.data_i64()?;
        if count.iter().any(|&v| v < 0 || v > i64::from(u32::MAX))
            || !matches!(config[2], 0.0 | 1.0)
        {
            return Err(invalid("invalid averaging metadata values"));
        }
        let strategy = match config[0] {
            0.0 if config[1] == 0.0 => AveragingStrategy::Stochastic,
            1.0 => AveragingStrategy::Exponential { decay: config[1] },
            _ => return Err(invalid("unknown averaging strategy")),
        };
        let mut out = Self::new(strategy, config[2] == 1.0)?;
        out.count = count[0] as u64 | ((count[1] as u64) << 32);
        for (name, tensor) in state {
            checked_values(&tensor)?;
            let (map, key) = if let Some(key) = name.strip_prefix("parameter/") {
                (&mut out.parameters, key)
            } else if let Some(key) = name.strip_prefix("buffer/") {
                (&mut out.buffers, key)
            } else {
                return Err(invalid("unknown averaging tensor namespace"));
            };
            map.insert(key.into(), tensor.detach().copy());
        }
        if out.count == 0 && (!out.parameters.is_empty() || !out.buffers.is_empty()) {
            return Err(invalid(
                "uninitialized average cannot contain model tensors",
            ));
        }
        Ok(out)
    }
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        checkpoint::encode_named_tensors(&self.state_dict()?)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_state_dict(checkpoint::decode_named_tensors(bytes)?)
    }
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        checkpoint::save_named_tensors(path, &self.state_dict()?)
    }
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_state_dict(checkpoint::load_named_tensors(path)?)
    }
}
