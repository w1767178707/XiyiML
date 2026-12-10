use super::{CpuProcessGroup, Module};
use crate::{
    Result, Tensor,
    random::RngState,
    safetensors::{self, SafeTensors},
};
use std::collections::{BTreeMap, HashMap};

pub(super) fn schema(named: &[(String, Tensor)]) -> String {
    let mut ids = HashMap::new();
    let mut entries = Vec::new();
    for (i, (name, t)) in named.iter().enumerate() {
        let id = *ids.entry(t.id()).or_insert(i);
        entries.push((name, t.shape(), t.dtype(), t.requires_grad(), id));
    }
    format!("{entries:?}")
}

fn synchronize(
    group: &CpuProcessGroup,
    tag: &str,
    named: Vec<(String, Tensor)>,
    module: &impl Module,
) -> Result<()> {
    let label = format!("{tag}/{}", schema(&named));
    let archive = SafeTensors::new(named.iter().cloned(), BTreeMap::new())?;
    let received = group.broadcast(&label, safetensors::encode(&archive)?)?;
    let pending = (|| {
        let decoded = safetensors::decode(&received)?.tensors;
        let mut candidate = module.state_dict();
        candidate.extend(decoded.iter().map(|(n, t)| (n.clone(), t.clone())));
        module.validate_state_dict(&candidate)?;
        crate::checkpoint::validate_assignments(&named, &decoded.into_iter().collect::<Vec<_>>())
    })();
    let failed = group.sum("ddp/state-validation", &[f64::from(pending.is_err())])?[0];
    let updates = pending?;
    if failed != 0.0 {
        return Err(crate::Error::InvalidArgument(
            "another DDP rank rejected the model state".into(),
        ));
    }
    if group.rank() != 0 {
        crate::checkpoint::apply_assignments(updates)?;
    }
    Ok(())
}

/// CPU data parallelism with one local model and optimizer per process.
/// Construction broadcasts rank-zero parameters and buffers. Each forward
/// broadcasts persistent buffers before evaluating the rank-local minibatch.
/// Call `sync_gradients` on every rank after backward and before each optimizer
/// step. The rank average matches equal-weight local losses; for uneven batches
/// scale each local summed loss by world_size/global_sample_count.
///
/// ```no_run
/// use std::{net::SocketAddr, time::Duration};
/// use xiyiml::{Result, Tensor, nn::{CpuProcessGroup, DistributedDataParallel, Linear, Module},
///     optim::{Optimizer, Sgd}, random::Rng};
///
/// fn train_rank(addr: SocketAddr, rank: usize, world: usize, input: &Tensor) -> Result<()> {
///     let group = CpuProcessGroup::connect(addr, rank, world, Duration::from_secs(30))?;
///     let model = DistributedDataParallel::new(Linear::new(2, 1, true, &mut Rng::new(7))?, group)?;
///     let mut optim = Sgd::new(model.parameters(), 0.01)?;
///     optim.zero_grad();
///     model.forward(input)?.mean()?.backward()?;
///     model.sync_gradients()?;
///     optim.step()
/// }
/// ```
#[derive(Debug)]
pub struct DistributedDataParallel<M> {
    pub module: M,
    group: CpuProcessGroup,
}

impl<M: Module> DistributedDataParallel<M> {
    pub fn new(module: M, group: CpuProcessGroup) -> Result<Self> {
        module.validate_initialized()?;
        synchronize(
            &group,
            "ddp/init",
            module
                .named_parameters()
                .into_iter()
                .chain(module.named_buffers())
                .collect(),
            &module,
        )?;
        Ok(Self { module, group })
    }
    pub fn process_group(&self) -> &CpuProcessGroup {
        &self.group
    }
    /// Average leaf gradients across ranks. A parameter unused everywhere keeps
    /// its absent gradient. Ranks missing an otherwise used gradient contribute zero.
    pub fn sync_gradients(&self) -> Result<()> {
        let params = self.module.trainable_parameters()?;
        let mut flat = Vec::new();
        for p in &params {
            if let Some(g) = p.grad() {
                flat.push(1.0);
                flat.extend(g);
            } else {
                flat.push(0.0);
                flat.resize(flat.len() + p.numel(), 0.0);
            }
        }
        let label = format!("ddp/grads/{}", schema(&self.module.named_parameters()));
        let summed = self.group.sum(&label, &flat)?;
        let mut cursor = 0;
        for p in params {
            let end = cursor + 1 + p.numel();
            if summed[cursor] > 0.0 {
                let g = summed[cursor + 1..end]
                    .iter()
                    .map(|g| g / self.group.world_size() as f64)
                    .collect();
                p.set_grad(g)?;
            }
            cursor = end;
        }
        Ok(())
    }
}

impl<M: Module> Module for DistributedDataParallel<M> {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let buffers = self.module.named_buffers();
        if !buffers.is_empty() {
            synchronize(&self.group, "ddp/buffers", buffers, &self.module)?;
        }
        self.module.forward(x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.module.parameters()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.module.named_parameters()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.module.named_buffers()
    }
    fn validate_initialized(&self) -> Result<()> {
        self.module.validate_initialized()
    }
    fn validate_state_dict(&self, state: &BTreeMap<String, Tensor>) -> Result<()> {
        self.module.validate_state_dict(state)
    }
    fn rng_states(&self) -> Vec<(String, RngState)> {
        self.module.rng_states()
    }
    fn validate_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        self.module.validate_rng_states(states)
    }
    fn load_rng_states(&self, states: &[(String, RngState)]) -> Result<()> {
        self.module.load_rng_states(states)
    }
    fn named_mode_states(&self) -> Vec<(String, bool)> {
        self.module.named_mode_states()
    }
    fn validate_mode_states(&self, states: &[(String, bool)]) -> Result<()> {
        self.module.validate_mode_states(states)
    }
    fn load_mode_states(&mut self, states: &[(String, bool)]) -> Result<()> {
        self.module.load_mode_states(states)
    }
    fn train(&mut self) {
        self.module.train();
    }
    fn eval(&mut self) {
        self.module.eval();
    }
    fn is_training(&self) -> bool {
        self.module.is_training()
    }
}
