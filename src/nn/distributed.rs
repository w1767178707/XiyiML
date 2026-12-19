use super::{CollectiveRun, CpuProcessGroup, Module, agree};
use crate::{
    Result, Tensor,
    random::RngState,
    safetensors::{self, SafeTensors},
};
use std::collections::{BTreeMap, HashMap};
mod sharded;
pub use sharded::ShardedOptimizer;

pub(super) fn schema(named: &[(String, Tensor)]) -> String {
    let mut ids = HashMap::new();
    let mut entries = Vec::new();
    for (i, (name, t)) in named.iter().enumerate() {
        let id = *ids.entry(t.id()).or_insert(i);
        entries.push((name, t.shape(), t.dtype(), t.requires_grad(), id));
    }
    format!("{entries:?}")
}

/// Reduction order must follow registered names; custom modules may enumerate
/// optimizer parameters in a different order on different replicas.
pub(super) fn named_trainable(
    module: &(impl Module + ?Sized),
    named: &[(String, Tensor)],
) -> Result<Vec<(String, Tensor)>> {
    let mut remaining = module
        .trainable_parameters()?
        .into_iter()
        .map(|p| p.id())
        .collect::<std::collections::HashSet<_>>();
    let ordered = named
        .iter()
        .filter(|(_, p)| remaining.remove(&p.id()))
        .cloned()
        .collect();
    if !remaining.is_empty() {
        return Err(crate::Error::InvalidArgument(
            "parallel training requires a name for each trainable parameter".into(),
        ));
    }
    Ok(ordered)
}

fn synchronize(
    group: &CpuProcessGroup,
    tag: &str,
    named: Vec<(String, Tensor)>,
    module: &(impl Module + ?Sized),
) -> Result<()> {
    let label = format!("{tag}/{}", schema(&named));
    let payload = if group.rank() == 0 {
        SafeTensors::new(named.iter().cloned(), BTreeMap::new())
            .and_then(|archive| safetensors::encode(&archive))
    } else {
        Ok(Vec::new())
    };
    // A zero-length broadcast propagates a root-side encoding failure to all ranks.
    let (payload, error) = match payload {
        Ok(bytes) => (bytes, None),
        Err(e) => (Vec::new(), Some(e)),
    };
    let received = group.broadcast(&label, payload)?;
    if received.is_empty() {
        return Err(error.unwrap_or_else(|| {
            crate::Error::InvalidArgument("rank zero could not encode model state".into())
        }));
    }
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
        CollectiveRun::new(Some(group)).finish(crate::checkpoint::apply_assignments(updates))?;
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
        agree(
            Some(&group),
            "ddp/validate-initialized",
            module.validate_initialized(),
        )?;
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
        CollectiveRun::new(Some(&self.group)).finish(self.reduce_gradients())
    }

    fn reduce_gradients(&self) -> Result<()> {
        let params = named_trainable(&self.module, &self.module.named_parameters())?;
        if self.group.world_size() == 1 {
            return Ok(());
        }
        let mut flat = Vec::with_capacity(params.iter().map(|(_, p)| 1 + p.numel()).sum());
        for (_, p) in &params {
            if let Some(g) = p.grad_slice() {
                flat.push(1.0);
                flat.extend_from_slice(&g);
            } else {
                flat.push(0.0);
                flat.resize(flat.len() + p.numel(), 0.0);
            }
        }
        let label = format!("ddp/grads/{}", schema(&params));
        let summed = self.group.sum(&label, &flat)?;
        let mut cursor = 0;
        for (_, p) in params {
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
    fn visit_step_children(&mut self, visit: &mut dyn FnMut(&mut dyn Module)) {
        visit(&mut self.module);
    }
    fn step_mode(&self) -> Option<super::StepMode> {
        self.module.step_mode()
    }
    fn temporal_memory(&self) -> Option<&dyn super::TemporalMemory> {
        self.module.temporal_memory()
    }
    fn training_process_group(&self) -> Option<&CpuProcessGroup> {
        Some(&self.group)
    }
    fn synchronize_training_gradients(&self) -> Result<()> {
        self.sync_gradients()
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if self.group.world_size() > 1 {
            let buffers = self.module.named_buffers();
            if !buffers.is_empty() {
                synchronize(&self.group, "ddp/buffers", buffers, &self.module)?;
            }
        }
        CollectiveRun::new(Some(&self.group)).finish(self.module.forward(x))
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.module.parameters()
    }
    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        self.module.named_children()
    }
    fn apply_dtype_preference(&self, dtype: crate::DType) -> Result<()> {
        self.module.apply_dtype_preference(dtype)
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
