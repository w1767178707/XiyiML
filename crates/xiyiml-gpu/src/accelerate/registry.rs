use super::*;
use std::{any::TypeId, collections::HashMap, fmt};

/// GPU implementation for a user module. Build device expressions only:
/// compiled plans can replay commands without calling these methods again.
/// Parameters and their gradients follow Module::parameters order.
pub trait GpuOperator: fmt::Debug + Send + Sync + 'static {
    fn forward(&self, input: &GpuTensor, parameters: &[GpuTensor]) -> Result<GpuTensor>;
    fn backward(
        &self,
        input: &GpuTensor,
        output: &GpuTensor,
        gradient: &GpuTensor,
        parameters: &[GpuTensor],
    ) -> Result<(GpuTensor, Vec<GpuTensor>)>;
}

type Factory = Arc<dyn Fn(&dyn Any) -> Result<Arc<dyn GpuOperator>> + Send + Sync>;

/// A local registry for custom leaf layers. Existing built-ins take priority.
/// A compiled model owns its implementation and does not borrow the registry.
#[derive(Default, Clone)]
pub struct GpuRegistry {
    factories: HashMap<TypeId, Factory>,
}

impl fmt::Debug for GpuRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuRegistry")
            .field("operators", &self.factories.len())
            .finish()
    }
}

impl GpuRegistry {
    /// Register once per Rust module type. The factory snapshots configuration,
    /// while trainable values come from the model's device parameter slots.
    pub fn register<M: Module + 'static, O: GpuOperator>(
        &mut self,
        make: impl Fn(&M) -> Result<O> + Send + Sync + 'static,
    ) -> Result<()> {
        let id = TypeId::of::<M>();
        if self.factories.contains_key(&id) {
            return Err(invalid("GPU operator already registered"));
        }
        self.factories.insert(
            id,
            Arc::new(move |any| {
                let layer = any
                    .downcast_ref::<M>()
                    .ok_or_else(|| invalid("GPU operator type mismatch"))?;
                Ok(Arc::new(make(layer)?))
            }),
        );
        Ok(())
    }

    pub(super) fn lower(&self, gpu: &Gpu, leaf: &Leaf<'_>) -> Result<Option<Registered>> {
        let Some(factory) = self.factories.get(&leaf.any.type_id()) else {
            return Ok(None);
        };
        let op = factory(leaf.any)?;
        let params = leaf
            .module
            .parameters()
            .iter()
            .map(|p| gpu.upload(p))
            .collect::<Result<_>>()?;
        Ok(Some(Registered { op, params }))
    }
}

#[derive(Debug, Clone)]
pub(super) struct Registered {
    op: Arc<dyn GpuOperator>,
    pub(super) params: Vec<GpuTensor>,
}

impl Registered {
    // A callback may return a view of a weight. Keep predictions, input
    // derivatives and upstream seeds stable across later in-place updates.
    fn snapshot_alias(&self, value: &mut GpuTensor) -> Result<()> {
        if self.params.iter().any(|p| p.buffer == value.buffer) {
            let snapshot = value.gpu.allocate(value.shape())?;
            value.gpu.record(|enc| {
                snapshot.copy_from(enc, &value.buffer);
                Ok(())
            })?;
            *value = snapshot;
        }
        Ok(())
    }

    pub(super) fn forward(&self, x: &GpuTensor) -> Result<GpuTensor> {
        let mut y = self.op.forward(x, &self.params)?;
        x.gpu.check(&y)?;
        if y.tokens.is_some() {
            return Err(invalid("custom operator must return floating-point data"));
        }
        self.snapshot_alias(&mut y)?;
        Ok(y)
    }

    pub(super) fn backward(
        &self,
        x: &GpuTensor,
        y: &GpuTensor,
        dy: &GpuTensor,
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        let (mut dx, mut grads) = self.op.backward(x, y, dy, &self.params)?;
        if grads.len() != self.params.len() {
            return Err(invalid("custom operator gradient count mismatch"));
        }
        for (grad, param) in std::iter::once((&dx, x)).chain(grads.iter().zip(&self.params)) {
            x.gpu.check(grad)?;
            if grad.shape() != param.shape() || grad.tokens.is_some() {
                return Err(invalid("custom operator returned an incompatible gradient"));
            }
        }
        for grad in std::iter::once(&mut dx).chain(&mut grads) {
            self.snapshot_alias(grad)?;
        }
        Ok((dx, grads))
    }
}
