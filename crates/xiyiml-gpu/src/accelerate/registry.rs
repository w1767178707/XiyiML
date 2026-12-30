use super::*;
use std::{any::TypeId, collections::HashMap, fmt};
pub(super) mod flex;

/// GPU implementation for a user module. Build device expressions only:
/// compiled plans can replay commands without calling these methods again.
/// Parameters and their gradients follow Module::parameters order.
pub trait GpuOperator: fmt::Debug + Send + Sync + Any {
    fn forward(&self, input: &GpuTensor, parameters: &[GpuTensor]) -> Result<GpuTensor>;
    fn backward(
        &self,
        input: &GpuTensor,
        output: &GpuTensor,
        gradient: &GpuTensor,
        parameters: &[GpuTensor],
    ) -> Result<(GpuTensor, Vec<GpuTensor>)>;

    /// Allow a bound model to switch between training and evaluation.
    /// Opt in only when this operator has identical behavior in both modes.
    fn mode_independent(&self) -> bool {
        false
    }

    /// Opt in to checkpoint replay inside a spike trainer. Only return true
    /// for deterministic, side-effect-free kernels that operate independently
    /// on each frame and preserve the leading batch/time dimensions. Both
    /// forward and backward must be independent of the chunk length.
    fn frame_local(&self) -> bool {
        false
    }

    /// Optional forward directional derivative for graph Hessian products.
    /// Return J(input, parameters) * (input_direction, parameter_directions).
    /// Use the supplied primal output and the same randomness as forward.
    fn jvp(
        &self,
        _input: &GpuTensor,
        _output: &GpuTensor,
        _parameters: &[GpuTensor],
        _input_direction: &GpuTensor,
        _parameter_directions: &[GpuTensor],
    ) -> Result<GpuTensor> {
        Err(invalid("custom GPU operator does not implement jvp"))
    }

    /// Optional directional derivative of backward with `gradient` held fixed.
    /// Include input/parameter cross terms. The graph adds the contribution
    /// of the varying upstream gradient separately by calling backward.
    /// Return one input product and one product per parameter, in order.
    fn hessian_vector_product(
        &self,
        _input: &GpuTensor,
        _output: &GpuTensor,
        _gradient: &GpuTensor,
        _parameters: &[GpuTensor],
        _input_direction: &GpuTensor,
        _parameter_directions: &[GpuTensor],
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        Err(invalid(
            "custom GPU operator does not implement hessian_vector_product",
        ))
    }
}

// The returned graph can borrow the module, never the registry.
type Decomposition =
    Arc<dyn for<'a> Fn(&'a dyn Any, usize) -> Result<nn::ForwardGraph<'a>> + Send + Sync>;

type Factory = Arc<dyn Fn(&dyn Any) -> Result<Arc<dyn GpuOperator>> + Send + Sync>;

/// A local registry for custom leaf layers. Existing built-ins take priority.
/// A compiled model owns its implementation and does not borrow the registry.
#[derive(Default, Clone)]
pub struct GpuRegistry {
    factories: HashMap<TypeId, Factory>,
    graphs: HashMap<TypeId, Decomposition>,
}

impl fmt::Debug for GpuRegistry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuRegistry")
            .field("operators", &self.factories.len())
            .field("graphs", &self.graphs.len())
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
        if self.factories.contains_key(&id) || self.graphs.contains_key(&id) {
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

    /// Define a custom leaf using a graph of supported operations. The device
    /// planner inlines this expression once at bind time. It uses the same
    /// automatic VJP, JVP and Hessian rules as a handwritten ForwardGraph.
    ///
    /// The closure receives the borrowed module, graph builder, input and
    /// parameter handles in Module::parameters order. It may also apply child
    /// modules borrowed from the same model. Use a parameter either by handle
    /// or through its owning child layer. Derivative coverage follows the
    /// operations used in the expression. Raw GPU callbacks still need rules.
    ///
    /// ```
    /// use xiyiml::{Result, Tensor, nn::Module};
    /// use xiyiml_gpu::GpuRegistry;
    ///
    /// #[derive(Debug)]
    /// struct Gain(Tensor);
    /// impl Module for Gain {
    ///     fn parameters(&self) -> Vec<Tensor> { vec![self.0.clone()] }
    ///     fn forward(&self, x: &Tensor) -> Result<Tensor> { x.mul(&self.0) }
    /// }
    /// let mut registry = GpuRegistry::default();
    /// registry.register_graph::<Gain>(|_, g, x, p| g.mul(x, p[0]))?;
    /// # Ok::<_, xiyiml::Error>(())
    /// ```
    pub fn register_graph<M: Module + 'static>(
        &mut self,
        define: impl for<'a> Fn(
            &'a M,
            &mut nn::ForwardGraph<'a>,
            nn::GraphValue,
            &[nn::GraphValue],
        ) -> Result<nn::GraphValue>
        + Send
        + Sync
        + 'static,
    ) -> Result<()> {
        let id = TypeId::of::<M>();
        if self.factories.contains_key(&id) || self.graphs.contains_key(&id) {
            return Err(invalid("GPU operator already registered"));
        }
        self.graphs.insert(
            id,
            Arc::new(move |any, n| {
                let layer = any
                    .downcast_ref::<M>()
                    .ok_or_else(|| invalid("GPU graph type mismatch"))?;
                nn::ForwardGraph::build_multi(n + 1, |g, inputs| {
                    Ok(vec![define(layer, g, inputs[0], &inputs[1..])?])
                })
            }),
        );
        Ok(())
    }

    pub(crate) fn graph<'a>(
        &self,
        leaf: &Leaf<'a>,
    ) -> Result<Option<(nn::ForwardGraph<'a>, Vec<Tensor>)>> {
        let Some(define) = self.graphs.get(&leaf.any.type_id()) else {
            return Ok(None);
        };
        let parameters = leaf.module.parameters();
        Ok(Some((define(leaf.any, parameters.len())?, parameters)))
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
    pub(super) fn mode_independent(&self) -> bool {
        self.op.mode_independent()
    }

    pub(super) fn recurrence(&self) -> Option<&flex::Recurrence> {
        (self.op.as_ref() as &dyn Any).downcast_ref()
    }

    pub(super) fn frame_local(&self) -> bool {
        self.op.frame_local()
    }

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
        self.checked_gradients(x, self.op.backward(x, y, dy, &self.params)?)
    }

    pub(super) fn jvp(
        &self,
        x: &GpuTensor,
        y: &GpuTensor,
        dx: &GpuTensor,
        dw: &[GpuTensor],
    ) -> Result<GpuTensor> {
        let mut dy = self.op.jvp(x, y, &self.params, dx, dw)?;
        x.gpu.check(&dy)?;
        if dy.shape() != y.shape() || dy.tokens.is_some() {
            return Err(invalid("custom operator returned an incompatible JVP"));
        }
        self.snapshot_alias(&mut dy)?;
        Ok(dy)
    }

    pub(super) fn hvp(
        &self,
        x: &GpuTensor,
        y: &GpuTensor,
        g: &GpuTensor,
        dx: &GpuTensor,
        dw: &[GpuTensor],
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        self.checked_gradients(
            x,
            self.op
                .hessian_vector_product(x, y, g, &self.params, dx, dw)?,
        )
    }

    fn checked_gradients(
        &self,
        x: &GpuTensor,
        (mut dx, mut grads): (GpuTensor, Vec<GpuTensor>),
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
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
