//! Long-lived observation plans. Never infer execution order from named_children:
//! an eager module can branch, reuse a layer, or run it conditionally.
use super::*;
use nn::{ForwardGraph, GraphOp, Sequential};
use std::collections::HashSet;

fn invalid(msg: impl Into<String>) -> Error {
    Error::InvalidArgument(msg.into())
}

fn selection(paths: &[&str]) -> Result<HashSet<String>> {
    let wanted: HashSet<_> = paths.iter().map(|s| s.to_string()).collect();
    if wanted.len() != paths.len() || wanted.contains("") {
        return Err(invalid("empty or duplicate monitor path"));
    }
    Ok(wanted)
}

fn missing(paths: &HashSet<String>) -> Result<()> {
    if let Some(name) = paths.iter().min() {
        return Err(invalid(format!("unknown monitor path {name:?}")));
    }
    Ok(())
}

#[derive(Debug)]
enum Plan<'a> {
    Layer {
        layer: &'a dyn Module,
        name: String,
        watch: bool,
    },
    Sequence(Vec<Plan<'a>>),
    Graph(ForwardGraph<'a>, BTreeMap<usize, Plan<'a>>),
}

#[derive(Default)]
struct Build {
    active: HashSet<(&'static str, usize)>,
    requested: HashSet<String>,
    names: Vec<String>,
    all: bool,
}

impl Build {
    fn layer<'a>(
        &mut self,
        layer: &'a dyn Module,
        concrete: &'a dyn std::any::Any,
        prefix: &str,
    ) -> Result<Plan<'a>> {
        let id = (layer.module_type_name(), std::ptr::from_ref(layer).addr());
        if !self.active.insert(id) {
            return Err(invalid("recursive monitor graph"));
        }
        let plan = if let Some(seq) = concrete.downcast_ref::<Sequential>() {
            let mut children = Vec::new();
            for (index, (name, child)) in seq.iter_named().enumerate() {
                children.push(
                    self.layer(
                        child,
                        seq.get_any(index)
                            .ok_or_else(|| invalid("missing sequential layer"))?,
                        &format!("{prefix}{name}."),
                    )?,
                );
            }
            Plan::Sequence(children)
        } else if let Some(graph) = layer.forward_graph()? {
            self.graph(graph, prefix)?
        } else {
            let name = if prefix.is_empty() {
                "<root>"
            } else {
                prefix.trim_end_matches('.')
            }
            .to_owned();
            let watch = self.all || self.requested.remove(&name);
            if watch {
                self.names.push(name.clone());
            }
            Plan::Layer { layer, name, watch }
        };
        self.active.remove(&id);
        Ok(plan)
    }
    fn graph<'a>(&mut self, graph: ForwardGraph<'a>, prefix: &str) -> Result<Plan<'a>> {
        let mut layers = BTreeMap::new();
        for (index, (_, _, op)) in graph.operations().iter().enumerate() {
            if let GraphOp::Layer(layer, any) = op {
                let key = index + 1;
                let name = graph
                    .layer_name(key)
                    .map(str::to_owned)
                    .unwrap_or_else(|| key.to_string());
                layers.insert(key, self.layer(*layer, *any, &format!("{prefix}{name}."))?);
            }
        }
        Ok(Plan::Graph(graph, layers))
    }
}

impl Plan<'_> {
    fn one(&self, x: &Tensor, batch: &mut Batch<'_>) -> Result<Tensor> {
        match self {
            Self::Layer { layer, name, watch } => {
                if !watch {
                    return layer.forward(x);
                }
                batch.capture(name.clone(), x, |v| {
                    Ok(Sample {
                        output: layer.forward(v)?,
                        voltage: None,
                        spikes: None,
                        attributes: BTreeMap::new(),
                    })
                })
            }
            Self::Sequence(children) => children
                .iter()
                .try_fold(x.clone(), |v, node| node.one(&v, batch)),
            Self::Graph(graph, _) => {
                if graph.input_count() != 1 || graph.output_indices().len() != 1 {
                    return Err(invalid("use forward_multi for a multi-port graph"));
                }
                Ok(self.multi(&[x], batch)?.remove(0))
            }
        }
    }
    fn multi(&self, inputs: &[&Tensor], batch: &mut Batch<'_>) -> Result<Vec<Tensor>> {
        if let Self::Graph(graph, layers) = self {
            return graph.forward_with_layer_hook(inputs, |index, _, x| {
                layers
                    .get(&index)
                    .ok_or_else(|| invalid("missing monitored graph layer"))?
                    .one(x, batch)
            });
        }
        let [x] = inputs else {
            return Err(invalid("expected one monitored input"));
        };
        Ok(vec![self.one(x, batch)?])
    }
}

/// Borrowed execution plan. Every call appends to the same bounded monitor.
/// Failed forwards discard that call's observations, not layer side effects.
#[derive(Debug)]
pub struct AttachedMonitor<'a> {
    monitor: Monitor,
    plan: Plan<'a>,
    paths: Vec<String>,
}
impl AttachedMonitor<'_> {
    pub fn paths(&self) -> &[String] {
        &self.paths
    }
    pub fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let mut batch = self.monitor.batch();
        let result = self.plan.one(input, &mut batch)?;
        batch.commit();
        Ok(result)
    }
    pub fn forward_multi(&self, inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
        let mut batch = self.monitor.batch();
        let values = self.plan.multi(inputs, &mut batch)?;
        batch.commit();
        Ok(values)
    }
}

/// A live set of post-accumulation hooks. Dropping it detaches all hooks.
/// Each callback has only weak links to the parameter list and monitor.
#[must_use = "keep this handle alive for as long as parameter monitoring is needed"]
pub struct ParameterHooks {
    leaves: Rc<Vec<(String, Tensor)>>,
    remove: Vec<Box<dyn Fn()>>,
}
impl std::fmt::Debug for ParameterHooks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParameterHooks")
            .field("parameters", &self.leaves.len())
            .finish()
    }
}
impl Drop for ParameterHooks {
    fn drop(&mut self) {
        for remove in &self.remove {
            remove();
        }
    }
}

impl Monitor {
    fn bind<'a>(
        &self,
        paths: &[&str],
        make: impl FnOnce(&mut Build) -> Result<Plan<'a>>,
    ) -> Result<AttachedMonitor<'a>> {
        let mut build = Build {
            all: paths.is_empty(),
            requested: selection(paths)?,
            ..Default::default()
        };
        let plan = make(&mut build)?;
        missing(&build.requested)?;
        Ok(AttachedMonitor {
            monitor: self.clone(),
            plan,
            paths: build.names,
        })
    }
    /// Watch selected leaf paths of nested Sequential and forward_graph models.
    /// Empty selection records every layer. A custom eager-only module is a
    /// single opaque leaf. Use wrap on its fields to expose inner activations.
    pub fn attach<'a, M: Module + 'static>(
        &self,
        model: &'a M,
        paths: &[&str],
    ) -> Result<AttachedMonitor<'a>> {
        self.bind(paths, |build| build.layer(model, model, ""))
    }
    /// As in attach, for a graph that borrows non-static model layers.
    pub fn attach_graph<'a>(
        &self,
        graph: &'a ForwardGraph<'_>,
        paths: &[&str],
    ) -> Result<AttachedMonitor<'a>> {
        self.bind(paths, |build| {
            build.graph(
                graph
                    .forward_graph()?
                    .ok_or_else(|| invalid("missing graph"))?,
                "",
            )
        })
    }
    /// Observe the accumulated gradients of named parameters, including in
    /// ordinary eager user code. Each shared leaf is recorded once. The
    /// parameter value goes to output, its accumulated gradient to grad_output.
    pub fn watch_parameters(&self, model: &dyn Module, paths: &[&str]) -> Result<ParameterHooks> {
        if !self.0.config.grad_outputs {
            return Err(invalid("watch_parameters requires grad_outputs capture"));
        }
        model.validate_initialized()?;
        let mut wanted = selection(paths)?;
        let mut seen = HashSet::new();
        let mut leaves = Vec::new();
        for (name, t) in model.named_parameters() {
            if t.requires_grad()
                && (paths.is_empty() || wanted.remove(&name))
                && seen.insert(t.id())
            {
                leaves.push((name, t));
            }
        }
        missing(&wanted)?;
        let mut hooks = ParameterHooks {
            leaves: Rc::new(leaves),
            remove: Vec::new(),
        };
        for (index, (_, t)) in hooks.leaves.iter().enumerate() {
            let tensors = Rc::downgrade(&hooks.leaves);
            let log = Rc::downgrade(&self.0);
            let handle = t.register_post_accumulate_grad_hook(move || {
                let (Some(log), Some(tensors)) = (log.upgrade(), tensors.upgrade()) else {
                    return;
                };
                let monitor = Monitor(log);
                if !monitor.is_enabled() {
                    return;
                }
                let (name, t) = &tensors[index];
                if let Some(g) = t.grad() {
                    let record = Record {
                        name: name.clone(),
                        output: monitor.0.config.outputs.then(|| t.detach().copy()),
                        grad_output: Tensor::new_with_dtype(g, t.shape(), t.dtype()).ok(),
                        ..Record::default()
                    };
                    monitor.push(Rc::new(Entry {
                        record: RefCell::new(record),
                        ..Entry::default()
                    }));
                }
            })?;
            hooks.remove.push(Box::new(move || handle.remove()));
        }
        Ok(hooks)
    }
}
