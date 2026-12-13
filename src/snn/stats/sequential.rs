mod cells;
use super::super::{
    layer::{FrameMap, StepModeContainer},
    monitor::{Monitor, Sample},
};
use super::{LayerStats, Profile, Signal, invalid};
use crate::{
    Result, Tensor,
    nn::{self, Module, StepMode},
};
use std::{
    any::{Any, TypeId},
    collections::{BTreeMap, HashMap, HashSet},
    time::Instant,
};

type Count<'a> = dyn Fn(&dyn Any, &Tensor, &Tensor, Signal) -> Result<LayerStats> + 'a;
type Attribute<'a> = (
    String,
    When,
    Box<dyn Fn(&dyn Any) -> Result<Option<Tensor>> + 'a>,
);

/// Read a layer attribute immediately before or after its forward call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum When {
    Before,
    After,
}

/// Per-pass instrumentation. Ordinary model forwards are unaffected.
#[derive(Default)]
pub struct Inspector<'a> {
    monitor: Option<&'a Monitor>,
    watched_type: Option<TypeId>,
    paths: HashSet<String>,
    counters: HashMap<TypeId, Box<Count<'a>>>,
    attributes: HashMap<TypeId, Vec<Attribute<'a>>>,
    strict: bool,
}
impl std::fmt::Debug for Inspector<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Inspector")
            .field("paths", &self.paths)
            .field("counters", &self.counters.len())
            .field("attribute_types", &self.attributes.len())
            .field("strict", &self.strict)
            .finish_non_exhaustive()
    }
}

struct Leaf<'a> {
    name: String,
    layer: &'a dyn Module,
    concrete: &'a dyn Any,
}
fn flatten<'a>(model: &'a nn::Sequential, prefix: &str, layers: &mut Vec<Leaf<'a>>) {
    for (i, (key, layer)) in model.iter_named().enumerate() {
        let name = format!("{prefix}{key}");
        if let Some(sub) = model.get_as::<nn::Sequential>(i) {
            flatten(sub, &format!("{name}."), layers);
        } else {
            layers.push(Leaf {
                name,
                layer,
                concrete: model.get_any(i).expect("registered layer"),
            });
        }
    }
}

type Synapse<'a> = Box<dyn Fn(&Tensor, Signal) -> Result<LayerStats> + 'a>;

fn synapse<M: Module + 'static>(
    layer: &dyn Any,
    count: fn(&Tensor, &M, Signal) -> Result<LayerStats>,
) -> Option<Synapse<'_>> {
    let (inner, last) = if let Some(m) = layer.downcast_ref::<M>() {
        (m, false)
    } else if let Some(m) = layer.downcast_ref::<FrameMap<M, true>>() {
        (&m.module, false)
    } else if let Some(m) = layer.downcast_ref::<FrameMap<M, false>>() {
        (&m.module, false)
    } else if let Some(m) = layer.downcast_ref::<FrameMap<M, true, true>>() {
        (&m.module, true)
    } else if let Some(m) = layer.downcast_ref::<FrameMap<M, false, true>>() {
        (&m.module, true)
    } else {
        let m = layer.downcast_ref::<StepModeContainer<M>>()?;
        (&m.module, m.step_mode == StepMode::TimeLast)
    };
    Some(Box::new(move |x, signal| {
        if last {
            count(&x.movedim(&[-1], &[0])?, inner, signal)
        } else {
            count(x, inner, signal)
        }
    }))
}

fn standard(layer: &dyn Any) -> Option<Synapse<'_>> {
    synapse(layer, LayerStats::linear)
        .or_else(|| synapse(layer, LayerStats::conv2d))
        .or_else(|| synapse(layer, LayerStats::conv::<1>))
        .or_else(|| synapse(layer, LayerStats::conv::<2>))
        .or_else(|| synapse(layer, LayerStats::conv::<3>))
        .or_else(|| synapse(layer, LayerStats::conv_nd))
        .or_else(|| synapse::<nn::ConvTranspose1d>(layer, |x, m, s| LayerStats::conv_nd(x, m, s)))
        .or_else(|| synapse::<nn::ConvTranspose2d>(layer, |x, m, s| LayerStats::conv_nd(x, m, s)))
        .or_else(|| synapse::<nn::ConvTranspose3d>(layer, |x, m, s| LayerStats::conv_nd(x, m, s)))
}

enum Rule<'a> {
    Synapse(Synapse<'a>),
    Cell(cells::Run<'a>),
    Custom(&'a Count<'a>, Option<cells::Run<'a>>),
    Skip,
}
impl<'a> Inspector<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Empty paths watch all leaves. Paths are checked before executing any layer.
    pub fn watch(&mut self, monitor: &'a Monitor, paths: &[&str]) -> Result<&mut Self> {
        let keys: HashSet<_> = paths.iter().map(|s| s.to_string()).collect();
        if keys.len() != paths.len() || keys.contains("") {
            return Err(invalid("empty or duplicate monitor path"));
        }
        self.monitor = Some(monitor);
        self.watched_type = None;
        self.paths = keys;
        Ok(self)
    }

    /// Select all leaves with an exact concrete type, replacing any path filter.
    pub fn watch_type<M: Module + 'static>(&mut self, monitor: &'a Monitor) -> &mut Self {
        self.monitor = Some(monitor);
        self.watched_type = Some(TypeId::of::<M>());
        self.paths.clear();
        self
    }

    /// Override or supply a counter for every leaf of type M. Receives the
    /// actual input and output. Include all desired byte counts in the result.
    pub fn counter<M: Module + 'static>(
        &mut self,
        count: impl Fn(&M, &Tensor, &Tensor, Signal) -> Result<LayerStats> + 'a,
    ) -> &mut Self {
        self.counters.insert(
            TypeId::of::<M>(),
            Box::new(move |layer, x, y, s| {
                count(layer.downcast_ref().expect("registered type"), x, y, s)
            }),
        );
        self
    }

    /// Fail preflight if any leaf has no registered or built-in counter.
    pub fn strict(&mut self, enabled: bool) -> &mut Self {
        self.strict = enabled;
        self
    }

    /// Save optional detached snapshots on watched records, keyed by name.
    pub fn attribute<M: Module + 'static>(
        &mut self,
        name: impl Into<String>,
        when: When,
        read: impl Fn(&M) -> Result<Option<Tensor>> + 'a,
    ) -> Result<&mut Self> {
        let name = name.into();
        let attrs = self.attributes.entry(TypeId::of::<M>()).or_default();
        if name.is_empty() || attrs.iter().any(|(n, _, _)| n == &name) {
            return Err(invalid("empty or duplicate monitored attribute"));
        }
        attrs.push((
            name,
            when,
            Box::new(move |layer| read(layer.downcast_ref().expect("registered type"))),
        ));
        Ok(self)
    }

    /// Evaluate each nested Sequential leaf once. Observation history and
    /// counters commit together on success. Model state updates are live.
    pub fn forward_sequential(
        &self,
        model: &nn::Sequential,
        input: &Tensor,
        spike_inputs: &[&str],
        profile: &mut Profile,
    ) -> Result<Tensor> {
        self.run(model, input, spike_inputs, Some(profile))
    }

    fn run(
        &self,
        model: &nn::Sequential,
        input: &Tensor,
        spike_inputs: &[&str],
        profile: Option<&mut Profile>,
    ) -> Result<Tensor> {
        let mut leaves = Vec::new();
        flatten(model, "", &mut leaves);
        let mut selected: HashSet<_> = spike_inputs.iter().copied().collect();
        if selected.len() != spike_inputs.len() {
            return Err(invalid("duplicate spiking synapse path"));
        }
        let mut pending = Profile::default();
        let mut batch = self.monitor.filter(|m| m.is_enabled()).map(Monitor::batch);
        let mut plan = Vec::with_capacity(leaves.len());
        let mut matched = 0;
        for leaf in leaves {
            let layer = leaf.concrete;
            let watched = self.watched_type.is_none_or(|id| id == layer.type_id())
                && (self.paths.is_empty() || self.paths.contains(&leaf.name));
            if watched {
                matched += 1
            }
            let rule = if profile.is_some()
                && let Some(count) = self.counters.get(&layer.type_id())
            {
                Rule::Custom(
                    count.as_ref(),
                    if watched && batch.is_some() {
                        cells::find(layer)
                    } else {
                        None
                    },
                )
            } else if profile.is_some()
                && let Some(count) = standard(layer)
            {
                Rule::Synapse(count)
            } else if (profile.is_some() || (watched && batch.is_some()))
                && let Some(run) = cells::find(layer)
            {
                Rule::Cell(run)
            } else if self.strict && profile.is_some() {
                return Err(invalid(&format!("missing counter for {}", leaf.name)));
            } else {
                Rule::Skip
            };
            let signal = if matches!(rule, Rule::Synapse(_) | Rule::Custom(..))
                && selected.remove(leaf.name.as_str())
            {
                Signal::Spikes
            } else {
                Signal::Analog
            };
            plan.push((leaf, rule, signal, watched));
        }
        if !selected.is_empty()
            || matched < self.paths.len()
            || (matched == 0 && self.watched_type.is_some())
        {
            return Err(invalid("unknown monitor selection or spiking synapse path"));
        }
        let mut x = input.clone();
        for (leaf, rule, signal, watched) in plan {
            let attributes = self
                .attributes
                .get(&leaf.concrete.type_id())
                .filter(|_| watched && batch.is_some());
            let mut run = |x: &Tensor| -> Result<Sample> {
                let mut values = BTreeMap::new();
                let mut snapshot = |when| -> Result<()> {
                    if let Some(attrs) = attributes {
                        for (name, event, read) in attrs {
                            if *event == when
                                && let Some(t) = read(leaf.concrete)?
                            {
                                values.insert(name.clone(), t.detach().copy());
                            }
                        }
                    }
                    Ok(())
                };
                let mut stats = if let Rule::Synapse(count) = &rule {
                    Some(count(x, signal)?)
                } else {
                    None
                };
                snapshot(When::Before)?;
                let start = Instant::now();
                let (output, cell) = match &rule {
                    Rule::Cell(run) | Rule::Custom(_, Some(run)) => {
                        let (y, state) = run(x)?;
                        (y, Some(state))
                    }
                    _ => (leaf.layer.forward(x)?, None),
                };
                let elapsed = start.elapsed();
                snapshot(When::After)?;
                if let Some(s) = &mut stats {
                    s.output_bytes = super::bytes(&output);
                }
                if let Rule::Custom(count, _) = &rule {
                    stats = Some(count(leaf.concrete, x, &output, signal)?);
                }
                let (spikes, voltage) = if let Some(cell) = cell {
                    if profile.is_some() && stats.is_none() {
                        let mut counts = cell.count(x)?;
                        counts.parameter_bytes =
                            leaf.layer.parameters().iter().map(super::bytes).sum();
                        stats = Some(counts);
                    }
                    (Some(cell.spikes), Some(cell.voltage))
                } else {
                    (None, None)
                };
                if let Some(stats) = stats {
                    pending.push(&leaf.name, stats, Some(elapsed))?;
                }
                Ok(Sample {
                    output,
                    spikes,
                    voltage,
                    attributes: values,
                })
            };
            x = if watched && let Some(log) = batch.as_mut() {
                log.capture(leaf.name.clone(), &x, run)?
            } else {
                run(&x)?.output
            };
        }
        if let Some(profile) = profile {
            profile.total = profile.total.checked_add(pending.total)?;
            profile.layers.extend(pending.layers);
        }
        if let Some(log) = batch {
            log.commit()
        }
        Ok(x)
    }
}

impl Profile {
    /// Count known synapses and spiking cells. Unlisted synapse inputs are
    /// analog. Use Inspector for strict coverage, custom counters or monitoring.
    pub fn forward_sequential(
        &mut self,
        model: &nn::Sequential,
        input: &Tensor,
        spike_inputs: &[&str],
    ) -> Result<Tensor> {
        Inspector::new().forward_sequential(model, input, spike_inputs, self)
    }
}

impl Monitor {
    /// Observe all leaves of one concrete type. No permanent hooks are installed.
    pub fn forward_type<M: Module + 'static>(
        &self,
        model: &nn::Sequential,
        input: &Tensor,
    ) -> Result<Tensor> {
        if !self.is_enabled() {
            return model.forward(input);
        }
        Inspector::new()
            .watch_type::<M>(self)
            .run(model, input, &[], None)
    }
    /// Observe selected dotted leaves, or all leaves for an empty selection.
    /// Known spiking cells report their final voltage and compute statistics
    /// from the unpooled spike train in its actual time layout.
    pub fn forward_sequential(
        &self,
        model: &nn::Sequential,
        input: &Tensor,
        paths: &[&str],
    ) -> Result<Tensor> {
        if !self.is_enabled() {
            return model.forward(input);
        }
        Inspector::new()
            .watch(self, paths)?
            .run(model, input, &[], None)
    }
}
