//! Compose arbitrary graph ports before lowering or unrolling a model.
use super::{Error, ForwardGraph, GraphOp, GraphValue, Module, Result};
use std::collections::HashSet;

impl GraphOp<'_> {
    // Most operands are stored beside the node. The remaining operand, if
    // present, is an embedded slot and must follow the caller's numbering.
    pub(super) fn remapped(&self, slots: &[GraphValue]) -> Self {
        let mut op = self.clone();
        match &mut op {
            Self::Attention { value, .. }
            | Self::MaskedAttention { value, .. }
            | Self::ConfiguredAttention { value, .. }
            | Self::WherePositive { otherwise: value }
            | Self::Mamba3Angles { prior: Some(value) }
            | Self::Mamba3Coefficients { trap: value } => *value = slots[*value].index,
            Self::Mamba3Angles { prior: None }
            | Self::Layer(..)
            | Self::Function(_)
            | Self::Detach => {}
        }
        op
    }
}

impl<'a> ForwardGraph<'a> {
    /// Inline a graph and return all its result handles in declaration order.
    /// The callee can be a temporary graph. Its borrowed layers, including
    /// their weights and RNG streams, are shared with the caller.
    ///
    /// Repeated outputs and direct input aliases are preserved. Explicit
    /// layer names are kept unless already used, in which case a unique
    /// suffix is appended. Compose step graphs before calling `unrolled`.
    ///
    /// ```
    /// use xiyiml::nn::ForwardGraph;
    /// let cell = ForwardGraph::build_multi(2, |g, x| {
    ///     let sum = g.add(x[0], x[1])?;
    ///     Ok(vec![g.tanh(sum)?, sum])
    /// })?;
    /// let model = ForwardGraph::build_multi(2, |g, x| {
    ///     let first = g.call_graph(&cell, x)?;
    ///     g.call_graph(&cell, &[first[0], x[1]])
    /// })?;
    /// assert_eq!(model.output_indices().len(), 2);
    /// # Ok::<_, xiyiml::Error>(())
    /// ```
    pub fn call_graph(
        &mut self,
        child: &ForwardGraph<'a>,
        inputs: &[GraphValue],
    ) -> Result<Vec<GraphValue>> {
        if self.sequence.is_some() || child.sequence.is_some() {
            return Err(Error::InvalidArgument(
                "compose step graphs before unrolling to preserve sequence and state checks".into(),
            ));
        }
        if inputs.len() != child.inputs {
            return Err(Error::InvalidArgument(format!(
                "subgraph expects {} inputs, got {}",
                child.inputs,
                inputs.len()
            )));
        }
        if inputs
            .iter()
            .any(|x| x.graph != self.id || x.index >= self.inputs + self.ops.len())
        {
            return Err(Error::InvalidArgument(
                "subgraph arguments must belong to the calling graph".into(),
            ));
        }
        let mut slots = Vec::with_capacity(inputs.len() + child.ops.len());
        slots.extend_from_slice(inputs);
        let mut names = HashSet::new();
        if !child.names.is_empty() {
            names.extend(self.names.values().cloned());
        }
        for (index, (a, b, op)) in child.ops.iter().enumerate() {
            let out = self.push(slots[*a], b.map(|i| slots[i]), op.remapped(&slots))?;
            slots.push(out);
            if let Some(key) = child.layer_name(index + 1) {
                let mut name = key.to_owned();
                let mut ordinal = 2;
                while !names.insert(name.clone()) {
                    name = format!("{key}_{ordinal}");
                    ordinal += 1;
                }
                self.names.insert(self.ops.len(), name);
            }
        }
        self.outputs = child.outputs.iter().map(|&i| slots[i].index).collect();
        Ok(child.outputs.iter().map(|&i| slots[i]).collect())
    }

    /// Inline an object-safe module's declared graph, including multiple
    /// inputs or outputs. For an eager-only single-input layer use `apply`.
    pub fn call_module(
        &mut self,
        model: &'a dyn Module,
        inputs: &[GraphValue],
    ) -> Result<Vec<GraphValue>> {
        let graph = model.forward_graph()?.ok_or_else(|| {
            Error::InvalidArgument(format!(
                "{} must provide a forward graph",
                model.module_type_name()
            ))
        })?;
        let ids = |module: &dyn Module| {
            module
                .parameters()
                .iter()
                .map(|t| t.id())
                .collect::<HashSet<_>>()
        };
        if ids(model) != ids(&graph) {
            return Err(Error::InvalidArgument(
                "subgraph parameters must match the declaring module".into(),
            ));
        }
        self.call_graph(&graph, inputs)
    }
}
