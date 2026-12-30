//! Dense bags of embeddings with exact index handling and differentiable VJPs.
use super::functional_layers::{
    embedding_indices, embedding_padding, renorm_embedding, validate_embedding_norm,
};
use super::{Module, checked_elements};
use crate::{DType, Error, Result, Tensor, random::Rng};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EmbeddingBagMode {
    Sum,
    #[default]
    Mean,
    Max,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct EmbeddingBagOptions {
    pub mode: EmbeddingBagMode,
    pub padding_idx: Option<isize>,
    pub include_last_offset: bool,
    pub scale_grad_by_freq: bool,
}

/// Reduce embeddings from an explicit table. A padding row is excluded without modifying the table.
pub fn embedding_bag(
    input: &Tensor,
    weight: &Tensor,
    offsets: Option<&Tensor>,
    per_sample_weights: Option<&Tensor>,
    options: EmbeddingBagOptions,
) -> Result<Tensor> {
    embedding_bag_impl(input, weight, offsets, per_sample_weights, options, None)
}

/// Reduce a bag after clipping each distinct selected row in place.
/// Invalid IDs, offsets and sample weights are rejected before the update.
pub fn embedding_bag_with_max_norm(
    input: &Tensor,
    weight: &Tensor,
    offsets: Option<&Tensor>,
    per_sample_weights: Option<&Tensor>,
    options: EmbeddingBagOptions,
    max_norm: f64,
    norm_type: f64,
) -> Result<Tensor> {
    embedding_bag_impl(
        input,
        weight,
        offsets,
        per_sample_weights,
        options,
        Some((max_norm, norm_type)),
    )
}

fn embedding_bag_impl(
    input: &Tensor,
    weight: &Tensor,
    offsets: Option<&Tensor>,
    per_sample_weights: Option<&Tensor>,
    options: EmbeddingBagOptions,
    max_norm: Option<(f64, f64)>,
) -> Result<Tensor> {
    let shape = weight.shape();
    let &[rows, width] = shape.as_slice() else {
        return Err(Error::InvalidShape(
            "embedding bag requires a matrix".into(),
        ));
    };
    let padding = options
        .padding_idx
        .map(|i| embedding_padding(i, rows))
        .transpose()?;
    EmbeddingBag {
        weight: weight.clone(),
        vocabulary_size: rows,
        embedding_dim: width,
        mode: options.mode,
        padding,
        pretrained: true,
        include_last_offset: options.include_last_offset,
        scale_grad_by_freq: false,
        max_norm,
    }
    .scale_grad_by_freq(options.scale_grad_by_freq)?
    .forward_bags(input, offsets, per_sample_weights)
}

#[derive(Debug)]
pub struct EmbeddingBag {
    pub weight: Tensor,
    vocabulary_size: usize,
    embedding_dim: usize,
    mode: EmbeddingBagMode,
    padding: Option<usize>,
    pretrained: bool,
    include_last_offset: bool,
    scale_grad_by_freq: bool,
    max_norm: Option<(f64, f64)>,
}
impl EmbeddingBag {
    /// Use an existing floating leaf as the table, preserving its Tensor identity.
    /// Freezing changes this shared leaf's requires_grad flag.
    pub fn from_pretrained(weight: Tensor, mode: EmbeddingBagMode, freeze: bool) -> Result<Self> {
        let shape = weight.shape();
        if shape.len() != 2 || !weight.dtype().is_floating() || !weight.is_leaf() {
            return Err(Error::InvalidArgument(
                "pretrained embedding bag needs a floating leaf matrix".into(),
            ));
        }
        weight.set_requires_grad(!freeze)?;
        Ok(Self {
            weight,
            vocabulary_size: shape[0],
            embedding_dim: shape[1],
            mode,
            padding: None,
            pretrained: true,
            include_last_offset: false,
            scale_grad_by_freq: false,
            max_norm: None,
        })
    }
    pub fn new(
        vocabulary_size: usize,
        embedding_dim: usize,
        mode: EmbeddingBagMode,
        rng: &mut Rng,
    ) -> Result<Self> {
        let count = checked_elements(&[vocabulary_size, embedding_dim])?;
        Ok(Self {
            weight: Tensor::parameter(
                (0..count).map(|_| rng.normal()).collect(),
                vec![vocabulary_size, embedding_dim],
            )?,
            vocabulary_size,
            embedding_dim,
            mode,
            padding: None,
            pretrained: false,
            include_last_offset: false,
            scale_grad_by_freq: false,
            max_norm: None,
        })
    }
    pub fn padding_idx(mut self, index: isize) -> Result<Self> {
        let index = embedding_padding(index, self.vocabulary_size)?;
        if !self.pretrained {
            self.weight
                .detach()
                .narrow(0, index, 1)?
                .assign(&vec![0.; self.embedding_dim])?;
        }
        self.padding = Some(index);
        Ok(self)
    }
    pub fn include_last_offset(mut self, enabled: bool) -> Self {
        self.include_last_offset = enabled;
        self
    }
    pub fn scale_grad_by_freq(mut self, enabled: bool) -> Result<Self> {
        if enabled && self.mode == EmbeddingBagMode::Max {
            return Err(Error::InvalidArgument(
                "max embedding bags do not support frequency-scaled gradients".into(),
            ));
        }
        self.scale_grad_by_freq = enabled;
        Ok(self)
    }
    pub fn max_norm(mut self, max_norm: f64, norm_type: f64) -> Result<Self> {
        validate_embedding_norm(max_norm, norm_type)?;
        self.max_norm = Some((max_norm, norm_type));
        Ok(self)
    }
    pub fn options(&self) -> EmbeddingBagOptions {
        EmbeddingBagOptions {
            mode: self.mode,
            padding_idx: self.padding.map(|i| i as isize),
            include_last_offset: self.include_last_offset,
            scale_grad_by_freq: self.scale_grad_by_freq,
        }
    }

    pub fn norm_limit(&self) -> Option<(f64, f64)> {
        self.max_norm
    }

    /// 1D IDs require 1D I64 offsets; 2D IDs use rows as bags and forbid offsets.
    /// With include_last_offset, the final offset must equal the number of IDs.
    /// Per-sample weights match the ID shape and are supported only for sum bags.
    pub fn forward_bags(
        &self,
        input: &Tensor,
        offsets: Option<&Tensor>,
        per_sample_weights: Option<&Tensor>,
    ) -> Result<Tensor> {
        if input.dtype() != DType::I64 || input.requires_grad() || !(1..=2).contains(&input.ndim())
        {
            return Err(Error::InvalidArgument(
                "embedding bag IDs must be a 1D or 2D I64 tensor".into(),
            ));
        }
        if self.weight.shape() != [self.vocabulary_size, self.embedding_dim]
            || !self.weight.dtype().is_floating()
        {
            return Err(Error::InvalidShape(
                "embedding bag weight shape or dtype changed".into(),
            ));
        }
        if let Some(psw) = per_sample_weights
            && (self.mode != EmbeddingBagMode::Sum
                || psw.shape() != input.shape()
                || psw.dtype() != self.weight.dtype())
        {
            return Err(Error::InvalidArgument(
                "per-sample weights need sum mode and matching ID shape / embedding dtype".into(),
            ));
        }
        let ids = embedding_indices(input, self.vocabulary_size)?;
        let boundaries = if input.ndim() == 2 {
            if offsets.is_some() {
                return Err(Error::InvalidArgument(
                    "2D embedding bag IDs cannot have offsets".into(),
                ));
            }
            let shape = input.shape();
            if shape[1] == 0 {
                return Err(Error::InvalidShape(
                    "2D embedding bags need a nonzero length".into(),
                ));
            }
            checked_elements(&[shape[0]
                .checked_add(1)
                .ok_or_else(|| Error::InvalidShape("bag count overflow".into()))?])?;
            (0..=shape[0]).map(|i| i * shape[1]).collect::<Vec<_>>()
        } else {
            let offsets = offsets.ok_or_else(|| {
                Error::InvalidArgument("1D embedding bag IDs require offsets".into())
            })?;
            if offsets.dtype() != DType::I64 || offsets.ndim() != 1 {
                return Err(Error::InvalidArgument(
                    "embedding bag offsets must be 1D I64".into(),
                ));
            }
            let mut boundaries = offsets
                .data_i64()?
                .into_iter()
                .map(|i| {
                    if i < 0 || i as u128 > ids.len() as u128 {
                        Err(Error::InvalidArgument(
                            "embedding bag offset outside IDs".into(),
                        ))
                    } else {
                        Ok(i as usize)
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            if boundaries.first().is_some_and(|&i| i != 0)
                || boundaries.windows(2).any(|w| w[0] > w[1])
            {
                return Err(Error::InvalidArgument(
                    "embedding bag offsets must start at zero and be nondecreasing".into(),
                ));
            }
            if self.include_last_offset {
                if boundaries.last() != Some(&ids.len()) {
                    return Err(Error::InvalidArgument(
                        "final embedding bag offset must equal ID count".into(),
                    ));
                }
            } else {
                if boundaries.is_empty() && !ids.is_empty() {
                    return Err(Error::InvalidArgument(
                        "nonempty IDs need at least one bag".into(),
                    ));
                }
                boundaries.push(ids.len());
            }
            boundaries
        };
        let bags = boundaries.len().saturating_sub(1);
        let dim = self.embedding_dim;
        checked_elements(&[bags, dim])?;
        // Validate all arguments before renormalizing parameter storage.
        if let Some((limit, p)) = self.max_norm {
            renorm_embedding(&self.weight, &ids, limit, p)?;
        }
        let table = self.weight.data();
        let psw = per_sample_weights.map(Tensor::data);
        let mut frequencies = std::collections::HashMap::new();
        if self.scale_grad_by_freq {
            for &id in &ids {
                *frequencies.entry(id).or_insert(0usize) += 1;
            }
        }
        let mut values = vec![0.0; bags * dim];
        let mut output_map = Vec::new();
        let mut weight_map = Vec::new();
        let mut sample_map = Vec::new();
        let mut coefficients = Vec::new();
        for bag in 0..bags {
            let positions: Vec<_> = (boundaries[bag]..boundaries[bag + 1])
                .filter(|&i| Some(ids[i]) != self.padding)
                .collect();
            if self.mode == EmbeddingBagMode::Max {
                for feature in 0..dim {
                    let selected = positions.iter().copied().reduce(|best, i| {
                        if table[ids[i] * dim + feature] > table[ids[best] * dim + feature] {
                            i
                        } else {
                            best
                        }
                    });
                    if let Some(i) = selected {
                        let at = bag * dim + feature;
                        let wi = ids[i] * dim + feature;
                        values[at] = table[wi];
                        output_map.push(at);
                        weight_map.push(wi);
                        sample_map.push(i);
                        coefficients.push(1.0);
                    }
                }
                continue;
            }
            let mean_factor = if self.mode == EmbeddingBagMode::Mean && !positions.is_empty() {
                1.0 / positions.len() as f64
            } else {
                1.0
            };
            for i in positions {
                let frequency = if self.scale_grad_by_freq {
                    frequencies[&ids[i]] as f64
                } else {
                    1.0
                };
                let sample_factor = psw.as_ref().map_or(1.0, |w| w[i]);
                for feature in 0..dim {
                    let at = bag * dim + feature;
                    let wi = ids[i] * dim + feature;
                    values[at] += table[wi] * sample_factor * mean_factor;
                    output_map.push(at);
                    weight_map.push(wi);
                    sample_map.push(i);
                    coefficients.push(mean_factor / frequency);
                }
            }
        }
        let mut parents = vec![self.weight.clone()];
        if let Some(psw) = per_sample_weights {
            parents.push(psw.clone());
        }
        // The same edge maps serve both weight and per-sample derivatives.
        // Share them across numerical and differentiable VJPs.
        let edges = std::rc::Rc::new((output_map, weight_map, sample_map, coefficients));
        let numeric = edges.clone();
        let table_len = table.len();
        let count = ids.len();
        let graph_weight = self.weight.clone();
        let graph_psw = per_sample_weights.cloned();
        let psw_shape = per_sample_weights.map(Tensor::shape);
        Tensor::operation_with_dtype(
            values,
            vec![bags, dim],
            self.weight.dtype(),
            parents,
            move |g| {
                let (outputs, weights, samples, coefficients) = &*numeric;
                let mut dw = vec![0.0; table_len];
                let mut dp = psw.as_ref().map(|_| vec![0.; count]);
                for j in 0..outputs.len() {
                    let gradient = g[outputs[j]];
                    dw[weights[j]] +=
                        gradient * coefficients[j] * psw.as_ref().map_or(1.0, |w| w[samples[j]]);
                    if let Some(dp) = &mut dp {
                        dp[samples[j]] += gradient * table[weights[j]];
                    }
                }
                let mut result = vec![dw];
                result.extend(dp);
                Ok(result)
            },
        )
        .map(|out| {
            out.with_graph_backward(move |g| {
                let (output_map, weight_map, sample_map, coefficients) = &*edges;
                let mut gathered =
                    g.flatten()?
                        .index_select(0, output_map)?
                        .mul(&Tensor::new_with_dtype(
                            coefficients.clone(),
                            vec![coefficients.len()],
                            g.dtype(),
                        )?)?;
                if let Some(psw) = &graph_psw {
                    gathered = gathered.mul(&psw.flatten()?.index_select(0, sample_map)?)?;
                }
                let dw = scatter(&gathered, weight_map, &graph_weight.shape())?;
                let mut result = vec![dw];
                if let Some(shape) = &psw_shape {
                    let dp = g
                        .flatten()?
                        .index_select(0, output_map)?
                        .mul(&graph_weight.flatten()?.index_select(0, weight_map)?)?;
                    result.push(scatter(&dp, sample_map, shape)?);
                }
                Ok(result)
            })
        })
    }
}
fn scatter(source: &Tensor, indices: &[usize], shape: &[usize]) -> Result<Tensor> {
    let count = checked_elements(shape)?;
    let index = Tensor::from_i64(
        indices.iter().map(|&i| i as i64).collect(),
        vec![indices.len()],
    )?;
    Tensor::full(&[count], 0.0, source.dtype())?
        .scatter_add(0, &index, &source.flatten()?)?
        .reshape(shape)
}
impl Module for EmbeddingBag {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.forward_bags(input, None, None)
    }
    fn forward_with_state(
        &self,
        input: &Tensor,
        state: &crate::func::FunctionalState<'_>,
    ) -> Result<Tensor> {
        if self.max_norm.is_some() {
            return Err(Error::InvalidArgument(
                "functional embedding bags cannot modify max_norm parameters".into(),
            ));
        }
        embedding_bag(input, state.get("weight")?, None, None, self.options())
    }
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("weight".into(), self.weight.clone())]
    }
}
