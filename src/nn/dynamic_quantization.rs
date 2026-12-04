use super::{Linear, LinearRelu, Module, OwnedLayer, Sequential};
use crate::{
    DType, Error, Result, Tensor,
    quantization::{
        ActivationQuantization, QuantizationScheme, QuantizedConvNd, QuantizedDType,
        QuantizedLinear, QuantizedLinearRelu,
    },
};
use std::{any::Any, collections::BTreeSet};

/// Configure dynamic activation quantization and symmetric I8 weights. By
/// default convert all Linear leaves, using one weight scale per output channel.
#[derive(Clone, Debug)]
pub struct DynamicLinearConfig {
    /// Exact registered layer or Sequential subtree paths. None selects the entire tree.
    pub paths: Option<Vec<String>>,
    pub per_channel_weights: bool,
    pub activation_dtype: QuantizedDType,
    pub activation_scheme: QuantizationScheme,
}
impl Default for DynamicLinearConfig {
    fn default() -> Self {
        Self {
            paths: None,
            per_channel_weights: true,
            activation_dtype: QuantizedDType::U8,
            activation_scheme: QuantizationScheme::Affine,
        }
    }
}
impl DynamicLinearConfig {
    pub fn only(mut self, paths: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.paths = Some(paths.into_iter().map(Into::into).collect());
        self
    }
}

/// Bytes count weight coefficients only. Packed weights use complete I64 words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConvertedLinear {
    pub path: String,
    pub floating_weight_bytes: usize,
    pub packed_weight_bytes: usize,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DynamicQuantizationReport {
    pub converted: Vec<ConvertedLinear>,
    pub already_quantized: Vec<String>,
    /// Unselected leaves and unsupported modules. Arbitrary custom modules are opaque.
    pub preserved: Vec<String>,
}

enum Change {
    Linear(Box<dyn OwnedLayer>),
    Nested(Vec<(usize, Change)>),
}

/// Replace selected Linear and LinearRelu leaves in an owned Sequential tree using dynamic
/// activation quantization. Each weight/bias is independently snapshotted.
/// Names, modes and identities of retained modules survive conversion.
/// Call `eval` and `no_grad` for inference. Rebuild checked optimizers if you
/// subsequently train retained layers. Checkpoints load into the same converted
/// architecture. A converted model can migrate between F32 and F64.
///
/// Unknown paths, explicit unsupported leaves and invalid selected weights fail
/// before any module is replaced. A previously converted Linear or LinearRelu is reported
/// and retained, including its current quantization settings.
pub fn quantize_dynamic(
    model: &mut Sequential,
    config: &DynamicLinearConfig,
) -> Result<DynamicQuantizationReport> {
    let (plan, report) = plan_conversion(model, config)?;
    apply(model, plan);
    Ok(report)
}

/// Validate and preview the same conversions as `quantize_dynamic`, including
/// packed weight sizes. Temporary candidate weights are discarded afterward.
pub fn preview_dynamic_quantization(
    model: &Sequential,
    config: &DynamicLinearConfig,
) -> Result<DynamicQuantizationReport> {
    Ok(plan_conversion(model, config)?.1)
}

type ConversionPlan = Vec<(usize, Change)>;

fn plan_conversion(
    model: &Sequential,
    config: &DynamicLinearConfig,
) -> Result<(ConversionPlan, DynamicQuantizationReport)> {
    let selected = config
        .paths
        .as_ref()
        .map(|p| p.iter().map(String::as_str).collect::<BTreeSet<_>>());
    if let (Some(paths), Some(set)) = (&config.paths, &selected)
        && (set.len() != paths.len() || set.iter().any(|p| p.split('.').any(str::is_empty)))
    {
        return Err(Error::InvalidArgument(
            "empty or duplicate dynamic quantization path".into(),
        ));
    }
    let mut pending = selected.unwrap_or_default();
    let mut report = DynamicQuantizationReport::default();
    let plan = prepare(
        model,
        "",
        config.paths.is_none(),
        config,
        &mut pending,
        &mut report,
    )?;
    if !pending.is_empty() {
        return Err(Error::InvalidArgument(format!(
            "unregistered dynamic quantization paths: {pending:?}"
        )));
    }
    Ok((plan, report))
}

fn prepare(
    model: &Sequential,
    prefix: &str,
    inherited: bool,
    config: &DynamicLinearConfig,
    pending: &mut BTreeSet<&str>,
    report: &mut DynamicQuantizationReport,
) -> Result<Vec<(usize, Change)>> {
    let mut changes = Vec::new();
    for (i, (name, module)) in model.layers.iter().enumerate() {
        let path = format!("{prefix}{name}");
        let exact = pending.remove(path.as_str());
        let selected = inherited || exact;
        let layer = module.as_ref() as &dyn Any;
        if let Some(child) = layer.downcast_ref::<Sequential>() {
            let nested = prepare(
                child,
                &format!("{path}."),
                selected,
                config,
                pending,
                report,
            )?;
            if !nested.is_empty() {
                changes.push((i, Change::Nested(nested)));
            }
        } else if selected
            && let Some(linear) = layer
                .downcast_ref::<Linear>()
                .or_else(|| layer.downcast_ref::<LinearRelu>().map(|m| &m.linear))
        {
            if linear.weight.shape() != [linear.out_features(), linear.in_features()] {
                return Err(Error::InvalidShape(format!(
                    "Linear weight shape disagrees with registered dimensions at {path}"
                )));
            }
            let quantized = QuantizedLinear::from_tensors(
                &linear.weight,
                linear.bias.as_ref(),
                ActivationQuantization::Dynamic {
                    dtype: config.activation_dtype,
                    scheme: config.activation_scheme,
                },
                config.per_channel_weights,
            )?;
            report.converted.push(ConvertedLinear {
                path,
                floating_weight_bytes: linear.weight.numel() * linear.weight.dtype().element_size(),
                packed_weight_bytes: quantized.weight_storage_bytes(),
            });
            let converted: Box<dyn OwnedLayer> = if layer.is::<LinearRelu>() {
                Box::new(QuantizedLinearRelu::from(quantized))
            } else {
                Box::new(quantized)
            };
            changes.push((i, Change::Linear(converted)));
        } else if selected && (layer.is::<QuantizedLinear>() || layer.is::<QuantizedLinearRelu>()) {
            report.already_quantized.push(path);
        } else if exact {
            return Err(Error::InvalidArgument(format!(
                "dynamic Linear quantization does not support {path}"
            )));
        } else {
            report.preserved.push(path);
        }
    }
    Ok(changes)
}

fn apply(model: &mut Sequential, changes: Vec<(usize, Change)>) {
    for (index, change) in changes {
        let layer = &mut model.layers[index].1;
        match change {
            Change::Linear(q) => *layer = q,
            Change::Nested(children) => {
                let seq = (layer.as_mut() as &mut dyn Any)
                    .downcast_mut::<Sequential>()
                    .expect("validated Sequential path");
                apply(seq, children);
            }
        }
    }
}

// Quantized checkpoint scales stay F64 even when the output dtype changes.
// Prepare every typed metadata change before casting any floating leaf.
pub(super) fn migrate_sequential(model: &Sequential, dtype: DType) -> Result<()> {
    fn collect<'a>(
        model: &'a Sequential,
        dtype: DType,
        floats: &mut Vec<Tensor>,
        packed: &mut Vec<(&'a QuantizedLinear, Tensor)>,
    ) -> Result<()> {
        for (_, layer) in &model.layers {
            let any = layer.as_ref() as &dyn Any;
            if let Some(child) = any.downcast_ref::<Sequential>() {
                collect(child, dtype, floats, packed)?;
            } else if let Some(q) = any
                .downcast_ref::<QuantizedLinear>()
                .or_else(|| {
                    any.downcast_ref::<QuantizedConvNd>()
                        .map(QuantizedConvNd::packed_linear)
                })
                .or_else(|| any.downcast_ref::<QuantizedLinearRelu>().map(|m| &m.linear))
            {
                packed.push((q, q.prepare_dtype(dtype)?));
            } else {
                floats.extend(super::floating_state(layer.as_ref()));
            }
        }
        Ok(())
    }
    let mut floats = Vec::new();
    let mut packed = Vec::new();
    collect(model, dtype, &mut floats, &mut packed)?;
    super::migrate_floating_tensors(floats, dtype)?;
    for (q, metadata) in packed {
        q.apply_dtype(dtype, &metadata)?;
    }
    model.apply_dtype_preference(dtype)
}
