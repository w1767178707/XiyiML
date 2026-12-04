use super::{
    CheckpointLimits, MAGIC, NamedTensors, encode_nfg, format_error, model_rng_tensors,
    model_tensors, read_named_stream, restore_named_tensors_with_validation, restore_nfg_model,
    save_nfg, validate_model_state, validate_name,
};
use crate::{
    Result, Tensor,
    nn::Module,
    safetensors::{self, SafeTensorFile, SafeTensorLimits, SafeTensors},
};
use std::{
    fs::File,
    io::{BufReader, Read, Seek},
    path::Path,
};

const KIND: &str = "neuroforge.archive";
pub(super) const TRAINING: &str = "training-v1";

/// Default weight interchange format and optional native checkpoint encoding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WeightFormat {
    #[default]
    SafeTensors,
    Nfg,
}
impl WeightFormat {
    /// Only explicit legacy suffixes select NFG. A path without an extension
    /// receives the standard SafeTensors encoding at exactly the supplied path.
    pub fn for_path(path: impl AsRef<Path>) -> Self {
        match path.as_ref().extension().and_then(|e| e.to_str()) {
            Some(e) if e.eq_ignore_ascii_case("nfg") || e.eq_ignore_ascii_case("nfrg") => Self::Nfg,
            _ => Self::SafeTensors,
        }
    }
}

pub(super) fn safe_limits(limits: CheckpointLimits) -> SafeTensorLimits {
    SafeTensorLimits {
        max_file_bytes: limits.max_bytes,
        max_elements: limits.max_elements,
        max_tensors: limits.max_tensors,
        max_rank: limits.max_rank.min(32),
        max_name_bytes: limits.max_name_bytes,
        ..Default::default()
    }
}

fn check_records(records: &[(String, Tensor)], limits: CheckpointLimits) -> Result<()> {
    for (name, value) in records {
        validate_name(name, limits)?;
        if !value.all_finite() {
            return Err(format_error(format!(
                "nonfinite checkpoint value in {name:?}"
            )));
        }
    }
    Ok(())
}
pub(super) fn checked_records(
    records: NamedTensors,
    limits: CheckpointLimits,
) -> Result<NamedTensors> {
    check_records(&records, limits)?;
    Ok(records)
}

fn archive(
    tensors: &[(String, Tensor)],
    kind: Option<&str>,
    limits: CheckpointLimits,
) -> Result<SafeTensors> {
    limits.validate()?;
    if tensors.len() > limits.max_tensors {
        return Err(format_error("tensor count exceeds limit"));
    }
    // Validate aggregate size before scanning potentially large logical views.
    let mut total = 0usize;
    for (_, t) in tensors {
        total = total
            .checked_add(t.numel())
            .filter(|&n| n <= limits.max_elements)
            .ok_or_else(|| format_error("element count exceeds limit"))?;
    }
    check_records(tensors, limits)?;
    let metadata = kind
        .map(|k| (KIND.to_owned(), k.to_owned()))
        .into_iter()
        .collect();
    SafeTensors::new(tensors.iter().cloned(), metadata)
}

/// Select the encoding for an in-memory dictionary. Decoding detects both formats.
pub fn encode_named_tensors_with_format(
    tensors: &[(String, Tensor)],
    format: WeightFormat,
) -> Result<Vec<u8>> {
    encode_records(tensors, format, CheckpointLimits::default())
}
pub(super) fn encode_records(
    tensors: &[(String, Tensor)],
    format: WeightFormat,
    limits: CheckpointLimits,
) -> Result<Vec<u8>> {
    match format {
        WeightFormat::SafeTensors => {
            safetensors::encode_with_limits(&archive(tensors, None, limits)?, safe_limits(limits))
        }
        WeightFormat::Nfg => encode_nfg(tensors, limits),
    }
}
pub(super) fn save_records(
    path: &Path,
    tensors: &[(String, Tensor)],
    limits: CheckpointLimits,
    kind: Option<&str>,
) -> Result<()> {
    match WeightFormat::for_path(path) {
        WeightFormat::SafeTensors => safetensors::save_with_limits(
            path,
            &archive(tensors, kind, limits)?,
            safe_limits(limits),
        ),
        WeightFormat::Nfg => save_nfg(path, tensors, limits),
    }
}

pub(super) fn open(path: &Path, limits: CheckpointLimits) -> Result<(File, WeightFormat)> {
    limits.validate()?;
    let mut file = File::open(path)?;
    if file.metadata()?.len() > limits.max_bytes as u64 {
        return Err(format_error("checkpoint exceeds the configured byte limit"));
    }
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix)?;
    file.rewind()?;
    let format = if &prefix == MAGIC {
        WeightFormat::Nfg
    } else {
        WeightFormat::SafeTensors
    };
    Ok((file, format))
}
pub(super) fn read_records(
    file: File,
    format: WeightFormat,
    limits: CheckpointLimits,
) -> Result<NamedTensors> {
    match format {
        WeightFormat::Nfg => read_named_stream(BufReader::new(file), limits),
        WeightFormat::SafeTensors => {
            let contents = SafeTensorFile::from_file(file, safe_limits(limits))?.read_all()?;
            checked_records(contents.tensors.into_iter().collect(), limits)
        }
    }
}

/// Export model weights in the specified format regardless of the filename.
pub fn save_model_with_format(
    path: impl AsRef<Path>,
    model: &(impl Module + ?Sized),
    format: WeightFormat,
) -> Result<()> {
    save_weights(path.as_ref(), model, format, CheckpointLimits::default())
}
pub(super) fn save_weights(
    path: &Path,
    model: &(impl Module + ?Sized),
    format: WeightFormat,
    limits: CheckpointLimits,
) -> Result<()> {
    model.validate_initialized()?;
    match format {
        WeightFormat::SafeTensors => {
            let values: Vec<_> = model
                .named_parameters()
                .into_iter()
                .chain(model.named_buffers())
                .collect();
            safetensors::save_with_limits(
                path,
                &archive(&values, None, limits)?,
                safe_limits(limits),
            )
        }
        WeightFormat::Nfg => {
            let mut records = model_tensors(model);
            records.extend(model_rng_tensors(model)?);
            save_nfg(path, &records, limits)
        }
    }
}

/// Require a particular encoding before restoring any model state.
pub fn load_model_with_format(
    path: impl AsRef<Path>,
    model: &(impl Module + ?Sized),
    format: WeightFormat,
) -> Result<()> {
    let limits = CheckpointLimits::default();
    let (file, detected) = open(path.as_ref(), limits)?;
    if detected != format {
        return Err(format_error("unexpected model weight format"));
    }
    restore_weights(file, model, format, limits)
}
pub(super) fn restore_weights(
    file: File,
    model: &(impl Module + ?Sized),
    format: WeightFormat,
    limits: CheckpointLimits,
) -> Result<()> {
    model.validate_initialized()?;
    if format == WeightFormat::Nfg {
        return restore_nfg_model(model, read_records(file, format, limits)?);
    }
    let mut file = SafeTensorFile::from_file(file, safe_limits(limits))?;
    if file.metadata().get(KIND).map(String::as_str) != Some(TRAINING) {
        return file.read_all()?.restore_model(model);
    }
    // A full training checkpoint can serve inference without reading optimizer
    // slots, RNG state, history or saved data-loader progress.
    let targets = model_tensors(model);
    let expected: std::collections::BTreeSet<_> = targets.iter().map(|(k, _)| k.as_str()).collect();
    for name in file.tensors().keys() {
        if !expected.contains(name.as_str())
            && !name.starts_with("optimizer/")
            && !name.starts_with("metadata/")
            && !name.starts_with("rng/")
        {
            return Err(format_error(format!(
                "unexpected training checkpoint tensor {name:?}"
            )));
        }
    }
    for (name, target) in &targets {
        if !file
            .tensors()
            .get(name)
            .is_some_and(|info| info.shape == target.shape() && info.dtype == target.dtype())
        {
            return Err(format_error(format!(
                "missing or incompatible model tensor {name:?}"
            )));
        }
    }
    let records = targets
        .iter()
        .map(|(name, _)| Ok((name.clone(), file.read_tensor(name)?)))
        .collect::<Result<NamedTensors>>()?;
    restore_named_tensors_with_validation(&targets, &records, || {
        validate_model_state(model, &records)
    })
}
