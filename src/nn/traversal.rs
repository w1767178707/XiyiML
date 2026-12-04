use super::{Module, ModuleExt, ParameterSummary};
use crate::{Error, Result};
use std::collections::HashSet;

/// Counts are inclusive of descendants and deduplicated by parameter identity
/// within a row. Use the root row for the total when summing would count ties.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModuleInfo {
    pub path: String,
    pub type_name: &'static str,
    pub training: bool,
    pub parameters: ParameterSummary,
}

fn children(module: &dyn Module) -> Result<Vec<(String, &dyn Module)>> {
    let children = module.named_children();
    let mut seen = HashSet::new();
    for (name, _) in &children {
        if name.is_empty() || name.contains('.') || !seen.insert(name.as_str()) {
            return Err(Error::InvalidArgument(format!(
                "invalid or duplicate child registration {name:?}"
            )));
        }
    }
    Ok(children)
}

/// Look up one path without traversing unrelated subtrees. Also accepts a
/// trait-object root. Containers expose their child names and numeric indices.
pub fn get_submodule<'a>(mut root: &'a dyn Module, path: &str) -> Result<&'a dyn Module> {
    if path.is_empty() {
        return Ok(root);
    }
    for segment in path.split('.') {
        root = children(root)?
            .into_iter()
            .find_map(|(n, m)| (n == segment).then_some(m))
            .ok_or_else(|| {
                Error::InvalidArgument(format!("unknown submodule {path:?} at {segment:?}"))
            })?;
    }
    Ok(root)
}

/// Walk every registration path, including distinct names for a shared layer.
/// Reject cycles and duplicate sibling names in custom registrations.
pub fn named_modules(root: &dyn Module) -> Result<Vec<(String, &dyn Module)>> {
    let mut result = Vec::new();
    let mut ancestry: Vec<&dyn Module> = Vec::new();
    let mut pending = vec![(String::new(), root, 0)];
    while let Some((path, module, depth)) = pending.pop() {
        ancestry.truncate(depth);
        if ancestry.iter().any(|&parent| std::ptr::eq(parent, module)) {
            return Err(Error::InvalidArgument(format!(
                "cyclic module registration at {path:?}"
            )));
        }
        ancestry.push(module);
        for (name, child) in children(module)?.into_iter().rev() {
            let full = if path.is_empty() {
                name
            } else {
                format!("{path}.{name}")
            };
            pending.push((full, child, depth + 1));
        }
        result.push((path, module));
    }
    Ok(result)
}

/// Inspect mode and logical parameter sizes without executing a forward pass.
pub fn module_summary(root: &dyn Module) -> Result<Vec<ModuleInfo>> {
    named_modules(root)?
        .into_iter()
        .map(|(path, m)| {
            Ok(ModuleInfo {
                path,
                type_name: m.module_type_name(),
                training: m.is_training(),
                parameters: m.parameter_summary()?,
            })
        })
        .collect()
}
