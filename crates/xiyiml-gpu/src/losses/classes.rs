use super::*;
use crate::cable::CableTensor;
mod common;
pub use common::*;

const CLASS_SHADER: &str = concat!("alias ClassReal=f32;\n", include_str!("classes.wgsl"));
const WEIGHT_SHADER: &str = concat!("alias ClassReal=f32;\n", include_str!("weights.wgsl"));
const MARGIN_SHADER: &str = concat!("alias ClassReal=f32;\n", include_str!("margins.wgsl"));

/// Validated row-major integer labels for `[C]` or `[N,C,...]` logits. The
/// optional ignore index is matched before the class range is checked.
#[derive(Clone, Debug)]
pub struct ClassTargets {
    gpu: Gpu,
    pub(super) labels: Buffer,
    classes: usize,
    pub(super) count: usize,
    pub(super) valid: usize,
}

impl ClassTargets {
    pub fn new(
        gpu: &Gpu,
        targets: &[i64],
        classes: usize,
        ignore_index: Option<i64>,
    ) -> Result<Self> {
        gpu.bytes(&[classes])?;
        gpu.bytes(&[targets.len()])?;
        let mut valid = 0;
        let mut labels = Vec::with_capacity(targets.len());
        for &i in targets {
            if Some(i) == ignore_index {
                labels.push(u32::MAX);
            } else if i < 0 || i as usize >= classes {
                return Err(invalid("target class out of range"));
            } else {
                labels.push(i as u32);
                valid += 1;
            }
        }
        Ok(Self {
            gpu: gpu.clone(),
            labels: gpu.init(&labels, Usage::STORAGE),
            classes,
            count: targets.len(),
            valid,
        })
    }

    pub(super) fn check(&self, input: &impl CableTensor, classes: usize) -> Result<()> {
        self.check_count(input.gpu(), classes, input.numel() / classes)
    }

    pub(super) fn check_count(&self, gpu: &Gpu, classes: usize, count: usize) -> Result<()> {
        if !Arc::ptr_eq(&gpu.0, &self.gpu.0) || classes != self.classes || self.count != count {
            return Err(invalid("target device, count or class dimension mismatch"));
        }
        Ok(())
    }
}
