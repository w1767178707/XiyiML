use super::super::functional::{multi_step_forward, reset_net};
use super::{CpuProcessGroup, Result, Tensor, agree, invalid};
use crate::{
    loss::cross_entropy_with_accuracy,
    nn::{Module, StepMode},
    optim::Optimizer,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageLayout {
    Nchw,
    Ntchw,
}

#[derive(Clone, Copy, Debug)]
pub struct Classification {
    pub time_steps: usize,
    pub layout: ImageLayout,
    pub mode: StepMode,
}

#[derive(Clone, Copy, Debug)]
pub struct ClassificationMetrics {
    pub loss: f64,
    pub accuracy: f64,
    pub samples: usize,
}

pub fn classification_logits(output: &Tensor) -> Result<Tensor> {
    if !output.dtype().is_floating() || output.numel() == 0 {
        return Err(invalid("expected nonempty floating logits"));
    }
    match output.ndim() {
        2 => Ok(output.clone()),
        3 => output.mean_dim(0, false),
        _ => Err(invalid("expected [N,C] or [T,N,C] logits")),
    }
}

fn synchronized<T>(group: Option<&CpuProcessGroup>, tag: &str, r: Result<T>) -> Result<T> {
    match group {
        Some(g) => agree(g, tag, r),
        None => r,
    }
}

impl Classification {
    fn validate(&self, images: &Tensor) -> Result<()> {
        if images.numel() == 0
            || self.time_steps == 0
            || !images.dtype().is_floating()
            || match self.layout {
                ImageLayout::Nchw => {
                    images.ndim() != 4 || images.numel().checked_mul(self.time_steps).is_none()
                }
                ImageLayout::Ntchw => images.ndim() != 5 || images.shape()[1] != self.time_steps,
            }
        {
            return Err(invalid(
                "expected NCHW or NTCHW images matching the configured steps",
            ));
        }
        Ok(())
    }
    /// Single-step execution consumes one time-major frame per call.
    pub fn sequence(&self, images: &Tensor) -> Result<Tensor> {
        self.validate(images)?;
        let axis = match self.mode {
            StepMode::BatchFirst => 1,
            StepMode::TimeLast => 4,
            _ => 0,
        };
        let y = match self.layout {
            ImageLayout::Nchw => {
                let mut shape = images.shape();
                shape.insert(axis, self.time_steps);
                images.unsqueeze(axis as isize)?.expand(&shape)?
            }
            ImageLayout::Ntchw => images.movedim(&[1], &[axis as isize])?,
        };
        Ok(y.contiguous())
    }

    /// Run a complete window with fresh temporal memories, clearing them even
    /// if the model rejects an input. The model must accept the selected layout.
    pub fn forward(&self, model: &dyn Module, images: &Tensor) -> Result<Tensor> {
        let group = model.training_process_group();
        let tag = format!("classification/{:?}", self);
        synchronized(group, &tag, self.validate(images))?;
        reset_net(model);
        let result = (|| {
            let y = if self.mode == StepMode::Single {
                if self.layout == ImageLayout::Nchw {
                    let out = (0..self.time_steps)
                        .map(|_| model.forward(images))
                        .collect::<Result<Vec<_>>>()?;
                    Tensor::stack(&out, 0)?
                } else {
                    multi_step_forward(&self.sequence(images)?, |x| model.forward(x))?
                }
            } else {
                let y = model.forward(&self.sequence(images)?)?;
                match (y.ndim(), self.mode) {
                    (3, StepMode::BatchFirst) => y.transpose(0, 1)?,
                    (3, StepMode::TimeLast) => y.movedim(&[-1], &[0])?,
                    _ => y,
                }
            };
            if y.ndim() == 3 && y.shape()[0] != self.time_steps {
                return Err(invalid("wrong output time dimension"));
            }
            let y = classification_logits(&y)?;
            if y.shape()[0] != images.shape()[0] {
                return Err(invalid("wrong output batch dimension"));
            }
            Ok(y)
        })();
        reset_net(model);
        result
    }
    /// Return local predictions and restore the original training modes.
    pub fn predict(&self, model: &mut dyn Module, images: &Tensor) -> Result<Tensor> {
        let previous = model.named_mode_states();
        model.eval();
        let out = crate::no_grad(|| self.forward(model, images));
        model.load_mode_states(&previous)?;
        out
    }
    fn score(
        &self,
        model: &mut dyn Module,
        images: &Tensor,
        labels: &[usize],
        training: bool,
    ) -> Result<(Tensor, ClassificationMetrics)> {
        let logits = if training {
            self.forward(model, images)
        } else {
            self.predict(model, images)
        };
        let g = model.training_process_group();
        let result = logits
            .and_then(|y| cross_entropy_with_accuracy(&y, labels))
            .and_then(|(loss, acc)| {
                if !loss.item()?.is_finite() {
                    return Err(invalid("nonfinite classification loss"));
                }
                Ok((loss, acc))
            });
        let (loss, accuracy) = synchronized(g, "classification/validate", result)?;
        let n = labels.len() as f64;
        let local = [loss.item()? * n, accuracy * n, n];
        let all = if let Some(g) = g {
            g.all_reduce_sum_tagged("classification/score", &local)?
        } else {
            local.to_vec()
        };
        Ok((
            loss,
            ClassificationMetrics {
                loss: all[0] / all[2],
                accuracy: all[1] / all[2],
                samples: all[2] as usize,
            },
        ))
    }
    pub fn evaluate(
        &self,
        model: &mut dyn Module,
        images: &Tensor,
        labels: &[usize],
    ) -> Result<ClassificationMetrics> {
        self.score(model, images, labels, false).map(|(_, m)| m)
    }
    /// One optimizer update over all replicas. Uneven local minibatches are
    /// weighted by their sample counts before DDP averages parameter gradients.
    pub fn train_step(
        &self,
        model: &mut dyn Module,
        optimizer: &mut dyn Optimizer,
        images: &Tensor,
        labels: &[usize],
    ) -> Result<ClassificationMetrics> {
        model.train();
        optimizer.zero_grad();
        let (loss, metrics) = self.score(model, images, labels, true)?;
        let group = model.training_process_group();
        let scale = group.map_or(1., |g| {
            g.world_size() as f64 * labels.len() as f64 / metrics.samples as f64
        });
        synchronized(
            group,
            "classification/backward",
            loss.scale(scale).and_then(|l| l.backward()),
        )?;
        model.synchronize_training_gradients()?;
        optimizer.step()?;
        Ok(metrics)
    }
}
