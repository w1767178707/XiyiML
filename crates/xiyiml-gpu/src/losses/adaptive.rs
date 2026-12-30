// Device training for the CPU adaptive-softmax layer.
use super::*;
use xiyiml::nn::{AdaptiveLogSoftmaxWithLoss, Module};

/// Target log probabilities, mean negative log likelihood and its gradients.
#[derive(Debug)]
pub struct AdaptiveOutput {
    pub output: GpuTensor,
    pub loss: GpuTensor,
    pub input_grad: GpuTensor,
    /// Follows the CPU module parameter order. Unused tails have no gradient.
    pub parameter_grads: Vec<Option<GpuTensor>>,
}

impl AdaptiveOutput {
    /// Feed the gradient to an upstream model in a step_with_loss closure.
    pub fn into_objective(self) -> Objective {
        (self.loss, vec![self.input_grad])
    }
}

/// Adaptive log softmax. Host target IDs determine which rows visit each
/// tail. Scores, parameters and gradients stay on the GPU until sync_to_cpu.
#[derive(Debug)]
pub struct GpuAdaptiveLogSoftmax<'a> {
    gpu: Gpu,
    module: &'a AdaptiveLogSoftmaxWithLoss,
    weights: Vec<Option<GpuTensor>>,
}

impl<'a> GpuAdaptiveLogSoftmax<'a> {
    pub fn new(gpu: &Gpu, module: &'a AdaptiveLogSoftmaxWithLoss) -> Result<Self> {
        let dtype = if GpuTensor::DOUBLE {
            xiyiml::DType::F64
        } else {
            xiyiml::DType::F32
        };
        let weights = module
            .parameters()
            .iter()
            .map(|t| {
                if t.dtype() != dtype {
                    return Err(invalid("adaptive log softmax weight precision mismatch"));
                }
                // A zero-width projection emits a uniform class distribution.
                (t.numel() != 0)
                    .then(|| GpuTensor::upload(gpu, t))
                    .transpose()
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            gpu: gpu.clone(),
            module,
            weights,
        })
    }

    fn head(&self) -> (&GpuTensor, Option<&GpuTensor>) {
        (
            self.weights[0].as_ref().unwrap(),
            self.module
                .config()
                .head_bias
                .then(|| self.weights[1].as_ref().unwrap()),
        )
    }
    fn tail(&self, i: usize) -> Option<(&GpuTensor, &GpuTensor)> {
        let start = 1 + usize::from(self.module.config().head_bias) + 2 * i;
        self.weights[start]
            .as_ref()
            .zip(self.weights[start + 1].as_ref())
    }
    fn classes(&self, i: usize) -> usize {
        let cfg = self.module.config();
        cfg.cutoffs.get(i + 1).copied().unwrap_or(cfg.n_classes) - cfg.cutoffs[i]
    }
    fn constant(&self, shape: &[usize], v: Real) -> Result<GpuTensor> {
        GpuTensor::allocate(&self.gpu, &[])?
            .affine(0., v)?
            .broadcast_to(shape)
    }
    fn input(&self, x: &GpuTensor) -> Result<GpuTensor> {
        check(&self.gpu, &[x])?;
        let f = self.module.config().in_features;
        if !(1..=2).contains(&x.shape.len()) || x.shape.last() != Some(&f) {
            return Err(invalid("adaptive input must have shape [N,F] or [F]"));
        }
        x.reshape(&[x.numel() / f, f])
    }

    /// Full log probabilities, including every cluster. For training, use
    /// forward_with_target to evaluate only the tails selected by target IDs.
    pub fn log_prob(&self, x: &GpuTensor) -> Result<GpuTensor> {
        let x = self.input(x)?;
        let shortlist = self.module.config().cutoffs[0];
        let (w, b) = self.head();
        self.gpu.segment(|| {
            let mut scores = x.matmul_transposed(w)?;
            if let Some(b) = b {
                scores = scores.add(b)?;
            }
            let head = scores.log_softmax(1)?;
            let mut out = head.narrow(1, 0, shortlist)?;
            for i in 0..self.module.config().cutoffs.len() {
                let local = if let Some((proj, classes)) = self.tail(i) {
                    x.matmul_transposed(proj)?
                        .matmul_transposed(classes)?
                        .log_softmax(1)?
                } else {
                    let n = self.classes(i);
                    self.constant(&[x.shape[0], n], -(n as Real).ln())?
                };
                out = out.concat(&local.add(&head.narrow(1, shortlist + i, 1)?)?, 1)?;
            }
            Ok(out)
        })
    }

    /// Compute target log probabilities and the mean NLL gradient without
    /// an optimizer update. Labels are in frequency order as in PyTorch.
    pub fn forward_with_target(
        &self,
        input: &GpuTensor,
        targets: &[i64],
    ) -> Result<AdaptiveOutput> {
        let x = self.input(input)?;
        let cfg = self.module.config();
        let batch = x.shape[0];
        if targets.len() != batch
            || targets
                .iter()
                .any(|&t| t < 0 || t as usize >= cfg.n_classes)
        {
            return Err(invalid(
                "adaptive labels must be in range with one label per row",
            ));
        }
        let shortlist = cfg.cutoffs[0];
        let mut head_ids = targets.to_vec();
        let mut tails = vec![(Vec::new(), Vec::new()); cfg.cutoffs.len()];
        for (row, &t) in targets.iter().enumerate() {
            if t as usize >= shortlist {
                let i = cfg.cutoffs.partition_point(|&v| v <= t as usize) - 1;
                head_ids[row] = (shortlist + i) as i64;
                tails[i].0.push(row as u32);
                tails[i].1.push(t - cfg.cutoffs[i] as i64);
            }
        }
        let gpu = &self.gpu;
        let (w, b) = self.head();
        let labels = ClassTargets::new(gpu, &head_ids, w.shape[0], None)?;
        let options = ClassOptions {
            reduction: Reduction::None,
            ..Default::default()
        };
        let factor = 1. / batch as Real;
        gpu.segment(|| {
            let (nll, grads) = linear_cross_entropy(&x, w, b, &labels, &options)?;
            let dx = &grads[0];
            let mut params = grads[1..]
                .iter()
                .map(|v| v.scale(factor).map(Some))
                .collect::<Result<Vec<_>>>()?;
            for (i, (rows, ids)) in tails.into_iter().enumerate() {
                if rows.is_empty() {
                    params.extend([None, None]);
                    continue;
                }
                let index = gpu.init(&rows, Usage::STORAGE);
                let route = |src: &GpuTensor, dst: &GpuTensor, add: bool| {
                    let width = src.numel() / src.shape[0];
                    let n = rows.len() * width;
                    run(
                        gpu,
                        &programs(gpu).adaptive,
                        loss_source!("adaptive.wgsl"),
                        n,
                        &[n as u32, width as u32, add as u32, 0],
                        &[src.buffer(), &index, dst.buffer()],
                    )
                };
                let count = self.classes(i);
                if let Some((proj, classes)) = self.tail(i) {
                    let subset = GpuTensor::allocate(gpu, &[rows.len(), cfg.in_features])?;
                    route(&x, &subset, false)?;
                    let labels = ClassTargets::new(gpu, &ids, count, None)?;
                    let hidden = subset.matmul_transposed(proj)?;
                    let (local, d) =
                        linear_cross_entropy(&hidden, classes, None, &labels, &options)?;
                    route(&local, &nll, true)?;
                    route(&d[0].matmul(proj)?, dx, true)?;
                    let dp = d[0].matrix_product(&subset, true, false)?;
                    params.extend([Some(dp.scale(factor)?), Some(d[1].scale(factor)?)]);
                } else {
                    route(
                        &self.constant(&[rows.len()], (count as Real).ln())?,
                        &nll,
                        true,
                    )?;
                    params.extend([None, None]);
                }
            }
            Ok(AdaptiveOutput {
                output: nll
                    .scale(-1.)?
                    .reshape(&input.shape[..input.shape.len() - 1])?,
                loss: nll.mean()?,
                input_grad: dx.scale(factor)?.reshape(&input.shape)?,
                parameter_grads: params,
            })
        })
    }

    /// SGD update on the selected tails and head. Returned outputs and
    /// gradients describe the pre-update model.
    pub fn step_with_target(
        &mut self,
        input: &GpuTensor,
        targets: &[i64],
        lr: Real,
    ) -> Result<AdaptiveOutput> {
        if !lr.is_finite() || lr <= 0. {
            return Err(invalid(
                "adaptive SGD requires a positive finite learning rate",
            ));
        }
        let mut next = self.weights.clone();
        let result = self.gpu.segment(|| {
            let result = self.forward_with_target(input, targets)?;
            for ((w, g), p) in next
                .iter_mut()
                .zip(&result.parameter_grads)
                .zip(self.module.parameters())
            {
                if let (Some(w), Some(g)) = (w, g)
                    && p.requires_grad()
                {
                    w.sgd(g, lr)?;
                }
            }
            Ok(result)
        })?;
        self.weights = next;
        Ok(result)
    }

    /// Explicitly copy updated weights back into the source CPU module.
    pub fn sync_to_cpu(&self) -> Result<()> {
        let values = GpuTensor::download(
            &self.gpu,
            &self.weights.iter().flatten().collect::<Vec<_>>(),
        )?;
        for (p, v) in self
            .module
            .parameters()
            .iter()
            .filter(|p| p.numel() != 0)
            .zip(values)
        {
            p.assign(&v.data())?;
        }
        Ok(())
    }
}
