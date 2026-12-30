fn moments(x: &Value) -> Result<Value> {
    let [n, c, ..] = x.shape[..] else {
        return Err(invalid("expected batch and channel axes"));
    };
    x.reshape(&[n, c, x.numel() / n / c])?
        .sum_dim(2, false)?
        .sum_dim(0, false)
}

fn upload(gpu: &Gpu, v: &[f64]) -> Result<Value> {
    Value::upload(
        gpu,
        &Tensor::new_with_dtype(v.to_vec(), vec![1, v.len(), 1], DTYPE)?,
    )
}

impl Value {
    /// Per-rank activations and gradients stay on this GPU. The layer owns
    /// host affine parameters, running buffers and its blocking TCP process group.
    /// The two forward reductions exchange sums, counts and centered sums of squares.
    pub fn sync_batch_norm(&self, layer: &SyncBatchNorm) -> Result<SyncBatch<Value>> {
        let m = layer.local_norm();
        let c = m.num_features();
        let gpu = &self.gpu;
        let group = (layer.is_training() && layer.process_group().world_size() > 1)
            .then(|| layer.process_group().clone());
        let training = layer.is_training();
        let tracked = m.tracks_running_stats();
        let eps = m.eps() as Real;
        let local = (|| {
            if self.shape.get(1) != Some(&c)
                || self.tokens.is_some()
                || !eps.is_finite()
                || eps <= 0.
            {
                return Err(invalid(
                    "sync_batch_norm expects floating N,C,... with matching channels and positive epsilon",
                ));
            }
            let next = if training && tracked {
                let n = m.num_batches_tracked.data_i64()?;
                if n.len() != 1 || n[0] < 0 {
                    return Err(invalid("invalid batch count"));
                }
                Some(
                    n[0].checked_add(1)
                        .ok_or_else(|| invalid("batch count overflow"))?,
                )
            } else {
                None
            };
            let view = |t: &Tensor| -> Result<Value> {
                if t.shape() != [c] {
                    return Err(invalid("invalid normalization channel shape"));
                }
                Value::upload(gpu, t)?.reshape(&[1, c, 1])
            };
            let params = m.parameters();
            let gamma = params.first().map(view).transpose()?;
            let beta = params.get(1).map(view).transpose()?;
            let n = self.shape[0];
            let x = self.reshape(&[n, c, self.numel() / n / c])?;
            if tracked
                && [&m.running_mean, &m.running_var]
                    .iter()
                    .any(|t| t.shape() != [c] || !t.is_leaf() || t.dtype() != DTYPE)
            {
                return Err(invalid("invalid SyncBatchNorm running buffers"));
            }
            Ok((next, gamma, beta, x))
        })();
        let (next, gamma, beta, x) = agree(
            group.as_ref(),
            &format!("gpu/syncbn/{DTYPE:?}/forward"),
            local,
        )?;
        let view = |t: &Tensor| Value::upload(gpu, t)?.reshape(&[1, c, 1]);
        let mut history = None;
        let (centered, variance, count) = if training || !tracked {
            let mut first = moments(&x)?.to_cpu()?.data();
            first.push((x.numel() / c) as f64);
            let mut mean = reduce(group.as_ref(), "gpu/syncbn/sums", first)?;
            let total = mean.pop().expect("channel count");
            if total <= 1. {
                return Err(invalid(
                    "SyncBatchNorm requires at least two global values per channel",
                ));
            }
            for v in &mut mean {
                *v /= total;
            }
            let centered = x.sub(&upload(gpu, &mean)?)?;
            let squares = moments(&centered.square()?)?.to_cpu()?.data();
            let squares = reduce(group.as_ref(), "gpu/syncbn/squares", squares)?;
            let var = upload(gpu, &squares.iter().map(|v| v / total).collect::<Vec<_>>())?;
            if let Some(step) = next {
                let factor = m.running_momentum().unwrap_or(1. / step as f64);
                let update = |t: &Tensor, v: &[f64], denom: f64| -> Vec<f64> {
                    t.data()
                        .iter()
                        .zip(v)
                        .map(|(old, new)| old * (1. - factor) + factor * new / denom)
                        .collect()
                };
                history = Some((
                    update(&m.running_mean, &mean, 1.),
                    update(&m.running_var, &squares, total - 1.),
                    step,
                ));
            }
            (centered, var, Some(total))
        } else {
            (x.sub(&view(&m.running_mean)?)?, view(&m.running_var)?, None)
        };
        let inverse = variance.affine(1., eps)?.rsqrt()?;
        let normalized = centered.mul(&inverse)?;
        let output = match (&gamma, &beta) {
            (Some(w), Some(b)) => normalized.mul(w)?.add(b)?,
            _ => normalized.clone(),
        }
        .reshape(self.shape())?;
        if let Some((mean, var, step)) = history {
            m.running_mean.assign(&mean)?;
            m.running_var.assign(&var)?;
            m.num_batches_tracked
                .assign_tensor(&Tensor::from_i64(vec![step], vec![])?)?;
        }
        Ok(SyncBatch {
            output,
            normalized,
            inverse,
            gamma,
            group,
            count,
        })
    }
}

impl SyncBatch<Value> {
    pub fn output(&self) -> &Value {
        &self.output
    }

    pub fn vjp(&self, grad: &Value) -> Result<SyncBatchGrad<Value>> {
        let gpu = &self.output.gpu;
        let valid = (|| {
            grad.check(gpu)?;
            if grad.tokens.is_some() || grad.shape != self.output.shape {
                return Err(invalid("SyncBatchNorm gradient shape mismatch"));
            }
            Ok(())
        })();
        agree(
            self.group.as_ref(),
            &format!("gpu/syncbn/{DTYPE:?}/vjp"),
            valid,
        )?;
        let z = &self.normalized;
        let d = grad.reshape(z.shape())?;
        let affine = if self.gamma.is_some() {
            Some((moments(&d.mul(z)?)?, moments(&d)?))
        } else {
            None
        };
        let mut dx = if let Some(gamma) = &self.gamma {
            d.mul(gamma)?
        } else {
            d
        };
        if let Some(count) = self.count {
            let c = z.shape[1];
            let sums = moments(&dx)?.concat(&moments(&dx.mul(z)?)?, 0)?.to_cpu()?;
            let mut total = reduce(self.group.as_ref(), "gpu/syncbn/grad", sums.data())?;
            for v in &mut total {
                *v /= count;
            }
            dx = dx
                .sub(&upload(gpu, &total[..c])?)?
                .sub(&z.mul(&upload(gpu, &total[c..])?)?)?;
        }
        let input = dx.mul(&self.inverse)?.reshape(grad.shape())?;
        Ok(SyncBatchGrad { input, affine })
    }
}
