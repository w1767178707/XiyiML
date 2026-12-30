use super::*;

/// Measurement of a representative forward and adjoint before training.
#[derive(Debug, Clone, Copy)]
pub struct SpikeCalibration {
    pub plan: SpikeNetworkPlan,
    /// Peak increase over the resident baseline, sampled at phase boundaries.
    /// Excludes arbitrary loss callbacks and optimizer-specific workspaces.
    pub sampled_peak_bytes: Option<u64>,
    pub attempts: usize,
    pub oom_retries: usize,
}

enum Probe {
    Fits(Option<u64>),
    OverBudget,
    OutOfMemory,
}

impl SpikeTrainer<'_, '_> {
    /// Probe without invoking the loss, advancing running statistics, or
    /// updating parameters. Reuses the result for this budget and step count.
    pub fn calibrate(&mut self, x: &GpuTensor, budget: u64) -> Result<SpikeCalibration> {
        Ok(Self::calibrate_replicas(&mut [(self, x, budget)])?.remove(0))
    }

    /// Find a common chunk length across local replicas. Each budget is for
    /// additional memory over that replica's existing device allocations.
    /// Publish plans only if every device accepts the same partition.
    pub fn calibrate_replicas(
        replicas: &mut [(&mut Self, &GpuTensor, u64)],
    ) -> Result<Vec<SpikeCalibration>> {
        let dims = replicas
            .iter()
            .map(|(t, x, _)| t.dimensions(x))
            .collect::<Result<Vec<_>>>()?;
        let Some(&(steps, _)) = dims.first() else {
            return Err(invalid("expected at least one spike trainer"));
        };
        if dims.iter().any(|&(s, _)| s != steps) {
            return Err(invalid("spike replicas need the same sequence length"));
        }
        let results = choose(
            steps,
            replicas.len(),
            |i, chunk| {
                let (t, _, budget) = &replicas[i];
                let out = dims[i].1;
                let mut plan = t.profile.partition(steps, chunk, out);
                plan.unchunked_bytes = t.profile.partition(steps, steps, out).estimated_peak_bytes;
                (plan.estimated_peak_bytes <= *budget).then_some(plan)
            },
            |i, plan| {
                let (t, x, budget) = &replicas[i];
                t.try_partition(x, plan, *budget)
            },
        )?;
        for ((trainer, _, budget), report) in replicas.iter_mut().zip(&results) {
            trainer.calibrated = Some((*budget, report.plan));
        }
        Ok(results)
    }

    fn try_partition(&self, x: &GpuTensor, plan: SpikeNetworkPlan, budget: u64) -> Result<Probe> {
        let gpu = &self.model.gpu;
        gpu.synchronize()?;
        let before = gpu.memory_snapshot();
        let device = &gpu.0.device;
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let result = (|| {
            let (encoder, (peak, _keep)) = gpu.capture(|| {
                let mut tape = self.model.spike_tape()?;
                let part = x.narrow(self.profile.axis, 0, plan.chunk)?;
                let y = tape.forward_private(&part)?;
                let mut keep = Vec::new();
                if plan.chunks > 1 {
                    // Retain the assembled output, loss gradient and all
                    // boundaries just as in the chunked training loop.
                    let shape = self.profile.shape(plan.steps);
                    keep.push(gpu.allocate(&shape)?);
                    keep.push(gpu.allocate(&shape)?);
                    for _ in 1..plan.chunks {
                        for state in tape.voltages() {
                            keep.push(gpu.allocate(state.shape())?);
                        }
                    }
                }
                let forward = gpu.memory_snapshot();
                let terminal = tape
                    .voltages()
                    .iter()
                    .cloned()
                    .map(Some)
                    .collect::<Vec<_>>();
                let grad = tape.backward(&[&y], &terminal)?;
                let reverse = gpu.memory_snapshot();
                let peak = before.zip(forward).zip(reverse).map(|((base, a), b)| {
                    a.allocated_bytes
                        .max(b.allocated_bytes)
                        .saturating_sub(base.allocated_bytes)
                });
                Ok((peak, (keep, grad)))
            })?;
            if peak.is_some_and(|n| n > budget) {
                return Ok(Probe::OverBudget);
            }
            gpu.submit(encoder);
            gpu.synchronize()?;
            Ok(Probe::Fits(peak))
        })();
        let exhausted = pollster::block_on(oom.pop());
        let error = pollster::block_on(validation.pop());
        if exhausted.is_some() {
            return Ok(Probe::OutOfMemory);
        }
        if let Some(error) = error {
            return Err(backend(error));
        }
        result
    }
}

// Only probe a candidate when the logical estimates fit every replica. A
// rejected trial never publishes a partial plan or advances training state.
fn choose(
    steps: usize,
    replicas: usize,
    estimate: impl Fn(usize, usize) -> Option<SpikeNetworkPlan>,
    mut probe: impl FnMut(usize, SpikeNetworkPlan) -> Result<Probe>,
) -> Result<Vec<SpikeCalibration>> {
    let mut attempts = 0;
    let mut oom_retries = 0;
    let mut results = Vec::with_capacity(replicas);
    'candidate: for chunk in candidates(steps) {
        results.clear();
        for i in 0..replicas {
            let Some(plan) = estimate(i, chunk) else {
                continue 'candidate;
            };
            results.push(SpikeCalibration {
                plan,
                sampled_peak_bytes: None,
                attempts: attempts + 1,
                oom_retries,
            });
        }
        attempts += 1;
        for (i, report) in results.iter_mut().enumerate() {
            match probe(i, report.plan)? {
                Probe::Fits(bytes) => report.sampled_peak_bytes = bytes,
                Probe::OverBudget => continue 'candidate,
                Probe::OutOfMemory => {
                    oom_retries += 1;
                    continue 'candidate;
                }
            }
        }
        return Ok(results);
    }
    Err(invalid(format!(
        "no common spike training partition fits the budgets ({attempts} probes, {oom_retries} allocation failures)"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retries_oom_and_high_measurements_but_preserves_other_errors() -> Result<()> {
        let p = Profile {
            axis: 0,
            input: vec![1, 3],
            output: vec![1, 3],
            mean: false,
            nodes: 1,
            activations: 12,
            gradients: 12,
            fixed: 0,
            state: 12,
            parameters: 4,
        };
        let estimate = |_, chunk| Some(p.partition(12, chunk, 144));
        let result = choose(12, 2, estimate, |i, plan| {
            Ok(match (i, plan.chunk) {
                (1, 12) => Probe::OutOfMemory,
                (0, 6) => Probe::OverBudget,
                _ => Probe::Fits(Some(400)),
            })
        })?;
        assert_eq!(result.len(), 2);
        for report in result {
            assert_eq!(
                (report.attempts, report.oom_retries, report.plan.chunk),
                (3, 1, 4)
            );
        }
        assert!(choose(12, 2, estimate, |_, _| Ok(Probe::OutOfMemory)).is_err());
        let mut calls = 0;
        assert!(
            choose(12, 2, estimate, |_, _| {
                calls += 1;
                Err(invalid("bad shape"))
            })
            .is_err()
        );
        assert_eq!(calls, 1);
        Ok(())
    }
}
