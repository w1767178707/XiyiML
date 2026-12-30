use super::{CpuProcessGroup, Result, Tensor, invalid};
use std::collections::BTreeMap;

/// Loss entries hold either a scalar or `[sum,count]`. Empty local counts are
/// permitted when a padded rank owns no valid tokens.
#[derive(Debug, Clone, Default)]
pub struct LossTotals(BTreeMap<String, [f64; 2]>);
impl LossTotals {
    pub fn update(&mut self, name: &str, value: &Tensor) -> Result<()> {
        match value.data()[..] {
            [sum] => self.add(name, sum, 1.),
            [sum, count] => self.add(name, sum, count),
            _ => Err(invalid("a loss must have one or two elements")),
        }
    }
    pub fn add(&mut self, name: &str, sum: f64, count: f64) -> Result<()> {
        let prev = self.0.get(name).copied().unwrap_or_default();
        let next = [prev[0] + sum, prev[1] + count];
        if name.is_empty()
            || count < 0.
            || (count == 0. && sum != 0.)
            || !next.iter().all(|n| n.is_finite())
        {
            return Err(invalid("invalid metric name, sum or count"));
        }
        self.0.insert(name.to_string(), next);
        Ok(())
    }
    pub fn get(&self, name: &str) -> Option<[f64; 2]> {
        self.0.get(name).copied()
    }

    /// Aggregate counts before taking means. All ranks register identical keys.
    pub fn reduce(&self, group: &CpuProcessGroup) -> Result<Self> {
        let keys = self.0.keys().collect::<Vec<_>>();
        let data = self.0.values().flatten().copied().collect::<Vec<_>>();
        let result = group.all_reduce_sum_tagged(&format!("loss/{keys:?}"), &data)?;
        let mut out = Self::default();
        for (key, [sum, count]) in keys.into_iter().zip(result.as_chunks::<2>().0) {
            out.add(key, *sum, *count)?;
        }
        Ok(out)
    }
    pub fn means(&self) -> Result<BTreeMap<String, f64>> {
        self.0
            .iter()
            .map(|(name, [sum, count])| {
                if *count <= 0. {
                    return Err(invalid("global metric counts must be positive"));
                }
                Ok((name.clone(), sum / count))
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LanguageMetrics {
    pub loss: f64,
    pub perplexity: f64,
    pub valid_tokens: usize,
}
/// Compute global token-weighted metrics for padded batches. Labels at masked
/// positions are ignored and may contain invalid class indices.
pub fn language_metrics(
    logits: &Tensor,
    labels: &[usize],
    valid: &[bool],
    group: Option<&CpuProcessGroup>,
) -> Result<LanguageMetrics> {
    crate::no_grad(|| token_loss(logits, labels, valid, group).map(|(_, metrics)| metrics))
}

/// Return the local differentiable mean and global metrics from one loss pass.
pub(super) fn token_loss(
    logits: &Tensor,
    labels: &[usize],
    valid: &[bool],
    group: Option<&CpuProcessGroup>,
) -> Result<(Option<Tensor>, LanguageMetrics)> {
    let local = (|| {
        let shape = logits.shape();
        if shape.len() < 2
            || logits.numel() == 0
            || !logits.dtype().is_floating()
            || labels.len() != valid.len()
            || shape[..shape.len() - 1].iter().product::<usize>() != labels.len()
        {
            return Err(invalid(
                "expected [...,vocabulary] logits and matching labels/mask",
            ));
        }
        let vocab = shape[shape.len() - 1];
        let mut targets = Vec::new();
        let mut indices = Vec::new();
        for (i, (&target, &keep)) in labels.iter().zip(valid).enumerate() {
            if keep {
                targets.push(target);
                indices.push(i);
            }
        }
        if targets.is_empty() {
            return Ok((None, [0., 0.]));
        }
        let rows = logits.reshape(&[labels.len(), vocab])?;
        let rows = if labels.len() == targets.len() {
            rows
        } else {
            rows.index_select(0, &indices)?
        };
        let n = targets.len() as f64;
        let loss = crate::loss::cross_entropy(&rows, &targets)?;
        let value = loss.item()?;
        if !value.is_finite() {
            return Err(invalid("nonfinite token loss"));
        }
        Ok((Some(loss), [value * n, n]))
    })();
    let (local_loss, local) = super::synchronized(group, "language/validate", local)?;
    let (sum, count) = if let Some(g) = group {
        let all = g.all_reduce_sum_tagged("language/metrics", &local)?;
        (all[0], all[1])
    } else {
        let [sum, n] = local;
        (sum, n)
    };
    if count <= 0. {
        return Err(invalid("no valid tokens"));
    }
    let loss = sum / count;
    Ok((
        local_loss,
        LanguageMetrics {
            loss,
            perplexity: loss.exp(),
            valid_tokens: count as usize,
        },
    ))
}
