use super::super::super::{QcfsStatistics, SignedQcfsSequenceEncoder};
use super::{Qwen2, Qwen2Encoding, invalid, next_id, validate};
use crate::{Result, Tensor, no_grad, random::Rng};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BinaryHeap},
};

#[derive(Debug, Clone, Copy)]
pub struct Qwen2CalibrationConfig {
    pub time_steps: usize,
    pub levels: usize,
    pub quantile: f64,
    pub reservoir_size: usize,
    pub seed: u64,
}
impl Default for Qwen2CalibrationConfig {
    fn default() -> Self {
        Self {
            time_steps: 32,
            levels: 16,
            quantile: 1.,
            reservoir_size: 4096,
            seed: 20260719,
        }
    }
}
impl Qwen2CalibrationConfig {
    fn validate(self) -> Result<()> {
        if self.time_steps == 0
            || self.levels == 0
            || self.levels > self.time_steps
            || self.reservoir_size == 0
            || !(self.quantile > 0. && self.quantile <= 1.)
        {
            return Err(invalid("invalid calibration settings"));
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct Qwen2Calibration {
    pub(super) id: usize,
    pub(super) widths: Vec<usize>,
    pub(super) encoders: Vec<SignedQcfsSequenceEncoder>,
    config: Qwen2CalibrationConfig,
    valid_tokens: usize,
}
fn name(i: usize) -> String {
    if i == 0 {
        "input".into()
    } else {
        format!(
            "layer.{}.{}",
            (i - 1) / 4,
            ["query", "key", "value", "mlp"][(i - 1) % 4]
        )
    }
}
impl Qwen2Calibration {
    pub fn valid_tokens(&self) -> usize {
        self.valid_tokens
    }
    pub fn config(&self) -> Qwen2CalibrationConfig {
        self.config
    }
    pub fn scales(&self) -> BTreeMap<String, Tensor> {
        self.encoders
            .iter()
            .enumerate()
            .map(|(i, e)| (name(i), e.scale.copy()))
            .collect()
    }
    pub fn statistics(&self) -> BTreeMap<String, QcfsStatistics> {
        self.encoders
            .iter()
            .enumerate()
            .filter_map(|(i, e)| Some((name(i), e.statistics()?)))
            .collect()
    }
}

struct Observer {
    rows: Vec<Vec<f64>>,
    priorities: BinaryHeap<Reverse<(u64, usize)>>,
    rng: Rng,
}
impl Observer {
    fn update(&mut self, x: &Tensor, mask: &Tensor, c: Qwen2CalibrationConfig) -> Result<()> {
        validate(x)?;
        let [1, b, n, d] = x.shape()[..] else {
            return Err(invalid("expected one calibration frame"));
        };
        if mask.shape() != [b, n] {
            return Err(invalid("calibration mask mismatch"));
        }
        let data = x.data();
        for (keep, values) in mask.data_bool()?.into_iter().zip(data.chunks_exact(d)) {
            if !keep {
                continue;
            }
            if c.quantile == 1. {
                if self.rows.is_empty() {
                    self.rows.push(vec![0.; d])
                }
                for (v, &x) in self.rows[0].iter_mut().zip(values) {
                    *v = v.max(x.abs())
                }
            } else {
                let key = self.rng.next_u64();
                let index = if self.rows.len() < c.reservoir_size {
                    self.rows.push(vec![0.; d]);
                    self.rows.len() - 1
                } else {
                    let Some(&Reverse((k, i))) = self.priorities.peek() else {
                        return Err(invalid("empty calibration reservoir"));
                    };
                    if key <= k {
                        continue;
                    }
                    self.priorities.pop();
                    i
                };
                self.priorities.push(Reverse((key, index)));
                for (v, x) in self.rows[index].iter_mut().zip(values) {
                    *v = x.abs()
                }
            }
        }
        Ok(())
    }
    fn scale(&self, c: Qwen2CalibrationConfig) -> Result<Tensor> {
        let width = self
            .rows
            .first()
            .ok_or_else(|| invalid("empty calibration"))?
            .len();
        let mut out = Vec::with_capacity(width);
        let mut column = Vec::with_capacity(self.rows.len());
        let p = (self.rows.len() - 1) as f64 * c.quantile;
        let a = p.floor() as usize;
        let b = p.ceil() as usize;
        for i in 0..width {
            column.clear();
            column.extend(self.rows.iter().map(|v| v[i]));
            column.sort_unstable_by(f64::total_cmp);
            let bound = column[a] + p.fract() * (column[b] - column[a]);
            out.push(bound.max(1e-6) / c.levels as f64);
        }
        Tensor::new(out, [width])
    }
}
impl Qwen2 {
    pub(super) fn widths(&self) -> Vec<usize> {
        let c = self.cfg;
        let kv = c.hidden_size / c.heads * c.kv_heads;
        let mut widths = vec![c.hidden_size];
        for _ in 0..c.layers {
            widths.extend([c.hidden_size, kv, kv, c.intermediate_size]);
        }
        widths
    }
    pub fn calibration_from_scales(
        &self,
        config: Qwen2CalibrationConfig,
        scales: &BTreeMap<String, Tensor>,
        valid_tokens: usize,
    ) -> Result<Qwen2Calibration> {
        config.validate()?;
        let widths = self.widths();
        if widths.len() != scales.len() {
            return Err(invalid("Qwen2 scale count mismatch"));
        }
        let mut encoders = Vec::new();
        for (i, &d) in widths.iter().enumerate() {
            let value = scales
                .get(&name(i))
                .ok_or_else(|| invalid("missing Qwen2 scale"))?;
            if value.shape() != [d] {
                return Err(invalid("Qwen2 scale width mismatch"));
            }
            encoders.push(SignedQcfsSequenceEncoder::new(
                value,
                config.time_steps,
                -1,
            )?);
        }
        Ok(Qwen2Calibration {
            id: next_id(),
            widths,
            encoders,
            config,
            valid_tokens,
        })
    }
    pub fn calibrate<'a>(
        &self,
        batches: impl IntoIterator<Item = (&'a Tensor, Option<&'a Tensor>)>,
        config: Qwen2CalibrationConfig,
    ) -> Result<Qwen2Calibration> {
        config.validate()?;
        no_grad(|| {
            let mut observers: Vec<_> = self
                .widths()
                .iter()
                .map(|_| Observer {
                    rows: Vec::new(),
                    priorities: BinaryHeap::new(),
                    rng: Rng::new(config.seed),
                })
                .collect();
            let mut count = 0usize;
            for (ids, mask) in batches {
                self.execute(ids, mask, Qwen2Encoding::ExactTd, None, |i, x, m| {
                    if i == 0 {
                        count = count
                            .checked_add(m.data_bool()?.iter().filter(|&&k| k).count())
                            .ok_or_else(|| invalid("token count overflow"))?;
                    }
                    observers[i].update(x, m, config)
                })?;
            }
            let mut scales = BTreeMap::new();
            for (i, o) in observers.into_iter().enumerate() {
                scales.insert(name(i), o.scale(config)?);
            }
            self.calibration_from_scales(config, &scales, count)
        })
    }
}
