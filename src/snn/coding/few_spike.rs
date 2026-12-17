use super::invalid;
use crate::snn::{Surrogate, storage_scalar};
use crate::{Result, Tensor, func::FunctionalState, is_grad_enabled, nn::Module};

/// Threshold, subtractive reset and emitted amplitude for every decoding stage.
#[derive(Debug, Clone)]
pub struct FewSpikeTable {
    theta: Vec<f64>,
    h: Vec<f64>,
    d: Vec<f64>,
}
impl FewSpikeTable {
    pub fn new(
        theta: impl Into<Vec<f64>>,
        h: impl Into<Vec<f64>>,
        d: impl Into<Vec<f64>>,
    ) -> Result<Self> {
        let (theta, h, d) = (theta.into(), h.into(), d.into());
        if theta.is_empty()
            || theta.len() != h.len()
            || theta.len() != d.len()
            || theta.iter().chain(&h).chain(&d).any(|v| !v.is_finite())
        {
            return Err(invalid());
        }
        Ok(Self { theta, h, d })
    }
    pub fn k(&self) -> usize {
        self.theta.len()
    }
}
#[derive(Debug)]
enum Routing {
    Plain,
    Regions(Tensor),
    Signed { split: f64, cap: Option<f64> },
}

#[derive(Debug)]
struct Decoder {
    routing: Routing,
    buffers: [Tensor; 3],
    surrogate: Surrogate,
    k: usize,
}
impl Decoder {
    fn new(tables: &[FewSpikeTable], routing: Routing) -> Result<Self> {
        let k = tables.first().ok_or_else(invalid)?.k();
        if tables.iter().any(|t| t.k() != k) {
            return Err(invalid());
        }
        let gather = |read: fn(&FewSpikeTable) -> &Vec<f64>| {
            let dims = if matches!(routing, Routing::Plain) {
                vec![k]
            } else {
                vec![tables.len(), k]
            };
            Tensor::new(tables.iter().flat_map(read).copied().collect(), dims)
        };
        let buffers = [gather(|t| &t.theta)?, gather(|t| &t.h)?, gather(|t| &t.d)?];
        Ok(Self {
            routing,
            buffers,
            k,
            surrogate: Surrogate::Sigmoid { alpha: 4. },
        })
    }
    fn names(&self) -> Vec<(String, Tensor)> {
        let mut out = vec![
            ("theta".into(), self.buffers[0].clone()),
            ("h".into(), self.buffers[1].clone()),
            ("d".into(), self.buffers[2].clone()),
        ];
        if let Routing::Regions(g) = &self.routing {
            out.push(("gate_thresholds".into(), g.clone()));
        }
        out
    }
    fn decode(
        &self,
        x: &Tensor,
        sequence: bool,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<Tensor> {
        if !x.dtype().is_floating()
            || x.numel() == 0
            || (sequence && x.shape().first() != Some(&self.k))
        {
            return Err(invalid());
        }
        let mut gate = if sequence {
            x.sum_dim(0, false)?
        } else {
            x.clone()
        };
        let dtype = gate.dtype();
        let round = |v| storage_scalar(v, dtype);
        let mut tables = vec![];
        for (name, t) in self.names() {
            let b = if let Some(s) = state {
                s.get(&name)?
            } else {
                &t
            };
            if b.shape() != t.shape() || !b.dtype().is_floating() || b.requires_grad() {
                return Err(invalid());
            }
            let rows = b.data().into_iter().map(round).collect::<Vec<_>>();
            if rows.iter().any(|v| !v.is_finite()) {
                return Err(invalid());
            }
            tables.push(rows);
        }
        let raw = gate.data();
        if raw.iter().any(|v| !v.is_finite()) {
            return Err(invalid());
        }
        let mut offset = vec![0; raw.len()];
        let mut sign = None;
        match self.routing {
            Routing::Plain => {}
            Routing::Regions(_) => {
                let boundaries = &tables[3];
                if boundaries.windows(2).any(|w| w[0] >= w[1]) {
                    return Err(invalid());
                }
                for (id, x) in offset.iter_mut().zip(&raw) {
                    *id = boundaries.partition_point(|v| v < x) * self.k;
                }
            }
            Routing::Signed { split, cap } => {
                if let Some(max) = cap {
                    // The CPU reference gives both saturation endpoints zero slope.
                    gate = crate::nn::Hardtanh {
                        min: -round(max),
                        max: round(max),
                    }
                    .forward(&gate)?;
                }
                let a = gate.data();
                for (id, x) in offset.iter_mut().zip(&a) {
                    *id = usize::from(x.abs() > round(split)) * self.k;
                }
                sign = Some(
                    a.into_iter()
                        .map(|v| if v == 0. { 0. } else { v.signum() })
                        .collect::<Vec<_>>(),
                );
                gate = gate.abs()?;
            }
        }
        let shape = gate.shape();
        let n = gate.numel();
        if !is_grad_enabled() || !gate.requires_grad() {
            let mut out = vec![0.; if sequence { n * self.k } else { n }];
            for (i, mut v) in gate.data().into_iter().enumerate() {
                for j in 0..self.k {
                    let b = offset[i] + j;
                    if v >= tables[0][b] {
                        v = round(v - tables[1][b]);
                        let slot = if sequence { j * n + i } else { i };
                        out[slot] = round(out[slot] + tables[2][b]);
                        if !v.is_finite() || !out[slot].is_finite() {
                            return Err(invalid());
                        }
                    }
                }
            }
            if let Some(s) = sign {
                for row in out.chunks_exact_mut(n) {
                    for (v, m) in row.iter_mut().zip(&s) {
                        *v *= m;
                    }
                }
            }
            let mut dims = shape;
            if sequence {
                dims.insert(0, self.k);
            }
            return Tensor::new_with_dtype(out, dims, dtype);
        }
        let mut v = gate;
        let mut values = Vec::new();
        let mut total = Tensor::full(&shape, 0., dtype)?;
        for j in 0..self.k {
            let coefficient = |row: usize| {
                Tensor::new_with_dtype(
                    offset.iter().map(|&i| tables[row][i + j]).collect(),
                    shape.clone(),
                    dtype,
                )
            };
            let z = self.surrogate.spike(&v.sub(&coefficient(0)?)?)?;
            let emitted = z.mul(&coefficient(2)?)?;
            if sequence {
                values.push(emitted);
            } else {
                total = total.add(&emitted)?;
            }
            v = v.sub(&z.mul(&coefficient(1)?)?)?;
        }
        let y = if sequence {
            Tensor::stack(&values, 0)?
        } else {
            total
        };
        if let Some(s) = sign {
            y.mul(&Tensor::new_with_dtype(s, shape, dtype)?)
        } else {
            Ok(y)
        }
    }
}

macro_rules! decoder {
    ($name:ident) => {
        #[derive(Debug)]
        pub struct $name(Decoder);
        impl $name {
            pub fn k(&self) -> usize {
                self.0.k
            }
            pub fn surrogate(&self) -> Surrogate {
                self.0.surrogate
            }
            pub fn with_surrogate(mut self, s: Surrogate) -> Result<Self> {
                s.validate()?;
                self.0.surrogate = s;
                Ok(self)
            }
            /// Decode a single activation and sum all K weighted spikes.
            pub fn single_step(&self, x: &Tensor) -> Result<Tensor> {
                self.0.decode(x, false, None)
            }
            /// Sum K input frames first, then emit K weighted spikes.
            pub fn multi_step(&self, x: &Tensor) -> Result<Tensor> {
                self.0.decode(x, true, None)
            }
        }
        impl Module for $name {
            fn forward(&self, x: &Tensor) -> Result<Tensor> {
                self.single_step(x)
            }
            fn parameters(&self) -> Vec<Tensor> {
                vec![]
            }
            fn named_buffers(&self) -> Vec<(String, Tensor)> {
                self.0.names()
            }
            fn forward_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
                self.0.decode(x, false, Some(s))
            }
        }
    };
}
decoder!(FewSpikeNode);
decoder!(HgNode);
decoder!(OutlierAwareThresholdNode);

impl FewSpikeNode {
    pub fn new(table: FewSpikeTable) -> Result<Self> {
        Ok(Self(Decoder::new(&[table], Routing::Plain)?))
    }
}
impl HgNode {
    pub fn new(tables: &[FewSpikeTable], thresholds: &[f64]) -> Result<Self> {
        if thresholds.len() + 1 != tables.len()
            || thresholds.iter().any(|x| !x.is_finite())
            || thresholds.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(invalid());
        }
        Ok(Self(Decoder::new(
            tables,
            Routing::Regions(Tensor::new(thresholds.to_vec(), [thresholds.len()])?),
        )?))
    }
}
impl OutlierAwareThresholdNode {
    /// Magnitude threshold for the second table and optional saturation limit.
    pub fn outlier_bounds(&self) -> (f64, Option<f64>) {
        let Routing::Signed { split, cap } = self.0.routing else {
            unreachable!("outlier-aware nodes always use signed routing")
        };
        (split, cap)
    }

    pub fn new(
        table: FewSpikeTable,
        outlier: FewSpikeTable,
        split: f64,
        cap: Option<f64>,
    ) -> Result<Self> {
        if !split.is_finite()
            || split < 0.
            || cap.is_some_and(|c| !c.is_finite() || c <= 0. || c < split)
        {
            return Err(invalid());
        }
        Ok(Self(Decoder::new(
            &[table, outlier],
            Routing::Signed { split, cap },
        )?))
    }
}
