use super::*;

#[derive(Debug)]
pub struct GaussianTuning {
    pub mu: Tensor,
    pub sigma2: Tensor,
    pub duration: f64,
}
impl GaussianTuning {
    pub fn new(minimum: &Tensor, maximum: &Tensor, units: usize, duration: f64) -> Result<Self> {
        let dtype = minimum.dtype();
        let n = minimum.numel();
        if units <= 2
            || n == 0
            || minimum.ndim() != 1
            || maximum.shape() != [n]
            || !matches!(dtype, DType::F32 | DType::F64)
            || maximum.dtype() != dtype
            || !valid(super::super::storage_scalar(duration, dtype))
        {
            return Err(invalid(
                "invalid Gaussian tuning ranges, duration or unit count",
            ));
        }
        let size = checked(&[n, units])?;
        let mut mu = Vec::with_capacity(size);
        let mut variance = Vec::with_capacity(size);
        let cast = |x| super::super::storage_scalar(x, dtype);
        for (a, b) in minimum.data().into_iter().zip(maximum.data()) {
            let width = cast(b - a);
            let v = cast(cast(width / (1.5 * (units - 2) as f64)).powi(2));
            if !valid(width) || !valid(v) {
                return Err(invalid("empty or unrepresentable tuning range"));
            }
            for j in 0..units {
                let shift = cast(cast((2. * j as f64 - 1.) * width) / (2. * (units - 2) as f64));
                mu.push(cast(a + shift));
                variance.push(v);
            }
        }
        finite(dtype, &mu)?;
        Ok(Self {
            mu: Tensor::new_with_dtype(mu, [n, units], dtype)?,
            sigma2: Tensor::new_with_dtype(variance, [n, units], dtype)?,
            duration,
        })
    }
    fn run(&self, x: &Tensor, mu: &Tensor, sigma2: &Tensor) -> Result<Tensor> {
        let s = x.shape();
        let dtype = x.dtype();
        let endpoint = super::super::storage_scalar(self.duration, dtype);
        if s.len() != 3
            || mu.ndim() != 2
            || s[1] != mu.shape()[0]
            || mu.shape() != sigma2.shape()
            || dtype != mu.dtype()
            || sigma2.dtype() != dtype
            || !matches!(dtype, DType::F32 | DType::F64)
            || !valid(endpoint)
            || sigma2.data().into_iter().any(|v| !valid(v))
        {
            return Err(invalid("invalid Gaussian tuning input or buffers"));
        }
        finite(dtype, &x.data())?;
        finite(dtype, &mu.data())?;
        let width = checked(&[s[1], s[2], mu.shape()[1]])?;
        let distance = x
            .unsqueeze(-1)?
            .sub(&mu.unsqueeze(1)?)?
            .div(&sigma2.sqrt()?.unsqueeze(1)?)?;
        let min = if dtype == DType::F32 {
            f64::from(f32::from_bits(1))
        } else {
            f64::from_bits(1)
        };
        let limit = (-2. * min.ln()).sqrt();
        let response = distance
            .clamp(-limit, limit)?
            .square()?
            .scale(-0.5)?
            .exp()?;
        let t = response
            .neg()?
            .add_scalar(1.)?
            .scale(endpoint)?
            .reshape(&[s[0], width])?;
        t.masked_fill(&t.ge(&Tensor::full(&[], endpoint, dtype)?)?, f64::INFINITY)
    }
    pub fn encode(&self, x: &Tensor) -> Result<SpikeBatch> {
        SpikeBatch::from_dense(&self.forward(x)?)
    }
}
impl Module for GaussianTuning {
    fn parameters(&self) -> Vec<Tensor> {
        vec![]
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        vec![
            ("mu".into(), self.mu.clone()),
            ("sigma2".into(), self.sigma2.clone()),
        ]
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.run(x, &self.mu, &self.sigma2)
    }
    fn forward_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
        self.run(x, s.get("mu")?, s.get("sigma2")?)
    }
}

fn parameter(shape: &[usize], dtype: DType, rng: &mut Rng) -> Result<Tensor> {
    if shape.contains(&0) || !matches!(dtype, DType::F32 | DType::F64) {
        return Err(invalid("invalid timing parameter shape or dtype"));
    }
    checked(shape)?;
    let w = Tensor::full(shape, 0., dtype)?;
    nn::init::normal(&w, 0., 0.001, rng)?;
    w.set_requires_grad(true)?;
    Ok(w)
}
macro_rules! module {
    ($layer:ident) => {
        impl Module for $layer {
            fn forward(&self, x: &Tensor) -> Result<Tensor> {
                self.dense(x, &self.weight)
            }
            fn forward_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
                self.dense(x, s.get("weight")?)
            }
            fn parameters(&self) -> Vec<Tensor> {
                vec![self.weight.clone()]
            }
            fn named_parameters(&self) -> Vec<(String, Tensor)> {
                vec![("weight".into(), self.weight.clone())]
            }
        }
    };
}
macro_rules! timing_layer {
    ($layer:ident,$cfg:ident,$f:ident,$out:ty,$convert:expr) => {
        #[derive(Debug)]
        pub struct $layer {
            pub weight: Tensor,
            pub config: $cfg,
        }
        impl $layer {
            pub fn new(
                input: usize,
                out: usize,
                config: $cfg,
                dtype: DType,
                rng: &mut Rng,
            ) -> Result<Self> {
                config.validate()?;
                Ok(Self {
                    weight: parameter(&[out, input], dtype, rng)?,
                    config,
                })
            }
            pub fn events(&self, x: &SpikeBatch) -> Result<$out> {
                $f(x, &self.weight, self.config)
            }
            fn dense(&self, x: &Tensor, w: &Tensor) -> Result<Tensor> {
                if x.ndim() != 2 || w.ndim() != 2 || x.shape()[1] != w.shape()[1] {
                    return Err(invalid("timing feature mismatch"));
                }
                let y = $f(&SpikeBatch::from_dense(x)?, w, self.config)?;
                ($convert)(y, w.shape()[0])
            }
        }
        module!($layer);
    };
}
timing_layer!(
    Tempotron,
    TempotronConfig,
    tempotron,
    TempotronOutput,
    |v: TempotronOutput, _| Ok(v.maximum)
);
timing_layer!(Srm, SrmConfig, srm, SpikeBatch, |v: SpikeBatch, n| v
    .first_times(n));
timing_layer!(
    CubicSrm,
    CubicConfig,
    cubic_srm,
    SpikeBatch,
    |v: SpikeBatch, n| v.first_times(n)
);

#[derive(Debug)]
pub struct CubicConv2d {
    pub weight: Tensor,
    pub config: CubicConfig,
    pub stride: usize,
    pub padding: usize,
}
impl CubicConv2d {
    pub fn new(
        input: usize,
        out: usize,
        kernel: usize,
        config: CubicConfig,
        rng: &mut Rng,
    ) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            weight: parameter(&[out, input, kernel, kernel], DType::F32, rng)?,
            config,
            stride: 1,
            padding: 0,
        })
    }
    pub fn events(&self, x: &SpikeBatch, size: [usize; 2]) -> Result<SpikeBatch> {
        cubic_conv2d(
            x,
            &self.weight,
            size,
            self.stride,
            self.padding,
            self.config,
        )
    }
    fn dense(&self, x: &Tensor, w: &Tensor) -> Result<Tensor> {
        let [b, c, h, width] = *x
            .shape()
            .as_array::<4>()
            .ok_or_else(|| invalid("expected NCHW event times"))?;
        if w.ndim() != 4 || w.shape()[1] != c {
            return Err(invalid("timing convolution channel mismatch"));
        }
        let batch = SpikeBatch::from_dense(&x.reshape(&[b, checked(&[c, h, width])?])?)?;
        let y = cubic_conv2d(
            &batch,
            w,
            [h, width],
            self.stride,
            self.padding,
            self.config,
        )?;
        let dim = |v| (v + 2 * self.padding - w.shape()[2]) / self.stride + 1;
        let os = [b, w.shape()[0], dim(h), dim(width)];
        y.first_times(checked(&os[1..])?)?.reshape(&os)
    }
}
module!(CubicConv2d);
