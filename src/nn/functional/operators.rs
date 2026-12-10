pub use crate::nn::interpolate as upsample;
use crate::nn::{self, Module, PoolConfig};
use crate::{Error, Result, Tensor};

pub fn upsample_nearest(input: &Tensor, output_size: &[usize]) -> Result<Tensor> {
    nn::interpolate(input, output_size, nn::InterpolationMode::Nearest, false)
}

pub fn upsample_bilinear(input: &Tensor, output_size: [usize; 2]) -> Result<Tensor> {
    nn::interpolate(input, &output_size, nn::InterpolationMode::Bilinear, true)
}

macro_rules! unary {
    ($name:ident, $layer:expr) => {
        pub fn $name(input: &Tensor) -> Result<Tensor> {
            ($layer).forward(input)
        }
    };
}
unary!(relu, nn::Relu);
unary!(relu6, nn::Relu6);
unary!(hardswish, nn::Hardswish);
unary!(hardsigmoid, nn::Hardsigmoid);
unary!(logsigmoid, nn::LogSigmoid);
unary!(sigmoid, nn::Sigmoid);
unary!(selu, nn::Selu);
unary!(mish, nn::Mish);
unary!(silu, nn::Silu);
unary!(tanh, nn::Tanh);
pub fn gelu(input: &Tensor) -> Result<Tensor> {
    input.gelu()
}
pub fn hardtanh(input: &Tensor, min: f64, max: f64) -> Result<Tensor> {
    nn::Hardtanh { min, max }.forward(input)
}
pub fn elu(input: &Tensor, alpha: f64) -> Result<Tensor> {
    input.elu(alpha)
}
pub fn leaky_relu(input: &Tensor, slope: f64) -> Result<Tensor> {
    input.leaky_relu(slope)
}
pub fn softplus(input: &Tensor, beta: f64, threshold: f64) -> Result<Tensor> {
    input.softplus(beta, threshold)
}
pub fn glu(input: &Tensor, dim: isize) -> Result<Tensor> {
    nn::Glu { axis: dim }.forward(input)
}
pub fn softmax(input: &Tensor, dim: isize) -> Result<Tensor> {
    input.softmax_dim(dim)
}
pub fn log_softmax(input: &Tensor, dim: isize) -> Result<Tensor> {
    input.log_softmax_dim(dim)
}
pub fn local_response_norm(
    input: &Tensor,
    size: usize,
    alpha: f64,
    beta: f64,
    k: f64,
) -> Result<Tensor> {
    nn::LocalResponseNorm::new(size, alpha, beta, k)?.forward(input)
}
pub fn pixel_shuffle(input: &Tensor, factor: usize) -> Result<Tensor> {
    nn::PixelShuffle::new(factor)?.forward(input)
}
pub fn pixel_unshuffle(input: &Tensor, factor: usize) -> Result<Tensor> {
    nn::PixelUnshuffle::new(factor)?.forward(input)
}
pub fn fold(input: &Tensor, options: nn::Fold) -> Result<Tensor> {
    options.forward(input)
}
pub fn unfold(input: &Tensor, options: nn::Unfold) -> Result<Tensor> {
    options.forward(input)
}

fn batched(x: &Tensor, dim: usize, f: impl FnOnce(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
    match x.ndim() {
        n if n == dim + 2 => f(x),
        n if n == dim + 1 => f(&x.unsqueeze(0)?)?.squeeze(Some(0)),
        _ => Err(Error::InvalidShape(
            "pooling expects channel-first input with optional batch".into(),
        )),
    }
}
fn validate_pool_dim(config: &PoolConfig, d: usize) -> Result<()> {
    if config.kernel_size.len() == d {
        Ok(())
    } else {
        Err(Error::InvalidShape("pooling kernel rank mismatch".into()))
    }
}
macro_rules! pool {
    ($d:literal,$avg:ident,$max:ident,$unpool:ident,$lp:ident,$avg_adapt:ident,$max_adapt:ident) => {
        pub fn $avg(input: &Tensor, config: PoolConfig) -> Result<Tensor> {
            validate_pool_dim(&config, $d)?;
            batched(input, $d, |x| nn::PoolNd::avg(config)?.forward(x))
        }
        pub fn $max(input: &Tensor, config: PoolConfig) -> Result<Tensor> {
            validate_pool_dim(&config, $d)?;
            batched(input, $d, |x| nn::PoolNd::max(config)?.forward(x))
        }
        pub fn $unpool(
            input: &Tensor,
            indices: &Tensor,
            config: PoolConfig,
            output_size: Option<&[usize]>,
        ) -> Result<Tensor> {
            validate_pool_dim(&config, $d)?;
            nn::MaxUnpoolNd::new(config)?.forward_with_index_tensor(input, indices, output_size)
        }
        pub fn $lp(input: &Tensor, p: f64, config: PoolConfig) -> Result<Tensor> {
            validate_pool_dim(&config, $d)?;
            batched(input, $d, |x| nn::LpPoolNd::new(p, config)?.forward(x))
        }
        pub fn $avg_adapt(input: &Tensor, size: [usize; $d]) -> Result<Tensor> {
            batched(input, $d, |x| {
                nn::AdaptivePoolNd::new(size, false)?.forward(x)
            })
        }
        pub fn $max_adapt(input: &Tensor, size: [usize; $d]) -> Result<Tensor> {
            batched(input, $d, |x| {
                nn::AdaptivePoolNd::new(size, true)?.forward(x)
            })
        }
    };
}
pool!(
    1,
    avg_pool1d,
    max_pool1d,
    max_unpool1d,
    lp_pool1d,
    adaptive_avg_pool1d,
    adaptive_max_pool1d
);
pool!(
    2,
    avg_pool2d,
    max_pool2d,
    max_unpool2d,
    lp_pool2d,
    adaptive_avg_pool2d,
    adaptive_max_pool2d
);
pool!(
    3,
    avg_pool3d,
    max_pool3d,
    max_unpool3d,
    lp_pool3d,
    adaptive_avg_pool3d,
    adaptive_max_pool3d
);
