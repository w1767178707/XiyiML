//! Complex convolutions represented by pairs of differentiable real tensors.
use super::{ConvOptions, ConvTransposeOptions};
use crate::{Error, Result, Tensor, fft::ComplexTensor};

/// Time-major 1D convolution. Layouts are [time, batch, channels] for
/// activations and [width, input channels, output channels] for weights.
pub fn conv_tbc(input: &Tensor, weight: &Tensor, bias: &Tensor, padding: usize) -> Result<Tensor> {
    if input.ndim() != 3 || weight.ndim() != 3 {
        return Err(Error::InvalidShape(
            "conv_tbc expects rank-3 input and weight".into(),
        ));
    }
    super::conv1d(
        &input.permute(&[1, 2, 0])?,
        &weight.permute(&[2, 1, 0])?,
        Some(bias),
        ConvOptions {
            padding: [padding],
            ..Default::default()
        },
    )?
    .permute(&[2, 0, 1])
}

// Gauss' three-product identity. Include both biases in the third product
// so that only the imaginary bias remains after subtracting the first two.
fn complex(
    x: &ComplexTensor,
    w: &ComplexTensor,
    bias: Option<&ComplexTensor>,
    conv: impl Fn(&Tensor, &Tensor, Option<&Tensor>) -> Result<Tensor>,
) -> Result<ComplexTensor> {
    let real_product = conv(x.real(), w.real(), bias.map(ComplexTensor::real))?;
    let imag_product = conv(x.imag(), w.imag(), None)?;
    let sum_bias = bias.map(|b| b.real().add(b.imag())).transpose()?;
    let mixed = conv(
        &x.real().add(x.imag())?,
        &w.real().add(w.imag())?,
        sum_bias.as_ref(),
    )?;
    ComplexTensor::new(
        real_product.sub(&imag_product)?,
        mixed.sub(&real_product)?.sub(&imag_product)?,
    )
}

macro_rules! complex_convolution {
    ($name:ident,$real:ident,$options:ty) => {
        /// Complex convolution with independent gradients for real and imaginary components.
        pub fn $name(
            input: &ComplexTensor,
            weight: &ComplexTensor,
            bias: Option<&ComplexTensor>,
            options: $options,
        ) -> Result<ComplexTensor> {
            complex(input, weight, bias, |x, w, b| {
                super::$real(x, w, b, options)
            })
        }
    };
}
complex_convolution!(complex_conv1d, conv1d, ConvOptions<1>);
complex_convolution!(complex_conv2d, conv2d, ConvOptions<2>);
complex_convolution!(complex_conv3d, conv3d, ConvOptions<3>);
complex_convolution!(
    complex_conv_transpose1d,
    conv_transpose1d,
    ConvTransposeOptions<1>
);
complex_convolution!(
    complex_conv_transpose2d,
    conv_transpose2d,
    ConvTransposeOptions<2>
);
complex_convolution!(
    complex_conv_transpose3d,
    conv_transpose3d,
    ConvTransposeOptions<3>
);
