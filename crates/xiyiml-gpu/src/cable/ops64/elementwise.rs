//! Resident operations use the same value and derivative kernels as the F64 tape.
use super::*;
use crate::{Activation, Activation64};
use std::f64::consts::{LN_2, LOG2_E, LOG10_E};

impl Activation64 {
    pub(super) fn coefficients(self) -> Result<(usize, f64, f64)> {
        use Activation::*;
        let (code, a, b) = match self {
            Relu => (0, 0., 0.),
            Sigmoid => (1, 0., 0.),
            Tanh => (2, 0., 0.),
            Silu => (3, 0., 0.),
            Gelu => (64, 0., 0.),
            GeluTanh => (65, 0., 0.),
            Relu6 => (66, 0., 6.),
            Hardtanh { min, max } if min < max => (66, min, max),
            Selu => (67, 0., 0.),
            Mish => (68, 0., 0.),
            Softsign => (69, 0., 0.),
            Tanhshrink => (70, 0., 0.),
            Hardsigmoid => (71, 0., 0.),
            Hardswish => (72, 0., 0.),
            LogSigmoid => (73, 0., 0.),
            Celu(alpha) if alpha > 0. => (74, alpha, 0.),
            Elu(alpha) => (75, alpha, 0.),
            LeakyRelu(slope) => (76, slope, 0.),
            Threshold { threshold, value } => (77, threshold, value),
            Hardshrink(l) if l >= 0. => (78, l, 0.),
            Softshrink(l) if l >= 0. => (78, l, l),
            Softplus { beta, threshold } if beta > 0. => (79, beta, threshold),
            _ => return Err(invalid("invalid F64 activation parameters")),
        };
        if !a.is_finite() || !b.is_finite() {
            return Err(invalid("non-finite activation parameters"));
        }
        Ok((code, a, b))
    }
}
macro_rules! unary {
    ($($name:ident:$code:literal $(,$a:expr,$b:expr)?);+ $(;)?) => {$(
        pub fn $name(&self)->Result<Self>{self.point($code,self,unary!(@value $($a)?),unary!(@value $($b)?))}
    )+};
    (@value $v:expr)=>{$v};
    (@value)=>{0.};
}
macro_rules! pairs {
    ($($name:ident, $vjp:ident:$code:literal);+ $(;)?)=>{$(
        pub fn $name(&self,rhs:&Self)->Result<Self>{rhs.check(&self.gpu)?;self.binary($code,rhs)}
        pub fn $vjp(&self,rhs:&Self,grad:&Self)->Result<(Self,Self)>{
            self.pair_vjp($code,rhs,grad)
        }
    )+};
}
impl V {
    pub fn activate(&self, op: Activation64) -> Result<Self> {
        let (code, a, b) = op.coefficients()?;
        self.point(code, self, a, b)
    }
    pub fn activation_vjp(&self, op: Activation64, grad: &Self) -> Result<Self> {
        self.match_grad(grad)?;
        let (code, a, b) = op.coefficients()?;
        if matches!(code, 1 | 2) {
            self.activate(op)?.point(code + 16, grad, a, b)
        } else {
            self.point(code + 16, grad, a, b)
        }
    }
    fn match_grad(&self, grad: &Self) -> Result<()> {
        grad.check(&self.gpu)?;
        if grad.shape() != self.shape() || grad.tokens.is_some() {
            return Err(invalid("invalid F64 elementwise gradient"));
        }
        Ok(())
    }
    pub fn clamp(&self, min: f64, max: f64) -> Result<Self> {
        if min.is_nan() || max.is_nan() {
            return Err(invalid("invalid clamp bounds"));
        }
        self.point(126, self, min.min(max), max)
    }
    pub fn powf(&self, p: f64) -> Result<Self> {
        if !p.is_finite() {
            return Err(invalid("expected finite exponent"));
        }
        self.point(127, self, p, 0.)
    }
    pub fn powf_vjp(&self, p: f64, grad: &Self) -> Result<Self> {
        self.match_grad(grad)?;
        if !p.is_finite() {
            return Err(invalid("expected finite exponent"));
        }
        self.point(143, grad, p, 0.)
    }
    pub fn permute(&self, axes: &[usize]) -> Result<Self> {
        self.permute64(axes)
    }
    pub fn flatten(&self, start: usize) -> Result<Self> {
        if start >= self.shape.len() {
            return Err(invalid("invalid flatten axis"));
        }
        let mut shape = self.shape[..start].to_vec();
        shape.push(self.shape[start..].iter().product());
        self.reshape(&shape)
    }
    fn pair_vjp(&self, code: usize, rhs: &Self, grad: &Self) -> Result<(Self, Self)> {
        rhs.check(&self.gpu)?;
        grad.check(&self.gpu)?;
        if grad.shape() != map::broadcast_params(0, self.shape(), rhs.shape())?.0 {
            return Err(invalid("pair gradient shape mismatch"));
        }
        self.gpu.segment(|| {
            Ok((
                self.point(code, rhs, 1., 0.)?
                    .mul(grad)?
                    .fold_to(self.shape())?,
                self.point(code, rhs, 2., 0.)?
                    .mul(grad)?
                    .fold_to(rhs.shape())?,
            ))
        })
    }
    pairs!(
        minimum,minimum_vjp:208;maximum,maximum_vjp:209;
        logaddexp,logaddexp_vjp:210;logaddexp2,logaddexp2_vjp:211;
        hypot,hypot_vjp:212;atan2,atan2_vjp:213;
    );
    unary!(
        relu:0; sigmoid:1; tanh:2; silu:3; neg:4,-1.,0.; exp:6; sqrt:7;
        gelu:64; gelu_tanh:65; relu6:66,0.,6.; selu:67; mish:68; softsign:69;
        tanhshrink:70; hardsigmoid:71; hardswish:72; log_sigmoid:73;
        abs:112; log:113; rsqrt:114; reciprocal:115; floor:116; ceil:117;
        round:118; sign:119; trunc:120; frac:121; exp2:122,LN_2,0.;
        log2:123,LOG2_E,0.; log10:123,LOG10_E,0.; log1p:124; expm1:125;
        sin:160;cos:161;tan:162;atan:163;sinh:164;cosh:165;erf:166;
        asin:167;acos:168;asinh:169;acosh:170;atanh:171;
    );
}
