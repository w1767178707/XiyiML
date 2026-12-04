//! Real elementary functions and their analytic differentiable VJPs.
use super::*;

fn rounded(x: f64, dtype: DType) -> f64 {
    match dtype {
        DType::F16 => half::decode(half::encode(x, false), false),
        DType::BF16 => half::decode(half::encode(x, true), true),
        DType::F32 => f64::from(x as f32),
        _ => x,
    }
}

// The CPU atan2 convention maps a zero squared radius to zero in its first
// VJP. Its higher derivative still has the reciprocal singularity.
fn atan2_reciprocal(x: &Tensor) -> Result<Tensor> {
    let input = x.clone();
    let saved = x.data();
    Tensor::operation_with_dtype(
        saved
            .iter()
            .map(|&v| if v == 0. { 0. } else { 1. / v })
            .collect(),
        x.shape(),
        x.dtype(),
        vec![x.clone()],
        move |g| {
            Ok(vec![
                g.iter().zip(&saved).map(|(&g, &x)| -g / (x * x)).collect(),
            ])
        },
    )
    .map(|out| out.with_graph_backward(move |g| Ok(vec![g.div(&input.square()?)?.neg()?])))
}

fn binary_elementary(a: &Tensor, b: &Tensor, hypot: bool) -> Result<Tensor> {
    if a.dtype() == DType::Bool
        || b.dtype() == DType::Bool
        || (hypot && (!a.dtype().is_floating() || !b.dtype().is_floating()))
    {
        return Err(Error::InvalidArgument(
            "hypot requires floating operands; atan2 rejects Bool".into(),
        ));
    }
    let promoted = a.dtype().promote(b.dtype());
    let dtype = if promoted.is_floating() {
        promoted
    } else {
        DType::F64
    };
    let a = a.to_dtype(dtype)?;
    let b = b.to_dtype(dtype)?;
    let shape = broadcast_shape(&a.shape(), &b.shape())?;
    let am = broadcast_map(&shape, &a.shape());
    let bm = broadcast_map(&shape, &b.shape());
    let av = a.data();
    let bv = b.data();
    let data = am
        .iter()
        .zip(&bm)
        .map(|(&i, &j)| {
            if hypot {
                av[i].hypot(bv[j])
            } else {
                av[i].atan2(bv[j])
            }
        })
        .collect();
    let ga = a.clone();
    let gb = b.clone();
    Tensor::operation_with_dtype(data, shape, dtype, vec![a, b], move |g| {
        let mut da = vec![0.; av.len()];
        let mut db = vec![0.; bv.len()];
        for ((&i, &j), &seed) in am.iter().zip(&bm).zip(g) {
            if hypot {
                let norm = rounded(av[i].hypot(bv[j]), dtype);
                da[i] += rounded(seed * rounded(av[i] / norm, dtype), dtype);
                db[j] += rounded(seed * rounded(bv[j] / norm, dtype), dtype);
            } else {
                let radius = rounded(
                    rounded(av[i] * av[i], dtype) + rounded(bv[j] * bv[j], dtype),
                    dtype,
                );
                let reciprocal = if radius == 0. {
                    0.
                } else {
                    rounded(1. / radius, dtype)
                };
                da[i] += rounded(rounded(seed * bv[j], dtype) * reciprocal, dtype);
                db[j] -= rounded(rounded(seed * av[i], dtype) * reciprocal, dtype);
            }
        }
        for value in da.iter_mut().chain(&mut db) {
            *value = rounded(*value, dtype);
        }
        Ok(vec![da, db])
    })
    .map(|out| {
        out.with_graph_backward(move |g| {
            let (da, db) = if hypot {
                let norm = ga.hypot(&gb)?;
                (g.mul(&ga.div(&norm)?)?, g.mul(&gb.div(&norm)?)?)
            } else {
                let reciprocal = atan2_reciprocal(&ga.square()?.add(&gb.square()?)?)?;
                (
                    g.mul(&gb)?.mul(&reciprocal)?,
                    g.mul(&ga)?.mul(&reciprocal)?.neg()?,
                )
            };
            Ok(vec![
                da.unbroadcast(&ga.shape())?,
                db.unbroadcast(&gb.shape())?,
            ])
        })
    })
}

impl Tensor {
    // Evaluate the same typed analytic expression for numerical and graph VJPs.
    // This matters for finite half inputs whose intermediate squares/exp values
    // underflow or overflow. no_grad executes the rule without constructing AD.
    fn with_elementary_backward(
        mut self,
        rule: impl Fn(&Tensor) -> Result<Vec<Tensor>> + 'static,
    ) -> Self {
        if self.requires_grad() {
            let shape = self.shape();
            let dtype = self.dtype();
            let rule = Rc::new(rule);
            let numerical = rule.clone();
            let node = Rc::get_mut(&mut self.0).expect("new elementary output");
            node.backward = Some(Box::new(move |g| {
                no_grad(|| {
                    let seed = Tensor::new_with_dtype(g.to_vec(), shape.clone(), dtype)?;
                    Ok(numerical(&seed)?.into_iter().map(|x| x.data()).collect())
                })
            }));
            node.graph_backward = Some(Box::new(move |g| rule(g)));
        }
        self
    }
    /// Tangent. Poles and out-of-domain operations retain IEEE NaN/Inf behavior.
    pub fn tan(&self) -> Result<Self> {
        let x = self.clone();
        self.unary("tensor::tan", f64::tan, |x, _| 1. / x.cos().powi(2))
            .map(|y| y.with_elementary_backward(move |g| Ok(vec![g.div(&x.cos()?.square()?)?])))
    }
    /// Inverse sine, with real domain `[-1, 1]`.
    pub fn asin(&self) -> Result<Self> {
        let x = self.clone();
        self.unary("tensor::asin", f64::asin, |x, _| 1. / (1. - x * x).sqrt())
            .map(|y| {
                y.with_elementary_backward(move |g| {
                    Ok(vec![g.div(&x.square()?.neg()?.add_scalar(1.)?.sqrt()?)?])
                })
            })
    }
    /// Inverse cosine, with real domain `[-1, 1]`.
    pub fn acos(&self) -> Result<Self> {
        let x = self.clone();
        self.unary("tensor::acos", f64::acos, |x, _| -1. / (1. - x * x).sqrt())
            .map(|y| {
                y.with_elementary_backward(move |g| {
                    Ok(vec![
                        g.div(&x.square()?.neg()?.add_scalar(1.)?.sqrt()?)?.neg()?,
                    ])
                })
            })
    }
    pub fn atan(&self) -> Result<Self> {
        let x = self.clone();
        self.unary("tensor::atan", f64::atan, |x, _| 1. / (1. + x * x))
            .map(|y| {
                y.with_elementary_backward(move |g| Ok(vec![g.div(&x.square()?.add_scalar(1.)?)?]))
            })
    }
    /// Four-quadrant angle: self is y and other is x. Inputs broadcast and
    /// promote before arithmetic. All-I64 input uses this framework's F64.
    /// Signed zero determines the branch cut. A zero squared radius has zero
    /// first gradients under the CPU convention, with singular higher gradients.
    pub fn atan2(&self, other: &Tensor) -> Result<Self> {
        let _profile = crate::profiler::record_operation("tensor::atan2", &[self, other]);
        binary_elementary(self, other, false)
    }
    pub fn sinh(&self) -> Result<Self> {
        let x = self.clone();
        self.unary("tensor::sinh", f64::sinh, |x, _| x.cosh())
            .map(|y| y.with_elementary_backward(move |g| Ok(vec![g.mul(&x.cosh()?)?])))
    }
    pub fn cosh(&self) -> Result<Self> {
        let x = self.clone();
        self.unary("tensor::cosh", f64::cosh, |x, _| x.sinh())
            .map(|y| y.with_elementary_backward(move |g| Ok(vec![g.mul(&x.sinh()?)?])))
    }
    pub fn asinh(&self) -> Result<Self> {
        let x = self.clone();
        self.unary("tensor::asinh", f64::asinh, |x, _| 1. / (x * x + 1.).sqrt())
            .map(|y| {
                y.with_elementary_backward(move |g| {
                    Ok(vec![g.div(&x.square()?.add_scalar(1.)?.sqrt()?)?])
                })
            })
    }
    /// Inverse hyperbolic cosine, real for input >= 1.
    pub fn acosh(&self) -> Result<Self> {
        let x = self.clone();
        self.unary("tensor::acosh", f64::acosh, |x, _| 1. / (x * x - 1.).sqrt())
            .map(|y| {
                y.with_elementary_backward(move |g| {
                    Ok(vec![g.div(&x.square()?.add_scalar(-1.)?.sqrt()?)?])
                })
            })
    }
    pub fn atanh(&self) -> Result<Self> {
        let x = self.clone();
        self.unary("tensor::atanh", f64::atanh, |x, _| 1. / (1. - x * x))
            .map(|y| {
                y.with_elementary_backward(move |g| {
                    Ok(vec![g.div(&x.square()?.neg()?.add_scalar(1.)?)?])
                })
            })
    }
    pub fn exp2(&self) -> Result<Self> {
        let x = self.clone();
        self.unary("tensor::exp2", f64::exp2, |_, y| std::f64::consts::LN_2 * y)
            .map(|y| {
                y.with_elementary_backward(move |g| {
                    Ok(vec![g.mul(&x.exp2()?)?.scale(std::f64::consts::LN_2)?])
                })
            })
    }
    pub fn log2(&self) -> Result<Self> {
        let x = self.clone();
        self.unary("tensor::log2", f64::log2, |x, _| {
            1. / (x * std::f64::consts::LN_2)
        })
        .map(|y| {
            y.with_elementary_backward(move |g| Ok(vec![g.div(&x.scale(std::f64::consts::LN_2)?)?]))
        })
    }
    pub fn log10(&self) -> Result<Self> {
        let x = self.clone();
        self.unary("tensor::log10", f64::log10, |x, _| {
            1. / (x * std::f64::consts::LN_10)
        })
        .map(|y| {
            y.with_elementary_backward(move |g| {
                Ok(vec![g.div(&x.scale(std::f64::consts::LN_10)?)?])
            })
        })
    }
    /// Stable sqrt(self^2 + other^2), avoiding unnecessary forward overflow or
    /// underflow. The origin is nondifferentiable and has NaN gradients.
    pub fn hypot(&self, other: &Tensor) -> Result<Self> {
        let _profile = crate::profiler::record_operation("tensor::hypot", &[self, other]);
        binary_elementary(self, other, true)
    }
}
