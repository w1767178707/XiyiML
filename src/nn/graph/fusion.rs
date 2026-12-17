use super::*;
use crate::{
    DType,
    nn::{Conv2d, Linear, Relu, Sigmoid, Tanh},
};

impl ForwardGraph<'_> {
    pub(super) fn consumers(&self) -> Vec<usize> {
        let mut uses = vec![0; self.ops.len() + 1];
        for (a, b, op) in &self.ops {
            uses[*a] += 1;
            if let Some(i) = b {
                uses[*i] += 1;
            }
            if let GraphOp::Attention { value, .. }
            | GraphOp::MaskedAttention { value, .. }
            | GraphOp::WherePositive { otherwise: value }
            | GraphOp::Mamba3Angles { prior: Some(value) }
            | GraphOp::Mamba3Coefficients { trap: value } = op
            {
                uses[*value] += 1;
            }
        }
        uses
    }

    pub(super) fn try_fuse(
        &self,
        index: usize,
        layer: &dyn Module,
        any: &dyn Any,
        uses: &[usize],
        tape: &[Tensor],
    ) -> Option<Result<(Tensor, usize)>> {
        if crate::profiler::is_enabled() || crate::amp::is_autocast_enabled() {
            return None;
        }
        let x = &tape[self.ops[index].0];
        let (a, b, next) = self.ops.get(index + 1)?;
        if *a == index + 1 {
            match next {
                GraphOp::Layer(_, act)
                    if act.is::<Relu>()
                        && !crate::is_grad_enabled()
                        && (any.is::<Linear>() || any.is::<Conv2d>()) =>
                {
                    if uses[index + 2] == 1
                        && let Some((i, _, GraphOp::Layer(_, last))) = self.ops.get(index + 2)
                        && *i == index + 2
                        && let Some(result) = Linear::try_feed_forward(x, any, *last)
                    {
                        return Some(result.map(|v| (v, 3)));
                    }
                    return Some(
                        layer
                            .forward(x)
                            .and_then(Tensor::relu_linear_output)
                            .map(|v| (v, 2)),
                    );
                }
                GraphOp::Function(GraphFunction::Mean(axis, false)) => {
                    return layer.try_forward_mean(x, *axis).map(|r| r.map(|v| (v, 2)));
                }
                _ => {}
            }
        }
        if !matches!(next, GraphOp::Function(GraphFunction::Mul))
            || !(any.is::<Sigmoid>() || any.is::<Tanh>())
            || !matches!(x.dtype(), DType::F32 | DType::F64)
        {
            return None;
        }
        let other = |i: usize, a: usize, b: Option<usize>| {
            let b = b?;
            if a == i {
                tape.get(b)
            } else if b == i {
                tape.get(a)
            } else {
                None
            }
        };
        let matched = |v: &&Tensor| v.dtype() == x.dtype() && v.shape_ref() == x.shape_ref();
        let value = other(index + 1, *a, *b).filter(matched)?;
        let residual = if uses[index + 2] == 1
            && let Some((a, b, GraphOp::Function(GraphFunction::Add))) = self.ops.get(index + 2)
        {
            other(index + 2, *a, *b).filter(matched)
        } else {
            None
        };
        let count = if residual.is_some() { 3 } else { 2 };
        Some(gated(x, value, residual, any.is::<Sigmoid>()).map(|v| (v, count)))
    }
}

fn gated(gate: &Tensor, value: &Tensor, skip: Option<&Tensor>, sigmoid: bool) -> Result<Tensor> {
    let track = crate::is_grad_enabled()
        && (gate.requires_grad()
            || value.requires_grad()
            || skip.is_some_and(Tensor::requires_grad));
    let f32 = gate.dtype() == DType::F32;
    let mut saved = Vec::with_capacity(if track { gate.numel() } else { 0 });
    macro_rules! run {
        ($read:ident, $float:ty, $output:ident, $width:literal) => {{
            let data = gate.$read(|a| {
                value.$read(|b| {
                    let mut kernel = |residual: Option<&[$float]>| {
                        let mut out = Vec::with_capacity(a.len());
                        let (blocks, tail) = a.as_chunks::<$width>();
                        for (i, block) in blocks.iter().enumerate() {
                            let input = block.map(f64::from);
                            let s = if sigmoid {
                                crate::tensor::gate_block::<true, $width>(input)
                            } else {
                                crate::tensor::gate_block::<false, $width>(input)
                            };
                            if track {
                                saved.extend(s);
                            }
                            let start = i * $width;
                            let product: [$float; $width] =
                                std::array::from_fn(|j| (s[j] as $float) * b[start + j]);
                            if let Some(z) = residual {
                                out.extend(std::array::from_fn::<_, $width, _>(|j| {
                                    product[j] + z[start + j]
                                }));
                            } else {
                                out.extend(product);
                            }
                        }
                        for &x in tail {
                            let s = if sigmoid {
                                crate::tensor::gate_block::<true, 1>([f64::from(x)])[0]
                            } else {
                                f64::from(x).tanh()
                            };
                            if track {
                                saved.push(s);
                            }
                            let i = out.len();
                            let product = (s as $float) * b[i];
                            out.push(residual.map_or(product, |z| product + z[i]));
                        }
                        out
                    };
                    if let Some(z) = skip {
                        z.$read(|r| kernel(Some(r)))
                    } else {
                        kernel(None)
                    }
                })
            });
            Tensor::$output(data, gate.shape())?
        }};
    }
    let out = if f32 {
        run!(with_f32_data, f32, from_f32_values, 8)
    } else {
        run!(with_f64_data, f64, new, 1)
    };
    if !track {
        return Ok(out);
    }
    let gate = gate.clone();
    let value = value.clone();
    let mut parents = vec![gate.clone(), value.clone()];
    let residual = skip.is_some();
    if let Some(x) = skip {
        parents.push(x.clone());
    }
    let v = value.clone();
    let backward = move |g: &[f64]| {
        let mut dg = Vec::with_capacity(g.len());
        let mut dv = Vec::with_capacity(g.len());
        v.with_f64_data(|values| {
            for ((&s, &y), &d) in saved.iter().zip(values).zip(g) {
                let slope = if sigmoid { s * (1. - s) } else { 1. - s * s };
                dg.push((d * y) * slope);
                dv.push(d * if f32 { f64::from(s as f32) } else { s });
            }
        });
        let mut result = vec![Some(dg), Some(dv)];
        if residual {
            result.push(Some(g.to_vec()));
        }
        Ok(result)
    };
    let graph_backward = move |g: &Tensor| {
        let s = if sigmoid {
            gate.sigmoid()?
        } else {
            gate.tanh()?
        };
        let seed = g.mul(&value)?;
        let dg = if sigmoid {
            seed.mul(&s)?.mul(&s.neg()?.add_scalar(1.)?)?
        } else {
            seed.mul(&s.square()?.neg()?.add_scalar(1.)?)?
        };
        let mut result = vec![Some(dg), Some(g.mul(&s)?)];
        if residual {
            result.push(Some(g.clone()));
        }
        Ok(result)
    };
    Ok(out.with_optional_vjp(parents, backward, graph_backward))
}
