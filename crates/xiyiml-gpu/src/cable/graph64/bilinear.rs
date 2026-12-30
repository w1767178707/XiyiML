//! Both resident tensors and bound layers share the same F64 contraction plan.
use super::*;
use crate::BilinearGrad;

impl<'a> Model64<'a> {
    pub(crate) fn bind_bilinear(gpu: &Gpu, layer: &'a nn::Bilinear) -> Result<Self> {
        let mut p = Self::blank(gpu, layer);
        p.inputs = 2;
        let out = p.push_bilinear(layer, 0, 1)?;
        p.outputs.push(out);
        Ok(p)
    }

    pub(super) fn push_bilinear(
        &mut self,
        layer: &nn::Bilinear,
        left: usize,
        right: usize,
    ) -> Result<usize> {
        let shape = layer.weight.shape();
        if shape.len() != 3
            || (left == right && shape[1] != shape[2])
            || layer.bias.as_ref().is_some_and(|t| t.shape() != [shape[0]])
        {
            return Err(invalid(
                "invalid bilinear table or bias; use bind_bilinear_f64 for unequal widths",
            ));
        }
        let params = layer.parameters();
        let weights = params
            .iter()
            .map(|t| self.gpu.upload_f64(t))
            .collect::<Result<_>>()?;
        let block = local::Block {
            kind: local::Kind::Bilinear,
            weights,
            dropout: None,
        };
        self.push(left, Some(right), Op::Local(Box::new(block)), params)
    }

    pub(super) fn expand_bilinear(&mut self, inputs: &[V]) -> Result<usize> {
        let [left, right, weight, rest @ ..] = inputs else {
            return Err(invalid("missing bilinear operands"));
        };
        let &[out, a, b] = weight.shape() else {
            return Err(invalid("expected bilinear weight [out,in1,in2]"));
        };
        let mut shape = left.shape().to_vec();
        if shape.pop() != Some(a)
            || right.shape().split_last() != Some((&b, shape.as_slice()))
            || rest.len() > 1
            || rest.first().is_some_and(|v| v.shape() != [out])
            || inputs.iter().any(|v| v.tokens.is_some())
        {
            return Err(invalid("bilinear inputs or bias mismatch"));
        }
        shape.push(out);
        self.inputs = inputs.len();
        let rows = left.numel() / a;
        // As in the F32 kernel, contract over the larger axis first. Only
        // rows * a * min(b, out) elements are needed for the intermediate.
        let col = self.reshape(0, &[rows, a, 1])?;
        let scores = if b <= out {
            let row = self.reshape(1, &[rows, 1, b])?;
            let outer = self.two(col, row, Op::Binary(10))?;
            let xy = self.reshape(outer, &[rows, a * b])?;
            let w = self.reshape(2, &[out, a * b])?;
            let wt = self.one(w, Op::Transpose(0, 1))?;
            self.two(xy, wt, Op::Matrix)?
        } else {
            let y = self.reshape(1, &[rows, b])?;
            let w = self.reshape(2, &[out * a, b])?;
            let wt = self.one(w, Op::Transpose(0, 1))?;
            let projected = self.two(y, wt, Op::Matrix)?;
            let table = self.reshape(projected, &[rows, out, a])?;
            self.two(table, col, Op::Matrix)?
        };
        let value = self.reshape(scores, &shape)?;
        if rest.is_empty() {
            Ok(value)
        } else {
            self.two(value, 3, Op::Binary(8))
        }
    }
}

impl V {
    fn bilinear_plan(
        &self,
        right: &Self,
        weight: &Self,
        bias: Option<&Self>,
    ) -> Result<(Model64<'static>, Vec<Self>)> {
        let operands = [self, right, weight]
            .into_iter()
            .chain(bias)
            .cloned()
            .collect::<Vec<_>>();
        let mut plan = Model64::blank(self.gpu(), &nn::Identity);
        let out = plan.expand_bilinear(&operands)?;
        plan.outputs.push(out);
        Ok((plan, operands))
    }

    /// Apply a table [out, in1, in2] to two operands sharing all leading axes.
    pub fn bilinear(&self, right: &Self, weight: &Self, bias: Option<&Self>) -> Result<Self> {
        let (plan, args) = self.bilinear_plan(right, weight, bias)?;
        self.gpu
            .segment(|| Ok(plan.forward(&args, false)?.values[plan.outputs[0]].clone()))
    }

    /// Partial gradients for separate operands, weight and optional bias.
    /// For tied inputs the two input partials must be added.
    pub fn bilinear_vjp(
        &self,
        right: &Self,
        weight: &Self,
        bias: Option<&Self>,
        grad: &Self,
    ) -> Result<BilinearGrad<Self>> {
        let (plan, args) = self.bilinear_plan(right, weight, bias)?;
        if grad.tokens.is_some() {
            return Err(invalid("expected a floating bilinear gradient"));
        }
        self.gpu.segment(|| {
            let tape = plan.forward(&args, true)?;
            let mut d = plan
                .backward(&tape, std::slice::from_ref(grad))?
                .inputs
                .into_iter()
                .flatten();
            let mut next = || d.next().ok_or_else(|| invalid("missing bilinear gradient"));
            Ok(BilinearGrad {
                grad_left: next()?,
                grad_right: next()?,
                grad_weight: next()?,
                grad_bias: bias.map(|_| next()).transpose()?,
            })
        })
    }
}
