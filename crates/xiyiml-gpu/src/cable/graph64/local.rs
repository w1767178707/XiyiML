//! Shape-dependent blocks reuse the native F64 tape for all derivative orders.
//! Their input order is data ports, parameters, then non-trainable constants.
use super::*;

#[derive(Debug, Clone)]
pub(super) enum Kind {
    Bilinear,
    Recurrent(recurrent::Spec),
    Attention(attention::Spec),
    Mamba(mamba::Spec),
}

#[derive(Debug, Clone)]
pub(super) struct Block<'a> {
    pub kind: Kind,
    pub weights: Vec<V>,
    pub dropout: Option<random64::Random<'a>>,
}

pub(super) struct Trace<'a> {
    pub plan: Model64<'a>,
    pub tape: Tape<'a>,
}

impl<'a> Block<'a> {
    pub(super) fn run(
        &self,
        source: &'a dyn Module,
        step: &Step,
        values: &[V],
        training: bool,
        higher: bool,
    ) -> Result<(V, Trace<'a>)> {
        let mut inputs = step.ports().map(|i| values[i].clone()).collect::<Vec<_>>();
        inputs.extend_from_slice(&self.weights);
        let mut plan = Model64::blank(inputs[0].gpu(), source);
        let out = match &self.kind {
            Kind::Recurrent(spec) => spec.expand(&mut plan, &mut inputs, self.dropout.as_ref())?,
            Kind::Bilinear => plan.expand_bilinear(&inputs)?,
            Kind::Mamba(spec) => spec.expand(&mut plan, &mut inputs)?,
            Kind::Attention(spec) => {
                spec.expand(&mut plan, &mut inputs, self.dropout.as_ref(), None)?
            }
        };
        plan.outputs.push(out);
        let tape = plan.forward_mode(&inputs, training, higher)?;
        Ok((tape.values[out].clone(), Trace { plan, tape }))
    }

    pub(super) fn scatter(
        &self,
        step: &Step,
        nested: Gradients,
        adj: &mut [Option<V>],
        param: &mut dyn FnMut(usize, V) -> Result<()>,
    ) -> Result<()> {
        let mut grads = nested.inputs.into_iter();
        for i in step.ports() {
            if let Some(g) = grads.next().unwrap() {
                add(&mut adj[i], g)?;
            }
        }
        for (i, g) in grads.take(self.weights.len()).enumerate() {
            if let Some(g) = g {
                param(i, g)?;
            }
        }
        Ok(())
    }
}

impl<'a> Model64<'a> {
    pub(super) fn one(&mut self, x: usize, op: Op<'a>) -> Result<usize> {
        self.push(x, None, op, vec![])
    }
    pub(super) fn two(&mut self, x: usize, y: usize, op: Op<'a>) -> Result<usize> {
        self.push(x, Some(y), op, vec![])
    }
    pub(super) fn reshape(&mut self, x: usize, dims: &[usize]) -> Result<usize> {
        self.one(x, Op::Reshape(dims.iter().map(|&n| n as isize).collect()))
    }
    pub(super) fn dropout(
        &mut self,
        x: usize,
        dropout: Option<&random64::Random<'a>>,
    ) -> Result<usize> {
        match dropout {
            Some(op) => self.one(x, Op::Random(Box::new(op.clone()))),
            None => Ok(x),
        }
    }
}
