//! Generate one bounded scalar recurrence per lane. Save the local Jacobian
//! and symmetric Hessian, so memory use does not depend on the step count.
use super::*;
use nn::{FlowExpr, FlowMethod, ScalarFlow};
use std::sync::OnceLock;

#[derive(Clone, Debug)]
pub(super) struct Flow {
    kernels: [ComputePipeline; 2],
    pub(super) definition: ScalarFlow,
}

fn expr(x: &FlowExpr) -> String {
    use FlowExpr::*;
    match x {
        State => "x".into(),
        Drive => "u".into(),
        Time => "fixed(t)".into(),
        Constant(c) => format!("fixed(f64(bitcast<f32>({}u)))", c.to_bits()),
        Add(a, b) => format!("plus({},{})", expr(a), expr(b)),
        Sub(a, b) => format!("minus({},{})", expr(a), expr(b)),
        Mul(a, b) => format!("multiply({},{})", expr(a), expr(b)),
        Div(a, b) => format!("divide({},{})", expr(a), expr(b)),
        Tanh(a) => format!("tangent_h({})", expr(a)),
        Exp(a) => format!("exponential({})", expr(a)),
        Sin(a) => format!("sine({})", expr(a)),
        Cos(a) => format!("cosine({})", expr(a)),
        Positive(c, a, b) => format!("pick({},{},{})", expr(c), expr(a), expr(b)),
    }
}

impl Flow {
    pub(super) fn lower(gpu: &Gpu, flow: &ScalarFlow) -> Result<Op<'static>> {
        let advance = match flow.method() {
            FlowMethod::Update => "x=a;",
            FlowMethod::Euler => "x=plus(x,times(a,h));",
            FlowMethod::Midpoint => {
                "let b=rhs(plus(x,times(a,h*0.5)),u,t+h*0.5);
                x=plus(x,times(b,h));"
            }
            FlowMethod::Heun => {
                "let b=rhs(plus(x,times(a,h)),u,t+h);
                x=plus(x,times(plus(a,b),h*0.5));"
            }
            FlowMethod::Rk4 => {
                "let b=rhs(plus(x,times(a,h*0.5)),u,t+h*0.5);
                let c=rhs(plus(x,times(b,h*0.5)),u,t+h*0.5);
                let d=rhs(plus(x,times(c,h)),u,t+h);
                let s=plus(plus(plus(a,times(b,2.)),times(c,2.)),d);
                x=plus(x,times(s,h/6.));"
            }
        };
        let test = flow
            .guard()
            .map_or_else(|| "true".into(), |e| format!("{}.d.x>0.", expr(e)));
        let source = concat!(
            include_str!("../../hh_real64.wgsl"),
            "\n",
            include_str!("../math64.wgsl"),
            "\n",
            include_str!("flow.wgsl")
        )
        .replace("BODY", &expr(flow.expression()))
        .replace("GUARD", &test)
        .replace("ADVANCE", advance);
        let cache = OnceLock::new();
        let kernels = gpu
            .cached_program(&cache, ["integrate", "sensitivities"], &[], &source)?
            .clone();
        Ok(Op::Flow(Box::new(Self {
            kernels,
            definition: flow.clone(),
        })))
    }
    pub(super) fn run(&self, x: &V, u: &V, training: bool, history: &mut Saved) -> Result<V> {
        let gpu = x.gpu();
        let u = u.expand64(x.shape())?;
        let new = || V::allocate(gpu, x.shape());
        let out = new()?;
        let dt = f64::from(self.definition.dt()).to_bits();
        let params = [
            x.numel() as u32,
            self.definition.steps(),
            dt as u32,
            (dt >> 32) as u32,
        ];
        let mut buffers = vec![x.buffer(), u.buffer(), out.buffer()];
        if training {
            *history = Saved::Flow(Box::new([new()?, new()?, new()?, new()?, new()?]));
            let Saved::Flow(d) = history else {
                unreachable!()
            };
            buffers.extend(d.iter().map(V::buffer));
        }
        let groups = x.numel().div_ceil(64);
        gpu.record(|e| {
            gpu.dispatch(
                e,
                &self.kernels[usize::from(training)],
                &params,
                &buffers,
                [groups.min(65535) as u32, groups.div_ceil(65535) as u32],
            )
        })?;
        Ok(out)
    }
}

pub(super) fn directional(a: &V, b: &V, dx: &V, du: &V) -> Result<V> {
    a.binary(10, dx)?.binary(8, &b.binary(10, du)?)
}
