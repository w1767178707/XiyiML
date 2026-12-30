//! Lower standard cell dynamics to the same typed DAG as a user cell.
//! Shared by native F32 directional rules and F64 training.
use super::*;
use xiyiml::snn::flex::{FlexExpression::*, FlexProgram};

impl GpuNeuron {
    pub(crate) fn derivative_program(&self) -> Result<FlexProgram> {
        let p = self.params;
        if p[21] != 0 {
            return Err(invalid(
                "directional spike training requires F32 arithmetic",
            ));
        }
        let v = |i: usize| f64::from(f32::from_bits(p[i]));
        program(self.config, p[2], v(5), v(6), v(4), [v(15), v(16), v(17)])
    }

    /// Use the CPU configuration directly. Never round a model through its F32 binding.
    pub(crate) fn program64(cell: &Neuron) -> Result<FlexProgram> {
        use NeuronDynamics::*;
        let (mode, tau, nonlinear) = match *cell.dynamics() {
            Integrate => (0, 1., [0.; 3]),
            Leaky { tau, decay_input } => (if decay_input { 1 } else { 3 }, tau, [0.; 3]),
            ParametricIf { .. } => (6, 1., [0.; 3]),
            Parametric { decay_input, .. } => (if decay_input { 7 } else { 9 }, 1., [0.; 3]),
            Quadratic {
                tau,
                v_rest,
                v_c,
                a0,
            } => (4, tau, [v_rest, v_c, a0]),
            Exponential {
                tau,
                v_rest,
                theta_rh,
                delta_t,
            } => (5, tau, [v_rest, theta_rh, delta_t]),
        };
        let cfg = cell.config();
        let rest = match cfg.reset {
            Reset::Hard(r) => r,
            Reset::Soft => 0.,
        };
        program(cfg, mode, rest, tau, cfg.threshold, nonlinear)
    }
}

fn program(
    config: NeuronConfig,
    mode: u32,
    rest: f64,
    tau: f64,
    threshold: f64,
    [base, critical, factor]: [f64; 3],
) -> Result<FlexProgram> {
    let param = matches!(mode, 6 | 7 | 9);
    let first = 2 + usize::from(param);
    let mut ops = Vec::new();
    let mut add = |op| {
        let i = first + ops.len();
        ops.push(op);
        i
    };
    let (x, prior, w) = (0, 1, 2);
    let h = match mode {
        0 => add(Add(prior, x)),
        1 | 3 | 7 | 9 => {
            let delta = add(Offset(prior, -rest));
            let decay_input = matches!(mode, 1 | 7);
            let drive = if decay_input {
                add(Sub(x, delta))
            } else {
                delta
            };
            let leak = if param {
                let q = add(Sigmoid(w));
                add(Mul(drive, q))
            } else {
                add(DivideScalar(drive, tau))
            };
            if decay_input {
                add(Add(prior, leak))
            } else {
                let hold = add(Sub(prior, leak));
                add(Add(hold, x))
            }
        }
        4 | 5 => {
            let z = add(Offset(prior, -critical));
            let drive = if mode == 4 {
                let a = add(Offset(prior, -base));
                let a = add(Scale(a, factor));
                let drift = add(Mul(a, z));
                add(Add(x, drift))
            } else {
                let a = add(Offset(x, base));
                let a = add(Sub(a, prior));
                let z = add(DivideScalar(z, factor));
                let z = add(Exp(z));
                let b = add(Scale(z, factor));
                add(Add(a, b))
            };
            let scaled = add(DivideScalar(drive, tau));
            add(Add(prior, scaled))
        }
        6 => {
            let k = add(Exp(w));
            let drive = add(Mul(k, x));
            add(Add(prior, drive))
        }
        _ => return Err(invalid("unknown spike charge equation")),
    };
    let z = add(Offset(h, -threshold));
    let spike = add(Spike(z, config.surrogate));
    let gate = if config.detach_reset {
        add(Detach(spike))
    } else {
        spike
    };
    let next = match config.reset {
        Reset::Soft => {
            let reset = add(Scale(gate, threshold));
            add(Sub(h, reset))
        }
        Reset::Hard(_) => {
            let neg = add(Scale(gate, -1.));
            let keep = add(Offset(neg, 1.));
            let v = add(Mul(h, keep));
            let reset = add(Scale(gate, rest));
            add(Add(v, reset))
        }
    };
    Ok(FlexProgram {
        inputs: 1,
        initial: vec![rest],
        ops,
        outputs: vec![spike],
        next: vec![next],
        trainable: vec![true; usize::from(param)],
    })
}
