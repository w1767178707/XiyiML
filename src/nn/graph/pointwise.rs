use super::*;
use crate::{
    DType, cpu,
    nn::{Relu, Sigmoid, Silu, Tanh},
};

const TILE: usize = 128;
const LIMIT: usize = 16;

#[derive(Clone, Copy)]
enum Op {
    Relu,
    Sigmoid,
    Silu,
    Tanh,
    Square,
    Log1p,
    Affine(f64, f64),
    LogAddExp(bool),
    Hypot,
    Pow(f64),
    Add,
    Mul,
}
impl Op {
    fn read(op: &GraphOp<'_>) -> Option<Self> {
        use GraphFunction as F;
        Some(match op {
            GraphOp::Layer(_, act) if act.is::<Relu>() => Self::Relu,
            GraphOp::Layer(_, act) if act.is::<Sigmoid>() => Self::Sigmoid,
            GraphOp::Layer(_, act) if act.is::<Silu>() => Self::Silu,
            GraphOp::Layer(_, act) if act.is::<Tanh>() => Self::Tanh,
            GraphOp::Function(f) => match f {
                F::Square => Self::Square,
                F::Log1p => Self::Log1p,
                F::Affine(s, b) => Self::Affine(*s, *b),
                F::LogAddExp => Self::LogAddExp(false),
                F::LogAddExp2 => Self::LogAddExp(true),
                F::Hypot => Self::Hypot,
                F::Powf(p) => Self::Pow(*p),
                F::Add => Self::Add,
                F::Mul => Self::Mul,
                _ => return None,
            },
            _ => return None,
        })
    }

    fn apply(self, x: f32, y: f32) -> f32 {
        let u = x as f64;
        match self {
            Self::Relu => crate::tensor::positive_part_f32(x),
            Self::Sigmoid | Self::Silu => {
                let e = (-u.abs()).exp();
                let s = if u >= 0. { 1. / (1. + e) } else { e / (1. + e) } as f32;
                if matches!(self, Self::Silu) { x * s } else { s }
            }
            Self::Tanh => u.tanh() as f32,
            Self::Square => x * x,
            Self::Log1p => u.ln_1p() as f32,
            Self::Affine(s, b) => ((u * s) as f32 as f64 + b) as f32,
            Self::LogAddExp(base2) => Tensor::logaddexp_value(u, y as f64, base2) as f32,
            Self::Hypot => u.hypot(y as f64) as f32,
            Self::Pow(p) => u.powf(p) as f32,
            Self::Add => x + y,
            Self::Mul => x * y,
        }
    }

    // Preserve the individual F32 tensor results. As in eager backward, carry
    // the incoming seed in f64 and round both hypot partials at the F32 edge.
    fn reverse(self, x: f32, y: f32, out: f32, g: f64) -> (f64, f64) {
        let (u, v) = (x as f64, y as f64);
        let dx = match self {
            Self::Relu => g * f64::from(u > 0.),
            Self::Sigmoid | Self::Silu => {
                let e = (-u.abs()).exp();
                let s = if u >= 0. { 1. / (1. + e) } else { e / (1. + e) };
                let d = s * (1. - s);
                if matches!(self, Self::Silu) {
                    g * (s as f32 as f64) + (g * u) * d
                } else {
                    g * d
                }
            }
            Self::Tanh => {
                let t = u.tanh();
                g * (1. - t * t)
            }
            Self::Square => g * u * 2.,
            Self::Log1p => g * (1. / (1. + u)),
            Self::Affine(s, _) => g * s,
            Self::LogAddExp(base2) => {
                let d = (u - v) * if base2 { std::f64::consts::LN_2 } else { 1. };
                return (g / (1. + (-d).exp()), g / (1. + d.exp()));
            }
            Self::Hypot => {
                let partial = |z: f32| (g * f64::from(z / out)) as f32 as f64;
                return (partial(x), partial(y));
            }
            Self::Pow(p) => g * if p == 0. { 0. } else { p * u.powf(p - 1.) },
            Self::Add => return (g, g),
            Self::Mul => return (g * v, g * u),
        };
        (dx, 0.)
    }

    fn eager(self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        match self {
            Self::Relu => a.relu(),
            Self::Sigmoid => a.sigmoid(),
            Self::Silu => a.silu(),
            Self::Tanh => a.tanh(),
            Self::Square => a.square(),
            Self::Log1p => a.log1p(),
            Self::Affine(s, t) => a.scale(s)?.add_scalar(t),
            Self::LogAddExp(false) => a.logaddexp(b),
            Self::LogAddExp(true) => a.logaddexp2(b),
            Self::Hypot => a.hypot(b),
            Self::Pow(p) => a.powf(p),
            Self::Add => a.add(b),
            Self::Mul => a.mul(b),
        }
    }
}

type Program = Vec<(Op, usize, usize)>;

type Tiles = [[f32; TILE]; LIMIT + 1];

fn evaluate(chunk: &[f32], ops: &Program, tiles: &mut Tiles) {
    let n = chunk.len();
    tiles[0][..n].copy_from_slice(chunk);
    for (j, &(op, a, b)) in ops.iter().enumerate() {
        let (src, dst) = tiles.split_at_mut(j + 1);
        let (x, y) = (&src[a], &src[b]);
        for (i, value) in dst[0][..n].iter_mut().enumerate() {
            *value = op.apply(x[i], y[i]);
        }
    }
}

fn run(input: &[f32], ops: &Program, out: &mut [f32]) {
    let mut tiles = [[0.; TILE]; LIMIT + 1];
    for (chunk, result) in input.chunks(TILE).zip(out.chunks_mut(TILE)) {
        evaluate(chunk, ops, &mut tiles);
        result.copy_from_slice(&tiles[ops.len()][..chunk.len()]);
    }
}

// Recompute one tile at a time. No intermediate activation tape survives
// forward, and reused inputs receive contributions from every outgoing edge.
fn reverse(input: &[f32], seed: &[f64], ops: &Program, out: &mut [f64]) {
    let mut tiles = [[0.; TILE]; LIMIT + 1];
    for ((chunk, dy), result) in input
        .chunks(TILE)
        .zip(seed.chunks(TILE))
        .zip(out.chunks_mut(TILE))
    {
        evaluate(chunk, ops, &mut tiles);
        let mut grads = [[0.; TILE]; LIMIT + 1];
        grads[ops.len()][..chunk.len()].copy_from_slice(dy);
        for (j, &(op, a, b)) in ops.iter().enumerate().rev() {
            for i in 0..chunk.len() {
                let (da, db) =
                    op.reverse(tiles[a][i], tiles[b][i], tiles[j + 1][i], grads[j + 1][i]);
                grads[a][i] += da;
                grads[b][i] += db;
            }
        }
        result.copy_from_slice(&grads[0][..chunk.len()]);
    }
}

impl ForwardGraph<'_> {
    // A fused region has one external input. Only its last value may escape.
    pub(super) fn pointwise(
        &self,
        start: usize,
        uses: &[usize],
        x: &Tensor,
    ) -> Option<Result<(Tensor, usize)>> {
        if x.dtype() != DType::F32 || x.numel() < 512 {
            return None;
        }
        let root = self.ops[start].0;
        let mut steps = Program::new();
        let mut pending = 0;
        let mut safe = 0;
        let mut cost = 0;
        let first_slot = self.inputs + start;
        let slot = |i: usize| {
            if i == root {
                Some(0)
            } else {
                i.checked_sub(first_slot).map(|v| v + 1)
            }
        };
        for (offset, (a, b, op)) in self.ops[start..].iter().take(LIMIT).enumerate() {
            if uses[first_slot + offset] == 0 {
                break;
            }
            let Some(op) = Op::read(op) else { break };
            let (Some(a), Some(b)) = (slot(*a), slot(b.unwrap_or(root))) else {
                break;
            };
            pending -= usize::from(a != 0) + usize::from(b != 0);
            steps.push((op, a, b));
            if pending == 0 {
                safe = steps.len()
            }
            pending += uses[first_slot + offset];
        }
        if safe < 3 {
            return None;
        }
        steps.truncate(safe);
        for (op, _, _) in &steps {
            cost += match op {
                Op::Relu | Op::Square | Op::Add | Op::Mul | Op::Affine(..) => 1,
                Op::LogAddExp(_) | Op::Pow(_) => 12,
                _ => 6,
            };
        }
        let n = x.numel();
        let team = cpu::num_threads()
            .min(8)
            .min(n.saturating_mul(cost) / 32_768);
        let steps = std::sync::Arc::new(steps);
        let values = x.with_f32_data(|xs| {
            if team < 2 {
                let mut out = vec![0.; xs.len()];
                run(xs, &steps, &mut out);
                out
            } else {
                let owned = xs.to_vec();
                let steps = steps.clone();
                cpu::linear::workers::SINGLE.collect(n, 1, TILE, team, move |range, out| {
                    run(&owned[range], &steps, out)
                })
            }
        });
        Some(Tensor::from_f32_values(values, x.shape()).map(|out| {
            if !crate::is_grad_enabled() || !x.requires_grad() {
                return (out, safe);
            }
            let source = x.clone();
            let program = steps.clone();
            let backward = move |seed: &[f64]| {
                let dx = source.with_f32_data(|xs| {
                    if team < 2 {
                        let mut out = vec![0.; xs.len()];
                        reverse(xs, seed, &program, &mut out);
                        return out;
                    }
                    let (owned, seed, program) = (xs.to_vec(), seed.to_vec(), program.clone());
                    cpu::linear::workers::WIDE.collect(n, 1, TILE, team, move |range, out| {
                        reverse(&owned[range.clone()], &seed[range], &program, out)
                    })
                });
                Ok(vec![Some(dx)])
            };
            let input = x.clone();
            let graph_backward = move |seed: &Tensor| {
                let mut values = vec![input.clone()];
                for &(op, a, b) in steps.iter() {
                    values.push(op.eager(&values[a], &values[b])?);
                }
                values[steps.len()].local_gradients(std::slice::from_ref(&input), seed, true)
            };
            (
                out.with_optional_vjp(vec![x.clone()], backward, graph_backward),
                safe,
            )
        }))
    }
}
