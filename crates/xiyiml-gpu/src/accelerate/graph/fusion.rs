use super::*;

/// Static fusion decisions for a compiled device graph. Gated kernels use
/// the unfused broadcast path when their runtime shapes differ.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct FusionReport {
    pub affine_relu: usize,
    pub gated_products: usize,
    pub gated_residuals: usize,
    pub spike_means: usize,
    /// Inference candidates subject to runtime layout and size checks.
    pub conv_resize_candidates: usize,
    pub transposed_products: usize,
    pub packed_attention: usize,
    /// Closed sub, square, flatten and mean chains. Broadcast inputs retain
    /// the ordinary graph operations at runtime.
    pub mse_candidates: usize,
    /// Number of intermediate elementwise tensors elided per forward.
    pub pointwise_eliminated: usize,
}

impl Accelerated<'_> {
    /// Inspect which patterns were recognized without running a forward pass.
    pub fn fusion_report(&self) -> FusionReport {
        let mut report = FusionReport::default();
        let ops = match &self.plan {
            Plan::Mlp { layers, .. } => {
                report.affine_relu = layers.len().saturating_sub(1);
                return report;
            }
            Plan::Chain(ops) => ops,
            Plan::Graph(ops, routing) => {
                report.spike_means = routing.spike_means;
                report.conv_resize_candidates = routing.resizes.len();
                report.transposed_products = routing.products.len();
                for s in &routing.steps {
                    match s.op {
                        Op::Gated(_, Some(_)) => report.gated_residuals += 1,
                        Op::Gated(_, None) => report.gated_products += 1,
                        Op::Pointwise(ref chain) => report.pointwise_eliminated += chain.len() - 1,
                        Op::Attention(_, _, 1.., _) => report.packed_attention += 1,
                        Op::FusedMse => report.mse_candidates += 1,
                        _ => {}
                    }
                }
                ops
            }
        };
        report.affine_relu = ops
            .iter()
            .filter(|op| matches!(op, Kernel::Linear(_, _, true) | Kernel::Conv(_, true)))
            .count();
        report
    }
}

impl Step {
    // The low byte is the ordinary map opcode. Slot zero is the region input,
    // slots 1..=8 are local results. A nonzero high byte marks a binary op.
    fn instruction(
        &self,
        layers: &[Kernel<'_>],
        slot: impl Fn(usize) -> Option<u32>,
    ) -> Option<(u32, f32, f32)> {
        let a = slot(self.a)?;
        if let Some(b) = self.b {
            let op = match self.op {
                Op::Function(F::Add) => 32,
                Op::Function(F::Sub) => 33,
                Op::Function(F::Mul) => 34,
                Op::Function(F::Div) => 35,
                Op::Function(F::Minimum) => 36,
                Op::Function(F::Maximum) => 37,
                Op::Function(F::Atan2) => 61,
                Op::Function(F::LogAddExp) => 64,
                Op::Function(F::LogAddExp2) => 65,
                Op::Function(F::Hypot) => 66,
                _ => return None,
            };
            Some((op | (a << 8) | ((slot(b)? + 1) << 16), 0., 0.))
        } else {
            let (op, s, t) = self.scalar(layers)?;
            Some((op | (a << 8), s, t))
        }
    }

    pub(super) fn scalar(&self, layers: &[Kernel<'_>]) -> Option<(u32, f32, f32)> {
        let f = match self.op {
            Op::Layer(index) => {
                if let Kernel::Act(act) = layers[index] {
                    return act.params().ok();
                }
                return None;
            }
            Op::Function(ref f) => f,
            _ => return None,
        };
        let op = match *f {
            F::Affine(a, b) | F::Clamp(a, b) => {
                let (a, b) = (a as f32, b as f32);
                let clamp = matches!(f, F::Clamp(..));
                return (a.is_finite() && b.is_finite() && (!clamp || a <= b)).then_some((
                    if clamp { 60 } else { 15 },
                    a,
                    b,
                ));
            }
            F::Abs => 16,
            F::Square => 17,
            F::Sqrt => 18,
            F::Exp => 19,
            F::Log => 20,
            F::Sin => 21,
            F::Cos => 22,
            F::Reciprocal => 23,
            F::Rsqrt => 24,
            F::Floor => 25,
            F::Ceil => 26,
            F::Round => 27,
            F::Sign => 28,
            F::Trunc => 42,
            F::Frac => 43,
            F::Neg => 44,
            F::Exp2 => 45,
            F::Log2 => 46,
            F::Log10 => 47,
            F::Log1p => 48,
            F::Expm1 => 49,
            F::Tan => 50,
            F::Atan => 51,
            F::Sinh => 52,
            F::Cosh => 53,
            F::Erf => 54,
            F::Asin => 55,
            F::Acos => 56,
            F::Asinh => 57,
            F::Acosh => 58,
            F::Atanh => 59,
            F::Tanhshrink => 62,
            F::Powf(p) => return Some((63, map::exponent(p).ok()?, 0.)),
            _ => return None,
        };
        Some((op, 0., 0.))
    }

    fn other(&self, input: usize) -> Option<usize> {
        let b = self.b?;
        if self.a == input {
            Some(b)
        } else if b == input {
            Some(self.a)
        } else {
            None
        }
    }
    fn alias(&mut self, input: usize) {
        self.op = Op::Alias;
        self.a = input;
        self.b = None;
    }
}

impl Routing {
    // Only collapse closed, single-input regions. A second external tensor
    // could require broadcasting. Escaping internal values must stay live.
    fn fuse_branches(&mut self, layers: &[Kernel<'_>], uses: &[usize]) {
        for start in 0..self.steps.len() {
            let root = self.steps[start].a;
            let slot = |i: usize| {
                if i == root {
                    Some(0)
                } else {
                    i.checked_sub(start).filter(|&v| v > 0).map(|v| v as u32)
                }
            };
            let mut program = Vec::new();
            let mut pending = 0;
            let mut closed = 0;
            let mut binary = false;
            for (j, step) in self.steps[start..].iter().take(8).enumerate() {
                let Some(op) = step.instruction(layers, slot) else {
                    break;
                };
                if uses[start + j + 1] == 0 {
                    break;
                }
                pending -=
                    usize::from(step.a != root) + usize::from(step.b.is_some_and(|b| b != root));
                program.push(op);
                binary |= step.b.is_some();
                if pending == 0 && binary {
                    closed = j + 1;
                }
                pending += uses[start + j + 1];
            }
            if closed < 3 {
                continue;
            }
            program.truncate(closed);
            for s in &mut self.steps[start..start + closed] {
                s.alias(root);
            }
            self.steps[start + closed - 1].op = Op::Pointwise(program);
        }
    }

    pub(super) fn optimize(&mut self, layers: &mut [Kernel<'_>]) {
        let mut uses = vec![0; self.steps.len() + 1];
        for &output in self.outputs.iter().chain(&self.state_slots) {
            uses[output] += 1;
        }
        let mut consumer = vec![None; uses.len()];
        for (position, s) in self.steps.iter().enumerate() {
            uses[s.a] += 1;
            consumer[s.a] = Some(position);
            if let Some(b) = s.b {
                uses[b] += 1;
                consumer[b] = Some(position);
            }
            if let Some(v) = s.op.third() {
                uses[v] += 1;
            }
        }
        self.pack_heads(&uses);
        // Keep every graph slot, including the scalar result. A saved output,
        // a state edge or a second consumer of any intermediate prevents fusion.
        let only = |i: usize| (uses[i + 1] == 1).then_some(consumer[i + 1]).flatten();
        for i in 0..self.steps.len() {
            if matches!(self.steps[i].op, Op::Function(F::Sub))
                && let Some(square) = only(i)
                && matches!(self.steps[square].op, Op::Function(F::Square))
                && let Some(flat) = only(square)
                && matches!(&self.steps[flat].op, Op::Function(F::Reshape(dims)) if dims == &[-1])
                && let Some(mean) = only(flat)
                && matches!(self.steps[mean].op, Op::Function(F::Mean(0 | -1, false)))
            {
                self.steps[i].op = Op::FusedMse;
                for j in [square, flat, mean] {
                    self.steps[j].op = Op::Alias;
                }
            }
        }
        for i in 0..self.steps.len().saturating_sub(1) {
            if uses[i + 1] != 1 {
                continue;
            }
            let Op::Layer(layer) = self.steps[i].op else {
                continue;
            };
            // Follow the sole consumer across independent branches. Only a pure
            // activation can be deferred to the product without changing state.
            if let Kernel::Act(act) = layers[layer]
                && let Some(j) = consumer[i + 1]
                && matches!(self.steps[j].op, Op::Function(F::Mul))
                && let Some(value) = self.steps[j].other(i + 1)
            {
                let mut residual = None;
                if uses[j + 1] == 1
                    && let Some(add) = self.steps.get_mut(j + 1)
                    && matches!(add.op, Op::Function(F::Add))
                    && let Some(skip) = add.other(j + 1)
                {
                    residual = Some(skip);
                    add.alias(j + 1);
                }
                self.steps[i].op = Op::Alias;
                let next = &mut self.steps[j];
                next.a = i + 1;
                next.b = Some(value);
                next.op = Op::Gated(act, residual);
                continue;
            }
            let next = &mut self.steps[i + 1];
            if next.a != i + 1 || self.reused[layer] {
                continue;
            }
            if let Op::Layer(k) = next.op
                && matches!(layers[k], Kernel::Act(Activation::Relu))
                && let Kernel::Linear(_, _, flag) | Kernel::Conv(_, flag) = &mut layers[layer]
            {
                *flag = true;
                next.alias(i + 1);
            } else if let Op::Function(F::Mean(axis, false)) = next.op
                && let Kernel::Spikes(_, mode, rate)
                | Kernel::Srm(_, mode, rate)
                | Kernel::Dynamics(_, mode, rate)
                | Kernel::Cable(_, mode, rate) = &mut layers[layer]
                && !*rate
                && matches!(
                    (*mode, axis),
                    (StepMode::BatchFirst, 1) | (StepMode::TimeMajor, 0) | (StepMode::TimeLast, -1)
                )
            {
                self.spike_means += 1;
                *rate = true;
                next.alias(i + 1);
            }
        }
        for (i, step) in self.steps.iter().enumerate() {
            let Op::Layer(layer) = step.op else { continue };
            let Kernel::Conv(conv, _) = &layers[layer] else {
                continue;
            };
            if conv.padding.is_some() || uses[i + 1] != 1 {
                continue;
            }
            let mut up = i + 1;
            if let Some(s) = self.steps.get(up)
                && matches!(s.op, Op::Alias)
                && s.a == up
                && uses[up + 1] == 1
            {
                up += 1;
            }
            if let Some(s) = self.steps.get(up)
                && s.a == up
                && matches!(s.op, Op::Function(F::Interpolate(_)))
            {
                let padded = uses[up + 1] == 1
                    && self
                        .steps
                        .get(up + 1)
                        .is_some_and(|s| s.a == up + 1 && matches!(s.op, Op::Function(F::Pad(..))));
                self.resizes.push((i, up, up + usize::from(padded)));
            }
        }
        for (i, pair) in self.steps.windows(2).enumerate() {
            if uses[i + 1] != 1
                || !matches!(pair[0].op, Op::Function(F::Transpose(..)))
                || !matches!(pair[1].op, Op::Function(F::Matmul))
                || pair[1].b != Some(i + 1)
            {
                continue;
            }
            let reduce = uses[i + 2] == 1
                && self.steps.get(i + 2).is_some_and(|s| {
                    s.a == i + 2
                        && matches!(s.op, Op::Function(F::Mean(1 | -2, _) | F::Sum(1 | -2, _)))
                });
            self.products.push((i, reduce));
        }
        self.fuse_branches(layers, &uses);
        // Fuse forward only along single-consumer edges. Shared values stay materialized.
        for i in 0..self.steps.len() {
            let Some(op) = self.steps[i].scalar(layers) else {
                continue;
            };
            let mut last = i;
            let mut chain = vec![op];
            while chain.len() < 8 && uses[last + 1] == 1 {
                let Some(next) = consumer[last + 1] else {
                    break;
                };
                let Some(op) = self.steps[next].scalar(layers) else {
                    break;
                };
                chain.push(op);
                self.steps[last].op = Op::Alias;
                last = next;
            }
            if last != i {
                self.steps[last].op = Op::Pointwise(chain);
            }
        }
    }
}

impl GpuTensor {
    /// Evaluate activation(self) * value with an optional residual connection.
    pub fn gated_mul(
        &self,
        act: Activation,
        value: &Self,
        residual: Option<&Self>,
    ) -> Result<Self> {
        let gpu = &self.gpu;
        gpu.check(value)?;
        if let Some(skip) = residual {
            gpu.check(skip)?;
        }
        if self.shape != value.shape || residual.is_some_and(|s| s.shape != self.shape) {
            return gpu.segment(|| {
                let out = self.activate(act)?.mul(value)?;
                if let Some(skip) = residual {
                    out.add(skip)
                } else {
                    Ok(out)
                }
            });
        }
        let out = gpu.allocate(self.shape())?;
        let (args, grid) = self.gate_args(act, residual.is_some())?;
        gpu.record(|e| {
            gpu.dispatch(
                e,
                &gpu.0.gates[0],
                &args,
                &[
                    &self.buffer,
                    &value.buffer,
                    &out.buffer,
                    residual.map_or(&gpu.0.dummy, |x| &x.buffer),
                ],
                grid,
            )
        })?;
        Ok(out)
    }

    fn gate_args(&self, act: Activation, skip: bool) -> Result<([u32; 32], [u32; 2])> {
        let (op, a, b) = act.params()?;
        let mut p = [0; 32];
        p[..6].copy_from_slice(&[
            self.numel() as u32,
            op,
            skip as u32,
            0,
            a.to_bits(),
            b.to_bits(),
        ]);
        let groups = p[0].div_ceil(256);
        Ok((p, [groups.min(65535), groups.div_ceil(65535)]))
    }

    pub(super) fn gated_vjp(
        &self,
        act: Activation,
        value: &Self,
        dy: &Self,
    ) -> Result<(Self, Self)> {
        if self.shape != value.shape || self.shape != dy.shape {
            let gate = self.activate(act)?;
            let product = gate.mul(value)?;
            let seed = dy.fold_to(product.shape())?;
            let dg = seed.mul(value)?.fold_to(self.shape())?;
            return Ok((self.activation_vjp(act, &dg)?, seed.mul(&gate)?));
        }
        let gpu = &self.gpu;
        let dg = gpu.allocate(self.shape())?;
        let dv = gpu.allocate(self.shape())?;
        let (args, grid) = self.gate_args(act, false)?;
        gpu.record(|e| {
            gpu.dispatch(
                e,
                &gpu.0.gates[1],
                &args,
                &[
                    &self.buffer,
                    &value.buffer,
                    &dg.buffer,
                    &dy.buffer,
                    &dv.buffer,
                ],
                grid,
            )
        })?;
        Ok((dg, dv))
    }
}
