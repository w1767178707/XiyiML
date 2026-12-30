//! Lower supported module calls to a topological program. Indices refer to
//! values (input = 0), independently of the parameter order in a snapshot.
use super::*;
use nn::{GraphFunction as F, GraphOp};

#[derive(Debug, Clone, Copy)]
enum Op {
    Linear(usize),
    Conv(usize, nn::Conv2dConfig),
    Flatten,
    Add(usize),
    Sub(usize),
    Mul(usize),
    Activation(NativeBf16Activation),
}

impl Op {
    fn right(self) -> Option<usize> {
        match self {
            Self::Add(i) | Self::Sub(i) | Self::Mul(i) => Some(i),
            _ => None,
        }
    }
}

#[derive(Debug, Default)]
pub(super) struct Program {
    ops: Vec<(usize, Op)>,
    spatial: bool,
}

impl Program {
    fn push(&mut self, x: usize, op: Op) -> usize {
        self.ops.push((x, op));
        self.ops.len()
    }

    pub(super) fn module(
        &mut self,
        module: &dyn nn::Module,
        any: &dyn std::any::Any,
        layers: &mut Vec<NativeBf16Layer>,
        input: usize,
    ) -> Result<usize> {
        use NativeBf16Activation as Act;
        if let Some(seq) = any.downcast_ref::<nn::Sequential>() {
            let mut x = input;
            for (i, (_, child)) in seq.iter_named().enumerate() {
                x = self.module(child, seq.get_any(i).expect("registered layer"), layers, x)?;
            }
            return Ok(x);
        }
        let index = layers.len();
        let op = if let Some(conv) = any.downcast_ref::<nn::Conv2d>() {
            let c = conv.config();
            let [h, w] = c.kernel_size;
            if c.groups == 0
                || !c.in_channels.is_multiple_of(c.groups)
                || !c.out_channels.is_multiple_of(c.groups)
                || conv.weight.shape() != [c.out_channels, c.in_channels / c.groups, h, w]
                || conv.bias.is_some() != c.bias
            {
                return Err(invalid(
                    "native BF16 Conv2d requires valid weights [out, in/groups, kh, kw]",
                ));
            }
            self.spatial = true;
            layers.push(NativeBf16Layer::new(conv.weight.clone(), conv.bias.clone()));
            Op::Conv(index, c)
        } else if let Some(l) = any.downcast_ref::<nn::Linear>() {
            layers.push(NativeBf16Layer::new(l.weight.clone(), l.bias.clone()));
            Op::Linear(index)
        } else if let Some(fused) = any.downcast_ref::<nn::LinearRelu>() {
            let l = &fused.linear;
            layers.push(
                NativeBf16Layer::new(l.weight.clone(), l.bias.clone()).with_activation(Act::Relu),
            );
            Op::Linear(index)
        } else if any.is::<nn::Identity>() {
            return Ok(input);
        } else if any
            .downcast_ref::<nn::Flatten>()
            .is_some_and(|f| f.start_dim() == 1)
        {
            Op::Flatten
        } else if any.is::<nn::Relu>() || any.is::<nn::Tanh>() || any.is::<nn::Sigmoid>() {
            let kind = if any.is::<nn::Relu>() {
                Act::Relu
            } else if any.is::<nn::Tanh>() {
                Act::Tanh
            } else {
                Act::Sigmoid
            };
            Op::Activation(kind)
        } else if let Some(graph) = module.forward_graph()? {
            return self.graph(&graph, layers, input);
        } else {
            return Err(invalid(format!(
                "unsupported native BF16 module {}",
                module.module_type_name()
            )));
        };
        Ok(self.push(input, op))
    }

    pub(super) fn graph(
        &mut self,
        graph: &nn::ForwardGraph<'_>,
        layers: &mut Vec<NativeBf16Layer>,
        input: usize,
    ) -> Result<usize> {
        if graph.sequence_layout().is_some()
            || graph.input_count() != 1
            || graph.output_indices().len() != 1
        {
            return Err(invalid(
                "native BF16 expects a single-input, single-output feed-forward graph",
            ));
        }
        let mut values = vec![input];
        for (i, (x, y, op)) in graph.operations().iter().enumerate() {
            let left = values[*x];
            let right = || {
                y.map(|k| values[k])
                    .ok_or_else(|| invalid("missing native BF16 branch input"))
            };
            let value = match op {
                GraphOp::Layer(m, any) if y.is_none() => self.module(*m, *any, layers, left)?,
                GraphOp::Function(F::Add) => self.push(left, Op::Add(right()?)),
                GraphOp::Function(F::Sub) => self.push(left, Op::Sub(right()?)),
                GraphOp::Function(F::Mul) => self.push(left, Op::Mul(right()?)),
                GraphOp::Function(F::FlattenRange(1, -1)) => self.push(left, Op::Flatten),
                _ => {
                    return Err(invalid(format!(
                        "unsupported native BF16 graph operation at index {i}"
                    )));
                }
            };
            values.push(value);
        }
        Ok(values[graph.output_indices()[0]])
    }

    // Fuse only single-consumer projections. An activation on one branch
    // cannot mutate the preactivation observed by another branch.
    pub(super) fn finish(&mut self, layers: &mut [NativeBf16Layer], output: usize) -> Result<()> {
        if layers.is_empty() {
            return Err(invalid(
                "native BF16 needs a Linear or Conv2d before an activation-only model can train",
            ));
        }
        let mut uses = vec![0; self.ops.len() + 1];
        uses[output] = 1;
        for &(x, op) in &self.ops {
            uses[x] += 1;
            if let Some(y) = op.right() {
                uses[y] += 1;
            }
        }
        if uses.contains(&0) || output != self.ops.len() {
            return Err(invalid("native BF16 graph has unused operations"));
        }
        let mut indices = vec![0];
        for (x, op) in std::mem::take(&mut self.ops) {
            let left = indices[x];
            if let Op::Activation(act) = op
                && uses[x] == 1
                && left > 0
                && let Op::Linear(i) | Op::Conv(i, _) = self.ops[left - 1].1
                && layers[i].activation == NativeBf16Activation::Identity
            {
                layers[i].activation = act;
                indices.push(left);
                continue;
            }
            let mapped = match op {
                Op::Add(j) => Op::Add(indices[j]),
                Op::Sub(j) => Op::Sub(indices[j]),
                Op::Mul(j) => Op::Mul(indices[j]),
                _ => op,
            };
            indices.push(self.push(left, mapped));
        }
        if self
            .ops
            .iter()
            .enumerate()
            .all(|(i, &(x, op))| x == i && matches!(op,Op::Linear(k) if k==i))
        {
            self.ops.clear(); // Dense chains retain compatibility with older workers.
        }
        Ok(())
    }

    pub(super) fn extended(&self) -> bool {
        !self.ops.is_empty()
    }

    pub(super) fn grouped(&self) -> bool {
        self.ops
            .iter()
            .any(|(_, op)| matches!(op,Op::Conv(_,c) if c.groups>1))
    }

    // Batch-independent checkpoint signature. Kernel shape, activation and
    // sharing are already encoded by the corresponding parameter layouts.
    pub(super) fn signature(&self, dst: &mut Vec<i64>) {
        for &(x, op) in &self.ops {
            dst.push(x as i64);
            match op {
                Op::Linear(i) => dst.extend([0, i as i64]),
                Op::Conv(i, c) => {
                    dst.extend([1, i as i64, c.groups as i64]);
                    for pair in [c.stride, c.padding, c.dilation] {
                        dst.extend(pair.map(|v| v as i64));
                    }
                }
                Op::Flatten => dst.push(2),
                Op::Add(i) => dst.extend([3, i as i64]),
                Op::Sub(i) => dst.extend([4, i as i64]),
                Op::Mul(i) => dst.extend([5, i as i64]),
                Op::Activation(a) => dst.push(5 + a as i64),
            }
        }
    }

    pub(super) fn shape(&self, xs: &[usize], layers: &[Layout]) -> Result<Binding> {
        let input = Shape::new(xs.to_vec(), self.spatial)?;
        if !self.extended() {
            if input.cols != layers[0].weight[1] {
                return Err(invalid(
                    "native BF16 input feature count differs from the weight",
                ));
            }
            for l in layers {
                check_size(input.rows, l.weight[0])?;
            }
            let mut dims = xs.to_vec();
            *dims.last_mut().unwrap() = layers.last().unwrap().weight[0];
            return Ok(Binding {
                output: Shape::new(dims, false)?,
                input,
                metadata: vec![],
            });
        }
        let mut metadata = vec![input.rows as u32, input.cols as u32];
        let mut shapes = vec![input.clone()];
        for &(x, op) in &self.ops {
            let a = &shapes[x];
            let mut spec = [0u32; 17];
            spec[1] = x as u32;
            let output = match op {
                Op::Conv(i, c) => {
                    let [batch, ch, h, w] = a.image()?;
                    if ch != c.in_channels {
                        return Err(invalid("native BF16 Conv2d channel mismatch"));
                    }
                    let [kh, kw] = c.kernel_size;
                    let [sh, sw] = c.stride;
                    let [ph, pw] = c.padding;
                    let [dh, dw] = c.dilation;
                    let oh = extent(h, kh, sh, ph, dh)?;
                    let ow = extent(w, kw, sw, pw, dw)?;
                    let out = Shape::new(vec![batch, c.out_channels, oh, ow], true)?;
                    if c.groups == 1 {
                        check_size(out.rows, layers[i].weight[1])?;
                    }
                    spec[0] = 1;
                    spec[2] = i as u32;
                    spec[5..].copy_from_slice(
                        &[h, w, oh, ow, kh, kw, sh, sw, ph, pw, dh, dw].map(|v| v as u32),
                    );
                    out
                }
                Op::Linear(i) => {
                    if a.spatial || a.cols != layers[i].weight[1] {
                        return Err(invalid(
                            "Linear expects matching final features, use Flatten after Conv2d",
                        ));
                    }
                    let mut dims = a.dims.clone();
                    *dims.last_mut().unwrap() = layers[i].weight[0];
                    spec[2] = i as u32;
                    Shape::new(dims, false)?
                }
                Op::Flatten => {
                    if a.dims.len() < 2 {
                        return Err(invalid("Flatten(1) requires at least two dimensions"));
                    }
                    spec[0] = 2;
                    spec[5] = u32::from(a.spatial);
                    Shape::new(vec![a.dims[0], a.rows * a.cols / a.dims[0]], false)?
                }
                Op::Activation(kind) => {
                    spec[0] = 5 + kind as u32;
                    a.clone()
                }
                Op::Add(y) | Op::Sub(y) | Op::Mul(y) => {
                    if a != &shapes[y] {
                        return Err(invalid(
                            "native BF16 branches require identical shapes without broadcasting",
                        ));
                    }
                    spec[0] = match op {
                        Op::Add(_) => 3,
                        Op::Sub(_) => 4,
                        _ => 5,
                    };
                    spec[2] = y as u32;
                    a.clone()
                }
            };
            spec[3] = output.rows as u32;
            spec[4] = output.cols as u32;
            metadata.extend(spec);
            shapes.push(output);
        }
        Ok(Binding {
            input,
            output: shapes.pop().unwrap(),
            metadata,
        })
    }
}

fn extent(n: usize, k: usize, s: usize, p: usize, d: usize) -> Result<usize> {
    if [s, p, d].iter().any(|&v| v > i32::MAX as usize) {
        return Err(invalid("oversized native BF16 convolution settings"));
    }
    let receptive = d.checked_mul(k - 1).and_then(|v| v.checked_add(1));
    p.checked_mul(2)
        .and_then(|v| v.checked_add(n))
        .filter(|&v| v <= u32::MAX as usize)
        .and_then(|v| v.checked_sub(receptive?))
        .and_then(|v| v.checked_div(s))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| invalid("invalid native BF16 convolution output size"))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Shape {
    pub dims: Vec<usize>,
    pub rows: usize,
    cols: usize,
    spatial: bool,
}

impl Shape {
    fn new(dims: Vec<usize>, spatial: bool) -> Result<Self> {
        let axis = if spatial {
            1
        } else {
            dims.len().saturating_sub(1)
        };
        if dims.is_empty() || (spatial && dims.len() != 4) {
            return Err(invalid("expected nonempty input, Conv2d requires NCHW"));
        }
        let cols = dims[axis];
        let rows = dims
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != axis)
            .try_fold(1usize, |n, (_, d)| n.checked_mul(*d))
            .ok_or_else(|| invalid("native BF16 dimensions overflow"))?;
        check_size(rows, cols)?;
        Ok(Self {
            dims,
            rows,
            cols,
            spatial,
        })
    }
    fn image(&self) -> Result<[usize; 4]> {
        if !self.spatial {
            return Err(invalid("Conv2d requires a spatial input"));
        }
        self.dims
            .as_slice()
            .try_into()
            .map_err(|_| invalid("expected NCHW"))
    }

    pub fn pack(&self, x: &Tensor) -> Result<Vec<u16>> {
        if self.spatial {
            packed(&x.permute(&[0, 2, 3, 1])?)
        } else {
            packed(x)
        }
    }
    pub fn read(&self, r: &mut ChildStdout) -> io::Result<Tensor> {
        if self.spatial {
            let [n, c, h, w] = self.dims[..] else {
                unreachable!()
            };
            read_tensor(r, &[n, h, w, c])?
                .permute(&[0, 3, 1, 2])
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
        } else {
            read_tensor(r, &self.dims)
        }
    }
}

#[derive(Debug)]
pub(super) struct Binding {
    pub input: Shape,
    pub output: Shape,
    pub metadata: Vec<u32>,
}
