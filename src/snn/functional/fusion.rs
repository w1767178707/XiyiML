//! Structural rewrites for adjacent, unbranched Conv/BatchNorm pairs.
use super::super::layer::SeqToAnn;
use crate::{
    Error, Result, Tensor,
    func::FunctionalState,
    nn::{self, Module, Sequential},
    random::Rng,
};

fn invalid() -> Error {
    Error::InvalidArgument("incompatible Conv/BatchNorm pair or mode".into())
}

#[derive(Debug)]
struct Packed {
    conv: Box<dyn Module>,
    bn: Box<dyn Module>,
    rank: usize,
    framed: bool,
}
impl Packed {
    fn run(&self, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        let apply = |m: &dyn Module, key: &str, x: &Tensor| match state {
            Some(s) => m.forward_with_state(x, &s.child(key)),
            None => m.forward(x),
        };
        let pair = |x: &Tensor| {
            apply(
                self.bn.as_ref(),
                "bn",
                &apply(self.conv.as_ref(), "conv", x)?,
            )
        };
        if self.framed || x.ndim() == self.rank + 2 {
            return pair(x);
        }
        if x.ndim() != self.rank + 3 {
            return Err(invalid());
        }
        super::seq_to_ann_forward(x, pair)
    }
}
impl Module for Packed {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.run(x, None)
    }
    fn forward_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
        self.run(x, Some(s))
    }
    fn named_children(&self) -> Vec<(String, &dyn Module)> {
        vec![
            ("conv".into(), self.conv.as_ref()),
            ("bn".into(), self.bn.as_ref()),
        ]
    }
    fn parameters(&self) -> Vec<Tensor> {
        self.conv
            .parameters()
            .into_iter()
            .chain(self.bn.parameters())
            .collect()
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.named_children()
            .into_iter()
            .flat_map(|(n, m)| {
                m.named_parameters()
                    .into_iter()
                    .map(move |(k, t)| (format!("{n}.{k}"), t))
            })
            .collect()
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        self.bn
            .named_buffers()
            .into_iter()
            .map(|(k, t)| (format!("bn.{k}"), t))
            .collect()
    }
    fn train(&mut self) {
        self.conv.train();
        self.bn.train();
    }
    fn eval(&mut self) {
        self.conv.eval();
        self.bn.eval();
    }
    fn is_training(&self) -> bool {
        self.bn.is_training()
    }
}

enum Rewrite {
    Nested(usize, Vec<Change>),
    Pack(usize),
    Conv(nn::Conv2d),
    Spatial(nn::ConvNd),
}
struct Change {
    key: String,
    next: String,
    framed: bool,
    op: Rewrite,
}

fn fold_nd(c: &nn::ConvNd, b: &nn::BatchNorm1d) -> Result<nn::ConvNd> {
    let mut config = c.config().clone();
    let n = config.out_channels;
    if b.is_training()
        || b.num_features() != n
        || b.named_buffers().len() != 3
        || !matches!(c.weight.dtype(), crate::DType::F32 | crate::DType::F64)
        || b.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .chain([b.running_mean.clone(), b.running_var.clone()])
            .chain(c.bias.clone())
            .any(|v| v.dtype() != c.weight.dtype() || v.shape() != [n])
    {
        return Err(invalid());
    }
    config.bias = true;
    let mut conv = nn::ConvNd::new(config, &mut Rng::new(0))?;
    if conv.weight.shape() != c.weight.shape() {
        return Err(invalid());
    }
    let (w, bias) = crate::amp::autocast(
        crate::amp::AutocastConfig {
            enabled: false,
            ..crate::amp::autocast_config()
        },
        || {
            crate::no_grad(|| -> Result<_> {
                let mut axes = vec![1; c.weight.ndim()];
                axes[0] = n;
                let affine = !b.parameters().is_empty();
                let std = b.running_var.add_scalar(b.eps())?.rsqrt()?;
                let scale = if affine { std.mul(&b.weight)? } else { std };
                let w = c.weight.mul(&scale.reshape(&axes)?)?;
                let centered = match &c.bias {
                    Some(v) => v.sub(&b.running_mean)?,
                    None => b.running_mean.neg()?,
                };
                let bias = centered.mul(&scale)?;
                Ok((w, if affine { bias.add(&b.bias)? } else { bias }))
            })
        },
    )?;
    if !w.data().into_iter().chain(bias.data()).all(f64::is_finite) {
        return Err(invalid());
    }
    w.set_requires_grad(c.weight.requires_grad())?;
    bias.set_requires_grad(c.bias.as_ref().is_some_and(Tensor::requires_grad))?;
    conv.weight = w;
    conv.bias = Some(bias);
    Ok(conv)
}

fn get<M: Module + 'static>(net: &Sequential, index: usize, framed: bool) -> Option<&M> {
    if framed {
        net.get_as::<SeqToAnn<M>>(index).map(|layer| &layer.module)
    } else {
        net.get_as(index)
    }
}
fn plan(net: &Sequential, train: bool) -> Result<Vec<Change>> {
    if net.is_training() != train {
        return Err(invalid());
    }
    let mut changes = vec![];
    let keys = net.iter_named().map(|(name, _)| name).collect::<Vec<_>>();
    for (i, key) in keys.iter().enumerate() {
        if let Some(nested) = net.get_as::<Sequential>(i) {
            let nested = plan(nested, train)?;
            if !nested.is_empty() {
                changes.push(Change {
                    key: key.to_string(),
                    next: String::new(),
                    framed: false,
                    op: Rewrite::Nested(i, nested),
                });
            }
            continue;
        }
        if i + 1 == keys.len() {
            continue;
        }
        for framed in [false, true] {
            let op = if let (Some(c), Some(b)) = (
                get::<nn::Conv2d>(net, i, framed),
                get::<nn::BatchNorm2d>(net, i + 1, framed),
            ) {
                if c.config().out_channels != b.num_features() || b.is_training() != train {
                    return Err(invalid());
                }
                if train {
                    Rewrite::Pack(2)
                } else {
                    Rewrite::Conv(nn::fuse_conv_bn_eval(c, b)?)
                }
            } else if let Some(c) = get::<nn::ConvNd>(net, i, framed) {
                if c.config().transposed {
                    continue;
                }
                let rank = c.config().kernel_size.len();
                let b: Option<&nn::BatchNorm1d> = match rank {
                    1 => get(net, i + 1, framed),
                    2 => get::<nn::BatchNorm2d>(net, i + 1, framed).map(|v| &**v),
                    3 => get::<nn::BatchNorm3d>(net, i + 1, framed).map(|v| &**v),
                    _ => None,
                };
                let Some(b) = b else {
                    continue;
                };
                if c.config().out_channels != b.num_features() || b.is_training() != train {
                    return Err(invalid());
                }
                if train {
                    Rewrite::Pack(rank)
                } else {
                    Rewrite::Spatial(fold_nd(c, b)?)
                }
            } else {
                continue;
            };
            changes.push(Change {
                key: key.to_string(),
                next: keys[i + 1].to_owned(),
                framed,
                op,
            });
            break;
        }
    }
    Ok(changes)
}
fn commit(net: &mut Sequential, changes: Vec<Change>) -> Result<usize> {
    let mut count = 0;
    for Change {
        key,
        next,
        framed,
        op,
    } in changes
    {
        if let Rewrite::Nested(i, changes) = op {
            count += commit(
                net.get_as_mut::<Sequential>(i).ok_or_else(invalid)?,
                changes,
            )?;
            continue;
        }
        let bn = net.replace_named(&next, nn::Identity)?;
        match op {
            Rewrite::Nested(..) => return Err(invalid()),
            Rewrite::Pack(rank) => {
                let conv = net.replace_named(&key, nn::Identity)?;
                net.replace_named(
                    &key,
                    Packed {
                        conv,
                        bn,
                        rank,
                        framed,
                    },
                )?;
            }
            Rewrite::Conv(c) if framed => {
                net.replace_named(&key, SeqToAnn::new(c))?;
            }
            Rewrite::Conv(c) => {
                net.replace_named(&key, c)?;
            }
            Rewrite::Spatial(c) if framed => {
                net.replace_named(&key, SeqToAnn::new(c))?;
            }
            Rewrite::Spatial(c) => {
                net.replace_named(&key, c)?;
            }
        }
        count += 1;
    }
    Ok(count)
}
/// Pack adjacent 1D/2D/3D pairs in a training Sequential. Raw pairs accept one
/// or two leading axes. SeqToAnn pairs keep their original layout. Registered
/// tensors are retained under the old convolution's `conv` and `bn` children.
pub fn pack_conv_bn_train_modules(net: &mut Sequential) -> Result<usize> {
    let changes = plan(net, true)?;
    commit(net, changes)
}
/// Fold evaluation pairs using frozen running statistics. Replaces each BN slot
/// with Identity to retain stable indices. Only ordinary nested Sequential
/// containers are traversed. Custom modules and mixed layouts are left intact.
pub fn fuse_conv_bn_eval_modules(net: &mut Sequential) -> Result<usize> {
    let changes = plan(net, false)?;
    commit(net, changes)
}
