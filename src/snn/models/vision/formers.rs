use super::*;

fn hidden(dim: usize, ratio: f64) -> Result<usize> {
    let width = (dim as f64 * ratio) as usize;
    product(&[dim, width])?;
    Ok(width)
}

fn spatial_mlp(dim: usize, hidden: usize, cell: Cell, rng: &mut Rng) -> Result<Sequential> {
    let mut project = |i, o| -> Result<Sequential> {
        Ok(Sequential::new()
            .add(cell.layer()?)
            .add(conv(i, o, 1, 1, true, rng)?)
            .add(norm(o)?))
    };
    let first = project(dim, hidden)?;
    let second = project(hidden, dim)?;
    if hidden == dim {
        Ok(Sequential::new()
            .add(nn::Residual { branch: first })
            .add(nn::Residual { branch: second }))
    } else {
        Ok(Sequential::new().add(nn::Residual {
            branch: first.add(second),
        }))
    }
}
fn head(
    net: &mut Sequential,
    dim: usize,
    classes: usize,
    cell: Option<Cell>,
    cifar: bool,
    rng: &mut Rng,
) -> Result<()> {
    net.push(avg(1)?).push(nn::Flatten::new(2));
    if let Some(cell) = cell {
        net.push(cell.layer()?);
    }
    let fc = nn::Linear::new(dim, classes, true, rng)?;
    if cifar {
        nn::init::trunc_normal(&fc.weight, 0., 0.02, -2., 2., rng)?;
        nn::init::zeros(fc.bias.as_ref().ok_or_else(invalid)?)?;
    }
    net.push(Readout::Mean).push_named("head", fc)?;
    Ok(())
}

#[derive(Debug, Clone, Copy)]
pub struct SpikeDrivenTransformerConfig {
    pub steps: usize,
    pub in_channels: usize,
    pub classes: usize,
    pub dim: usize,
    pub heads: usize,
    pub depth: usize,
    pub mlp_ratio: f64,
    pub pooling: [bool; 4],
    pub cell: Cell,
    pub attention_cell: Cell,
    pub attention_threshold: f64,
}
impl Default for SpikeDrivenTransformerConfig {
    fn default() -> Self {
        Self {
            steps: 4,
            in_channels: 3,
            classes: 1000,
            dim: 384,
            heads: 8,
            depth: 8,
            mlp_ratio: 4.,
            pooling: [true; 4],
            cell: standard_cell(),
            attention_cell: Cell::default(),
            attention_threshold: 0.5,
        }
    }
}
impl SpikeDrivenTransformerConfig {
    pub fn build(self, rng: &mut Rng) -> Result<Sequential> {
        let d = self.dim;
        let width = hidden(d, self.mlp_ratio)?;
        product(&[self.depth, d, width])?;
        product(&[d / 8, self.classes])?;
        check_heads(d, self.heads)?;
        let mut net = input(self.in_channels, self.steps, None)?;
        let mut prev = self.in_channels;
        for (i, out) in [d / 8, d / 4, d / 2, d].into_iter().enumerate() {
            net.push(conv(prev, out, 3, 1, true, rng)?).push(norm(out)?);
            if i < 3 {
                net.push(self.cell.layer()?);
            }
            if self.pooling[i] {
                net.push(pool(3)?);
            }
            prev = out;
        }
        let position = Sequential::new()
            .add(self.cell.layer()?)
            .add(conv(d, d, 3, 1, false, rng)?)
            .add(norm(d)?);
        net.push_named("position", nn::Residual { branch: position })?;
        for i in 0..self.depth {
            let attn = spike_driven_self_attention(
                d,
                self.heads,
                self.attention_cell,
                self.attention_threshold,
                rng,
            )?;
            let block = attn.add(spatial_mlp(d, width, self.cell, rng)?);
            net.push_named(format!("block{i}"), block)?;
        }
        head(&mut net, d, self.classes, Some(self.cell), false, rng)?;
        Ok(net)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct QkFormerConfig {
    pub steps: usize,
    pub in_channels: usize,
    pub classes: usize,
    pub dim: usize,
    pub heads: [usize; 3],
    pub depths: [usize; 3],
    pub mlp_ratio: f64,
    pub axis: QkAxis,
    pub cell: Cell,
    pub attention_cell: Cell,
    pub attention_threshold: f64,
}
impl Default for QkFormerConfig {
    fn default() -> Self {
        Self {
            steps: 4,
            in_channels: 3,
            classes: 1000,
            dim: 384,
            heads: [3, 6, 6],
            depths: [1, 2, 7],
            mlp_ratio: 4.,
            axis: QkAxis::Token,
            cell: standard_cell(),
            attention_cell: Cell::default(),
            attention_threshold: 0.5,
        }
    }
}
impl QkFormerConfig {
    pub fn qkformer_10_384() -> Self {
        Self {
            heads: [6; 3],
            ..Self::default()
        }
    }
    pub fn build(self, rng: &mut Rng) -> Result<Sequential> {
        let patch = Patch {
            kind: Kind::Qk,
            cell: self.cell,
        };
        let dims = patch.dims(self.dim, self.depths, self.mlp_ratio, self.classes)?;
        for (d, h) in dims.into_iter().zip(self.heads) {
            check_heads(d, h)?;
        }
        let mut net = input(self.in_channels, self.steps, None)?;
        let mut prev = self.in_channels;
        for (stage, d) in dims.into_iter().enumerate() {
            net.push_named(format!("embed{stage}"), patch.embed(prev, d, stage, rng)?)?;
            let width = hidden(d, self.mlp_ratio)?;
            let mut stack = Sequential::new();
            for _ in 0..self.depths[stage] {
                let heads = self.heads[stage];
                let attn = if stage == 2 {
                    spiking_self_attention(
                        d,
                        heads,
                        self.attention_cell,
                        self.attention_threshold,
                        rng,
                    )?
                } else {
                    qk_attention(
                        d,
                        heads,
                        self.axis,
                        self.attention_cell,
                        self.attention_threshold,
                        rng,
                    )?
                };
                let mlp = projection(d, width, true, rng)?
                    .add(self.cell.layer()?)
                    .add(projection(width, d, true, rng)?)
                    .add(self.cell.layer()?);
                stack
                    .push(nn::Residual { branch: attn })
                    .push(nn::Residual { branch: mlp });
            }
            net.push_named(format!("stage{stage}"), tokens(stack)?)?;
            prev = d;
        }
        head(&mut net, self.dim, self.classes, None, false, rng)?;
        Ok(net)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Qk,
    Max,
    Cifar,
}
#[derive(Clone, Copy)]
struct Patch {
    kind: Kind,
    cell: Cell,
}
impl Patch {
    fn dims(self, d: usize, depths: [usize; 3], ratio: f64, classes: usize) -> Result<[usize; 3]> {
        if d < 8 || !d.is_multiple_of(if self.kind == Kind::Cifar { 8 } else { 4 }) {
            return Err(invalid());
        }
        product(&[d, classes])?;
        let dims = [d / 4, d / 2, d];
        for (width, n) in dims.into_iter().zip(depths) {
            product(&[width, n, hidden(width, ratio)?])?;
        }
        Ok(dims)
    }
    fn embed(self, mut prev: usize, out: usize, stage: usize, rng: &mut Rng) -> Result<Sequential> {
        let first = stage == 0;
        let cifar = self.kind == Kind::Cifar;
        let qk = self.kind == Kind::Qk;
        let mut stem = Sequential::new();
        if first {
            stem.push(conv(
                prev,
                out / 2,
                3,
                if self.kind == Kind::Max { 2 } else { 1 },
                !cifar,
                rng,
            )?)
            .push(norm(out / 2)?);
            if qk {
                stem.push(pool(3)?);
            }
            prev = out / 2;
        }
        let mut main = Sequential::new();
        let mut shortcut = Sequential::new();
        if first && cifar {
            main.push(self.cell.layer()?)
                .push(conv(prev, out, 3, 1, false, rng)?)
                .push(norm(out)?);
            shortcut
                .push(self.cell.layer()?)
                .push(conv(prev, out, 1, 1, false, rng)?)
                .push(norm(out)?);
        } else {
            if first || !qk {
                stem.push(self.cell.layer()?);
            }
            let strided = first && !qk;
            main.push(conv(
                prev,
                out,
                3,
                if strided { 2 } else { 1 },
                !cifar,
                rng,
            )?)
            .push(norm(out)?);
            if !strided {
                main.push(pool(3)?);
            }
            main.push(self.cell.layer()?)
                .push(conv(out, out, 3, 1, !cifar, rng)?)
                .push(norm(out)?);
            shortcut
                .push(conv(
                    prev,
                    out,
                    1,
                    if first || qk { 2 } else { 1 },
                    !cifar,
                    rng,
                )?)
                .push(norm(out)?);
            if qk {
                main.push(self.cell.layer()?);
                shortcut.push(self.cell.layer()?);
            } else if !first {
                shortcut.push(pool(3)?);
            }
        }
        Ok(stem.add(sum(main, shortcut)?))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MaxFormerConfig {
    pub steps: usize,
    pub in_channels: usize,
    pub classes: usize,
    pub dim: usize,
    pub depths: [usize; 3],
    pub mlp_ratio: f64,
    pub cifar: bool,
    pub cell: Cell,
    pub attention_cell: Cell,
    pub attention_threshold: f64,
}
impl Default for MaxFormerConfig {
    fn default() -> Self {
        Self {
            steps: 4,
            in_channels: 3,
            classes: 1000,
            dim: 384,
            depths: [1, 2, 7],
            mlp_ratio: 4.,
            cifar: false,
            cell: standard_cell(),
            attention_cell: Cell::default(),
            attention_threshold: 0.5,
        }
    }
}
impl MaxFormerConfig {
    pub fn cifar() -> Self {
        Self {
            classes: 100,
            depths: [1, 1, 2],
            cifar: true,
            cell: Cell::default(),
            ..Self::default()
        }
    }
    pub fn build(self, rng: &mut Rng) -> Result<Sequential> {
        let kind = if self.cifar { Kind::Cifar } else { Kind::Max };
        let patch = Patch {
            kind,
            cell: self.cell,
        };
        let dims = patch.dims(self.dim, self.depths, self.mlp_ratio, self.classes)?;
        let heads = if self.cifar {
            8
        } else {
            (self.dim / 64).max(1)
        };
        check_heads(self.dim, heads)?;
        let mut net = input(self.in_channels, self.steps, None)?;
        let mut prev = self.in_channels;
        for (stage, d) in dims.into_iter().enumerate() {
            net.push_named(format!("embed{stage}"), patch.embed(prev, d, stage, rng)?)?;
            let width = hidden(d, self.mlp_ratio)?;
            for i in 0..self.depths[stage] {
                let mut block = Sequential::new();
                if stage == 2 {
                    let attn = if self.cifar {
                        let cell = self.attention_cell;
                        Sequential::new()
                            .add(cell.layer()?)
                            .add(projection(d, product(&[d, 3])?, false, rng)?)
                            .add(cell.layer()?)
                            .add(super::super::transformer::Attention {
                                heads,
                                scale: 0.125,
                            })
                            .add(threshold(cell, self.attention_threshold)?)
                            .add(projection(d, d, true, rng)?)
                    } else {
                        spiking_self_attention(
                            d,
                            heads,
                            self.attention_cell,
                            self.attention_threshold,
                            rng,
                        )?
                    };
                    block.push(tokens(
                        Sequential::new().add(nn::Residual { branch: attn }),
                    )?);
                } else if stage != 0 || !self.cifar {
                    let k = if stage == 0 {
                        7
                    } else if self.cifar {
                        3
                    } else {
                        5
                    };
                    let layer = nn::Conv2d::new(
                        nn::Conv2dConfig {
                            in_channels: d,
                            out_channels: d,
                            kernel_size: [k; 2],
                            padding: [k / 2; 2],
                            groups: d,
                            ..Default::default()
                        },
                        rng,
                    )?;
                    let branch = Sequential::new()
                        .add(self.cell.layer()?)
                        .add(SeqToAnn::new(layer))
                        .add(norm(d)?);
                    block.push(nn::Residual { branch });
                }
                block.push(spatial_mlp(d, width, self.cell, rng)?);
                net.push_named(format!("stage{stage}_{i}"), block)?;
            }
            prev = d;
        }
        head(
            &mut net,
            self.dim,
            self.classes,
            Some(self.cell),
            self.cifar,
            rng,
        )?;
        Ok(net)
    }
}
