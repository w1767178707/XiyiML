use super::*;
use nn::ModuleExt;

const RESOLUTIONS: [usize; 8] = [32, 32, 16, 16, 16, 8, 8, 8];

fn spike(alpha: f64) -> Result<SpikingLayer> {
    Cell {
        kind: CellKind::Lif {
            tau: 1.25,
            decay_input: false,
        },
        config: NeuronConfig {
            threshold: 0.5,
            detach_reset: true,
            surrogate: Surrogate::DSpike { alpha },
            ..Default::default()
        },
    }
    .layer()
}

#[derive(Debug, Clone, Copy)]
pub enum DgsDirection {
    Smaller,
    Keep,
    Larger,
}
impl DgsDirection {
    fn delta(self) -> f64 {
        match self {
            Self::Smaller => -0.2,
            Self::Keep => 0.,
            Self::Larger => 0.2,
        }
    }
}

/// The learned three-way softmax for one active DGS search group.
#[derive(Debug, Clone)]
pub struct DgsControl {
    logits: Tensor,
    stage: Tensor,
}
impl Module for DgsControl {
    fn parameters(&self) -> Vec<Tensor> {
        vec![self.logits.clone()]
    }
    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("logits".into(), self.logits.clone())]
    }
    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        vec![("stage".into(), self.stage.clone())]
    }
    fn forward(&self, _: &Tensor) -> Result<Tensor> {
        self.logits.softmax_dim(0)
    }
    fn forward_with_state(&self, _: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
        s.get("logits")?.softmax_dim(0)
    }
}

#[derive(Debug)]
struct Group {
    name: String,
    paths: [[String; 2]; 3],
    control: DgsControl,
    pair: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct SpikeDhsConfig {
    pub in_channels: usize,
    pub steps: usize,
    pub classes: usize,
    /// Channels produced by one edge in a level-zero cell.
    pub width: usize,
    pub auxiliary: [usize; 2],
}
impl Default for SpikeDhsConfig {
    fn default() -> Self {
        Self {
            in_channels: 3,
            steps: 6,
            classes: 100,
            width: 48,
            auxiliary: [128, 768],
        }
    }
}

fn classifier(input: usize, classes: usize, rng: &mut Rng) -> Result<Sequential> {
    Ok(Sequential::new()
        .add(nn::Flatten::new(2))
        .add(nn::Linear::new(input, classes, true, rng)?)
        .add(SeqToAnn::new(nn::BatchNorm1d::new(classes, 1e-5, 0.1)?))
        .add(Readout::Mean))
}
impl SpikeDhsConfig {
    /// Eight CIFAR cells at resolutions 32, 16 and 8, with the training head after cell six.
    pub fn build(self, rng: &mut Rng) -> Result<SpikeDhs> {
        let [a, b] = self.auxiliary;
        let stem = product(&[3, self.width])?;
        let last = product(&[4, stem])?;
        product(&[last, last, 9])?;
        product(&[self.in_channels, stem, 9, self.steps])?;
        product(&[last, a])?;
        product(&[4, a, b])?;
        product(&[last, self.classes])?;
        product(&[b, self.classes])?;
        let mut net = SpikeDhs::stem(self.in_channels, stem, rng)?;
        net.config = Some(self);
        let mut previous = [stem, stem];
        for (i, mult) in [1, 1, 2, 2, 2, 4, 4, 4].into_iter().enumerate() {
            let width = self.width * mult;
            for j in 0..3 {
                let [left, right] = if j < 2 { previous } else { [width, width] };
                net.add_group(format!("cell{i}_{j}"), left, Some(right), width, rng)?;
            }
            previous = [previous[1], 3 * width];
        }
        let aux = Sequential::new()
            .add(SeqToAnn::new(nn::AvgPool2d::new([5; 2], [3; 2], [0; 2])?))
            .add(spike(3.)?)
            .add(conv(last, a, 1, 1, true, rng)?)
            .add(norm(a)?)
            .add(spike(3.)?)
            .add(SeqToAnn::new(nn::Conv2d::new(
                nn::Conv2dConfig {
                    in_channels: a,
                    out_channels: b,
                    kernel_size: [2; 2],
                    padding: [0; 2],
                    bias: true,
                    ..Default::default()
                },
                rng,
            )?))
            .add(norm(b)?)
            .add(spike(3.)?)
            .add(classifier(b, self.classes, rng)?);
        let head = Sequential::new()
            .add(avg(1)?)
            .add(spike(3.)?)
            .add(classifier(last, self.classes, rng)?);
        net.layers
            .push_named("aux", aux)?
            .push_named("head", head)?;
        Ok(net)
    }
}

/// SpikeDHS classifier or independent search stem / cell. DGS logits, selected
/// surrogate slopes and search mode are all included in the state dictionary.
#[derive(Debug)]
pub struct SpikeDhs {
    layers: Sequential,
    groups: Vec<Group>,
    split: Option<usize>,
    config: Option<SpikeDhsConfig>,
}

/// Captures the current surrogate slopes and borrows active branch parameters.
#[derive(Debug)]
pub struct SpikeDhsGraph<'a> {
    net: &'a SpikeDhs,
    input: Input,
    downsample: SeqToAnn<nn::MaxPool2d>,
    spikes: Vec<Vec<SpikingLayer>>,
}

/// Main classifier snapshot outside a search stage.
pub type FixedSpikeDhs<'a> = SpikeDhsGraph<'a>;

impl SpikeDhsGraph<'_> {
    /// Main classifier. Inactive branches and the auxiliary head are excluded.
    pub fn graph<'a>(&'a self) -> Result<nn::ForwardGraph<'a>> {
        self.build(false)
    }

    /// Both classifier heads in training mode. Output order is main, auxiliary.
    pub fn graph_with_aux(&self) -> Result<nn::ForwardGraph<'_>> {
        if !self.net.is_training() {
            return Err(Error::InvalidArgument(
                "auxiliary head requires training mode".into(),
            ));
        }
        self.build(true)
    }

    fn build<'a>(&'a self, aux: bool) -> Result<nn::ForwardGraph<'a>> {
        let layers = &self.net.layers;
        nn::ForwardGraph::build_multi(1, |g, inputs| {
            let x = g.apply(inputs[0], &self.input)?;
            // DGS controls read only their own logits. Share one scalar
            // placeholder across all groups, without any input gradient.
            let control_input = if self.spikes[0].len() == 3 {
                let flat = g.reshape(x, &[-1])?;
                let scalar = g.select(flat, 0, 0)?;
                Some(g.detach(scalar)?)
            } else {
                None
            };
            let group = |g: &mut nn::ForwardGraph<'a>, index: usize, x, y| {
                let block = &self.net.groups[index];
                let cells = &self.spikes[index];
                let weights = control_input
                    .map(|input| g.apply_child(input, layers, &block.name))
                    .transpose()?;
                let mut sum = None;
                for (i, cell) in cells.iter().enumerate() {
                    let paths = &block.paths[if weights.is_some() { i } else { 1 }];
                    let mut z = g.apply_child(x, layers, &paths[0])?;
                    if let Some(y) = y {
                        let right = g.apply_child(y, layers, &paths[1])?;
                        z = g.add(z, right)?;
                    }
                    let mut z = g.apply(z, cell)?;
                    if let Some(w) = weights {
                        let weight = g.select(w, 0, i as isize)?;
                        z = g.mul(z, weight)?;
                    }
                    sum = Some(if let Some(prev) = sum {
                        g.add(prev, z)?
                    } else {
                        z
                    });
                }
                sum.ok_or_else(invalid)
            };
            let mut u = group(g, 0, x, None)?;
            let mut v = u;
            let mut auxiliary = None;
            let (mut hu, mut hv) = (32, 32);
            for (i, size) in RESOLUTIONS.into_iter().enumerate() {
                let mut resize = |x, h| {
                    if h == size {
                        return Ok(x);
                    }
                    // Every change is an exact factor of two. Nearest samples
                    // (2*i,2*j), identical to a stride-two 1x1 pooling window.
                    if h != size * 2 {
                        return Err(invalid());
                    }
                    g.apply(x, &self.downsample)
                };
                let a = resize(u, hu)?;
                let b = resize(v, hv)?;
                let p = group(g, 1 + 3 * i, a, Some(b))?;
                let q = group(g, 2 + 3 * i, a, Some(b))?;
                let r = group(g, 3 + 3 * i, p, Some(q))?;
                u = v;
                let pq = g.concat(p, q, 2)?;
                v = g.concat(pq, r, 2)?;
                if aux && i == 5 {
                    auxiliary = Some(g.apply_child(v, layers, "aux")?);
                }
                (hu, hv) = (hv, size);
            }
            let mut outputs = vec![g.apply_child(v, layers, "head")?];
            outputs.extend(auxiliary);
            Ok(outputs)
        })
    }
}

impl SpikeDhs {
    /// Snapshot the current fixed classifier. Finish any active DGS stage
    /// first. Recreate the snapshot after changing slopes or loading weights.
    pub fn fixed_classifier(&self) -> Result<FixedSpikeDhs<'_>> {
        self.snapshot(false)
    }

    /// Capture a DGS training stage. Rebuild after each stage transition.
    /// Weights and logits remain trainable through the returned graph.
    pub fn search_classifier(&self) -> Result<SpikeDhsGraph<'_>> {
        self.snapshot(true)
    }

    fn snapshot(&self, search: bool) -> Result<SpikeDhsGraph<'_>> {
        let cfg = self.config.ok_or_else(invalid)?;
        let mut spikes = Vec::with_capacity(self.groups.len());
        for group in &self.groups {
            let stage = group.control.stage.data();
            if stage[1] != f64::from(search) || !stage[0].is_finite() || stage[0] < 0.2 - 1e-5 {
                return Err(Error::InvalidArgument(
                    "DGS stage does not match the requested classifier".into(),
                ));
            }
            let alpha = stage[0];
            spikes.push(if search {
                vec![
                    spike((alpha - 0.2).max(f64::EPSILON))?,
                    spike(alpha)?,
                    spike(alpha + 0.2)?,
                ]
            } else {
                vec![spike(alpha)?]
            });
        }
        Ok(SpikeDhsGraph {
            net: self,
            downsample: SeqToAnn::new(nn::MaxPool2d::new([1; 2], [2; 2], [0; 2])?),
            input: Input {
                channels: cfg.in_channels,
                steps: SequenceSteps::new(cfg.steps)?,
                size: Some([32; 2]),
            },
            spikes,
        })
    }

    pub fn stem(input: usize, output: usize, rng: &mut Rng) -> Result<Self> {
        let mut net = Self {
            layers: Sequential::new(),
            groups: vec![],
            split: None,
            config: None,
        };
        net.add_group("stem".into(), input, None, output, rng)?;
        Ok(net)
    }
    /// The two inputs may be passed separately to `forward_pair` or concatenated along channels.
    pub fn cell(first: usize, second: usize, output: usize, rng: &mut Rng) -> Result<Self> {
        let mut net = Self {
            layers: Sequential::new(),
            groups: vec![],
            split: Some(first),
            config: None,
        };
        net.add_group("cell".into(), first, Some(second), output, rng)?;
        Ok(net)
    }
    fn add_group(
        &mut self,
        name: String,
        left: usize,
        right: Option<usize>,
        out: usize,
        rng: &mut Rng,
    ) -> Result<()> {
        product(&[left, out, 9])?;
        if let Some(right) = right {
            product(&[right, out, 9])?;
        }
        let control = DgsControl {
            logits: Tensor::parameter(vec![0.001; 3], [3])?,
            stage: Tensor::new(vec![3., 0.], [2])?,
        };
        self.layers.push_named(name.clone(), control.clone())?;
        let paths = std::array::from_fn(|i| {
            std::array::from_fn(|j| format!("{name}_{}{j}", ["s", "m", "b"][i]))
        });
        for names in &paths {
            for (path, input) in names.iter().zip(std::iter::once(left).chain(right)) {
                let path_layer = Sequential::new()
                    .add(conv(input, out, 3, 1, true, rng)?)
                    .add(norm(out)?);
                self.layers.push_named(path, path_layer)?;
            }
        }
        self.groups.push(Group {
            name,
            paths,
            control,
            pair: right.is_some(),
        });
        Ok(())
    }
    fn layer(&self, key: &str) -> Result<&dyn Module> {
        self.layers.get_named(key).ok_or_else(invalid)
    }
    /// One trainable three-way logit tensor per search group, in stem then cell order.
    pub fn dgs_logits(&self) -> Vec<Tensor> {
        self.groups
            .iter()
            .map(|g| g.control.logits.clone())
            .collect()
    }
    pub fn dgs_slopes(&self) -> Vec<f64> {
        self.groups
            .iter()
            .map(|g| g.control.stage.data()[0])
            .collect()
    }
    pub fn dgs_init_stage(&self) -> Result<()> {
        for group in &self.groups {
            for i in 0..=usize::from(group.pair) {
                let saved = self.layer(&group.paths[1][i])?.state_dict();
                for k in [0, 2] {
                    self.layer(&group.paths[k][i])?.load_state_dict(&saved)?;
                }
            }
            let c = &group.control;
            c.logits.assign(&[0.001; 3])?;
            c.stage.assign(&[c.stage.data()[0], 1.])?;
        }
        self.requires_grad_(true)
    }
    pub fn dgs_finish_stage(&self, directions: &[DgsDirection]) -> Result<()> {
        if directions.len() != self.groups.len() {
            return Err(invalid());
        }
        for (g, dir) in self.groups.iter().zip(directions) {
            let alpha = g.control.stage.data()[0];
            g.control
                .stage
                .assign(&[(alpha + dir.delta()).max(0.2), 0.])?;
        }
        Ok(())
    }
    fn apply(&self, name: &str, x: &Tensor, state: Option<&FunctionalState<'_>>) -> Result<Tensor> {
        let layer = self.layer(name)?;
        match state {
            Some(s) => layer.forward_with_state(x, &s.child(name)),
            None => layer.forward(x),
        }
    }
    fn group(
        &self,
        index: usize,
        x: &Tensor,
        y: Option<&Tensor>,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<Tensor> {
        let g = &self.groups[index];
        let dims = x.shape();
        if dims.len() != 5 || dims.contains(&0) || !x.dtype().is_floating() || y.is_some() != g.pair
        {
            return Err(invalid());
        }
        if let Some(y) = y {
            let shape = y.shape();
            if shape.len() != 5
                || shape[..2] != dims[..2]
                || shape[3..] != dims[3..]
                || y.dtype() != x.dtype()
            {
                return Err(invalid());
            }
        }
        let stage = match state {
            Some(s) => s.child(&g.name).get("stage")?.data(),
            None => g.control.stage.data(),
        };
        let alpha = stage[0];
        if !alpha.is_finite() || alpha < 0.2 - 1e-5 || !matches!(stage[1], 0. | 1.) {
            return Err(invalid());
        }
        let branch = |i: usize, delta: f64| -> Result<Tensor> {
            let a = self.apply(&g.paths[i][0], x, state)?;
            let u = if let Some(y) = y {
                a.add(&self.apply(&g.paths[i][1], y, state)?)?
            } else {
                a
            };
            spike((alpha + delta).max(f64::EPSILON))?.forward(&u)
        };
        if stage[1] == 0. {
            return branch(1, 0.);
        }
        let weights = self.apply(&g.name, x, state)?;
        let path = |i: usize, delta| branch(i, delta)?.mul(&weights.select(0, i as isize)?);
        path(0, -0.2)?.add(&path(1, 0.)?)?.add(&path(2, 0.2)?)
    }
    pub fn forward_pair(&self, left: &Tensor, right: &Tensor) -> Result<Tensor> {
        if self.split.is_none() {
            return Err(invalid());
        }
        self.group(0, left, Some(right), None)
    }
    /// Training returns the time-averaged class and auxiliary logits. Evaluation skips the auxiliary head.
    pub fn forward_with_aux(&self, x: &Tensor) -> Result<(Tensor, Option<Tensor>)> {
        self.run(x, None, true)
    }
    fn run(
        &self,
        x: &Tensor,
        state: Option<&FunctionalState<'_>>,
        aux: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let Some(cfg) = self.config else {
            let out = if let Some(first) = self.split {
                let shape = x.shape();
                if shape.len() != 5 || shape[2] <= first {
                    return Err(invalid());
                }
                self.group(
                    0,
                    &x.narrow(2, 0, first)?,
                    Some(&x.narrow(2, first, shape[2] - first)?),
                    state,
                )?
            } else {
                self.group(0, x, None, state)?
            };
            return Ok((out, None));
        };
        let x = Input {
            channels: cfg.in_channels,
            steps: SequenceSteps::new(cfg.steps)?,
            size: Some([32, 32]),
        }
        .forward(x)?;
        let mut u = self.group(0, &x, None, state)?;
        let mut v = u.clone();
        let mut auxiliary = None;
        for (i, size) in RESOLUTIONS.into_iter().enumerate() {
            let a = resize(&u, size)?;
            let b = resize(&v, size)?;
            let p = self.group(1 + 3 * i, &a, Some(&b), state)?;
            let q = self.group(2 + 3 * i, &a, Some(&b), state)?;
            let r = self.group(3 + 3 * i, &p, Some(&q), state)?;
            u = v;
            v = Tensor::concat(&[p, q, r], 2)?;
            if i == 5 && aux && self.is_training() {
                auxiliary = Some(self.apply("aux", &v, state)?);
            }
        }
        Ok((self.apply("head", &v, state)?, auxiliary))
    }
}

fn resize(x: &Tensor, out: usize) -> Result<Tensor> {
    let [b, t, c, h, w] = *x.shape().as_array::<5>().ok_or_else(invalid)?;
    if [h, w] == [out, out] {
        return Ok(x.clone());
    }
    nn::interpolate(
        &x.reshape(&[b * t, c, h, w])?,
        &[out, out],
        nn::InterpolationMode::Nearest,
        false,
    )?
    .reshape(&[b, t, c, out, out])
}

impl Module for SpikeDhs {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        Ok(self.run(x, None, false)?.0)
    }
    fn forward_with_state(&self, x: &Tensor, s: &FunctionalState<'_>) -> Result<Tensor> {
        Ok(self.run(x, Some(s), false)?.0)
    }
    delegate_layer_state!();
}
