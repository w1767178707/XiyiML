use super::*;
use hdf5::{Group, Value};
fn get<'a>(g: &'a Group, name: &str) -> Result<&'a Value> {
    g.get(name).ok_or_else(invalid)
}
fn int(x: isize) -> Result<Value> {
    Ok(Value::Numeric(Tensor::from_i64(vec![x as i64], [])?))
}
fn vector(dims: &[usize]) -> Result<Value> {
    let values = dims
        .iter()
        .map(|&x| i64::try_from(x).map_err(|_| invalid()))
        .collect::<Result<Vec<_>>>()?;
    Ok(Value::Numeric(Tensor::from_i64(values, [dims.len()])?))
}
fn vector_or_scalar(dims: &[usize]) -> Result<Value> {
    if dims.len() == 1 {
        int(isize::try_from(dims[0]).map_err(|_| invalid())?)
    } else {
        vector(dims)
    }
}
fn scalar(g: &Group, name: &str) -> Result<isize> {
    let v = get(g, name)?.tensor()?.data_i64()?;
    if v.len() != 1 {
        return Err(invalid());
    }
    isize::try_from(v[0]).map_err(|_| invalid())
}
fn dims(g: &Group, name: &str) -> Result<Vec<usize>> {
    get(g, name)?
        .tensor()?
        .data_i64()?
        .into_iter()
        .map(|v| usize::try_from(v).map_err(|_| invalid()))
        .collect()
}
fn pair(g: &Group, name: &str) -> Result<[usize; 2]> {
    match &dims(g, name)?[..] {
        [a, b] => Ok([*a, *b]),
        [a] => Ok([*a; 2]),
        _ => Err(invalid()),
    }
}
fn numeric(t: &Tensor) -> Result<Value> {
    if !matches!(t.dtype(), DType::F32 | DType::F64) || !t.data().iter().all(|x| x.is_finite()) {
        return Err(invalid());
    }
    Ok(Value::Numeric(t.clone()))
}
fn export(node: &NirNode, input: &[usize], dt: f64, budget: &mut usize) -> Result<Value> {
    let mut g = Group::new();
    let kind = match node {
        NirNode::Graph(child) => return child.as_group(budget),
        NirNode::Input(s) | NirNode::Output(s) => {
            g.insert("shape".into(), vector(s)?);
            if matches!(node, NirNode::Input(_)) {
                "Input"
            } else {
                "Output"
            }
        }
        NirNode::Linear(m) => {
            g.insert("weight".into(), numeric(&m.weight)?);
            if let Some(b) = &m.bias {
                g.insert("bias".into(), numeric(b)?);
                "Affine"
            } else {
                "Linear"
            }
        }
        NirNode::Scale(scale) => {
            g.insert("scale".into(), numeric(scale)?);
            "Scale"
        }
        NirNode::Delay { shape, steps } => {
            *budget = budget
                .checked_sub(elements(shape)? * 8)
                .ok_or_else(invalid)?;
            let seconds = Tensor::new(
                steps.iter().map(|&n| n as f64 * dt).collect(),
                shape.clone(),
            )?;
            g.insert("delay".into(), numeric(&seconds)?);
            "Delay"
        }
        NirNode::Conv(_) | NirNode::Conv2d(_) => {
            let (w, b, stride, padding, dilation) = match node {
                NirNode::Conv(m) => {
                    let c = m.config();
                    (
                        &m.weight,
                        &m.bias,
                        c.stride.clone(),
                        c.padding.clone(),
                        c.dilation.clone(),
                    )
                }
                NirNode::Conv2d(m) => {
                    let c = m.config();
                    (
                        &m.weight,
                        &m.bias,
                        c.stride.to_vec(),
                        c.padding.to_vec(),
                        c.dilation.to_vec(),
                    )
                }
                _ => return Err(invalid()),
            };
            let bias = if let Some(b) = b {
                numeric(b)?
            } else {
                Value::Numeric(Tensor::full(&[w.shape()[0]], 0., w.dtype())?)
            };
            g.insert("weight".into(), numeric(w)?);
            g.insert("bias".into(), bias);
            g.insert("groups".into(), int(1)?);
            for (key, v) in [
                ("input_shape", &input[1..]),
                ("stride", &stride),
                ("padding", &padding),
                ("dilation", &dilation),
            ] {
                g.insert(key.into(), vector_or_scalar(v)?);
            }
            if input.len() == 2 { "Conv1d" } else { "Conv2d" }
        }
        NirNode::SumPool2d {
            kernel,
            stride,
            padding,
        }
        | NirNode::AvgPool2d {
            kernel,
            stride,
            padding,
        } => {
            for (key, v) in [
                ("kernel_size", kernel),
                ("stride", stride),
                ("padding", padding),
            ] {
                g.insert(key.into(), vector(v)?);
            }
            if matches!(node, NirNode::SumPool2d { .. }) {
                "SumPool2d"
            } else {
                "AvgPool2d"
            }
        }
        NirNode::Flatten { start, end } => {
            g.insert("start_dim".into(), int(*start)?);
            g.insert("end_dim".into(), int(*end)?);
            g.insert("input_type".into(), vector(input)?);
            "Flatten"
        }
        NirNode::If(config) | NirNode::Lif { config, .. } | NirNode::CubaLif { config, .. } => {
            let Reset::Hard(reset) = config.reset else {
                return Err(invalid());
            };
            let mut set = |name: &str, v: f64| -> Result<()> {
                if !v.is_finite() {
                    return Err(invalid());
                }
                *budget = budget
                    .checked_sub(elements(input)? * 8)
                    .ok_or_else(invalid)?;
                g.insert(
                    name.to_string(),
                    Value::Numeric(Tensor::full(input, v, DType::F64)?),
                );
                Ok(())
            };
            set("v_reset", reset)?;
            set("v_threshold", config.threshold)?;
            match *node {
                NirNode::If(_) => {
                    set("r", 1. / dt)?;
                    "IF"
                }
                NirNode::Lif {
                    tau, decay_input, ..
                } => {
                    set("tau", tau * dt)?;
                    set("r", if decay_input { 1. } else { tau })?;
                    set("v_leak", reset)?;
                    "LIF"
                }
                NirNode::CubaLif {
                    current_decay,
                    voltage_decay,
                    ..
                } => {
                    set("tau_syn", dt / (1. - current_decay))?;
                    set("tau_mem", dt / (1. - voltage_decay))?;
                    set("r", 1. / (1. - voltage_decay))?;
                    set("w_in", 1. / (1. - current_decay))?;
                    set("v_leak", 0.)?;
                    "CubaLIF"
                }
                _ => return Err(invalid()),
            }
        }
    };
    g.insert("type".into(), Value::string(kind));
    Ok(Value::Group(g))
}
fn close(x: f64, y: f64) -> bool {
    x.is_finite() && y.is_finite() && (x - y).abs() <= 1e-12 + 1e-6 * y.abs()
}
fn import(g: &Group, dt: f64, expected: &mut Option<Vec<usize>>) -> Result<NirNode> {
    let kind = get(g, "type")?.text()?;
    let tensor = |name: &str| get(g, name)?.tensor();
    let parameter = |key: &str| -> Result<Tensor> {
        let t = tensor(key)?;
        numeric(t)?;
        t.set_requires_grad(true)?;
        Ok(t.clone())
    };
    let mut rng = Rng::new(0);
    match kind {
        "Input" => Ok(NirNode::Input(dims(g, "shape")?)),
        "Output" => Ok(NirNode::Output(dims(g, "shape")?)),
        "Scale" => Ok(NirNode::Scale(parameter("scale")?)),
        "Delay" => {
            let t = tensor("delay")?;
            let shape = t.shape();
            elements(&shape)?;
            let tolerance = if t.dtype() == DType::F32 {
                2. * f32::EPSILON as f64
            } else {
                8. * f64::EPSILON
            };
            let steps = t
                .data()
                .into_iter()
                .map(|value| {
                    let n = value / dt;
                    if !n.is_finite() || n < 0. || (n.round() - n).abs() > (tolerance * n).min(0.1)
                    {
                        return Err(invalid());
                    }
                    Ok(n.round() as usize)
                })
                .collect::<Result<_>>()?;
            Ok(NirNode::Delay { shape, steps })
        }
        "SumPool2d" => Ok(NirNode::SumPool2d {
            kernel: pair(g, "kernel_size")?,
            stride: pair(g, "stride")?,
            padding: pair(g, "padding")?,
        }),
        "Affine" | "Linear" | "Conv1d" | "Conv2d" => {
            let weight = parameter("weight")?;
            let shape = weight.shape();
            if shape.len() < 2 {
                return Err(invalid());
            }
            let bias = if kind == "Linear" {
                None
            } else {
                let b = parameter("bias")?;
                if b.shape() != [shape[0]] || b.dtype() != weight.dtype() {
                    return Err(invalid());
                }
                Some(b)
            };
            if kind == "Affine" || kind == "Linear" {
                if shape.len() != 2 {
                    return Err(invalid());
                }
                let mut m = nn::Linear::new(shape[1], shape[0], bias.is_some(), &mut rng)?;
                m.weight = weight;
                m.bias = bias;
                return Ok(NirNode::Linear(m));
            }
            let rank = if kind == "Conv1d" { 1 } else { 2 };
            if shape.len() != rank + 2 || scalar(g, "groups")? != 1 {
                return Err(invalid());
            }
            if g.contains_key("input_shape") {
                let mut v = vec![shape[1]];
                v.extend(dims(g, "input_shape")?);
                *expected = Some(v);
            }
            let spatial = |key: &str| -> Result<Vec<usize>> {
                if rank == 1 {
                    let a = dims(g, key)?;
                    if a.len() != 1 {
                        return Err(invalid());
                    }
                    Ok(a)
                } else {
                    Ok(pair(g, key)?.to_vec())
                }
            };
            let mut c = nn::ConvNdConfig::new(shape[1], shape[0], &shape[2..]);
            c.stride = spatial("stride")?;
            c.dilation = spatial("dilation")?;
            c.padding = match get(g, "padding")? {
                Value::Text(s) if s.len() == 1 && s[0] == "valid" => vec![0; rank],
                Value::Text(s) if s.len() == 1 && s[0] == "same" => {
                    let mut pad = Vec::new();
                    for i in 0..rank {
                        let width = (shape[2 + i] - 1)
                            .checked_mul(c.dilation[i])
                            .ok_or_else(invalid)?;
                        if c.stride[i] != 1 || width % 2 != 0 {
                            return Err(invalid());
                        }
                        pad.push(width / 2);
                    }
                    pad
                }
                _ => spatial("padding")?,
            };
            let mut m = nn::ConvNd::new(c, &mut rng)?;
            m.weight = weight;
            m.bias = bias;
            Ok(NirNode::Conv(m))
        }
        "AvgPool2d" => Ok(NirNode::AvgPool2d {
            kernel: pair(g, "kernel_size")?,
            stride: pair(g, "stride")?,
            padding: pair(g, "padding")?,
        }),
        "Flatten" => {
            if g.contains_key("input_type") {
                *expected = Some(dims(g, "input_type")?);
            }
            Ok(NirNode::Flatten {
                start: scalar(g, "start_dim")?,
                end: scalar(g, "end_dim")?,
            })
        }
        "IF" | "LIF" | "CubaLIF" => {
            let shape = tensor("v_threshold")?.shape();
            *expected = Some(shape.clone());
            let uniform = |name: &str| -> Result<f64> {
                let t = tensor(name)?;
                let vals = t.data();
                let &v = vals.first().ok_or_else(invalid)?;
                if t.shape() != shape || !v.is_finite() || vals.iter().any(|&x| x != v) {
                    return Err(invalid());
                }
                Ok(v)
            };
            let reset = if g.contains_key("v_reset") {
                uniform("v_reset")?
            } else {
                0.
            };
            let config = NeuronConfig {
                threshold: uniform("v_threshold")?,
                reset: Reset::Hard(reset),
                ..Default::default()
            };
            let r = uniform("r")?;
            if kind == "IF" {
                if !close(r, 1. / dt) {
                    return Err(invalid());
                }
                return Ok(NirNode::If(config));
            }
            let leak = uniform("v_leak")?;
            if kind == "LIF" {
                let tau = uniform("tau")? / dt;
                if !close(leak, reset) || !(close(r, 1.) || close(r, tau)) {
                    return Err(invalid());
                }
                Ok(NirNode::Lif {
                    tau,
                    decay_input: close(r, 1.),
                    config,
                })
            } else {
                let syn = uniform("tau_syn")?;
                let mem = uniform("tau_mem")?;
                if syn < dt
                    || mem < dt
                    || !close(leak, 0.)
                    || !close(r, mem / dt)
                    || !close(uniform("w_in")?, syn / dt)
                {
                    return Err(invalid());
                }
                Ok(NirNode::CubaLif {
                    current_decay: 1. - dt / syn,
                    voltage_decay: 1. - dt / mem,
                    config,
                })
            }
        }
        _ => Err(invalid()),
    }
}
impl NirGraph {
    /// Write native HDF5 with contiguous little-endian datasets, compatible with nir.read.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut budget = hdf5::MAX_BYTES;
        hdf5::encode(&Group::from([
            ("version".into(), Value::string("1.0.8")),
            ("node".into(), self.as_group(&mut budget)?),
        ]))
    }
    fn as_group(&self, budget: &mut usize) -> Result<Value> {
        let mut nodes = Group::new();
        for step in &self.steps {
            let input = step
                .from
                .first()
                .map_or(&[][..], |&k| self.steps[k].shape.as_slice());
            nodes.insert(
                step.name.clone(),
                export(&step.node, input, self.dt, budget)?,
            );
        }
        let edges = self
            .edges()
            .flat_map(|(a, b)| [a.to_owned(), b.to_owned()])
            .collect::<Vec<_>>();
        let node = Group::from([
            ("type".into(), Value::string("NIRGraph")),
            ("nodes".into(), Value::Group(nodes)),
            ("edges".into(), Value::Text(edges)),
        ]);
        Ok(Value::Group(node))
    }
    /// Read HDF5 v0 NIR graphs using contiguous arrays or deflate chunks.
    pub fn decode(bytes: &[u8], dt: f64) -> Result<Self> {
        if !dt.is_finite() || dt <= 0. {
            return Err(invalid());
        }
        let root = hdf5::decode(bytes)?;
        if !get(&root, "version")?.text()?.starts_with("1.") {
            return Err(invalid());
        }
        Self::from_group(get(&root, "node")?.group()?, dt, 0)
    }
    fn from_group(graph: &Group, dt: f64, depth: usize) -> Result<Self> {
        if depth > MAX_NESTING || get(graph, "type")?.text()? != "NIRGraph" {
            return Err(invalid());
        }
        let mut nodes = vec![];
        let mut shapes = BTreeMap::new();
        for (name, value) in get(graph, "nodes")?.group()? {
            let mut expected = None;
            let node = value.group()?;
            let op = if get(node, "type")?.text()? == "NIRGraph" {
                Self::from_group(node, dt, depth + 1)?.into()
            } else {
                import(node, dt, &mut expected)?
            };
            if let Some(shape) = expected {
                shapes.insert(name, shape);
            }
            nodes.push((name.clone(), op));
        }
        let Value::Text(names) = get(graph, "edges")? else {
            return Err(invalid());
        };
        if !names.len().is_multiple_of(2) {
            return Err(invalid());
        }
        let edges = names
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[a, b]| (a.clone(), b.clone()))
            .collect();
        let net = Self::new_recurrent(nodes, edges, dt)?;
        for step in &net.steps {
            if let Some(shape) = shapes.get(&step.name)
                && *shape != net.steps[step.from[0]].shape
            {
                return Err(invalid());
            }
        }
        Ok(net)
    }
}
