use super::super::Dynamics;
use super::*;
fn mapped_cell(layer: &SpikingLayer) -> Result<NirNode> {
    if layer.is_rate() {
        return Err(invalid());
    }
    let n = &layer.neuron;
    let config = n.config;
    match &n.dynamics {
        Dynamics::Integrate => Ok(NirNode::If(config)),
        Dynamics::Leaky { tau, decay_input } => Ok(NirNode::Lif {
            tau: *tau,
            decay_input: *decay_input,
            config,
        }),
        Dynamics::Parametric { w, decay_input } => Ok(NirNode::Lif {
            tau: 1. / w.sigmoid()?.item()?,
            decay_input: *decay_input,
            config,
        }),
        _ => Err(invalid()),
    }
}
fn layer(m: &nn::Sequential, i: usize) -> Result<NirNode> {
    let mut rng = Rng::new(0);
    if let Some(l) = m.get_as::<SpikingLayer>(i) {
        return mapped_cell(l);
    }
    if let Some(l) = m.get_as::<SpikingLayer<DiscreteNeuron<2>>>(i) {
        if l.is_rate() {
            return Err(invalid());
        }
        let (current_decay, voltage_decay, config) = l.neuron.cuba_config().ok_or_else(invalid)?;
        return Ok(NirNode::CubaLif {
            current_decay,
            voltage_decay,
            config,
        });
    }
    if let Some(l) = m
        .get_as::<nn::Linear>(i)
        .or_else(|| m.get_as::<SeqToAnn<nn::Linear>>(i).map(|x| &x.module))
    {
        let mut op = nn::Linear::new(
            l.in_features(),
            l.out_features(),
            l.bias.is_some(),
            &mut rng,
        )?;
        op.weight = l.weight.clone();
        op.bias = l.bias.clone();
        return Ok(NirNode::Linear(op));
    }
    if let Some(l) = m.get_as::<SeqToAnn<nn::Conv2d>>(i) {
        let mut op = nn::Conv2d::new(l.module.config(), &mut rng)?;
        op.weight = l.module.weight.clone();
        op.bias = l.module.bias.clone();
        return Ok(NirNode::Conv2d(op));
    }
    if let Some(l) = m.get_as::<SeqToAnn<nn::ConvNd>>(i) {
        let mut op = nn::ConvNd::new(l.module.config().clone(), &mut rng)?;
        op.weight = l.module.weight.clone();
        op.bias = l.module.bias.clone();
        return Ok(NirNode::Conv(op));
    }
    if let Some(l) = m.get_as::<SeqToAnn<nn::AvgPool2d>>(i) {
        let (kernel, stride, padding, include) = l.module.pool_config();
        if !include && padding != [0; 2] {
            return Err(invalid());
        }
        return Ok(NirNode::AvgPool2d {
            kernel,
            stride,
            padding,
        });
    }
    let start = if let Some(l) = m.get_as::<nn::Flatten>(i) {
        l.start_dim().checked_sub(2)
    } else if let Some(l) = m.get_as::<SeqToAnn<nn::Flatten>>(i) {
        l.module.start_dim().checked_sub(1)
    } else {
        None
    };
    if let Some(a) = start {
        return Ok(NirNode::Flatten {
            start: isize::try_from(a).map_err(|_| invalid())?,
            end: -1,
        });
    }
    Err(invalid())
}
impl NirGraph {
    /// Export a batch-first chain. Synapse tensors are shared until serialization.
    /// PLIF exports a snapshot of its current time constant as a fixed NIR LIF.
    pub fn from_sequential(m: &nn::Sequential, input_shape: &[usize], dt: f64) -> Result<Self> {
        elements(input_shape)?;
        let mut nodes = vec![("input".to_string(), NirNode::Input(input_shape.to_vec()))];
        let mut shape = input_shape.to_vec();
        for (i, (name, _)) in m.iter_named().enumerate() {
            let op = layer(m, i).map_err(|_| {
                Error::InvalidArgument(format!("unsupported NIR sequence layer {name}"))
            })?;
            shape = op.output_shape(&shape)?;
            nodes.push((format!("layer_{name}"), op));
        }
        nodes.push(("output".into(), NirNode::Output(shape)));
        let edges = nodes
            .windows(2)
            .map(|p| (p[0].0.clone(), p[1].0.clone()))
            .collect();
        Self::new(nodes, edges, dt)
    }
}
