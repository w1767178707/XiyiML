use super::*;

// Run after preset initialization so convolution initialization never touches
// user-defined tensors. Paths follow named_parameters, including residual blocks.
fn inject<M: Module + 'static>(
    layers: &mut Sequential,
    prefix: &str,
    factory: &mut impl FnMut(&str, Neuron) -> Result<M>,
) -> Result<()> {
    let names: Vec<_> = layers
        .iter_named()
        .map(|(name, _)| name.to_owned())
        .collect();
    for (i, name) in names.into_iter().enumerate() {
        let path = format!("{prefix}{name}");
        if let Some(layer) = layers.get_as::<SpikingLayer>(i) {
            let cell = layer.cell();
            let neuron = Neuron::new(cell.config(), cell.dynamics().clone())?;
            layers.replace_named(&name, factory(&path, neuron)?)?;
        } else if let Some(seq) = layers.get_as_mut::<Sequential>(i) {
            inject(seq, &format!("{path}."), factory)?;
        } else if let Some(block) = layers.get_as_mut::<nn::Residual<Sequential>>(i) {
            inject(&mut block.branch, &format!("{path}."), factory)?;
        } else if let Some(block) = layers.get_as_mut::<residual::Block>(i) {
            inject(&mut block.layers, &format!("{path}."), factory)?;
        } else if let Some(block) = layers.get_as_mut::<vision::Branch>(i) {
            inject(&mut block.layers, &format!("{path}."), factory)?;
        }
    }
    Ok(())
}

macro_rules! preset {
    ($($config:ty),+ $(,)?) => {$(
        impl $config {
            /// Build with a factory for every spiking site, including nested branches.
            /// The factory receives its registered path and freshly initialized neuron
            /// (including site-specific thresholds). Return a module preserving the
            /// batch-first sequence shape, e.g. `SpikingLayer::sequence(my_cell)`.
            pub fn build_with_neurons<M: Module + 'static>(
                self,
                rng: &mut Rng,
                mut factory: impl FnMut(&str, Neuron) -> Result<M>,
            ) -> Result<Sequential> {
                let mut net = self.build(rng)?;
                inject(&mut net, "", &mut factory)?;
                Ok(net)
            }
        }
    )+};
}

preset!(
    VotingNetConfig,
    VggConfig,
    ResNetConfig,
    SpikformerConfig,
    MsResNetConfig,
    MasnnConfig,
    SpikeDrivenTransformerConfig,
    QkFormerConfig,
    MaxFormerConfig,
);
