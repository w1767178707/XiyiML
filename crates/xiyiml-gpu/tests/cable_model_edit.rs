use xiyiml::{
    DType, Result, Tensor, loss,
    nn::{ForwardGraph, Linear, Module},
    optim::{Adam, AdamConfig, Optimizer},
    random::Rng,
    snn::{HhCable, HhConfig, HhModelEdit, SpikingLayer},
};
use xiyiml_gpu::{Gpu, GpuRegistry};
#[derive(Debug)]
struct Double;
impl Module for Double {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.add(x)
    }
    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }
}

#[derive(Debug)]
struct Circuit {
    input: Linear,
    first: SpikingLayer<HhCable>,
    bridge: Linear,
    second: SpikingLayer<HhCable>,
    head: Linear,
}
impl Module for Circuit {
    fn forward_graph(&self) -> Result<Option<ForwardGraph<'_>>> {
        ForwardGraph::build(|g, x| {
            let y = g.apply(x, &self.input)?;
            let y = g.apply(y, &self.first)?;
            let y = g.affine(y, 0.25, 16.25)?;
            let y = g.apply(y, &Double)?;
            let y = g.apply(y, &self.bridge)?;
            let y = g.apply(y, &self.second)?;
            let y = g.affine(y, 0.25, 16.25)?;
            g.apply(y, &self.head)
        })
        .map(Some)
    }
    fn parameters(&self) -> Vec<Tensor> {
        [
            self.input.parameters(),
            self.first.parameters(),
            self.bridge.parameters(),
            self.second.parameters(),
            self.head.parameters(),
        ]
        .concat()
    }
}
impl Circuit {
    fn new(dtype: DType) -> Result<Self> {
        let mut rng = Rng::new(192);
        let cable =
            |n| HhCable::population(n, HhConfig::default(), dtype)?.with_trainable_geometry();
        let net = Self {
            input: Linear::new(2, 3, true, &mut rng)?,
            first: SpikingLayer::sequence(cable(3)?),
            bridge: Linear::new(3, 4, true, &mut rng)?,
            second: SpikingLayer::rate(cable(4)?),
            head: Linear::new(4, 2, true, &mut rng)?,
        };
        net.to_dtype(dtype)?;
        net.bridge.bias.as_ref().unwrap().set_requires_grad(false)?;
        Ok(net)
    }
    fn grow(&self, change: &mut HhModelEdit) -> Result<Self> {
        let (first, a) = change.cable(&self.first, |t| {
            t.dendrite(1, 15., 2., 100.)?;
            Ok(())
        })?;
        let (second, b) = change.cable(&self.second, |t| t.remove_compartment(1))?;
        Ok(Self {
            input: change.linear(&self.input, None, Some(&a))?,
            first,
            bridge: change.linear(&self.bridge, Some(&a), Some(&b))?,
            second,
            head: change.linear(&self.head, Some(&b), None)?,
        })
    }
}

#[test]
#[ignore = "requires hardware Vulkan compute"]
fn custom_two_cable_model_keeps_adamw_and_resizes_both_projection_axes() -> Result<()> {
    let gpu = Gpu::new()?;
    for dtype in [DType::F32, DType::F64] {
        if dtype == DType::F64 && !gpu.supports_cable_f64() {
            continue;
        }
        let (mut cpu, mut dev) = (Circuit::new(dtype)?, Circuit::new(dtype)?);
        let config = AdamConfig {
            amsgrad: true,
            decoupled_weight_decay: true,
            weight_decay: 0.02,
            learning_rate: 0.0002,
            ..Default::default()
        };
        let mut opt = Adam::with_config(
            cpu.parameters()
                .into_iter()
                .filter(Tensor::requires_grad)
                .collect(),
            config.clone(),
        )?;
        let mut registry = GpuRegistry::default();
        registry.register_graph::<Double>(|_, g, x, _| g.add(x, x))?;
        let mut trainer = gpu.editable_hh_model_with(&mut dev, config, &registry)?;
        let x =
            Tensor::new_with_dtype((0..30).map(|i| (i % 7) as f64).collect(), [3, 5, 2], dtype)?;
        let target = Tensor::new_with_dtype(vec![2., 1., 4., 5., 3., -1.], [3, 2], dtype)?;
        let tol = if dtype == DType::F64 { 2e-10 } else { 5e-5 };
        for phase in 0..3 {
            let losses = trainer.train(|a| {
                (0..3)
                    .map(|_| a.train_mse_batch(&x, &target))
                    .collect::<Result<Vec<_>>>()
            })?;
            for got in losses {
                opt.zero_grad();
                let loss = loss::mse(&cpu.forward(&x)?, &target)?;
                let expected = loss.item()?;
                assert!(
                    (got - expected).abs() <= tol * (1. + expected.abs()),
                    "{dtype:?} phase={phase}: {got} vs {expected}"
                );
                loss.backward()?;
                opt.step()?;
            }
            assert_eq!(trainer.steps(), 3 * (phase + 1));
            for (i, (a, b)) in cpu
                .parameters()
                .into_iter()
                .zip(trainer.model().parameters())
                .enumerate()
            {
                assert_eq!(a.shape(), b.shape());
                assert_eq!(a.requires_grad(), b.requires_grad());
                for (u, v) in a.data().into_iter().zip(b.data()) {
                    assert!(
                        (u - v).abs() <= tol * (1. + u.abs()),
                        "{dtype:?} phase={phase} param={i}: {u} vs {v}"
                    );
                }
            }
            if phase == 0 {
                let original = trainer.model().first.cell().channels().id();
                assert!(trainer.edit(&[&target], Circuit::grow).is_err());
                assert!(trainer.edit(&[&x], |_, _| Circuit::new(dtype)).is_err());
                assert_eq!(trainer.model().first.cell().channels().id(), original);
                assert_eq!(trainer.steps(), 3);
                let mut change = HhModelEdit::new();
                let next = cpu.grow(&mut change)?;
                opt = change.adam(&cpu, &next, &opt)?;
                cpu = next;
                let before = gpu.transfer_stats();
                trainer.edit(&[&x], Circuit::grow)?;
                let delta = gpu.transfer_stats().since(before);
                assert_eq!((delta.waits, delta.downloaded_bytes), (0, 0));
                assert_eq!(trainer.steps(), 3);
                assert_eq!(trainer.model().bridge.weight.shape(), [3, 4]);
            }
        }
    }
    Ok(())
}
