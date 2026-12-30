use xiyiml::{
    DType, Result, Tensor,
    snn::{Neuron, NeuronConfig, Reset},
};

pub struct Case {
    pub name: String,
    pub x: Tensor,
    pub v0: Tensor,
    pub dy: Tensor,
    pub dv: Tensor,
    pub end: Tensor,
    pub y: Tensor,
    pub v: Tensor,
    pub dx: Tensor,
    pub initial: Tensor,
    pub dw: Option<Tensor>,
}

impl Case {
    pub fn cell(&self) -> Result<Neuron> {
        let key = self.name.split_whitespace().collect::<Vec<_>>();
        let config = NeuronConfig {
            reset: match key[2] {
                "None" => Reset::Soft,
                x => Reset::Hard(x.parse().unwrap()),
            },
            detach_reset: key[3] == "1",
            ..Default::default()
        };
        match key[0] {
            "if" => Neuron::integrate_and_fire(config),
            "lif" => Neuron::lif(3., key[1] == "1", config),
            "plif" => Neuron::parametric_lif(3., key[1] == "1", config, DType::F32),
            _ => panic!("unknown cell"),
        }
    }

    pub fn check(&self, actual: &[f64], expected: &Tensor) {
        assert_eq!(actual.len(), expected.numel());
        for (i, (&a, b)) in actual.iter().zip(expected.data()).enumerate() {
            assert!(
                (a - b).abs() < 5e-6 * (1. + b.abs()),
                "{} [{i}]: {a} != {b}",
                self.name
            );
        }
    }
}

pub fn cases(data: &str) -> Result<Vec<Case>> {
    assert_eq!(data.lines().count(), 30);
    data.lines()
        .map(|line| {
            let mut fields = line.split('\t');
            let name = fields.next().unwrap().to_string();
            let mut parse = |shape: Vec<usize>| {
                Tensor::from_f32_values(
                    fields
                        .next()
                        .unwrap()
                        .split(',')
                        .map(|s| s.parse().unwrap())
                        .collect(),
                    shape,
                )
            };
            Ok(Case {
                x: Tensor::from_f32_values(
                    vec![
                        0.125, 1.25, 0.375, -0.25, 1.625, 0.625, 0.75, 1.375, -0.25, 0.5,
                    ],
                    vec![5, 2],
                )?,
                v0: Tensor::from_f32_values(vec![0.3125, -0.1875], vec![2])?,
                dy: Tensor::from_f32_values((-4..6).map(|i| i as f32 / 8.).collect(), vec![5, 2])?,
                dv: Tensor::from_f32_values(
                    (-3..7).rev().map(|i| i as f32 / 16.).collect(),
                    vec![5, 2],
                )?,
                end: Tensor::from_f32_values(vec![0.375, -0.25], vec![2])?,
                y: parse(vec![5, 2])?,
                v: parse(vec![5, 2])?,
                dx: parse(vec![5, 2])?,
                initial: parse(vec![2])?,
                dw: if name.starts_with("plif") {
                    Some(parse(vec![])?)
                } else {
                    None
                },
                name,
            })
        })
        .collect()
}
