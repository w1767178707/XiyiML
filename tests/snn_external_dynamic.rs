use xiyiml::{
    DType, Result, Tensor,
    safetensors::{SafeTensors, decode},
    snn::conversion::{Calibration, ExternalAnn},
};

struct Reference {
    name: &'static str,
    model: ExternalAnn,
    cases: Vec<(Tensor, Tensor)>,
}

fn fixtures() -> Result<Vec<Reference>> {
    let mut models = Vec::<Reference>::new();
    for line in include_str!("fixtures/snn_external_dynamic.tsv").lines() {
        let fields = line.split('\t').collect::<Vec<_>>();
        if fields[0] == "model" {
            let bytes = fields[2]
                .as_bytes()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u8::from_str_radix(std::str::from_utf8(b).unwrap(), 16).unwrap())
                .collect::<Vec<_>>();
            models.push(Reference {
                name: fields[1],
                model: ExternalAnn::from_weights(decode(&bytes)?)?,
                cases: Vec::new(),
            });
            continue;
        }
        let model = models.last_mut().unwrap();
        let dtype = if model.name == "signal" {
            DType::F64
        } else {
            DType::F32
        };
        let tensor = |i: usize| {
            Tensor::new_with_dtype(
                fields[i + 1]
                    .split_ascii_whitespace()
                    .map(|v| v.parse::<f64>().unwrap())
                    .collect(),
                fields[i]
                    .split(',')
                    .map(|v| v.parse::<usize>().unwrap())
                    .collect::<Vec<_>>(),
                dtype,
            )
        };
        model.cases.push((tensor(1)?, tensor(3)?));
    }
    Ok(models)
}

fn close(name: &str, y: &Tensor, expected: &Tensor, tol: f64) {
    assert_eq!(y.shape(), expected.shape(), "{name}");
    for (i, (a, b)) in y.data().into_iter().zip(expected.data()).enumerate() {
        assert!(
            (a - b).abs() <= tol * (1. + b.abs()),
            "{name} index {i}: {a} != {b}"
        );
    }
}

#[test]
fn dynamic_shapes_and_live_branches_match_torch_eval() -> Result<()> {
    for Reference { name, model, cases } in fixtures()? {
        for (x, reference) in &cases {
            close(
                name,
                &model.forward(x)?,
                reference,
                if x.dtype() == DType::F32 { 2e-5 } else { 1e-10 },
            );
        }
        if matches!(name, "sign" | "size" | "nested") {
            let (graph, output) = model.graph()?;
            let temporal = graph.temporal(output)?;
            let calibration = if name == "size" {
                &cases[1].0
            } else {
                &cases[0].0
            };
            let net = model.convert(calibration, Calibration::Max)?;
            for (x, reference) in &cases {
                let (trace, _) = temporal.run(&[x.unsqueeze(0)?], None)?;
                close(name, &trace.squeeze(Some(0))?, reference, 1e-5);
                // The branch is selected again on every call. Neither FX tracing
                // nor calibration may capture one value of the predicate.
                close(name, &net.rate(x, 256)?, reference, 0.008);
            }
        }
    }
    Ok(())
}

#[test]
fn a_live_predicate_routes_the_adjoint_only_to_the_selected_branch() -> Result<()> {
    let models = fixtures()?;
    let sign = &models.iter().find(|r| r.name == "sign").unwrap().model;
    for (values, gradient) in [([1., -0.25], [1., 0.]), ([0.75, -1.], [0.5, 0.])] {
        let x = Tensor::from_f32_slice(&values, &[1, 2])?;
        x.set_requires_grad(true)?;
        sign.forward(&x)?.sum()?.backward()?;
        assert_eq!(x.grad().unwrap(), gradient);
    }
    Ok(())
}

#[test]
fn malformed_conditions_and_resize_metadata_are_rejected() -> Result<()> {
    let parse = |spec: &str| {
        ExternalAnn::from_weights(SafeTensors::new(
            [],
            [("xiyiml.ann.v1".into(), spec.into())].into(),
        )?)
    };
    for spec in [
        "relu 0\ncond 0 1 2 0 0 0 0 0",
        "relu 0\ncond 0 1 0 3 0 0 0 0",
        "relu 0\ncond 0 1 0 0 0 9 0 0",
        "relu 0\ncond 0 1 0 0 0 0 0 2146435072",
        "resize_by 0 1 0 2",
        "resize_like 0 1 0",
        "mul_scalar 0 0 2146435072",
    ] {
        assert!(parse(spec).is_err(), "{spec}");
    }
    let mismatched = parse("flatten 0 1\ncond 0 0 1 0 0 0 0 0")?;
    assert!(mismatched.forward(&Tensor::ones(&[1, 2, 2])?).is_err());
    Ok(())
}
