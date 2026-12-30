use xiyiml::{
    Result, Tensor,
    safetensors::{SafeTensors, decode},
    snn::conversion::{Calibration, ExternalAnn},
};

#[test]
fn torch_fx_residual_grouped_conv_bn_pool_cat_and_linear() -> Result<()> {
    let mut rows = include_str!("fixtures/snn_external.tsv").lines();
    let bytes = rows
        .next()
        .unwrap()
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|x| u8::from_str_radix(std::str::from_utf8(x).unwrap(), 16).unwrap())
        .collect::<Vec<_>>();
    let net = ExternalAnn::from_weights(decode(&bytes)?)?;
    let mut values = rows.map(|s| {
        s.split_ascii_whitespace()
            .map(|v| v.parse::<f32>().unwrap())
            .collect::<Vec<_>>()
    });
    let x = Tensor::from_f32_values(values.next().unwrap(), vec![2, 2, 3, 4])?;
    let out = net.forward(&x)?;
    assert_eq!(out.shape(), [2, 3]);
    for (a, b) in out.data().iter().zip(values.next().unwrap()) {
        assert!((a - f64::from(b)).abs() < 1e-5, "{a} {b}");
    }
    let converted = net.convert(&x, Calibration::Max)?;
    assert_eq!(converted.scales().len(), 2);
    let rate = converted.rate(&x, 128)?;
    assert_eq!(rate.shape(), out.shape());
    for (a, b) in rate.data().iter().zip(out.data()) {
        assert!((a - b).abs() < 0.025, "{a} {b}");
    }
    Ok(())
}

#[test]
fn reject_invalid_topology_attributes_and_unused_weights() -> Result<()> {
    let file =
        |spec: &str| SafeTensors::new([], [("xiyiml.ann.v1".into(), spec.to_owned())].into());
    for spec in [
        "",
        "relu 1",
        "cat 0 1 1",
        "unknown 0",
        "linear 0",
        "conv 0",
        "flatten 0 0",
        "add 0 3",
        "avgpool 0 1 1 1 1 0 0 2",
    ] {
        assert!(ExternalAnn::from_weights(file(spec)?).is_err(), "{spec}");
    }
    let mut extra = file("relu 0")?;
    extra.tensors.insert("1.weight".into(), Tensor::ones(&[2])?);
    assert!(ExternalAnn::from_weights(extra).is_err());
    Ok(())
}
