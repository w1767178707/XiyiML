use xiyiml::{
    Result, Tensor, cpu,
    nn::functional::{ConvOptions, conv2d},
    no_grad,
};

fn values(shape: &[usize], modulus: usize) -> Result<Tensor> {
    Tensor::parameter(
        (0..shape.iter().product())
            .map(|i| ((i % modulus) as f64 - (modulus / 2) as f64) / 16.)
            .collect(),
        shape.to_vec(),
    )
}

fn witnesses(a: &[f64]) -> [f64; 3] {
    [
        a.iter().sum(),
        a.iter().map(|v| v * v).sum(),
        a.iter().enumerate().map(|(i, v)| (i % 11) as f64 * v).sum(),
    ]
}

#[test]
fn grouped_and_strided_convolutions_match_pytorch_and_single_thread() -> Result<()> {
    let mut reference = include_str!("fixtures/conv_cpu_threads.txt")
        .lines()
        .skip(1)
        .map(|line| {
            line.split_whitespace()
                .map(|v| v.parse::<f64>().unwrap())
                .collect::<Vec<_>>()
        });
    for (groups, kh, stride, dilation) in [(1, 3, [1, 1], [1, 1]), (2, 2, [1, 2], [2, 2])] {
        let x = values(&[2, 16, 23, 29], 19)?.transpose(2, 3)?.detach();
        x.set_requires_grad(true)?;
        let w = values(&[24, 16 / groups, kh, 3], 13)?;
        let b = values(&[24], 11)?;
        let options = ConvOptions {
            groups,
            stride,
            dilation,
            padding: [1, 1],
        };
        let run = |threads| -> Result<_> {
            cpu::set_num_threads(threads)?;
            x.zero_grad();
            w.zero_grad();
            b.zero_grad();
            let out = conv2d(&x, &w, Some(&b), options)?;
            assert_eq!(
                out.data(),
                no_grad(|| conv2d(&x, &w, Some(&b), options))?.data()
            );
            out.backward_with_grad(&values(&out.shape(), 7)?.data())?;
            Ok([
                out.data(),
                x.grad().unwrap(),
                w.grad().unwrap(),
                b.grad().unwrap(),
            ])
        };
        let one = run(1)?;
        let four = run(4)?;
        assert_eq!(one, four);
        for buffer in four {
            assert_eq!(witnesses(&buffer).as_slice(), reference.next().unwrap());
        }
    }
    assert!(reference.next().is_none());
    Ok(())
}
