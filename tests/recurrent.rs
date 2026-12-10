use xiyiml::{
    Result, Tensor,
    nn::{LstmCell, Module, RnnCell},
    no_grad,
    random::Rng,
};

fn gradcheck(input: &Tensor, f: impl Fn() -> Result<Tensor>) -> Result<()> {
    input.zero_grad();
    f()?.backward()?;
    let exact = input.grad().unwrap();
    let original = input.data();
    for i in 0..original.len() {
        let mut x = original.clone();
        x[i] += 1e-5;
        input.assign(&x)?;
        let plus = no_grad(&f)?.item()?;
        x[i] -= 2e-5;
        input.assign(&x)?;
        let minus = no_grad(&f)?.item()?;
        let numeric = (plus - minus) / 2e-5;
        assert!(
            (numeric - exact[i]).abs() < 1e-6,
            "index {i}: {numeric} vs {}",
            exact[i]
        );
    }
    input.assign(&original)?;
    Ok(())
}

#[test]
fn rnn_bptt_numerical_gradient() -> Result<()> {
    let model = RnnCell::new(2, 3, &mut Rng::new(11))?;
    let input = Tensor::parameter(vec![0.1, 0.3, 0.2, 0.5, 0.7, -0.4], vec![1, 3, 2])?;
    let f = || model.forward(&input)?.powf(2.0)?.sum();
    gradcheck(&input, f)?;
    gradcheck(&model.hidden.weight, f)?;
    assert_eq!(model.forward(&input)?.shape(), vec![1, 3, 3]);
    assert!(model.step(&input, &Tensor::zeros(&[1, 3])?).is_err());
    Ok(())
}

#[test]
fn lstm_bptt_and_carried_state() -> Result<()> {
    let model = LstmCell::new(2, 2, &mut Rng::new(12))?;
    let input = Tensor::parameter(vec![0.1, 0.3, 0.2, 0.5], vec![1, 2, 2])?;
    let f = || model.forward(&input)?.powf(2.0)?.sum();
    gradcheck(&input, f)?;
    gradcheck(&model.input.weight, f)?;
    let (all, (h, c)) = model.forward_sequence(&input, None)?;
    let x0 = input.narrow(1, 0, 1)?.reshape(&[1, 2])?;
    let x1 = input.narrow(1, 1, 1)?.reshape(&[1, 2])?;
    let zeros = Tensor::zeros(&[1, 2])?;
    let (h0, c0) = model.step(&x0, &zeros, &zeros)?;
    let (h1, c1) = model.step(&x1, &h0, &c0)?;
    for (a, b) in h.data().iter().zip(h1.data()) {
        assert!((a - b).abs() < 1e-12);
    }
    assert_eq!(c.data(), c1.data());
    assert_eq!(all.shape(), vec![1, 2, 2]);
    assert!(LstmCell::new(1, usize::MAX, &mut Rng::new(1)).is_err());
    Ok(())
}
