use xiyiml::{
    Result, Tensor,
    nn::{Mamba3, Mamba3Config, Mamba3State, Module, pack_sequence, unpack_sequence},
    random::Rng,
};

fn leaves(s: &Mamba3State) -> [&Tensor; 4] {
    [&s.angle, &s.ssm, &s.key, &s.value]
}

fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert!((a - b).abs() < 1e-9 * (1. + b.abs()), "{a} vs {b}");
    }
}

#[test]
fn packed_mixer_continues_streams_without_padding() -> Result<()> {
    let m = Mamba3::new(
        Mamba3Config {
            d_state: 8,
            headdim: 2,
            ngroups: 2,
            mimo_rank: Some(2),
            outproj_norm: true,
            ..Mamba3Config::new(4)
        },
        &mut Rng::new(19),
    )?;
    for lengths in [[1, 3, 2, 3], [2, 2, 2, 2]] {
        let mut streams = Vec::new();
        let mut offsets = vec![0];
        let mut initial = Vec::new();
        let mut parameters = m.parameters();
        for (i, t) in lengths.into_iter().enumerate() {
            let x = Tensor::parameter(
                (0..4 * t)
                    .map(|j| ((i * 17 + j) as f64).sin() * 0.3)
                    .collect(),
                [t, 4],
            )?;
            let s = m.initial_state(1)?;
            for (k, v) in leaves(&s).into_iter().enumerate() {
                v.assign(&vec![0.1 * (1 + i + k) as f64; v.numel()])?;
                v.set_requires_grad(true)?;
                parameters.push(v.clone());
            }
            parameters.push(x.clone());
            initial.push(s);
            streams.push(x);
            offsets.push(offsets.last().unwrap() + t);
        }
        let mut reference = vec![];
        for mode in 0..3 {
            for x in &parameters {
                x.zero_grad();
            }
            let (ys, last) = match mode {
                0 => streams
                    .iter()
                    .zip(&initial)
                    .map(|(x, s)| {
                        let (y, state) = m.forward_sequence(&x.unsqueeze(0)?, Some(s))?;
                        Ok((y.squeeze(Some(0))?, state))
                    })
                    .collect::<Result<Vec<_>>>()?
                    .into_iter()
                    .unzip(),
                1 => {
                    let packed = pack_sequence(&streams, false)?;
                    let (out, state) =
                        m.forward_packed_sequence_with_state(&packed, Some(&initial))?;
                    assert!(
                        m.forward_packed_sequence_with_state(&packed, Some(&initial[1..]))
                            .is_err()
                    );
                    (unpack_sequence(&out)?, state)
                }
                _ => {
                    let input = Tensor::concat(&streams, 0)?;
                    let (out, state) =
                        m.forward_packed_with_state(&input, &offsets, Some(&initial))?;
                    assert!(
                        m.forward_packed_with_state(&input, &offsets, Some(&initial[..2]))
                            .is_err()
                    );
                    (out.split_with_sizes(&lengths, 0)?, state)
                }
            };
            let mut values = Vec::new();
            let mut loss = Tensor::concat(&ys, 0)?.square()?.sum()?;
            for (y, state) in ys.iter().zip(&last) {
                values.extend(y.data());
                for t in leaves(state) {
                    values.extend(t.data());
                    loss = loss.add(&t.square()?.sum()?)?;
                }
            }
            loss.backward()?;
            for p in &parameters {
                values.extend(p.grad().unwrap());
            }
            if mode == 0 {
                reference = values;
            } else {
                close(&reference, &values);
            }
        }
    }
    Ok(())
}
