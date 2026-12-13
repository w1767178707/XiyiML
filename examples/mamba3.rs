//! Train a small Mamba-3 MIMO mixer on a delayed signal and decode it one token at a time.
use std::{env, path::PathBuf};
use xiyiml::{
    Error, Result, Tensor, loss,
    nn::{Mamba3, Mamba3Config, Module, ModuleExt},
    no_grad,
    optim::{Adam, Optimizer},
    random::Rng,
};

fn model(seed: u64) -> Result<Mamba3> {
    let config = Mamba3Config {
        d_state: 8,
        headdim: 4,
        ngroups: 2,
        mimo_rank: Some(2),
        outproj_norm: true,
        ..Mamba3Config::new(8)
    };
    Mamba3::new(config, &mut Rng::new(seed))
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let action = args.next().unwrap_or_else(|| "train".into());
    let path = PathBuf::from(args.next().unwrap_or_else(|| "mamba3.safetensors".into()));
    if (action != "train" && action != "predict") || args.next().is_some() {
        return Err(Error::InvalidArgument(
            "use train|predict [weights.safetensors]".into(),
        ));
    }
    let mut rng = Rng::new(31);
    let x = Tensor::new(
        (0..256).map(|_| rng.uniform() * 2. - 1.).collect(),
        [4, 8, 8],
    )?;
    let target = Tensor::concat(&[Tensor::zeros(&[4, 1, 8])?, x.narrow(1, 0, 7)?], 1)?;
    if action == "train" {
        let mut net = model(8)?;
        net.train();
        let mut opt = Adam::new(net.trainable_parameters()?, 0.01)?;
        for step in 0..40 {
            opt.zero_grad();
            let objective = loss::mse(&net.forward(&x)?, &target)?;
            objective.backward()?;
            opt.step()?;
            if step % 10 == 0 {
                println!("step {step}  mse {:.7}", objective.item()?);
            }
        }
        net.save_weights(&path)?;
    }
    let mut net = model(91)?;
    net.load_for_inference(&path)?;
    no_grad(|| -> Result<()> {
        let expected = net.forward(&x)?;
        let mut cache = None;
        let mut frames = Vec::new();
        for token in x.unbind(1)? {
            let (y, next) = net.step(&token, cache.as_ref())?;
            cache = Some(next);
            frames.push(y);
        }
        let online = Tensor::stack(&frames, 1)?;
        let error = expected
            .data()
            .iter()
            .zip(online.data())
            .map(|(a, b)| (a - b).abs())
            .fold(0., f64::max);
        if !error.is_finite() || error > 1e-8 {
            return Err(Error::InvalidArgument("streaming mismatch".into()));
        }
        println!(
            "reloaded mse {:.7}  max streaming error {error:e}",
            loss::mse(&online, &target)?.item()?
        );
        Ok(())
    })
}
