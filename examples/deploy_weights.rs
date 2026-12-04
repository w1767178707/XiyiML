//! Train and export a Linear layer, or load compatible weights for CPU inference.
use std::path::PathBuf;
use xiyiml::{
    DType, Error, Result, Tensor, loss,
    nn::{Linear, Module, ModuleExt},
    optim::{Optimizer, Sgd},
    random::Rng,
    train,
};

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let action = args.next().unwrap_or_else(|| "export".into());
    let path = if let Some(path) = args.next() {
        PathBuf::from(path)
    } else {
        std::fs::create_dir_all("artifacts")?;
        PathBuf::from("artifacts/model.safetensors")
    };
    if args.next().is_some() || (action != "export" && action != "predict") {
        return Err(Error::InvalidArgument(
            "use export or predict followed by the weight path".into(),
        ));
    }
    let model = || -> Result<Linear> {
        let m = Linear::new(3, 2, true, &mut Rng::new(42))?;
        m.to_dtype(DType::F32)?;
        Ok(m)
    };
    let x = Tensor::new_with_dtype(vec![1., -0.5, 2., -1., 1.5, 0.25], vec![2, 3], DType::F32)?;
    if action == "export" {
        let m = model()?;
        m.weight.assign(&[0.5, -0.25, 0.125, -1., 0.5, 0.25])?;
        m.bias.as_ref().unwrap().assign(&[0.25, -0.125])?;
        let targets = Tensor::new_with_dtype(vec![1., 0., -1., 1.], vec![2, 2], DType::F32)?;
        let mut opt = Sgd::new(m.parameters(), 0.0625)?;
        for _ in 0..3 {
            opt.zero_grad();
            loss::mse(&m.forward(&x)?, &targets)?.backward()?;
            opt.step()?;
        }
        m.save_weights(&path)?;
    }
    let mut inference = model()?;
    inference.load_for_inference(&path)?;
    println!("{:?}", train::predict(&mut inference, &x)?.data());
    Ok(())
}
