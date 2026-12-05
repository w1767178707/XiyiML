mod model;

use std::{env, error::Error, ffi::OsString, path::Path};
use xiyiml::nn::ModuleExt;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<OsString> = env::args_os().skip(1).collect();
    match args.as_slice() {
        [] => {
            let weights = Path::new("linear.safetensors");
            model::train()?.save_weights(weights)?;
            println!("{:.4}", model::predict(weights)?);
        }
        [action, weights] if action == "train" => {
            let weights = Path::new(weights);
            if let Some(parent) = weights.parent() {
                std::fs::create_dir_all(parent)?;
            }
            model::train()?.save_weights(weights)?;
        }
        [action, weights] if action == "predict" => {
            println!("{:.4}", model::predict(Path::new(weights))?);
        }
        _ => return Err("use train <weights> or predict <weights>".into()),
    }
    Ok(())
}
