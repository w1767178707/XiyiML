mod model;

use std::path::Path;
use xiyiml::Result;
use xiyiml::nn::ModuleExt;

fn main() -> Result<()> {
    let weights = Path::new("linear.safetensors");
    model::train()?.save_weights(weights)?;
    println!("{:.4}", model::predict(weights)?);
    Ok(())
}
