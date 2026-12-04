#[path = "../template/model.rs"]
mod model;
mod project;

use std::{env, error::Error, ffi::OsString, fs, io::Write, path::Path, process::ExitCode};
use xiyiml::nn::Module;
use xiyiml::safetensors::{self, SafeTensorFile, SafeTensorLimits, SafeTensors};

const HELP: &str = "\
XiyiML CPU AI research framework

Usage:
  xiyiml --version
  xiyiml --license                 Print the Apache License 2.0
  xiyiml new <directory>          Create an offline Rust project in a new directory
  xiyiml demo train <weights>     Train y = 2x + 1 and create a new SafeTensors file
  xiyiml demo predict <weights>   Load the demo model and predict y at x = 2
  xiyiml inspect <weights>        List SafeTensors names, data types and shapes";

fn train_to(path: &Path) -> Result<(), Box<dyn Error>> {
    let model = model::train()?;
    let weights = SafeTensors::new(model.state_dict(), Default::default())?;
    let bytes = safetensors::encode(&weights)?;
    let mut file = fs::File::create_new(path)?;
    file.write_all(&bytes)?;
    file.sync_all()?;
    println!("Saved {}", path.display());
    Ok(())
}

fn inspect(path: &Path) -> Result<(), Box<dyn Error>> {
    // Inspection reads the bounded header, even for files larger than an in-memory model.
    let limits = SafeTensorLimits {
        max_file_bytes: isize::MAX as usize - 1,
        max_elements: usize::MAX,
        ..Default::default()
    };
    let file = SafeTensorFile::open_with_limits(path, limits)?;
    println!("NAME\tDTYPE\tSHAPE");
    for (name, info) in file.tensors() {
        println!("{name:?}\t{:?}\t{:?}", info.dtype, info.shape);
    }
    Ok(())
}

fn run(args: &[OsString]) -> Result<(), Box<dyn Error>> {
    match args {
        [] => println!("{HELP}"),
        [flag] if flag == "--help" || flag == "-h" => println!("{HELP}"),
        [flag] if flag == "--license" => print!("{}", include_str!("../../LICENSE")),
        [flag] if flag == "--version" || flag == "-V" => {
            println!("XiyiML {}", env!("CARGO_PKG_VERSION"))
        }
        [cmd, dir] if cmd == "new" => {
            let dir = Path::new(dir);
            project::create(dir)
                .map_err(|err| format!("cannot create {}: {err}", dir.display()))?;
            println!(
                "Created {}. Run cargo run --offline from that directory.",
                dir.display()
            );
        }
        [cmd, path] if cmd == "inspect" => inspect(Path::new(path))?,
        [cmd, action, path] if cmd == "demo" && action == "train" => {
            let path = Path::new(path);
            train_to(path).map_err(|err| format!("cannot save {}: {err}", path.display()))?;
        }
        [cmd, action, path] if cmd == "demo" && action == "predict" => {
            println!("{:.4}", model::predict(Path::new(path))?);
        }
        _ => return Err("invalid arguments. Run xiyiml --help for usage.".into()),
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("xiyiml: {error}");
            ExitCode::FAILURE
        }
    }
}
