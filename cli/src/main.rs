#[path = "../template/model.rs"]
mod model;
mod project;
mod runner;

use std::{env, error::Error, ffi::OsString, fs, io::Write, path::Path, process::ExitCode};
use xiyiml::nn::Module;
use xiyiml::safetensors::{self, SafeTensorFile, SafeTensorLimits, SafeTensors};

const HELP: &str = "\
XiyiML CPU AI research framework

Usage:
  xiyiml --version
  xiyiml datasets [vision|audio|text]  List dataset availability and Rust readers
  xiyiml --license                Print the framework and dataset licenses
  xiyiml new <directory>          Create an offline Rust project in a new directory
  xiyiml new <directory> --example <semeion|fashion-mnist|ag-news|yesno|spiking|spiking-events>
  xiyiml init-model <model.rs>    Create a standalone Rust model at a path of your choice
  xiyiml train <model.rs> <weights> [--module]    Compile and run the train action
  xiyiml predict <model.rs> <weights> [--module]  Compile and run the predict action
      --module accepts a model with public train() and predict(&Path) functions
  xiyiml demo train <weights>     Train y = 2x + 1 and create a new SafeTensors file
  xiyiml demo predict <weights>   Load the demo model and predict y at x = 2
  xiyiml inspect <weights>        List SafeTensors names, data types and shapes";

fn train_to(path: &Path) -> Result<(), Box<dyn Error>> {
    let model = model::train()?;
    let weights = SafeTensors::new(model.state_dict(), Default::default())?;
    let bytes = safetensors::encode(&weights)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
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
        [flag] if flag == "--license" => print!(
            "{}\n{}",
            include_str!("../../LICENSE"),
            include_str!(concat!(env!("OUT_DIR"), "/dataset-notices.txt"))
        ),
        [flag] if flag == "--version" || flag == "-V" => {
            println!("XiyiML {}", env!("CARGO_PKG_VERSION"))
        }
        [cmd, args @ ..] if cmd == "datasets" => {
            let domain = match args {
                [] => None,
                [domain] if domain == "vision" || domain == "audio" || domain == "text" => {
                    domain.to_str()
                }
                _ => return Err("use xiyiml datasets [vision|audio|text]".into()),
            };
            for (index, row) in xiyiml::datasets::PYTORCH_CATALOG_TSV.lines().enumerate() {
                if index == 0
                    || domain.is_none()
                    || row.split_once('\t').map(|(key, _)| key) == domain
                {
                    println!("{row}");
                }
            }
        }
        [cmd, dir] if cmd == "new" => {
            let dir = Path::new(dir);
            project::create(dir, None)
                .map_err(|err| format!("cannot create {}: {err}", dir.display()))?;
            println!(
                "Created {}. Run cargo run --offline from that directory.",
                dir.display()
            );
        }
        [cmd, dir, flag, name] if cmd == "new" && flag == "--example" => {
            let (template, arguments): (&[u8], &str) = match name.to_str() {
                Some("semeion") => (
                    include_bytes!("../../tutorials/semeion/model.rs"),
                    "<weights>",
                ),
                Some("fashion-mnist") => (
                    include_bytes!("../../tutorials/fashion-mnist/model.rs"),
                    "<weights>",
                ),
                Some("ag-news") => (
                    include_bytes!("../../examples/text_classification.rs"),
                    "<train.csv> <weights>",
                ),
                Some("yesno") => (
                    include_bytes!("../../examples/yesno.rs"),
                    "<waves_yesno_dir> <weights>",
                ),
                Some("spiking") => (
                    include_bytes!("../../examples/spiking_classifier.rs"),
                    "<weights>",
                ),
                Some("spiking-events") => (
                    include_bytes!("../../examples/spiking_events.rs"),
                    "<Train> <weights.safetensors> [epochs]",
                ),
                _ => {
                    return Err(
                        "choose --example semeion, fashion-mnist, ag-news, yesno, spiking or spiking-events".into(),
                    );
                }
            };
            let dir = Path::new(dir);
            project::create(dir, Some(template))
                .map_err(|err| format!("cannot create {}: {err}", dir.display()))?;
            println!(
                "Created {}. Run cargo run --release --offline -- train {arguments} from that directory.",
                dir.display()
            );
        }
        [cmd, path] if cmd == "inspect" => inspect(Path::new(path))?,
        [cmd, path] if cmd == "init-model" => {
            let path = Path::new(path);
            project::create_model(path)
                .map_err(|err| format!("cannot create {}: {err}", path.display()))?;
            println!("Created {}", path.display());
        }
        [action, source, weights, options @ ..] if action == "train" || action == "predict" => {
            let module = match options {
                [] => false,
                [flag] if flag == "--module" => true,
                _ => return Err("expected <model.rs> <weights> [--module]".into()),
            };
            runner::run(action, Path::new(source), Path::new(weights), module)?;
        }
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
