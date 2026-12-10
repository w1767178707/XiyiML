use std::env;
use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};

fn collect_files(root: &Path, dir: &Path, files: &mut Vec<String>) -> std::io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            collect_files(root, &path, files)?;
        } else if entry.file_type()?.is_file() {
            let relative = path.strip_prefix(root).unwrap().to_str().unwrap();
            files.push(relative.replace('\\', "/"));
        }
    }
    Ok(())
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    for input in [
        "src",
        "datasets",
        "Cargo.toml",
        "LICENSE",
        "rust-toolchain.toml",
        "packaging/standalone.rs",
    ] {
        println!("cargo::rerun-if-changed=../{input}");
    }
    let manifest = fs::read_to_string(root.join("Cargo.toml")).unwrap();
    let toolchain = fs::read_to_string(root.join("rust-toolchain.toml")).unwrap();
    let channel = toolchain
        .lines()
        .filter_map(|line| line.split_once('='))
        .find(|(key, _)| key.trim() == "channel")
        .expect("toolchain channel is required")
        .1
        .trim()
        .trim_matches('"');
    println!("cargo::rustc-env=XIYIML_RUST_CHANNEL={channel}");
    let package: Vec<_> = manifest
        .lines()
        .map(str::trim)
        .skip_while(|line| *line != "[package]")
        .skip(1)
        .take_while(|line| !line.starts_with('['))
        .filter_map(|line| line.split_once('='))
        .map(|(key, value)| (key.trim(), value.trim()))
        .collect();
    let mut sdk_manifest = String::from("[package]\n");
    for key in [
        "name",
        "version",
        "edition",
        "rust-version",
        "license",
        "description",
    ] {
        let (_, value) = package
            .iter()
            .find(|(k, _)| *k == key)
            .unwrap_or_else(|| panic!("framework manifest is missing {key}"));
        if key == "version" {
            assert_eq!(
                *value,
                format!("{:?}", env!("CARGO_PKG_VERSION")),
                "CLI and SDK version mismatch"
            );
        }
        writeln!(sdk_manifest, "{key} = {value}").unwrap();
    }
    fs::write(out.join("sdk.toml"), sdk_manifest).unwrap();

    let mut files = vec!["LICENSE".to_owned()];
    collect_files(root, &root.join("src"), &mut files).unwrap();
    files.retain(|name| {
        (name == "LICENSE" || name.ends_with(".rs"))
            && !matches!(name.as_str(), "src/cpu_ann.rs" | "src/dataset_api.rs")
    });
    collect_files(root, &root.join("datasets"), &mut files).unwrap();
    files.sort();
    let mut notices = String::new();
    for name in files.iter().filter(|name| name.starts_with("datasets/")) {
        if name.ends_with(".md") || name.ends_with(".txt") || name.contains("/LICENSE") {
            writeln!(
                notices,
                "\n{name}\n{}",
                fs::read_to_string(root.join(name)).unwrap()
            )
            .unwrap();
        }
    }
    fs::write(out.join("dataset-notices.txt"), notices).unwrap();
    let mut table = String::from("&[\n");
    for name in files {
        let source = if name == "src/lib.rs" {
            "packaging/standalone.rs"
        } else {
            &name
        };
        writeln!(
            table,
            "({name:?}, include_bytes!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/../\", {source:?}))),"
        )
        .unwrap();
    }
    table.push(']');
    fs::write(out.join("sdk.rs"), table).unwrap();
}
