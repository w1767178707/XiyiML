use std::env;
use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};

fn collect_sources(root: &Path, dir: &Path, files: &mut Vec<String>) -> std::io::Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            collect_sources(root, &path, files)?;
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            let relative = path.strip_prefix(root).unwrap().to_str().unwrap();
            files.push(relative.replace('\\', "/"));
        }
    }
    Ok(())
}

fn main() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    for input in ["src", "Cargo.toml", "LICENSE", "rust-toolchain.toml"] {
        println!("cargo::rerun-if-changed=../{input}");
    }
    let manifest = fs::read_to_string(root.join("Cargo.toml")).unwrap();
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
    collect_sources(root, &root.join("src"), &mut files).unwrap();
    files.sort();
    let mut table = String::from("&[\n");
    for name in files {
        writeln!(
            table,
            "({name:?}, include_bytes!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/../\", {name:?}))),"
        )
        .unwrap();
    }
    table.push(']');
    fs::write(out.join("sdk.rs"), table).unwrap();
}
