use std::{fs, io, io::Write, path::Path};

pub(super) const SDK: &[(&str, &[u8])] = include!(concat!(env!("OUT_DIR"), "/sdk.rs"));
pub(super) const SDK_MANIFEST: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/sdk.toml"));
const APP_MANIFEST: &str = concat!(
    "[package]\nname = \"xiyi-app\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n",
    "[workspace]\n\n[dependencies]\nxiyiml = { path = \"vendor/xiyiml\", version = \"=",
    env!("CARGO_PKG_VERSION"),
    "\" }\n"
);

fn write_new(path: impl AsRef<Path>, data: impl AsRef<[u8]>) -> io::Result<()> {
    fs::File::create_new(path)?.write_all(data.as_ref())
}

fn populate(dir: &Path, example: Option<&[u8]>) -> io::Result<()> {
    write_new(dir.join("Cargo.toml"), APP_MANIFEST)?;
    write_new(
        dir.join("rust-toolchain.toml"),
        include_bytes!("../../rust-toolchain.toml"),
    )?;
    fs::create_dir(dir.join("src"))?;
    write_new(
        dir.join("src/main.rs"),
        example.unwrap_or(include_bytes!("../template/main.rs")),
    )?;
    if example.is_none() {
        write_new(
            dir.join("src/model.rs"),
            include_bytes!("../template/model.rs"),
        )?;
    }
    write_sdk(&dir.join("vendor/xiyiml"))
}

pub(super) fn write_sdk(library: &Path) -> io::Result<()> {
    fs::create_dir_all(library)?;
    fs::write(library.join("Cargo.toml"), SDK_MANIFEST)?;
    for &(name, data) in SDK {
        let file = library.join(name);
        fs::create_dir_all(file.parent().unwrap())?;
        fs::write(file, data)?;
    }
    Ok(())
}

pub(super) fn create_model(path: &Path) -> io::Result<()> {
    let model = include_str!("../template/model.rs");
    let main = include_str!("../template/main.rs");
    let inline = format!("mod model {{\n{model}\n}}");
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    write_new(path, main.replacen("mod model;", &inline, 1))
}

pub fn create(dir: &Path, example: Option<&[u8]>) -> io::Result<()> {
    if let Some(parent) = dir.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(dir)?;
    populate(dir, example).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("incomplete project in {}: {error}", dir.display()),
        )
    })
}
