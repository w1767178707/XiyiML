use std::{fs, io, io::Write, path::Path};

const SDK: &[(&str, &[u8])] = include!(concat!(env!("OUT_DIR"), "/sdk.rs"));
const APP_MANIFEST: &str = concat!(
    "[package]\nname = \"xiyi-app\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n",
    "[workspace]\n\n[dependencies]\nxiyiml = { path = \"vendor/xiyiml\", version = \"=",
    env!("CARGO_PKG_VERSION"),
    "\" }\n"
);

fn write_new(path: impl AsRef<Path>, data: impl AsRef<[u8]>) -> io::Result<()> {
    fs::File::create_new(path)?.write_all(data.as_ref())
}

fn populate(dir: &Path) -> io::Result<()> {
    write_new(dir.join("Cargo.toml"), APP_MANIFEST)?;
    write_new(
        dir.join("rust-toolchain.toml"),
        include_bytes!("../../rust-toolchain.toml"),
    )?;
    fs::create_dir(dir.join("src"))?;
    write_new(
        dir.join("src/main.rs"),
        include_bytes!("../template/main.rs"),
    )?;
    write_new(
        dir.join("src/model.rs"),
        include_bytes!("../template/model.rs"),
    )?;
    let library = dir.join("vendor/xiyiml");
    fs::create_dir_all(&library)?;
    write_new(
        library.join("Cargo.toml"),
        include_bytes!(concat!(env!("OUT_DIR"), "/sdk.toml")),
    )?;
    for &(name, data) in SDK {
        let file = library.join(name);
        fs::create_dir_all(file.parent().unwrap())?;
        write_new(file, data)?;
    }
    Ok(())
}

pub fn create(dir: &Path) -> io::Result<()> {
    fs::create_dir(dir)?;
    populate(dir).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("incomplete project in {}: {error}", dir.display()),
        )
    })
}
