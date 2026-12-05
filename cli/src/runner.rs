use crate::project;
use std::collections::hash_map::DefaultHasher;
use std::ffi::OsStr;
use std::fmt::Write;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf, absolute};
use std::{env, fs, io, process::Command};

fn cache_dir() -> io::Result<PathBuf> {
    if let Some(path) = env::var_os("XIYIML_CACHE_DIR").filter(|p| !p.is_empty()) {
        return absolute(path);
    }
    let cache = if cfg!(windows) {
        env::var_os("LOCALAPPDATA").map(PathBuf::from)
    } else {
        env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
            .or_else(|| {
                env::var_os("HOME").map(PathBuf::from).map(|p| {
                    p.join(if cfg!(target_os = "macos") {
                        "Library/Caches"
                    } else {
                        ".cache"
                    })
                })
            })
    };
    let cache =
        cache.ok_or_else(|| io::Error::other("set XIYIML_CACHE_DIR to a writable directory"))?;
    absolute(cache.join("xiyiml"))
}

fn fingerprint(value: impl Hash) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

fn manifest_path_literal(path: &Path) -> io::Result<String> {
    let path = path.to_str().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "Cargo manifest paths must be valid Unicode",
        )
    })?;
    let mut result = String::from("\"");
    for ch in path.chars() {
        match ch {
            '"' => result.push_str("\\\""),
            '\\' => result.push_str("\\\\"),
            c if c.is_ascii_control() => write!(&mut result, "\\u{:04x}", c as u32).unwrap(),
            c => result.push(c),
        }
    }
    result.push('"');
    Ok(result)
}

fn cached_file(path: &Path, contents: &str) -> io::Result<()> {
    if path.is_file() {
        if fs::read(path)? != contents.as_bytes() {
            return Err(io::Error::other(format!(
                "unexpected cached file {}",
                path.display()
            )));
        }
    } else {
        let staged = path.with_extension("tmp");
        fs::write(&staged, contents)?;
        fs::rename(staged, path)?;
    }
    Ok(())
}

fn prepare(cache: &Path, source: &Path, module: bool) -> io::Result<PathBuf> {
    fs::create_dir_all(cache)?;
    let lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(cache.join("prepare.lock"))?;
    lock.lock()?;
    let library = cache.join("sdk");
    if !library.join(".ready").is_file() {
        project::write_sdk(&library)?;
        fs::write(library.join(".ready"), [])?;
    }
    let driver = include_str!("../template/main.rs");
    let name = format!("xiyi-model-{:016x}", fingerprint((source, module, driver)));
    let app = cache.join("models").join(&name);
    fs::create_dir_all(&app)?;
    let path = if module {
        let import = format!("#[path = {:?}]\nmod model;", source);
        cached_file(
            &app.join("main.rs"),
            &driver.replacen("mod model;", &import, 1),
        )?;
        "\"main.rs\"".to_owned()
    } else {
        manifest_path_literal(source)?
    };
    let contents = format!(
        "[package]\nname = \"{name}\"\nversion = \"0.0.0\"\nedition = \"2024\"\n\n\
         [workspace]\n\n[dependencies]\nxiyiml = {{ path = \"../../sdk\" }}\n\n\
         [[bin]]\nname = \"{name}\"\npath = {path}\n"
    );
    let manifest = app.join("Cargo.toml");
    cached_file(&manifest, &contents)?;
    Ok(manifest)
}

pub(super) fn run(action: &OsStr, source: &Path, weights: &Path, module: bool) -> io::Result<()> {
    let source = fs::canonicalize(source)
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", source.display())))?;
    if !source.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected a model source file",
        ));
    }
    let weights = absolute(weights)?;
    if weights.canonicalize().is_ok_and(|p| p == source) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "model source and weight paths must differ",
        ));
    }
    let sdk = fingerprint((project::SDK_MANIFEST, project::SDK));
    let cache = cache_dir()?.join(format!("runner-{}-{sdk:016x}", env!("CARGO_PKG_VERSION")));
    let manifest = prepare(&cache, &source, module)?;
    if action == "train"
        && let Some(parent) = weights.parent()
    {
        fs::create_dir_all(parent)?;
    }
    let mut cargo = Command::new("cargo");
    if env::var_os("RUSTUP_TOOLCHAIN").is_none() {
        cargo.env("RUSTUP_TOOLCHAIN", env!("XIYIML_RUST_CHANNEL"));
    }
    let status = cargo
        .args([
            "run",
            "--quiet",
            "--offline",
            "--release",
            "--manifest-path",
        ])
        .arg(manifest)
        .arg("--target-dir")
        .arg(cache.join("target"))
        .arg("--")
        .arg(action)
        .arg(weights)
        .status()
        .map_err(|e| io::Error::new(e.kind(), format!("cannot start cargo: {e}")))?;
    if !status.success() {
        return Err(io::Error::other(format!(
            "model {} exited with {status}",
            source.display()
        )));
    }
    Ok(())
}
