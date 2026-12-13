//! Data preparation with caller-provided transport and no network access at import.
use super::{Error, Path, Result};
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::PathBuf,
};
mod checksum;
mod zip;
pub use zip::{ZipLimits, extract_zips};

/// MD5 follows the upstream archive manifests and detects accidental corruption only.
#[derive(Debug, Clone, Copy)]
pub struct DatasetResource {
    pub file: &'static str,
    pub url: &'static str,
    pub md5: &'static str,
}

impl DatasetResource {
    pub fn verify(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        if !fs::symlink_metadata(path)?.is_file()
            || !checksum::digest(File::open(path)?)?.eq_ignore_ascii_case(self.md5)
        {
            return Err(Error::Format(format!(
                "archive checksum mismatch for {}",
                self.file
            )));
        }
        Ok(())
    }
    /// Reuse a verified file or stream one from a local mirror or HTTPS client.
    /// Never overwrite an existing file, even if validation fails.
    pub fn fetch<R: Read>(
        &self,
        root: impl AsRef<Path>,
        source: impl FnOnce(&Self) -> Result<R>,
    ) -> Result<PathBuf> {
        let root = root.as_ref();
        let name = super::dataset::child_name(self.file)?;
        let path = root.join(name);
        if path.try_exists()? {
            self.verify(&path)?;
            return Ok(path);
        }
        fs::create_dir_all(root)?;
        let mut input = source(self)?;
        let tmp = root.join(format!(".{}.partial", self.file));
        let mut out = File::create_new(&tmp)?;
        let result = (|| -> Result<()> {
            std::io::copy(&mut input, &mut out)?;
            out.flush()?;
            drop(out);
            self.verify(&tmp)?;
            fs::hard_link(&tmp, &path)?;
            Ok(())
        })();
        fs::remove_file(tmp)?;
        result?;
        Ok(path)
    }
}

/// Fetch a full resource set and extract its verified archives into a new folder.
pub fn prepare_zips<R: Read>(
    resources: &[DatasetResource],
    download: impl AsRef<Path>,
    dest: impl AsRef<Path>,
    limits: ZipLimits,
    mut source: impl FnMut(&DatasetResource) -> Result<R>,
) -> Result<usize> {
    if resources.is_empty() {
        return Err(Error::InvalidArgument(
            "expected at least one archive".into(),
        ));
    }
    let files = resources
        .iter()
        .map(|r| r.fetch(&download, &mut source))
        .collect::<Result<Vec<_>>>()?;
    extract_zips(files, dest, limits)
}

pub const CIFAR10_DVS: &[DatasetResource] = &[
    DatasetResource {
        file: "airplane.zip",
        url: "https://ndownloader.figshare.com/files/7712788",
        md5: "0afd5c4bf9ae06af762a77b180354fdd",
    },
    DatasetResource {
        file: "automobile.zip",
        url: "https://ndownloader.figshare.com/files/7712791",
        md5: "8438dfeba3bc970c94962d995b1b9bdd",
    },
    DatasetResource {
        file: "bird.zip",
        url: "https://ndownloader.figshare.com/files/7712794",
        md5: "a9c207c91c55b9dc2002dc21c684d785",
    },
    DatasetResource {
        file: "cat.zip",
        url: "https://ndownloader.figshare.com/files/7712812",
        md5: "52c63c677c2b15fa5146a8daf4d56687",
    },
    DatasetResource {
        file: "deer.zip",
        url: "https://ndownloader.figshare.com/files/7712815",
        md5: "b6bf21f6c04d21ba4e23fc3e36c8a4a3",
    },
    DatasetResource {
        file: "dog.zip",
        url: "https://ndownloader.figshare.com/files/7712818",
        md5: "f379ebdf6703d16e0a690782e62639c3",
    },
    DatasetResource {
        file: "frog.zip",
        url: "https://ndownloader.figshare.com/files/7712842",
        md5: "cad6ed91214b1c7388a5f6ee56d08803",
    },
    DatasetResource {
        file: "horse.zip",
        url: "https://ndownloader.figshare.com/files/7712851",
        md5: "e7cbbf77bec584ffbf913f00e682782a",
    },
    DatasetResource {
        file: "ship.zip",
        url: "https://ndownloader.figshare.com/files/7712836",
        md5: "41c7bd7d6b251be82557c6cce9a7d5c9",
    },
    DatasetResource {
        file: "truck.zip",
        url: "https://ndownloader.figshare.com/files/7712839",
        md5: "89f3922fd147d9aeff89e76a2b0b70a7",
    },
];
pub const BULLYING10K: &[DatasetResource] = &[
    DatasetResource {
        file: "handshake.zip",
        url: "https://figshare.com/ndownloader/files/41268834",
        md5: "681d70f499e736a1e805305284ddc425",
    },
    DatasetResource {
        file: "slapping.zip",
        url: "https://figshare.com/ndownloader/files/41247021",
        md5: "84b41d6805958f9f62f425223916ffc2",
    },
    DatasetResource {
        file: "punching.zip",
        url: "https://figshare.com/ndownloader/files/41263314",
        md5: "40954f480ab210099d448b7b88fc4719",
    },
    DatasetResource {
        file: "walking.zip",
        url: "https://figshare.com/ndownloader/files/41247024",
        md5: "56e4cac9c0814ce701c3b2292c15b6a9",
    },
    DatasetResource {
        file: "fingerguess.zip",
        url: "https://figshare.com/ndownloader/files/41253057",
        md5: "f83114e5b4f0ea57cac86fb080c7e4d7",
    },
    DatasetResource {
        file: "strangling.zip",
        url: "https://figshare.com/ndownloader/files/41261904",
        md5: "8185ecd6f3147e9b609d22f06270aa86",
    },
    DatasetResource {
        file: "greeting.zip",
        url: "https://figshare.com/ndownloader/files/41268792",
        md5: "4a763fad728b04c8356db8544f1121fe",
    },
    DatasetResource {
        file: "pushing.zip",
        url: "https://figshare.com/ndownloader/files/41268951",
        md5: "7986c74ade7149a98672120a89b13ba8",
    },
    DatasetResource {
        file: "hairgrabs.zip",
        url: "https://figshare.com/ndownloader/files/41277855",
        md5: "a9cf690ed0a3305da4a4b8e110f64db1",
    },
    DatasetResource {
        file: "kicking.zip",
        url: "https://figshare.com/ndownloader/files/41278008",
        md5: "6c3218f977de4ac29c84a10b17779c33",
    },
];
pub const AUDITORY: &[DatasetResource] = &[
    DatasetResource {
        file: "shd_train.h5.zip",
        url: "https://zenkelab.org/datasets/shd_train.h5.zip",
        md5: "f3252aeb598ac776c1b526422d90eecb",
    },
    DatasetResource {
        file: "shd_test.h5.zip",
        url: "https://zenkelab.org/datasets/shd_test.h5.zip",
        md5: "1503a5064faa34311c398fb0a1ed0a6f",
    },
    DatasetResource {
        file: "ssc_train.h5.zip",
        url: "https://zenkelab.org/datasets/ssc/ssc_train.h5.zip",
        md5: "d102be95e7144fcc0553d1f45ba94170",
    },
    DatasetResource {
        file: "ssc_valid.h5.zip",
        url: "https://zenkelab.org/datasets/ssc/ssc_valid.h5.zip",
        md5: "b4eee3516a4a90dd0c71a6ac23a8ae43",
    },
    DatasetResource {
        file: "ssc_test.h5.zip",
        url: "https://zenkelab.org/datasets/ssc/ssc_test.h5.zip",
        md5: "a35ff1e9cffdd02a20eb850c17c37748",
    },
];
