use super::{
    dataset::{child_name, files},
    *,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::PathBuf,
};

pub const CIFAR10_DVS_CLASSES: [&str; 10] = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
];

fn name(file: &Path) -> Result<&str> {
    file.file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(invalid)
}

fn plain(path: PathBuf, label: i64) -> EventSample {
    EventSample {
        path,
        label,
        window: None,
    }
}

fn split_dir(root: &Path, split: EventSplit) -> Result<PathBuf> {
    Ok(root.join(match split {
        EventSplit::Train => "train",
        EventSplit::Test => "test",
        EventSplit::Validation => return Err(invalid()),
    }))
}

impl EventDataset {
    pub fn len(&self) -> usize {
        self.samples().len()
    }
    pub fn is_empty(&self) -> bool {
        self.samples().is_empty()
    }
    pub fn format(&self) -> EventFormat {
        self.format
    }

    /// Read one example, respecting any half-open annotation interval.
    pub fn get(&self, index: usize) -> Result<(EventStream, i64)> {
        let s = self.samples().get(index).ok_or_else(invalid)?;
        let stream = EventStream::load(&s.path, self.format)?;
        Ok((
            match &s.window {
                Some(r) => stream.window(r.start, r.end)?,
                None => stream,
            },
            s.label,
        ))
    }

    /// Open an extracted dataset. CIFAR10-DVS uses the TEBN split.
    pub fn from_split(
        root: impl AsRef<Path>,
        format: EventFormat,
        split: EventSplit,
    ) -> Result<Self> {
        let root = root.as_ref();
        match format {
            EventFormat::NMnist => {
                let folder = match split {
                    EventSplit::Train => "Train",
                    EventSplit::Test => "Test",
                    EventSplit::Validation => return Err(invalid()),
                };
                let p = root.join(folder);
                let data = Self::from_folders(
                    if p.is_dir() {
                        p
                    } else {
                        split_dir(root, split)?
                    },
                    format,
                )?;
                if data.samples().iter().any(|s| s.label >= 10) {
                    return Err(invalid());
                }
                Ok(data)
            }
            EventFormat::Cifar10Dvs => Self::cifar10_tebn(root, split),
            EventFormat::Hardvs => Self::hardvs(root, split),
            EventFormat::Bullying10k => Self::bullying10k(root, split),
            EventFormat::Dvs128Gesture => {
                let file = match split {
                    EventSplit::Train => "trials_to_train.txt",
                    EventSplit::Test => "trials_to_test.txt",
                    EventSplit::Validation => return Err(invalid()),
                };
                Self::gesture_split(root.join(file))
            }
            EventFormat::EsImageNet => Self::es_imagenet(root, split),
            EventFormat::DvsLip => {
                let dir = split_dir(root, split)?;
                let names = ["train", "test"]
                    .into_iter()
                    .map(|d| root.join(d))
                    .filter(|d| d.is_dir())
                    .map(|d| files(&d, true))
                    .collect::<Result<Vec<_>>>()?
                    .into_iter()
                    .flatten()
                    .map(|dir| name(&dir).map(str::to_owned))
                    .collect::<Result<BTreeSet<_>>>()?;
                let mut samples = Vec::new();
                for (i, cat) in names.into_iter().enumerate() {
                    let class = dir.join(cat);
                    if class.is_dir() {
                        for path in files(&class, false)? {
                            if matches!(
                                path.extension().and_then(|s| s.to_str()),
                                Some("npz" | "npy")
                            ) {
                                samples.push(plain(path, i as i64));
                            }
                        }
                    }
                }
                Self::new(format, samples)
            }
            _ => Err(Error::InvalidArgument(
                "no predefined split for this event format".into(),
            )),
        }
    }

    /// The final integer in `cifar10_<class>_<id>` selects test (0..100) or train (100..1000).
    /// Accept either AEDAT or converted NPZ directories, including sparse subsets.
    pub fn cifar10_tebn(root: impl AsRef<Path>, split: EventSplit) -> Result<Self> {
        let root = root.as_ref();
        let sub = split_dir(root, split)?;
        let partitioned = sub.is_dir();
        let dir = if partitioned { sub.as_path() } else { root };
        let mut samples = BTreeMap::new();
        let mut format = None;
        for (label, class) in CIFAR10_DVS_CLASSES.into_iter().enumerate() {
            let category = dir.join(class);
            if !category.is_dir() {
                continue;
            }
            let prefix = format!("cifar10_{class}_");
            for path in files(&category, false)? {
                let kind = match path.extension().and_then(|s| s.to_str()) {
                    Some("npz") => EventFormat::Npz {
                        width: 128,
                        height: 128,
                    },
                    Some("aedat") => EventFormat::Cifar10Dvs,
                    _ => continue,
                };
                let id = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .and_then(|s| s.strip_prefix(&prefix))
                    .filter(|s| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit()))
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|&v| v < 1000)
                    .ok_or_else(invalid)?;
                if (id < 100) != (split == EventSplit::Test) {
                    if partitioned {
                        return Err(invalid());
                    }
                    continue;
                }
                if format.replace(kind).is_some_and(|k| k != kind)
                    || samples
                        .insert((label, id), plain(path, label as i64))
                        .is_some()
                {
                    return Err(invalid());
                }
            }
        }
        Self::new(format.ok_or_else(invalid)?, samples.into_values().collect())
    }

    /// Train labels come from lexicographically sorted directories, matching a folder dataset.
    /// Validation (also called test) refers to the same class names in vallabel.txt.
    pub fn es_imagenet(root: impl AsRef<Path>, split: EventSplit) -> Result<Self> {
        let root = root.as_ref();
        let train = root.join("train");
        let names = files(&train, true)?
            .into_iter()
            .enumerate()
            .map(|(i, p)| Ok((name(&p)?.to_owned(), i as i64)))
            .collect::<Result<BTreeMap<_, _>>>()?;
        let mut samples = Vec::new();
        let manifest = root.join("vallabel.txt");
        if split == EventSplit::Train || !manifest.is_file() {
            let dir = if split == EventSplit::Train {
                train
            } else {
                root.join("test")
            };
            for cat in files(&dir, true)? {
                let label = *names.get(name(&cat)?).ok_or_else(invalid)?;
                for path in files(&cat, false)? {
                    if path.extension().is_some_and(|e| e == "npz") {
                        samples.push(plain(path, label))
                    }
                }
            }
        } else {
            let val = root.join("val").canonicalize()?;
            let mut seen = BTreeSet::new();
            let text = fs::read_to_string(manifest)?;
            for row in text
                .trim_start_matches('\u{feff}')
                .lines()
                .filter(|s| !s.trim().is_empty())
            {
                let mut parts = row.split_whitespace();
                let file = child_name(parts.next().ok_or_else(invalid)?)?;
                let id = parts
                    .next()
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or_else(invalid)?;
                let label = *names.get(&format!("class{id}")).ok_or_else(invalid)?;
                let path = val.join(file);
                if parts.next().is_some()
                    || !file.ends_with(".npz")
                    || !fs::symlink_metadata(&path)?.is_file()
                    || !seen.insert(file)
                {
                    return Err(invalid());
                }
                samples.push(plain(path, label))
            }
        }
        Self::new(EventFormat::EsImageNet, samples)
    }
}

impl AuditoryDataset {
    pub fn from_split(
        root: impl AsRef<Path>,
        format: AuditoryFormat,
        split: EventSplit,
    ) -> Result<Self> {
        let key = match format {
            AuditoryFormat::SpikingHeidelbergDigits => "shd",
            AuditoryFormat::SpikingSpeechCommands => "ssc",
        };
        let partition = match split {
            EventSplit::Train => "train",
            EventSplit::Test => "test",
            EventSplit::Validation if format == AuditoryFormat::SpikingSpeechCommands => "valid",
            _ => return Err(invalid()),
        };
        Self::open(root.as_ref().join(format!("{key}_{partition}.h5")), format)
    }
}
