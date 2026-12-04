use super::*;

/// A borrowed dataset view, preserving duplicate indices and the given order.
#[derive(Debug)]
pub struct Subset<'a, D: Dataset + ?Sized> {
    dataset: &'a D,
    indices: Vec<usize>,
}
impl<'a, D: Dataset + ?Sized> Subset<'a, D> {
    pub fn new(dataset: &'a D, indices: Vec<usize>) -> Result<Self> {
        if indices.iter().any(|&i| i >= dataset.len()) {
            return Err(Error::InvalidArgument(
                "subset index outside dataset".into(),
            ));
        }
        Ok(Self { dataset, indices })
    }
    pub fn indices(&self) -> &[usize] {
        &self.indices
    }
    pub fn dataset(&self) -> &'a D {
        self.dataset
    }
}
impl<D: Dataset + ?Sized> Dataset for Subset<'_, D> {
    fn len(&self) -> usize {
        self.indices.len()
    }
    fn get(&self, index: usize) -> Result<Sample> {
        self.dataset.get(
            *self
                .indices
                .get(index)
                .ok_or_else(|| Error::InvalidArgument("subset index out of range".into()))?,
        )
    }
}

#[derive(Debug)]
pub struct ConcatDataset<'a> {
    datasets: Vec<&'a dyn Dataset>,
    cumulative: Vec<usize>,
}
impl<'a> ConcatDataset<'a> {
    pub fn new(datasets: Vec<&'a dyn Dataset>) -> Result<Self> {
        if datasets.is_empty() {
            return Err(Error::InvalidArgument(
                "concatenation requires at least one dataset".into(),
            ));
        }
        let mut count = 0usize;
        let mut cumulative = Vec::with_capacity(datasets.len());
        for dataset in &datasets {
            count = count.checked_add(dataset.len()).ok_or_else(|| {
                Error::InvalidShape("concatenated dataset length overflow".into())
            })?;
            cumulative.push(count);
        }
        Ok(Self {
            datasets,
            cumulative,
        })
    }
    pub fn cumulative_sizes(&self) -> &[usize] {
        &self.cumulative
    }
}
impl Dataset for ConcatDataset<'_> {
    fn len(&self) -> usize {
        self.cumulative.last().copied().unwrap_or(0)
    }
    fn get(&self, index: usize) -> Result<Sample> {
        if index >= self.len() {
            return Err(Error::InvalidArgument(
                "concatenated dataset index out of range".into(),
            ));
        }
        let part = self.cumulative.partition_point(|&end| end <= index);
        let start = if part == 0 {
            0
        } else {
            self.cumulative[part - 1]
        };
        self.datasets[part].get(index - start)
    }
}

/// Zip equal-length datasets and stack their inputs/targets along a new leading
/// axis. Unlike PyTorch's heterogeneous tuple StackDataset, Sample has exactly
/// two tensors, so component shapes and dtypes must be stack-compatible.
#[derive(Debug)]
pub struct StackDataset<'a> {
    datasets: Vec<&'a dyn Dataset>,
    length: usize,
}
impl<'a> StackDataset<'a> {
    pub fn new(datasets: Vec<&'a dyn Dataset>) -> Result<Self> {
        let length = datasets
            .first()
            .ok_or_else(|| Error::InvalidArgument("stacking requires at least one dataset".into()))?
            .len();
        if datasets.iter().any(|d| d.len() != length) {
            return Err(Error::InvalidShape(
                "stacked datasets must have equal lengths".into(),
            ));
        }
        Ok(Self { datasets, length })
    }
}
impl Dataset for StackDataset<'_> {
    fn len(&self) -> usize {
        self.length
    }
    fn get(&self, index: usize) -> Result<Sample> {
        if index >= self.length {
            return Err(Error::InvalidArgument(
                "stacked dataset index out of range".into(),
            ));
        }
        let samples = self
            .datasets
            .iter()
            .map(|d| d.get(index))
            .collect::<Result<Vec<_>>>()?;
        let (input, target) = StackCollate.collate(&samples)?;
        Ok(Sample { input, target })
    }
}

#[derive(Debug)]
pub struct ChainDataset<'a> {
    datasets: Vec<&'a dyn IterableDataset>,
}
impl<'a> ChainDataset<'a> {
    pub fn new(datasets: Vec<&'a dyn IterableDataset>) -> Self {
        Self { datasets }
    }
}
impl IterableDataset for ChainDataset<'_> {
    fn iter(&self) -> Box<dyn Iterator<Item = Result<Sample>> + '_> {
        Box::new(self.datasets.iter().flat_map(|d| d.iter()))
    }
}

pub fn random_split<'a, D: Dataset + ?Sized>(
    dataset: &'a D,
    lengths: &[usize],
    rng: &mut Rng,
) -> Result<Vec<Subset<'a, D>>> {
    let total = lengths.iter().try_fold(0usize, |n, &length| {
        n.checked_add(length)
            .ok_or_else(|| Error::InvalidShape("split lengths overflow".into()))
    })?;
    if total != dataset.len() {
        return Err(Error::InvalidArgument(
            "split lengths must sum to dataset length".into(),
        ));
    }
    index_budget(total)?;
    let mut indices: Vec<_> = (0..total).collect();
    let mut candidate = rng.clone();
    candidate.shuffle(&mut indices);
    let mut start = 0;
    let mut result = Vec::with_capacity(lengths.len());
    for &length in lengths {
        result.push(Subset::new(
            dataset,
            indices[start..start + length].to_vec(),
        )?);
        start += length;
    }
    *rng = candidate;
    Ok(result)
}
/// Floor each fractional length, then distribute the remainder in round-robin
/// order, matching the PyTorch random_split fractional-size convention.
pub fn random_split_fractions<'a, D: Dataset + ?Sized>(
    dataset: &'a D,
    fractions: &[f64],
    rng: &mut Rng,
) -> Result<Vec<Subset<'a, D>>> {
    index_budget(dataset.len())?;
    let sum: f64 = fractions.iter().sum();
    if fractions.is_empty()
        || fractions
            .iter()
            .any(|f| !f.is_finite() || !(0.0..=1.0).contains(f))
        || sum > 1.0
        || (sum - 1.0).abs() > 1e-9
    {
        return Err(Error::InvalidArgument(
            "split fractions must be in [0,1] and sum to one".into(),
        ));
    }
    let mut lengths: Vec<_> = fractions
        .iter()
        .map(|f| (f * dataset.len() as f64).floor() as usize)
        .collect();
    let used = lengths
        .iter()
        .try_fold(0usize, |a, &b| a.checked_add(b))
        .ok_or_else(|| Error::InvalidShape("split lengths overflow".into()))?;
    let remainder = dataset
        .len()
        .checked_sub(used)
        .ok_or_else(|| Error::InvalidShape("rounded split lengths exceed dataset".into()))?;
    for i in 0..remainder {
        lengths[i % fractions.len()] += 1;
    }
    random_split(dataset, &lengths, rng)
}
