use crate::{DType, Error, Result, Tensor};

/// Grouped dense CPU matrix multiplication on real floating tensors.
///
/// I64 offsets are cumulative exclusive ends, with repeated ends encoding empty
/// groups. They partition rows for 2D × 3D, columns for 3D × 2D, and the
/// contraction axis for 2D × 2D. The latter stacks one matrix per group.
/// Two 3D inputs use ordinary batched matrix multiplication without offsets.
/// Unassigned output rows or columns are zero.
pub fn grouped_mm(a: &Tensor, b: &Tensor, offsets: Option<&Tensor>) -> Result<Tensor> {
    if a.dtype() != b.dtype() || !a.dtype().is_floating() {
        return Err(Error::InvalidArgument(
            "grouped_mm requires matching floating operand dtypes".into(),
        ));
    }
    let left = a.shape();
    let right = b.shape();
    let (axis, extent, groups) = match (left.as_slice(), right.as_slice()) {
        ([_, _, _], [_, _, _]) if offsets.is_none() => return a.bmm(b),
        ([_, _, _], [_, _, _]) => {
            return Err(Error::InvalidArgument(
                "grouped_mm accepts no offsets for two batched inputs".into(),
            ));
        }
        ([m, k], [g, kb, _]) if k == kb => (Some(0), *m, Some(*g)),
        ([g, _, k], [kb, n]) if k == kb => (Some(1), *n, Some(*g)),
        ([_, k], [kb, _]) => (None, *k.min(kb), None),
        _ => return Err(Error::InvalidShape(
            "grouped_mm needs matrices or matrix batches with compatible contraction dimensions"
                .into(),
        )),
    };
    let offsets =
        offsets.ok_or_else(|| Error::InvalidArgument("grouped_mm needs offsets".into()))?;
    if offsets.ndim() != 1
        || offsets.dtype() != DType::I64
        || groups.is_some_and(|g| g != offsets.numel())
    {
        return Err(Error::InvalidArgument(
            "grouped_mm needs one I64 end per group".into(),
        ));
    }
    let ends = offsets.data_i64()?;
    let m = left[left.len() - 2];
    let n = right[right.len() - 1];
    let dtype = crate::amp::lower_precision(&[a, b]).unwrap_or(a.dtype());
    if ends.is_empty() {
        let shape = if axis.is_some() {
            vec![m, n]
        } else {
            vec![0, m, n]
        };
        // Empty slices retain both gradient edges without reading NaN padding.
        let zero = a
            .narrow(0, 0, 0)?
            .sum()?
            .add(&b.narrow(0, 0, 0)?.sum()?)?
            .to_dtype(dtype)?;
        return Tensor::full(&shape, 0.0, dtype)?.add(&zero);
    }
    let mut outputs = Vec::with_capacity(ends.len());
    let mut start = 0;
    for (group, end) in ends.into_iter().enumerate() {
        let end = usize::try_from(end)
            .ok()
            .filter(|&v| v >= start && v <= extent)
            .ok_or_else(|| {
                Error::InvalidShape("grouped_mm ends must be nondecreasing and in range".into())
            })?;
        let len = end - start;
        let (lhs, rhs) = match axis {
            Some(0) => (a.narrow(0, start, len)?, b.select(0, group as isize)?),
            Some(_) => (a.select(0, group as isize)?, b.narrow(1, start, len)?),
            None => (a.narrow(1, start, len)?, b.narrow(0, start, len)?),
        };
        outputs.push(lhs.mm(&rhs)?);
        start = end;
    }
    if let Some(axis) = axis {
        if start < extent {
            let mut tail = [m, n];
            tail[axis] = extent - start;
            outputs.push(Tensor::full(&tail, 0.0, dtype)?);
        }
        Tensor::concat(&outputs, axis)
    } else {
        Tensor::stack(&outputs, 0)
    }
}
