use super::*;

/// Log-space CTC on `[T,N,C]` or `[T,C]` log probabilities. Targets omit blank
/// tokens. As in PyTorch, the gradient includes the softmax normalization term.
/// A zero-length input is represented by a length of zero in a padded batch.
pub fn ctc_loss(
    log_probs: &GpuTensor,
    targets: &[Vec<usize>],
    input_lengths: &[usize],
    options: &CtcOptions,
) -> Result<Objective> {
    let gpu = &log_probs.gpu;
    check(gpu, &[log_probs])?;
    let (time, n, c) = match *log_probs.shape() {
        [t, n, c] => (t, n, c),
        [t, c] => (t, 1, c),
        _ => {
            return Err(invalid(
                "CTC requires [time,batch,classes] or [time,classes]",
            ));
        }
    };
    if options.blank >= c
        || targets.len() != n
        || input_lengths.len() != n
        || input_lengths.iter().any(|&l| l > time)
        || targets
            .iter()
            .flatten()
            .any(|&i| i >= c || i == options.blank)
    {
        return Err(invalid("invalid CTC blank, lengths or labels"));
    }
    // Each state has its emitted label and a link to the next state with the
    // same label. Only the head writes the posterior for that label. This
    // avoids floating point atomics and a dense states x classes scan.
    let max_len = targets.iter().map(Vec::len).max().unwrap();
    let states = 2 * max_len + 1;
    let stride = 2 + 3 * states;
    gpu.bytes(&[n, stride])?;
    let mut plan = vec![0; n * stride];
    for (b, labels) in targets.iter().enumerate() {
        let row = &mut plan[b * stride..(b + 1) * stride];
        row[0] = input_lengths[b] as u32;
        row[1] = labels.len() as u32;
        let mut last = std::collections::HashMap::new();
        for s in 0..2 * labels.len() + 1 {
            let symbol = if s % 2 == 0 {
                options.blank
            } else {
                labels[s / 2]
            };
            row[2 + s] = symbol as u32;
            row[2 + states + s] = u32::MAX;
            if let Some(prev) = last.insert(symbol, s) {
                row[2 + states + prev] = s as u32;
            } else {
                row[2 + 2 * states + s] = 1;
            }
        }
    }
    let schedule = gpu.init(&plan, Usage::STORAGE);
    gpu.segment(|| {
        let out = GpuTensor::allocate(gpu, &[n])?;
        let dx = GpuTensor::allocate(gpu, &log_probs.shape)?;
        // Keep all forward rows but just two rolling backward rows.
        let workspace = GpuTensor::allocate(gpu, &[n, time + 2, states])?;
        let kernel =
            gpu.cached_program(&programs(gpu).ctc, ["loss"], &[], loss_source!("ctc.wgsl"))?;
        let batch = n as u32;
        gpu.record(|enc| {
            gpu.dispatch(
                enc,
                &kernel[0],
                &packed(
                    [
                        time as u32,
                        batch,
                        c as u32,
                        states as u32,
                        options.zero_infinity as u32,
                        (options.reduction == Reduction::Mean) as u32,
                    ],
                    scale(&out, options.reduction),
                    0.,
                ),
                &[
                    log_probs.buffer(),
                    &schedule,
                    out.buffer(),
                    dx.buffer(),
                    workspace.buffer(),
                ],
                [batch.min(65535), batch.div_ceil(65535)],
            )
        })?;
        let value = if log_probs.shape.len() == 2 {
            out.reshape(&[])?
        } else {
            out
        };
        Ok((reduce(value, options.reduction)?, vec![dx]))
    })
}
