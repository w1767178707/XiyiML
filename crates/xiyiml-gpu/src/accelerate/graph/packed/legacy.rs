//! Exact matching for older packed Adam v1 plans that embedded runtime
//! handles in two node descriptions. Consume the complete expected graph in
//! order. Never use substrings in parameter names or device labels as anchors.
use super::*;

// A legacy Debug value can contain quoted device names or nested structures.
// Consume precisely one delimited value. Limit nesting, never recurse.
fn group(s: &str, open: u8) -> Option<(&str, &str)> {
    if s.as_bytes().first().copied() != Some(open) {
        return None;
    }
    let mut stack = Vec::new();
    let mut quote = false;
    let mut escape = false;
    for (i, b) in s.bytes().enumerate() {
        if quote {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                quote = false;
            }
            continue;
        }
        match b {
            b'"' => quote = true,
            b'(' => stack.push(b')'),
            b'[' => stack.push(b']'),
            b'{' => stack.push(b'}'),
            b')' | b']' | b'}' => {
                if stack.pop() != Some(b) {
                    return None;
                }
                if stack.is_empty() {
                    return Some((&s[1..i], &s[i + 1..]));
                }
            }
            _ => {}
        }
        if stack.len() > 128 {
            return None;
        }
    }
    None
}

fn spike<'a>(saved: &'a str, expected: &str, replay: bool) -> Option<&'a str> {
    let (prefix, rest) = expected.split_once("NativeScan { params: ")?;
    let saved = saved
        .strip_prefix(prefix)?
        .strip_prefix("NativeScan { gpu: Gpu")?;
    let (gpu, saved) = group(saved, b'(')?;
    let (_, mode) = group(gpu.strip_prefix("Context ")?, b'{')?;
    if !matches!(mode, ", Isolated" | ", Shared") {
        return None;
    }
    let (params, saved) = group(saved.strip_prefix(", params: ")?, b'[')?;
    let (canonical, suffix) = group(rest, b'[')?;
    let mut params = params.split(", ");
    let mut dynamic = false;
    let mut zero_rest = false;
    let mut factored = false;
    for (index, target) in canonical.split(", ").enumerate() {
        let field = params.next()?;
        if index == 2 {
            dynamic = matches!(target, "6" | "7" | "9");
            factored = matches!(target, "3" | "9");
            // Older zero-rest, non-decaying-input LIF and PLIF used
            // v * (1 - leak) + x instead of v - (v - rest) * leak + x.
            zero_rest = matches!((field, target), ("2", "3") | ("8", "9"));
            if zero_rest {
                continue;
            }
        }
        match index {
            5 if factored => {
                let zero = f32::from_bits(target.parse().ok()?) == 0.;
                // Replay must not replace a newer recurrence with the
                // factored one simply because both have zero rest.
                if field != target || (zero_rest && !zero) || (replay && zero && !zero_rest) {
                    return None;
                }
            }
            6 if zero_rest && !dynamic => {
                // Fixed LIF stored the coefficient, not tau. Require the
                // exact F32 bits produced by the old F64-to-F32 conversion.
                let tau = f32::from_bits(target.parse().ok()?);
                let coefficient = (1. - 1. / f64::from(tau)) as f32;
                if field.parse::<u32>().ok()? != coefficient.to_bits() {
                    return None;
                }
            }
            // These fields belonged to the old source parameter. The
            // restored packed weight supplies the actual value on device.
            6 | 20 if dynamic => {
                if !f32::from_bits(field.parse().ok()?).is_finite() {
                    return None;
                }
            }
            18 if dynamic && matches!(field, "0" | "1" | "2") => {}
            _ if field != target => return None,
            _ => {}
        }
    }
    if params.next().is_some() {
        return None;
    }
    saved.strip_prefix(suffix)
}

fn frame<'a>(
    saved: &'a str,
    expected: &str,
    slots: &std::ops::Range<usize>,
    replay: bool,
) -> Option<&'a str> {
    let (prefix, rest) = expected.split_once("params: [], running: [] }")?;
    let saved = saved
        .strip_prefix(prefix)
        .filter(|_| !replay)
        .or_else(|| {
            // The first framewise implementation predated the SyncBatchNorm
            // flag. Its absence only describes a local normalization layer.
            let (before, after) =
                prefix.split_once("BatchNorm { framewise: true, local_training: true, ")?;
            saved
                .strip_prefix(before)?
                .strip_prefix("BatchNorm { framewise: true, ")?
                .strip_prefix(after)
        })?
        .strip_prefix("params: [], running: ")?;
    let (mut running, saved) = group(saved, b'[')?;
    // Old FrameNorm kept (CPU tensor, GPU tensor) pairs inside the node.
    // Their contents are opaque. The actual running tensors are restored
    // from validated packed/running records in graph order.
    for offset in 0..slots.len() {
        if offset > 0 {
            running = running.strip_prefix(", ")?;
        }
        let (pair, tail) = group(running, b'(')?;
        if !pair.starts_with("Tensor") || !pair.contains(", GpuTensor {") {
            return None;
        }
        running = tail;
    }
    if !running.is_empty() {
        return None;
    }
    let suffix = rest.strip_prefix(&format!(", {slots:?}"))?;
    saved.strip_prefix(" }")?.strip_prefix(suffix)
}

impl Accelerated16 {
    pub(crate) fn has_frame_history(&self) -> bool {
        self.steps.iter().any(|n| {
            matches!(&n.action,
            Action::Bridge(b) if matches!(&b.layer, Some(FloatLayer::FrameNorm(m, slots))
                if m.local_training && !slots.is_empty()))
        })
    }
    pub(crate) fn legacy_schema16(&self, saved: &str, replay: bool) -> bool {
        self.match_legacy(saved, replay).is_some()
    }
    fn match_legacy(&self, saved: &str, replay: bool) -> Option<()> {
        let mut next = saved.strip_prefix(&format!("({:?}, [", self.names))?;
        for (i, node) in self.steps.iter().enumerate() {
            if i != 0 {
                next = next.strip_prefix(", ")?;
            }
            let expected = format!("{node:?}");
            next = match &node.action {
                _ if !replay && next.starts_with(&expected) => &next[expected.len()..],
                Action::Spikes(_) => spike(next, &expected, replay)?,
                Action::Bridge(b) if let Some(FloatLayer::FrameNorm(_, slots)) = &b.layer => {
                    frame(next, &expected, slots, replay)?
                }
                _ => next.strip_prefix(&expected)?,
            };
        }
        let suffix = format!(
            "], {:?}, {:?}, {:?}, {:?})",
            self.inputs, self.outputs, self.states, self.state_count
        );
        (next == suffix).then_some(())
    }
}

#[cfg(test)]
mod tests {
    use super::{frame, spike};

    #[test]
    fn v1_frame_without_sync_flag_must_be_local() {
        let old = "FrameNorm(BatchNorm { framewise: true, eps: 1e-5, params: [], running: [(Tensor {}, GpuTensor {})] })";
        let local = "FrameNorm(BatchNorm { framewise: true, local_training: true, eps: 1e-5, params: [], running: [] }, 0..1)";
        assert_eq!(frame(old, local, &(0..1), false), Some(""));
        assert_eq!(frame(old, local, &(0..1), true), Some(""));
        let recent = old.replace(
            "framewise: true, ",
            "framewise: true, local_training: true, ",
        );
        assert!(frame(&recent, local, &(0..1), true).is_none());
        assert!(
            frame(
                old,
                &local.replace("local_training: true", "local_training: false"),
                &(0..1),
                false
            )
            .is_none()
        );
        assert!(frame(old, &local.replace("1e-5", "1e-4"), &(0..1), false).is_none());
    }

    fn compatible(old: u32, new: u32, rest: f32, coefficient: f32, tau: f32) -> bool {
        let prefix = "NativeScan { gpu: Gpu(Context {}, Shared), params: ";
        let saved = format!(
            "{prefix}[0, 0, {old}, 1, 0, {}, {}] }}",
            rest.to_bits(),
            coefficient.to_bits()
        );
        let expected = format!(
            "NativeScan {{ params: [0, 0, {new}, 1, 0, {}, {}] }}",
            rest.to_bits(),
            tau.to_bits()
        );
        if old == new && rest == 0. && matches!(new, 3 | 9) {
            assert!(spike(&saved, &expected, true).is_none());
        }
        spike(&saved, &expected, false) == Some("")
    }

    #[test]
    fn v1_zero_rest_spikes_check_dynamics_and_exact_fixed_decay() {
        assert!(compatible(2, 3, 0., 0.5, 2.));
        assert!(compatible(3, 3, 0., 2., 2.));
        assert!(compatible(9, 9, 0., 0.5, 0.));
        assert!(compatible(2, 3, -0., (2f64 / 3.) as f32, 3.));
        assert!(!compatible(2, 3, 0., 0.5, 3.));
        assert!(!compatible(2, 3, 1., 0.5, 2.));
        assert!(!compatible(2, 1, 0., 0.5, 2.));
        assert!(compatible(8, 9, 0., 0.5, 0.));
        assert!(!compatible(8, 9, 0., f32::NAN, 0.));
        assert!(!compatible(8, 9, 0.25, 0.5, 0.));
        assert!(!compatible(8, 7, 0., 0.5, 0.));
        assert!(!compatible(8, 3, 0., 0.5, 2.));
    }
}
