//! Device scheduling of exchanged loops, checked separately from ONNX tools.
use std::{collections::BTreeMap, fs};
use xiyiml::{
    Result, Tensor,
    nn::SequenceArchive,
    safetensors::{self, SafeTensors},
};
use xiyiml_gpu::Gpu;

fn archive(name: &str, text: &str) -> Result<SequenceArchive> {
    let file = std::env::temp_dir().join(format!("xiyi-{name}-{}.safetensors", std::process::id()));
    safetensors::save(
        &file,
        &SafeTensors {
            metadata: BTreeMap::from([("xiyiml.graph".to_string(), text.to_string())]),
            ..Default::default()
        },
    )?;
    let model = SequenceArchive::load(&file);
    fs::remove_file(file)?;
    model
}

#[test]
#[ignore = "requires Vulkan"]
fn data_dependent_loop_checks_budgets_and_preserves_partial_history() -> Result<()> {
    let gpu = Gpu::new()?;
    let x = Tensor::from_f32_values(vec![0.], vec![1])?;
    let text = "xiyi-seq-v1 f32 1 while 1 positive
input 1
history 0 0 1
---
xiyi-v1 1
outputs 0
---
xiyi-v1 1
affine 0 1 1
sum 1 0 0
affine 2 -1 35
outputs 1 1 3
---
xiyi-v1 2
outputs 0 1";
    let model = archive("device-loop", text)?.with_step_budget(35);
    let engine = gpu.bind_sequence(&model)?.require_device_steps(true);
    let before = gpu.transfer_stats();
    let out = engine.forward_multi(&[&x])?;
    let traffic = gpu.transfer_stats().since(before);
    assert_eq!(traffic.downloaded_bytes, 16);
    assert_eq!(engine.stats().device_steps, 35);
    assert_eq!(engine.stats().status_reads, 2);
    assert_eq!(out[0].to_cpu()?.item()?, 35.);
    assert_eq!(out[1].shape(), [35, 1]);
    assert_eq!(
        out[1].to_cpu()?.data(),
        (1..=35).map(f64::from).collect::<Vec<_>>()
    );
    let model = archive("device-loop", text)?.with_max_steps(34);
    assert!(gpu.bind_sequence(&model)?.forward_multi(&[&x]).is_err());
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn scan_indexes_frames_on_device_and_loop_swaps_before_publishing() -> Result<()> {
    let gpu = Gpu::new()?;
    let scan = archive(
        "device-scan",
        "xiyi-seq-v1 f32 1 scan 1 always
input 1
input 1 $0
stream 1 1
history 1 1 1
---
xiyi-v1 2
outputs 0 1
---
xiyi-v1 2
add 0 1
outputs 2 2
---
xiyi-v1 2
outputs 0 1",
    )?;
    let x = Tensor::from_f32_values(vec![0.], vec![1])?;
    let engine = gpu.bind_sequence(&scan)?.require_device_steps(true);
    for n in [1, 3, 300] {
        let seq = Tensor::from_f32_values((1..=n).map(|v| v as f32).collect(), vec![1, n])?;
        let before = gpu.transfer_stats();
        let out = engine.forward_multi(&[&x, &seq])?;
        let traffic = gpu.transfer_stats().since(before);
        assert_eq!(traffic.downloaded_bytes, 0);
        assert!(traffic.submissions as usize <= 2 + n.div_ceil(256));
        assert_eq!(engine.stats().device_steps, n);
        let cpu = scan.forward_multi(&[&x, &seq])?;
        for (a, b) in out.iter().zip(cpu) {
            assert_eq!(a.shape(), b.shape());
            assert_eq!(a.to_cpu()?.data(), b.data());
        }
    }
    let swap = archive(
        "device-swap",
        "xiyi-seq-v1 f32 2 19 1 LessOrEqual=1
input 1
input 1
---
xiyi-v1 2
outputs 0 1
---
xiyi-v1 2
outputs 1 0
---
xiyi-v1 2
outputs 0 1",
    )?;
    let y = Tensor::from_f32_values(vec![8.], vec![1])?;
    let engine = gpu.bind_sequence(&swap)?.require_device_steps(true);
    let out = engine.forward_multi(&[&x, &y])?;
    assert_eq!(engine.stats().device_steps, 3);
    assert_eq!(out[0].to_cpu()?.data(), [8.]);
    assert_eq!(out[1].to_cpu()?.data(), [0.]);
    Ok(())
}

#[test]
#[ignore = "requires Vulkan"]
fn nested_loop_replay_accounts_for_indexed_steps_and_strict_fallback() -> Result<()> {
    let gpu = Gpu::new()?;
    let text = "xiyi-seq-v2 f32 1 @1 1 always
input 1
count
count
---
xiyi-v1 1
outputs 0
---
xiyi-seq-v2 f32 1 @2 1 always
---
xiyi-v1 1
outputs 0
---
xiyi-v1 1
affine 0 1 1
outputs 1
---
xiyi-v1 1
outputs 0
---
xiyi-v1 1
outputs 0";
    let x = Tensor::from_f32_values(vec![0.], vec![1])?;
    let outer = Tensor::from_i64(vec![2], vec![])?;
    let inner = Tensor::from_i64(vec![3], vec![])?;
    let args = [&x, &outer, &inner];
    let indexed = text.replace("@2", "index").replace("count\ncount", "count");
    let four = Tensor::from_i64(vec![4], vec![])?;
    for (program, inputs, budget) in [
        (text, args.as_slice(), 8),
        (indexed.as_str(), [&x, &four].as_slice(), 10),
    ] {
        let net = archive("nested", program)?.with_step_budget(budget);
        let device = gpu.bind_sequence(&net)?.require_device_steps(true);
        for _ in 0..2 {
            let before = gpu.transfer_stats();
            let out = device.forward_multi(inputs)?;
            let traffic = gpu.transfer_stats().since(before);
            assert_eq!(traffic.downloaded_bytes, 0);
            assert!(traffic.submissions <= 3);
            assert_eq!(device.stats().device_steps, budget);
            assert_eq!(device.stats().host_steps, 0);
            assert_eq!(out[0].to_cpu()?.item()?, 6.);
        }
        let limit = archive("nested", program)?.with_step_budget(budget - 1);
        assert!(gpu.bind_sequence(&limit)?.forward_multi(inputs).is_err());
    }

    // 2 parent + 4 child + 12 grandchild iterations.
    let grandchild = text.replace(
        "xiyi-seq-v2 f32 1 @2 1 always",
        "xiyi-seq-v2 f32 1 2 1 always\n---\nxiyi-v1 1\noutputs 0\n---\nxiyi-seq-v2 f32 1 @2 1 always",
    ) + "\n---\nxiyi-v1 1\noutputs 0";
    let model = archive("nested", &grandchild)?.with_step_budget(18);
    let engine = gpu.bind_sequence(&model)?.require_device_steps(true);
    let out = engine.forward_multi(&args)?;
    assert_eq!(engine.stats().device_steps, 18);
    assert_eq!(out[0].to_cpu()?.item()?, 12.);

    // A late predicate exit inside a partly executed batch consumes
    // only the 35 parent and 105 child iterations that actually ran.
    let guarded = text.replace("@1 1 always", "@1 1 positive");
    let guarded = guarded.replace(
        "outputs 0\n---\nxiyi-v1 1\noutputs 0",
        "sum 0 0 0\naffine 1 -1 105\noutputs 0 2\n---\nxiyi-v1 1\noutputs 0",
    );
    let eighty = Tensor::from_i64(vec![80], vec![])?;
    let inputs = [&x, &eighty, &inner];
    let model = archive("nested", &guarded)?.with_step_budget(140);
    let engine = gpu.bind_sequence(&model)?.require_device_steps(true);
    let out = engine.forward_multi(&inputs)?;
    assert_eq!(engine.stats().device_steps, 140);
    assert_eq!(engine.stats().host_steps, 0);
    assert_eq!(engine.stats().status_reads, 3);
    assert_eq!(out[0].to_cpu()?.item()?, 105.);
    let limited = archive("nested", &guarded)?.with_step_budget(139);
    assert!(gpu.bind_sequence(&limited)?.forward_multi(&inputs).is_err());

    // The first child executes zero steps. Its global index must not
    // restart when the parent crosses a batch boundary. 15+105 total.
    let indexed_guard = guarded
        .replace("@2", "index")
        .replace("count\ncount", "count");
    for (budget, ok) in [(120, true), (119, false)] {
        let net = archive("nested", &indexed_guard)?.with_step_budget(budget);
        let engine = gpu.bind_sequence(&net)?.require_device_steps(true);
        let out = engine.forward_multi(&[&x, &eighty]);
        if ok {
            assert_eq!(out?[0].to_cpu()?.item()?, 105.);
            assert_eq!(engine.stats().device_steps, budget);
            assert_eq!(engine.stats().host_steps, 0);
            assert_eq!(engine.stats().status_reads, 2);
        } else {
            assert!(out.is_err());
        }
    }

    let dynamic = text.replace("@2 1 always", "@2 1 positive").replace(
        "affine 0 1 1\noutputs 1",
        "affine 0 1 1\nsum 1 0 0\noutputs 1 2",
    );
    let disabled = dynamic
        .replace("@2 1 positive", "while 0 positive")
        .replace("count\ncount", "count");
    let net = archive("nested", &disabled)?;
    let disabled_inputs = [&x, &outer];
    assert!(net.forward_multi(&disabled_inputs).is_err());
    assert!(
        gpu.bind_sequence(&net)?
            .require_device_steps(true)
            .forward_multi(&disabled_inputs)
            .is_err()
    );
    let bounded = net.with_step_budget(2);
    let device = gpu.bind_sequence(&bounded)?.require_device_steps(true);
    assert_eq!(
        device.forward_multi(&disabled_inputs)?[0]
            .to_cpu()?
            .item()?,
        0.
    );
    assert_eq!(device.stats().device_steps, 2);
    assert_eq!(device.stats().status_reads, 0);

    let net = archive("nested", &dynamic)?.with_step_budget(8);
    let device = gpu.bind_sequence(&net)?.require_device_steps(true);
    let before = gpu.transfer_stats();
    let out = device.forward_multi(&args)?;
    assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 8);
    assert_eq!(out[0].to_cpu()?.item()?, 6.);
    assert_eq!(device.stats().host_steps, 0);
    assert_eq!(device.stats().device_steps, 8);
    let limited = archive("nested", &dynamic)?.with_step_budget(7);
    assert!(gpu.bind_sequence(&limited)?.forward_multi(&args).is_err());

    // The first child needs three iterations and the second only one.
    // A later normal exit must not clear the earlier limit violation.
    let early = dynamic.replace(
        "sum 1 0 0\noutputs 1 2",
        "sum 1 0 0\naffine 2 -1 3\noutputs 1 3",
    );
    let net = archive("nested", &early)?
        .with_max_steps(3)
        .with_step_budget(6);
    let device = gpu.bind_sequence(&net)?.require_device_steps(true);
    assert_eq!(device.forward_multi(&args)?[0].to_cpu()?.item()?, 4.);
    assert_eq!(device.stats().device_steps, 6);
    let limited = archive("nested", &early)?.with_max_steps(2);
    assert!(gpu.bind_sequence(&limited)?.forward_multi(&args).is_err());

    // The outer index caps the first invocations at zero, one and two.
    // At index three the child's own predicate stops it after one step.
    let indexed_exit = early
        .replace("@2", "index")
        .replace("count\ncount", "count");
    let args_index = [&x, &four];
    let net = archive("nested", &indexed_exit)?.with_step_budget(8);
    let device = gpu.bind_sequence(&net)?.require_device_steps(true);
    assert_eq!(net.forward_multi(&args_index)?[0].item()?, 4.);
    assert_eq!(device.forward_multi(&args_index)?[0].to_cpu()?.item()?, 4.);
    assert_eq!(device.stats().device_steps, 8);
    assert_eq!(device.stats().status_reads, 1);
    let limited = archive("nested", &indexed_exit)?.with_step_budget(7);
    assert!(limited.forward_multi(&args_index).is_err());
    assert!(
        gpu.bind_sequence(&limited)?
            .require_device_steps(true)
            .forward_multi(&args_index)
            .is_err()
    );

    // An initial gate is recomputed at each parent step. Once disabled,
    // the child consumes no budget and its input must pass through intact.
    let optional = text.replace(
        "@2 1 always\n---\nxiyi-v1 1\noutputs 0",
        "@2 predicate always\n---\nxiyi-v1 1\nsum 0 0 0\naffine 1 -1 2\noutputs 0 2",
    );
    let off = Tensor::from_f32_values(vec![10.], vec![1])?;
    for (start, expected, budget) in [(&x, 3., 7), (&off, 10., 4)] {
        let inputs = [start, &four, &inner];
        let net = archive("nested", &optional)?.with_step_budget(budget);
        let device = gpu.bind_sequence(&net)?.require_device_steps(true);
        assert_eq!(net.forward_multi(&inputs)?[0].item()?, expected);
        assert_eq!(
            device.forward_multi(&inputs)?[0].to_cpu()?.item()?,
            expected
        );
        assert_eq!(device.stats().device_steps, budget);
        assert_eq!(device.stats().host_steps, 0);
        assert_eq!(device.stats().status_reads, 1);
        let limited = archive("nested", &optional)?.with_step_budget(budget - 1);
        assert!(gpu.bind_sequence(&limited)?.forward_multi(&inputs).is_err());
    }

    // Both levels test tensor values. A skipped parent must never
    // reuse nonzero indirect grids from a previous inner iteration.
    let both = guarded.replace("@2 1 always", "@2 1 positive").replace(
        "affine 0 1 1\noutputs 1",
        "affine 0 1 1\nsum 1 0 0\noutputs 1 2",
    );
    let net = archive("nested", &both)?;
    let device = gpu.bind_sequence(&net)?.require_device_steps(true);
    let out = device.forward_multi(&args)?;
    assert_eq!(out[0].to_cpu()?.item()?, 6.);
    assert_eq!(device.stats().host_steps, 0);
    assert_eq!(device.stats().device_steps, 8);
    let stop = both.replace("affine 1 -1 105", "affine 1 -1 4");
    let net = archive("nested", &stop)?.with_step_budget(8);
    let device = gpu.bind_sequence(&net)?.require_device_steps(true);
    let before = gpu.transfer_stats();
    let out = device.forward_multi(&inputs)?;
    assert_eq!(gpu.transfer_stats().since(before).downloaded_bytes, 24);
    assert_eq!(out[0].to_cpu()?.item()?, 6.);
    assert_eq!(device.stats().host_steps, 0);
    assert_eq!(device.stats().device_steps, 8);
    let net = archive("nested", &stop)?.with_step_budget(7);
    assert!(gpu.bind_sequence(&net)?.forward_multi(&inputs).is_err());
    Ok(())
}
