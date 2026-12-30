//! Run an exchanged graph with numbered SafeTensors inputs on Vulkan.
use xiyiml::nn::SequenceArchive;
use xiyiml::{Error, Result, Tensor, nn::GraphArchive, safetensors};
use xiyiml_gpu::{Gpu, GpuTensor};

fn numbered(path: &std::ffi::OsStr) -> Result<Vec<Tensor>> {
    let mut tensors = safetensors::load(path)?.tensors;
    (0..tensors.len())
        .map(|i| {
            tensors
                .remove(&i.to_string())
                .ok_or_else(|| Error::InvalidArgument("expected numbered inputs".into()))
        })
        .collect()
}

fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let strict = args.first().is_some_and(|s| s == "device-sequence");
    let sequence = strict || args.first().is_some_and(|s| s == "sequence");
    let warmup = args.first().is_some_and(|s| s == "--warmup");
    let (pairs, tail) = args[usize::from(sequence || warmup)..].as_chunks::<2>();
    if pairs.is_empty() || !tail.is_empty() {
        return Err(Error::InvalidArgument(
            "expected [sequence | device-sequence | --warmup] MODEL INPUTS [MODEL INPUTS ...]"
                .into(),
        ));
    }
    let gpu = Gpu::new()?;
    // Keep one device and one compiled model across consecutive batch sizes.
    for jobs in pairs.chunk_by(|a, b| a[0] == b[0]) {
        if sequence {
            let program = SequenceArchive::load(&jobs[0][0])?.with_max_steps(65536);
            let device = gpu.bind_sequence(&program)?.require_device_steps(
                strict || std::env::var_os("XIYI_REQUIRE_DEVICE_STEPS").is_some(),
            );
            for [_, data] in jobs {
                let tensors = numbered(data)?;
                let before = gpu.transfer_stats();
                let y = device.forward_multi(&tensors.iter().collect::<Vec<_>>())?;
                if std::env::var_os("XIYI_SEQUENCE_STATS").is_some() {
                    let stats = device.stats();
                    let traffic = gpu.transfer_stats().since(before);
                    eprintln!(
                        "sequence {} {} {} {} {}",
                        stats.device_steps,
                        stats.host_steps,
                        stats.status_reads,
                        traffic.downloaded_bytes,
                        traffic.submissions
                    );
                }
                print_outputs(&y)?;
            }
            continue;
        }
        let archive = GraphArchive::load(&jobs[0][0])?;
        let device = gpu.accelerate(&archive)?;
        for [_, data] in jobs {
            let inputs = numbered(data)?
                .iter()
                .map(|x| gpu.upload(x))
                .collect::<Result<Vec<_>>>()?;
            let refs = inputs.iter().collect::<Vec<_>>();
            // Resize may initialize cached, shape-specific filter tables.
            // Keep the normal check strict, including the second execution.
            if warmup {
                let before = gpu.transfer_stats();
                drop(device.forward_multi(&refs)?);
                let setup = gpu.transfer_stats().since(before);
                if setup.waits != 0 || setup.downloaded_bytes != 0 {
                    return Err(Error::InvalidArgument("host read during warmup".into()));
                }
            }
            let before = gpu.transfer_stats();
            let outputs = device.forward_multi(&refs)?;
            let traffic = gpu.transfer_stats().since(before);
            if !device.cpu_layers().is_empty()
                || traffic.uploaded_bytes != 0
                || traffic.downloaded_bytes != 0
                || traffic.waits != 0
            {
                return Err(Error::InvalidArgument(
                    "model requires host execution or transfer".into(),
                ));
            }
            print_outputs(&outputs)?;
        }
    }
    Ok(())
}

fn print_outputs(outputs: &[GpuTensor]) -> Result<()> {
    let out = outputs
        .iter()
        .map(|t| t.to_cpu())
        .collect::<Result<Vec<_>>>()?;
    println!(
        "[{:?},{:?}]",
        out.iter().map(Tensor::shape).collect::<Vec<_>>(),
        out.iter().map(Tensor::data).collect::<Vec<_>>()
    );
    Ok(())
}
