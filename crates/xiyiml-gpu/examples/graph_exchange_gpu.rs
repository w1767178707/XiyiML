//! Run an exchanged graph with numbered SafeTensors inputs on Vulkan.
use xiyiml::{Error, Result, Tensor, nn::GraphArchive, safetensors};
use xiyiml_gpu::Gpu;

fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let (pairs, tail) = args.as_chunks::<2>();
    if pairs.is_empty() || !tail.is_empty() {
        return Err(Error::InvalidArgument(
            "expected MODEL INPUTS [MODEL INPUTS ...]".into(),
        ));
    }
    let gpu = Gpu::new()?;
    // Keep one device and one compiled model across consecutive batch sizes.
    for jobs in pairs.chunk_by(|a, b| a[0] == b[0]) {
        let archive = GraphArchive::load(&jobs[0][0])?;
        let device = gpu.accelerate(&archive)?;
        for [_, data] in jobs {
            let tensors = safetensors::load(data)?.tensors;
            let inputs = (0..tensors.len())
                .map(|i| {
                    let x = tensors.get(&i.to_string()).ok_or_else(|| {
                        Error::InvalidArgument(
                            "name each input tensor by its position, starting at 0".into(),
                        )
                    })?;
                    gpu.upload(x)
                })
                .collect::<Result<Vec<_>>>()?;
            let refs = inputs.iter().collect::<Vec<_>>();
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
            let out = outputs
                .iter()
                .map(|t| t.to_cpu())
                .collect::<Result<Vec<_>>>()?;
            println!(
                "[{:?},{:?}]",
                out.iter().map(Tensor::shape).collect::<Vec<_>>(),
                out.iter().map(Tensor::data).collect::<Vec<_>>()
            );
        }
    }
    Ok(())
}
