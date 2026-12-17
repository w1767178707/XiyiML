use xiyiml::{Result, Tensor};
use xiyiml_gpu::{Dynamics, Gpu};

fn main() -> Result<()> {
    let gpu = Gpu::new()?;
    let input = Tensor::from_f32_values(vec![0.25; 32 * 64], vec![32, 64])?;
    let seed = Tensor::from_f32_values(vec![1.; 32 * 64], vec![32, 64])?;
    let mut program = gpu.bind_compute_host(&[&input, &seed], |args| {
        let r = gpu.spikes_vjp(
            &args[0],
            None,
            Dynamics::If,
            Default::default(),
            &args[1],
            None,
        )?;
        Ok(vec![r.spikes.mean_dim(0, false)?, r.grad_input, r.voltage])
    })?;
    let start = gpu.transfer_stats();
    program.replay()?;
    let rate = program.snapshot(0)?;
    let next = Tensor::from_f32_values(vec![0.5; 32 * 64], vec![32, 64])?;
    program.write_input(0, &next)?;
    program.replay()?;
    let results = program.into_outputs()?;
    let stats = gpu.transfer_stats().since(start);
    assert_eq!(stats.uploaded_bytes, 32 * 64 * 4);
    assert_eq!(stats.downloaded_bytes, 0);
    assert_eq!(rate.to_cpu()?.data(), vec![0.25; 64]);
    assert_eq!(results[0].to_cpu()?.data(), vec![0.5; 64]);
    println!(
        "rate {:?}, gradient {:?}, voltage {:?}, {stats:?}",
        results[0].shape(),
        results[1].shape(),
        results[2].shape()
    );
    Ok(())
}
