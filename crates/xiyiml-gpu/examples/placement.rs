use xiyiml::{
    DType, Result, Tensor,
    nn::{Linear, Module},
    random::Rng,
};
use xiyiml_gpu::{Accelerate, Device, Gpu};

fn main() -> Result<()> {
    let gpu = std::env::args()
        .any(|s| s == "--gpu")
        .then(Gpu::new)
        .transpose()?;
    let device = gpu.as_ref().map_or(Device::Cpu, Device::Gpu);
    let layer = Linear::new(2, 2, true, &mut Rng::new(17))?;
    layer.to_dtype(DType::F32)?;
    let mut model = layer.on(device)?;
    let x = Tensor::from_f32_values(vec![1., 0., 0., 1.], vec![2, 2])?;
    let batch = model.prepare_classes(&x, &[0, 1])?;
    let losses = model.train_prepared(&batch, 0.3, 20)?;
    assert!(losses[19] < losses[0]);
    let mut stream = model.bind_inference(&x)?;
    println!("classes = {:?}", stream.predict_classes()?);
    model.sync_to_cpu()
}
