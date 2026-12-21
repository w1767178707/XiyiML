use super::*;
use xiyiml::snn::layer::{MultiStep, SeqToAnn};
use xiyiml::snn::models::DgsControl;

#[derive(Debug)]
struct SearchWeights;

impl GpuOperator for SearchWeights {
    fn forward(&self, _: &GpuTensor, params: &[GpuTensor]) -> Result<GpuTensor> {
        params[0].softmax(0)
    }

    fn backward(
        &self,
        input: &GpuTensor,
        output: &GpuTensor,
        dy: &GpuTensor,
        _: &[GpuTensor],
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        Ok((input.affine(0., 0.)?, vec![output.softmax_vjp(0, dy)?]))
    }

    fn jvp(
        &self,
        _: &GpuTensor,
        output: &GpuTensor,
        _: &[GpuTensor],
        _: &GpuTensor,
        dw: &[GpuTensor],
    ) -> Result<GpuTensor> {
        output.softmax_vjp(0, &dw[0])
    }

    fn hessian_vector_product(
        &self,
        input: &GpuTensor,
        output: &GpuTensor,
        g: &GpuTensor,
        _: &[GpuTensor],
        _: &GpuTensor,
        dw: &[GpuTensor],
    ) -> Result<(GpuTensor, Vec<GpuTensor>)> {
        let gpu = &input.gpu;
        let dy = output.softmax_vjp(0, &dw[0])?;
        let zero = gpu.allocate(g.shape())?;
        let (_, hvp) = gpu.softmax_dual_vjp([output, &dy], [g, &zero], 1.)?;
        Ok((gpu.allocate(input.shape())?, vec![hvp]))
    }
}

pub(super) fn builtin(gpu: &Gpu, leaf: &Leaf<'_>) -> Result<Option<registry::Registered>> {
    if !leaf.any.is::<DgsControl>() {
        return Ok(None);
    }
    let mut registry = GpuRegistry::default();
    registry.register::<DgsControl, _>(|_| Ok(SearchWeights))?;
    registry.lower(gpu, leaf)
}

fn folded<M: Module + 'static>(layer: &M) -> Result<Option<ForwardGraph<'_>>> {
    ForwardGraph::build(|g, x| {
        let flat = g.flatten_range(x, 0, 1)?;
        let y = g.apply(flat, layer)?;
        g.restore_frames(y, x)
    })
    .map(Some)
}

/// SeqToAnn runs a stateless layer once over B*T frames. Keep the original
/// shape as graph metadata so neither B nor T is fixed at compile time.
pub(super) fn program<'a>(leaf: &Leaf<'a>) -> Result<Option<ForwardGraph<'a>>> {
    // Ordered batch normalization is frame-independent only with fixed statistics.
    if let Some(seq) = leaf.any.downcast_ref::<MultiStep<nn::BatchNorm2d>>()
        && !seq.module.is_training()
        && seq.module.tracks_running_stats()
    {
        return folded(&seq.module);
    }
    macro_rules! frames {
        ($($t:ty),+ $(,)?) => {$(
            if let Some(seq) = leaf.any.downcast_ref::<SeqToAnn<$t>>() {
                return folded(&seq.module);
            }
        )+};
    }
    frames!(
        nn::Sequential,
        nn::Linear,
        nn::Flatten,
        nn::ConvNd,
        nn::Conv2d,
        nn::ConfiguredConv<1>,
        nn::ConfiguredConv<2>,
        nn::ConfiguredConv<3>,
        nn::ConvTranspose1d,
        nn::ConvTranspose2d,
        nn::ConvTranspose3d,
        nn::BatchNorm1d,
        nn::BatchNorm2d,
        nn::BatchNorm3d,
        nn::LayerNorm,
        nn::GroupNorm,
        nn::PoolNd,
        nn::AdaptivePoolNd,
        nn::AvgPool2d,
        nn::MaxPool2d,
        nn::AdaptiveAvgPool2d,
        nn::AdaptiveMaxPool2d,
    );
    Ok(None)
}
