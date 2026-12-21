use super::autograd::download_vjp;
use super::*;
use xiyiml::autograd::{
    module_hessian_vector_product, module_jvp, module_mse_hessian_vector_product,
};

fn with_gpu_direction<T>(
    m: &Accelerated<'_>,
    inputs: &[&Tensor],
    d: &ModelDirection<'_>,
    run: impl FnOnce(&[&GpuTensor], &GraphDirection<'_>) -> Result<T>,
) -> Result<T> {
    let gpu = m.gpu();
    let upload = |v: &[Option<&Tensor>]| {
        v.iter()
            .map(|x| x.map(|t| gpu.upload(t)).transpose())
            .collect::<Result<Vec<_>>>()
    };
    let x = inputs
        .iter()
        .map(|t| gpu.upload(t))
        .collect::<Result<Vec<_>>>()?;
    let dx = upload(d.inputs)?;
    let dp = upload(d.parameters)?;
    run(
        &x.iter().collect::<Vec<_>>(),
        &GraphDirection {
            inputs: &dx.iter().map(Option::as_ref).collect::<Vec<_>>(),
            parameters: &dp.iter().map(Option::as_ref).collect::<Vec<_>>(),
        },
    )
}

impl ModelRunner<'_> {
    /// Parameter order for joint derivative directions, including frozen slots.
    pub fn parameter_ids(&self) -> Vec<usize> {
        match &self.0 {
            Backend::Double(m) => m.parameter_ids(),
            Backend::Gpu(m) => m.parameter_ids(),
            Backend::Cpu(m, _) => {
                let mut seen = std::collections::HashSet::new();
                m.parameters()
                    .iter()
                    .map(Tensor::id)
                    .filter(|&i| seen.insert(i))
                    .collect()
            }
        }
    }

    /// Compute one directional derivative per output with a single forward sample.
    pub fn jvp(&self, inputs: &[&Tensor], d: &ModelDirection<'_>) -> Result<Vec<Tensor>> {
        match &self.0 {
            Backend::Double(m) => m.jvp(inputs, d),
            Backend::Cpu(m, _) => module_jvp(*m, inputs, d),
            Backend::Gpu(m) => with_gpu_direction(m, inputs, d, |xs, d| {
                let result = m.jvp(xs, d)?;
                m.gpu().download(&result.iter().collect::<Vec<_>>())
            }),
        }
    }

    /// HVP of a fixed linear combination of the output ports. The returned
    /// outputs are primal values. Input and parameter slots contain H v.
    pub fn hessian_vector_product(
        &self,
        inputs: &[&Tensor],
        d: &ModelDirection<'_>,
        seeds: &[&Tensor],
    ) -> Result<ModelGradients> {
        match &self.0 {
            Backend::Double(m) => m.hvp(inputs, d, seeds, false),
            Backend::Cpu(m, _) => module_hessian_vector_product(*m, inputs, d, seeds),
            Backend::Gpu(m) => with_gpu_direction(m, inputs, d, |xs, d| {
                let seeds = seeds
                    .iter()
                    .map(|s| m.gpu().upload(s))
                    .collect::<Result<Vec<_>>>()?;
                download_vjp(
                    m,
                    m.hessian_vector_product(xs, d, &seeds.iter().collect::<Vec<_>>())?,
                )
            }),
        }
    }

    /// Hessian-vector product of the mean squared error on a single output.
    pub fn mse_hessian_vector_product(
        &self,
        inputs: &[&Tensor],
        d: &ModelDirection<'_>,
        target: &Tensor,
    ) -> Result<ModelGradients> {
        match &self.0 {
            Backend::Double(m) => m.hvp(inputs, d, &[target], true),
            Backend::Cpu(m, _) => module_mse_hessian_vector_product(*m, inputs, d, target),
            Backend::Gpu(m) => with_gpu_direction(m, inputs, d, |xs, d| {
                download_vjp(
                    m,
                    m.mse_hessian_vector_product(xs, d, &m.gpu().upload(target)?)?,
                )
            }),
        }
    }
}
