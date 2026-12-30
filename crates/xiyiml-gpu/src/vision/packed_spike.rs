//! Binary inputs are read in place. dX is dense so a silent site can still
//! receive a gradient through a surrogate. dW reads the same bits as forward.
use super::*;
use xiyiml::snn::spike_ops::SpikeConv;

fn programs(gpu: &Gpu) -> Result<&[ComputePipeline; 5]> {
    gpu.cached_program(
        &gpu.0.packed_conv,
        [
            "conv",
            "conv_dw",
            "conv_volume",
            "conv_volume_dw",
            "conv3x3_cols",
        ],
        &[],
        concat!(
            include_str!("packed_spike.wgsl"),
            "\n",
            include_str!("../conv_direct.wgsl")
        ),
    )
}
pub(super) fn weight_kernel(gpu: &Gpu, rank: usize) -> Result<&ComputePipeline> {
    Ok(&programs(gpu)?[if rank == 3 { 3 } else { 1 }])
}

/// GPU snapshot of a 1D, 2D or 3D spike convolution, including grouped and
/// dilated kernels. Padding must be symmetric zero padding.
#[derive(Debug)]
pub struct GpuSpikeConv {
    conv: GpuConv2d,
    weight: bool,
    bias: bool,
}

impl Gpu {
    pub fn spike_conv<const D: usize>(&self, source: &SpikeConv<D>) -> Result<GpuSpikeConv> {
        let layer = &source.0;
        let (config, pad) = accelerate::configured_conv::configured_spec(layer)?;
        if pad.is_some() {
            return Err(invalid(
                "packed convolution requires symmetric zero padding",
            ));
        }
        let conv = GpuConv2d::from_tensors(
            &config,
            self.upload(&layer.weight)?,
            layer.bias.as_ref().map(|b| self.upload(b)).transpose()?,
        )?;
        Ok(GpuSpikeConv {
            conv,
            weight: layer.weight.requires_grad(),
            bias: layer.bias.as_ref().is_some_and(Tensor::requires_grad),
        })
    }
}

impl GpuSpikeConv {
    fn layout(&self, x: &GpuPackedSpikes) -> Result<Layout> {
        let gpu = &self.conv.weight.gpu;
        if !Arc::ptr_eq(&gpu.0, &x.gpu.0) {
            return Err(invalid("packed spikes are on a different device"));
        }
        gpu.bytes(x.shape())?;
        self.conv.layout_shape(x.shape())
    }

    pub fn forward(&self, x: &GpuPackedSpikes) -> Result<GpuTensor> {
        let gpu = &self.conv.weight.gpu;
        let mut layout = self.layout(x)?;
        // Direct kernels already know the per-group channel counts. Only
        // the packed variant uses the group-count slot for the frame stride.
        layout.params[17] = x.frame;
        let p = &layout.params;
        gpu.0.projections.run_bindings(
            gpu,
            crate::events::projection_inputs(
                (&x.buffer, x.shape()),
                &self.conv.weight,
                self.conv.bias.as_ref(),
                None,
            ),
            p,
            || {
                let y = gpu.allocate(&layout.output)?;
                let columns = self.conv.rank == 2
                    && p[7..15] == [3, 3, 1, 1, 0, 0, 1, 1]
                    && (x.frame.is_multiple_of(32) || x.frame.is_multiple_of(p[1] * p[2] * p[3]));
                let kernel = if columns {
                    4
                } else if self.conv.rank == 3 {
                    2
                } else {
                    0
                };
                let lanes = if columns {
                    elements(&y) / p[6] * p[6].div_ceil(4)
                } else {
                    elements(&y)
                };
                gpu.record(|enc| {
                    gpu.dispatch(
                        enc,
                        &programs(gpu)?[kernel],
                        &layout.params,
                        &[
                            &y.buffer,
                            &x.buffer,
                            &self.conv.weight.buffer,
                            self.conv.bias.as_ref().map_or(&gpu.0.dummy, |v| &v.buffer),
                        ],
                        grid(lanes.div_ceil(128)),
                    )?;
                    Ok(y)
                })
            },
        )
    }

    fn event_layout(&self, x: &GpuSpikeEvents) -> Result<Layout> {
        if !Arc::ptr_eq(&x.gpu.0, &self.conv.weight.gpu.0) {
            return Err(invalid("spike events are on a different device"));
        }
        let mut layout = self.conv.layout_shape(x.shape())?;
        if self.conv.rank != 3 {
            for (dst, src) in [(20, 2), (21, 5), (22, 7)] {
                layout.params[dst] = layout.params[src];
            }
        }
        Ok(layout)
    }

    fn prefer_words(x: &GpuSpikeEvents, layout: &Layout) -> bool {
        let p = &layout.params;
        x.prefer_words(p[7] as usize * p[8] as usize * p[16] as usize)
    }

    /// Use the event list directly for sparse inputs. At high firing rates
    /// a compact device bit mask avoids contention between overlapping taps.
    pub fn forward_events(&self, x: &GpuSpikeEvents) -> Result<GpuTensor> {
        let layout = self.event_layout(x)?;
        let gpu = &self.conv.weight.gpu;
        gpu.0.projections.run_bindings(
            gpu,
            crate::events::projection_inputs(
                (&x.list, x.shape()),
                &self.conv.weight,
                self.conv.bias.as_ref(),
                None,
            ),
            &layout.params,
            || {
                if Self::prefer_words(x, &layout) {
                    return self.forward(&x.pack()?);
                }
                let y = gpu.allocate(&layout.output)?;
                x.scatter(&layout.params, &self.conv.weight, &y)?;
                if let Some(b) = &self.conv.bias {
                    let mut shape = vec![1; self.conv.rank + 1];
                    shape[0] = b.numel();
                    y.add(&b.reshape(&shape)?)
                } else {
                    Ok(y)
                }
            },
        )
    }

    fn event_derivatives(
        &self,
        x: &GpuSpikeEvents,
        dy: &GpuTensor,
        needs: [bool; 3],
    ) -> Result<(Option<GpuTensor>, Option<GpuTensor>, Option<GpuTensor>)> {
        if dy.tokens.is_some() {
            return Err(invalid("expected floating output gradient"));
        }
        let layout = self.event_layout(x)?;
        if needs[1] && Self::prefer_words(x, &layout) {
            return self.derivatives(&x.pack()?, dy, needs);
        }
        let mut params = layout.params;
        // Neither dense dX nor db reads the original input. dW alone needs
        // the events, so no dense reconstruction is needed even for training.
        let (dx, _, db) = self.conv.adjoints(
            layout,
            x.shape(),
            &self.conv.weight.gpu.0.dummy,
            None,
            dy,
            [needs[0], false, needs[2]],
        )?;
        let dw = if needs[1] {
            let dw = x.gpu.allocate(self.conv.weight.shape())?;
            params[19] = 1;
            x.scatter(&params, dy, &dw)?;
            Some(dw)
        } else {
            None
        };
        Ok((dx, dw, db))
    }
    pub fn vjp_events(&self, x: &GpuSpikeEvents, dy: &GpuTensor) -> Result<ConvNdGrad> {
        let layout = self.event_layout(x)?;
        self.cached_gradients((&x.list, x.shape()), &layout.params, dy, || {
            self.event_derivatives(x, dy, [true; 3])
        })
    }
    pub fn step_events(
        &mut self,
        x: &GpuSpikeEvents,
        dy: &GpuTensor,
        lr: f32,
    ) -> Result<GpuTensor> {
        self.update(lr, |layer, needs| layer.event_derivatives(x, dy, needs))
    }

    fn derivatives(
        &self,
        x: &GpuPackedSpikes,
        dy: &GpuTensor,
        needs: [bool; 3],
    ) -> Result<(Option<GpuTensor>, Option<GpuTensor>, Option<GpuTensor>)> {
        if dy.tokens.is_some() {
            return Err(invalid(
                "packed convolution requires a floating output gradient",
            ));
        }
        self.conv.adjoints(
            self.layout(x)?,
            x.shape(),
            &x.buffer,
            Some(x.frame),
            dy,
            needs,
        )
    }

    pub fn vjp(&self, x: &GpuPackedSpikes, dy: &GpuTensor) -> Result<ConvNdGrad> {
        let layout = self.layout(x)?;
        let mut params = layout.params;
        params[17] = x.frame;
        self.cached_gradients((&x.buffer, x.shape()), &params, dy, || {
            self.conv
                .adjoints(layout, x.shape(), &x.buffer, Some(x.frame), dy, [true; 3])
        })
    }

    fn cached_gradients(
        &self,
        input: (&storage::Storage, &[usize]),
        params: &[u32],
        dy: &GpuTensor,
        build: impl FnOnce() -> Result<(Option<GpuTensor>, Option<GpuTensor>, Option<GpuTensor>)>,
    ) -> Result<ConvNdGrad> {
        if dy.tokens.is_some() {
            return Err(invalid("expected floating spike output gradient"));
        }
        let gpu = &self.conv.weight.gpu;
        let [dx, dw, grad_bias] = gpu.0.projections.run_group(
            gpu,
            crate::events::projection_inputs(
                input,
                &self.conv.weight,
                self.conv.bias.as_ref(),
                Some(dy),
            ),
            params,
            || {
                let (dx, dw, db) = build()?;
                Ok([dx, dw, db])
            },
        )?;
        Ok(ConvNdGrad {
            grad_input: dx.unwrap(),
            grad_weight: dw.unwrap(),
            grad_bias,
        })
    }

    /// SGD on unfrozen parameters. Returns the pre-update input derivative.
    pub fn step_gradients(
        &mut self,
        x: &GpuPackedSpikes,
        dy: &GpuTensor,
        lr: f32,
    ) -> Result<GpuTensor> {
        self.update(lr, |layer, needs| layer.derivatives(x, dy, needs))
    }

    fn update(
        &mut self,
        lr: f32,
        gradients: impl FnOnce(
            &Self,
            [bool; 3],
        )
            -> Result<(Option<GpuTensor>, Option<GpuTensor>, Option<GpuTensor>)>,
    ) -> Result<GpuTensor> {
        mlp::Update::sgd(lr)?;
        if !self.weight && !self.bias {
            return Err(invalid("packed convolution has no trainable parameters"));
        }
        self.conv.weight.gpu.segment(|| {
            let (dx, dw, db) = gradients(self, [true, self.weight, self.bias])?;
            if let Some(dw) = dw {
                self.conv.weight.sgd(&dw, lr)?;
            }
            if let (Some(db), Some(b)) = (db, &self.conv.bias) {
                b.sgd(&db, lr)?;
            }
            Ok(dx.unwrap())
        })
    }

    pub fn copy_to<const D: usize>(&self, target: &SpikeConv<D>) -> Result<()> {
        let layer = &target.0;
        let (config, pad) = accelerate::configured_conv::configured_spec(layer)?;
        let current = self.conv.nd_config().expect("configured spike convolution");
        if pad.is_some()
            || current.padding != config.padding
            || current.stride != config.stride
            || current.dilation != config.dilation
            || current.groups != config.groups
            || current.bias != config.bias
            || self.conv.weight.shape() != layer.weight.shape_ref()
        {
            return Err(invalid("spike convolution configuration mismatch"));
        }
        let values = self.conv.weight.gpu.download(
            &std::iter::once(&self.conv.weight)
                .chain(self.conv.bias.iter())
                .collect::<Vec<_>>(),
        )?;
        let params = std::iter::once(&layer.weight).chain(layer.bias.iter());
        for (p, t) in params.clone().zip(&values) {
            if p.shape() != t.shape()
                || p.dtype() != t.dtype()
                || !t.cpu_read(|data| data.iter().all(|v| v.is_finite()), |_| false)?
            {
                return Err(invalid(
                    "expected matching finite F32 convolution parameters",
                ));
            }
        }
        for (p, t) in params.zip(&values) {
            p.assign_tensor(t)?;
        }
        Ok(())
    }
}
