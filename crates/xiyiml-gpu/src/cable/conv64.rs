//! Double-precision convolution shares the window checks and direct kernels
//! with F32. No im2col temporary or host-side weight transpose is needed.
use super::*;
use crate::accelerate::configured_conv::{Border, configured_spec};
use crate::vision::{Layout, normalize_conv};
use std::any::Any;
use xiyiml::nn::{self, ConvNdConfig, PaddingMode};
type V = GpuCableTensor64;

#[derive(Debug, Clone)]
pub(super) struct Conv {
    pub weight: V,
    pub bias: Option<V>,
    cfg: ConvNdConfig,
    batched: bool,
    border: Border,
}

impl Conv {
    pub(super) fn checkpoint_config(&self) -> String {
        format!("conv/{:?}/{:?}/{}", self.cfg, self.border, self.batched)
    }

    pub(super) fn lower(gpu: &Gpu, any: &dyn Any) -> Result<Option<Self>> {
        fn configured<const D: usize>(
            l: &nn::ConfiguredConv<D>,
        ) -> Result<(ConvNdConfig, Border, &Tensor, Option<&Tensor>)> {
            let (cfg, pad) = configured_spec(l)?;
            Ok((cfg, pad, &l.weight, l.bias.as_ref()))
        }
        let (cfg, border, w, b) = if let Some(l) = any.downcast_ref::<nn::Conv2d>() {
            let c = l.config();
            let mut cfg = ConvNdConfig::new(c.in_channels, c.out_channels, c.kernel_size);
            cfg.groups = c.groups;
            cfg.stride = c.stride.to_vec();
            cfg.padding = c.padding.to_vec();
            cfg.dilation = c.dilation.to_vec();
            cfg.bias = c.bias;
            (cfg, None, &l.weight, l.bias.as_ref())
        } else if let Some(l) = any.downcast_ref::<nn::ConfiguredConv<1>>() {
            configured(l)?
        } else if let Some(l) = any.downcast_ref::<nn::ConfiguredConv<2>>() {
            configured(l)?
        } else if let Some(l) = any.downcast_ref::<nn::ConfiguredConv<3>>() {
            configured(l)?
        } else {
            let l: &nn::ConvNd = if let Some(l) = any.downcast_ref::<nn::ConvNd>() {
                l
            } else if let Some(l) = any.downcast_ref::<nn::ConvTranspose1d>() {
                l
            } else if let Some(l) = any.downcast_ref::<nn::ConvTranspose2d>() {
                l
            } else if let Some(l) = any.downcast_ref::<nn::ConvTranspose3d>() {
                l
            } else {
                return Ok(None);
            };
            (l.config().clone(), None, &l.weight, l.bias.as_ref())
        };
        normalize_conv(&cfg)?;
        let (major, minor) = if cfg.transposed {
            (cfg.in_channels, cfg.out_channels)
        } else {
            (cfg.out_channels, cfg.in_channels)
        };
        if cfg.groups == 0
            || !major.is_multiple_of(cfg.groups)
            || !minor.is_multiple_of(cfg.groups)
            || w.shape() != [&[major, minor / cfg.groups][..], cfg.kernel_size.as_slice()].concat()
            || b.is_some() != cfg.bias
            || b.is_some_and(|v| v.shape() != [cfg.out_channels])
        {
            return Err(invalid("invalid F64 convolution weights"));
        }
        Ok(Some(Self {
            cfg,
            border,
            batched: any.is::<nn::Conv2d>(),
            weight: gpu.upload_cable_f64(w)?,
            bias: b.map(|t| gpu.upload_cable_f64(t)).transpose()?,
        }))
    }

    pub(super) fn with_weights(&self, weight: &V, bias: Option<&V>) -> Self {
        let mut conv = self.clone();
        conv.weight = weight.clone();
        conv.bias = bias.cloned();
        conv.cfg.bias = bias.is_some();
        conv
    }
    pub(super) fn input(&self, x: &V) -> Result<V> {
        let rank = self.cfg.kernel_size.len();
        let n = x.shape().len();
        if !(n == rank + 2 || (!self.batched && n == rank + 1))
            || x.shape()[n - rank - 1] != self.cfg.in_channels
        {
            return Err(invalid(
                "F64 convolution input rank or channels do not match",
            ));
        }
        self.pad(x, x.shape(), false)
    }
    fn pad(&self, x: &V, original: &[usize], reverse: bool) -> Result<V> {
        let Some((widths, mode)) = &self.border else {
            return Ok(x.clone());
        };
        Self::pad64(x, original, reverse, widths, *mode)
    }

    pub(super) fn pad64(
        x: &V,
        original: &[usize],
        reverse: bool,
        widths: &[isize],
        mode: PaddingMode,
    ) -> Result<V> {
        if !widths.len().is_multiple_of(2) || widths.len() / 2 > original.len() {
            return Err(invalid(
                "padding requires at most one pair per input dimension",
            ));
        }
        let gpu = x.gpu();
        let kind = match mode {
            PaddingMode::Constant(_) => 0,
            PaddingMode::Reflect => 1,
            PaddingMode::Replicate => 2,
            PaddingMode::Circular => 3,
        };
        let kernels = gpu.cached_program(
            &gpu.0.pad64,
            ["pad_axis"],
            &[],
            concat!(
                "enable wgpu_f64;\nalias PadReal=f64; alias PadFill=f64;\n",
                include_str!("../padding.wgsl")
            ),
        )?;
        let fill = if let PaddingMode::Constant(v) = mode {
            v.to_bits()
        } else {
            0
        };
        let mut src = x.clone();
        let pairs = widths.as_chunks::<2>().0;
        if reverse
            && (src.shape().len() != original.len()
                || src.shape()[..original.len() - pairs.len()]
                    != original[..original.len() - pairs.len()])
        {
            return Err(invalid("padding gradient shape mismatch"));
        }
        for i in 0..pairs.len() {
            let j = if reverse { pairs.len() - 1 - i } else { i };
            let [lo, hi] = pairs[j];
            let axis = original.len() - 1 - j;
            let n = original[axis];
            let spec = mode.axis_layout(n, lo, hi)?;
            if reverse && src.shape()[axis] != spec.output {
                return Err(invalid("padding gradient shape mismatch"));
            }
            if lo == 0 && hi == 0 {
                continue;
            }
            if n.max(spec.output) > i32::MAX as usize / 3
                || spec.left.unsigned_abs() > i32::MAX as usize / 3
            {
                return Err(invalid("F64 padding exceeds supported range"));
            }
            let mut shape = src.shape().to_vec();
            shape[axis] = if reverse { n } else { spec.output };
            let dst = V::allocate(gpu, &shape)?;
            let blocks = (dst.numel() as u32).div_ceil(256);
            let args = [
                dst.numel() as u32,
                src.shape()[axis] as u32,
                shape[axis] as u32,
                shape[axis + 1..].iter().product::<usize>() as u32,
                kind,
                0,
                fill as u32,
                (fill >> 32) as u32,
                reverse as u32,
                spec.start as u32,
                spec.extent as u32,
                spec.left as u32,
            ];
            gpu.record(|e| {
                gpu.dispatch(
                    e,
                    &kernels[0],
                    &args,
                    &[src.buffer(), dst.buffer()],
                    [blocks.min(65535), blocks.div_ceil(65535)],
                )
            })?;
            src = dst;
        }
        Ok(src)
    }
    fn layout(&self, x: &V) -> Result<Layout> {
        let rank = self.cfg.kernel_size.len();
        let mut shape = x.shape().to_vec();
        if rank == 1 {
            shape.insert(shape.len() - 1, 1);
        }
        let (c, output_padding) = normalize_conv(&self.cfg)?;
        let mut l = Layout::new(
            x.gpu(),
            &shape,
            c,
            None,
            0,
            output_padding,
            (rank == 3).then_some(&self.cfg),
        )?;
        if rank == 1 {
            l.output.remove(l.output.len() - 2);
        }
        Ok(l)
    }
    fn dispatch(&self, k: usize, p: &[u32; 26], out: &V, args: &[&V]) -> Result<()> {
        let gpu = out.gpu();
        let kernels = gpu.cached_program(
            &gpu.0.conv64,
            [
                "conv",
                "conv_dx",
                "conv_dw",
                "conv_volume",
                "conv_volume_dx",
                "conv_volume_dw",
                "conv_db",
            ],
            &[],
            concat!(
                "enable wgpu_f64;\nalias ConvReal=f64;\n",
                "@group(0) @binding(1) var<storage,read_write> dst:array<f64>;\n",
                "@group(0) @binding(2) var<storage,read> a:array<f64>;\n",
                "@group(0) @binding(3) var<storage,read> b:array<f64>;\n",
                "@group(0) @binding(4) var<storage,read> bias:array<f64>;\n",
                "fn read_value(i:u32)->f64{return a[i];}\nfn write_value(i:u32,v:f64){dst[i]=v;}\n",
                include_str!("../conv_direct.wgsl")
            ),
        )?;
        let groups = if k >= 2 {
            out.numel() as u32
        } else {
            (out.numel() as u32).div_ceil(128)
        };
        let idx = if k < 3 && self.cfg.kernel_size.len() == 3 {
            k + 3
        } else {
            k
        };
        let buffers = std::iter::once(out.buffer())
            .chain(args.iter().map(|v| v.buffer()))
            .collect::<Vec<_>>();
        gpu.record(|e| {
            gpu.dispatch(
                e,
                &kernels[idx],
                p,
                &buffers,
                [groups.min(65535), groups.div_ceil(65535)],
            )
        })
    }
    pub(super) fn forward(&self, x: &V) -> Result<(V, V)> {
        let x = self.input(x)?;
        let layout = self.layout(&x)?;
        let y = V::allocate(x.gpu(), &layout.output)?;
        self.dispatch(
            self.cfg.transposed as usize,
            &layout.params,
            &y,
            &[&x, &self.weight, self.bias.as_ref().unwrap_or(&self.weight)],
        )?;
        Ok((y, x))
    }
    fn weight_product(&self, p: &[u32; 26], x: &V, dy: &V) -> Result<V> {
        let g = V::allocate(x.gpu(), self.weight.shape())?;
        let args = if self.cfg.transposed {
            [dy, x]
        } else {
            [x, dy]
        };
        self.dispatch(2, p, &g, &args)?;
        Ok(g)
    }
    // For input-only HVPs the mixed term still contributes to the weight
    // gradient. No transposed convolution against a zero direction is needed.
    pub(super) fn weight_gradient(&self, dx: &V, dy: &V) -> Result<V> {
        let x = self.input(dx)?;
        let mut p = self.layout(&x)?.params;
        p[18] = 0;
        self.weight_product(&p, &x, dy)
    }
    pub(super) fn backward(
        &self,
        original: &[usize],
        x: &V,
        dy: &V,
        active: [bool; 2],
    ) -> Result<(V, Option<V>, Option<V>)> {
        let mut p = self.layout(x)?.params;
        p[18] = 0;
        let tr = self.cfg.transposed;
        let gpu = x.gpu();
        let dx = V::allocate(gpu, x.shape())?;
        self.dispatch((!tr) as usize, &p, &dx, &[dy, &self.weight, &self.weight])?;
        let dw = if active[0] {
            Some(self.weight_product(&p, x, dy)?)
        } else {
            None
        };
        let db = if active[1] {
            p[19] = if tr { 2 } else { 0 };
            let g = V::allocate(gpu, &[self.cfg.out_channels])?;
            self.dispatch(6, &p, &g, &[dy])?;
            Some(g)
        } else {
            None
        };
        Ok((self.pad(&dx, original, true)?, dw, db))
    }
}
