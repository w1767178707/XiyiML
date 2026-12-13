//! SpikeSim 65 nm Conv2d inference estimates in picojoules. Pass each stage's
//! input explicitly. The model assumes IF/LIF peripherals, not CPU power draw.
use super::{Result, Tensor, invalid, nn, overflow};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Rram,
    Sram,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activity {
    Dense,
    Event,
}

#[derive(Debug, Clone, Copy)]
pub struct SpikeSimEnergyConfig {
    pub xbar_size: usize,
    pub device: Device,
    pub activity: Activity,
    pub tile_buffer_pj: f64,
    pub temp_buffer_pj: f64,
    pub sub_pj: f64,
    pub adc_pj: f64,
    pub htree_pj: f64,
    pub mux_pj: f64,
    pub mem_fetch_pj: f64,
    pub neuron_pj: f64,
    pub rram_xbar_pj: f64,
    pub sram_xbar_pj: f64,
}
impl Default for SpikeSimEnergyConfig {
    fn default() -> Self {
        Self {
            xbar_size: 64,
            device: Device::Rram,
            activity: Activity::Dense,
            tile_buffer_pj: 397.,
            temp_buffer_pj: 0.2,
            sub_pj: 1.15e-6,
            adc_pj: 2.03084,
            htree_pj: 19.64 * 8.,
            mux_pj: 0.094245,
            mem_fetch_pj: 4.64,
            neuron_pj: 1.274 * 4.,
            rram_xbar_pj: 1.76423,
            sram_xbar_pj: 671.089,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Counts {
    pub patch_tiles: u64,
    pub rows: u64,
    pub rows_by_tile: Vec<u64>,
    pub output_tile_sites: u64,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Breakdown {
    pub pe_cycle_pj: f64,
    pub patch_control_pj: f64,
    pub xbar_pj: f64,
    pub neuron_pj: f64,
}
impl Breakdown {
    pub fn total_pj(&self) -> f64 {
        self.pe_cycle_pj + self.patch_control_pj + self.xbar_pj + self.neuron_pj
    }
    fn accumulate(&mut self, rhs: &Self) -> Result<()> {
        self.pe_cycle_pj += rhs.pe_cycle_pj;
        self.patch_control_pj += rhs.patch_control_pj;
        self.xbar_pj += rhs.xbar_pj;
        self.neuron_pj += rhs.neuron_pj;
        if !self.total_pj().is_finite() {
            return Err(overflow());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Stage {
    pub input_shape: [usize; 4],
    pub output_shape: [usize; 4],
    pub kernel_size: [usize; 2],
    pub stride: [usize; 2],
    pub padding: [usize; 2],
    pub dilation: [usize; 2],
    pub input_tile_channels: Vec<usize>,
    pub output_tiles: usize,
    pub event_calls: u64,
    pub dense_calls: u64,
    pub dense_pe_cycles: u64,
    pub dense: Counts,
    pub active: Counts,
    pub energy: Breakdown,
}

fn product(values: &[usize]) -> Result<u64> {
    values.iter().try_fold(1u64, |acc, &v| {
        acc.checked_mul(v as u64).ok_or_else(overflow)
    })
}

impl SpikeSimEnergyConfig {
    pub fn validate(self) -> Result<()> {
        let costs = [
            self.tile_buffer_pj,
            self.temp_buffer_pj,
            self.sub_pj,
            self.adc_pj,
            self.htree_pj,
            self.mux_pj,
            self.mem_fetch_pj,
            self.neuron_pj,
            self.rram_xbar_pj,
            self.sram_xbar_pj,
        ];
        if self.xbar_size == 0 || costs.iter().any(|&v| !v.is_finite() || v < 0.) {
            return Err(invalid("invalid SpikeSim tile size or energy coefficient"));
        }
        Ok(())
    }
    pub fn array_pj(self) -> f64 {
        match self.device {
            Device::Rram => self.rram_xbar_pj,
            Device::Sram => self.sram_xbar_pj,
        }
    }
    pub fn patch_control_pj(self) -> f64 {
        let r = self.xbar_size as f64 / 8.;
        self.htree_pj
            + self.mem_fetch_pj
            + self.tile_buffer_pj
            + r * 16. * self.sub_pj
            + r * self.temp_buffer_pj
            + r * r * (self.adc_pj + self.mux_pj)
    }
    /// Leading axes in `[..., C,H,W]` are folded into the batch.
    /// Non-binary inputs in event mode incur dense activity costs.
    pub fn conv2d(self, x: &Tensor, c: nn::Conv2dConfig) -> Result<Stage> {
        self.validate()?;
        let shape = x.shape();
        if shape.len() < 4
            || shape.contains(&0)
            || shape[shape.len() - 3] != c.in_channels
            || c.out_channels == 0
            || c.groups != 1
            || c.kernel_size.contains(&0)
            || c.stride.contains(&0)
            || c.dilation.contains(&0)
        {
            return Err(invalid(
                "SpikeSim requires dense, ungrouped Conv2d geometry",
            ));
        }
        let h = shape[shape.len() - 2];
        let w = shape[shape.len() - 1];
        let n = x.numel() / h / w / c.in_channels;
        let size = |input: usize, i: usize| -> Result<usize> {
            let span = (c.kernel_size[i] - 1)
                .checked_mul(c.dilation[i])
                .and_then(|v| v.checked_add(1))
                .ok_or_else(overflow)?;
            let padded = c.padding[i]
                .checked_mul(2)
                .and_then(|v| input.checked_add(v))
                .ok_or_else(overflow)?;
            Ok(padded
                .checked_sub(span)
                .ok_or_else(|| invalid("kernel exceeds padded input"))?
                / c.stride[i]
                + 1)
        };
        let oh = size(h, 0)?;
        let ow = size(w, 1)?;
        let sites = product(&[n, oh, ow])?;
        let p = c.in_channels.div_ceil(self.xbar_size);
        let q = c.out_channels.div_ceil(self.xbar_size);
        let tiles = (0..c.in_channels)
            .step_by(self.xbar_size)
            .map(|i| self.xbar_size.min(c.in_channels - i))
            .collect::<Vec<_>>();
        let [kh, kw] = c.kernel_size;
        let dense = Counts {
            rows: product(&[n, oh, ow, c.in_channels, kh, kw])?,
            rows_by_tile: tiles
                .iter()
                .map(|&v| sites * v as u64 * kh as u64 * kw as u64)
                .collect(),
            patch_tiles: product(&[n, oh, ow, p])?,
            output_tile_sites: product(&[n, oh, ow, q])?,
        };
        let cycles = product(&[n, oh, ow, p, q])?;
        let samples = if self.activity == Activity::Event {
            let data = x.data();
            if data.iter().any(|v| !v.is_finite()) {
                return Err(invalid("nonfinite SpikeSim activity"));
            }
            data.iter().all(|&v| v == 0. || v == 1.).then_some(data)
        } else {
            None
        };
        let output_shape = [n, c.out_channels, oh, ow];
        let active = match &samples {
            Some(data) => occupancy(data, [h, w], output_shape, c, &tiles, q),
            None => dense.clone(),
        };
        let mut energy = Breakdown::default();
        match self.activity {
            Activity::Dense => {
                let array = self.xbar_size as f64 / 8. * kh as f64 * kw as f64 * self.array_pj();
                energy.pe_cycle_pj =
                    cycles as f64 * (self.patch_control_pj() + self.neuron_pj + array);
            }
            Activity::Event => {
                energy.patch_control_pj =
                    q as f64 * active.patch_tiles as f64 * self.patch_control_pj();
                energy.neuron_pj = p as f64 * active.output_tile_sites as f64 * self.neuron_pj;
                energy.xbar_pj = q as f64
                    * tiles
                        .iter()
                        .zip(&active.rows_by_tile)
                        .map(|(&width, &count)| {
                            let ratio = self.xbar_size as f64 / width as f64;
                            count as f64 * (self.array_pj() / 8. * ratio)
                        })
                        .sum::<f64>();
            }
        }
        if !energy.total_pj().is_finite() {
            return Err(overflow());
        }
        Ok(Stage {
            input_shape: [n, c.in_channels, h, w],
            output_shape,
            kernel_size: c.kernel_size,
            stride: c.stride,
            padding: c.padding,
            dilation: c.dilation,
            input_tile_channels: tiles,
            output_tiles: q,
            event_calls: u64::from(samples.is_some()),
            dense_calls: u64::from(samples.is_none()),
            dense_pe_cycles: cycles,
            dense,
            active,
            energy,
        })
    }
}

// Sum channels once per tile. No padded tensors, im2col or convolution graph.
fn occupancy(
    data: &[f64],
    [h, w]: [usize; 2],
    [_, _, oh, ow]: [usize; 4],
    c: nn::Conv2dConfig,
    tiles: &[usize],
    q: usize,
) -> Counts {
    let mut counts = Counts {
        rows_by_tile: vec![0; tiles.len()],
        ..Default::default()
    };
    let spatial = h * w;
    let mut sums = vec![0u64; tiles.len() * spatial];
    let [kh, kw] = c.kernel_size;
    let [ph, pw] = c.padding;
    let [dh, dw] = c.dilation;
    let [sh, sw] = c.stride;
    let ys = ph.saturating_sub((kh - 1) * dh).div_ceil(sh)..oh.min((h + ph).div_ceil(sh));
    let xs = pw.saturating_sub((kw - 1) * dw).div_ceil(sw)..ow.min((w + pw).div_ceil(sw));
    for image in data.chunks_exact(spatial * c.in_channels) {
        if !image.contains(&1.) {
            continue;
        }
        sums.fill(0);
        let mut channels = image.chunks_exact(spatial);
        for (&width, plane) in tiles.iter().zip(sums.chunks_exact_mut(spatial)) {
            for source in channels.by_ref().take(width) {
                for (s, &v) in plane.iter_mut().zip(source) {
                    *s += v as u64;
                }
            }
        }
        for y in ys.clone() {
            let ky = ph.saturating_sub(y * sh).div_ceil(dh)..kh.min((h + ph - y * sh).div_ceil(dh));
            for x in xs.clone() {
                let kx =
                    pw.saturating_sub(x * sw).div_ceil(dw)..kw.min((w + pw - x * sw).div_ceil(dw));
                let mut active = false;
                for (plane, tile) in sums.chunks_exact(spatial).zip(&mut counts.rows_by_tile) {
                    let mut rows = 0;
                    for i in ky.clone() {
                        let offset = (y * sh + i * dh - ph) * w;
                        for j in kx.clone() {
                            rows += plane[offset + (x * sw + j * dw - pw)];
                        }
                    }
                    if rows > 0 {
                        active = true;
                        *tile += rows;
                        counts.rows += rows;
                        counts.patch_tiles += 1;
                    }
                }
                if active {
                    counts.output_tile_sites += q as u64;
                }
            }
        }
    }
    counts
}

fn merge(lhs: &mut Counts, rhs: &Counts) -> Result<()> {
    super::add(&mut lhs.patch_tiles, rhs.patch_tiles, 1)?;
    super::add(&mut lhs.rows, rhs.rows, 1)?;
    super::add(&mut lhs.output_tile_sites, rhs.output_tile_sites, 1)?;
    for (l, r) in lhs.rows_by_tile.iter_mut().zip(&rhs.rows_by_tile) {
        super::add(l, *r, 1)?;
    }
    Ok(())
}

#[derive(Debug, Clone, Default)]
pub struct SpikeSimEnergyProfiler {
    config: SpikeSimEnergyConfig,
    stages: BTreeMap<String, Stage>,
    totals: Breakdown,
}
impl SpikeSimEnergyProfiler {
    pub fn new(config: SpikeSimEnergyConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            config,
            ..Default::default()
        })
    }
    pub fn stages(&self) -> &BTreeMap<String, Stage> {
        &self.stages
    }
    pub fn totals(&self) -> &Breakdown {
        &self.totals
    }
    pub fn reset(&mut self) {
        self.stages.clear();
        self.totals = Breakdown::default();
    }
    pub fn record(&mut self, name: &str, x: &Tensor, layer: &nn::Conv2d) -> Result<()> {
        let mut stage = self.config.conv2d(x, layer.config())?;
        let mut total = self.totals.clone();
        total.accumulate(&stage.energy)?;
        if let Some(old) = self.stages.get(name) {
            if old.input_shape != stage.input_shape
                || old.output_shape != stage.output_shape
                || old.kernel_size != stage.kernel_size
                || old.padding != stage.padding
                || old.stride != stage.stride
                || old.dilation != stage.dilation
            {
                return Err(invalid("inconsistent SpikeSim stage shape"));
            }
            merge(&mut stage.active, &old.active)?;
            merge(&mut stage.dense, &old.dense)?;
            super::add(&mut stage.event_calls, old.event_calls, 1)?;
            super::add(&mut stage.dense_calls, old.dense_calls, 1)?;
            super::add(&mut stage.dense_pe_cycles, old.dense_pe_cycles, 1)?;
            stage.energy.accumulate(&old.energy)?;
        }
        self.totals = total;
        self.stages.insert(name.to_string(), stage);
        Ok(())
    }
}
