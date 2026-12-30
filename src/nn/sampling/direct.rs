//! Nearest and multilinear interpolation without a per-channel gather graph.
use super::{Grid, GridSampleMode, Result, Tensor, checked_elements};
use crate::nn::higher::replay_vjp;

// Keep image interpolation in the source dtype. Wide seed accumulation
// is shared by both paths and retains the autograd engine's precision.
trait Pixel: Copy + Into<f64> + std::ops::Add<Output = Self> + std::ops::Mul<Output = Self> {
    fn cast(value: f64) -> Self;
    fn position(grid: Grid, raw: Self, n: usize) -> Result<(f64, f64)>;
}
impl Pixel for f32 {
    #[inline]
    fn cast(value: f64) -> Self {
        value as f32
    }
    #[inline]
    fn position(grid: Grid, raw: Self, n: usize) -> Result<(f64, f64)> {
        grid.image_coordinate(raw, n)
    }
}
impl Pixel for f64 {
    #[inline]
    fn cast(value: f64) -> Self {
        value
    }
    #[inline]
    fn position(grid: Grid, raw: Self, n: usize) -> Result<(f64, f64)> {
        grid.coordinate(raw, n)
    }
}

enum ImagePass<'a, T> {
    Forward(&'a mut [T]),
    Backward {
        seed: &'a [f64],
        dx: &'a mut [f64],
        dg: &'a mut [f64],
    },
}

impl Grid {
    // This path can write an initial run of interior pixels. The general
    // gather overwrites the entire output on the first invalid or edge
    // coordinate, including NaNs and singleton axes.
    fn inner_image(self, shape: &[usize], coords: &[f32], x: &[f32], out: &mut [f32]) -> bool {
        // Integer bounds in this range are exact in F32 and fit in i32.
        if self.padding != super::GridPaddingMode::Zeros || shape[2].max(shape[3]) > 1 << 24 {
            return false;
        }
        match shape[1] {
            1 => self.inner_planes::<1>(shape, coords, x, out),
            3 => self.inner_planes::<3>(shape, coords, x, out),
            4 => self.inner_planes::<4>(shape, coords, x, out),
            _ => self.inner_planes::<0>(shape, coords, x, out),
        }
    }

    fn inner_planes<const C: usize>(
        self,
        shape: &[usize],
        coords: &[f32],
        x: &[f32],
        out: &mut [f32],
    ) -> bool {
        let c = if C == 0 { shape[1] } else { C };
        let (h, w) = (shape[2], shape[3]);
        let spatial = h * w;
        let output = coords.len() / 2 / shape[0];
        let scale = |n: usize| (n - usize::from(self.align_corners)) as f32 * 0.5;
        let (sx, sy) = (scale(w), scale(h));
        let bias = if self.align_corners { 0. } else { 0.5 };
        for (batch, points) in coords.chunks_exact(2 * output).enumerate() {
            for (i, &[u, v]) in points.as_chunks::<2>().0.iter().enumerate() {
                let px = (u + 1.) * sx - bias;
                let py = (v + 1.) * sy - bias;
                if !(px >= 0. && py >= 0. && px < (w - 1) as f32 && py < (h - 1) as f32) {
                    return false;
                }
                let (col, row) = (px as i32, py as i32);
                let (a, b) = (px - col as f32, py - row as f32);
                let (nw, ne, sw, se) = ((1. - a) * (1. - b), a * (1. - b), (1. - a) * b, a * b);
                let mut from = batch * c * spatial + row as usize * w + col as usize;
                let mut to = batch * c * output + i;
                for _ in 0..c {
                    let top = &x[from..from + 2];
                    let bottom = &x[from + w..from + w + 2];
                    out[to] = top[0] * nw + top[1] * ne + bottom[0] * sw + bottom[1] * se;
                    from += spatial;
                    to += output;
                }
            }
        }
        true
    }

    pub(super) fn direct(self, input: &Tensor, grid: &Tensor, shape: Vec<usize>) -> Result<Tensor> {
        let count = checked_elements(&shape)?;

        let image = self.mode == GridSampleMode::Bilinear && input.ndim() == 4 && count != 0;
        let narrow = input.dtype() == crate::DType::F32;
        let s = input.shape_ref();
        let output = if image && narrow {
            let mut status = Ok(());
            let y = Tensor::cpu_f32_destination(shape.clone(), |out| {
                status = input.with_f32_data(|x| {
                    grid.with_f32_data(|coords| {
                        if self.inner_image(s, coords, x, out) {
                            Ok(())
                        } else {
                            self.bilinear_image(s, coords, x, ImagePass::Forward(out))
                        }
                    })
                });
            })?;
            status?;
            y
        } else {
            let mut out = vec![0.; count];
            if image {
                input.with_f64_data(|x| {
                    grid.with_f64_data(|coords| {
                        self.bilinear_image(s, coords, x, ImagePass::Forward(&mut out))
                    })
                })?;
            } else {
                self.run(input, grid, &mut out, None)?;
            }
            Tensor::new_with_dtype(out, shape.clone(), input.dtype())?
        };
        if !crate::is_grad_enabled() || !(input.requires_grad() || grid.requires_grad()) {
            return Ok(output);
        }
        let parents = vec![input.clone(), grid.clone()];
        let (x, positions) = (input.clone(), grid.clone());
        Ok(output.with_optional_vjp(
            parents.clone(),
            move |seed| {
                let mut dx = vec![
                    0.;
                    if !image || x.requires_grad() {
                        x.numel()
                    } else {
                        0
                    }
                ];
                let mut dg = vec![
                    0.;
                    if !image || positions.requires_grad() {
                        positions.numel()
                    } else {
                        0
                    }
                ];
                if image {
                    let s = x.shape_ref();
                    if narrow {
                        x.with_f32_data(|a| {
                            positions.with_f32_data(|v| {
                                self.bilinear_image(
                                    s,
                                    v,
                                    a,
                                    ImagePass::Backward {
                                        seed,
                                        dx: &mut dx,
                                        dg: &mut dg,
                                    },
                                )
                            })
                        })?;
                    } else {
                        x.with_f64_data(|a| {
                            positions.with_f64_data(|v| {
                                self.bilinear_image(
                                    s,
                                    v,
                                    a,
                                    ImagePass::Backward {
                                        seed,
                                        dx: &mut dx,
                                        dg: &mut dg,
                                    },
                                )
                            })
                        })?;
                    }
                } else {
                    self.run(&x, &positions, &mut dx, Some((seed, &mut dg)))?;
                }
                Ok(vec![
                    x.requires_grad().then_some(dx),
                    positions.requires_grad().then_some(dg),
                ])
            },
            move |g| replay_vjp(&parents, g, |xs| self.graph(&xs[0], &xs[1], shape.clone())),
        ))
    }

    // The same cell traversal implements the gather and its scatter adjoint.
    fn run(
        self,
        input: &Tensor,
        grid: &Tensor,
        dst: &mut [f64],
        mut backward: Option<(&[f64], &mut [f64])>,
    ) -> Result<()> {
        let s = input.shape_ref();
        let spatial = checked_elements(&s[2..])?;
        let d = s.len() - 2;
        let output = checked_elements(&grid.shape_ref()[1..=d])?;
        if grid.numel() == 0 {
            return Ok(());
        }
        input.with_f64_data(|x| {
            grid.with_f64_data(|coords| {
                let mut sample = |i: usize, src: usize, w: f64, derivative: [f64; 3]| {
                    let batch = i / output;
                    let mut a = batch * s[1] * spatial + src;
                    let mut b = batch * s[1] * output + i % output;
                    if let Some((seed, dg)) = &mut backward {
                        let mut sum = 0.;
                        for _ in 0..s[1] {
                            dst[a] += seed[b] * w;
                            sum += seed[b] * x[a];
                            a += spatial;
                            b += output;
                        }
                        if self.mode != GridSampleMode::Nearest {
                            for k in 0..d {
                                dg[i * d + k] += sum * derivative[k];
                            }
                        }
                    } else {
                        for _ in 0..s[1] {
                            dst[b] += x[a] * w;
                            a += spatial;
                            b += output;
                        }
                    }
                };
                match d {
                    2 => self.cells::<2>(&s[2..], coords, &mut sample),
                    _ => self.cells::<3>(&s[2..], coords, &mut sample),
                }
            })
        })
    }

    // Reuse indices and weights over all channels, with one output store
    // per pixel. Only boundary cells need four separate bounds checks.
    fn bilinear_image<T: Pixel>(
        self,
        shape: &[usize],
        coords: &[T],
        x: &[T],
        pass: ImagePass<'_, T>,
    ) -> Result<()> {
        // Short fixed loops let the compiler keep the four weights in
        // registers across the channels of grayscale, RGB and RGBA images.
        match shape[1] {
            1 => self.image_planes::<_, 1>(shape, coords, x, pass),
            3 => self.image_planes::<_, 3>(shape, coords, x, pass),
            4 => self.image_planes::<_, 4>(shape, coords, x, pass),
            _ => self.image_planes::<_, 0>(shape, coords, x, pass),
        }
    }

    fn image_planes<T: Pixel, const C: usize>(
        self,
        shape: &[usize],
        coords: &[T],
        x: &[T],
        mut pass: ImagePass<'_, T>,
    ) -> Result<()> {
        let c = if C == 0 { shape[1] } else { C };
        let (h, w) = (shape[2], shape[3]);
        let spatial = h * w;
        let output = coords.len() / 2 / shape[0];
        for (batch, points) in coords.chunks_exact(2 * output).enumerate() {
            for (i, &[u, v]) in points.as_chunks::<2>().0.iter().enumerate() {
                let (px, sx) = T::position(self, u, w)?;
                let (py, sy) = T::position(self, v, h)?;
                let mut to = batch * c * output + i;
                let mut from = batch * c * spatial;
                let offset = 2 * (batch * output + i);
                if px >= 0. && py >= 0. && px < (w - 1) as f64 && py < (h - 1) as f64 {
                    // For an in-bounds position truncation is floor. Each
                    // two-element slice proves the adjacent pixel is present.
                    let (col, row) = (px as usize, py as usize);
                    from += row * w + col;
                    let (a, b) = (px - col as f64, py - row as f64);
                    let weights = [(1. - a) * (1. - b), a * (1. - b), (1. - a) * b, a * b];
                    match &mut pass {
                        ImagePass::Forward(dst) => {
                            // Use source-precision weights even when a different
                            // point in this grid required the boundary path.
                            let [u, v, ru, rv] = [a, b, 1. - a, 1. - b].map(T::cast);
                            let [nw, ne, sw, se] = [ru * rv, u * rv, ru * v, u * v];
                            for _ in 0..c {
                                let top = &x[from..from + 2];
                                let bottom = &x[from + w..from + w + 2];
                                dst[to] =
                                    top[0] * nw + top[1] * ne + bottom[0] * sw + bottom[1] * se;
                                to += output;
                                from += spatial;
                            }
                        }
                        ImagePass::Backward { seed, dx, dg } => {
                            let (mut gx, mut gy) = (0., 0.);
                            for _ in 0..c {
                                let g = seed[to];
                                if !dg.is_empty() {
                                    let top = &x[from..from + 2];
                                    let bottom = &x[from + w..from + w + 2];
                                    let (tl, tr, bl, br) = (
                                        top[0].into(),
                                        top[1].into(),
                                        bottom[0].into(),
                                        bottom[1].into(),
                                    );
                                    gx += g * ((1. - b) * (tr - tl) + b * (br - bl));
                                    gy += g * ((1. - a) * (bl - tl) + a * (br - tr));
                                }
                                if !dx.is_empty() {
                                    let top = &mut dx[from..from + 2];
                                    top[0] += g * weights[0];
                                    top[1] += g * weights[1];
                                    let bottom = &mut dx[from + w..from + w + 2];
                                    bottom[0] += g * weights[2];
                                    bottom[1] += g * weights[3];
                                }
                                to += output;
                                from += spatial;
                            }
                            if !dg.is_empty() {
                                dg[offset] = sx * gx;
                                dg[offset + 1] = sy * gy;
                            }
                        }
                    }
                } else {
                    let (left, top) = (px.floor(), py.floor());
                    let (a, b) = (px - left, py - top);
                    let weights = [(1. - a) * (1. - b), a * (1. - b), (1. - a) * b, a * b];
                    let (col, row) = (left as i64, top as i64);
                    let indices = [
                        (row, col),
                        (row, col + 1),
                        (row + 1, col),
                        (row + 1, col + 1),
                    ]
                    .map(|(r, j)| {
                        ((r as usize) < h && (j as usize) < w).then(|| r as usize * w + j as usize)
                    });
                    for _ in 0..c {
                        let mut sum = T::cast(0.);
                        for (k, idx) in indices.iter().enumerate() {
                            let Some(idx) = idx else { continue };
                            if let ImagePass::Backward { seed, dx, dg } = &mut pass {
                                if !dx.is_empty() {
                                    dx[from + idx] += seed[to] * weights[k];
                                }
                                if !dg.is_empty() {
                                    let t = seed[to] * x[from + idx].into();
                                    dg[offset] += t * sx * [b - 1., 1. - b, -b, b][k];
                                    dg[offset + 1] += t * sy * [a - 1., -a, 1. - a, a][k];
                                }
                            } else {
                                sum = sum + x[from + idx] * T::cast(weights[k]);
                            }
                        }
                        if let ImagePass::Forward(dst) = &mut pass {
                            dst[to] = sum;
                        }
                        to += output;
                        from += spatial;
                    }
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn cells<const D: usize>(
        self,
        dims: &[usize],
        coords: &[f64],
        sample: &mut impl FnMut(usize, usize, f64, [f64; 3]),
    ) -> Result<()> {
        for (i, point) in coords.as_chunks::<D>().0.iter().enumerate() {
            let mut base = [0i64; D];
            let mut frac = [0.; D];
            let mut slopes = [0.; D];
            let nearest = self.mode == GridSampleMode::Nearest;
            for axis in 0..D {
                let (v, s) = self.coordinate(point[axis], dims[D - 1 - axis])?;
                let left = if nearest {
                    v.round_ties_even()
                } else {
                    v.floor()
                };
                base[axis] = left as i64;
                frac[axis] = v - left;
                slopes[axis] = s;
            }
            for corner in 0..if nearest { 1 } else { 1 << D } {
                let mut weight = [1.; 3];
                let mut derivative = [0.; 3];
                let mut src = 0;
                let mut valid = true;
                for axis in (0..D).rev() {
                    let bit = (corner >> axis) & 1;
                    let n = dims[D - 1 - axis];
                    let at = (base[axis] + bit) as usize;
                    if at >= n {
                        valid = false;
                        break;
                    }
                    src = src * n + at;
                    if !nearest {
                        weight[axis] = if bit == 0 {
                            1. - frac[axis]
                        } else {
                            frac[axis]
                        };
                        derivative[axis] = if bit == 0 {
                            -slopes[axis]
                        } else {
                            slopes[axis]
                        };
                    }
                }
                if valid {
                    let [u, v, w] = weight;
                    let [du, dv, dw] = derivative;
                    sample(i, src, u * v * w, [du * v * w, u * dv * w, u * v * dw]);
                }
            }
        }
        Ok(())
    }
}
