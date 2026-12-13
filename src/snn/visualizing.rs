//! CPU plots exported as self-contained SVG. Read-only tensor inspection leaves autograd untouched.
use crate::{Error, Result, Tensor};
use std::{fmt::Write, path::Path};

#[derive(Clone, Copy, Debug)]
pub struct PlotOptions<'a> {
    pub title: &'a str,
    pub xlabel: &'a str,
    pub ylabel: &'a str,
    pub zlabel: &'a str,
    pub width: u32,
    pub height: u32,
    pub firing_rate_title: Option<&'a str>,
    pub colorbar_label: Option<&'a str>,
    pub x_max: Option<f64>,
}
impl Default for PlotOptions<'_> {
    fn default() -> Self {
        Self {
            title: "",
            xlabel: "time",
            ylabel: "neuron",
            zlabel: "value",
            width: 960,
            height: 560,
            firing_rate_title: Some("firing rate"),
            colorbar_label: Some("magnitude"),
            x_max: None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Svg(String);
impl Svg {
    pub fn as_str(&self) -> &str {
        &self.0
    }
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        std::fs::write(path, self.as_str())?;
        Ok(())
    }
}

fn invalid(msg: &str) -> Error {
    Error::InvalidArgument(msg.into())
}
fn escaped(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '\u{fffe}' | '\u{ffff}' | '\0'..='\u{8}' | '\u{b}' | '\u{c}' | '\u{e}'..='\u{1f}' => {
                out.push('\u{fffd}')
            }
            _ => out.push(ch),
        }
    }
    out
}
fn sample<const N: usize>(x: &Tensor) -> Result<([usize; N], Vec<f64>)> {
    let dims = x
        .shape()
        .try_into()
        .map_err(|_| Error::InvalidShape(format!("expected a rank {N} tensor")))?;
    if x.numel() == 0 {
        return Err(invalid("plot input cannot be empty"));
    }
    let data = x.data();
    if !data.iter().all(|v| v.is_finite()) {
        return Err(invalid("plot requires finite values"));
    }
    Ok((dims, data))
}
fn bounds(x: &[f64]) -> (f64, f64) {
    x.iter()
        .fold((x[0], x[0]), |(lo, hi), &v| (lo.min(v), hi.max(v)))
}
fn fraction(v: f64, lo: f64, hi: f64) -> f64 {
    if lo == hi {
        0.
    } else if (hi - lo).is_finite() {
        (v - lo) / (hi - lo)
    } else {
        (v * 0.5 - lo * 0.5) / (hi * 0.5 - lo * 0.5)
    }
}
fn heat(t: f64) -> u32 {
    let palette = [
        [68., 1., 84.],
        [59., 82., 139.],
        [33., 145., 140.],
        [94., 201., 98.],
        [253., 231., 37.],
    ];
    let x = t * 4.;
    let i = (x as usize).min(3);
    (0..3).fold(0, |c, j| {
        (c << 8)
            | (palette[i][j] + (x - i as f64) * (palette[i + 1][j] - palette[i][j])).round() as u32
    })
}
const SERIES: [&str; 10] = [
    "1f77b4", "ff7f0e", "2ca02c", "d62728", "9467bd", "8c564b", "e377c2", "7f7f7f", "bcbd22",
    "17becf",
];
fn canvas(o: PlotOptions<'_>) -> Result<String> {
    if o.width == 0 || o.height == 0 || o.x_max.is_some_and(|v| !v.is_finite() || v <= -0.5) {
        return Err(invalid("invalid plot dimensions or horizontal extent"));
    }
    let title = escaped(o.title);
    Ok(format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}" viewBox="0 0 960 560" role="img"><title>{title}</title><rect width="960" height="560" fill="white"/><g font-family="sans-serif" font-size="14" text-anchor="middle" fill="#263849"><text x="480" y="31" font-size="21">{title}</text>"##,
        o.width, o.height
    ))
}
fn finish(mut svg: String) -> Svg {
    svg.push_str("</g></svg>");
    Svg(svg)
}
fn ticks(n: usize) -> impl Iterator<Item = usize> {
    let count = n.min(9);
    (0..count).map(move |i| ((n - 1) as u128 * i as u128 / (count - 1).max(1) as u128) as usize)
}
fn center(i: usize, n: usize) -> f64 {
    (i as f64 + 0.5) / n as f64
}
fn axes(svg: &mut String, x: usize, y: Option<usize>, w: f64, o: PlotOptions<'_>) {
    write!(svg,r##"<rect x="80" y="64" width="{w}" height="414" fill="none" stroke="#8391a0"/><text x="{}" y="538">{}</text><text transform="translate(21 271) rotate(-90)">{}</text>"##,80.+w*0.5,escaped(o.xlabel),escaped(o.ylabel)).unwrap();
    for i in ticks(x) {
        let f = center(i, x);
        let label = match o.x_max {
            Some(m) => format!("{:.2}", f * (m + 0.5) - 0.5),
            None => i.to_string(),
        };
        write!(
            svg,
            r#"<text x="{:.3}" y="501">{label}</text>"#,
            80. + w * f
        )
        .unwrap();
    }
    if let Some(n) = y {
        for i in ticks(n) {
            write!(
                svg,
                r#"<text x="59" y="{:.3}">{i}</text>"#,
                69. + 414. * center(i, n)
            )
            .unwrap();
        }
    }
}

/// [time, neurons] binary spikes with an optional per-neuron mean-rate column.
pub fn plot_1d_spikes(x: &Tensor, o: PlotOptions<'_>) -> Result<Svg> {
    let ([t, n], a) = sample(x)?;
    if a.iter().any(|&v| v != 0. && v != 1.) {
        return Err(invalid("raster expects binary spikes"));
    }
    let mut svg = canvas(o)?;
    let width = if o.firing_rate_title.is_some() {
        730.
    } else {
        842.
    };
    let h = 414. / n as f64;
    let mut rates = vec![0.; n];
    for i in 0..n {
        let y = 64. + h * i as f64;
        if i % 2 == 0 {
            write!(
                svg,
                r##"<rect x="80" y="{y}" width="{width}" height="{h}" fill="#f1f5fa"/>"##
            )
            .unwrap();
        }
        write!(
            svg,
            r##"<path stroke="#{}" stroke-width="1.7" d=""##,
            SERIES[i % 10]
        )
        .unwrap();
        for j in 0..t {
            if a[j * n + i] == 1. {
                rates[i] += 1.;
                write!(
                    svg,
                    "M{:.3} {:.3}v{:.3}",
                    80. + center(j, t) * width,
                    y + h * 0.1,
                    h * 0.8
                )
                .unwrap();
            }
        }
        rates[i] /= t as f64;
        svg.push_str(r#""/>"#);
    }
    if let Some(label) = o.firing_rate_title {
        write!(svg, r#"<text x="881" y="53">{}</text>"#, escaped(label)).unwrap();
        let (lo, hi) = bounds(&rates);
        for (i, &v) in rates.iter().enumerate() {
            let f = fraction(v, lo, hi);
            write!(svg,r##"<rect data-rate="{v}" x="838" y="{:.3}" width="86" height="{h}" fill="#{:06x}"/>"##,64.+h*i as f64,heat(f)).unwrap();
            if h >= 14. {
                write!(
                    svg,
                    r#"<text x="881" y="{:.3}" fill="{}">{v:.2}</text>"#,
                    69. + h * (i as f64 + 0.5),
                    if f > 0.55 { "black" } else { "white" }
                )
                .unwrap();
            }
        }
    }
    axes(&mut svg, t, Some(n), width, o);
    Ok(finish(svg))
}

/// Two aligned `[time]` traces. None omits the reset reference for soft reset.
pub fn plot_one_neuron_v_s(
    v: &Tensor,
    s: &Tensor,
    threshold: f64,
    reset: Option<f64>,
    o: PlotOptions<'_>,
) -> Result<Svg> {
    let ([t], v) = sample(v)?;
    let ([n], s) = sample(s)?;
    if t != n
        || s.iter().any(|&v| v != 0. && v != 1.)
        || !threshold.is_finite()
        || reset.is_some_and(|v| !v.is_finite())
    {
        return Err(invalid(
            "expected equal-length voltage and binary spikes with finite references",
        ));
    }
    let mut svg = canvas(o)?;
    let (min, max) = bounds(&v);
    let lo = min.min(threshold).min(reset.unwrap_or(threshold));
    let hi = max.max(threshold).max(reset.unwrap_or(threshold));
    let px = |i| 80. + 842. * center(i, t);
    let py = |value| 346. - 262. * fraction(value, lo, hi);
    svg.push_str(r##"<rect x="80" y="392" width="842" height="86" fill="#f1f5fa"/><text x="49" y="438">spike</text><polyline fill="none" stroke="#19759c" stroke-width="2.4" points=""##);
    for (i, &value) in v.iter().enumerate() {
        write!(svg, "{:.3},{:.3} ", px(i), py(value)).unwrap();
    }
    svg.push_str(r#""/>"#);
    if t == 1 {
        write!(svg, r#"<circle cx="501" cy="{}" r="4"/>"#, py(v[0])).unwrap();
    }
    for (name, value, color) in [
        ("threshold", Some(threshold), "d14236"),
        ("reset", reset, "238158"),
    ] {
        if let Some(value) = value {
            write!(svg,r##"<path stroke="#{color}" stroke-dasharray="7 4" d="M80 {}h842"/><text x="810" y="{}" fill="#{color}">{name} {value}</text>"##,py(value),py(value)-5.).unwrap();
        }
    }
    for (i, &value) in s.iter().enumerate() {
        if value == 1. {
            write!(
                svg,
                r##"<path stroke="#d14236" stroke-width="2" d="M{:.3} 402v65"/>"##,
                px(i)
            )
            .unwrap();
        }
    }
    axes(
        &mut svg,
        t,
        None,
        842.,
        PlotOptions {
            xlabel: "simulating step",
            ylabel: "voltage",
            ..o
        },
    );
    Ok(finish(svg))
}

fn pixels(svg: &mut String, w: usize, h: usize, mut color: impl FnMut(usize, usize) -> u32) {
    svg.push_str(r#"<g shape-rendering="crispEdges">"#);
    for y in 0..h {
        let mut start = 0;
        let mut current = color(0, y);
        for x in 1..=w {
            let next = if x < w { color(x, y) } else { u32::MAX };
            if current != next {
                write!(
                    svg,
                    r##"<rect x="{start}" y="{y}" width="{}" height="1" fill="#{current:06x}"/>"##,
                    x - start
                )
                .unwrap();
                start = x;
                current = next;
            }
        }
    }
    svg.push_str("</g>");
}

/// Matrix indexed by [x, y], matching the transposed SpikingJelly heatmap.
pub fn plot_2d_heatmap(x: &Tensor, o: PlotOptions<'_>) -> Result<Svg> {
    let ([w, h], a) = sample(x)?;
    let (lo, hi) = bounds(&a);
    let mut svg = canvas(o)?;
    let width = if o.colorbar_label.is_some() {
        714.
    } else {
        842.
    };
    write!(
        svg,
        r#"<g transform="translate(80 64) scale({} {})">"#,
        width / w as f64,
        414. / h as f64
    )
    .unwrap();
    pixels(&mut svg, w, h, |i, j| heat(fraction(a[i * h + j], lo, hi)));
    svg.push_str("</g>");
    axes(&mut svg, w, Some(h), width, o);
    if let Some(label) = o.colorbar_label {
        svg.push_str(r#"<g transform="translate(826 64) scale(19 1)">"#);
        pixels(&mut svg, 1, 414, |_, i| heat(1. - i as f64 / 413.));
        write!(svg,r#"</g><text x="882" y="78">{hi:.3}</text><text x="882" y="475">{lo:.3}</text><text transform="translate(915 271) rotate(-90)">{}</text>"#,escaped(label)).unwrap();
    }
    Ok(finish(svg))
}

/// [channels, height, width] in row-major order with one shared grayscale range.
pub fn plot_2d_feature_map(
    x: &Tensor,
    rows: usize,
    cols: usize,
    space: usize,
    o: PlotOptions<'_>,
) -> Result<Svg> {
    let ([c, h, w], a) = sample(x)?;
    if rows.checked_mul(cols) != Some(c) {
        return Err(invalid("feature grid must have one tile per channel"));
    }
    let span = |size: usize, count: usize| {
        size.checked_add(space)
            .and_then(|s| s.checked_mul(count))
            .ok_or_else(|| invalid("feature map dimensions overflow"))
    };
    let (width, height) = (span(w, cols)?, span(h, rows)?);
    let (lo, hi) = bounds(&a);
    let mut svg = canvas(o)?;
    write!(
        svg,
        r#"<svg x="25" y="50" width="910" height="490" viewBox="0 0 {width} {height}">"#
    )
    .unwrap();
    for ch in 0..c {
        let dx = (ch % cols) * (w + space) + space / 2;
        let dy = (ch / cols) * (h + space) + space / 2;
        write!(svg, r#"<g transform="translate({dx} {dy})">"#).unwrap();
        pixels(&mut svg, w, h, |i, j| {
            let value = a[(ch * h + j) * w + i];
            (fraction(value, lo, hi) * 255.).round() as u32 * 0x010101
        });
        svg.push_str("</g>");
    }
    svg.push_str("</svg>");
    Ok(finish(svg))
}

/// Fixed oblique projection with row and column axes, including signed heights.
pub fn plot_2d_bar_in_3d(x: &Tensor, o: PlotOptions<'_>) -> Result<Svg> {
    let ([rows, cols], a) = sample(x)?;
    let (min, max) = bounds(&a);
    let (lo, hi) = (min.min(0.), max.max(0.));
    let mut svg = canvas(o)?;
    let dx = 530. / cols as f64;
    let dy = 240. / rows as f64;
    let z = |v| 220. * fraction(v, lo, hi);
    svg.push_str(
        r##"<path fill="#f4f7fb" stroke="#a6b8c9" d="M330 286l530 80 -240 110 -530 -80Z"/>"##,
    );
    for i in ticks(rows) {
        let f = center(i, rows);
        let x = 330. - 240. * f;
        let y = 286. + 110. * f;
        write!(
            svg,
            r##"<path stroke="#cedce9" d="M{x} {y}l530 80"/><text x="{}" y="{}">{i}</text>"##,
            x - 18.,
            y + 4.
        )
        .unwrap();
    }
    for j in ticks(cols) {
        let f = center(j, cols);
        let x = 330. + 530. * f;
        let y = 286. + 80. * f;
        write!(
            svg,
            r##"<path stroke="#cedce9" d="M{x} {y}l-240 110"/><text x="{}" y="{}">{j}</text>"##,
            x - 240.,
            y + 132.
        )
        .unwrap();
    }
    for i in 0..rows {
        for j in 0..cols {
            let x = 330. + dx * (j as f64 + 0.1) - dy * (i as f64 + 0.75);
            let y = 286.
                + 80. * (j as f64 + 0.1) / cols as f64
                + 110. * (i as f64 + 0.75) / rows as f64;
            let v = a[i * cols + j];
            let base = y - z(0.);
            let top = y - z(v);
            let width = 0.8 * dx;
            let slope = 64. / cols as f64;
            let depth = dy * 0.5;
            let rise = 55. / rows as f64;
            let upper = base.min(top);
            write!(svg,r##"<g fill="#{}" stroke="#263849" stroke-width=".5"><title>({j}, {i}) {v}</title>"##,SERIES[j%10]).unwrap();
            write!(svg,r#"<path fill-opacity=".7" d="M{x} {upper}l{depth} -{rise} {width} {slope} -{depth} {rise}Z"/>"#).unwrap();
            write!(
                svg,
                r#"<path d="M{} {}l{depth} -{rise}v{}l-{depth} {rise}Z"/>"#,
                x + width,
                base + slope,
                top - base
            )
            .unwrap();
            write!(svg,r#"<path fill-opacity=".9" d="M{x} {base}l{width} {slope}v{}l-{width} -{slope}Z"/></g>"#,top-base).unwrap();
        }
    }
    write!(svg,r#"<text x="709" y="521">{}</text><text x="192" y="491">{}</text><text transform="translate(43 260) rotate(-90)">{}, {lo} … {hi}</text>"#,escaped(o.xlabel),escaped(o.ylabel),escaped(o.zlabel)).unwrap();
    Ok(finish(svg))
}

/// Green negative and blue positive events. Accepts `[2,H,W]` or `[T,2,H,W]`.
/// A time series loops automatically in an SVG viewer with SMIL support.
pub fn event_frames(x: &Tensor, frame_ms: u32) -> Result<Svg> {
    let dims = x.shape();
    let (t, h, w) = match dims.as_slice() {
        [2, h, w] => (1, *h, *w),
        [t, 2, h, w] => (*t, *h, *w),
        _ => return Err(invalid("expected [2,H,W] or [T,2,H,W]")),
    };
    let a = x.data();
    if a.is_empty() || frame_ms == 0 || a.iter().any(|v| !v.is_finite() || *v < 0.) {
        return Err(invalid("invalid event values or frame duration"));
    }
    let mut svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}"><title>Polarity events</title>"#
    );
    let period = t as u128 * frame_ms as u128;
    for i in 0..t {
        if t > 1 {
            let start = i as u128 * frame_ms as u128;
            let visibility = if i == 0 { "visible" } else { "hidden" };
            write!(svg,r#"<g visibility="{visibility}"><animate attributeName="visibility" values="visible;hidden" keyTimes="0;{}" calcMode="discrete" begin="{start}ms" dur="{period}ms" repeatCount="indefinite"/>"#,1./t as f64).unwrap();
        }
        let intensity = |n: usize| (a[n].min(1.) * 255.).round() as u32;
        pixels(&mut svg, w, h, |col, row| {
            let n = (2 * i * h + row) * w + col;
            (intensity(n) << 8) | intensity(n + h * w)
        });
        if t > 1 {
            svg.push_str("</g>");
        }
    }
    svg.push_str("</svg>");
    Ok(Svg(svg))
}

pub fn plot_surrogate_function(
    surrogate: super::Surrogate,
    options: PlotOptions<'_>,
) -> Result<Svg> {
    let mut svg = canvas(options)?;
    let x = Tensor::new((0..5000).map(|i| i as f64 / 1000. - 2.5).collect(), [5000])?;
    let values = crate::no_grad(|| -> Result<_> {
        Ok([
            surrogate.spike(&x)?,
            surrogate.primitive(&x)?,
            surrogate.derivative(&x)?,
        ])
    })?;
    let mut curves = Vec::new();
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for value in values {
        let (_, data) = sample::<1>(&value)?;
        let (min, max) = bounds(&data[500..=4500]);
        lo = lo.min(min);
        hi = hi.max(max);
        curves.push(data);
    }
    for i in 0..=4 {
        let (x, y) = (86 + i * 204, 470 - i * 98);
        let v = lo * (1. - i as f64 / 4.) + hi * (i as f64 / 4.);
        write!(svg,r##"<path d="M{x} 78V470 M86 {y}H902" fill="none" stroke="#d9e3ed"/><text x="{x}" y="497">{}</text><text x="46" y="{}">{v:.3}</text>"##,i-2,y+4).unwrap();
    }
    for (i, (curve, name)) in curves
        .iter()
        .zip(["Heaviside", "Primitive", "Gradient"])
        .enumerate()
    {
        let color = SERIES[i];
        write!(svg,r##"<text x="{}" y="58" fill="#{color}">{name}</text><polyline stroke="#{color}" fill="none" stroke-width="2" points=""##,308+180*i).unwrap();
        for (j, &v) in curve[500..=4500].iter().enumerate() {
            write!(
                svg,
                "{:.2},{:.2} ",
                86. + 816. * j as f64 / 4000.,
                470. - 392. * fraction(v, lo, hi)
            )
            .unwrap();
        }
        svg.push_str("\"/>");
    }
    svg.push_str(r#"<text x="488" y="531">Input</text><text transform="translate(14 265) rotate(-90)">Output</text>"#);
    Ok(finish(svg))
}
