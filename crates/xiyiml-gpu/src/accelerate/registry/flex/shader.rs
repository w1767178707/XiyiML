//! WGSL is generated from typed slots and finite constants only. No user
//! strings are interpolated, including parameter names.
use super::*;
use crate::spikes::{finite, surrogate_parts};
use std::fmt::Write;

// Explicit constructors prevent an abstract WGSL float from defaulting
// to F32 before it reaches a double precision register.
fn constant(x: f64, double: bool) -> Result<String> {
    if !double {
        return Ok(format!("bitcast<f32>({}u)", finite(x)?.to_bits()));
    }
    if !x.is_finite() {
        return Err(invalid("nonfinite F64 FlexSn constant"));
    }
    Ok(format!("f64({x:.17e})"))
}

fn expression(op: FlexExpression, double: bool) -> Result<String> {
    let scalar = |x| constant(x, double);
    use FlexExpression::*;
    Ok(match op {
        Add(a, b) => format!("r{a} + r{b}"),
        Sub(a, b) => format!("r{a} - r{b}"),
        Mul(a, b) => format!("r{a} * r{b}"),
        Div(a, b) => format!("r{a} / r{b}"),
        Scale(a, k) => format!("r{a} * {}", scalar(k)?),
        DivideScalar(a, k) => format!("r{a} / {}", scalar(k)?),
        MultiLevel(a, max, _) => {
            if !double && max > 1 << 24 {
                return Err(invalid(
                    "multilevel spike count exceeds F32 exact integer range",
                ));
            }
            format!("round(clamp(r{a}, 0.0, {}))", scalar(max as f64)?)
        }
        Offset(a, k) => format!("r{a} + {}", scalar(k)?),
        Relu(a) => format!("max(r{a}, 0.0)"),
        Tanh(a) => format!("tanh(r{a})"),
        Sigmoid(a) => format!("1.0 / (1.0 + exp(-r{a}))"),
        Exp(a) => format!("exp(r{a})"),
        Abs(a) => format!("abs(r{a})"),
        Ln(a) => format!("log(r{a})"),
        Sqrt(a) => format!("sqrt(r{a})"),
        Atan(a) => format!("atan(r{a})"),
        Sin(a) => format!("sin(r{a})"),
        Cos(a) => format!("cos(r{a})"),
        Softplus(a) => format!("softplus(r{a})"),
        Clamp(a, lo, hi) => format!("clamp(r{a},{},{})", scalar(lo)?, scalar(hi)?),
        Minimum(a, b) => format!("min(r{a},r{b})"),
        Maximum(a, b) => format!("max(r{a},r{b})"),
        WherePositive(mask, a, b) => format!("select(r{b},r{a},r{mask}>0.0)"),
        Detach(a) => format!("r{a}"),
        Spike(a, _) | CustomSpike(a, _) => format!("select(f32(0.0), 1.0, r{a} >= 0.0)"),
    })
}

// Each edge contributes a local Jacobian and, for Hessian products, its
// directional derivative. Forward and reverse share tie and boundary rules.
fn partials(
    op: FlexExpression,
    r: usize,
    dual: bool,
    double: bool,
    eval: &mut String,
    reverse: &mut String,
) -> Result<()> {
    use FlexExpression::*;
    let scalar = |x| constant(x, double);
    let mut edges: Vec<(usize, String, Option<String>)> = Vec::new();
    let mut linear = |a, slope: String| edges.push((a, slope, None));
    match op {
        Add(a, b) | Sub(a, b) => {
            linear(a, "1.0".into());
            linear(b, if matches!(op, Add(..)) { "1.0" } else { "-1.0" }.into());
        }
        Mul(a, b) => {
            edges.push((a, format!("r{b}"), Some(format!("t{b}"))));
            edges.push((b, format!("r{a}"), Some(format!("t{a}"))));
        }
        Div(a, b) => {
            edges.push((a, format!("1.0/r{b}"), Some(format!("-t{b}/(r{b}*r{b})"))));
            edges.push((
                b,
                format!("-r{r}/r{b}"),
                Some(format!("(r{r}*t{b}/r{b}-t{r})/r{b}")),
            ));
        }
        Scale(a, k) => linear(a, scalar(k)?),
        DivideScalar(a, k) => linear(a, format!("1.0/{}", scalar(k)?)),
        Offset(a, _) | CustomSpike(_, a) => linear(a, "1.0".into()),
        MultiLevel(a, max, window) => {
            let (lo, hi) = window.unwrap_or((0., max as f64));
            let l = if f64::from(lo as f32) < lo {
                (lo as f32).next_up()
            } else {
                lo as f32
            };
            let h = if f64::from(hi as f32) > hi {
                (hi as f32).next_down()
            } else {
                hi as f32
            };
            let (l, h) = if double {
                (lo, hi)
            } else {
                (f64::from(l), f64::from(h))
            };
            linear(
                a,
                format!(
                    "select(f32(0.0),1.0,r{a}>={} && r{a}<={})",
                    scalar(l)?,
                    scalar(h)?
                ),
            );
        }
        Relu(a) => linear(a, format!("select(f32(0.0),1.0,r{a}>0.0)")),
        Abs(a) => linear(a, format!("sign(r{a})")),
        Clamp(a, l, h) => linear(
            a,
            format!(
                "select(f32(0.0),1.0,r{a}>={} && r{a}<={})",
                scalar(l)?,
                scalar(h)?
            ),
        ),
        Tanh(a) => edges.push((a, format!("1.0-r{r}*r{r}"), Some(format!("-2.0*r{r}*t{r}")))),
        Sigmoid(a) => edges.push((
            a,
            format!("r{r}*(1.0-r{r})"),
            Some(format!("t{r}*(1.0-2.0*r{r})")),
        )),
        Exp(a) => edges.push((a, format!("r{r}"), Some(format!("t{r}")))),
        Ln(a) => edges.push((a, format!("1.0/r{a}"), Some(format!("-t{a}/(r{a}*r{a})")))),
        Sqrt(a) => edges.push((
            a,
            format!("0.5/r{r}"),
            Some(format!("-0.5*t{r}/(r{r}*r{r})")),
        )),
        Atan(a) => edges.push((
            a,
            format!("1.0/(1.0+r{a}*r{a})"),
            Some(format!("-2.0*r{a}*t{a}*j{r}_0*j{r}_0")),
        )),
        Sin(a) => edges.push((a, format!("cos(r{a})"), Some(format!("-sin(r{a})*t{a}")))),
        Cos(a) => edges.push((a, format!("-sin(r{a})"), Some(format!("-cos(r{a})*t{a}")))),
        Softplus(a) => edges.push((
            a,
            format!("select(1.0/(1.0+exp(-r{a})),1.0,r{a}>20.0)"),
            Some(format!("j{r}_0*(1.0-j{r}_0)*t{a}")),
        )),
        Minimum(a, b) | Maximum(a, b) => {
            for i in [a, b] {
                linear(
                    i,
                    format!("select(f32(0.0), select(f32(1.0),0.5,r{a}==r{b}),r{i}==r{r})"),
                );
            }
        }
        WherePositive(m, a, b) => {
            linear(a, format!("select(f32(0.0),1.0,r{m}>0.0)"));
            linear(b, format!("select(f32(1.0),0.0,r{m}>0.0)"));
        }
        Detach(_) => {}
        Spike(a, s) => {
            let (kind, alpha, beta, terms) = surrogate_parts(s)?;
            let init = format!(
                "p = Slope({},{},{terms}u,{kind}u);",
                scalar(alpha)?,
                scalar(beta)?
            );
            if dual {
                writeln!(eval, "{init}").unwrap();
            }
            writeln!(reverse, "{init}").unwrap();
            edges.push((
                a,
                format!("select(f32(0.0),surrogate_slope(r{a}),(cfg.flags & 16u)==0u)"),
                Some(format!(
                    "select(f32(0.0),curvature(r{a},j{r}_0)*t{a},(cfg.flags & 16u)==0u)"
                )),
            ));
        }
    }
    let mut tangent = Vec::new();
    for (k, (a, j, dj)) in edges.into_iter().enumerate() {
        if dual {
            writeln!(eval, "let j{r}_{k}:f32 = {j};").unwrap();
            tangent.push(format!("j{r}_{k}*t{a}"));
            writeln!(reverse, "e{a} += e{r}*j{r}_{k}; d{a} += d{r}*j{r}_{k};").unwrap();
            if let Some(dj) = dj {
                writeln!(reverse, "e{a} += d{r}*({dj});").unwrap();
            }
        } else {
            writeln!(reverse, "d{a} += d{r}*({j});").unwrap();
        }
    }
    if dual {
        let value = if tangent.is_empty() {
            "0.0".to_owned()
        } else {
            tangent.join(" + ")
        };
        writeln!(eval, "let t{r}:f32 = {value};").unwrap();
    }
    Ok(())
}

pub(super) fn compile(
    program: &FlexProgram,
    shapes: &[Vec<usize>],
    time_last: bool,
    pack: bool,
    dual: bool,
    double: bool,
) -> Result<String> {
    let mut src = String::from(
        "
struct Slope {alpha:f32, beta:f32, terms:u32, surrogate:u32}
var<private> p:Slope;
struct Config { x:u32, y:u32, z:u32, w:u32, flags:u32, tail:array<vec4u,2> }
@group(0) @binding(0) var<uniform> cfg:Config;
@group(0) @binding(1) var<storage, read> frames:array<f32>;
@group(0) @binding(2) var<storage, read_write> dst:array<f32>;
",
    );
    src.push_str(if double {
        "fn softplus(x:f64)->f64 {if x>20.0{return x;} return softplus64(x);}\n"
    } else {
        "fn softplus(x:f32)->f32 {
            if x > 20.0 {return x;}
            let z = exp(-abs(x));
            let correction = select(log(1.0 + z), z - 0.5 * z * z, z < 0.001);
            return max(x, 0.0) + correction;
        }\n"
    });
    src.push_str(include_str!("../../../surrogate.wgsl"));
    if dual {
        src.push_str(include_str!("curvature.wgsl"));
    }
    let copies = if dual { 2 } else { 1 };
    let states = program.initial.len();
    let inputs = program.inputs;
    let outputs = program.outputs.len();
    let statics = program.trainable.len();
    let (n, i, o) = (copies * states, copies * inputs, copies * outputs);
    let start = inputs + states + statics;
    let trained = || (0..shapes.len()).filter(|&j| program.trainable[j % statics]);
    let reg = |d: bool| if d { "t" } else { "r" };
    let adj = |d: bool| if d { "e" } else { "d" };
    let address = |channels: usize, c: usize| {
        if channels == 1 {
            "k".to_owned()
        } else if time_last {
            format!("(lane * {channels}u + {c}u) * cfg.x + k % cfg.x")
        } else {
            format!("k * {channels}u + {c}u")
        }
    };
    let mut binding = 3;
    // Keep all registered leaves bound even if an expression ignores one.
    let mut guard = String::from("lane >= cfg.y || arrayLength(&frames) == 0u");
    for j in 0..if pack { 1 } else { shapes.len() } {
        writeln!(
            src,
            "@group(0) @binding({binding}) var<storage, read> w{j}:array<f32>;"
        )
        .unwrap();
        write!(guard, " || arrayLength(&w{j}) == 0u").unwrap();
        binding += 1;
    }
    if n > 0 {
        writeln!(
            src,
            "@group(0) @binding({binding}) var<storage, read> initial:array<f32>;"
        )
        .unwrap();
        binding += 1;
        writeln!(
            src,
            "@group(0) @binding({binding}) var<storage, read_write> boundary:array<f32>;"
        )
        .unwrap();
        binding += 1;
    }
    writeln!(
        src,
        "@group(0) @binding({binding}) var<storage, read> dy:array<f32>;"
    )
    .unwrap();
    binding += 1;
    if n > 0 {
        writeln!(
            src,
            "@group(0) @binding({binding}) var<storage, read_write> hist:array<f32>;"
        )
        .unwrap();
        binding += 1;
    }
    if trained().next().is_some() {
        writeln!(
            src,
            "@group(0) @binding({binding}) var<storage, read_write> grads:array<f32>;"
        )
        .unwrap();
    }
    let mut evaluate = String::new();
    for c in 0..i {
        writeln!(
            evaluate,
            "let {}{} = frames[{}];",
            reg(c >= inputs),
            c % inputs,
            address(i, c)
        )
        .unwrap();
    }
    for s in 0..n {
        writeln!(
            evaluate,
            "let {}{} = h{s};",
            reg(s >= states),
            inputs + s % states
        )
        .unwrap();
    }
    let mut reverse = Vec::new();
    for (j, &op) in program.ops.iter().enumerate() {
        writeln!(
            evaluate,
            "let r{} = {};",
            start + j,
            expression(op, double)?
        )
        .unwrap();
        let mut pullback = String::new();
        partials(op, start + j, dual, double, &mut evaluate, &mut pullback)?;
        reverse.push(pullback);
    }
    for backward in [false, true] {
        let entry = if backward {
            "flex_backward"
        } else {
            "flex_forward"
        };
        writeln!(
            src,
            "@compute @workgroup_size(128)
fn {entry}(@builtin(global_invocation_id) gid:vec3u){{
let lane = gid.x + gid.y * 65535u * 128u;
if ({guard}) {{return;}}
let base = lane + (lane / cfg.z) * (cfg.x - 1u) * cfg.z;"
        )
        .unwrap();
        let mut offset = 0usize;
        for (j, shape) in shapes.iter().enumerate() {
            let length = shape.iter().product::<usize>();
            let buffer = if pack { 0 } else { j };
            let index = if super::strided_parameter(shape) {
                let mut terms = Vec::new();
                let mut stride = 1;
                for (d, &size) in shape.iter().rev().enumerate() {
                    if size == 1 {
                        continue;
                    }
                    if d >= 8 {
                        return Err(invalid(
                            "FlexSn strided parameters support the last eight frame dimensions",
                        ));
                    }
                    terms.push(format!(
                        "((lane / cfg.tail[{}][{}]) % {size}u) * {stride}u",
                        d / 4,
                        d % 4
                    ));
                    stride *= size;
                }
                terms.join(" + ")
            } else {
                format!("(lane / cfg.w) % {length}u")
            };
            writeln!(
                src,
                "let {}{} = w{buffer}[{offset}u + {index}];",
                reg(j >= statics),
                inputs + states + j % statics
            )
            .unwrap();
            if pack {
                offset += length;
            }
        }
        // Directional lanes start at zero unless a tangent is supplied.
        let init = program.initial.iter().copied().chain(std::iter::repeat(0.));
        for (s, initial) in init.take(n).enumerate() {
            writeln!(src, "var h{s} = {}; if ((cfg.flags & 1u) != 0u) {{h{s} = initial[{s}u * cfg.y + lane];}}", constant(initial,double)?).unwrap();
        }
        if !backward || n > 0 {
            src.push_str("for(var t=0u; t<cfg.x; t++){\nlet k = base + t * cfg.z;\n");
            if backward {
                for s in 0..n {
                    writeln!(src, "hist[k * {n}u + {s}u] = h{s};").unwrap();
                }
            }
            src.push_str(&evaluate);
            if !backward {
                for c in 0..o {
                    writeln!(
                        src,
                        "dst[{}] = {}{};",
                        address(o, c),
                        reg(c >= outputs),
                        program.outputs[c % outputs]
                    )
                    .unwrap();
                }
            }
            for s in 0..n {
                writeln!(
                    src,
                    "h{s} = {}{};",
                    reg(s >= states),
                    program.next[s % states]
                )
                .unwrap();
                if !backward {
                    writeln!(src, "if ((cfg.flags & 8u) != 0u) {{boundary[(t * {n}u + {s}u) * cfg.y + lane] = h{s};}}").unwrap();
                }
            }
            src.push_str("}\n");
        }
        if !backward {
            for s in 0..n {
                writeln!(
                    src,
                    "if ((cfg.flags & 10u) == 2u) {{boundary[{s}u * cfg.y + lane] = h{s};}}"
                )
                .unwrap();
            }
            src.push_str("}\n");
            continue;
        }
        for s in 0..n {
            writeln!(src, "var a{s}:f32 = 0.0; if ((cfg.flags & 12u) == 4u) {{a{s} = boundary[{s}u * cfg.y + lane];}}").unwrap();
        }
        for j in trained() {
            writeln!(src, "var g{j}:f32 = 0.0;").unwrap();
        }
        src.push_str("for(var t=cfg.x; t>0u; t--){\nlet k = base + (t - 1u) * cfg.z;\n");
        for s in 0..n {
            writeln!(src, "h{s} = hist[k * {n}u + {s}u];").unwrap();
        }
        src.push_str(&evaluate);
        for r in 0..start + program.ops.len() {
            writeln!(src, "var d{r}:f32 = 0.0;").unwrap();
            if dual {
                writeln!(src, "var e{r}:f32 = 0.0;").unwrap();
            }
        }
        for c in 0..o {
            writeln!(
                src,
                "{}{} += dy[{}];",
                adj(c >= outputs),
                program.outputs[c % outputs],
                address(o, c)
            )
            .unwrap();
        }
        for s in 0..n {
            writeln!(src, "if ((cfg.flags & 8u) != 0u) {{a{s} += boundary[((t - 1u) * {n}u + {s}u) * cfg.y + lane];}}").unwrap();
            writeln!(
                src,
                "{}{} += a{s};",
                adj(s >= states),
                program.next[s % states]
            )
            .unwrap();
        }
        for line in reverse.iter().rev() {
            src.push_str(line);
        }
        for c in 0..i {
            writeln!(
                src,
                "dst[{}] = {}{};",
                address(i, c),
                adj(c >= inputs),
                c % inputs
            )
            .unwrap();
        }
        for s in 0..n {
            writeln!(src, "a{s} = {}{};", adj(s >= states), inputs + s % states).unwrap();
        }
        for j in trained() {
            writeln!(
                src,
                "g{j} += {}{};",
                adj(j >= statics),
                inputs + states + j % statics
            )
            .unwrap();
        }
        src.push_str("}\n");
        for s in 0..n {
            writeln!(
                src,
                "if ((cfg.flags & 2u) != 0u) {{boundary[{s}u * cfg.y + lane] = a{s};}}"
            )
            .unwrap();
        }
        for (index, j) in trained().enumerate() {
            writeln!(src, "grads[{index}u * cfg.y + lane] = g{j};").unwrap();
        }
        src.push_str("}\n");
    }
    Ok(if double { double_source(&src) } else { src })
}

// Only translate identifiers from our own WGSL template. Keep the native
// F64 math library separate so that its bit-level F32 operations are intact.
fn double_source(source: &str) -> String {
    let mut dst = String::from(concat!(
        include_str!("../../../hh_real64.wgsl"),
        "\n",
        include_str!("../../../cable/math64.wgsl"),
        "\n",
        "fn flex_sin(x:f64)->f64{return sincos64(x).x;}\n",
        "fn flex_cos(x:f64)->f64{return sincos64(x).y;}\n",
    ));
    for word in source.split_inclusive(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        let id = word.trim_end_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_');
        dst.push_str(match id {
            "f32" => "f64",
            "exp" => "real_exp",
            "log" => "log64",
            "pow" => "pow64",
            "sin" => "flex_sin",
            "cos" => "flex_cos",
            "atan" => "atan64",
            "tanh" => "tanh64",
            _ => id,
        });
        dst.push_str(&word[id.len()..]);
    }
    dst
}
