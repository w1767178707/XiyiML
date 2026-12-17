use super::*;
use xiyiml::nn::{FlowExpr, FlowMethod, ScalarFlow};

fn generate(expr: &FlowExpr) -> String {
    use FlowExpr::*;
    match expr {
        State => "s".into(),
        Drive => "u".into(),
        Time => "vec3f(time,0.,0.)".into(),
        Constant(v) => format!("vec3f(bitcast<f32>({}u),0.,0.)", v.to_bits()),
        Add(a, b) => format!("({}+{})", generate(a), generate(b)),
        Sub(a, b) => format!("({}-{})", generate(a), generate(b)),
        Mul(a, b) => format!("product({},{})", generate(a), generate(b)),
        Div(a, b) => format!("quotient({},{})", generate(a), generate(b)),
        Sin(a) => format!("sn({})", generate(a)),
        Cos(a) => format!("cs({})", generate(a)),
        Tanh(a) => format!("th({})", generate(a)),
        Exp(a) => format!("ex({})", generate(a)),
        Positive(c, a, b) => format!(
            "select({},{},{}.x>0.)",
            generate(b),
            generate(a),
            generate(c)
        ),
    }
}

#[derive(Debug)]
pub(super) struct Compiled {
    flow: ScalarFlow,
    pipelines: [ComputePipeline; 2],
}

impl Gpu {
    fn flow_pipeline(&self, flow: &ScalarFlow, vjp: bool) -> Result<ComputePipeline> {
        let mut cache = self.0.flows.lock().map_err(backend)?;
        if let Some(entry) = cache.iter().find(|e| {
            std::ptr::eq(e.flow.expression(), flow.expression())
                && match (e.flow.guard(), flow.guard()) {
                    (Some(a), Some(b)) => std::ptr::eq(a, b),
                    (None, None) => true,
                    _ => false,
                }
        }) {
            return Ok(entry.pipelines[vjp as usize].clone());
        }
        let advance = match flow.method() {
            FlowMethod::Update => "y=a;",
            FlowMethod::Euler => "y+=a*h;",
            FlowMethod::Midpoint => "y+=rhs(y+a*(h*0.5),drive,time+h*0.5)*h;",
            FlowMethod::Heun => "let b=rhs(y+a*h,drive,time+h);y+=(a+b)*(h*0.5);",
            FlowMethod::Rk4 => {
                "let b=rhs(y+a*(h*0.5),drive,time+h*0.5);
                let c=rhs(y+b*(h*0.5),drive,time+h*0.5);
                let d=rhs(y+c*h,drive,time+h);
                y+=(a+b*2.+c*2.+d)*(h/6.);"
            }
        };
        let test = flow
            .guard()
            .map_or_else(|| "true".into(), |g| format!("{}.x>0.", generate(g)));
        let source = include_str!("flow.wgsl")
            .replace("BODY", &generate(flow.expression()))
            .replace("TEST", &test)
            .replace("ADVANCE", advance);
        let device = &self.0.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scalar flow"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipelines = ["forward", "backward"].map(|name| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &shader,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        if let Some(e) = pollster::block_on(scope.pop()) {
            return Err(backend(e));
        }
        if cache.len() == 32 {
            cache.remove(0);
        }
        let result = pipelines[vjp as usize].clone();
        cache.push(Compiled {
            flow: flow.clone(),
            pipelines,
        });
        Ok(result)
    }
}

fn grid(n: u32) -> [u32; 2] {
    let groups = n.div_ceil(256);
    [groups.min(65535), groups.div_ceil(65535)]
}

impl GpuTensor {
    fn check_float(&self, other: &Self) -> Result<()> {
        self.gpu.check(other)?;
        if self.tokens.is_some() || other.tokens.is_some() {
            return Err(invalid("expected floating point values"));
        }
        Ok(())
    }

    pub fn flow(&self, drive: &Self, flow: &ScalarFlow) -> Result<Self> {
        self.check_float(drive)?;
        let gpu = &self.gpu;
        let kernel = gpu.flow_pipeline(flow, false)?;
        let n = self.numel() as u32;
        gpu.segment(|| {
            let u = drive.broadcast_to(&self.shape)?;
            let out = gpu.allocate(&self.shape)?;
            gpu.record(|e| {
                gpu.dispatch(
                    e,
                    &kernel,
                    &[n, flow.steps(), flow.dt().to_bits(), 0],
                    &[&self.buffer, &u.buffer, &out.buffer],
                    grid(n),
                )
            })?;
            Ok(out)
        })
    }

    pub fn flow_vjp(&self, drive: &Self, flow: &ScalarFlow, seed: &Self) -> Result<(Self, Self)> {
        self.check_float(drive)?;
        self.check_float(seed)?;
        if self.shape != seed.shape {
            return Err(invalid("flow gradient shape mismatch"));
        }
        let gpu = &self.gpu;
        let kernel = gpu.flow_pipeline(flow, true)?;
        let n = self.numel() as u32;
        gpu.segment(|| {
            let u = drive.broadcast_to(&self.shape)?;
            let dx = gpu.allocate(&self.shape)?;
            let du = gpu.allocate(&self.shape)?;
            gpu.record(|e| {
                gpu.dispatch(
                    e,
                    &kernel,
                    &[n, flow.steps(), flow.dt().to_bits(), 0],
                    &[
                        &self.buffer,
                        &u.buffer,
                        &dx.buffer,
                        &seed.buffer,
                        &du.buffer,
                    ],
                    grid(n),
                )
            })?;
            Ok((dx, du.fold_to(&drive.shape)?))
        })
    }

    fn selection_shape(&self, yes: &Self, no: &Self) -> Result<Vec<usize>> {
        self.check_float(yes)?;
        self.check_float(no)?;
        let mut shape = yes.binary_params(0, no)?.0;
        if self.shape.len() > shape.len() {
            shape.splice(..0, std::iter::repeat_n(1, self.shape.len() - shape.len()));
        }
        for (n, &m) in shape.iter_mut().rev().zip(self.shape.iter().rev()) {
            if *n == 1 {
                *n = m
            } else if m != 1 && *n != m {
                return Err(invalid("incompatible selection shapes"));
            }
        }
        Ok(shape)
    }

    /// Select the first branch where the mask is positive. Both branches are evaluated.
    pub fn where_positive(&self, yes: &Self, no: &Self) -> Result<Self> {
        let gpu = &self.gpu;
        let shape = self.selection_shape(yes, no)?;
        gpu.segment(|| {
            let mask = self.broadcast_to(&shape)?;
            let left = yes.broadcast_to(&shape)?;
            let right = no.broadcast_to(&shape)?;
            let out = gpu.allocate(&shape)?;
            let n = out.numel() as u32;
            gpu.record(|e| {
                gpu.dispatch(
                    e,
                    &gpu.0.choose[0],
                    &[n, 0, 0, 0],
                    &[&mask.buffer, &left.buffer, &out.buffer, &right.buffer],
                    grid(n),
                )
            })?;
            Ok(out)
        })
    }
    pub fn where_positive_vjp(&self, yes: &Self, no: &Self, seed: &Self) -> Result<(Self, Self)> {
        self.check_float(seed)?;
        let gpu = &self.gpu;
        let shape = self.selection_shape(yes, no)?;
        if seed.shape != shape {
            return Err(invalid("selection gradient shape mismatch"));
        }
        gpu.segment(|| {
            let mask = self.broadcast_to(&shape)?;
            let left = gpu.allocate(&shape)?;
            let right = gpu.allocate(&shape)?;
            let n = seed.numel() as u32;
            gpu.record(|e| {
                gpu.dispatch(
                    e,
                    &gpu.0.choose[1],
                    &[n, 0, 0, 0],
                    &[&mask.buffer, &seed.buffer, &left.buffer, &right.buffer],
                    grid(n),
                )
            })?;
            Ok((left.fold_to(&yes.shape)?, right.fold_to(&no.shape)?))
        })
    }
}
