//! Additional tensor operators expressed through validated CPU kernels.
use super::*;

impl Tensor {
    pub(super) fn unbroadcast(&self, shape: &[usize]) -> Result<Self> {
        let mut out = self.clone();
        while out.ndim() > shape.len() {
            out = out.sum_axis(0, false)?;
        }
        for (i, &d) in shape.iter().enumerate() {
            if d == 1 && out.0.shape[i] != 1 {
                out = out.sum_axis(i, true)?;
            }
        }
        out.reshape(shape)
    }
    /// Functional reverse-mode derivatives, optionally retaining a differentiable
    /// derivative graph. Custom kernels without graph rules report an explicit error.
    pub fn gradients(
        &self,
        inputs: &[Tensor],
        seed: Option<&Tensor>,
        create_graph: bool,
    ) -> Result<Vec<Tensor>> {
        crate::autograd::gradients(std::slice::from_ref(self), inputs, &[seed], create_graph)
    }
    /// Functional derivatives with zero tensors for differentiable unused inputs.
    pub fn gradients_with_zeros(
        &self,
        inputs: &[Tensor],
        seed: Option<&Tensor>,
        create_graph: bool,
    ) -> Result<Vec<Tensor>> {
        crate::autograd::gradients_with_zeros(
            std::slice::from_ref(self),
            inputs,
            &[seed],
            create_graph,
        )
    }
    /// Functional derivatives preserving `None` for unused inputs. This never
    /// accumulates leaf gradients or invokes post-accumulation hooks.
    pub fn gradients_optional(
        &self,
        inputs: &[Tensor],
        seed: Option<&Tensor>,
        create_graph: bool,
    ) -> Result<Vec<Option<Tensor>>> {
        crate::autograd::gradients_optional(
            std::slice::from_ref(self),
            inputs,
            &[seed],
            create_graph,
        )
    }
    pub(crate) fn local_gradients(
        &self,
        inputs: &[Tensor],
        seed: &Tensor,
        create_graph: bool,
    ) -> Result<Vec<Option<Tensor>>> {
        if crate::amp::is_autocast_enabled() {
            return crate::amp::disabled(|| self.local_gradients(inputs, seed, create_graph));
        }
        set_grad_enabled(create_graph, || {
            Self::gradients_impl(
                std::slice::from_ref(self),
                inputs,
                &[Some(seed)],
                create_graph,
                true,
            )
        })
    }
    pub(crate) fn gradients_impl(
        outputs: &[Self],
        inputs: &[Tensor],
        seeds: &[Option<&Tensor>],
        create_graph: bool,
        stop_at_inputs: bool,
    ) -> Result<Vec<Option<Tensor>>> {
        if outputs.is_empty() || seeds.len() != outputs.len() {
            return Err(Error::Autograd(
                "expected a nonempty output list and one seed per output".into(),
            ));
        }
        let mut grads = HashMap::<usize, Tensor>::new();
        let mut stack = Vec::with_capacity(outputs.len());
        for (output, seed) in outputs.iter().zip(seeds) {
            if !output.requires_grad() {
                return Err(Error::Autograd("output does not require gradients".into()));
            }
            let seed = match seed {
                Some(s) if s.shape_ref() == output.shape_ref() => s.to_dtype(output.dtype())?,
                Some(_) => return Err(Error::InvalidShape("gradient seed shape mismatch".into())),
                None if output.numel() == 1 => Self::full(output.shape_ref(), 1.0, output.dtype())?,
                None => {
                    return Err(Error::Autograd(
                        "non-scalar output requires a gradient seed".into(),
                    ));
                }
            };
            // A selected output may also be an ancestor of another root.
            // Seed every root first so all contributions join before its VJP.
            match grads.entry(output.id()) {
                std::collections::hash_map::Entry::Occupied(mut old) => {
                    old.insert(old.get().add(&seed)?);
                }
                std::collections::hash_map::Entry::Vacant(entry) => {
                    entry.insert(if !create_graph && seed.requires_grad() {
                        seed.detach()
                    } else {
                        seed
                    });
                    stack.push((output.clone(), false));
                }
            }
        }
        let stops: HashSet<_> = inputs.iter().map(Tensor::id).collect();
        let mut seen = HashSet::new();
        let mut topo = Vec::new();
        while let Some((t, expanded)) = stack.pop() {
            if expanded {
                topo.push(t);
                continue;
            }
            if !seen.insert(t.id()) {
                continue;
            }
            t.check_output_version()?;
            for (p, v) in &t.0.parents {
                if p.0.storage.version.get() != *v {
                    return Err(Error::Autograd(
                        "a graph tensor was modified after forward".into(),
                    ));
                }
            }
            stack.push((t.clone(), true));
            if stop_at_inputs && stops.contains(&t.id()) {
                continue;
            }
            for (p, _) in t.0.parents.iter().rev() {
                if p.requires_grad() {
                    stack.push((p.clone(), false));
                }
            }
        }
        let mut needed = stops.clone();
        for t in &topo {
            if t.0.parents.iter().any(|(p, _)| needed.contains(&p.id())) {
                needed.insert(t.id());
            }
        }
        // A first-order VJP consumes f64 slices. Keep intermediate cotangents
        // in that format, with the same rounding at every F32 edge and join.
        let mut transient: Option<(usize, Vec<f64>)> = None;
        for t in topo.iter().rev() {
            if stop_at_inputs && stops.contains(&t.id()) {
                continue;
            }
            if !t.0.parents.iter().any(|(p, _)| needed.contains(&p.id())) {
                continue;
            }
            // Parents are visited after all of their consumers. Only requested
            // cotangents must survive this node's VJP for the final result.
            let gradient = if stops.contains(&t.id()) {
                grads.get(&t.id()).cloned()
            } else {
                grads.remove(&t.id())
            };
            if t.0.parents.is_empty() {
                continue;
            }
            let contributions = if create_graph {
                let Some(g) = gradient else {
                    continue;
                };
                if let Some(rule) = &t.0.optional_graph_backward {
                    rule(&g)?
                } else {
                    let rule = t.0.graph_backward.as_ref().ok_or_else(|| {
                        Error::Autograd(
                            "higher-order derivative not registered for this kernel".into(),
                        )
                    })?;
                    rule(&g)?.into_iter().map(Some).collect()
                }
            } else if let (Some(g), Some(rule)) = (&gradient, &t.0.tensor_vjp) {
                rule(&t.0.parents, g)?
            } else {
                let Some(g) = transient
                    .take_if(|(id, _)| *id == t.id())
                    .map(|(_, values)| values)
                    .or_else(|| gradient.map(|g| g.data()))
                else {
                    continue;
                };
                let raw = if let Some(rule) = &t.0.optional_backward {
                    rule.apply(&g)?
                } else {
                    let rule = t.0.backward.as_ref().expect("operation backward");
                    rule(&g)?.into_iter().map(Some).collect()
                };
                if raw.len() != t.0.parents.len() {
                    return Err(Error::Autograd("backward gradient count mismatch".into()));
                }
                raw.into_iter()
                    .zip(&t.0.parents)
                    .map(|(values, (p, _))| {
                        if !p.requires_grad() || !needed.contains(&p.id()) {
                            return Ok(None);
                        }
                        let Some(mut v) = values else { return Ok(None) };
                        let dtype = p.dtype();
                        if !stops.contains(&p.id())
                            && matches!(dtype, DType::F32 | DType::F64)
                            && transient.as_ref().is_none_or(|(id, _)| *id == p.id())
                            && !grads.contains_key(&p.id())
                        {
                            if v.len() != p.numel() {
                                return Err(Error::InvalidShape(
                                    "backward gradient length mismatch".into(),
                                ));
                            }
                            if let Some((_, dst)) = &mut transient {
                                if dtype == DType::F32 {
                                    for (a, b) in dst.iter_mut().zip(v) {
                                        *a = f64::from(*a as f32 + b as f32);
                                    }
                                } else {
                                    for (a, b) in dst.iter_mut().zip(v) {
                                        *a += b;
                                    }
                                }
                            } else {
                                if dtype == DType::F32 {
                                    for x in &mut v {
                                        *x = f64::from(*x as f32);
                                    }
                                }
                                transient = Some((p.id(), v));
                            }
                            Ok(None)
                        } else if dtype == DType::F32
                            && (JoinGradients::LARGE..=JoinGradients::MAX).contains(&v.len())
                        {
                            // Round into independent F32 storage before releasing
                            // the wider scratch. The returned tensor can stay live.
                            let values = v.iter().map(|&x| x as f32).collect();
                            JoinGradients::release(v);
                            Self::from_f32_values(values, p.shape()).map(Some)
                        } else {
                            Self::new_with_dtype(v, p.shape(), dtype).map(Some)
                        }
                    })
                    .collect::<Result<Vec<_>>>()?
            };
            if contributions.len() != t.0.parents.len() {
                return Err(Error::Autograd("backward gradient count mismatch".into()));
            }
            for ((p, _), dp) in t.0.parents.iter().zip(contributions) {
                let Some(dp) = dp else { continue };
                if !p.requires_grad() || !needed.contains(&p.id()) {
                    continue;
                }
                if dp.shape() != p.shape() {
                    return Err(Error::Autograd("backward gradient shape mismatch".into()));
                }
                // Every node's cotangent has that node's dtype, including
                // contributions from a wider mixed-dtype operation. Otherwise a
                // half matmul can receive an F32 seed in its differentiable VJP.
                let dp = dp.to_dtype(p.dtype())?;
                let dp = if create_graph { dp } else { dp.detach() };
                // A slice VJP in another branch may have parked a partial
                // cotangent here before this typed contribution arrived.
                if let Some((_, values)) = transient.take_if(|(id, _)| *id == p.id()) {
                    let old = Self::new_with_dtype(values, p.shape(), p.dtype())?;
                    grads.insert(p.id(), old.add(&dp)?);
                } else if let Some(old) = grads.remove(&p.id()) {
                    grads.insert(p.id(), old.add(&dp)?);
                } else {
                    grads.insert(p.id(), dp);
                }
            }
        }
        inputs
            .iter()
            .map(|input| {
                if !input.requires_grad() {
                    return Err(Error::Autograd(
                        "gradient input does not require gradients".into(),
                    ));
                }
                Ok(grads.get(&input.id()).cloned())
            })
            .collect()
    }
    pub fn jacobian(&self, input: &Tensor, create_graph: bool) -> Result<Tensor> {
        set_grad_enabled(create_graph, || self.jacobian_impl(input, create_graph))
    }
    fn jacobian_impl(&self, input: &Tensor, create_graph: bool) -> Result<Tensor> {
        if self.numel() == 0 || !self.requires_grad() {
            let mut shape = self.shape();
            shape.extend(input.shape());
            return Self::full(&shape, 0.0, input.dtype());
        }
        let mut rows = Vec::new();
        for i in 0..self.numel() {
            let mut seed = vec![0.0; self.numel()];
            seed[i] = 1.0;
            let seed = Self::new_with_dtype(seed, self.shape(), self.dtype())?;
            rows.push(
                self.gradients_with_zeros(std::slice::from_ref(input), Some(&seed), create_graph)?
                    [0]
                .flatten()?,
            );
        }
        let stacked = Self::stack(&rows, 0)?;
        let mut shape = self.shape();
        shape.extend(input.shape());
        stacked.reshape(&shape)
    }
    pub fn hessian(&self, input: &Tensor) -> Result<Tensor> {
        if self.numel() != 1 {
            return Err(Error::Autograd("hessian requires scalar output".into()));
        }
        let grad = self.gradients_with_zeros(std::slice::from_ref(input), None, true)?;
        grad[0].jacobian(input, false)
    }
    pub fn jvp(&self, input: &Tensor, tangent: &Tensor, create_graph: bool) -> Result<Tensor> {
        match self.jvp_matrix_free(input, tangent, create_graph) {
            Err(Error::Autograd(message))
                if message.contains("higher-order derivative not registered") =>
            {
                self.jvp_dense(input, tangent, create_graph)
            }
            result => result,
        }
    }
    /// Jacobian-vector product using the double-backward identity, without an
    /// explicit Jacobian. Requires graph VJPs along the differentiated path.
    pub fn jvp_matrix_free(
        &self,
        input: &Tensor,
        tangent: &Tensor,
        create_graph: bool,
    ) -> Result<Tensor> {
        enable_grad(|| self.jvp_matrix_free_impl(input, tangent, create_graph))
    }
    fn jvp_matrix_free_impl(
        &self,
        input: &Tensor,
        tangent: &Tensor,
        create_graph: bool,
    ) -> Result<Tensor> {
        if tangent.shape() != input.shape() {
            return Err(Error::InvalidShape("JVP tangent shape mismatch".into()));
        }
        if tangent.dtype() != input.dtype() {
            return Err(Error::InvalidArgument(
                "JVP tangent dtype must match input".into(),
            ));
        }
        if !input.requires_grad() {
            return Err(Error::Autograd("JVP input must require gradients".into()));
        }
        if self.numel() == 0 || !self.requires_grad() {
            return Self::full(&self.shape(), 0.0, self.dtype());
        }
        let seed = Self::full(&self.shape(), 0.0, self.dtype())?;
        seed.set_requires_grad(true)?;
        let vjp = self
            .gradients(std::slice::from_ref(input), Some(&seed), true)?
            .remove(0);
        let contraction = vjp.mul(tangent)?.sum()?;
        if !contraction.requires_grad() {
            return Self::full(&self.shape(), 0.0, self.dtype());
        }
        Ok(contraction
            .gradients(&[seed], None, create_graph)?
            .remove(0))
    }
    /// Explicit-Jacobian fallback for kernels that expose only numerical VJPs.
    pub fn jvp_dense(
        &self,
        input: &Tensor,
        tangent: &Tensor,
        create_graph: bool,
    ) -> Result<Tensor> {
        if tangent.shape() != input.shape() || tangent.dtype() != input.dtype() {
            return Err(Error::InvalidShape(
                "JVP tangent shape/dtype mismatch".into(),
            ));
        }
        let jacobian = self.jacobian(input, create_graph)?;
        let multiply = || {
            jacobian
                .reshape(&[self.numel(), input.numel()])?
                .matmul(&tangent.reshape(&[input.numel(), 1])?)?
                .reshape(&self.shape())
        };
        if create_graph {
            enable_grad(multiply)
        } else {
            no_grad(multiply)
        }
    }
    /// Hessian-vector product for a scalar objective, without materializing H.
    pub fn hvp(&self, input: &Tensor, vector: &Tensor, create_graph: bool) -> Result<Tensor> {
        if self.numel() != 1 {
            return Err(Error::Autograd("HVP requires a scalar objective".into()));
        }
        if vector.shape() != input.shape() || vector.dtype() != input.dtype() {
            return Err(Error::InvalidShape(
                "HVP vector shape/dtype mismatch".into(),
            ));
        }
        let gradient = self
            .gradients(std::slice::from_ref(input), None, true)?
            .remove(0);
        if !gradient.requires_grad() {
            return Self::full(&input.shape(), 0.0, input.dtype());
        }
        Ok(gradient
            .gradients(std::slice::from_ref(input), Some(vector), create_graph)?
            .remove(0))
    }
    pub fn full(shape: &[usize], value: f64, dtype: DType) -> Result<Self> {
        Self::new_with_dtype(vec![value; elements(shape)?], shape.to_vec(), dtype)
    }
    pub fn randn(shape: &[usize], dtype: DType, rng: &mut crate::random::Rng) -> Result<Self> {
        let n = elements(shape)?;
        Self::new_with_dtype(
            (0..n).map(|_| rng.normal()).collect(),
            shape.to_vec(),
            dtype,
        )
    }
    pub fn rand(shape: &[usize], dtype: DType, rng: &mut crate::random::Rng) -> Result<Self> {
        let n = elements(shape)?;
        Self::new_with_dtype(
            (0..n).map(|_| rng.uniform()).collect(),
            shape.to_vec(),
            dtype,
        )
    }
    pub fn arange(start: f64, end: f64, step: f64, dtype: DType) -> Result<Self> {
        if !start.is_finite() || !end.is_finite() || !step.is_finite() || step == 0.0 {
            return Err(Error::InvalidArgument(
                "arange needs finite bounds and nonzero step".into(),
            ));
        }
        let n = ((end - start) / step).ceil().max(0.0);
        if n > 10_000_000.0 {
            return Err(Error::InvalidArgument(
                "arange allocation exceeds 10M elements".into(),
            ));
        }
        let n = n as usize;
        Self::new_with_dtype(
            (0..n).map(|i| start + i as f64 * step).collect(),
            vec![n],
            dtype,
        )
    }
    pub fn linspace(start: f64, end: f64, steps: usize, dtype: DType) -> Result<Self> {
        elements(&[steps])?;
        Self::new_with_dtype(
            (0..steps)
                .map(|i| {
                    if steps <= 1 {
                        start
                    } else {
                        start + (end - start) * i as f64 / (steps - 1) as f64
                    }
                })
                .collect(),
            vec![steps],
            dtype,
        )
    }
    pub fn eye(n: usize, dtype: DType) -> Result<Self> {
        let size = elements(&[n, n])?;
        let mut x = vec![0.0; size];
        for i in 0..n {
            x[i * n + i] = 1.0;
        }
        Self::new_with_dtype(x, vec![n, n], dtype)
    }
    pub fn zeros_like(&self) -> Result<Self> {
        Self::full(&self.shape(), 0.0, self.dtype())
    }
    pub fn ones_like(&self) -> Result<Self> {
        Self::full(&self.shape(), 1.0, self.dtype())
    }
    pub fn sum_dim(&self, dim: isize, keepdim: bool) -> Result<Self> {
        self.sum_axis(axis(dim, self.ndim())?, keepdim)
    }
    pub fn mean_dim(&self, dim: isize, keepdim: bool) -> Result<Self> {
        self.mean_axis(axis(dim, self.ndim())?, keepdim)
    }
    pub fn softmax_dim(&self, dim: isize) -> Result<Self> {
        self.softmax(axis(dim, self.ndim().max(1))?)
    }
    pub fn log_softmax_dim(&self, dim: isize) -> Result<Self> {
        self.log_softmax(axis(dim, self.ndim().max(1))?)
    }
    pub fn transpose_dim(&self, a: isize, b: isize) -> Result<Self> {
        self.transpose(axis(a, self.ndim())?, axis(b, self.ndim())?)
    }
    pub fn reshape_infer(&self, dims: &[isize]) -> Result<Self> {
        let mut shape = Vec::new();
        let mut infer = None;
        let mut known = 1usize;
        for (i, &d) in dims.iter().enumerate() {
            if d == -1 {
                if infer.replace(i).is_some() {
                    return Err(Error::InvalidShape(
                        "only one inferred dimension allowed".into(),
                    ));
                }
                shape.push(1);
            } else if d < 0 {
                return Err(Error::InvalidShape("negative dimension".into()));
            } else {
                let d = d as usize;
                known = known
                    .checked_mul(d)
                    .ok_or_else(|| Error::InvalidShape("shape overflow".into()))?;
                shape.push(d);
            }
        }
        if let Some(i) = infer {
            if known == 0 || !self.numel().is_multiple_of(known) {
                return Err(Error::InvalidShape(
                    "ambiguous or indivisible inferred shape".into(),
                ));
            }
            shape[i] = self.numel() / known;
        }
        self.reshape(&shape)
    }
    pub fn unsqueeze(&self, dim: isize) -> Result<Self> {
        let a = axis(dim, self.ndim() + 1)?;
        let mut shape = self.shape();
        shape.insert(a, 1);
        let mut layout = self.strides();
        let stride = if a >= self.ndim() {
            1
        } else if self.numel() == 0 {
            self.0.strides[a].saturating_mul(self.0.shape[a])
        } else {
            self.0.strides[a] * self.0.shape[a]
        };
        layout.insert(a, stride);
        let old = self.shape();
        self.alias_operation(shape, layout, self.0.offset, |g| Ok(vec![g.to_vec()]))
            .map(|out| out.with_graph_backward(move |g| Ok(vec![g.reshape(&old)?])))
    }
    pub fn squeeze(&self, dim: Option<isize>) -> Result<Self> {
        let mut shape = self.shape();
        let mut layout = self.strides();
        if let Some(d) = dim {
            let a = axis(d, self.ndim())?;
            if shape[a] == 1 {
                shape.remove(a);
                layout.remove(a);
            }
        } else {
            for i in (0..shape.len()).rev() {
                if shape[i] == 1 {
                    shape.remove(i);
                    layout.remove(i);
                }
            }
        }
        let old = self.shape();
        self.alias_operation(shape, layout, self.0.offset, |g| Ok(vec![g.to_vec()]))
            .map(|out| out.with_graph_backward(move |g| Ok(vec![g.reshape(&old)?])))
    }
    pub fn expand(&self, shape: &[usize]) -> Result<Self> {
        if shape.len() < self.ndim() || broadcast_shape(&self.shape(), shape)? != shape {
            return Err(Error::InvalidShape("invalid expand shape".into()));
        }
        let shift = shape.len() - self.ndim();
        let mut layout = vec![0; shape.len()];
        for j in 0..self.ndim() {
            layout[j + shift] = if self.0.shape[j] == 1 {
                0
            } else {
                self.0.strides[j]
            };
        }
        let expanded = shape.to_vec();
        let input = self.shape();
        let size = self.numel();
        let old = self.shape();
        self.alias_operation(shape.to_vec(), layout, self.0.offset, move |g| {
            let mut dx = vec![0.0; size];
            let indices = BinaryIndices::new(&expanded, &input, g.len());
            for (i, &v) in g.iter().enumerate() {
                dx[indices.at(i)] += v;
            }
            Ok(vec![dx])
        })
        .map(|out| out.with_graph_backward(move |g| Ok(vec![g.unbroadcast(&old)?])))
    }
    pub fn select(&self, dim: isize, index: isize) -> Result<Self> {
        let a = axis(dim, self.ndim())?;
        let n = self.0.shape[a];
        let index = if index < 0 {
            n.checked_sub(index.unsigned_abs())
        } else {
            Some(index as usize)
        };
        let Some(index) = index.filter(|&i| i < n) else {
            return Err(Error::InvalidArgument("select index out of range".into()));
        };
        self.narrow(a, index, 1)?.squeeze(Some(a as isize))
    }
    pub fn split(&self, split_size: usize, dim: isize) -> Result<Vec<Self>> {
        if split_size == 0 {
            return Err(Error::InvalidArgument("split size must be positive".into()));
        }
        let a = axis(dim, self.ndim())?;
        let n = self.0.shape[a];
        if n == 0 {
            return Ok(vec![self.narrow(a, 0, 0)?]);
        }
        elements(&[n.div_ceil(split_size)])?;
        (0..n)
            .step_by(split_size)
            .map(|s| self.narrow(a, s, split_size.min(n - s)))
            .collect()
    }
    pub fn chunk(&self, chunks: usize, dim: isize) -> Result<Vec<Self>> {
        if chunks == 0 {
            return Err(Error::InvalidArgument("chunks must be positive".into()));
        }
        let a = axis(dim, self.ndim())?;
        if self.0.shape[a] == 0 {
            elements(&[chunks])?;
            return (0..chunks).map(|_| self.narrow(a, 0, 0)).collect();
        }
        self.split(self.0.shape[a].div_ceil(chunks), dim)
    }
    pub fn index_select(&self, dim: isize, indices: &[usize]) -> Result<Self> {
        let a = axis(dim, self.ndim())?;
        if a == 0 {
            return self.gather_rows(indices);
        }
        let mut shape = self.shape();
        let old = shape[a];
        if indices.iter().any(|&i| i >= old) {
            return Err(Error::InvalidArgument(
                "index_select index out of range".into(),
            ));
        }
        shape[a] = indices.len();
        if elements(&shape)? == 0 {
            return self.take_map(Vec::new(), shape);
        }
        let inner: usize = shape[a + 1..].iter().product();
        let outer: usize = shape[..a].iter().product();
        let mut map = Vec::new();
        for o in 0..outer {
            for &i in indices {
                for j in 0..inner {
                    map.push((o * old + i) * inner + j);
                }
            }
        }
        self.take_map(map, shape)
    }
    pub(crate) fn take_map(&self, map: Vec<usize>, shape: Vec<usize>) -> Result<Self> {
        self.take_map_with_f32(map, shape, std::convert::identity)
    }
    pub(crate) fn take_map_with_f32(
        &self,
        map: Vec<usize>,
        shape: Vec<usize>,
        f32_value: impl Fn(f32) -> f32,
    ) -> Result<Self> {
        fn read<T: Copy>(
            input: &Tensor,
            source: &[T],
            map: &[usize],
            value: impl Fn(T) -> T,
        ) -> Vec<T> {
            if map.is_empty() {
                return Vec::new();
            }
            if input.is_contiguous() {
                let values = &source[input.0.offset..];
                return map.iter().map(|&i| value(values[i])).collect();
            }
            map.iter()
                .map(|&i| value(source[input.physical_index(i)]))
                .collect()
        }
        let size = self.numel();
        let storage = self.0.storage.data.borrow();
        let buffer = match &*storage {
            Buffer::I64(v) => Buffer::I64(read(self, v, &map, std::convert::identity)),
            Buffer::Bool(v) => Buffer::Bool(read(self, v, &map, std::convert::identity)),
            Buffer::F64(v) => Buffer::F64(read(self, v, &map, std::convert::identity)),
            Buffer::F32(v) => Buffer::F32(read(self, v, &map, f32_value)),
            Buffer::F16(v) => Buffer::F16(read(self, v, &map, std::convert::identity)),
            Buffer::BF16(v) => Buffer::BF16(read(self, v, &map, std::convert::identity)),
        };
        drop(storage);
        let out = Self::from_buffer(buffer, shape)?;
        if !is_grad_enabled() || !self.requires_grad() {
            return Ok(out);
        }
        let map = Rc::new(map);
        let graph_map = Rc::clone(&map);
        let original = self.shape();
        Ok(out
            .with_backward(vec![self.clone()], move |g| {
                let mut dx = vec![0.0; size];
                for (&i, &v) in map.iter().zip(g) {
                    dx[i] += v;
                }
                Ok(vec![dx])
            })
            .with_graph_backward(move |g| Ok(vec![Self::scatter_flat(g, &graph_map, &original)?])))
    }
    pub(super) fn scatter_flat(source: &Self, map: &[usize], shape: &[usize]) -> Result<Self> {
        let n = elements(shape)?;
        if map.len() != source.numel() || map.iter().any(|&i| i >= n) {
            return Err(Error::InvalidShape("scatter map shape mismatch".into()));
        }
        let mut data = vec![0.0; n];
        for (&i, v) in map.iter().zip(source.data()) {
            data[i] += v;
        }
        let back_map = map.to_vec();
        let graph_map = map.to_vec();
        let input_shape = source.shape();
        Self::operation_with_graph(
            data,
            shape.to_vec(),
            vec![source.clone()],
            move |g| Ok(vec![back_map.iter().map(|&i| g[i]).collect()]),
            move |g| Ok(vec![g.take_map(graph_map.clone(), input_shape.clone())?]),
        )
    }
    /// Scatter-add with repeated indices. Index and source shapes must agree.
    pub fn scatter_add(&self, dim: isize, index: &Self, source: &Self) -> Result<Self> {
        let a = axis(dim, self.ndim())?;
        let shape = index.shape();
        if shape != source.shape()
            || shape.len() != self.ndim()
            || source.dtype() != self.dtype()
            || shape
                .iter()
                .enumerate()
                .any(|(i, &d)| i != a && d > self.0.shape[i])
        {
            return Err(Error::InvalidShape(
                "scatter_add dimensions or dtypes disagree".into(),
            ));
        }
        let idx = index.data_i64()?;
        let os = strides(&shape);
        let dst = strides(&self.shape());
        let mut map = Vec::with_capacity(idx.len());
        for (linear, &v) in idx.iter().enumerate() {
            let v = usize::try_from(v)
                .ok()
                .filter(|&v| v < self.0.shape[a])
                .ok_or_else(|| Error::InvalidArgument("scatter_add index out of range".into()))?;
            let mut at = v * dst[a];
            for d in 0..shape.len() {
                if d != a {
                    at += (linear / os[d] % shape[d]) * dst[d];
                }
            }
            map.push(at);
        }
        if self.dtype() == DType::I64 {
            let mut out = self.data_i64()?;
            for (&i, v) in map.iter().zip(source.data_i64()?) {
                out[i] = out[i].wrapping_add(v);
            }
            return Self::from_i64(out, self.shape());
        }
        if !self.dtype().is_floating() {
            return Err(Error::InvalidArgument(
                "scatter_add supports floating and I64 tensors".into(),
            ));
        }
        self.add(&Self::scatter_flat(source, &map, &self.shape())?)
    }
    /// Positive-stride slicing. Negative bounds count from the end.
    pub fn slice(
        &self,
        dim: isize,
        start: Option<isize>,
        end: Option<isize>,
        step: usize,
    ) -> Result<Self> {
        if step == 0 {
            return Err(Error::InvalidArgument("slice step must be positive".into()));
        }
        let a = axis(dim, self.ndim())?;
        let n = self.0.shape[a];
        let bound = |v: isize| {
            if v < 0 {
                n.saturating_sub(v.unsigned_abs())
            } else {
                (v as usize).min(n)
            }
        };
        let start = start.map_or(0, bound);
        let end = end.map_or(n, bound);
        let len = end.saturating_sub(start).div_ceil(step);
        let mut shape = self.shape();
        shape[a] = len;
        let empty = elements(&shape)? == 0;
        let mut layout = self.strides();
        layout[a] = if empty {
            layout[a].saturating_mul(step)
        } else {
            layout[a]
                .checked_mul(step)
                .ok_or_else(|| Error::InvalidShape("slice stride overflow".into()))?
        };
        let outer: usize = if empty {
            0
        } else {
            shape[..a].iter().product()
        };
        let inner: usize = if empty {
            0
        } else {
            shape[a + 1..].iter().product()
        };
        let old = self.0.shape[a];
        let offsets = move || {
            (0..outer).flat_map(move |o| {
                (0..len).flat_map(move |i| {
                    (0..inner).map(move |j| (o * old + start + i * step) * inner + j)
                })
            })
        };
        let original = self.shape();
        let size = self.numel();
        let offset = if empty {
            self.0.offset
        } else {
            start
                .checked_mul(self.0.strides[a])
                .and_then(|d| self.0.offset.checked_add(d))
                .ok_or_else(|| Error::InvalidShape("slice offset overflow".into()))?
        };
        self.alias_operation(shape, layout, offset, move |g| {
            let mut dx = vec![0.0; size];
            for (i, &v) in offsets().zip(g) {
                dx[i] += v;
            }
            Ok(vec![dx])
        })
        .map(|out| {
            out.with_graph_backward(move |g| {
                let map: Vec<_> = offsets().collect();
                Ok(vec![Self::scatter_flat(g, &map, &original)?])
            })
        })
    }
    pub fn gather(&self, dim: isize, indices: &Tensor) -> Result<Self> {
        let a = axis(dim, self.ndim())?;
        let shape = indices.shape();
        if shape.len() != self.ndim()
            || shape
                .iter()
                .enumerate()
                .any(|(i, &d)| i != a && d > self.0.shape[i])
        {
            return Err(Error::InvalidShape(
                "gather index dimensions disagree".into(),
            ));
        }
        let idx = indices.data_i64()?;
        let os = strides(&shape);
        let src = strides(&self.shape());
        let mut map = Vec::with_capacity(idx.len());
        for (linear, &index) in idx.iter().enumerate() {
            let index = usize::try_from(index)
                .ok()
                .filter(|&index| index < self.0.shape[a])
                .ok_or_else(|| Error::InvalidArgument("gather index out of range".into()))?;
            let mut at = index * src[a];
            for d in 0..shape.len() {
                if d != a {
                    at += (linear / os[d] % shape[d]) * src[d];
                }
            }
            map.push(at);
        }
        self.take_map(map, shape)
    }
    pub fn sin(&self) -> Result<Self> {
        let x = self.clone();
        self.unary("tensor::sin", f64::sin, |x, _| x.cos())
            .map(|out| out.with_graph_backward(move |g| Ok(vec![g.mul(&x.cos()?)?])))
    }
    pub fn cos(&self) -> Result<Self> {
        let x = self.clone();
        self.unary("tensor::cos", f64::cos, |x, _| -x.sin())
            .map(|out| out.with_graph_backward(move |g| Ok(vec![g.mul(&x.sin()?)?.neg()?])))
    }
    pub fn log1p(&self) -> Result<Self> {
        let x = self.clone();
        self.unary("tensor::log1p", f64::ln_1p, |x, _| 1.0 / (1.0 + x))
            .map(|out| out.with_graph_backward(move |g| Ok(vec![g.div(&x.add_scalar(1.0)?)?])))
    }
    pub fn expm1(&self) -> Result<Self> {
        let x = self.clone();
        self.unary("tensor::expm1", f64::exp_m1, |x, _| x.exp())
            .map(|out| out.with_graph_backward(move |g| Ok(vec![g.mul(&x.exp()?)?])))
    }
    pub fn erf(&self) -> Result<Self> {
        let x = self.clone();
        self.unary("tensor::erf", super::erf, |x, _| {
            2.0 / std::f64::consts::PI.sqrt() * (-x * x).exp()
        })
        .map(|out| {
            out.with_graph_backward(move |g| {
                Ok(vec![
                    g.mul(&x.square()?.neg()?.exp()?)?
                        .scale(2.0 / std::f64::consts::PI.sqrt())?,
                ])
            })
        })
    }
    pub fn reciprocal(&self) -> Result<Self> {
        self.powf(-1.0)
    }
    pub fn rsqrt(&self) -> Result<Self> {
        self.powf(-0.5)
    }
    pub fn square(&self) -> Result<Self> {
        self.mul(self)
    }
    pub fn softplus(&self, beta: f64, threshold: f64) -> Result<Self> {
        if beta <= 0.0 || !beta.is_finite() || !threshold.is_finite() {
            return Err(Error::InvalidArgument(
                "softplus needs positive beta and finite threshold".into(),
            ));
        }
        let input = self.clone();
        self.unary(
            "tensor::softplus",
            |x| {
                let z = beta * x;
                if z > threshold {
                    x
                } else if z > 0. {
                    // A custom threshold may be above the overflow point of exp.
                    x + (-z).exp().ln_1p() / beta
                } else {
                    z.exp().ln_1p() / beta
                }
            },
            move |x, _| {
                if beta * x > threshold {
                    1.0
                } else {
                    super::activation::sigmoid(beta * x)
                }
            },
        )
        .map(|out| {
            out.with_graph_backward(move |g| {
                // Compare in the same precision as forward, without rounding
                // the threshold or beta*x to the input dtype first.
                let linear = Self::from_bool(
                    input
                        .data()
                        .into_iter()
                        .map(|x| beta * x > threshold)
                        .collect(),
                    input.shape(),
                )?;
                let slope = Self::where_cond(
                    &linear,
                    &Self::full(&[], 1.0, input.dtype())?,
                    &input.scale(beta)?.sigmoid()?,
                )?;
                Ok(vec![g.mul(&slope)?])
            })
        })
    }
    pub fn leaky_relu(&self, slope: f64) -> Result<Self> {
        let positive =
            Self::from_bool(self.data().iter().map(|&x| x > 0.).collect(), self.shape())?;
        self.unary(
            "tensor::leaky_relu",
            |x| if x >= 0.0 { x } else { slope * x },
            move |x, _| if x > 0.0 { 1.0 } else { slope },
        )
        .map(|out| {
            out.with_graph_backward(move |g| {
                Ok(vec![Self::where_cond(&positive, g, &g.scale(slope)?)?])
            })
        })
    }
    pub fn elu(&self, alpha: f64) -> Result<Self> {
        let input = self.clone();
        let negative = Self::from_bool(
            self.data().iter().map(|&x| x < 0. || x.is_nan()).collect(),
            self.shape(),
        )?;
        let base_slopes = Self::new_with_dtype(
            self.data()
                .iter()
                .map(|&x| if x > 0. { 1. } else { alpha })
                .collect(),
            self.shape(),
            DType::F64,
        )?;
        self.unary(
            "tensor::elu",
            |x| if x >= 0.0 { x } else { alpha * x.exp_m1() },
            move |x, _| if x > 0.0 { 1.0 } else { alpha * x.exp() },
        )
        .map(|out| {
            out.with_graph_backward(move |g| {
                // Keep tiny alpha/negative-tail slopes until after multiplication
                // by the incoming gradient, matching the numeric F64 rule.
                let work = input.to_dtype(DType::F64)?;
                let safe = Self::where_cond(&negative, &work, &work.zeros_like()?)?;
                let derivative =
                    Self::where_cond(&negative, &safe.exp()?.scale(alpha)?, &base_slopes)?;
                Ok(vec![
                    g.to_dtype(DType::F64)?
                        .mul(&derivative)?
                        .to_dtype(g.dtype())?,
                ])
            })
        })
    }
    pub fn clamp(&self, min: f64, max: f64) -> Result<Self> {
        if min.is_nan() || max.is_nan() {
            return Err(Error::InvalidArgument("invalid clamp bounds".into()));
        }
        let mask = Self::new_with_dtype(
            self.data()
                .iter()
                .map(|&x| f64::from(x >= min && x <= max))
                .collect(),
            self.shape(),
            self.dtype(),
        )?;
        self.unary(
            "tensor::clamp",
            |x| if x.is_nan() { x } else { x.max(min).min(max) },
            move |x, _| if x >= min && x <= max { 1.0 } else { 0.0 },
        )
        .map(|out| out.with_graph_backward(move |g| Ok(vec![g.mul(&mask)?])))
    }
    pub fn sign(&self) -> Result<Self> {
        match self.dtype() {
            DType::Bool => Ok(self.copy()),
            DType::I64 => Tensor::from_i64(
                self.data_i64()?.into_iter().map(i64::signum).collect(),
                self.shape(),
            ),
            _ => self.unary(
                "tensor::sign",
                |x| {
                    if x > 0. {
                        1.
                    } else if x < 0. {
                        -1.
                    } else {
                        0.
                    }
                },
                |_, _| 0.,
            ),
        }
    }
    pub fn floor(&self) -> Result<Self> {
        self.unary("tensor::floor", f64::floor, |_, _| 0.0)
    }
    pub fn ceil(&self) -> Result<Self> {
        self.unary("tensor::ceil", f64::ceil, |_, _| 0.0)
    }
    pub fn round(&self) -> Result<Self> {
        self.unary("tensor::round", f64::round_ties_even, |_, _| 0.0)
    }
    fn compare(&self, other: &Self, op: u8) -> Result<Self> {
        let shape = broadcast_shape(&self.shape(), &other.shape())?;
        let am = broadcast_map(&shape, &self.shape());
        let bm = broadcast_map(&shape, &other.shape());
        if !self.dtype().is_floating() && !other.dtype().is_floating() {
            let a = if self.dtype() == DType::I64 {
                self.data_i64()?
            } else {
                self.data_bool()?.into_iter().map(i64::from).collect()
            };
            let b = if other.dtype() == DType::I64 {
                other.data_i64()?
            } else {
                other.data_bool()?.into_iter().map(i64::from).collect()
            };
            return Self::from_bool(
                am.iter()
                    .zip(&bm)
                    .map(|(&i, &j)| match op {
                        0 => a[i] == b[j],
                        1 => a[i] != b[j],
                        2 => a[i] < b[j],
                        3 => a[i] <= b[j],
                        4 => a[i] > b[j],
                        _ => a[i] >= b[j],
                    })
                    .collect(),
                shape,
            );
        }
        let a = self.data();
        let b = other.data();
        Self::from_bool(
            am.iter()
                .zip(bm)
                .map(|(&i, j)| match op {
                    0 => a[i] == b[j],
                    1 => a[i] != b[j],
                    2 => a[i] < b[j],
                    3 => a[i] <= b[j],
                    4 => a[i] > b[j],
                    _ => a[i] >= b[j],
                })
                .collect(),
            shape,
        )
    }
    pub fn eq_tensor(&self, other: &Self) -> Result<Self> {
        self.compare(other, 0)
    }
    pub fn ne_tensor(&self, other: &Self) -> Result<Self> {
        self.compare(other, 1)
    }
    pub fn lt(&self, other: &Self) -> Result<Self> {
        self.compare(other, 2)
    }
    pub fn le(&self, other: &Self) -> Result<Self> {
        self.compare(other, 3)
    }
    pub fn gt(&self, other: &Self) -> Result<Self> {
        self.compare(other, 4)
    }
    pub fn ge(&self, other: &Self) -> Result<Self> {
        self.compare(other, 5)
    }
    pub fn isfinite(&self) -> Result<Self> {
        Self::from_bool(
            self.data().iter().map(|x| x.is_finite()).collect(),
            self.shape(),
        )
    }
    pub fn where_cond(condition: &Self, a: &Self, b: &Self) -> Result<Self> {
        if condition.dtype() != DType::Bool {
            return Err(Error::InvalidArgument(
                "where condition must be Bool".into(),
            ));
        }
        let shape = broadcast_shape(
            &broadcast_shape(&a.shape(), &b.shape())?,
            &condition.shape(),
        )?;
        let am = broadcast_map(&shape, &a.shape());
        let bm = broadcast_map(&shape, &b.shape());
        let cm = broadcast_map(&shape, &condition.shape());
        let c = condition.data_bool()?;
        let dtype = a.dtype().promote(b.dtype());
        if !dtype.is_floating() {
            let av = if a.dtype() == DType::I64 {
                a.data_i64()?
            } else {
                a.data_bool()?.into_iter().map(i64::from).collect()
            };
            let bv = if b.dtype() == DType::I64 {
                b.data_i64()?
            } else {
                b.data_bool()?.into_iter().map(i64::from).collect()
            };
            let out: Vec<i64> = am
                .iter()
                .zip(&bm)
                .zip(&cm)
                .map(|((&i, &j), &k)| if c[k] { av[i] } else { bv[j] })
                .collect();
            return if dtype == DType::I64 {
                Self::from_i64(out, shape)
            } else {
                Self::from_bool(out.iter().map(|&v| v != 0).collect(), shape)
            };
        }
        let av = a.data();
        let bv = b.data();
        let raw = if matches!(dtype, DType::F16 | DType::BF16) {
            let av = a.to_dtype(dtype)?.half_bits(dtype)?;
            let bv = b.to_dtype(dtype)?.half_bits(dtype)?;
            Some(
                am.iter()
                    .zip(&bm)
                    .zip(&cm)
                    .map(|((&i, &j), &k)| if c[k] { av[i] } else { bv[j] })
                    .collect(),
            )
        } else {
            None
        };
        let data = am
            .iter()
            .zip(&bm)
            .zip(&cm)
            .map(|((&i, &j), &k)| if c[k] { av[i] } else { bv[j] })
            .collect();
        let na = a.numel();
        let nb = b.numel();
        let saved_condition = condition.detach().copy();
        let a_shape = a.shape();
        let b_shape = b.shape();
        let a_dtype = a.dtype();
        let b_dtype = b.dtype();
        Self::operation(data, shape, vec![a.clone(), b.clone()], move |g| {
            let mut da = vec![0.0; na];
            let mut db = vec![0.0; nb];
            for (((&i, &j), &k), &v) in am.iter().zip(&bm).zip(&cm).zip(g) {
                if c[k] {
                    da[i] += v;
                } else {
                    db[j] += v;
                }
            }
            Ok(vec![da, db])
        })
        .map(|out| {
            out.with_graph_backward(move |g| {
                let zero = g.zeros_like()?;
                let da = if a_dtype.is_floating() {
                    Self::where_cond(&saved_condition, g, &zero)?
                        .unbroadcast(&a_shape)?
                        .to_dtype(a_dtype)?
                } else {
                    Self::full(&a_shape, 0., a_dtype)?
                };
                let db = if b_dtype.is_floating() {
                    Self::where_cond(&saved_condition, &zero, g)?
                        .unbroadcast(&b_shape)?
                        .to_dtype(b_dtype)?
                } else {
                    Self::full(&b_shape, 0., b_dtype)?
                };
                Ok(vec![da, db])
            })
            .with_preserved_half_storage(raw)
        })
    }
    pub fn masked_fill(&self, mask: &Self, value: f64) -> Result<Self> {
        Self::where_cond(mask, &Self::full(&[], value, self.dtype())?, self)
    }
    pub fn masked_select(&self, mask: &Self) -> Result<Self> {
        let shape = broadcast_shape(&self.shape(), &mask.shape())?;
        let expanded = self.expand(&shape)?;
        let masks = mask.expand(&shape)?.data_bool()?;
        let map: Vec<_> = masks
            .iter()
            .enumerate()
            .filter_map(|(i, &b)| b.then_some(i))
            .collect();
        let n = map.len();
        expanded.take_map(map, vec![n])
    }
    pub fn var_dim(&self, dim: isize, correction: usize, keepdim: bool) -> Result<Self> {
        self.var_dims(&[dim], correction, keepdim)
    }
    pub fn std_dim(&self, dim: isize, correction: usize, keepdim: bool) -> Result<Self> {
        self.std_dims(&[dim], correction, keepdim)
    }
    pub fn logsumexp(&self, dim: isize, keepdim: bool) -> Result<Self> {
        let a = axis(dim, self.ndim())?;
        if self.0.shape[a] == 0 {
            let mut shape = self.shape();
            if keepdim {
                shape[a] = 1;
            } else {
                shape.remove(a);
            }
            let n = elements(&shape)?;
            return Self::operation(
                vec![f64::NEG_INFINITY; n],
                shape,
                vec![self.clone()],
                |_| Ok(vec![vec![]]),
            );
        }
        let max = self.amax(dim, true)?.detach();
        let safe_max =
            Self::where_cond(&max.isfinite()?, &max, &Self::full(&[], 0.0, self.dtype())?)?;
        let result = self
            .sub(&safe_max)?
            .exp()?
            .sum_axis(a, true)?
            .log()?
            .add(&safe_max)?;
        if keepdim {
            Ok(result)
        } else {
            result.squeeze(Some(a as isize))
        }
    }
    fn extremum(&self, dim: isize, keepdim: bool, maximum: bool) -> Result<Self> {
        if !self.dtype().is_floating() {
            let values = self.topk(1, dim, maximum)?.0;
            return if keepdim {
                Ok(values)
            } else {
                values.squeeze(Some(dim))
            };
        }
        let a = axis(dim, self.ndim())?;
        let shape = self.shape();
        let d = shape[a];
        if d == 0 {
            return Err(Error::InvalidShape(
                "min/max requires nonempty reduction dimension".into(),
            ));
        }
        let outer: usize = if self.numel() == 0 {
            0
        } else {
            shape[..a].iter().product()
        };
        let inner: usize = if self.numel() == 0 {
            0
        } else {
            shape[a + 1..].iter().product()
        };
        let data = self.data();
        let mut values = vec![0.0; outer * inner];
        let mut counts = vec![0; outer * inner];
        for o in 0..outer {
            for j in 0..inner {
                let at = o * inner + j;
                let mut best = if maximum {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
                for k in 0..d {
                    let v = data[(o * d + k) * inner + j];
                    if v.is_nan() || (if maximum { v > best } else { v < best }) {
                        best = v;
                    }
                }
                values[at] = best;
                counts[at] = (0..d)
                    .filter(|&k| data[(o * d + k) * inner + j] == best)
                    .count();
            }
        }
        let saved = values.clone();
        let mut graph_weights = vec![0.0; data.len()];
        for o in 0..outer {
            for j in 0..inner {
                let at = o * inner + j;
                for k in 0..d {
                    let i = (o * d + k) * inner + j;
                    if saved[at].is_nan() {
                        graph_weights[i] = f64::NAN;
                    } else if data[i] == saved[at] {
                        graph_weights[i] = 1.0 / counts[at] as f64;
                    }
                }
            }
        }
        let graph_shape = self.shape();
        let graph_map: Vec<_> = (0..self.numel())
            .map(|i| (i / (d * inner)) * inner + i % inner)
            .collect();
        let mut outshape = shape;
        if keepdim {
            outshape[a] = 1;
        } else {
            outshape.remove(a);
        }
        Self::operation(values, outshape, vec![self.clone()], move |g| {
            let mut dx = vec![0.0; data.len()];
            for o in 0..outer {
                for j in 0..inner {
                    let at = o * inner + j;
                    for k in 0..d {
                        let i = (o * d + k) * inner + j;
                        if saved[at].is_nan() {
                            dx[i] = f64::NAN;
                        } else if data[i] == saved[at] {
                            dx[i] = g[at] / counts[at] as f64;
                        }
                    }
                }
            }
            Ok(vec![dx])
        })
        .map(|out| {
            out.with_graph_backward(move |g| {
                Ok(vec![
                    g.flatten()?
                        .take_map(graph_map.clone(), graph_shape.clone())?
                        .mul(&Self::new_with_dtype(
                            graph_weights.clone(),
                            graph_shape.clone(),
                            g.dtype(),
                        )?)?,
                ])
            })
        })
    }
    pub fn amax(&self, dim: isize, keepdim: bool) -> Result<Self> {
        self.extremum(dim, keepdim, true)
    }
    pub fn amin(&self, dim: isize, keepdim: bool) -> Result<Self> {
        self.extremum(dim, keepdim, false)
    }
    pub fn cumsum(&self, dim: isize) -> Result<Self> {
        if self.ndim() == 0 && (dim == 0 || dim == -1) {
            return if self.dtype() == DType::Bool {
                self.to_dtype(DType::I64)
            } else {
                Ok(self.copy())
            };
        }
        let a = axis(dim, self.ndim())?;
        if self.numel() == 0 {
            return if self.dtype() == DType::Bool {
                self.to_dtype(DType::I64)
            } else {
                Ok(self.copy())
            };
        }
        let s = self.shape();
        let d = s[a];
        let inner: usize = s[a + 1..].iter().product();
        if !self.dtype().is_floating() {
            let mut out = if self.dtype() == DType::I64 {
                self.data_i64()?
            } else {
                self.data_bool()?.into_iter().map(i64::from).collect()
            };
            for block in out.chunks_exact_mut(d * inner) {
                accumulate_rows(block, inner, i64::wrapping_add);
            }
            return Self::from_i64(out, s);
        }
        let mut out = self.data();
        fn accumulate_rows<T: Copy>(block: &mut [T], inner: usize, add: impl Fn(T, T) -> T) {
            if inner == 1 {
                for i in 1..block.len() {
                    block[i] = add(block[i], block[i - 1]);
                }
                return;
            }
            let mut rows = block.chunks_exact_mut(inner);
            let Some(mut previous) = rows.next() else {
                return;
            };
            for row in rows {
                for (x, &p) in row.iter_mut().zip(previous.iter()) {
                    *x = add(*x, p);
                }
                previous = row;
            }
        }
        for block in out.chunks_exact_mut(d * inner) {
            accumulate_rows(block, inner, |a, b| a + b);
        }
        let n = self.numel();
        Self::operation(out, s, vec![self.clone()], move |g| {
            let mut dx = g.to_vec();
            for block in dx.chunks_exact_mut(d * inner) {
                if inner == 1 {
                    for i in (0..d - 1).rev() {
                        block[i] += block[i + 1];
                    }
                } else {
                    let mut rows = block.rchunks_exact_mut(inner);
                    let mut next = rows.next().expect("nonempty scan");
                    for row in rows {
                        for (x, &p) in row.iter_mut().zip(next.iter()) {
                            *x += p;
                        }
                        next = row;
                    }
                }
            }
            debug_assert_eq!(dx.len(), n);
            Ok(vec![dx])
        })
        .map(|out| {
            out.with_graph_backward(move |g| {
                Ok(vec![
                    g.flip(&[a as isize])?
                        .cumsum(a as isize)?
                        .flip(&[a as isize])?,
                ])
            })
        })
    }
    pub fn norm(&self, p: f64, dim: isize, keepdim: bool) -> Result<Self> {
        if p <= 0.0 || !p.is_finite() {
            return Err(Error::InvalidArgument(
                "norm requires finite positive p".into(),
            ));
        }
        if self.data().iter().all(|v| v.is_finite()) {
            return crate::linalg::vector_norm(self, p, dim, keepdim);
        }
        self.unary(
            "tensor::norm",
            |x| x.abs().powf(p),
            move |x, _| {
                if x == 0.0 {
                    0.0
                } else {
                    p * x.abs().powf(p - 1.0) * x.signum()
                }
            },
        )?
        .sum_dim(dim, keepdim)?
        .unary(
            "tensor::norm",
            |x| x.powf(1.0 / p),
            move |x, _| {
                if x == 0.0 {
                    0.0
                } else {
                    x.powf(1.0 / p - 1.0) / p
                }
            },
        )
    }
    pub fn topk(&self, k: usize, dim: isize, largest: bool) -> Result<(Self, Self)> {
        let a = axis(dim, self.ndim())?;
        let mut shape = self.shape();
        let d = shape[a];
        if k > d {
            return Err(Error::InvalidArgument("topk k exceeds dimension".into()));
        }
        let (map, indices) = self.topk_indices(k, a, largest);
        shape[a] = k;
        Ok((
            self.take_map(map, shape.clone())?,
            Self::from_i64(indices, shape)?,
        ))
    }
    /// Einstein contraction with implicit/explicit output, ellipsis and diagonals.
    /// Reference implementation, limited to 20M contraction combinations.
    pub fn einsum(equation: &str, inputs: &[Tensor]) -> Result<Self> {
        super::extensions::einsum(equation, inputs)
    }
}
