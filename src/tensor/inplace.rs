use super::*;

impl Node {
    fn copy_history(&mut self, from: &Self) {
        self.requires_grad.set(from.requires_grad.get());
        self.parents.clone_from(&from.parents);
        self.backward.clone_from(&from.backward);
        self.graph_backward.clone_from(&from.graph_backward);
        self.tensor_vjp.clone_from(&from.tensor_vjp);
        self.optional_backward.clone_from(&from.optional_backward);
        self.optional_graph_backward
            .clone_from(&from.optional_graph_backward);
    }
}

impl Tensor {
    pub(crate) fn map_contiguous_inplace(&mut self, mut f: impl FnMut(f64) -> f64) -> bool {
        if is_grad_enabled() && self.requires_grad() {
            return false;
        }
        let Some(range) = self.contiguous_range() else {
            return false;
        };
        let mut storage = self.0.storage.data.borrow_mut();
        match &mut *storage {
            Buffer::F64(v) => v[range].iter_mut().for_each(|v| *v = f(*v)),
            Buffer::F32(v) => v[range]
                .iter_mut()
                .for_each(|v| *v = f(f64::from(*v)) as f32),
            Buffer::F16(v) => v[range]
                .iter_mut()
                .for_each(|v| *v = half::encode(f(half::decode(*v, false)), false)),
            Buffer::BF16(v) => v[range]
                .iter_mut()
                .for_each(|v| *v = half::encode(f(half::decode(*v, true)), true)),
            _ => return false,
        }
        self.0.storage.version.set(self.version().wrapping_add(1));
        true
    }

    pub(super) fn check_output_version(&self) -> Result<()> {
        if self
            .0
            .saved_output_version
            .is_some_and(|v| v != self.version())
        {
            return Err(Error::Autograd(
                "in-place result changed after forward".into(),
            ));
        }
        Ok(())
    }

    /// Commit an equal-shape, equal-dtype kernel result into the original storage.
    /// Tracked execution preserves the old input and its history for both VJPs.
    pub(crate) fn inplace_update(
        &mut self,
        kernel: impl FnOnce(&Tensor) -> Result<Tensor>,
    ) -> Result<()> {
        let target = self.detach();
        target.validate_assignment(self.numel())?;
        if !is_grad_enabled() || !self.requires_grad() {
            let result = kernel(self)?;
            if result.requires_grad() && is_grad_enabled() {
                return Err(Error::Autograd(
                    "in-place updates cannot promote a destination to require gradients".into(),
                ));
            }
            return target.assign_tensor(&result);
        }
        if self.is_leaf() {
            return Err(Error::Autograd(
                "cannot modify a trainable leaf in place".into(),
            ));
        }
        // One storage reference belongs to the detached write target above.
        if Rc::strong_count(&self.0.storage) != 2 || Rc::get_mut(&mut self.0).is_none() {
            return Err(Error::Autograd(
                "in-place training needs an unaliased non-leaf; use copy() for a shared tensor or view".into(),
            ));
        }
        self.check_output_version()?;
        let mut history = target.copy();
        Rc::get_mut(&mut history.0)
            .expect("fresh history")
            .copy_history(&self.0);
        let result = kernel(&history)?;
        if !result.requires_grad() {
            return Err(Error::Autograd(
                "in-place kernel discarded gradient history".into(),
            ));
        }
        target.assign_tensor(&result)?;
        let version = self.version();
        let node = Rc::get_mut(&mut self.0).expect("exclusive destination");
        node.copy_history(&result.0);
        node.saved_output_version = Some(version);
        Ok(())
    }
}
