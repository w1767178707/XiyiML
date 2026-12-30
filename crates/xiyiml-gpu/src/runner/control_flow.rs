use super::*;
use crate::control_flow::{DeviceMasked, DeviceRouted, Edited, Routed};

impl ModelRunner<'_> {
    /// Repeatedly edit the current states, then run the bound F32 graph.
    /// The decision closure runs once per reached state, outside GPU capture.
    /// Return `None` to finish, or one [LoopEdit] per graph input to continue.
    /// The graph must accept the edited shapes and return one tensor per state.
    /// Only executed steps are saved. Backpropagation includes the edits, but
    /// not the decision rule. Avoid mutating resident states in the callbacks.
    pub fn eager_while_vjp(
        &self,
        initial: &[&GpuTensor],
        limit: Option<usize>,
        decide: impl FnMut(usize, &[GpuTensor]) -> Result<Option<Vec<LoopEdit>>>,
        seeds: impl FnOnce(&[GpuTensor]) -> Result<Vec<GpuTensor>>,
    ) -> Result<(GraphGradients, usize)> {
        let Backend::Gpu(model) = &self.0 else {
            return Err(invalid("expected an F32 GPU binding"));
        };
        model.loop_gradients(initial, Edited(limit, decide, seeds))
    }

    /// F64 variant of [Self::eager_while_vjp].
    pub fn eager_while_vjp_f64(
        &self,
        initial: &[&GpuTensor64],
        limit: Option<usize>,
        decide: impl FnMut(usize, &[GpuTensor64]) -> Result<Option<Vec<LoopEdit>>>,
        seeds: impl FnOnce(&[GpuTensor64]) -> Result<Vec<GpuTensor64>>,
    ) -> Result<(GraphGradients<GpuTensor64>, usize)> {
        self.double_graph()?
            .loop_gradients(initial, Edited(limit, decide, seeds))
    }

    /// Run an F32 graph with a changing number of loop states. The decision
    /// runs outside capture. Return `None` to stop or a [LoopRoute] for this
    /// step. The graph's own input and output counts remain fixed. Gradient
    /// seeds correspond to the final state and input gradients to the initial
    /// state. Unused initial states may have no gradient.
    pub fn routed_while_vjp(
        &self,
        initial: &[&GpuTensor],
        limit: Option<usize>,
        decide: impl FnMut(usize, &[GpuTensor]) -> Result<Option<LoopRoute>>,
        seeds: impl FnOnce(&[GpuTensor]) -> Result<Vec<GpuTensor>>,
    ) -> Result<(GraphGradients, usize)> {
        let Backend::Gpu(model) = &self.0 else {
            return Err(invalid("expected an F32 GPU binding"));
        };
        model.loop_gradients(initial, Routed(limit, decide, seeds))
    }

    /// F64 version of [Self::routed_while_vjp].
    pub fn routed_while_vjp_f64(
        &self,
        initial: &[&GpuTensor64],
        limit: Option<usize>,
        decide: impl FnMut(usize, &[GpuTensor64]) -> Result<Option<LoopRoute<GpuTensor64>>>,
        seeds: impl FnOnce(&[GpuTensor64]) -> Result<Vec<GpuTensor64>>,
    ) -> Result<(GraphGradients<GpuTensor64>, usize)> {
        self.double_graph()?
            .loop_gradients(initial, Routed(limit, decide, seeds))
    }

    /// Route, edit and differentiate F32 states using a device stop predicate.
    /// Shapes and slot indices must be traceable, including speculative steps.
    /// Use [LoopRoute::select] for device-dependent values without a host read.
    /// See [DeviceLoop] for recording policy and termination requirements.
    pub fn device_routed_while_vjp(
        &self,
        initial: &[&GpuTensor],
        schedule: impl Into<DeviceLoop>,
        condition: impl FnMut(usize, &[GpuTensor]) -> Result<GpuTensor>,
        route: impl FnMut(usize, &[GpuTensor]) -> Result<LoopRoute>,
        seeds: impl FnMut(&[GpuTensor]) -> Result<Vec<GpuTensor>>,
    ) -> Result<(GraphGradients, usize)> {
        let Backend::Gpu(model) = &self.0 else {
            return Err(invalid("expected an F32 GPU binding"));
        };
        model.loop_gradients(
            initial,
            DeviceRouted(schedule.into(), condition, route, seeds),
        )
    }

    /// F64 version of [Self::device_routed_while_vjp].
    pub fn device_routed_while_vjp_f64(
        &self,
        initial: &[&GpuTensor64],
        schedule: impl Into<DeviceLoop>,
        condition: impl FnMut(usize, &[GpuTensor64]) -> Result<GpuTensor64>,
        route: impl FnMut(usize, &[GpuTensor64]) -> Result<LoopRoute<GpuTensor64>>,
        seeds: impl FnMut(&[GpuTensor64]) -> Result<Vec<GpuTensor64>>,
    ) -> Result<(GraphGradients<GpuTensor64>, usize)> {
        self.double_graph()?.loop_gradients(
            initial,
            DeviceRouted(schedule.into(), condition, route, seeds),
        )
    }

    /// Differentiate a bound F32 graph with independent lane termination.
    /// See [Gpu::device_masked_while] for mask and scheduling rules.
    /// The score test is discrete. Finished lanes propagate the identity
    /// gradient through saved states and supply zero seeds to model outputs.
    pub fn device_masked_while_vjp(
        &self,
        initial: &[&GpuTensor],
        schedule: impl Into<DeviceLoop>,
        scores: impl FnMut(usize, &[GpuTensor]) -> Result<GpuTensor>,
        seeds: impl FnMut(&[GpuTensor]) -> Result<Vec<GpuTensor>>,
    ) -> Result<(GraphGradients, usize)> {
        let Backend::Gpu(model) = &self.0 else {
            return Err(invalid("expected an F32 GPU binding"));
        };
        model.loop_gradients(initial, DeviceMasked(schedule.into(), scores, seeds))
    }

    /// F64 version of [Self::device_masked_while_vjp].
    pub fn device_masked_while_vjp_f64(
        &self,
        initial: &[&GpuTensor64],
        schedule: impl Into<DeviceLoop>,
        scores: impl FnMut(usize, &[GpuTensor64]) -> Result<GpuTensor64>,
        seeds: impl FnMut(&[GpuTensor64]) -> Result<Vec<GpuTensor64>>,
    ) -> Result<(GraphGradients<GpuTensor64>, usize)> {
        self.double_graph()?
            .loop_gradients(initial, DeviceMasked(schedule.into(), scores, seeds))
    }
}
