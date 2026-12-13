use super::super::{LayerStats, bytes, invalid, overflow};
use crate::{
    Result, Tensor,
    nn::{Module, StepMode},
    snn::{
        self, DiscreteNeuron, ExtendedLif, Model, Neuron, SpikingCell, SpikingLayer, Srm,
        StatefulNeuron,
    },
};
use std::any::Any;

pub(super) type Run<'a> = Box<dyn Fn(&Tensor) -> Result<(Tensor, State)> + 'a>;

pub(super) struct State {
    pub spikes: Tensor,
    pub voltage: Tensor,
    width: u64,
    substeps: usize,
}
impl State {
    pub fn count(&self, x: &Tensor) -> Result<LayerStats> {
        LayerStats::neuron_counts(&self.spikes, bytes(x), self.width, self.substeps)
    }
}

trait Observable: SpikingCell + 'static {
    fn emits_spikes(&self) -> bool {
        true
    }
    fn scan_observed(&self, x: &Tensor, single: bool) -> Result<State>;
}

macro_rules! advance {
    ($cell:expr, $x:expr, $single:expr, $state:ident) => {
        if $single {
            let y = $cell.single_step($x)?;
            (
                y.unsqueeze(0)?,
                $cell
                    .$state()
                    .ok_or_else(|| invalid("missing neuron state"))?,
            )
        } else {
            $cell.multi_step_with_state($x, None)?
        }
    };
}

impl Observable for Neuron {
    fn scan_observed(&self, x: &Tensor, single: bool) -> Result<State> {
        let (spikes, voltage) = advance!(self, x, single, voltage);
        Ok(State {
            spikes,
            width: voltage.dtype().element_size() as u64,
            voltage,
            substeps: 1,
        })
    }
}
impl Observable for ExtendedLif {
    fn emits_spikes(&self) -> bool {
        self.k().is_some()
    }
    fn scan_observed(&self, x: &Tensor, single: bool) -> Result<State> {
        let (spikes, voltage) = advance!(self, x, single, voltage);
        Ok(State {
            spikes,
            width: voltage.dtype().element_size() as u64,
            voltage,
            substeps: 1,
        })
    }
}
impl<const N: usize> Observable for DiscreteNeuron<N> {
    fn emits_spikes(&self) -> bool {
        DiscreteNeuron::emits_spikes(self)
    }
    fn scan_observed(&self, x: &Tensor, single: bool) -> Result<State> {
        let (spikes, state) = advance!(self, x, single, state);
        Ok(State {
            spikes,
            width: state.iter().map(|t| t.dtype().element_size() as u64).sum(),
            voltage: state[0].clone(),
            substeps: 1,
        })
    }
}
impl<M: Model<N>, const N: usize> Observable for StatefulNeuron<M, N> {
    fn scan_observed(&self, x: &Tensor, single: bool) -> Result<State> {
        if !single && M::CHANNELS > 1 && x.ndim() < 3 {
            return Err(crate::Error::InvalidShape(
                "spiking layer needs an explicit channel axis after batch and time".into(),
            ));
        }
        let (spikes, state) = advance!(self, x, single, state);
        Ok(State {
            spikes,
            width: state.iter().map(|t| t.dtype().element_size() as u64).sum(),
            voltage: state[0].clone(),
            substeps: self.substeps(),
        })
    }
}
impl Observable for Srm {
    fn scan_observed(&self, x: &Tensor, single: bool) -> Result<State> {
        let (spikes, state) = advance!(self, x, single, state);
        let bytes = [&state.inputs, &state.spikes, &state.age, &state.voltage]
            .into_iter()
            .try_fold(0_u64, |sum, t| {
                sum.checked_add(bytes(t)).ok_or_else(overflow)
            })?;
        let width = bytes
            .checked_div(state.voltage.numel() as u64)
            .ok_or_else(overflow)?;
        Ok(State {
            spikes,
            width,
            voltage: state.voltage,
            substeps: 1,
        })
    }
}

fn cell<C: Observable>(layer: &dyn Any) -> Option<Run<'_>> {
    let m = layer.downcast_ref::<SpikingLayer<C>>()?;
    if !m.neuron.emits_spikes() {
        return None;
    }
    let mode = m.step_mode()?;
    Some(Box::new(move |x| {
        if mode != StepMode::Single && (x.ndim() < 2 || x.numel() == 0) {
            return Err(invalid("expected time and batch axes"));
        }
        let input = match mode {
            StepMode::BatchFirst => x.transpose(0, 1)?,
            StepMode::TimeLast => x.movedim(&[-1], &[0])?,
            _ => x.clone(),
        };
        let state = m.neuron.scan_observed(&input, mode == StepMode::Single)?;
        let y = match mode {
            StepMode::Single => state.spikes.squeeze(Some(0))?,
            _ if m.is_rate() => state.spikes.mean_dim(0, false)?,
            StepMode::BatchFirst => state.spikes.transpose(0, 1)?,
            StepMode::TimeLast => state.spikes.movedim(&[0], &[-1])?,
            StepMode::TimeMajor => state.spikes.clone(),
        };
        Ok((y, state))
    }))
}

pub(super) fn find(layer: &dyn Any) -> Option<Run<'_>> {
    macro_rules! continuous {
        ($($model:ident:$count:literal),*) => {$(if let Some(run)=cell::<StatefulNeuron<snn::$model,$count>>(layer) {return Some(run)})*};
    }
    if let Some(run) = cell::<Neuron>(layer) {
        return Some(run);
    }
    continuous!(HhConfig:4,WangBuzsakiConfig:3,MorrisLecarConfig:2,MorrisLecarFullConfig:3,HindmarshRoseConfig:3,AdExConfig:2,IzhikevichConfig:2,IfbConfig:2,ConductanceConfig:3,PifConfig:2);
    cell::<ExtendedLif>(layer)
        .or_else(|| cell::<DiscreteNeuron<1>>(layer))
        .or_else(|| cell::<DiscreteNeuron<2>>(layer))
        .or_else(|| cell::<Srm>(layer))
}
