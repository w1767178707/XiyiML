use super::{HhConfig, SpikingCell, StatefulNeuron};
use crate::{DType, Error, Result, Tensor, func::FunctionalState};

/// Observable returned at the end of each current frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HhReadout {
    /// Upward threshold crossings with the cell's chosen surrogate derivative.
    Spikes,
    /// Post-step membrane potential in mV, differentiated through the solver.
    Voltage,
}

/// HH cell for `SpikingLayer::sequence` or `SpikingLayer::rate`.
///
/// The three shared parameters scale the configured Na, K and leak conductances
/// by exp(log_gains). A zero base conductance stays disabled. In voltage mode
/// the rate layer averages the membrane potential over the input frames.
#[derive(Debug)]
pub struct TrainableHh {
    cell: StatefulNeuron<HhConfig, 4>,
    readout: HhReadout,
    log_gains: Tensor,
}

impl TrainableHh {
    /// Construct a fresh layer at exactly the cell's configured conductances.
    pub fn new(
        cell: StatefulNeuron<HhConfig, 4>,
        readout: HhReadout,
        dtype: DType,
    ) -> Result<Self> {
        if !matches!(dtype, DType::F32 | DType::F64) {
            return Err(Error::InvalidArgument(
                "HH training requires F32 or F64".into(),
            ));
        }
        let log_gains = Tensor::full(&[3], 0., dtype)?;
        log_gains.set_requires_grad(true)?;
        Ok(Self {
            cell,
            readout,
            log_gains,
        })
    }

    pub fn cell(&self) -> &StatefulNeuron<HhConfig, 4> {
        &self.cell
    }

    pub fn readout(&self) -> HhReadout {
        self.readout
    }

    pub fn log_gains(&self) -> &Tensor {
        &self.log_gains
    }
}

impl SpikingCell for TrainableHh {
    fn forward_sequence(
        &self,
        input: &Tensor,
        state: Option<&FunctionalState<'_>>,
    ) -> Result<Tensor> {
        let gains = match state {
            Some(s) => s.get("log_gains")?,
            None => self.log_gains(),
        };
        self.cell.hh_readout(input, gains, self.readout)
    }

    fn cell_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("log_gains".into(), self.log_gains.clone())]
    }
}
