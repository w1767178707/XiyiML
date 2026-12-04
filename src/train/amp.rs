//! Optional mixed precision for the minibatch trainer.
use crate::{
    DType, Error, Result,
    amp::{AutocastConfig, GradScaler, GradScalerState},
    checkpoint::TrainingMetadata,
};

/// Versioned checkpoint extension used by the trainer, including autocast policy.
pub const TRAINER_AMP_KEY: &str = "neuroforge.trainer_amp.v1";

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

/// Serializable state at an effective-batch boundary. This records the policy
/// even for BF16 training without a scaler. It does not record in-flight gradients.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainerAmpState {
    pub autocast: AutocastConfig,
    pub scaler: Option<GradScalerState>,
}
impl TrainerAmpState {
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        crate::amp::autocast(self.autocast, || Ok(()))?;
        let mut bytes = b"NFTAMP01".to_vec();
        bytes.push(u8::from(self.autocast.enabled));
        bytes.push(match self.autocast.dtype {
            DType::F16 => 0,
            DType::BF16 => 1,
            _ => return Err(invalid("trainer autocast requires F16 or BF16")),
        });
        bytes.push(u8::from(self.scaler.is_some()));
        if let Some(state) = &self.scaler {
            let mut scaler = GradScaler::new(state.config.clone())?;
            scaler.load_state_dict(state)?;
            bytes.extend(scaler.to_bytes()?);
        }
        Ok(bytes)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 11
            || &bytes[..8] != b"NFTAMP01"
            || bytes[8] > 1
            || bytes[9] > 1
            || bytes[10] > 1
            || bytes.len() != if bytes[10] == 1 { 76 } else { 11 }
        {
            return Err(invalid("invalid trainer AMP checkpoint state"));
        }
        Ok(Self {
            autocast: AutocastConfig {
                enabled: bytes[8] == 1,
                dtype: if bytes[9] == 0 {
                    DType::F16
                } else {
                    DType::BF16
                },
            },
            scaler: if bytes[10] == 1 {
                Some(GradScaler::from_bytes(&bytes[11..])?.state_dict()?)
            } else {
                None
            },
        })
    }
    pub fn from_metadata(metadata: &TrainingMetadata) -> Result<Option<Self>> {
        metadata
            .extra
            .get(TRAINER_AMP_KEY)
            .map(|bytes| Self::from_bytes(bytes))
            .transpose()
    }
    pub(crate) fn validate_pair(current: Option<&Self>, historical: Option<&Self>) -> Result<()> {
        match (current, historical) {
            (None, None) => Ok(()),
            (Some(current), Some(saved))
                if current.autocast == saved.autocast
                    && current.scaler.as_ref().map(|s| &s.config)
                        == saved.scaler.as_ref().map(|s| &s.config) =>
            {
                Ok(())
            }
            _ => Err(invalid(
                "historical best AMP policy or scaler configuration differs",
            )),
        }
    }
}

/// Forward/loss autocast and an optional caller-owned loss scaler. CPU BF16
/// commonly uses no scaler; F16 can use one. Trainable master weights stay F32.
/// Restore this from checkpoint metadata together with progress and scheduler.
#[derive(Debug)]
pub struct TrainerAmp<'a> {
    pub autocast: AutocastConfig,
    pub scaler: Option<&'a mut GradScaler>,
}
impl<'a> TrainerAmp<'a> {
    pub fn new(autocast: AutocastConfig, scaler: Option<&'a mut GradScaler>) -> Self {
        Self { autocast, scaler }
    }
    pub fn bf16() -> Self {
        Self::new(AutocastConfig::default(), None)
    }
    pub fn state_dict(&self) -> Result<TrainerAmpState> {
        let state = TrainerAmpState {
            autocast: self.autocast,
            scaler: self.scaler.as_ref().map(|s| s.state_dict()).transpose()?,
        };
        state.to_bytes()?;
        Ok(state)
    }
    /// Validate before changing either field. Scaler presence is structural;
    /// its configuration and growth tracker are restored from the checkpoint.
    pub fn load_state_dict(&mut self, state: &TrainerAmpState) -> Result<()> {
        state.to_bytes()?;
        self.state_dict()?;
        if self.scaler.is_some() != state.scaler.is_some() {
            return Err(invalid(
                "trainer AMP scaler presence differs from checkpoint",
            ));
        }
        if let (Some(target), Some(saved)) = (&mut self.scaler, &state.scaler) {
            target.load_state_dict(saved)?;
        }
        self.autocast = state.autocast;
        Ok(())
    }
    /// A missing extension is rejected: use no AMP for an older non-AMP run,
    /// or explicitly start a new training policy rather than silently resetting it.
    pub fn load_metadata(&mut self, metadata: &TrainingMetadata) -> Result<()> {
        let state = TrainerAmpState::from_metadata(metadata)?
            .ok_or_else(|| invalid("checkpoint has no trainer AMP state"))?;
        self.load_state_dict(&state)
    }
    pub(super) fn iteration_scaler(&self) -> Result<Option<GradScaler>> {
        // Work on an independent boundary snapshot. A failing objective,
        // clipping rule or scheduler cannot strand the caller's scaler mid-cycle.
        self.scaler
            .as_ref()
            .map(|s| GradScaler::from_bytes(&s.to_bytes()?))
            .transpose()
    }
}

pub(super) fn validate_historical(
    current: Option<&TrainerAmp<'_>>,
    metadata: &TrainingMetadata,
) -> Result<Option<TrainerAmpState>> {
    let saved = TrainerAmpState::from_metadata(metadata)?;
    let current = current.map(TrainerAmp::state_dict).transpose()?;
    TrainerAmpState::validate_pair(current.as_ref(), saved.as_ref())?;
    Ok(saved)
}
