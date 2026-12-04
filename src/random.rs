//! Explicitly seeded, reproducible non-cryptographic randomness.
use crate::{Error, Result};

/// Complete portable state, including Box-Muller's cached normal variate.
#[derive(Clone, Debug, PartialEq)]
pub struct RngState {
    pub state: u64,
    pub spare: Option<f64>,
}

impl RngState {
    pub fn validate(&self) -> Result<()> {
        if self.spare.is_some_and(|value| !value.is_finite()) {
            return Err(Error::InvalidArgument(
                "cached normal variate must be finite".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
    spare: Option<f64>,
}

impl Rng {
    pub fn state_dict(&self) -> RngState {
        RngState {
            state: self.state,
            spare: self.spare,
        }
    }
    pub fn load_state_dict(&mut self, state: &RngState) -> Result<()> {
        state.validate()?;
        self.state = state.state;
        self.spare = state.spare;
        Ok(())
    }
    pub fn snapshot(&self) -> RngState {
        self.state_dict()
    }
    pub fn restore(&mut self, state: &RngState) -> Result<()> {
        self.load_state_dict(state)
    }
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    /// Uniform on [0, 1), with 53 random bits.
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }
    pub fn normal(&mut self) -> f64 {
        if let Some(x) = self.spare.take() {
            return x;
        }
        let r = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        let theta = std::f64::consts::TAU * self.uniform();
        self.spare = Some(r * theta.sin());
        r * theta.cos()
    }
    pub fn index(&mut self, upper: usize) -> Result<usize> {
        if upper == 0 {
            return Err(Error::InvalidArgument(
                "random range must be nonempty".into(),
            ));
        }
        let upper = upper as u64;
        let threshold = upper.wrapping_neg() % upper;
        loop {
            let x = self.next_u64();
            if x >= threshold {
                return Ok((x % upper) as usize);
            }
        }
    }
    pub fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            let j = self.index(i + 1).expect("positive shuffle bound");
            values.swap(i, j);
        }
    }
}
