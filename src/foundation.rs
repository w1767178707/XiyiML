//! Backend-independent types used across XiyiML.
#![forbid(unsafe_code)]

pub mod dtype;
pub mod error;
pub mod random;
pub use error::{Error, Result};
