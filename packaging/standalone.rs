//! XiyiML CPU framework for standalone offline projects.
#![forbid(unsafe_code)]

#[path = "foundation.rs"]
mod foundation;
pub use foundation::*;

include!("ann_modules.rs");
pub mod snn;
pub mod datasets;
