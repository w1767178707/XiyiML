//! XiyiML CPU framework for standalone offline projects.
#![forbid(unsafe_code)]

// The standalone SDK includes the ANN modules at its root. Keep the same
// import path for SNN code shared with the multi-crate workspace.
extern crate self as xiyiml_cpu_ann;

#[path = "foundation.rs"]
mod foundation;
pub use foundation::*;

include!("ann_modules.rs");
pub mod snn;
pub mod datasets;

// flex_callback! resolves FlexTensor from its defining crate in both layouts.
#[doc(hidden)]
pub use snn::flex;
