use super::*;
pub use crate::losses::ClassTargets;
mod common {
    include!("../classes/common.rs");
}
pub use common::*;

const CLASS_SHADER: &str = concat!(
    "enable wgpu_f64;\nalias ClassReal=f64;\n",
    include_str!("../classes.wgsl")
);
const WEIGHT_SHADER: &str = concat!(
    "enable wgpu_f64;\nalias ClassReal=f64;\n",
    include_str!("../weights.wgsl")
);
const MARGIN_SHADER: &str = concat!(
    "enable wgpu_f64;\nalias ClassReal=f64;\n",
    include_str!("../margins.wgsl")
);
