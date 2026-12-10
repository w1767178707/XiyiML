//! Tensor storage types and arithmetic promotion.
pub mod half;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    F16,
    BF16,
    F32,
    F64,
    I64,
    Bool,
}

impl DType {
    pub fn is_floating(self) -> bool {
        matches!(self, Self::F16 | Self::BF16 | Self::F32 | Self::F64)
    }
    pub fn element_size(self) -> usize {
        match self {
            Self::F16 | Self::BF16 => 2,
            Self::F32 => 4,
            Self::F64 | Self::I64 => 8,
            Self::Bool => 1,
        }
    }
    pub fn promote(self, other: Self) -> Self {
        if self == Self::F64 || other == Self::F64 {
            Self::F64
        } else if self == Self::F32
            || other == Self::F32
            || matches!(
                (self, other),
                (Self::F16, Self::BF16) | (Self::BF16, Self::F16)
            )
        {
            Self::F32
        } else if self == Self::BF16 || other == Self::BF16 {
            Self::BF16
        } else if self == Self::F16 || other == Self::F16 {
            Self::F16
        } else if self == Self::I64 || other == Self::I64 {
            Self::I64
        } else {
            Self::Bool
        }
    }
}
