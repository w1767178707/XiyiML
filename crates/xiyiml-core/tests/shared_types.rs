use xiyiml_core::{
    Result,
    dtype::{DType, half},
    random::Rng,
};

#[test]
fn half_encodings_round_trip_and_share_the_promotion_policy() {
    for bfloat in [false, true] {
        for bits in 0..=u16::MAX {
            let value = half::decode(bits, bfloat);
            if !value.is_nan() {
                assert_eq!(half::encode(value, bfloat), bits);
            }
        }
    }
    assert_eq!(DType::F16.promote(DType::BF16), DType::F32);
    assert_eq!(DType::I64.promote(DType::Bool), DType::I64);
}

#[test]
fn restoring_random_state_preserves_the_cached_normal() -> Result<()> {
    let mut source = Rng::new(42);
    let _ = source.normal();
    let state = source.snapshot();
    let mut restored = Rng::new(1);
    restored.restore(&state)?;
    for _ in 0..4 {
        assert_eq!(source.normal().to_bits(), restored.normal().to_bits());
    }
    Ok(())
}
