use xiyiml::{
    Result,
    nn::{Linear, ModuleExt, Relu, Sequential},
    random::Rng,
};

fn main() -> Result<()> {
    let mut rng = Rng::new(12);
    let encoder = Sequential::new()
        .add_named("projection", Linear::new(8, 16, true, &mut rng)?)?
        .add_named("activation", Relu)?;
    let model = Sequential::new()
        .add_named("encoder", encoder)?
        .add_named("head", Linear::new(16, 2, true, &mut rng)?)?;
    model.get_submodule("encoder")?.requires_grad_(false)?;
    for row in model.module_summary()? {
        let name = if row.path.is_empty() {
            "<model>"
        } else {
            &row.path
        };
        println!(
            "{name:24} {:>4} trainable / {:>4} parameters",
            row.parameters.trainable_elements, row.parameters.elements
        );
    }
    assert_eq!(model.parameter_summary()?.trainable_elements, 34);
    Ok(())
}
