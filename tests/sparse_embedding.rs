use xiyiml::{
    DType, Result, Tensor,
    nn::Module,
    random::Rng,
    sparse::{RowSparseGradient, SparseAdam, SparseAdamConfig, SparseEmbedding},
};

#[test]
fn inference_does_not_register_sparse_updates_and_dtype_state_tracks_migration() -> Result<()> {
    let embedding = table()?;
    let optimizer = optimizer(&embedding)?;
    optimizer.zero_grad();
    let out = xiyiml::no_grad(|| embedding.lookup(&[4]))?;
    assert!(!out.requires_grad());
    let row = embedding.row(4)?;
    row.set_grad(vec![1.; 3])?;
    assert!(embedding.sparse_grad()?.is_none());
    row.zero_grad();
    embedding.to_dtype(DType::F32)?;
    assert_eq!(optimizer.state_dict().dtype, DType::F32);
    let destination = table()?;
    destination.to_dtype(DType::F32)?;
    let mut restored = SparseAdam::new(&destination, 0.1)?;
    restored.load_state_dict(&optimizer.state_dict())?;
    Ok(())
}

#[test]
fn clearing_after_forward_and_repeated_backward_track_actual_row_accumulation() -> Result<()> {
    let embedding = table()?;
    let mut optimizer = optimizer(&embedding)?;
    let loss = embedding.lookup(&[2, 3, 2])?.square()?.sum()?;
    optimizer.zero_grad();
    loss.backward()?;
    let first = embedding
        .sparse_grad()?
        .expect("actual backward registers touched rows");
    assert_eq!(first.rows(), [2, 3]);
    optimizer.zero_grad();
    assert!(embedding.sparse_grad()?.is_none());
    loss.backward()?;
    let second = embedding
        .sparse_grad()?
        .expect("old graph can register rows after clearing");
    assert_eq!(first.rows(), second.rows());
    assert_eq!(first.values().data(), second.values().data());
    let before = embedding.row(2)?.data();
    optimizer.step()?;
    assert_ne!(embedding.row(2)?.data(), before);
    assert_eq!(optimizer.allocated_rows(), 2);
    Ok(())
}

#[test]
fn functional_derivatives_do_not_register_optimizer_rows_or_retain_the_table() -> Result<()> {
    let embedding = table()?;
    let row = embedding.row(2)?;
    let objective = embedding.lookup(&[2, 3, 2])?.square()?.sum()?;
    row.set_grad(vec![7.; 3])?;
    for create_graph in [false, true] {
        let gradients = objective.gradients(std::slice::from_ref(&row), None, create_graph)?;
        assert!(gradients[0].data().iter().all(|v| v.is_finite()));
        assert!(embedding.sparse_grad()?.is_none());
        assert_eq!(row.grad(), Some(vec![7.; 3]));
    }
    row.zero_grad();
    let surviving_row = {
        let temporary = table()?;
        temporary.row(1)?
    };
    surviving_row.square()?.sum()?.backward()?;
    assert!(surviving_row.grad().is_some());
    Ok(())
}

#[test]
fn empty_and_padding_only_backward_survive_clear_after_forward() -> Result<()> {
    for indices in [vec![], vec![0, 0]] {
        let embedding = table()?;
        let mut optimizer = optimizer(&embedding)?;
        let objective = embedding.lookup(&indices)?.square()?.sum()?;
        optimizer.zero_grad();
        objective.backward()?;
        let grad = embedding.sparse_grad()?.expect("empty gradient is defined");
        assert!(grad.rows().is_empty());
        optimizer.step()?;
        assert_eq!(optimizer.state_dict().step, 1);
        assert_eq!(optimizer.allocated_rows(), 0);
        assert!(embedding.row(0)?.grad().is_none());
    }
    Ok(())
}

fn fixture(name: &str) -> Vec<f64> {
    include_str!("fixtures/sparse_cpu.tsv")
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{name}\t")))
        .unwrap_or_else(|| panic!("missing {name}"))
        .split(',')
        .map(|v| v.parse().unwrap())
        .collect()
}
fn close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!(
            (a - b).abs() < 2e-12 * (1. + b.abs()),
            "index{i}: {a} vs {b}"
        );
    }
}
fn table() -> Result<SparseEmbedding> {
    let embedding = SparseEmbedding::new(8, 3, &mut Rng::new(7))?.padding_idx(0)?;
    for row in 0..8 {
        embedding.row(row)?.assign(
            &(0..3)
                .map(|j| (row * 3 + j) as f64 * 0.1 - 0.7)
                .collect::<Vec<_>>(),
        )?;
    }
    Ok(embedding)
}
fn optimizer(table: &SparseEmbedding) -> Result<SparseAdam> {
    SparseAdam::with_config(
        table,
        SparseAdamConfig {
            learning_rate: 0.03,
            beta1: 0.8,
            beta2: 0.95,
            epsilon: 1e-5,
            maximize: false,
        },
    )
}

#[test]
fn row_sparse_embedding_adam_matches_pytorch_with_duplicates_padding_and_empty_batches()
-> Result<()> {
    let table = table()?;
    let mut optimizer = optimizer(&table)?;
    let batches = [
        vec![1, 3, 1],
        vec![4, 3],
        vec![],
        vec![0, 0],
        vec![7, 1, 7, 2],
    ];
    for (step, indices) in batches.iter().enumerate() {
        optimizer.zero_grad();
        let output = table.lookup(indices)?;
        output
            .square()?
            .sum()?
            .scale(1. + step as f64 * 0.1)?
            .backward()?;
        let gradient = table
            .sparse_grad()?
            .expect("backward defines sparse gradient");
        close(
            &gradient.to_dense()?.data(),
            &fixture(&format!("embedding.step{step}.gradient")),
        );
        optimizer.step()?;
        close(
            &table.to_dense()?.data(),
            &fixture(&format!("embedding.step{step}.weights")),
        );
        assert!(table.row(5)?.grad().is_none());
    }
    let state = optimizer.state_dict();
    assert_eq!(state.step as f64, fixture("embedding.step")[0]);
    assert_eq!(state.rows.len(), 5);
    let mut first = vec![0.; 24];
    let mut second = vec![0.; 24];
    for (row, moments) in state.rows {
        first[row * 3..row * 3 + 3].copy_from_slice(&moments.first);
        second[row * 3..row * 3 + 3].copy_from_slice(&moments.second);
    }
    close(&first, &fixture("embedding.first_moments"));
    close(&second, &fixture("embedding.second_moments"));
    Ok(())
}

#[test]
fn optimizer_state_restores_exact_continuation_and_invalid_steps_are_atomic() -> Result<()> {
    let first = table()?;
    let mut original = optimizer(&first)?;
    original.zero_grad();
    first.lookup(&[1, 2, 1])?.square()?.sum()?.backward()?;
    original.step()?;
    let restored = table()?;
    restored.load_state_dict(&first.state_dict())?;
    let mut resumed = optimizer(&restored)?;
    resumed.load_state_dict(&original.state_dict())?;
    for rows in [vec![3, 2], vec![1, 1, 6]] {
        original.zero_grad();
        resumed.zero_grad();
        first.lookup(&rows)?.square()?.sum()?.backward()?;
        restored.lookup(&rows)?.square()?.sum()?.backward()?;
        original.step()?;
        resumed.step()?;
        assert_eq!(first.to_dense()?.data(), restored.to_dense()?.data());
        assert_eq!(original.state_dict(), resumed.state_dict());
    }
    let before = original.state_dict();
    let weights = first.to_dense()?.data();
    let invalid = RowSparseGradient::new(
        vec![1, 2],
        Tensor::new(vec![0.1, 0.2, 0.3, f64::NAN, 0., 0.], vec![2, 3])?,
        [8, 3],
    )?;
    assert!(original.step_with_gradient(&invalid).is_err());
    assert_eq!(before, original.state_dict());
    assert_eq!(weights, first.to_dense()?.data());
    let mut state = before.clone();
    state.rows.get_mut(&1).unwrap().second[0] = -1.;
    assert!(original.load_state_dict(&state).is_err());
    assert_eq!(before, original.state_dict());
    Ok(())
}

#[test]
fn sparse_state_and_gradients_scale_with_touched_rows_instead_of_vocabulary() -> Result<()> {
    let embedding = SparseEmbedding::new(10_000, 4, &mut Rng::new(1))?;
    let mut optimizer = SparseAdam::new(&embedding, 0.01)?;
    optimizer.zero_grad();
    embedding.lookup(&[3, 7, 3, 9999])?.sum()?.backward()?;
    let gradient = embedding.sparse_grad()?.unwrap();
    assert_eq!(gradient.rows(), [3, 7, 9999]);
    assert_eq!(gradient.values().numel(), 12);
    assert!(embedding.row(0)?.grad().is_none());
    optimizer.step()?;
    assert_eq!(optimizer.allocated_rows(), 3);
    optimizer.zero_grad();
    assert!(embedding.sparse_grad()?.is_none());
    Ok(())
}

#[test]
fn external_row_gradients_coalesce_and_f32_overflow_is_rejected_before_commit() -> Result<()> {
    let embedding = SparseEmbedding::new_with_dtype(4, 2, DType::F32, &mut Rng::new(0))?;
    let mut optimizer = SparseAdam::new(&embedding, 0.0)?;
    let gradient = RowSparseGradient::new(
        vec![2, 1, 2],
        Tensor::new_with_dtype(vec![1., 2., 3., 4., 5., 6.], vec![3, 2], DType::F32)?,
        [4, 2],
    )?;
    let coalesced = gradient.coalesce()?;
    assert_eq!(coalesced.rows(), [1, 2]);
    assert_eq!(coalesced.values().data(), [3., 4., 6., 8.]);
    optimizer.step_with_gradient(&gradient)?;
    assert_eq!(optimizer.allocated_rows(), 2);
    optimizer.set_learning_rate(f64::MAX)?;
    let before = optimizer.state_dict();
    let weights = embedding.to_dense()?.data();
    assert!(optimizer.step_with_gradient(&gradient).is_err());
    assert_eq!(optimizer.state_dict(), before);
    assert_eq!(embedding.to_dense()?.data(), weights);
    let state = optimizer.state_dict();
    assert!(
        SparseAdam::with_config(
            &embedding,
            SparseAdamConfig {
                beta1: 1.0,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert_eq!(optimizer.state_dict(), state);
    Ok(())
}

#[test]
fn sparse_embedding_shapes_and_second_derivatives_are_differentiable() -> Result<()> {
    let embedding = table()?;
    let indices = Tensor::from_i64(vec![2, 3, 2, 0], vec![2, 2])?;
    let out = embedding.forward(&indices)?;
    assert_eq!(out.shape(), [2, 2, 3]);
    let row = embedding.row(2)?;
    let hessian = out.square()?.sum()?.hessian(&row)?;
    assert_eq!(hessian.shape(), [3, 3]);
    close(&hessian.data(), &[4., 0., 0., 0., 4., 0., 0., 0., 4.]);
    assert!(embedding.lookup(&[8]).is_err());
    assert!(
        embedding
            .forward(&Tensor::from_i64(vec![-1], vec![1])?)
            .is_err()
    );
    Ok(())
}
