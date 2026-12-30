use xiyiml::{
    DType, Result, Tensor,
    nn::{Embedding, EmbeddingBag, EmbeddingBagMode as Mode, Module, functional as f},
    random::Rng,
    sparse::{SparseAdam, SparseEmbedding},
};

const TABLE: [f64; 8] = [-2., 0., 3., -4., 9., 0.25, 2.5, 1.5];
const DTYPES: [(DType, &str); 2] = [(DType::F64, "64"), (DType::F32, "32")];

fn close(key: &str, values: &[f64], dtype: DType) {
    let row = include_str!("fixtures/embedding_cpu.txt")
        .lines()
        .filter_map(|line| line.split_once('|'))
        .find(|&(name, _)| name == key)
        .unwrap()
        .1;
    let expected = row
        .split(',')
        .map(|s| s.parse::<f64>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(values.len(), expected.len(), "{key}");
    let tol = if dtype == DType::F64 { 1e-12 } else { 1e-6 };
    for (i, (&a, b)) in values.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tol * (1. + b.abs()),
            "{key}[{i}] {a} != {b}"
        );
    }
}

fn ids() -> Result<Tensor> {
    Tensor::from_i32(vec![1, 3, 1, 0, 3, 0], [6])
}
fn table(dtype: DType) -> Result<Tensor> {
    let w = Tensor::new_with_dtype(TABLE.to_vec(), [4, 2], dtype)?;
    w.set_requires_grad(true)?;
    Ok(w)
}

#[test]
fn row_norms_frequency_padding_and_higher_gradients_match_torch() -> Result<()> {
    let input = ids()?.reshape(&[2, 3])?;
    let options = f::EmbeddingOptions {
        padding_idx: Some(-1),
        scale_grad_by_freq: true,
    };
    for (dtype, suffix) in DTYPES {
        for (i, p) in [2., 1., 0., -2., f64::INFINITY, f64::NEG_INFINITY, 0.5]
            .into_iter()
            .enumerate()
        {
            let key = format!("lookup{suffix}.{i}");
            let w = table(dtype)?;
            let y = f::embedding_with_max_norm(&input, &w, options, 1.25, p)?;
            let layer = Embedding::from_pretrained(table(dtype)?, false)?
                .padding_idx(-1)?
                .max_norm(1.25, p)?
                .scale_grad_by_freq(true);
            let z = layer.forward(&input)?;
            assert_eq!(y.shape(), [2, 3, 2]);
            assert_eq!(y.data(), z.data());
            close(&format!("{key}.w"), &w.data(), dtype);
            close(&format!("{key}.out"), &y.data(), dtype);
            for (out, weight) in [(&y, &w), (&z, &layer.weight)] {
                let params = std::slice::from_ref(weight);
                let loss = out.square()?.sum()?;
                let grad = loss.gradients(params, None, true)?.remove(0);
                close(&format!("{key}.grad"), &grad.data(), dtype);
                close(
                    &format!("{key}.hvp"),
                    &grad.sum()?.gradients(params, None, false)?[0].data(),
                    dtype,
                );
                loss.backward()?;
                close(&format!("{key}.grad"), &weight.grad().unwrap(), dtype);
            }
        }
    }
    Ok(())
}

#[test]
fn dense_and_sparse_bags_match_torch_with_empty_bags_offsets_and_sample_gradients() -> Result<()> {
    let ids = ids()?;
    let offsets = Tensor::from_i64(vec![0, 2, 2, 6], [4])?;
    for (dtype, suffix) in DTYPES {
        for (mode, name) in [(Mode::Sum, "sum"), (Mode::Mean, "mean")] {
            for sparse in [false, true] {
                let key = format!("bag{suffix}.{}.{name}", u8::from(sparse));
                let sample = Tensor::new_with_dtype(vec![2., 0.2, -3., 0.5, 7., 1.], [6], dtype)?;
                sample.set_requires_grad(true)?;
                let psw = (mode == Mode::Sum).then_some(&sample);
                if sparse {
                    let t = SparseEmbedding::new_with_dtype(4, 2, dtype, &mut Rng::new(8))?
                        .padding_idx(3)?;
                    for (i, row) in TABLE.as_chunks::<2>().0.iter().enumerate() {
                        t.row(i)?.assign(row)?;
                    }
                    let y = t.forward_bags(&ids, Some(&offsets), psw, mode, true)?;
                    close(&format!("{key}.w"), &t.to_dense()?.data(), dtype);
                    close(&format!("{key}.out"), &y.data(), dtype);
                    y.square()?.sum()?.backward()?;
                    let g = t.sparse_grad()?.unwrap();
                    close(
                        &format!("{key}.rows"),
                        &g.rows().iter().map(|&i| i as f64).collect::<Vec<_>>(),
                        dtype,
                    );
                    close(&format!("{key}.grad"), &g.to_dense()?.data(), dtype);
                    let mut opt = SparseAdam::new(&t, 0.001)?;
                    opt.step()?;
                    assert_eq!(opt.allocated_rows(), 2);
                    assert_eq!(t.row(2)?.data(), [9., 0.25]);
                } else {
                    let w = table(dtype)?;
                    let options = f::EmbeddingBagOptions {
                        mode,
                        padding_idx: Some(-1),
                        include_last_offset: true,
                        scale_grad_by_freq: false,
                    };
                    let y = f::embedding_bag_with_max_norm(
                        &ids,
                        &w,
                        Some(&offsets),
                        psw,
                        options,
                        1.25,
                        1.,
                    )?;
                    close(&format!("{key}.w"), &w.data(), dtype);
                    close(&format!("{key}.out"), &y.data(), dtype);
                    y.square()?.sum()?.backward()?;
                    close(&format!("{key}.grad"), &w.grad().unwrap(), dtype);
                }
                if let Some(v) = psw {
                    close(&format!("{key}.sample"), &v.grad().unwrap(), dtype);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn invalid_inputs_leave_weights_unchanged_and_empty_sparse_gradients_are_defined() -> Result<()> {
    let w = table(DType::F64)?;
    let version = w.version();
    let bad = Tensor::from_i64(vec![1, i64::MAX], [2])?;
    assert!(f::embedding_with_max_norm(&bad, &w, Default::default(), 1., 2.).is_err());
    let offsets = Tensor::from_i64(vec![0, 3, 2], [3])?;
    assert!(
        f::embedding_bag_with_max_norm(
            &ids()?,
            &w,
            Some(&offsets),
            None,
            Default::default(),
            1.,
            2.
        )
        .is_err()
    );
    assert_eq!(w.data(), TABLE);
    assert_eq!(w.version(), version);
    let bag = EmbeddingBag::from_pretrained(w.clone(), Mode::Mean, true)?.padding_idx(-1)?;
    assert_eq!(w.data(), TABLE);
    assert!(!w.requires_grad());
    assert_eq!(
        bag.forward(&Tensor::from_i64(vec![3, 3], [1, 2])?)?.data(),
        [0., 0.]
    );
    let t = SparseEmbedding::new(4, 2, &mut Rng::new(42))?.padding_idx(3)?;
    let empty = Tensor::from_i64(vec![], [0])?;
    let off = Tensor::from_i64(vec![0, 0, 0], [3])?;
    let y = t.forward_bags(&empty, Some(&off), None, Mode::Mean, true)?;
    assert_eq!(y.shape(), [2, 2]);
    y.sum()?.backward()?;
    assert!(t.sparse_grad()?.unwrap().rows().is_empty());
    t.zero_grad();
    assert!(
        t.forward_bags(&ids()?, Some(&off), None, Mode::Max, true)
            .is_err()
    );
    assert!(t.forward_bags(&bad, None, None, Mode::Sum, false).is_err());
    assert!(t.sparse_grad()?.is_none());
    Ok(())
}

#[test]
fn empty_vocabulary_and_zero_width_tables_keep_gradient_shapes() -> Result<()> {
    let mut rng = Rng::new(4);
    for (rows, width, ids) in [(0, 2, vec![]), (2, 0, vec![1, 0])] {
        let n = ids.len();
        let input = Tensor::from_i64(ids, [n])?;
        let layer = Embedding::new(rows, width, &mut rng)?;
        let y = layer.forward(&input)?;
        assert_eq!(y.shape(), [n, width]);
        y.sum()?.backward()?;
        assert!(layer.weight.grad().unwrap().is_empty());
        let bag = EmbeddingBag::new(rows, width, Mode::Mean, &mut rng)?;
        let y = bag.forward_bags(&input, Some(&Tensor::from_i64(vec![0], [1])?), None)?;
        assert_eq!(y.shape(), [1, width]);
        y.sum()?.backward()?;
        assert!(bag.weight.grad().unwrap().is_empty());
    }
    Ok(())
}
