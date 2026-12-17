use xiyiml::{Result, Tensor, cpu, func::linear};

#[test]
fn sparse_weight_vjp_keeps_channel_offsets_across_worker_boundaries() -> Result<()> {
    let (rows, k, n) = (512, 257, 513);
    let mut data = vec![0.; rows * k];
    for (i, row) in data.chunks_exact_mut(k).enumerate() {
        row[0] = (i + 1) as f64;
    }
    let x = Tensor::new(data, [rows, k])?;
    let w = Tensor::ones(&[n, k])?;
    w.set_requires_grad(true)?;
    let dy = (0..rows * n)
        .map(|i| {
            if (i / n + i % n).is_multiple_of(8) {
                (i % n + 1) as f64
            } else {
                -0.
            }
        })
        .collect::<Vec<_>>();
    cpu::set_num_threads(4)?;
    linear(&x, &w, None)?.backward_with_grad(&dy)?;
    for (j, row) in w.grad().unwrap().chunks_exact(k).enumerate() {
        let expected = (0..rows)
            .map(|i| (i + 1) as f64 * dy[i * n + j])
            .sum::<f64>();
        assert_eq!(row[0], expected);
        assert!(row[1..].iter().all(|&v| v.to_bits() == 0));
    }
    Ok(())
}
