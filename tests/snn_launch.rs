use std::{
    net::{TcpListener, TcpStream},
    thread,
    time::Duration,
};
use xiyiml::{DType, Error, Result, nn::CpuProcessGroup, snn::distributed::*};

const WAIT: Duration = Duration::from_secs(12);

fn plan() -> Result<TrainingPlan> {
    let shape = TrainingShape {
        model: TransformerShape {
            layers: 4,
            hidden: 32,
            ffn_hidden: 64,
            heads: 4,
            query_groups: Some(2),
            kv_channels: None,
            vocab: 128,
            learned_positions: None,
            gated: true,
            rms_norm: true,
            tied_embeddings: false,
            dtype: DType::F32,
        },
        time_steps: 4,
        sequence_length: 8,
        global_batch: 16,
        micro_batch: 2,
    };
    plan_training(shape, 2, 1 << 30, Objective::Throughput, 0.9)
}

#[test]
fn local_schedules_run_in_order_and_propagate_failures() -> Result<()> {
    let plan = plan()?;
    let results = local_ranks(2, WAIT, |g| {
        let local = run_schedule(&g, &plan, |i, s| {
            assert_eq!(s.samples, plan.schedule(g.rank(), i)?.samples);
            Ok((i, g.rank()))
        })?;
        assert!(
            run_schedule(&g, &plan, |i, _| {
                if i == 1 && g.rank() == 1 {
                    Err(Error::InvalidArgument("worker input".into()))
                } else {
                    Ok(())
                }
            })
            .is_err()
        );
        assert_eq!(g.all_reduce_sum(&[1.])?, [2.]);
        Ok(local)
    })?;
    for (rank, output) in results.iter().enumerate() {
        assert_eq!(
            *output,
            (0..plan.microbatches)
                .map(|i| (i, rank))
                .collect::<Vec<_>>()
        );
    }
    assert!(local_ranks(0, WAIT, |_| Ok(())).is_err());
    assert!(local_ranks(1, WAIT, |g| run_schedule(&g, &plan, |_, _| Ok(()))).is_err());
    Ok(())
}

#[test]
fn worker_connections_can_arrive_out_of_order() -> Result<()> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let address = listener.local_addr()?;
    let job = |g: CpuProcessGroup| -> Result<()> {
        let x = g.rank() as f64;
        assert_eq!(g.all_reduce_sum(&[x, 1.])?, [3., 3.]);
        Ok(())
    };
    let mut workers = Vec::new();
    let mut connections = Vec::new();
    for rank in [2, 1] {
        let stream = TcpStream::connect(address)?;
        connections.push(listener.accept()?.0);
        workers.push(thread::spawn(move || {
            job(CpuProcessGroup::from_coordinator(stream, rank, 3, WAIT)?)
        }));
    }
    job(CpuProcessGroup::from_workers(connections, WAIT)?)?;
    for w in workers {
        w.join().unwrap()?;
    }
    assert!(CpuProcessGroup::from_workers(Vec::new(), Duration::ZERO).is_err());
    Ok(())
}
