use super::{CpuProcessGroup, RankSchedule, TrainingPlan, agree, invalid};
use crate::Result;
use std::{
    net::{SocketAddr, TcpListener},
    thread,
    time::Duration,
};

/// One independently launched rank. Use a specific IPv4 or IPv6 address,
/// not a wildcard listener. Non-loopback communication is always opt-in.
#[derive(Clone, Copy, Debug)]
pub struct TcpRank {
    pub coordinator: SocketAddr,
    pub rank: usize,
    pub world_size: usize,
}
impl TcpRank {
    /// Read MASTER_ADDR, MASTER_PORT, RANK and WORLD_SIZE.
    pub fn from_env() -> Result<Self> {
        fn field<T: std::str::FromStr>(key: &str) -> Result<T> {
            std::env::var(key)
                .ok()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| invalid(&format!("missing or invalid {key}")))
        }
        let rank = Self {
            coordinator: SocketAddr::new(field("MASTER_ADDR")?, field("MASTER_PORT")?),
            rank: field("RANK")?,
            world_size: field("WORLD_SIZE")?,
        };
        rank.validate()?;
        Ok(rank)
    }

    fn validate(self) -> Result<()> {
        if self.rank >= self.world_size
            || self.coordinator.port() == 0
            || self.coordinator.ip().is_unspecified()
            || self.coordinator.ip().is_multicast()
        {
            return Err(invalid(
                "expected a specific coordinator IP, nonzero port and rank < world size",
            ));
        }
        Ok(())
    }

    pub fn connect(self, timeout: Duration) -> Result<CpuProcessGroup> {
        self.validate()?;
        CpuProcessGroup::connect(self.coordinator, self.rank, self.world_size, timeout)
    }

    /// Plain TCP, for an explicitly trusted network or authenticated tunnel.
    pub fn connect_trusted(self, timeout: Duration) -> Result<CpuProcessGroup> {
        self.validate()?;
        CpuProcessGroup::connect_trusted(self.coordinator, self.rank, self.world_size, timeout)
    }
}

/// Run a team with an ephemeral loopback rendezvous. Each rank creates its own
/// tensors and model. Results are returned in rank order after all ranks exit.
pub fn local_ranks<T: Send>(
    world: usize,
    timeout: Duration,
    worker: impl Fn(CpuProcessGroup) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    if world == 0 || timeout.is_zero() {
        return Err(invalid("expected positive world and timeout"));
    }
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    thread::scope(|scope| {
        let mut jobs = Vec::new();
        let worker = &worker;
        let mut listener = Some(listener);
        for i in 0..world {
            let root = listener.take();
            let job = thread::Builder::new()
                .name(format!("spike-rank-{i}"))
                .spawn_scoped(scope, move || {
                    let group = if let Some(server) = root {
                        CpuProcessGroup::from_listener(server, world, timeout)?
                    } else {
                        CpuProcessGroup::connect(addr, i, world, timeout)?
                    };
                    worker(group)
                })?;
            jobs.push(job);
        }
        let results = jobs
            .into_iter()
            .map(|j| j.join().unwrap_or_else(|_| Err(invalid("worker panicked"))))
            .collect::<Vec<_>>();
        results.into_iter().collect()
    })
}

/// Call the rank-local training step for each planned microbatch and agree on
/// errors between steps. The callback owns the sharded model and optimization.
pub fn run_schedule<T>(
    group: &CpuProcessGroup,
    plan: &TrainingPlan,
    mut step: impl FnMut(usize, RankSchedule) -> Result<T>,
) -> Result<Vec<T>> {
    let topology = plan.topology;
    let size = [
        topology.tensor,
        topology.context,
        topology.pipeline,
        topology.data,
    ]
    .into_iter()
    .try_fold(1usize, usize::checked_mul);
    let check = if size == Some(group.world_size()) && plan.microbatches > 0 {
        Ok(())
    } else {
        Err(invalid("training plan and process group differ"))
    };
    agree(group, &format!("schedule/{plan:?}"), check)?;
    let mut out = Vec::new();
    for index in 0..plan.microbatches {
        let task = agree(group, "schedule/select", plan.schedule(group.rank(), index))?;
        out.push(agree(group, "schedule/step", step(index, task))?);
    }
    Ok(out)
}
