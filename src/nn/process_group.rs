use crate::{Error, Result};
use std::{
    io::{Read, Write},
    net::{Shutdown, SocketAddr, TcpListener, TcpStream},
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant},
};

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

/// Ordered blocking collectives between trusted CPU processes.
/// All ranks must invoke matching collectives in the same order. A transport or
/// protocol error invalidates the group. Create a fresh group to restart a job.
#[derive(Clone, Debug)]
pub struct CpuProcessGroup {
    rank: usize,
    world: usize,
    streams: Arc<Mutex<Option<Vec<TcpStream>>>>,
}

/// A rank leaving an active operation early must wake peers blocked in collectives.
pub(crate) struct CollectiveRun(Option<CpuProcessGroup>);

impl CollectiveRun {
    pub(crate) fn new(group: Option<&CpuProcessGroup>) -> Self {
        Self(group.filter(|g| g.world_size() > 1).cloned())
    }

    pub(crate) fn complete(&mut self) {
        self.0 = None;
    }

    pub(crate) fn finish<T>(mut self, result: Result<T>) -> Result<T> {
        if result.is_ok() {
            self.complete();
        }
        result
    }
}

impl Drop for CollectiveRun {
    fn drop(&mut self) {
        if let Some(group) = &self.0 {
            let mut guard = group.streams.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(peers) = guard.take() {
                for peer in peers {
                    let _ = peer.shutdown(Shutdown::Both);
                }
            }
        }
    }
}

pub(crate) fn agree<T>(group: Option<&CpuProcessGroup>, tag: &str, local: Result<T>) -> Result<T> {
    agree_with_flag(group, tag, local, false).map(|(value, _)| value)
}

pub(crate) fn agree_with_flag<T>(
    group: Option<&CpuProcessGroup>,
    tag: &str,
    local: Result<T>,
    mut flag: bool,
) -> Result<(T, bool)> {
    if let Some(group) = group
        && group.world_size() > 1
    {
        let votes = group.sum(tag, &[f64::from(local.is_err()), f64::from(flag)])?;
        if votes[0] != 0.0 {
            return local.and_then(|_| Err(invalid(&format!("another rank rejected {tag}"))));
        }
        flag = votes[1] != 0.0;
    }
    local.map(|value| (value, flag))
}

fn configure(stream: &TcpStream, timeout: Duration) -> Result<()> {
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    Ok(())
}

fn word(stream: &mut TcpStream) -> Result<u64> {
    let mut bytes = [0; 8];
    stream.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

#[derive(Clone, Copy, PartialEq)]
#[repr(u8)]
enum Operation {
    Broadcast,
    Sum,
    Gather,
    ScatterSum,
}

impl CpuProcessGroup {
    /// Rank zero binds the address. Other ranks retry until the timeout.
    pub fn connect(addr: SocketAddr, rank: usize, world: usize, timeout: Duration) -> Result<Self> {
        if !addr.ip().is_loopback() {
            return Err(invalid("expected a loopback address"));
        }
        Self::connect_trusted(addr, rank, world, timeout)
    }

    /// Explicitly allow a non-loopback coordinator on an isolated, trusted
    /// network. Plain TCP provides neither authentication nor encryption.
    /// Use an authenticated tunnel or caller-managed connections where needed.
    pub fn connect_trusted(
        addr: SocketAddr,
        rank: usize,
        world: usize,
        timeout: Duration,
    ) -> Result<Self> {
        if addr.ip().is_unspecified()
            || addr.ip().is_multicast()
            || rank >= world
            || timeout.is_zero()
        {
            return Err(invalid(
                "expected a specific coordinator address, positive timeout and rank < world size",
            ));
        }
        if rank == 0 {
            return Self::from_trusted_listener(TcpListener::bind(addr)?, world, timeout);
        }
        let start = Instant::now();
        let stream = loop {
            let left = timeout.saturating_sub(start.elapsed());
            if left.is_zero() {
                return Err(invalid("CPU process group rendezvous timed out"));
            }
            match TcpStream::connect_timeout(&addr, left.min(Duration::from_millis(100))) {
                Ok(stream) => break stream,
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::ConnectionRefused | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    thread::sleep(left.min(Duration::from_millis(5)));
                }
                Err(e) => return Err(e.into()),
            }
        };
        Self::from_coordinator(stream, rank, world, timeout)
    }

    /// Join a group over a caller-provided trusted connection to rank zero.
    /// Existing address-based constructors remain restricted to loopback.
    pub fn from_coordinator(
        mut stream: TcpStream,
        rank: usize,
        world: usize,
        timeout: Duration,
    ) -> Result<Self> {
        if rank == 0 || rank >= world || timeout.is_zero() {
            return Err(invalid("expected a worker rank and positive timeout"));
        }
        stream.set_nonblocking(false)?;
        configure(&stream, timeout)?;
        stream.write_all(&(world as u64).to_le_bytes())?;
        stream.write_all(&(rank as u64).to_le_bytes())?;
        if word(&mut stream)? != 1 {
            return Err(invalid("CPU process group rendezvous failed"));
        }
        Ok(Self {
            rank,
            world,
            streams: Arc::new(Mutex::new(Some(vec![stream]))),
        })
    }

    /// Construct rank zero from a bound loopback listener, including an OS-assigned port.
    pub fn from_listener(listener: TcpListener, world: usize, timeout: Duration) -> Result<Self> {
        if !listener.local_addr()?.ip().is_loopback() {
            return Err(invalid("expected a loopback listener"));
        }
        Self::from_trusted_listener(listener, world, timeout)
    }

    /// Like [`Self::from_listener`], explicitly allowing a specific interface
    /// on a trusted network. All accepted peers must be trusted by the caller.
    pub fn from_trusted_listener(
        listener: TcpListener,
        world: usize,
        timeout: Duration,
    ) -> Result<Self> {
        let ip = listener.local_addr()?.ip();
        if ip.is_unspecified() || ip.is_multicast() || world == 0 || timeout.is_zero() {
            return Err(invalid(
                "expected a specific address, positive timeout and world size",
            ));
        }
        listener.set_nonblocking(true)?;
        let start = Instant::now();
        Self::rendezvous(world, timeout, || {
            loop {
                if start.elapsed() >= timeout {
                    return Err(invalid("CPU process group rendezvous timed out"));
                }
                match listener.accept() {
                    Ok((stream, _)) => return Ok(stream),
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(3))
                    }
                    Err(e) => return Err(e.into()),
                }
            }
        })
    }
    /// Create rank zero from trusted worker streams in any order. The caller
    /// owns transport setup, authentication and network isolation.
    pub fn from_workers(streams: Vec<TcpStream>, timeout: Duration) -> Result<Self> {
        if timeout.is_zero() {
            return Err(invalid("expected a positive timeout"));
        }
        let world = streams.len() + 1;
        let mut streams = streams.into_iter();
        Self::rendezvous(world, timeout, || {
            streams.next().ok_or_else(|| invalid("missing peer"))
        })
    }
    fn rendezvous(
        world: usize,
        timeout: Duration,
        mut accept: impl FnMut() -> Result<TcpStream>,
    ) -> Result<Self> {
        let mut peers = std::collections::BTreeMap::new();
        while peers.len() < world - 1 {
            let mut stream = accept()?;
            stream.set_nonblocking(false)?;
            configure(&stream, timeout)?;
            let peer_world = word(&mut stream)?;
            let rank = word(&mut stream)?;
            if peer_world != world as u64
                || rank == 0
                || rank >= world as u64
                || peers.insert(rank, stream).is_some()
            {
                return Err(invalid(
                    "CPU process group rank/world mismatch or duplicate rank",
                ));
            }
        }
        let mut streams: Vec<_> = peers.into_values().collect();
        for stream in &mut streams {
            stream.write_all(&1u64.to_le_bytes())?;
        }
        Ok(Self {
            rank: 0,
            world,
            streams: Arc::new(Mutex::new(Some(streams))),
        })
    }

    pub fn rank(&self) -> usize {
        self.rank
    }
    pub fn world_size(&self) -> usize {
        self.world
    }

    fn exchange(&self, label: &str, mut bytes: Vec<u8>, op: Operation) -> Result<Vec<u8>> {
        let mut guard = self
            .streams
            .lock()
            .map_err(|_| invalid("CPU process group is poisoned"))?;
        let streams = guard
            .as_mut()
            .ok_or_else(|| invalid("CPU process group is closed"))?;
        let broadcast = op == Operation::Broadcast;
        let chunk = bytes.len();
        let mut header = vec![op as u8];
        header.extend_from_slice(&(label.len() as u64).to_le_bytes());
        header.extend_from_slice(&(if broadcast { 0 } else { chunk as u64 }).to_le_bytes());
        header.extend_from_slice(label.as_bytes());
        let mut run = || -> Result<()> {
            if op == Operation::ScatterSum && !(chunk / 8).is_multiple_of(self.world) {
                return Err(invalid("reduce-scatter expects one equal chunk per rank"));
            }
            let response = match op {
                Operation::Gather => chunk
                    .checked_mul(self.world)
                    .filter(|&n| n <= isize::MAX as usize)
                    .ok_or_else(|| invalid("gather payload too large"))?,
                Operation::ScatterSum => chunk / self.world,
                _ => chunk,
            };
            if self.rank == 0 {
                if op == Operation::Gather {
                    bytes.resize(response, 0);
                }
                let mut incoming = Vec::new();
                for (index, peer) in streams.iter_mut().enumerate() {
                    let mut fixed = [0; 17];
                    peer.read_exact(&mut fixed)?;
                    if fixed != header[..17] {
                        return Err(invalid("CPU collective kind, label or length mismatch"));
                    }
                    let mut tag = vec![0; label.len()];
                    peer.read_exact(&mut tag)?;
                    if tag != label.as_bytes() {
                        return Err(invalid("CPU collective label mismatch"));
                    }
                    if op == Operation::Gather {
                        let start = (index + 1) * chunk;
                        peer.read_exact(&mut bytes[start..start + chunk])?;
                    } else if !broadcast {
                        incoming.resize(chunk, 0);
                        peer.read_exact(&mut incoming)?;
                        for (a, b) in bytes
                            .as_chunks_mut::<8>()
                            .0
                            .iter_mut()
                            .zip(incoming.as_chunks::<8>().0)
                        {
                            *a = (f64::from_le_bytes(*a) + f64::from_le_bytes(*b)).to_le_bytes();
                        }
                    }
                }
                for (index, peer) in streams.iter_mut().enumerate() {
                    peer.write_all(&[1])?;
                    if broadcast {
                        peer.write_all(&(bytes.len() as u64).to_le_bytes())?;
                    }
                    let start = if op == Operation::ScatterSum {
                        (index + 1) * response
                    } else {
                        0
                    };
                    peer.write_all(&bytes[start..start + response])?;
                }
                bytes.truncate(response);
            } else {
                let peer = &mut streams[0];
                peer.write_all(&header)?;
                if !broadcast {
                    peer.write_all(&bytes)?;
                    bytes.resize(response, 0);
                }
                let mut ack = [0];
                peer.read_exact(&mut ack)?;
                if ack != [1] {
                    return Err(invalid("CPU collective was rejected"));
                }
                if broadcast {
                    let length = usize::try_from(word(peer)?)
                        .map_err(|_| invalid("invalid size of broadcast state"))?;
                    if length > crate::safetensors::SafeTensorLimits::default().max_file_bytes {
                        return Err(invalid("broadcast exceeds model state size limit"));
                    }
                    bytes.resize(length, 0);
                }
                peer.read_exact(&mut bytes)?;
            }
            Ok(())
        };
        if let Err(e) = run() {
            guard.take();
            return Err(e);
        }
        Ok(bytes)
    }

    /// Elementwise sum in ascending rank order, accumulated in f64.
    pub fn all_reduce_sum(&self, values: &[f64]) -> Result<Vec<f64>> {
        self.sum("user/sum", values)
    }

    /// Like [`Self::all_reduce_sum`], rejecting conflicting operation or schema tags.
    pub fn all_reduce_sum_tagged(&self, tag: &str, values: &[f64]) -> Result<Vec<f64>> {
        self.sum(&format!("user/tagged/{tag}"), values)
    }

    pub(crate) fn sum(&self, tag: &str, values: &[f64]) -> Result<Vec<f64>> {
        self.numeric(tag, values, Operation::Sum)
    }

    /// Wait until every rank reaches the same tagged synchronization point.
    pub fn barrier(&self, tag: &str) -> Result<()> {
        self.sum(&format!("barrier/{tag}"), &[]).map(|_| ())
    }

    /// Broadcast the rank-zero values. Other ranks may supply an empty slice.
    pub fn broadcast_f64(&self, tag: &str, values: &[f64]) -> Result<Vec<f64>> {
        self.numeric(&format!("broadcast/{tag}"), values, Operation::Broadcast)
    }

    /// Broadcast opaque rank-zero data such as a serialized checkpoint.
    /// Other ranks pass an empty vector. The transport's payload limit applies.
    pub fn broadcast_bytes(&self, tag: &str, values: Vec<u8>) -> Result<Vec<u8>> {
        self.broadcast(&format!("broadcast-bytes/{tag}"), values)
    }

    /// Concatenate equal-length contributions in rank order on all ranks.
    pub fn all_gather(&self, tag: &str, values: &[f64]) -> Result<Vec<f64>> {
        self.numeric(&format!("gather/{tag}"), values, Operation::Gather)
    }

    /// Sum in rank order and return only this rank's contiguous chunk.
    /// The input length must be divisible by the world size.
    pub fn reduce_scatter_sum(&self, tag: &str, values: &[f64]) -> Result<Vec<f64>> {
        self.numeric(&format!("scatter/{tag}"), values, Operation::ScatterSum)
    }

    fn numeric(&self, tag: &str, values: &[f64], op: Operation) -> Result<Vec<f64>> {
        if self.world == 1 {
            return Ok(values.to_vec());
        }
        let mut bytes = Vec::with_capacity(std::mem::size_of_val(values));
        for x in values {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        let bytes = self.exchange(tag, bytes, op)?;
        let (words, extra) = bytes.as_chunks::<8>();
        if !extra.is_empty() {
            return Err(invalid("invalid numeric collective response"));
        }
        Ok(words.iter().map(|s| f64::from_le_bytes(*s)).collect())
    }

    pub(super) fn broadcast(&self, tag: &str, bytes: Vec<u8>) -> Result<Vec<u8>> {
        self.exchange(tag, bytes, Operation::Broadcast)
    }
}
