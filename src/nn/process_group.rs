use crate::{Error, Result};
use std::{
    io::{Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant},
};

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

/// Ordered blocking collectives between trusted CPU processes on loopback TCP.
/// All ranks must invoke matching collectives in the same order. A transport or
/// protocol error invalidates the group. Create a fresh group to restart a job.
#[derive(Clone, Debug)]
pub struct CpuProcessGroup {
    rank: usize,
    world: usize,
    streams: Arc<Mutex<Option<Vec<TcpStream>>>>,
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

impl CpuProcessGroup {
    /// Rank zero binds the address. Other ranks retry until the timeout.
    pub fn connect(addr: SocketAddr, rank: usize, world: usize, timeout: Duration) -> Result<Self> {
        if !addr.ip().is_loopback() || world == 0 || rank >= world || timeout.is_zero() {
            return Err(invalid(
                "expected loopback, positive timeout and rank < world size",
            ));
        }
        if rank == 0 {
            return Self::from_listener(TcpListener::bind(addr)?, world, timeout);
        }
        let start = Instant::now();
        let mut stream = loop {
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
        if !listener.local_addr()?.ip().is_loopback() || world == 0 || timeout.is_zero() {
            return Err(invalid(
                "expected loopback, positive timeout and world size",
            ));
        }
        listener.set_nonblocking(true)?;
        let start = Instant::now();
        let mut peers = std::collections::BTreeMap::new();
        while peers.len() < world - 1 {
            if start.elapsed() >= timeout {
                return Err(invalid("CPU process group rendezvous timed out"));
            }
            match listener.accept() {
                Ok((mut stream, _)) => {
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
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(3))
                }
                Err(e) => return Err(e.into()),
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

    fn exchange(&self, label: &str, mut bytes: Vec<u8>, sum: bool) -> Result<Vec<u8>> {
        let mut guard = self
            .streams
            .lock()
            .map_err(|_| invalid("CPU process group is poisoned"))?;
        let streams = guard
            .as_mut()
            .ok_or_else(|| invalid("CPU process group is closed"))?;
        let mut header = vec![u8::from(sum)];
        header.extend_from_slice(&(label.len() as u64).to_le_bytes());
        header.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        header.extend_from_slice(label.as_bytes());
        let mut run = || -> Result<()> {
            if self.rank == 0 {
                for peer in streams.iter_mut() {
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
                    if sum {
                        let mut incoming = vec![0; bytes.len()];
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
                for peer in streams.iter_mut() {
                    peer.write_all(&[1])?;
                    peer.write_all(&bytes)?;
                }
            } else {
                let peer = &mut streams[0];
                peer.write_all(&header)?;
                if sum {
                    peer.write_all(&bytes)?;
                }
                let mut ack = [0];
                peer.read_exact(&mut ack)?;
                if ack != [1] {
                    return Err(invalid("CPU collective was rejected"));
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

    pub(super) fn sum(&self, tag: &str, values: &[f64]) -> Result<Vec<f64>> {
        let bytes = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        Ok(self
            .exchange(tag, bytes, true)?
            .as_chunks::<8>()
            .0
            .iter()
            .map(|s| f64::from_le_bytes(*s))
            .collect())
    }

    pub(super) fn broadcast(&self, tag: &str, bytes: Vec<u8>) -> Result<Vec<u8>> {
        self.exchange(tag, bytes, false)
    }
}
