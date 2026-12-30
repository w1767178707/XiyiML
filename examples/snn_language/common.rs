use std::{ffi::OsString, path::PathBuf, time::Duration};
use xiyiml::{Error, Result, nn::CpuProcessGroup, snn::distributed::TcpRank};

pub const WORDS: [&str; 9] = [
    "<bos>",
    "脉冲",
    "神经元",
    "累积",
    "电位",
    "达到",
    "阈值",
    "发放",
    "<eos>",
];
pub const CORPUS: &[&[usize]] = &[
    &[0, 2, 3, 4, 8],
    &[0, 4, 5, 6, 8],
    &[0, 2, 7, 1, 8],
    &[0, 4, 5, 6, 2, 7, 1, 8],
    &[0, 2, 3, 4, 5, 6, 8],
];
/// Both examples require an explicit opt-in for non-loopback addresses.
pub fn tcp_training(
    mut args: impl Iterator<Item = OsString>,
) -> Result<(CpuProcessGroup, PathBuf, u64)> {
    let usage =
        || Error::InvalidArgument("expected --tcp CHECKPOINT ADDITIONAL_STEPS [--trusted]".into());
    let path = args.next().ok_or_else(usage)?;
    let steps = args
        .next()
        .and_then(|s| s.to_str()?.parse::<u64>().ok())
        .filter(|&n| n > 0)
        .ok_or_else(usage)?;
    let trusted = match args.next() {
        None => false,
        Some(flag) if flag == "--trusted" && args.next().is_none() => true,
        _ => return Err(usage()),
    };
    let rank = TcpRank::from_env()?;
    let timeout = Duration::from_secs(90);
    let group = if trusted {
        rank.connect_trusted(timeout)?
    } else {
        rank.connect(timeout)?
    };
    Ok((group, path.into(), steps))
}
