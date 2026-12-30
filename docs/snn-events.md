# 事件与语音数据 / Event and speech data

## 读取划分 / Open a split

将以下示例保存为 `examples/read_split.rs`，把 `data/N-MNIST` 换成解压后的目录，执行 `cargo run --release --example read_split`。首次运行会创建 `event-cache`。更换数据或划分时请使用新的缓存目录。

Save the example as `examples/read_split.rs`, point it at your extracted data, and run `cargo run --release --example read_split`. The first run creates `event-cache`. Choose a distinct directory for each dataset and split.

```rust
use std::path::Path;
use xiyiml::{
    DType, Result,
    snn::events::{Binning, EventDataset, EventFormat, EventSplit},
};

fn main() -> Result<()> {
    let cache = Path::new("event-cache");
    let data = if cache.join("events.tsv").is_file() {
        EventDataset::open_cache(cache)?
    } else {
        let raw = EventDataset::from_split("data/N-MNIST", EventFormat::NMnist, EventSplit::Train)?;
        raw.cache_events(cache, true, 4)?
    };
    for batch in data.batches(32, Binning::Count(8), DType::F32, Some(42))? {
        let (frames, labels) = batch?;
        println!("{:?} {:?}", frames.shape(), labels.shape());
    }
    Ok(())
}
```

`frames` 的维度为批次、时间、极性、高和宽，`labels` 是一维 I64 张量。固定时长分帧可能产生不同长度，使用 `padded_batches` 可获得补零后的样本、标签和真实长度。训练示例见 [spiking_events.rs](../examples/spiking_events.rs)。

The frame layout is `[batch, time, polarity, height, width]`. Labels are an I64 vector. For variable-length duration bins, use `padded_batches` to obtain padded inputs, labels and original lengths. See the [training example](../examples/spiking_events.rs).

| 入口 / Entry | 目录和划分 / Layout and split |
|---|---|
| `EventDataset::from_split` + `NMnist` | `Train/0/*.bin`, `Test/0/*.bin` … `9` |
| `Cifar10Dvs` 或 / or `EventDataset::cifar10_tebn` | `cat/cifar10_cat_99.aedat` 或 / or `.npz`. TEBN uses IDs 0–99 for test and 100–999 for train. 同一个划分使用统一格式。Use one format per split. |
| `Dvs128Gesture` | `trials_to_train.txt`, `trials_to_test.txt`, `*.aedat`, `*_labels.csv` |
| `DvsLip` | `train/<word>/*.npy`, `test/<word>/*.npy`. 两个划分共享词表。Both splits use the same vocabulary. |
| `EsImageNet` | `train/classN/*.npz`, `val/*.npz`, `vallabel.txt`. 验证集和测试集共用标签，按训练目录字典序编号。Validation and test resolve the same labels in sorted training directory order. |
| `Hardvs` | `action_001/*.npz`, `train_label.txt`, `test_label.txt`, `val_label.txt` |
| `Bullying10k` | 读取已分好的 `train/<0..9>` 和 `test/<0..9>`，或递归读取原始类别目录。See [Bullying10K](#bullying10k) for SpikingJelly-compatible splits. |
| `AuditoryDataset::from_split` | `AuditoryFormat::SpikingHeidelbergDigits` uses `shd_train.h5` and `shd_test.h5`. `SpikingSpeechCommands` uses `ssc_train.h5`, `ssc_valid.h5`, `ssc_test.h5`. |

ASL-DVS 和 N-Caltech101 可用 `EventDataset::from_folders`，NAV Gesture 可用 `EventDataset::nav_gesture`。没有官方划分的数据可调用 `split_to_train_test_set`，按类别及固定种子进行可复现拆分。

Use `EventDataset::from_folders` for ASL-DVS and N-Caltech101, and `EventDataset::nav_gesture` for NAV Gesture. The seeded `split_to_train_test_set` method stratifies by class.

## Bullying10K

已有 SpikingJelly 生成的 `train`、`test` 目录时，直接传入两个目录的共同上级，Rust 会保留原有划分。若有解压后的 `kicking`、`handshake` 等类别目录，可先运行可选的 Python 转换工具。需要 Python 3.9 以上和 NumPy。

```sh
python tools/prepare_bullying10k.py extracted raw
python tools/prepare_bullying10k.py extracted repeat --order raw/order.json
```

工具按照 SpikingJelly 2.1.0 的 `os.listdir` 和 `os.walk` 顺序遍历类别与录制文件，跨类别取全局索引 0、5、10 等作为测试集。文件系统的顺序可能变化。保留首次转换的 `order.json`，即可在别处显式复用。输出目录必须是新目录。转换保留原始文件，拒绝同一划分和类别下重名的输出。

默认只读取数值 NPY。原始数据若含不等长的对象数组，可在**确认来源可信**后附加 `--trusted-pickle`。反序列化 pickle 可能执行代码。转换器按包顺序提取事件的前四列，检查时间、坐标和极性，再输出无需 pickle 的 `t/x/y/p` 数值 NPZ。Rust 读取器始终不执行 pickle。

```rust
use xiyiml::snn::events::{EventDataset, EventFormat, EventSplit};

let train = EventDataset::from_split("raw", EventFormat::Bullying10k, EventSplit::Train)?;
let test = EventDataset::bullying10k("raw", EventSplit::Test)?;
let (events, label) = train.get(0)?;
```

Direct Rust loading of unsplit numeric category trees keeps the existing **sorted** every-fifth-file split. For SpikingJelly 2.1.0 compatibility use the existing train/test tree or convert the original packets with the commands above. Keep `order.json` to reproduce the enumeration order. Only use `--trusted-pickle` on trusted object arrays as unpickling can execute code.

## 缓存和转换 / Caching and conversion

- `cache_events(path, compressed, workers)` 保存带有标签和标注时间范围的事件缓存。读取同一记录的连续标注时，每个线程复用已解析的事件。The event cache preserves labels and annotation windows. Each worker reuses the last recording across adjacent annotations.
- `cache_frames_parallel(path, binning, dtype, compressed, workers)` 保存预分帧数据，`FrameDataset::open` 可重新打开。The worker count is capped by the number of samples and available CPUs. The manifest is written last.
- `cache_frames_with(path, compressed, callback)` 支持自定义视觉或听觉积分。The callback receives the selected sample and label, and returns a tensor with a leading time dimension. Numeric NPZ files are limited to 128 MiB. Python object payloads are rejected.
- 所有缓存目录都必须是新目录。失败或中断后不会生成完成清单。Use new directories for caches. Incomplete directories have no completion manifest.

## 子集和逐帧检查 / Subsets and frame inspection

以下函数位于 `xiyiml::snn::events`。导出文件不会覆盖同名文件。

The functions below are available under `xiyiml::snn::events`. Exports require unused filenames.

| API | 用法 / Usage |
|---|---|
| `create_same_directory_structure(source, target)` | 在新目录中复刻可见子目录。Recreate the visible directory tree in a new location. |
| `create_sub_dataset(source, target, 0.1, SubsetMode::Copy, Some(42))` | 每个目录抽取 10%，数量向下取整。支持复制、硬链接及系统允许的符号链接。Select 10% per directory, rounded down. Link modes share files with the source. Use `from_folders_with_links` only for trusted file symlinks. |
| `integrate_events_file(input, format, output, binning, dtype, compressed)` | 单个记录转为帧 NPZ。固定时长分帧时文件名附带帧数。Write one NPZ to an existing output directory. Duration bins include the frame count in the filename. |
| `play_frames(&frames, callback)` | 按时序接收帧序号、宽、高、RGB8 字节，可接入自己的窗口或播放器。The callback receives the index, width, height and RGB8 bytes for each frame. |
| `save_as_pic(&frames, "images", "event")` | 保存原始传感器分辨率的 PNG。Write one PNG per time step at sensor resolution. |
| `save_gif(&frames, "events.gif", 4)` | 循环播放，每帧 40 毫秒。Loop at 40 ms per frame. |

渲染输入维度为 `[time, 2, height, width]`。绿色表示负极性，蓝色表示正极性。非负强度超过 1 时按 1 显示。GIF 若单帧超过 256 种颜色，两种极性各保留 16 级亮度。若需保存原始计数，请使用 NPZ。

Render tensors with shape `[time, 2, height, width]`. Negative and positive polarities use green and blue. Intensities above 1 clip to 1. GIF frames exceeding 256 colors use 16 intensity levels per polarity. Use NPZ to retain original counts.

## 获取和校验 / Fetch and verify

以下示例从本地镜像读取十个类别的原始 ZIP。也可以让回调使用应用自己的 HTTPS 客户端，从 `resource.url` 取得可读取的数据流。框架不需要网络运行库。上游 MD5 用于检查文件是否与清单一致，数据来源的可信度由调用方确认。

The example reads ten CIFAR10-DVS ZIPs from a local mirror. A caller can supply a reader from its HTTPS client using `resource.url`. The framework has no network runtime dependency. Upstream MD5 values detect file corruption. Use a trusted source.

```rust
use std::{fs::File, path::Path};
use xiyiml::{Result, snn::events::resources::{CIFAR10_DVS, ZipLimits, prepare_zips}};

fn main() -> Result<()> {
    let mirror = Path::new("mirror");
    let count = prepare_zips(
        CIFAR10_DVS, "downloads", "cifar10-dvs", ZipLimits::default(),
        |resource| Ok(File::open(mirror.join(resource.file))?),
    )?;
    println!("{count} files");
    Ok(())
}
```

`CIFAR10_DVS`、`BULLYING10K` 和 `AUDITORY` 清单共 25 个资源。下载缓存使用硬链接确认文件落盘。对于已保存的 ZIP 可直接调用 `extract_zips`。单卷 ZIP 支持 stored 和 DEFLATE，按成员校验 CRC。默认每个成员最多 512 MiB，全部档案合计 16 GiB、20 万个条目。较大的 HDF5 文件可能需要调高限制。解压目标必须是新目录。嵌套 ZIP 按层解压，RAR 和 tar.gz 需由调用方事先解压。

The three manifests contain 25 entries. Download caches require hard-link support. Call `extract_zips` for existing archives. It checks CRCs on single-volume stored or DEFLATE members. The default limits are 512 MiB per file, 16 GiB total, and 200,000 entries across archives. Allow sufficient memory for one compressed and decoded member when raising limits for large HDF5 files. Extract into a new directory. Extract nested archives separately and prepare RAR or tar.gz inputs externally.

## 语音命令 / Speech Commands

`datasets::audio::SpeechCommands` 读取已解压的 16 kHz WAV，按照训练、验证或测试清单划分。可以合并多个词为同一类，用 `weights()` 得到均衡采样权重。以下代码增加了 50 条来自 `_background_noise_` 的随机背景裁剪。

`SpeechCommands` reads 16 kHz WAV files and preserves manifest order. Map words to shared classes and use `weights()` for balanced sampling. This example adds 50 seeded random background crops.

```rust
use xiyiml::{
    Result, datasets::audio::{SpeechCommands, SpeechSplit}, random::Rng,
};

fn main() -> Result<()> {
    let data = SpeechCommands::open("data/speech_commands_v0.02", SpeechSplit::Training,
        |word| Some(match word {
            "yes" => 0, "no" => 1, "_silence_" => 2, _ => 3,
        }), 50, 16000)?;
    let (waveform, label) = data.get(0, &mut Rng::new(42))?;
    println!("{:?} {label}", waveform.shape());
    Ok(())
}
```
