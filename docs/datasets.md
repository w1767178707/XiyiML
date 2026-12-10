# 使用数据集 · Working with datasets

当前源码提供 59 个原生读取入口。目录覆盖 TorchVision 0.29（68 项）、TorchAudio 2.11（22 项）和 TorchText 0.18（31 项）的具名数据集。其余 62 项可使用对应的上游库准备数据，再用 Rust 离线读取导出结果。统计包含源码中公开导出的 CNNDM、LibriSpeechBiasing 和 CLEVRClassification，排除基类、文件夹工具及变换包装器。[完整目录](../datasets/pytorch-catalog.tsv) · [TorchVision](https://github.com/pytorch/vision/blob/v0.29.0/torchvision/datasets/__init__.py) · [TorchAudio](https://github.com/pytorch/audio/blob/v2.11.0/src/torchaudio/datasets/__init__.py) · [TorchText](https://github.com/pytorch/text/blob/v0.18.0/torchtext/datasets/__init__.py)

Run the CLI from this checkout to list availability and the Rust entry point for every named dataset. The catalog records 14 native vision readers, 14 native audio readers and 31 native text readers. `bundled` provides the full dataset, `sample+local` provides a bundled sample and an external reader, `local` reads extracted upstream files, and `import` reads preconverted samples.

```sh
cargo run --offline --manifest-path cli/Cargo.toml -- datasets vision
cargo run --offline --manifest-path cli/Cargo.toml -- datasets audio
cargo run --offline --manifest-path cli/Cargo.toml -- datasets text
```

## 原生读取 · Native readers

只随包提供完整 SEMEION 与 Fashion-MNIST 的均衡子集。其他原始语料由使用者从发布方获取，数据集自己的访问条件和许可证继续适用。原始目录、模型源码和权重可分别指定路径。

| 数据类型 · Domain | 输入和输出 · Inputs and outputs |
| --- | --- |
| 视觉 | `vision::mnist` reads extracted IDX files for MNIST, KMNIST, Fashion-MNIST and the six EMNIST splits. `qmnist` can return all eight annotation fields. CIFAR requires the official **binary** release. STL10 supports the published folds and unlabeled inputs. Most images produce normalized F32 CHW tensors. |
| 运动、图像表格及匹配 | MovingMNIST consumes the official NPY video array and splits along the time axis. FlyingChairs consumes P6 PPM pairs, Middlebury flow files and the official train/validation list. PhotoTour reads 64×64 patches and matched pairs from BMP sheets and the two text manifests. USPS accepts decompressed LIBSVM text. FER2013 accepts combined or split CSVs. |
| 音频 | WAV samples use normalized F32 in channel-first order, with the original sample rate. The reader accepts uncompressed PCM8/16/24/32 and IEEE F32. Use the corpus directory containing its metadata. For example, pass `waves_yesno` to `audio::yesno`, the IEMOCAP folder with its `SessionN` children to `iemocap`, or the extracted inner `DR-VCTK` directory to `dr_vctk`. CMUDict takes separate paths to the Latin-1 0.7b dictionary and its phoneme symbols. |
| 文本 | Classification CSV readers retain TorchText's one-based labels, quoted fields and embedded newlines. IMDB, language modeling, token tagging and translation have separate readers. IWSLT uses the extracted training tags or evaluation XML for the requested language pair. `glue::open` takes the specific corpus TSV and target mode. Raw CoLA and STS Benchmark files are headerless. |
| 问答与摘要 | SQuAD preserves answer text, Unicode character offsets, alternate and plausible answers. `Answer::byte_range` translates matching annotations to UTF-8 byte ranges. CNNDM combines extracted story files with one publisher's official split URL list. Chain CNN and Daily Mail to read the combined split. |

## 本地训练 · Training examples

从源码根目录运行以下命令。AG_NEWS 命令使用官方训练集和测试集 CSV；YESNO 命令使用解压的录音目录。Python 3.11+ 准备脚本只在首次获取数据时使用。[AG 新闻语料来源与使用条件](https://groups.di.unipi.it/~gulli/AG_corpus_of_news_articles.html) · [YESNO 来源](https://www.openslr.org/1/)

```sh
python packaging/prepare_data.py ag-news data/ag-news
python packaging/prepare_data.py yesno data/waves_yesno
cargo run --release --offline --example text_classification -- train data/ag-news/train.csv news.safetensors
cargo run --release --offline --example text_classification -- predict data/ag-news/test.csv news.safetensors
cargo run --release --offline --example yesno -- train data/waves_yesno speech.safetensors
cargo run --release --offline --example yesno -- predict data/waves_yesno speech.safetensors
```

## 使用上游读取器 · Import through PyTorch

当目录显示 `import`，请在准备数据的机器上安装该数据集所需的 PyTorch 领域库、依赖和解码器，按照数据发布方要求取得文件。转换器按用户给出的构造参数加载一个划分。把以下 JSON 保存为 `imagenet.json`，其中 `root` 改成已按 TorchVision 说明准备好的本地数据目录。

```json
{"root": "/data/imagenet", "split": "val"}
```

```sh
python packaging/export_pytorch_dataset.py vision ImageNet val.xdata --kwargs-file imagenet.json
```

Use `--limit 10` for a small initial export. Each output file contains a sequential stream of decoded samples. Plan disk space for decoded video or audio. An existing output path is preserved. The default record-size limit is 256 MiB and can be changed on both sides with `--max-record-bytes` and `open_with_limit`. A Rust training process needs only the resulting file.

```rust
use xiyiml::datasets::archive::{self, Value};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for sample in archive::open("val.xdata")? {
        if let Value::Tuple(fields) = sample?
            && let [Value::Image { pixels, .. }, Value::Integer(class)] = fields.as_slice()
        {
            let image = pixels.tensor()?;
            println!("class {class}, shape {:?}", image.shape());
        }
    }
    Ok(())
}
```

图像保留 PIL 模式、原始数组排列、调色板和透明度；导入的 RGB 通常是 HWC，训练时应按模型要求转换轴序及归一化。导出器支持稠密数值张量和 NumPy 数组、PIL 图像、嵌套元组/列表/字典、空值、布尔值、UTF-8 文本和字节串。Rust 数组保留 dtype、形状和原始字节。转换为框架张量时，窄整数无损提升为 I64，超范围 U64 和复数需读取原始字节。稀疏、量化张量和未知 Python 对象会报告带样本序号的错误。SQuAD 等原生读取器无需此导入步骤。

The exporter delegates download and format decoding to the installed upstream dataset constructor. Successful conversion therefore depends on the upstream version, optional codecs and access to the corpus. The mapping describes the export route for each name. Individual datasets such as ImageNet and licensed speech corpora require locally authorized input for end-to-end validation.
