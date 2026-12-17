# 用真实数据训练与复评 · Reproduce the CPU study

[视觉 / Vision](../examples/real_vision.rs) · [表格 / Tabular](../examples/real_tabular.rs) · [序列与文本 / Sequences](real-sequences.md) · [脉冲时序 / Spikes](real-spikes.md) · [运行记录与权重摘要 / Run log and hashes](real-results.json)

用 11 份完整数据源训练 13 个模型，并用相同的籽粒划分比较 30 种固定神经元编码与读出配置。数据中的历史窗口、取样规则及不参与预测的首字符均在下文说明。以下结果覆盖这些具体模型、输入和训练配置，不能推断任意模型的精度。

The study uses 11 complete sources for 13 trained models plus 30 fixed-encoder experiments. History windows, split rules and excluded prediction targets are documented below. The measurements describe these configurations. They do not establish accuracy on unrelated workloads.

## 快速复现 · Run the suite

解压发行页的示例 ZIP、源码 ZIP 或独立 crate，进入包含 `Cargo.toml` 的目录。安装项目固定的 Rust 工具链。数据准备和批量调度使用 Python 3.11+ 标准库，建模、训练和推理由 Rust 在 CPU 上完成。第一条命令联网下载并校验文件。第二条命令只使用缓存，第三条命令从磁盘重载全部权重并复评。Windows 可将 `python` 换成 `py -3.11`。

Extract the examples ZIP, source ZIP or standalone crate. In the directory containing `Cargo.toml`, install the pinned Rust toolchain. The Python 3.11+ standard library handles data and orchestration. Training and inference run in Rust on CPU. Prepare the inputs online once, then train and evaluate offline in separate processes.

```sh
python tools/real_world.py --prepare-only
python tools/real_world.py --offline --out runs/first
python tools/real_world.py --offline --out runs/first --eval
```

通过 `--data` 指定缓存根目录，默认是 `data`。也可直接运行 `python tools/real_world.py` 下载并训练。训练要求使用空输出目录。重复训练请指定 `--out runs/second`，比较两个目录下 `train.json` 的 `weights` 字段。请勿上传数据缓存或运行目录，序列目录可能含短信原文或派生文本。示例包只提供代码、汇总指标及随框架分发的数据，不包含用户训练权重。

Set `--data` to relocate the input cache. The default is `data`. A single `python tools/real_world.py` prepares and trains. Training expects an empty output directory. Repeat with `--out runs/second` and compare the `weights` fields of both `train.json` files. Keep caches and runs private because they can include SMS source material or derived text. The examples ship without trained weights.

## 留出集实测 · Held-out results

XiyiML v0.1.4-alpha · Windows x86-64 · Intel Core i7-12700H · Rust 1.100.1 · release · 1 CPU thread · ThinLTO · 1 codegen unit

| 数据与任务 / Data and task | 网络 / Model | 训练 / 测试目标 · Train / test | 轮数 / Epochs | 测试结果 / Held-out metric | 训练秒 / Train s |
|---|---|---:|---:|---|---:|
| Fashion-MNIST 衣物分类 / Clothing | CNN | 60,000 / 10,000 | 4 | 87.57% | 6.089 |
| Fashion-MNIST 行带分类 / Image strips | PLIF | 60,000 / 10,000 | 5 | 84.07% | 9.232 |
| SEMEION 去噪 / Denoising | Autoencoder | 1,274 / 319 | 45 | MSE 0.198925 → 0.117293 | 1.721 |
| SEMEION 数字识别 / Digits | IF | 1,274 / 319 | 20 | 91.54% | 0.434 |
| Airfoil 噪声回归 / Noise | MLP | 1,191 / 312 | 100 | MAE 1.69416 dB, RMSE 2.31755 dB | 0.077 |
| Seeds 籽粒三分类 / Wheat variety | MLP | 168 / 42 | 60 | 92.86%, macro F1 0.9129 | 0.009 |
| Skin 颜色二分类 / Pixel labels | MLP | 196,835 / 48,222 | 5 | 99.89%, macro F1 0.9983 | 0.457 |
| AirPassengers 客流预测 / Passengers | Mamba-3 | 96 / 24 | 36 | MAE 15.382 千人 / thousand | 0.119 |
| ItalyPowerDemand 用电时序 / Demand | GRU | 67 / 1,029 | 25 | 96.40% | 0.037 |
| SMS 垃圾短信 / Spam | Transformer | 4,513 / 1,061 | 5 | 97.36%, spam F1 0.8978 | 2.791 |
| Alice 字符语言建模 / Next character | LSTM | 132,657 / 11,683 | 3 | perplexity 10.6867 | 2.848 |
| Melbourne 最低气温 / Daily low | LIF | 2,906 / 730 | 15 | MAE 1.737 °C | 0.377 |
| SHD 脉冲语音 / Spoken digits | PLIF | 8,156 / 2,264 | 12 | 79.33% | 5.329 |

表中记录各个示例一次训练循环的时间，不含下载、编译与独立复评。43 份权重在训练结束与独立复评后的 SHA-256 一致。复现时先核对数据划分、样本数和留出指标。构建参数和浮点舍入可能影响权重哈希。

The training columns cover one run of each loop, excluding downloads, compilation and separate evaluation. All 43 weight files retained the same SHA-256 digest after independent evaluation. Check the split, sample counts and held-out metrics first. Build settings and floating-point rounding can affect the weight hashes.

## 视觉 · Vision

[SEMEION](https://archive.ics.uci.edu/dataset/178/semeion+handwritten+digit) 的 1,593 张图已随包提供。去噪按种子 429 打乱索引，前 1,274 张训练，余下 319 张测试。每个像素以 20% 概率翻转。训练及测试噪声使用独立种子 132 与 2026。无网络也可跑第一组。另一个 IF 分类任务独立划分，详见[脉冲指南](real-spikes.md)。

The 1,593 SEMEION digits ship with XiyiML. Shuffle with seed 429 and reserve the last 319 images. Independently flip 20% of pixels in expectation using noise seeds 132 for training and 2026 for evaluation. The IF classifier uses a separate split. Denoising runs without a download.

```sh
cargo run --release --locked --offline --example real_vision -- denoise train data runs/denoise.safetensors
cargo run --release --locked --offline --example real_vision -- denoise eval data runs/denoise.safetensors
```

[完整 Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) 采用官方划分。将发行页的 `xiyiml-fashion-mnist-idx.zip` 解压到 `data/fashion`，或执行上方准备命令。CNN 使用 4 × 4 卷积、步幅 4 和全连接分类头。PLIF 将每张图按行分成 4 帧，每帧 196 个输入，经 128 个脉冲单元及平均发放率读出分类。三个视觉任务使用 F32、Adam、批量 128、初始化种子 731、顺序种子 894。

Use the official Fashion-MNIST train and test splits. Extract the release IDX ZIP into `data/fashion` or use the preparation command above. The CNN uses a stride-4 convolution and a dense head. PLIF reads four horizontal strips of 196 inputs through 128 spiking units and classifies mean firing rates. All three vision models use F32, Adam, batch size 128, initialization seed 731 and order seed 894.

```sh
cargo run --release --locked --offline --example real_vision -- cnn train data runs/cnn.safetensors
cargo run --release --locked --offline --example real_vision -- plif train data runs/plif.safetensors
```

## 表格与神经元 · Tabular data and neuron comparison

```sh
python tools/prepare_real.py data
cargo run --release --locked --offline --example real_tabular -- airfoil train data runs/airfoil.safetensors
cargo run --release --locked --offline --example real_tabular -- seeds train data runs/seeds.safetensors
cargo run --release --locked --offline --example real_tabular -- skin train data runs/skin.safetensors
cargo run --release --locked --offline --example real_tabular -- cells train data runs/cells
```

将视觉或表格命令中的 `train` 改为 `eval` 即可复评。使用完整数据重建训练集的标准化统计。三组 MLP 使用 F64、两层隐藏层 32 和 16、Adam、学习率 0.005。种子 420 用于组划分，211 用于初始化，104 用于样本顺序。只用训练部分计算归一化参数。

Replace `train` with `eval` for vision or tabular evaluation. Retain the original data to reconstruct training-only statistics. The MLPs use F64, 32 and 16 hidden units, Adam at 0.005, group seed 420, initialization seed 211 and shuffle seed 104.

- [UCI Airfoil Self-Noise](https://archive.ics.uci.edu/dataset/291/airfoil+self+noise) 的 1,503 条记录按除频率外的实验条件分组。频率和位移厚度取自然对数。用训练均值预测的 RMSE 为 6.871 dB。Group all 1,503 observations by non-frequency conditions. Apply natural logs to frequency and displacement thickness. Training-mean baseline RMSE is 6.871 dB.
- [UCI Seeds](https://archive.ics.uci.edu/dataset/236/seeds) 有 210 条七维样本，三类各 70 条。测试集只有 42 条，每错一条改变约 2.38 个百分点。The 210 records have seven features and three equal classes. A single test error shifts accuracy by 2.38 percentage points.
- [UCI Skin Segmentation](https://archive.ics.uci.edu/dataset/229/skin+segmentation) 的 245,057 条记录按相同 BGR 颜色分组，防止相同输入跨集合。只评估单个像素分类，不能外推到整张图的分割或不同人群。Group all 245,057 rows by identical BGR values. The score measures individual pixel labels. It does not measure whole-image segmentation or demographic generalization.

### 30 种配置 · 30 encoders

[实现](../examples/real_tabular/cells.rs)用相同的 168 / 42 划分。固定神经元动力学，把每个特征的平均响应和首次非零时刻编码成 14 维向量，仅训练三分类线性读出层。连续动力学模型取 96 步，其余取 24 步，各模型使用源码中列出的驱动尺度。读出层用种子 723，Adam 学习率 0.03，训练 80 个全批次。每份权重只保存读出层。

The comparison keeps cell dynamics fixed. Average response and first nonzero time yield 14 features per sample. A three-class linear readout trains for 80 full-batch Adam steps at 0.03 using seed 723. Continuous dynamics run for 96 steps, other encoders for 24. Drive scales vary by model. Each of these checkpoints stores the readout alone.

| 答对数 / Correct of 42 | 编码器 / Encoders |
|---:|---|
| 39 | QIF, CLIF |
| 38 | ternary LIF, half-threshold IF, ILIF, analog IF, analog LIF, ALIF, Izhikevich, IFB |
| 37 | IF, LIF, PIF, parametric IF, PLIF, KLIF, LIAF, ternary IF, activation-aware IF, CUBA-LIF, RAF, HH, Wang–Buzsáki |
| 36 | SRM, AdEx, conductance |
| 35 | Morris–Lecar, Morris–Lecar full |
| 34 | EIF |
| 21 | Hindmarsh–Rose |

## 评估边界 · Interpretation

本轮可复现 CPU 分类、回归、重构、预测、字符建模及真实神经形态语音的训练与权重往返。气温与客流按时间逐步预测，每一步都可看到此前已观测值。两者 MAE 低于持续性或季节性基线。神经元对照中 Hindmarsh–Rose 的读出仅答对一半，驱动和时间窗仍会限制这种固定编码方案。此次未检验所有网络排列、大模型训练、多机扩展或跨硬件速度排名。

The CPU exercises cover classification, regression, reconstruction, forecasting, language modeling and real neuromorphic speech. Both rolling forecasts condition on earlier observations and beat their respective persistence or seasonal baselines. The Hindmarsh–Rose readout scored only 21/42 under its fixed drive and time window. The study does not establish performance on every model composition, large-scale training, distributed clusters or other hardware.
