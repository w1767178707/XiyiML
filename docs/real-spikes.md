# 完整数据集上的脉冲训练 / Spiking networks on full datasets

[训练源码 / Trainer](../examples/real_spikes.rs) · [数据准备 / Data preparation](../tools/prepare_spikes.py)

在源码根目录运行。Python 3.10+ 标准库仅用于下载、校验和解压。训练、数据解析和推理使用 Rust CPU。完整准备需约 520 MB 磁盘空间，另留编译空间。

Run from the source root. The Python 3.10+ standard library handles downloads, integrity checks and extraction. Data decoding, training and inference run on the Rust CPU implementation. Allow around 520 MB for source data and archives, plus build space.

```sh
python tools/prepare_spikes.py data/spikes
cargo run --release --locked --offline --example real_spikes -- all data/spikes runs/spikes
cargo run --release --locked --offline --example real_spikes -- all data/spikes runs/spikes eval
```

将 `all` 换成 `semeion`、`shd` 或 `weather` 可单独运行。Semeion 内置，无需执行 Python 命令。其余两项可使用 `--only shd` 或 `--only weather` 单独准备。脚本校验 SHA-256，支持提前放入原始文件。训练写入 `runs/spikes/<任务名>.safetensors`。用不同的输出目录保存不同实验。末尾加 `eval` 只加载评估。

Replace `all` with `semeion`, `shd` or `weather` for one task. The bundled Semeion data need no Python step. Use `--only shd` or `--only weather` on the preparation command for a single download. The script also verifies pre-staged files by SHA-256. Each run saves `runs/spikes/<task>.safetensors`. Choose distinct output directories to preserve separate runs. Append `eval` to evaluate saved weights.

## 训练配置与结果 / Settings and measured results

| 任务 / Task | 训练 / 测试数 · Train / test | 轮数 · Epochs | 留出结果 / Held-out result | 训练 / 评估秒数 · Train / eval s |
|---|---:|---:|---|---:|
| Semeion · IF | 1,274 / 319 | 20 | 292 / 319 · 91.54% | 0.619 / 0.0014 |
| SHD · PLIF | 8,156 / 2,264 | 12 | 1,796 / 2,264 · 79.33% | 5.603 / 0.0242 |
| Melbourne · LIF | 2,906 / 730 | 15 | MAE 1.737 °C · RMSE 2.195 °C | 0.546 / 0.0008 |

全程使用 F32、单线程、批量 64，模型初始化和训练打乱分别使用种子 42。固定轮数，用最终权重评估。分类使用交叉熵与 Adam，学习率 0.004。回归使用标准化温度的 MSE 与 Adam，学习率 0.002。所有模型依次执行输入投影、脉冲序列、展平和线性读出，替代梯度沿时间反向传播。不同样本间不传递膜电位。

All runs use F32, one CPU thread, batches of 64 and separate seed-42 generators for initialization and shuffling. Evaluation uses final weights after fixed epoch counts. Classification uses cross-entropy and Adam at 0.004. Regression uses MSE on standardized temperatures and Adam at 0.002. Each model applies a linear projection, a spiking sequence, flattening and a linear readout. Surrogate gradients propagate through time. Membrane state resets between samples.

- **Semeion**　[UCI](https://doi.org/10.24432/C5SC8V) 全部 1,593 张二值图按种子 17 洗牌后取前 80% 训练。16 × 16 图像分四步逐组扫描，每步四行，96 个 IF 隐单元。静态图像按行输入，未使用事件相机。划分按样本进行，不代表未见书写者测试。  
  Shuffle all 1,593 binary images with seed 17 and take the first 80% for training. Four consecutive groups of four rows feed 96 IF units. This is a static-image scan with a sample-level split. It does not establish writer-independent accuracy.
- **SHD**　使用 [Zenke Lab 官方语音脉冲数据](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/) 的原始训练和测试划分。Rust 读取 HDF5 浮点时间戳，按每条记录的起止时间分为 12 帧。700 个听觉通道按相邻 10 个求和并取 `ln(1 + count)`，输入 96 个 PLIF 单元，预测 20 类。  
  Keep the original train/test split. Rust decodes all 82,625,050 spikes from HDF5. Divide each recording into 12 equal-duration frames. Sum adjacent groups of ten of the 700 channels and apply `ln(1 + count)`. Use 96 PLIF units for 20 classes. [Cramer et al., 2022](https://doi.org/10.1109/TNNLS.2020.3044364) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Melbourne**　[澳大利亚气象局数据镜像](https://github.com/jbrownlee/Datasets/blob/master/daily-min-temperatures.names) 提供 1981–1990 年 3,650 条最低气温。按文件顺序使用前 14 个观测值和周期为 365 条记录的正余弦特征预测下一条记录，32 个 LIF 单元。仅用前 2,920 个值计算标准化统计量。最后两年逐步预测，每次可见此前实际观测，预测值不回填。直接沿用上一条气温的 MAE 为 1.953 °C。  
  The source series contains 3,650 observations from 1981–1990. Use 14 prior observations and sine/cosine features over a 365-record period to predict the next observation with 32 LIF units. Normalize from the first 2,920 values only. Test on the last two years using observed history at each step. This is rolling one-step forecasting in file order. Persistence MAE was 1.953 °C.

本机 Windows x86-64、i7-12700H、Rust 1.100.1，release，`CARGO_PROFILE_RELEASE_LTO=false`、`CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8`。表中时间为一次运行，训练包含优化器更新，评估为载入权重后的完整测试前向，不计数据准备、编译与权重读写。重载逐元素核对输出，重复训练的三份权重均逐字节一致。

Measured once on Windows x86-64, i7-12700H, Rust 1.100.1, release with LTO disabled and eight codegen units. Times include training updates and the full held-out forward pass respectively. They exclude preparation, compilation and weight I/O. All predictions matched after reloading. A repeat on this machine reproduced all three weight files byte for byte. Timings and floating-point results may vary across builds.
