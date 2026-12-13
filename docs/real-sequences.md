# 真实序列训练 / Real sequence experiments

[训练和评估 / Train and evaluate](../examples/real_sequences.rs) · [准备与校验 / Prepare and verify](../tools/prepare_sequences.py)

在源码根目录运行。首次下载用 Python 3.11 标准库，逐份核对 SHA-256，原始文件保存在 `data/sequences/sources`。后续可断网复跑。模型训练和评估均由单线程 Rust CPU 完成。数据目录包含短信原文，请勿上传。

Run from the source root. The Python 3.11 standard library downloads each file and checks its SHA-256. The cache under `data/sequences/sources` supports offline repeats. Training and evaluation use single-threaded Rust on CPU. Keep the data directory private because it contains original messages.

```sh
python tools/prepare_sequences.py data/sequences
cargo run --release --locked --offline --example real_sequences -- train data/sequences
cargo run --release --locked --offline --example real_sequences -- eval data/sequences
```

只运行一项时，在三条命令末尾都加上同一任务名。训练会在数据目录写入对应的 `<任务名>.safetensors`，请使用专用目录。程序以不同初值重建模型，检查加载前后的全部留出预测逐位一致。单独运行 `eval` 可复评已有权重。

To run a single task, append the same task ID to all three commands. Use a dedicated directory for the generated `<task>.safetensors` files. Training rebuilds the model with a different seed and checks every held-out prediction for bitwise equality after reloading. Use `eval` alone to score existing weights.

## 实测与复现 / Results and replication

| 任务 / ID | 网络 / Model | 训练及测试目标 / Train and test targets | 评估 / Held-out result | 训练秒数 / Train s |
|---|---|---:|---|---:|
| `air` | Mamba-3 | 96 / 24 | MAE 15.38170 · RMSE 17.79575 | 0.268 |
| `power` | GRU | 67 / 1,029 | 992/1,029 · 96.40% | 0.065 |
| `sms` | Transformer | 4,513 / 1,061 | 1,033/1,061 · 97.36% · spam F1 0.89781 | 5.136 |
| `alice` | LSTM | 132,657 / 11,683 | Perplexity 10.68667 · 3.41774 bits/char | 5.071 |

本次在 Windows x86-64、i7-12700H、Rust 1.100.1 上运行，使用 release 构建，关闭 LTO，代码生成单元数为 8。训练耗时从首轮到末轮，包含 Adam 更新，排除数据读取、编译、保存和评估。另一次从空目录下载重训，四个文件的哈希均与首次相同。其他平台的浮点末位和耗时可能不同。

Recorded on Windows x86-64 with an i7-12700H and Rust 1.100.1 in release mode, LTO disabled and eight codegen units. Timings include Adam updates across all epochs and exclude loading, compilation, saving and evaluation. A second download and training run in a clean directory reproduced all four weight hashes. Floating-point rounding and timings may vary across platforms.

| 任务 / ID | 轮数 / Epochs | 批量 / Batch | Adam 学习率 / LR | 首末轮平均损失 / Mean loss, first → last |
|---|---:|---:|---:|---:|
| `air` | 36 | 24 | 0.006 | 1.731286 → 0.148629 |
| `power` | 25 | 32 | 0.01 | 0.776889 → 0.036856 |
| `sms` | 5 | 64 | 0.005 | 0.292462 → 0.029628 |
| `alice` | 3 | 64 | 0.01 | 3.129604 → 2.396444 |

初始化和分类训练样本打乱均使用种子 131，每轮批次顺序由种子 132 的生成器控制。权重为 F64。航空预测优化均方误差，其余任务优化自然对数交叉熵。无验证集和早停，按固定轮数训练。

Model initialization and the initial classification shuffle use seed 131. A generator seeded with 132 shuffles batches each epoch. Parameters use F64. Forecasting minimizes MSE and the other tasks minimize cross-entropy in nats. All runs use fixed epochs without a validation split or early stopping.

## 数据和划分 / Data and splits

### air · [AirPassengers](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/AirPassengers.html)

取 [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/doc/datasets/AirPassengers.html) 全部 144 个月，单位为千人。前 24 个月用于构建回看窗口。1949 至 1958 年数据用于训练，1959 至 1960 年逐月预测。每次用前 12 个月的同比和环比对数变化、月份正弦和余弦拟合下一月的十倍同比对数变化。还原到千人评估，去年同月基线 MAE 为 47.58333。

All 144 monthly observations are in thousands of passengers. The first 24 months provide context. Training ends in December 1958. The model predicts each month of 1959–1960 from the preceding 12 months of log growth and seasonal sine/cosine features. It estimates ten times the log year-on-year ratio. Each step uses actual prior observations. On the original scale, using the same month last year yields MAE 47.58333.

### power · [ItalyPowerDemand](https://www.timeseriesclassification.com/description.php?Dataset=ItalyPowerDemand)

保留官方划分。GRU 读取每天的 24 点用电曲线，线性层结合所有时刻的隐藏状态，区分十月至三月和四月至九月。

The official split is unchanged. A GRU processes each 24-point daily electricity profile. A linear head reads all hidden states to distinguish October–March from April–September.

### sms · [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

保留 5,574 条短信。每条取前 24 个小写 ASCII 字母数字词，经 SHA-256 映射到 1 至 4,095，空余位置用 0 填充。按完整输入编号串的哈希分组，首字节小于 51 的组分配到测试集。重复输入不会跨集。训练和测试分别有 609 和 138 条垃圾短信。编码器含双头注意力和位置编码，均值读出包括可学习的填充词。

All 5,574 messages are retained. The first 24 lowercase ASCII alphanumeric words are hashed into IDs 1–4,095 with SHA-256 and padded with zeros. Examples whose space-separated ID string hashes to a first byte below 51 go to the test set. Identical inputs stay together. Train and test contain 609 and 138 spam messages respectively. A two-head encoder uses positional features and mean pooling including the learned padding token. Hash collisions and truncation limit the representation.

### alice · [Alice’s Adventures in Wonderland](https://www.gutenberg.org/ebooks/11)

使用 [GITenberg ASCII 版本](https://github.com/GITenberg/Alice-s-Adventures-in-Wonderland_11) 十二章正文，从第一章标题至 THE END，换行统一为 LF。训练取前十一章 132,658 个字符，测试取末章 11,684 个字符。每个分段的首字符只作输入。每 32 步重置一次状态，末尾不足 32 步也计入。困惑度按所有目标字符的平均交叉熵取指数。

The full twelve-chapter text spans the first chapter heading through THE END, with LF line endings. Train on chapters I–XI (132,658 characters) and test on chapter XII (11,684). Only the first character in each split lacks a prediction target. Reset recurrent state every 32 steps, keeping the final partial window. Perplexity is the exponential of mean cross-entropy over all target characters.
