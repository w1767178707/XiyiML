# 在同一设备上对照 SpikingJelly

从仓库根目录构建 [Rust 用例](../crates/xiyiml-gpu/examples/snn_compare.rs)，再用 [Python 驱动](../tools/compare_snn.py) 在同一台机器运行 SpikingJelly 2.1.0。需要 NumPy、PyTorch、SpikingJelly 的模型依赖以及 GPU 对照所需的 CUDA 和 Vulkan。CPU 模式使用同一个二进制，不会创建设备。下面以 PowerShell 为例。

```powershell
$env:CARGO_TARGET_DIR = Join-Path $env:LOCALAPPDATA "Temp/xiyi-wave5"
$env:CARGO_PROFILE_RELEASE_LTO = "false"
$env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = "16"
cargo build --release --locked --manifest-path crates/xiyiml-gpu/Cargo.toml --example snn_compare
$exe = Join-Path $env:CARGO_TARGET_DIR "release/examples/snn_compare.exe"
python -B tools/compare_snn.py --exe $exe --threads 4 --samples 15 --device cpu --out run
python -B tools/compare_snn.py --exe $exe --threads 4 --samples 15 --device gpu --trace-backend --out run
```

使用 `--torch-rounding` 可另测独立 FP16 PLIF 的 PyTorch eager 舍入模式。与 `--device gpu --torch-baseline` 一起使用，并为这组结果选择另一个输出目录。默认运行保留高精度累加。两种模式的标量梯度可能不同，比对工具会如实记录各自与两种参考的差异。合并排名时要求两轮使用相同模式。

在多个环境中对照不同参考后端时，给每轮指定不同的 `--out`。GPU 驱动取 PyTorch 所在 CUDA 卡的名称匹配 Vulkan 适配器，具体名称见 JSON 的 `gpu` 和 `vulkan`。同型号多张卡时应另行核实物理设备。若 Vulkan 不支持 `SHADER_F16`，不会生成 FP16 场景。

## 可选双精度与 PyTorch 对照

`--f64` 增加 IF、LIF、PLIF 的推理、反传、联合膜轨迹梯度和四段连续 LIF 反传。GPU 需要支持双精度。结果文件保留 64 位浮点值，误差容差为 `2e-10`。`--torch-baseline` 额外计时纯 PyTorch eager 实现，使用时间循环和 Sigmoid 替代梯度，独立于 SpikingJelly。18 项专用替代函数仍仅和 SpikingJelly 核对。该基准未使用 torch.compile 或 CUDA Graph。

下面的示例先运行 XiyiML，第二轮先运行参考实现。每轮和每个设备单独执行，避免跨设备争用。比较不通过时脚本仍会写出 CSV 和 JSON，并返回非零退出码。先查看 `status`、`torch_status` 和逐字段差异，再解读排名。

```powershell
$options = @('--exe', $exe, '--threads', '4', '--samples', '11', '--f64', '--torch-baseline', '--trace-backend')
foreach ($device in 'cpu', 'gpu') {
    python -B tools/compare_snn.py @options --device $device --out round1
    python -B tools/compare_snn.py @options --device $device --out round2 --reference-first "round1/$device.csv"
}
python -B tools/rank_snn.py round1 round2 --out ranking.csv
# 仅做 GPU 对照时可独立汇总，CPU 使用 --device cpu
python -B tools/rank_snn.py --device gpu round1 round2 --out gpu-ranking.csv
```

[排名脚本](../tools/rank_snn.py) 将各轮原始计时合并后取中位数。相对于各参考的加速比为参考耗时除以 XiyiML 耗时。`primary=1` 标识独立任务。胜率的分母保留对照异常或不匹配的任务，分子只统计所有轮次都通过校验且合并后更快的任务。`jelly_wins` 与 `torch_wins` 列统计逐轮更快的次数。控制台另列每轮都通过且更快的任务数。`xiyi_p95_us`、`jelly_p95_us` 和 `torch_p95_us` 给出所有原始计时合并后的 P95（微秒），按升序取第 `ceil(0.95 × 样本数)` 项，未测参考留空。样本少于 20 个时这就是最大耗时。不要把合并中位数胜率当成逐轮稳定胜率。同一目录不能传入两次，二进制、硬件、后端、样本数和舍入模式必须一致。`order` 仅对三方均通过的任务给出从快到慢的顺序。

排查长尾时，可按 `jelly_p95_speedup` 或 `torch_p95_speedup` 升序排序。小于 1 表示 XiyiML 的 P95 更长。排查可重复的慢项时，按 `jelly_slow20_runs` 或 `torch_slow20_runs` 降序排序。它们统计每个入口中，XiyiML 的中位耗时严格超过相应参考 1.2 倍的轮数。等于总轮数才表示每轮都慢了超过 20%。未测或校验未全部通过的参考在这些列留空。对照组切换顺序时，保留所有轮次，并记录机器是否有并行编译等负载。

## 阅读结果

- CSV 给出每项的计时中位数、比值、核对状态及最大绝对误差。JSON 保存原始纳秒计时与各张量的误差、失败元素数和长度。若有缺项或不匹配，程序写入明细后返回非零退出码。
- `--trace-backend` 在所有计时完成后另建用例，通过 PyTorch profiler 检查实际调用。只有观察到 `sj_*::native_*` 才记为 `sj_cuda`，其余为 `torch_cuda`。后端未跟踪时记为 `cuda_untraced`。全局选择不保证每个替代梯度都能进入融合路径。
- 二值脉冲逐元素精确匹配。其他输出要求有限，绝对误差不超过 `tol × (1 + |参考值|)`。F32 的 `tol` 为 `2e-4`，F16 为 `0.01`。PLIF 参数梯度、完整轨迹、初态梯度、输入和软标签梯度、训练后的参数分别核对。
- 时间包含调用、必要的梯度清零和 GPU 单次同步。数据构造、上传、结果读回、正确性检查、后端跟踪和 3 次预热均不计时。连续 SGD 的预热也会更新参数，两侧执行相同步数。检查最后一步更新前的损失和更新后的所有参数。用相同采样数才能复现最终权重。
- `chunks` 对照连续 4 次有状态调用的联合反传。`trace` 对照非零初态及每一帧的膜电位梯度。`network` 和 `sgd` 对照 Linear、LIF 或 PLIF、Linear 的推理和均方误差训练。
- `linear` 和 `conv` 在 SpikingJelly 侧使用稠密的同权重层。GPU 侧 `packed` 从现成位流计算，`event` 复用已生成的事件，`compact` 把从位流提取事件的成本算进每次调用。同一训练调用内的前向和反向通过 `gpu.batch` 共同提交，`compact` 的事件提取也在这一批中。三种形式共享同一参考计时。统计独立任务时只取一种表示，避免把一份参考计时计算三次。
- 调度、功耗和后台负载会影响单次同步延迟。默认先测 Rust。第二轮可以附加 `--reference-first run/gpu.csv` 并更换输出目录，先测 Python，再核对场景清单。两轮均应报告结果。脚本覆盖选定的即时执行场景，未测 CUDA Graph、训练数据加载或真实业务吞吐量。
