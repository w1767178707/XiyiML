# 从 XiyiML 的 NIR 文件转换到 Lynxi 或 Lava-DL

`tools/snn_hardware.py` 读取 `NirGraph::save` 写出的 NIR 1.0 HDF5 文件。结构检查只需 Python 3、NumPy 和 h5py。转换还需要互相兼容的 PyTorch 和 SpikingJelly。Lava-DL 需要 `lava.lib.dl.slayer`，Lynxi 离线编译需要厂商提供的 `lyngor` 和 `lynpy`。建议使用独立 Python 环境。

## 生成示例并检查结构

```powershell
cargo run --example snn_export_nir -- spikes.nir
python tools/snn_hardware.py spikes.nir --dt 0.001 --target lynxi --check
python tools/snn_hardware.py spikes.nir --dt 0.001 --target lava --check
```

示例输入为三个特征，经过无偏置 Linear 和硬复位 IF，输出两个通道。务必使用导出时相同的时间增量 `--dt`。脚本按 NIR 的有向边恢复拓扑，检查各层张量形状、权重、阈值、复位和离散系数。IF 要求 `r = 1/dt`。LIF 使用 `tau = tau_nir/dt`，并用 `r` 区分是否衰减输入。LIF 的 `r = 1` 时文件无法独立验证导出用的时间增量。

## 在主机上运行转换后的模型

```powershell
python tools/snn_hardware.py spikes.nir --dt 0.001 --target lynxi --steps 8 --batch 2 --simulate
python tools/snn_hardware.py spikes.nir --dt 0.001 --target lava --steps 8 --batch 2 --simulate
python -m unittest discover -s tools -p test_snn_hardware.py -v
```

`--simulate` 在 CPU 上用全零输入执行一次转换后的模型并检查输出形状。单元测试使用非零输入检查阈值、复位和跨步累积。Lynxi 的这一步只依赖 SpikingJelly 的主机转换模块。Lava-DL 需要安装 Slayer 才能创建实际的层。

在 `tools` 目录下可以直接导入 Python 接口。Lynxi 输入先把时间优先序列的前两维合并为 `[T*B, ...]`。对于示例网络，下面的三帧输入会得到 `[[0, 0], [1, 0], [0, 1]]`。

```python
import torch
from snn_hardware import load_nir, to_lynxi

net = load_nir("../spikes.nir", dt=0.001)
model = to_lynxi(net, steps=3)
x = torch.tensor([[0.5, 0., 0.], [0.5, 0., 0.], [0., 1., 0.]])
with torch.no_grad():
    print(model(x))
```

## 在有 SDK 的环境导出

```powershell
python tools/snn_hardware.py spikes.nir --dt 0.001 --target lynxi --steps 8 --output spikes_lynxi
python tools/snn_hardware.py spikes.nir --dt 0.001 --target lava --steps 8 --scale 64 --output spikes.net
```

- Lynxi 调用 `activation_based.lynxi_exchange.to_lynxi_supported_module`，并由 `compile_lynxi_model` 生成指定输入形状的离线模型。原生 PyTorch Linear 可以直接处理合并后的时间和批次维度。
- Lava-DL 调用 `activation_based.lava_exchange.to_lava_blocks`。先以 `[B, ..., T]` 输入执行一次，让 Slayer 初始化输出形状，再调用各块的 `export_hdf5` 写入 `layer/<index>`。量化会改变部分数值，需用目标数据和硬件复核。
- 输出路径必须是新路径。缺少 SDK、输入结构不匹配或未提供可用接口会报错。已在主机上验证 Lynxi 模型转换及 Lava-DL 0.6.0 文件导出和读回。Lynxi 离线编译与物理芯片运行仍待验证。

## 读回 Lava-DL 文件并检查时序

从项目根目录读回上面导出的 `spikes.net`。输入的最后一维是时间。示例将四步拆成一次单步调用和一次三步调用，验证累积状态能跨调用保留。

```python
import torch
from tools.snn_hardware import reload_lava

model = reload_lava("spikes.net")
x = torch.tensor([[[0.75, 0.625, 0., 1.25], [0., 0., 1.25, 0.], [0., 0., 0., 0.]]])
with torch.no_grad():
    spikes = torch.cat((model(x[..., :1]), model(x[..., 1:])), dim=-1)
assert spikes.tolist() == [[[0., 1., 0., 1.], [0., 0., 1., 0.]]]
```

`reload_lava` 面向此桥导出的模型。它启用持续状态，并恢复转换时的 `delay_shift=False`。Slayer 0.6.0 的默认读取器会给 Dense 层增加一帧延迟，文件没有保存该配置。读回工具也补充了该版本读取器缺少的无偏置 CUBA 卷积构造逻辑。测试覆盖 Linear → IF 和 Conv2d → IF → Flatten → Linear → LIF，逐帧对比导出前的 Slayer 模型与读回后的输出。新序列需要独立状态时，请重新调用 `reload_lava`。

### 阈值与量化

示例在 `--scale 64` 下导出为权重 `[[64, 0, -32], [0, 64, 16]]`、`vThMant=64`、`iDecay=4096`、`vDecay=0`。工具会拒绝量化后阈值降为零的配置。调整 `--scale` 后请重新执行 `--check` 并用非零输入核对发放时间。

阈值为 1 时，让示例第一通道依次收到 `[0.5, 0.5, 0, 1]`。主机上可以选择两种比较方式。

| 模式 | 复位和发放条件 | 示例输出 |
| --- | --- | --- |
| 默认 `slayer` | SpikingJelly 2.1.0 和 Slayer 0.6.0 的 CUBA 使用阈值加上 `0.01 / s_scale` | `[0, 0, 0, 1]` |
| `inclusive` | XiyiML IF/LIF 和 Lynxi 主机模型在电压恰好达到阈值时发放 | `[0, 1, 0, 1]` |

```python
import torch
from tools.snn_hardware import reload_lava

x = torch.tensor([[[0.5, 0.5, 0., 1.], [0., 0., 0., 0.], [0., 0., 0., 0.]]])
model = reload_lava("spikes.net", threshold_mode="inclusive")
with torch.no_grad():
    spikes = torch.cat([model(x[..., :2]), model(x[..., 2:])], dim=-1)
assert spikes[0, 0].tolist() == [0., 1., 0., 1.]
```

转换前的主机模型使用 `to_lava(net, threshold_mode="inclusive")`，命令行使用 `--target lava --simulate --threshold-mode inclusive`。Rust 的 `snn::exchange::lava::CubaLif` 可调用 `.with_threshold_mode(lava::ThresholdMode::Inclusive)`。选择该模式会同时修改复位与发放判定，保持阈值尾数不变。默认参数下，距阈值低一个状态刻度（1/4096）时仍不会发放。

这个选项仅影响主机模拟。Lava-DL 文件不保存该比较模式，读回时需要再次指定。物理芯片的比较逻辑与权重量化仍需单独验证。转换工具拒绝对 `--output` 使用 `inclusive`，以免把主机结果误当成硬件行为。

## 逐帧核对外部设备输出

从复位状态开始，保存送入设备的实际输入和同次运行的完整输出，使用 `numpy.savez("trace.npz", inputs=x, outputs=y)`。Lynxi 按时间优先展开为 `[T*B, ...]`，Lava 使用 `[B, ..., T]`，输入与输出各自采用对应的帧形状。先将原始整数按部署时的量化比例还原为模型数值。输入应能使至少一个输出神经元发放，并包含静默帧或临界值，以便检查时序。

```powershell
python tools/snn_hardware.py spikes.nir --dt 0.001 --target lava --steps 4 --batch 2 --scale 64 --verify-capture trace.npz
```

工具为每次对照新建 CPU 模型，逐元素严格比较，报告差异数量、首个差异的数组下标及两个值。缺失数组、维度错误、非有限数值、零输入或全部静默的结果均无法通过。Lava 可以加 `--threshold-mode inclusive` 核对等于阈值时发放的参考行为。通过只说明该份记录与所选参考一致。记录来源、硬件型号、固件、模型版本和实机执行日志需另外留存。

## 支持范围

| 结构 | Lynxi 主机转换 | Lava-DL 转换入口 |
| --- | --- | --- |
| Linear、Affine、非分组 Conv2d | 支持偏置 | 仅无偏置或全零偏置，每个突触层后须紧跟 IF 或 LIF |
| IF、LIF | 零硬复位，LIF 支持两种输入衰减方式 | 零硬复位，LIF 仅接受不衰减输入 |
| 整帧 Flatten | 支持 | 支持 CHW 输入 |
| AvgPool2d | 支持 | 拒绝，Slayer 使用求和池化，见 [SpikingJelly 的池化转换说明](https://spikingjelly.readthedocs.io/_/downloads/zh-cn/0.0.0.0.14/pdf/#page=396) |

该桥当前接受单链、单输入、单输出的模型。权重会转为 F32。分支、嵌套图、逐神经元不同阈值、非零复位、CubaLIF、Delay、SumPool2d、Scale 和其他未映射算子会明确报错。
