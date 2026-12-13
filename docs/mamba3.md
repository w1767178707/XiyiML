# Mamba-3 CPU

`nn::Mamba3` 是可训练的状态空间混合层。输入和输出都为 `[批量, 时间, 模型宽度]`，支持 F32、F64。每次普通 `forward` 从零状态开始。使用 `Sequential`、`Residual`、归一化层、嵌入和任务头组成完整模型。

## 训练、保存与加载

在源码根目录运行[延迟信号预测示例](../examples/mamba3.rs)。训练使用 Adam，预测重新构建模型，加载权重并比较整段与逐步输出。

```shell
cargo run --release --locked --offline --example mamba3 -- train mamba3.safetensors
cargo run --release --locked --offline --example mamba3 -- predict mamba3.safetensors
```

## 自定义网络

```rust
use xiyiml::{
    nn::{Linear, Mamba3, Mamba3Config, Module, Residual, Sequential},
    optim::{Adam, Optimizer}, random::Rng, loss, Result, Tensor,
};

fn main() -> Result<()> {
    let mut rng = Rng::new(42);
    let cfg = Mamba3Config {
        d_state: 16,
        headdim: 8,
        ngroups: 2,
        mimo_rank: Some(2),
        outproj_norm: true,
        ..Mamba3Config::new(16)
    };
    let model = Sequential::new()
        .add(Residual { branch: Mamba3::new(cfg, &mut rng)? })
        .add(Residual { branch: Mamba3::new(cfg, &mut rng)? })
        .add(Linear::new(16, 1, true, &mut rng)?);
    let mut optimizer = Adam::new(model.trainable_parameters()?, 0.001)?;
    let x = Tensor::new((0..192).map(|i| (i % 9) as f64 / 9.).collect(), [2, 6, 16])?;
    let target = x.mean_dim(2, true)?;
    optimizer.zero_grad();
    loss::mse(&model.forward(&x)?, &target)?.backward()?;
    optimizer.step()
}
```

| 参数 | 含义 |
|---|---|
| `d_model`、`expand`、`headdim` | 内部宽度为前两者之积，须能被每头宽度整除。默认每头宽度取不超过 64 且能整除默认内部宽度的最大二次幂。 |
| `ngroups` | B、C 共享的组数，须能整除头数。 |
| `d_state`、`rope_fraction` | 偶数状态宽度，旋转比例可选 0.5 或 1.0，至少旋转一对通道。 |
| `mimo_rank` | `None` 使用 SISO 和交错旋转。 `Some(r)` 使用 r 路 MIMO 投影和分半旋转。 |
| `outproj_norm` | 在输出门控前对每个头做 RMS 归一化。 |
| `dt_min`、`dt_max`、`dt_init_floor`、`a_floor` | 时间步的对数均匀初始化范围、初始下界与衰减幅值下界。 |

## 分块与在线推理

```rust
use xiyiml::{Result, Tensor, nn::{Mamba3, Mamba3Config, Module}, no_grad, random::Rng};

fn main() -> Result<()> {
    let model = Mamba3::new(Mamba3Config::new(8), &mut Rng::new(12))?;
    let x = Tensor::new((0..48).map(|i| i as f64 / 48.).collect(), [1, 6, 8])?;
    no_grad(|| -> Result<()> {
        let (prefix, cache) = model.forward_sequence(&x.narrow(1, 0, 5)?, None)?;
        let (last, _) = model.step(&x.select(1, 5)?, Some(&cache))?;
        let y = Tensor::concat(&[prefix, last.unsqueeze(1)?], 1)?;
        for (a, b) in y.data().iter().zip(model.forward(&x)?.data()) {
            assert!((a-b).abs() < 1e-9);
        }
        let (_, independent) = model.forward_packed(&x.reshape(&[6,8])?, &[0,2,6])?;
        assert_eq!(independent.len(), 2);
        Ok(())
    })
}
```

每一层、每条流需独立保留 `Mamba3State`，包含累积角度、状态矩阵、上一个旋转键及投影前的值。训练时直接传递可跨块求导，调用 `detach()` 截断历史。参数更新、加载新模型、更换批次顺序后应重建相应缓存。SafeTensors 文件保存权重，配置和在线流缓存由调用方管理。

`nn::functional` 提供 `heavy_tail_activation`、`mamba3_angles`、`mamba3_rotary`、`mamba3_coefficients`、`mamba3_scan`。扫描的 Q、K 为 `[B,T,H,R,N]`，V 为 `[B,T,H,R,P]`，系数为 `[B,T,H,3]`，初始状态与前一时刻 VᵀK 都为 `[B,H,P,N]`。计算按时间递推，每个头在反向传播时分块重算。二阶求导通过可微分运算重放。

本模块采用[官方 Mamba-3 的参数布局](https://github.com/state-spaces/mamba/blob/e9594ce1c732d97440f0332fdc43170a2294dbfa/mamba_ssm/modules/mamba3.py)。[测试](../tests/ann_mamba3.rs)比较独立 CPU 方程的结果与梯度，覆盖合成小模型。未验证完整预训练语言模型的权重转换。混合精度上下文中按当前模型的 F32 或 F64 精度执行。

## English

Use `nn::Mamba3` in a custom `Module` or stack residual mixers as shown above. Input and output use batch-first `[B,T,D]` layout. Match the F32 or F64 model dtype. The example trains a delayed-signal predictor, saves SafeTensors weights, and checks token-wise decoding after a fresh load.

Choose `mimo_rank: None` for interleaved SISO rotation or `Some(r)` for split-half MIMO rotation. The expanded width must be divisible by the head width, and the head count by `ngroups`. Use an even state width and a rotary fraction of 0.5 or 1.0. Optional output normalization runs independently per head before the SiLU gate.

Use `forward_sequence` to continue a chunk, `step` for a single `[B,D]` token, and `forward_packed` for independent sequences with strictly increasing offsets from zero to the total token count. Keep one cache per stream and layer. Carry it directly for connected gradients, call `detach` for truncated backpropagation and use `no_grad` during decoding. Rebuild the cache when parameters or batch order change. Weight files require the matching configuration.
