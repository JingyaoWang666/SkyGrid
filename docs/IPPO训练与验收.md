# SkyGrid 参数共享 IPPO 的训练与验收

任务二已完成算法实现和短程训练验证。2026 年 12 月 12 日在 Windows x64、Python 3.12.10、PyTorch 2.10.0 CPU 版和 MSVC Release 环境下测试。训练使用任务一的环境 V2、编码 V2、策略接口 V1 和团队奖励 V1。任务三的正式权重和独立验证数据见 [IPPO 正式训练与验证](IPPO正式训练与验证.md)。

## 短程训练结果

本次用种子 42 初始化训练程序。每轮收集 6 局，每张地图各 2 局，使用同一对局种子交换 A、B 方，对手为 Rule。共训练 4 轮、24 局、2,184 个 Tick，获得 9,849 条棋子决策，执行 160 次 Adam 参数更新。按掩码选择的移动没有触发地形碰撞。

| 更新轮次 | 累计决策数 | 本轮每局平均团队回报 | 策略损失 | 价值损失 | 近似 KL |
|---:|---:|---:|---:|---:|---:|
| 1 | 2,493 | −25.417 | −0.00501 | 18.440 | 0.00121 |
| 2 | 5,909 | −22.875 | −0.00791 | 8.968 | 0.00441 |
| 3 | 7,666 | −25.958 | −0.00090 | 12.132 | 0.00090 |
| 4 | 9,849 | −24.542 | −0.00282 | 14.877 | 0.00076 |

与初始化相比，Actor 参数变化的 L2 范数为 1.0109，Critic 为 3.5924。训练指标均为有限数。第 2 轮和第 4 轮各在同一组 6 局验证场景上使用确定性动作，两次均为 0 胜 6 负，平均回报分别为 −26.167、−26.417。当前权重只用于验证训练和恢复流程。样本量不足以判断收敛或对战能力，正式训练需要独立调参和扩大验证规模。

从第 2 轮检查点恢复并继续至第 4 轮，模型参数、优化器状态、随机数状态、累计计数和训练日志（除耗时）与连续训练逐项一致。重新加载末轮权重后，逐局验证结果也完全一致。完整游戏构建通过 6 组 CTest，其中 IPPO 套件含 22 项测试。[机器可读验收数据](../training/results/ippo-task2.json) 保留配置、代码和环境程序的 SHA-256、参数变化、逐轮指标与验证汇总。

## 网络和动作

每个决策 Tick 把所有在场棋子的观测组成一个批次。ID 仅用于分发动作和连接相邻决策帧。所有棋子使用同一个 Actor 和同一个局部 Critic，两个网络各自拥有参数。训练和推理均不读取 MAPPO 的全局状态。

| 网络 | 输入 | 隐藏层 | 输出 | 参数数 |
|---|---:|---|---|---:|
| Actor | 639 | 128 Tanh → 128 Tanh | 36 个动作分数 | 103,076 |
| Critic | 639 | 128 Tanh → 128 Tanh | 1 个局部价值估计 | 98,561 |

Actor 输出依次为第一步的 5 个分数、按第一步方向分行的 5×5 个第二步分数、最后一个动作头的 6 个分数。先按掩码排除不可选动作，再在各分布内做归一化。训练时采样，验证时逐头选择最大概率动作。模型侧使用己方坐标，B 方转换仅由环境客户端执行。

令三项动作为 `a₁, a₂, a₃`，局部观测为 `o`。每条经验保存完整掩码、动作、行为策略联合对数概率和旧价值。更新时对同一动作重新计算

$$
\log \pi(a\mid o)=\log \pi_1(a_1\mid o)+\log \pi_2(a_2\mid o,a_1)+\log \pi_3(a_3\mid o).
$$

第二步的熵对所有可达首步按其概率求加权平均。不可达首步的条件行即使全空也不会产生无效数值。仅有一种选择的动作头不贡献熵。

## 轨迹和更新

每枚在场棋子获得同一时刻的团队奖励。对局统计每步只加一次团队奖励。优势估计沿同一 ID 的连续轨迹逆序计算。

$$
\delta_t=r_t+\gamma m_t V(o_{t+1})-V(o_t),\qquad
A_t=\delta_t+\gamma\lambda m_t A_{t+1}.
$$

只有下一步同一枚棋子仍在场且棋局继续时，`mₜ` 为 1。退场、基地终局、1200 Tick 时限均截断轨迹。新棋子从出生当步开始采样。空队时执行 `step({})` 继续推进，不生成虚构样本。每次更新都收集完整棋局，不跨对局或跨轮次拼接同编号棋子。

价值目标为原始优势加旧价值。策略优势在整个采样批次上归一化，使用联合概率比的 PPO-Clip 目标，再加价值损失并减去熵奖励。每个 epoch 重新打乱样本，保留最后不足一个批次的数据。训练会检查非有限数值并裁剪梯度。小批次近似 KL 超阈值时停止本轮剩余优化。

| 默认配置 | 数值 |
|---|---|
| 折扣因子、GAE 系数 | 0.99、0.95 |
| Adam 学习率、epsilon | 0.0003、0.00001 |
| PPO 裁剪范围 | 0.2 |
| 价值损失、熵奖励系数 | 0.5、0.01 |
| 每轮优化遍数、小批次大小 | 4、256 |
| 梯度范数上限、KL 阈值 | 0.5、0.03 |

## 运行与复现

以下 PowerShell 命令在项目根目录运行。本机已有 `.venv` 和 `build-rl/Release/skygrid_env.exe`。新环境可用 Python 3.12，训练程序最低要求 Python 3.10。无图形环境的构建方法见 [训练交接](../training/HANDOFF.md)。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r training/requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_ippo*.py" -v
```

复现本次短训、从第二轮恢复、独立验证末轮权重时，各用一个新目录。省略 `--output` 会自动创建带时间戳的目录。`--env` 可以指定其他已编译的环境程序。

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m training.train_ppo --updates 4 --save-every 2 --eval-every 2 --output training/runs/demo
& $python -m training.train_ppo --resume training/runs/demo/update-000002.pt --updates 4 --eval-every 2 --save-every 2 --output training/runs/demo-resumed
& $python -m training.train_ppo --evaluate training/runs/demo/latest.pt --eval-pairs 3 --output training/runs/demo-eval
```

`--updates` 表示包括已完成轮次在内的目标轮数。省略时增加 4 轮。`--maps` 可选 `Canyon Plains Mountains`，`--opponents` 可选 `rule random`。默认只用 Rule。`--eval-pairs 0` 在训练中关闭验证。`--help` 列出可调超参数。当前虚拟环境使用 CPU。CUDA 路径需要支持 CUDA 的 PyTorch，本轮未测试。

训练对局种子从 0–899 中选择，验证从 900 开始，最多 100 对，每对双方换边。1000–1019 留给任务六。验证用确定性决策，训练用随机采样，两种回报分开记录。

## 文件和恢复规则

| 文件 | 内容 |
|---|---|
| `run.json` | 参数、版本、源文件与模拟器摘要、起始进度 |
| `metrics.jsonl` | 每轮采样、每局统计、损失、熵、KL、梯度、优化次数 |
| `validation.jsonl` | 每次验证的配对局结果和汇总 |
| `latest.pt` | 最近一次完成更新的检查点，采用临时文件写入后替换 |
| `update-000002.pt` 等 | 按指定间隔和末轮保存的检查点 |
| `best.pt`、`best.json` | 当前目录验证胜率最高的模型与结果，胜率相同取平均回报较高者 |
| `summary.json` | 训练结束后的累计进度与本次耗时 |
| `evaluation.json` | 独立加载模型后的验证明细 |

续训沿用检查点中的超参数、模型、Adam 状态、随机数状态和累计进度，并核对模拟器摘要、PyTorch 版本及设备类型。新目录独立记录本段最佳模型，之前目录的检查点原样保留。日志先于验证落盘，验证意外中断后仍可加载已完成更新。`training/runs/` 已排除在 Git 跟踪范围外，交付权重时需单独附带对应文件。

## 代码入口

[训练主程序](../training/train_ppo.py) · [共享网络](../training/ippo/model.py) · [对局采样和 GAE](../training/ippo/rollout.py) · [PPO 优化](../training/ippo/optimizer.py) · [模型管理](../training/ippo/checkpoint.py) · [双阵营验证](../training/ippo/evaluate.py)
