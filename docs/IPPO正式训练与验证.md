# IPPO 正式训练与验证

2026 年 12 月 12 日，任务三完成。选用 [task3-dense 第 80 轮模型](../training/results/ippo-v1/ippo.pt)。模型锁定后，在与训练和筛选分开的 120 局中对 Rule **80 胜、39 负、1 平，胜率 66.7%**。唯一的平局来自 1200 Tick 超时。任务二的第 4 轮短训模型在相同场景中 120 局全负。

## 哪些地图表现好

每张地图使用 20 个种子，每个种子交换 A、B 各打一局。两个模型逐局匹配种子、地图、对手和阵营。胜率以全部对局为分母。各列回报均采用原始团队奖励 V1。

| 地图 | A 方获胜 | B 方获胜 | 合计胜 / 负 / 平 | 胜率 | 局均回报 | 局均 Tick |
|---|---:|---:|---:|---:|---:|---:|
| 平原 Plains | 17/20 | 17/20 | 34 / 6 / 0 | 85.0% | 26.32 | 162.3 |
| 峡谷 Canyon | 14/20 | 17/20 | 31 / 9 / 0 | 77.5% | 21.84 | 165.2 |
| 山地 Mountains | 5/20 | 10/20 | 15 / 24 / 1 | 37.5% | 2.84 | 277.9 |
| **合计** | **36/60** | **44/60** | **80 / 39 / 1** | **66.7%** | **17.00** | **201.8** |

山地占了 39 场失利中的 24 场，尤其是山地 A 方仅赢 5 局。全图 A 方胜率为 60.0%，B 方为 73.3%。60 对换边对局中，32 对两局都赢，16 对各赢一局，11 对两局都输，另有 1 对一负一平。两份模型的地形碰撞次数均为 0。任务二模型局均回报 −25.625，局均 77.5 Tick。

这些数据衡量同一引擎下对 Rule 的表现。实验只使用一种模型初始化种子，且同种子两局存在关联。结果不代表面对其他策略或所有随机初始化时的胜率，最终横向对比保留给任务六。

[分组汇总](../training/results/ippo-v1/holdout.json) · [正式模型逐局明细](../training/results/ippo-v1/holdout-ippo.json) · [短训模型逐局明细](../training/results/ippo-v1/holdout-task2.json)

## 如何选定权重

五组都从种子 42 初始化，使用局部观测和共享参数，每轮训练 6 局，三张地图轮换并交换阵营。用真实的 C++ 无图形游戏进程采集数据，训练时按掩码采样，验证时各动作头按掩码选最大概率动作。每 20 轮保存一次编号检查点。

| 阶段 | 对局种子 | 用途 |
|---|---|---|
| 训练 | 0–899 | 每对换边对局从范围内伪随机抽取，允许重复 |
| 组内选择 | 900–905 | 每 20 轮重复同一组 12 局，先比胜率，再比平均回报 |
| 配置筛选 | 906–929 | 每组的最佳权重各打相同 48 局，先比胜率，再比负局数少，最后比平均回报 |
| 独立验证 | 930–989 | 先写入选定权重及 SHA-256，再对正式模型与任务二短训模型各验证 120 局 |
| 后续对比 | 1000–1019 | 任务三未使用 |

五组合计 **560 轮、3,360 局、645,597 Tick、3,226,454 条棋子决策、36,041 次 Adam 更新**。另有 336 局组内选择和 240 局配置筛选。各组训练时长和决策数不同，多个超参数同时变化，无法据此单独归因于某个参数。

| 组别与训练曲线 | 随机采样训练胜局 | 决策数 | 入选轮次 | 组内胜局 | 筛选胜 / 负 / 平 | 筛选胜率 | 筛选局均回报 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [reference](../training/results/ippo-curves/task3-reference.svg) | 0/720 | 468,863 | 60 | 5/12 | 11 / 36 / 1 | 22.9% | −6.11 |
| [tuned](../training/results/ippo-curves/task3-tuned.svg) | 0/720 | 387,627 | 20 | 1/12 | 6 / 42 / 0 | 12.5% | −10.01 |
| [credit](../training/results/ippo-curves/task3-credit.svg) | 0/720 | 631,095 | 60 | 4/12 | 5 / 43 / 0 | 10.4% | −12.69 |
| [progress](../training/results/ippo-curves/task3-progress.svg) | 14/720 | 1,019,305 | 60 | 7/12 | 24 / 23 / 1 | 50.0% | 11.33 |
| [dense](../training/results/ippo-curves/task3-dense.svg) | 164/480 | 719,564 | 80 | 11/12 | 34 / 14 / 0 | **70.8%** | **18.93** |

## 训练信号和稳定性

默认奖励保持 V1。后两组额外使用 `--progress-coef`，仅在采集训练轨迹时将团队进度乘以系数后加到 GAE 的即时奖励。进度是前后两个决策帧都在场的己方棋子到对方基地的曼哈顿距离减少量之和，单位为格，远离时为负。出生、退场和终局清空观测不会直接贡献进度。实现只读取 639 维局部输入，训练附加值单列为 `training_bonus`。该信号可能改变策略偏好，所有验证、曲线中的回报和模型筛选均不加此项。

| 组别 | 轮数 | 学习率 | γ | GAE λ | 价值系数 | 熵系数 | 梯度上限 | 小批次 | 进度系数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| reference | 120 | 0.0003 | 0.99 | 0.95 | 0.5 | 0.01 | 0.5 | 256 | 0 |
| tuned | 120 | 0.0008 | 0.99 | 0.95 | 0.5 | 0.02 | 1.0 | 256 | 0 |
| credit | 120 | 0.0007 | 0.995 | 0.97 | 0.1 | 0.003 | 0.5 | 256 | 0 |
| progress | 120 | 0.0007 | 0.98 | 0.90 | 0.1 | 0.01 | 0.5 | 512 | 0.15 |
| dense | 80 | 0.001 | 0.95 | 0.80 | 0.05 | 0.003 | 0.5 | 512 | 0.5 |

Actor 和局部 Critic 各有两层 128 单元 Tanh，共 201,637 个参数。PPO 裁剪范围 0.2，每轮最多优化 4 遍，小批次近似 KL 阈值 0.03。训练在 Windows x64、MSVC Release、Python 3.12.10、PyTorch 2.10.0+cpu、NumPy 2.2.6 下执行，每个训练进程使用一个 PyTorch 计算线程。未测试 CUDA。

![入选配置的训练与组内验证曲线](../training/results/ippo-curves/task3-dense.png)

图中橙点使用反复查看的 12 局组内场景。第 80 轮的 91.7% 只用于选择检查点，应以独立验证的 **66.7%** 报告效果。该组最初 60 局随机采样全负，局均回报 −22.36，最后 60 局赢 30 局，局均回报 +8.90。模型在训练中仍有波动，无法判断已充分收敛。

五组每轮 PPO 指标均为有限数，训练与组内验证均未发生地形碰撞。入选组有 9 轮因小批次 KL 超过阈值而提前结束该轮优化，全部 80 轮均成功更新。图中 KL 为轮内样本加权均值。训练、筛选和验证使用独立日志，重放和续训核对不计入上述训练或验证样本数。

## 交付与复现

[正式检查点](../training/results/ippo-v1/ippo.pt) 包含模型、优化器、超参数、进度和随机数状态。模型 SHA-256 为 `4e32af161f2c92337c593f581efff74585ca47e6e73130e4edc2a077500bab15`。推理时调用 `training.ippo.checkpoint.load_policy`，使用确定性动作和 B 方坐标镜像。图形界面的模型接入属于任务五。

完整工程通过 6 组 CTest，其中含 29 项 IPPO 测试。重新加载正式检查点后，12 局组内结果和 120 局独立验证的逐局记录完全一致。从第 60 轮续训到第 61 轮，除耗时外，该轮日志与连续训练一致。

[选择记录和参数](../training/results/ippo-v1/selection.json) · [复核记录](../training/results/ippo-v1/verification.json) · [五组原始日志](../training/results/ippo-v1/logs.zip) · [训练入口](../training/train_ppo.py) · [筛选与独立验证](../training/validate_ippo.py)

在项目根目录执行以下 PowerShell 命令。构建环境和 Python 依赖见 [环境交接](../training/HANDOFF.md) 和 [任务二记录](IPPO训练与验收.md)。仅复核正式权重时运行第一段即可，省略 `--output` 会自动新建结果目录。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m training.train_ppo --evaluate training/results/ippo-v1/ippo.pt --eval-start-seed 930 --eval-pairs 60
```

以下命令在新目录复现五组训练和选择。初始三组启动时尚未加入进度奖励选项，当前代码默认系数 0，兼容旧检查点。程序源码摘要随本轮开发有变化，原始摘要见各组 `run.json`。重建环境后若程序摘要变化，应在同一新构建下重新生成参与比较的检查点。

```powershell
$py = ".\.venv\Scripts\python.exe"
$out = "training/runs/reproduce-$(Get-Date -Format yyyyMMdd-HHmmss)"
$common = @("--save-every", "20", "--eval-every", "20", "--eval-pairs", "6")
& $py -m training.train_ppo @common --updates 120 --output "$out/task3-reference"
& $py -m training.train_ppo @common --updates 120 --output "$out/task3-tuned" --learning-rate 0.0008 --gae-lambda 0.90 --entropy-coef 0.02 --max-grad-norm 1.0
& $py -m training.train_ppo @common --updates 120 --output "$out/task3-credit" --learning-rate 0.0007 --gamma 0.995 --gae-lambda 0.97 --value-coef 0.1 --entropy-coef 0.003
& $py -m training.train_ppo @common --updates 120 --output "$out/task3-progress" --learning-rate 0.0007 --gamma 0.98 --gae-lambda 0.9 --value-coef 0.1 --entropy-coef 0.01 --progress-coef 0.15 --minibatch-size 512
& $py -m training.train_ppo @common --updates 80 --output "$out/task3-dense" --learning-rate 0.001 --gamma 0.95 --gae-lambda 0.80 --value-coef 0.05 --entropy-coef 0.003 --progress-coef 0.5 --minibatch-size 512
& $py -m training.train_ppo --updates 4 --save-every 2 --eval-every 2 --output "$out/task2"
$runs = @("reference","tuned","credit","progress","dense") | ForEach-Object { "$out/task3-$_" }
& $py -m training.validate_ippo @runs --baseline "$out/task2/latest.pt" --output "$out/validation" --workers 4
foreach ($dir in $runs) { & $py -m training.ippo.curves $dir "$dir/curves.svg" }
```

本机 `training/runs/task3-*` 保留各组 `best.pt`、`latest.pt` 和每 20 轮的编号检查点。训练目录不随 Git 跟踪。正式权重、原始日志压缩包和评估记录另存于 `training/results/ippo-v1/`。后续比较算法时，应统一进度奖励、训练预算、对手、地图及换边方案，并记录任何差异。
