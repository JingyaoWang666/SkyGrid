# MAPPO 训练与验证

2026 年 12 月 12 日，任务四完成。正式模型选定为 [task4-dense 第 20 轮](../training/results/mappo-v1/mappo.pt)，已训练 120 局，采集 100,920 条决策，执行 828 次 Adam 更新。全组 80 轮均已跑完。锁定权重后，对 Rule 的 **120 局独立验证取得 67 胜、50 负、3 平，胜率 55.83%**。其中 2 局因达到 1200 Tick 超时，另 1 局为双方同时结束的平局。

## 哪些地图拉开了差距

| 地图 | MAPPO 胜 / 负 / 平 | MAPPO 胜率 | IPPO 胜率 | MAPPO 局均回报 | MAPPO 局均 Tick |
|---|---:|---:|---:|---:|---:|
| 平原 Plains | 40 / 0 / 0 | 100.00% | 85.00% | 33.58 | 145.83 |
| 峡谷 Canyon | 26 / 13 / 1 | 65.00% | 77.50% | 21.64 | 318.30 |
| 山地 Mountains | 1 / 37 / 2 | 2.50% | 37.50% | −11.01 | 408.83 |
| **全部** | **67 / 50 / 3** | **55.83%** | **66.67%** | **14.74** | **290.98** |

两种模型分别与 Rule 对战，每局的地图、对手、种子和阵营一致。与任务三的 IPPO 相比，MAPPO 在平原多赢 6 局，在峡谷少赢 5 局，在山地少赢 14 局，总计少赢 13 局，胜率低 10.83 个百分点。山地占 MAPPO 全部失利中的 37/50，且对局平均耗时最长。两个模型的地形碰撞计数均为零，仅凭该统计无法判断山地失利的具体原因。

MAPPO 作为 A 方为 36 胜、21 负、3 平，胜率 60.00%。B 方为 31 胜、29 负，胜率 51.67%。平原双方均为 20/20，峡谷为 15/20 与 11/20，山地为 1/20 与 0/20。每场平局计入分母。

[双模型验证汇总](../training/results/mappo-v1/holdout.json) · [MAPPO 逐局记录](../training/results/mappo-v1/holdout-mappo.json) · [IPPO 逐局复测](../training/results/mappo-v1/holdout-ippo.json) · [任务三报告](IPPO正式训练与验证.md)

## 模型如何使用信息

训练使用集中式训练、分散式执行（CTDE）。同队所有棋子共享一个 Actor 和一个 Critic。两个网络分别更新参数，Actor 从未接收全局状态。沿用 IPPO 的 639 维编码、条件动作掩码、B 方镜像与三个动作头。

| 网络 | 训练输入 | 两层隐藏层 | 输出 | 参数量 |
|---|---|---|---|---:|
| Actor | 本棋子 639 维局部观测 | 128 Tanh × 2 | 5 + 25 + 6 个动作分数 | 103,076 |
| 集中式 Critic | 本棋子 639 维局部观测与同帧 663 维全局状态 | 128 Tanh × 2 | 一个价值估计 | 183,425 |

全局状态包含决策时刻、两座基地、完整地形和双方棋子状态。采用 `V(o_i, s)` 让集中式 Critic 区分同一局面中的不同棋子。每个棋子退场时会单独结束轨迹，因此即使共享团队奖励，各自的价值目标仍可能不同。两网络共 286,501 个参数。执行只使用 103,076 个 Actor 参数。

1. 环境只在 MAPPO 训练中开启 `include_global_state=True`。采样器在执行动作前读取当前决策帧，按在场棋子 ID 分发局部输入，再为该帧的每条决策关联同一份团队状态。
2. 每轮收集 6 场完整对局，按连续 ID 计算 GAE。棋子退场、终局和超时均切断轨迹，空队时推进环境且不生成伪样本。全局状态与局部特征和动作使用同一个小批次索引打乱。
3. 训练阶段按掩码采样，选择模型和独立验证使用 `choose_actions(..., deterministic=True)`。这一接口只计算 Actor，逐头选择概率最高的合法动作。`act` 会额外计算训练所需的价值，MAPPO 在这一接口需要传入 `global_states`。

[网络](../training/ippo/model.py) · [采样和 GAE](../training/ippo/rollout.py) · [参数更新](../training/ippo/optimizer.py) · [模型管理](../training/ippo/checkpoint.py) · [局部验证](../training/ippo/evaluate.py)

## 实验设计

五组使用与任务三对应实验相同的初始化种子 42、超参数、训练轮数和场景序列。每轮在峡谷、平原、山地各取一个种子，A、B 换边各打一局，对手固定为 Rule。初始 Actor 权重一致。Critic 输入宽度不同，初始化消耗的随机数和后续轨迹也可能不同。按对局数对齐预算，实际决策条数和优化步数随局长变化。

| 组别与曲线 | 轮数 | 学习率 | γ | GAE λ | 价值系数 | 熵系数 | 梯度上限 | 小批次 | 进度系数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [reference](../training/results/mappo-curves/task4-reference.svg) | 120 | 0.0003 | 0.99 | 0.95 | 0.5 | 0.01 | 0.5 | 256 | 0 |
| [tuned](../training/results/mappo-curves/task4-tuned.svg) | 120 | 0.0008 | 0.99 | 0.90 | 0.5 | 0.02 | 1.0 | 256 | 0 |
| [credit](../training/results/mappo-curves/task4-credit.svg) | 120 | 0.0007 | 0.995 | 0.97 | 0.1 | 0.003 | 0.5 | 256 | 0 |
| [progress](../training/results/mappo-curves/task4-progress.svg) | 120 | 0.0007 | 0.98 | 0.90 | 0.1 | 0.01 | 0.5 | 512 | 0.15 |
| [dense](../training/results/mappo-curves/task4-dense.svg) | 80 | 0.001 | 0.95 | 0.80 | 0.05 | 0.003 | 0.5 | 512 | 0.5 |

PPO 裁剪范围 0.2，每轮优化最多 4 遍，单个小批次近似 KL 超过 0.03 会停止该轮剩余更新。后两组在 GAE 即时奖励上加入团队进度项。它按连续两帧均在场的棋子到对方基地的曼哈顿距离减少量求和，再乘以表中的进度系数。该项单独记录为 `training_bonus`。表格和曲线中的回报均为原始环境奖励 V1。

| 对局种子 | 用途 | 选择规则 |
|---|---|---|
| 0–899 | 训练 | 允许重复抽样，按同一场景换边 |
| 900–905 | 组内选择 | 每 20 轮重复 12 局，优先胜率，其次局均回报 |
| 906–929 | 组间筛选 | 每组候选使用相同 48 局，依次比较胜率、负局数少、局均回报 |
| 930–989 | 独立验证 | 写入所选模型和 SHA-256 后验证，每张地图 20 对共 40 局 |
| 990–992 | 执行一致性测试 | 三图双阵营，两个独立进程核对同一条轨迹 |
| 1000–1019 | 任务六 | 本次未使用 |

独立验证场景未用于 MAPPO 的训练或权重筛选，任务三已经在这批场景评估过 IPPO。只有一个模型初始化种子和一种对手。换边的两局相互关联，各组同时调整多个超参数。这些结果无法证明某个参数单独带来的效果或某种算法在所有场景中更强。

## 训练和模型选择结果

五组共完成 **560 轮、3,360 局、756,893 Tick、3,726,538 条棋子决策和 41,056 次 Adam 更新**。另有 336 局组内选择和 240 局配置筛选。这些数字不包括独立验证、恢复测试或重复回放。

| 组别 | 训练采样胜局 | 决策数 | 最佳轮次 | 组内胜局 | 筛选胜 / 负 / 平 | 筛选胜率 | 筛选局均回报 |
|---|---:|---:|---:|---:|---:|---:|---:|
| reference | 0/720 | 392,374 | 100 | 3/12 | 5 / 39 / 4 | 10.42% | 0.18 |
| tuned | 0/720 | 493,921 | 60 | 2/12 | 1 / 47 / 0 | 2.08% | −15.41 |
| credit | 0/720 | 872,482 | 20 | 4/12 | 11 / 36 / 1 | 22.92% | 0.51 |
| progress | 45/720 | 1,121,201 | 40 | 6/12 | 21 / 26 / 1 | 43.75% | 10.71 |
| **dense** | **76/480** | **846,560** | **20** | **9/12** | **31 / 14 / 3** | **64.58%** | **22.90** |

![MAPPO 入选配置的训练与组内验证曲线](../training/results/mappo-curves/task4-dense.png)

图中的绿色曲线是随机采样训练的滚动均值。橙色点是每 20 轮执行一次的 12 局确定性验证。dense 组最初 60 局采样全负，局均回报 −20.91，最后 60 局赢 17 局，局均回报 +2.48。组内确定性验证的胜局数却从 9 下降到 8、7 和 5。两种指标走势不同，现有结果不足以认定已稳定收敛。最终保留第 20 轮参加配置筛选，完成训练的第 80 轮权重另存。

所有训练轮次的 PPO 指标均为有限数，训练与组内验证未出现地形碰撞。dense 组有 7 轮因某一小批次超过 KL 阈值而提前结束当轮优化。曲线上的 KL 是样本加权的轮内均值。

[筛选结果与训练参数](../training/results/mappo-v1/selection.json) · [权重选择程序](../training/validate_ppo.py) · [训练入口](../training/train_ppo.py)

## 可复现性与信息隔离

- 在两个独立的 C++ 游戏进程中分别关闭和开启全局状态，覆盖三图双阵营的 6 个场景。共 2,338 Tick、14,945 次棋子决策，两条路径的局部观测、动作、动作对数概率、奖励和终局逐步一致。
- 保留相同局部输入，将 Critic 的全局向量临时置零，14,945 个价值估计的变化量均超过 0.000001。这个检查说明训练得到的 Critic 确实使用了全局输入，无法据此判断它对胜率的贡献。置零结果未反馈给游戏。
- 5 组的 3,360 个训练场景均与任务三对应组逐局匹配。从每组第 20 轮恢复到第 21 轮，除耗时外，逐局记录与优化指标完全一致。恢复测试和回放不计入训练和验证局数。
- 重新加载正式检查点，12 局组内验证和 120 局独立验证的逐局数据与原记录一致。IPPO 复测也与任务三的原始 120 局完全一致。完整 Release 工程通过 7 组 CTest，含 17 项 MAPPO 测试和 29 项 IPPO 测试。
- 正式模型 SHA-256 为 `29e99146efffc0faa740de5ca6cc557f8c30efb6e5ab94b9ba5f783f6439937a`。检查点包括网络参数、优化器、随机数状态、算法标识、接口版本、模拟器摘要和累计训练进度。

[双进程检查代码](../training/check_ctde.py) · [逐场检查记录](../training/results/mappo-v1/ctde.json) · [训练与回放复核](../training/results/mappo-v1/verification.json)

## 运行与复现

在项目根目录运行。环境构建与依赖见 [交接说明](../training/HANDOFF.md) 和 [训练依赖](../training/requirements.txt)。本次训练采用 Windows x64、MSVC Release、Python 3.12.10、PyTorch 2.10.0+cpu、NumPy 2.2.6，每个实验一个 PyTorch 计算线程，未使用 CUDA。原始配置、训练日志和源码摘要保存在 [五组日志](../training/results/mappo-v1/logs.zip) 中。实验期间曲线脚本增加了 MAPPO 标题支持，部分组记录的绘图脚本摘要存在差异。

使用正式模型独立复核，无需重新训练。续训或验证会从检查点识别算法。显式指定不匹配的算法会报错。

```powershell
$py = ".\.venv\Scripts\python.exe"
$model = "training/results/mappo-v1/mappo.pt"
& $py -m training.train_ppo --evaluate $model --eval-start-seed 930 --eval-pairs 60
& $py -m training.check_ctde $model
& $py -m unittest discover -s tests -p "test_mappo*.py" -v
```

完整复现实验时使用新的输出目录。以下命令按顺序运行各组，本次实际运行使用独立进程并行训练。`--baseline` 用于将已有 IPPO 在同一批场景复测，要求模拟器摘要一致。更换构建环境后可去掉该参数和对应路径，单独验证 MAPPO。

```powershell
$py = ".\.venv\Scripts\python.exe"
$out = "training/runs/reproduce-mappo-$(Get-Date -Format yyyyMMdd-HHmmss)"
$common = @("--algorithm", "mappo", "--save-every", "20", "--eval-every", "20", "--eval-pairs", "6")
& $py -m training.train_ppo @common --output "$out/task4-reference" --updates 120
& $py -m training.train_ppo @common --output "$out/task4-tuned" --updates 120 --learning-rate 0.0008 --gae-lambda 0.90 --entropy-coef 0.02 --max-grad-norm 1.0
& $py -m training.train_ppo @common --output "$out/task4-credit" --updates 120 --learning-rate 0.0007 --gamma 0.995 --gae-lambda 0.97 --value-coef 0.1 --entropy-coef 0.003
& $py -m training.train_ppo @common --output "$out/task4-progress" --updates 120 --learning-rate 0.0007 --gamma 0.98 --gae-lambda 0.9 --value-coef 0.1 --entropy-coef 0.01 --progress-coef 0.15 --minibatch-size 512
& $py -m training.train_ppo @common --output "$out/task4-dense" --updates 80 --learning-rate 0.001 --gamma 0.95 --gae-lambda 0.80 --value-coef 0.05 --entropy-coef 0.003 --progress-coef 0.5 --minibatch-size 512
$runs = @("reference","tuned","credit","progress","dense") | ForEach-Object { "$out/task4-$_" }
& $py -m training.validate_ppo --algorithm mappo @runs --baseline training/results/ippo-v1/ippo.pt --output "$out/validation" --workers 4
foreach ($dir in $runs) { & $py -m training.ippo.curves $dir "$dir/curves.svg" }
```

本机 `training/runs/task4-*` 保留五组的 `latest.pt`、`best.pt`、每 20 轮的编号检查点与训练日志。`training/runs/` 不随 Git 跟踪。模型、训练曲线、日志压缩包和复核记录已单独存入 `training/results/`。本阶段只完成了无图形游戏训练与验证，C++ 和图形界面的模型接入留给任务五。
