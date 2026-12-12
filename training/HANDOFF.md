# SkyGrid 强化学习交接

策略契约 V1，环境与特征编码 V2，奖励 V1。每枚棋子根据自己的局部观测选择动作，全队共享一份奖励。IPPO 使用局部输入，MAPPO 可以额外读取训练专用的全局状态。对手默认为规则策略。出生、移动、攻击和终局都由游戏使用的同一套 C++ 引擎计算。

项目总览、图形版构建与常见问题见 [README](../README.md)。本版修复与测试数据见 [训练环境验收记录](../docs/训练环境验收.md)。

## 构建和复现基准

在项目根目录运行。以下 PowerShell 示例使用 Visual Studio 多配置生成器，需要 CMake 和 C++17 编译器。升级 V2 后应重建 `skygrid_env` 并同时更新 Python 客户端。

```powershell
cmake -S . -B build-rl -DSKYGRID_GUI=OFF -DSKYGRID_NETWORK=OFF
cmake --build build-rl --config Release
ctest --test-dir build-rl -C Release --output-on-failure
python training/smoke.py ./build-rl/Release/skygrid_env.exe
python training/smoke.py ./build-rl/Release/skygrid_env.exe --stress --report build-rl/task1-stress.json
./build-rl/Release/skygrid_train.exe rule rule > rule-vs-rule.csv
./build-rl/Release/skygrid_train.exe random rule > random-vs-rule.csv
```

Linux 等单配置生成器可在配置时加 `-DCMAKE_BUILD_TYPE=Release`，可执行文件在 `build-rl/`。Python 客户端仅用标准库，要求 Python 3.8 或以上。`skygrid_env` 和 `skygrid_train` 两个目标不受 `SKYGRID_GUI` / `SKYGRID_NETWORK` 影响，任何配置下都会构建。

CMake 找到 Python 后会注册 `training_client_tests` 和 `training_replay`。快速回放用种子 42 在两个独立进程中逐步核对观测、掩码、奖励、终局和统计数据。`--stress` 同时核对全局状态，覆盖种子 0、42、999，三张地图，A、B 两方，以及 `rule`、`random` 两种对手。报告按单个进程统计 36 局，另一个进程同步复现。动作按掩码随机采样，这些数据仅用于环境验证。

评估种子固定为 `1000–1019`，每个种子让候选策略分别出任 A、B 方，共 40 局。CSV 列出阵营、结果、对局长度、全队回报、命中和撞墙次数。训练可用 `0–999` 并保留评估种子。应把规则对规则、随机对规则和模型对规则的结果一起保存，并记录源码快照、编译器、环境版本、编码版本、模型版本和奖励系数。固定种子和动作序列在同一工具链下可复现。环境和两方策略使用独立随机流，出生位置仍会随可用格变化。旧版样例 `examples/seed42.txt` 属于早期规则。

### 正式策略对比

[任务六报告](../docs/策略对比实验.md) 和 [归档数据](results/benchmark-v1/) 包括原定峡谷五组、平原和山地复测以及两个协同指令对照。固定的两个 Actor 保持任务五版本。三张地图每组各 40 局，按候选方统计。第 5 组为 MAPPO 对 IPPO，`loss` 表示 IPPO 获胜。每张地图都使用相同 20 个种子，按种子配对分析。1000–1019 已用于本次最终评估，后续若据此调参，需另设未参与决策的测试集。

构建 `skygrid_benchmark` 和 `skygrid_train` 后，在项目根目录用 Python 3.10+ 运行以下命令。输出目录应为空或尚未创建。该命令同时执行旧程序复核和游戏仿真逐步复核，`--reference` 要求七个 CSV 与归档逐字节一致。

```powershell
python -B -m training.compare_policies --benchmark build-rl/Release/skygrid_benchmark.exe --output build-rl/comparison --reference training/results/benchmark-v1
```

## Python 采样接口

`skygrid_env.py` 启动一个常驻的无图形进程。并行采样时每个环境各开一个进程。采用 C++ 的训练方可直接链接 `skygrid_training` 并调用 `environment.hpp`。

共享参数 IPPO 通过 `python -m training.train_ppo` 启动，依赖与验收命令见 [IPPO 训练与验收](../docs/IPPO训练与验收.md)。该实现将 0–899 用作训练对局种子，将 900–999 用作验证种子，1000–1019 继续留给最终对比。训练时默认只读取局部观测。每次更新前收集完整对局，按棋子 ID 计算优势。配置、逐局记录、验证结果与检查点分目录保存在 `training/runs/`。

正式 IPPO 模型为 [ippo.pt](results/ippo-v1/ippo.pt)，对应 `task3-dense` 第 80 轮。使用 `training.ippo.checkpoint.load_policy` 加载，执行时逐头选择掩码内概率最高的动作。对 Rule 的独立验证为 80 胜、39 负、1 平。山地地图占 24 场失利，山地 A 方仅赢 5/20 局。复现命令和地图差异见 [IPPO 正式训练与验证](../docs/IPPO正式训练与验证.md)。

该模型在训练时使用 `--progress-coef 0.5`，在团队奖励 V1 上加一项按存续棋子距离变化计算的进度奖励。默认系数为 0。该项仅用于训练优势与价值目标，环境接口、胜负和验证回报仍遵循 V1。后续与 MAPPO 比较时应对齐训练奖励、采样预算与筛选条件，并披露不能对齐的差异。

```python
from skygrid_env import SkyGridEnv

with SkyGridEnv("./build-rl/Release/skygrid_env.exe") as env:
    observations, info = env.reset(seed=42, side="A", opponent="rule")
    for _ in range(1200):
        actions = {agent_id: (0, 0, 0) for agent_id in observations}
        observations, team_reward, terminated, truncated, info = env.step(actions)
        if terminated or truncated:
            break
```

脚本放在 `training/` 下即可直接导入客户端。在项目根目录的交互式 Python 中可用 `from training.skygrid_env import SkyGridEnv`。`reset` 的可选关键字 `map_name` 接受 `Canyon`（默认峡谷）、`Plains`（平原）或 `Mountains`（山地），忽略大小写。C++ 可将 `mapCatalog()` 中的 `blocked` 作为 `reset` 第四个参数。`collaborative` 作为无人工指令的对手时保持默认待命，不能据此评估人机协同效果。

### 每步数据的时间关系

- `info["tick"]` 表示已结算的 Tick。`info["decision_tick"]` 对应当前返回的局部观测和全局状态。刚重置时二者分别为 0 和 1。结算第 5 步后，观测已包含第 6 步新出生、可立即行动的棋子。
- `observations` 以棋子 ID 为键，ID 不进入网络。仅向当前棋子提交动作，未提交的棋子待命。`info["new_agent_ids"]` 列出新轨迹，重置时包含全部初始棋子。`info["ended_agent_ids"]` 列出从上一个决策帧消失的轨迹，终局时包括仍存活的棋子。重置时清空旧轨迹。
- 己方暂时没有棋子时观测可以为空。只要还未终局，就调用 `step({})` 继续推进。每次返回的 `reward` 属于刚结算的一步，全队只计一次。`info` 中另有 `seed`、`side`、`opponent`、`map` 和各版本号，便于记录实验配置。
- 基地被摧毁时 `terminated=True`，同一步双方基地归零记平局。到第 1200 步两座基地仍存活时 `truncated=True`。`outcome` 取值为 0 进行中、1 A 胜、2 B 胜、3 平局。两种终局都返回空观测，`decision_tick=None`，不再返回全局状态。按有限时长棋局训练，回合边界的 bootstrap 值取零。结束后需重新 `reset`。

### 进程协议和错误处理

每行发一个文本请求，接收一行 JSON。旧请求 `reset 42 A rule` 仍使用默认地图和局部观测。完整示例为 `reset 42 B rule Mountains global`，最后一项可用 `local` 或 `global`。之后发送 `step N id move1 move2 attack ...`，`N` 为动作四元组数量。原生协议使用世界坐标，Python 客户端负责 B 方重映射。

协议拒绝的参数、重复或过期 ID、无效动作在结算前返回 `{"error":"..."}`。Python 抛出 `ValueError`，修正动作后可在同一步重试。子进程退出、版本或数据格式不匹配时客户端会关闭并报错。默认等候响应 30 秒，可通过构造参数 `timeout` 修改。超时抛出 `TimeoutError` 并回收进程。通信中断后需重新创建环境，丢弃未确认的采样步。

## 观测与模型编码

源接口见 `include/skygrid/policy.hpp`。观测是值数据，可以在独立策略中使用。坐标使用世界格坐标，原点在左上。局部视野按曼哈顿距离，Ram 为 7，Laser 和 Bomber 为 4，障碍不遮挡视野。

- 自身含棋子类型、位置、当前与最大 HP、炸弹可用状态。基地含双方位置和当前 HP，始终按己方、敌方排列。
- 地图输入仅含视野内障碍格的坐标。对远处的未知障碍，编码与未观测区域一致。边界可由自身位置和棋盘尺寸推得。
- 直接观测含视野内所有敌人和队友。敌人提供坐标和类型，队友额外提供 HP 和炸弹状态。
- 广播沿用每枚棋子在 Tick 末自动报告最近敌人的机制。下一 Tick 只接收队友的报告，按敌人去重，直接看到的敌人优先。广播提供目击时的坐标与类型，当目标或发送者之后离开该处时仍保留该条历史目击。无跨 Tick 累积。

Python `encode` 是模型输入的参考实现。每枚棋子得到 `FEATURE_COUNT = 639` 个浮点特征和三个动作掩码。V1 的 16 槽无法容纳满员视野。V2 的三类联系人均按每方上限 20 槽编码，越限时报错，避免静默丢失。旧的 559 维模型不能直接加载。

| 块 | 长度 | 编码 |
|---|---:|---|
| 自身和时间 | 8 | 兵种 one-hot（Ram、Laser、Bomber）、归一化 x/y、HP 比例、炸弹位、Tick / 1200 |
| 两座基地 | 6 | 每座为相对 dx/23、dy/13、HP / 100 |
| 局部障碍 | 225 | 以棋子为中心的 15×15 二值图，先 y 后 x，视野内障碍置 1 |
| 可见队友 | 160 | 20 槽，每槽为有效位、兵种 one-hot、相对坐标、HP 比例、炸弹位 |
| 可见敌人 | 120 | 20 槽，每槽为有效位、兵种 one-hot、相对坐标 |
| 无线电报告 | 120 | 20 槽，同敌人格式 |

列表依次按相对曼哈顿距离、dx、dy、类型排序，不足 20 槽补零。B 方只镜像 x，动作和掩码同时交换左右。模型保存时应带上 `POLICY_VERSION`、`ENVIRONMENT_VERSION`、`ENCODING_VERSION` 和特征长度。C++ 推理适配器按同一顺序、归一化和镜像规则编码，策略工厂收到所属阵营，可据此配置坐标变换。

### MAPPO 训练专用全局状态

```python
from training.skygrid_env import SkyGridEnv, GLOBAL_STATE_COUNT

with SkyGridEnv("./build-rl/Release/skygrid_env.exe", include_global_state=True) as env:
    observations, info = env.reset(42, "B", "rule", map_name="Mountains")
    critic_input = info["global_state"]
    assert len(critic_input) == GLOBAL_STATE_COUNT
```

默认关闭该选项。开启后，集中式 Critic 可在每个决策帧读取 `info["global_state"]`。该向量有 663 维，按己方视角排列。Actor 在训练和独立验证中均只接收 639 维局部特征和掩码。

`python -m training.train_ppo --algorithm mappo` 启用集中式 Critic，默认算法仍为 IPPO。MAPPO 使用 `V(o_i, s)`，输入依次为 639 维局部特征和同帧 663 维全局状态。只对实际决策的棋子保存样本，按相同 ID 的连续轨迹计算 GAE。末帧观测为空，无需下一局的全局状态。选择 `--evaluate` 或 `--resume` 时自动识别检查点中的算法，显式指定其他算法会报错。

正式 [MAPPO 模型](results/mappo-v1/mappo.pt) 通过 `training.ippo.checkpoint.load_policy` 加载。执行时调用 `actions, log_probs = model.choose_actions(features, masks, deterministic=True)`。`model.act` 同时计算训练用的价值，MAPPO 在此接口必须传 `global_states=...`。两种模型的 Actor 结构、掩码、坐标变换和动作含义相同。训练记录、复核命令和结果见 [MAPPO 训练与验证](../docs/MAPPO训练与验证.md)。

| Python 切片 | 内容 |
|---|---|
| `[0:1]` | 决策 Tick / 1200 |
| `[1:7]` | 己方、对方基地的绝对 x/23、y/13、HP/100 |
| `[7:343]` | 完整 14×24 障碍图，按行展开，B 方逐行左右翻转 |
| `[343:503]` | 己方 20 槽，每槽依次为有效位、兵种 one-hot、绝对 x/23、y/13、HP 比例、炸弹位 |
| `[503:663]` | 对方 20 槽，格式同上 |

每组棋子按己方视角的 x、y 升序排列，空槽补零。槽序可随移动变化，单枚棋子的经验仍按局部观测字典的 ID 关联。原生协议只在 `global` 模式重置时传一次完整地形，之后逐步传双方基地和棋子。局部观测、策略契约和对局规则不受此选项影响。

## 动作与结算

- 移动头 `move1` 采用 `0 停 / 1 上 / 2 右 / 3 下 / 4 左`。C++ 策略把编号换成目标格绝对坐标。
- Ram 的 `move2` 使用同一编码，相对第一目标格。第一步停留时仍可在第二子步移动。第一步未抵达目标或棋子退场，第二步取消。其余兵种的 `move2` 固定为 0。
- 攻击头采用 `0 无 / 1 向上射击 / 2 向右射击 / 3 向下射击 / 4 向左射击 / 5 投弹`。Ram 通过进入敌方单位或基地的格子触发冲撞，因此攻击头固定为 0。Laser 每 Tick 都可主动射击，从实际移动后的格子起算。Bomber 还有炸弹时可在实际移动后的格子投放。规则策略在模块内部维持偶数 Tick 开火，也可在有目标时停下。
- 掩码的形状为 `move_mask[5]`、`second_mask[5][5]`、`attack_mask[6]`。第二步选 `second_mask[move1]`。掩码基于决策时的视野和当前位置，实际结算会考虑冲突、死亡、引擎阻挡以及第一步是否成功。攻击掩码表示类型和资源允许，射击可以落空。
- 默认训练可对越界、墙和已知占用使用掩码。需要实验由惩罚学习避障时，可允许抽到合法编码范围内的被遮罩移动，环境会按规则拒绝并记录撞墙或越界；攻击编码仍须符合兵种和资源。抢格输给其他单位没有撞墙惩罚。

每 Tick 生成新棋子后，仿真器从同一决策局面收集双方的动作。随后结算第一步移动与冲撞、第二步移动与冲撞、投弹、射击、广播和终局。训练与 GUI 的自动操作共用这一顺序。玩家接管沿用原有操作路径。

## 奖励 V1

默认系数集中在 `training/environment.hpp` 的 `RewardConfig`。每步返回裸计数，可用来核查或重算权重。

| 信号 | 全队奖励 |
|---|---:|
| 击中一个敌方棋子 | +0.25 |
| 尝试走进障碍或走出棋盘 | −0.10 |
| 爆炸伤及一个同方棋子 | −0.25 |
| 双方基地净 HP 变化 | 0.02 ×（敌方损失 − 己方损失） |
| 终局 | 获胜 +25，落败 −25，平局 0 的额外奖励 |

激光或冲撞命中按实际命中次数计。爆炸按实际被伤及的存活棋子计，连锁的每次爆炸归属于其来源棋子的阵营。全队共享这个回报，所以接收广播、让出格子等行为可通过团队后续结果得到训练信号。训练期间应同时看胜率、命中和撞墙次数，保留终局胜负作为主要评估指标。

## 文件分工与模型接回 GUI

| 归属 | 文件 |
|---|---|
| 稳定策略契约 | `include/skygrid/policy.hpp`、`game_types.hpp`。兵种编号、观测、动作和决策语义需双方一起版本化。 |
| 训练方 | `training/`。训练脚本、网络、评估输出和奖励实验都在这里维护。 |
| 策略实现 | `src/policies/`。模型适配器实现 `IPolicy`，在此目录的 CMake 文件加源文件，并在 `policy_catalog.cpp` 注册唯一 ID、显示名和工厂。 |
| 仿真与 GUI | `world.cpp` 等负责规则和事件，`world_simulation.cpp` 负责策略实例管理，`gui.cpp` 只通过仿真接口列出和切换策略。 |

本地 GUI 的仿真面板有 A、B 两个策略按钮，依次轮换 `rule`、`random`、`collaborative`、`ippo` 和 `mappo`。切换从下一 Tick 生效，重开保留所选策略并新建实例。联机时房主提供策略目录并执行推理。默认双方均为 Rule。

两份正式模型的 Actor 参数保存在 `assets/models/`。CMake 检查摘要并将模型嵌入游戏。更新模型时先保存新的筛选记录，再运行 `python -m training.export_actors`，重建程序并执行测试。`--check` 只验证文件。构建、回放与 GUI 截图见 [双模型游戏接入验收](../docs/双模型游戏接入验收.md)。重新链接会改变模拟器摘要，旧检查点续训应通过 `--env` 指定原始训练时的程序。

GUI 样式、速度、动画和日志展示可独立修改。仿真性能优化以同种子、同动作序列下的观测、动作结算和奖励一致为准。地图数据可以变化，模型仍取相同形状的局部障碍编码，但新地形应重新评估。如果改了兵种数值、可见性、广播延迟、动作顺序、张量字段或奖励，需要记录对应的新环境或策略版本。
