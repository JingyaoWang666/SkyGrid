# SkyGrid 强化学习交接

策略契约 V1，环境 V1。第一阶段让一方所有棋子共享同一个网络。每枚棋子根据自己的局部观测独立选择动作，环境返回一份全队奖励。对手默认使用规则策略。出生、移动、攻击和终局都由游戏使用的同一套 C++ 引擎计算。

项目总览、图形版构建与常见问题见 [README](../README.md)；本文只覆盖训练侧。

## 构建和复现基准

在 `SkyGrid_v1` 下运行。以下 PowerShell 示例使用 Visual Studio 多配置生成器，该环境需要 CMake 和 C++17 编译器。

```powershell
cmake -S . -B build-rl -DSKYGRID_GUI=OFF -DSKYGRID_NETWORK=OFF
cmake --build build-rl --config Release
ctest --test-dir build-rl -C Release --output-on-failure
python training/smoke.py ./build-rl/Release/skygrid_env.exe
./build-rl/Release/skygrid_train.exe rule rule > rule-vs-rule.csv
./build-rl/Release/skygrid_train.exe random rule > random-vs-rule.csv
```

Linux 等单配置生成器可在配置时加 `-DCMAKE_BUILD_TYPE=Release`，可执行文件在 `build-rl/`。Python 客户端仅用标准库，要求 Python 3.8 或以上。`skygrid_env` 和 `skygrid_train` 两个目标不受 `SKYGRID_GUI` / `SKYGRID_NETWORK` 影响，任何配置下都会构建。

评估种子固定为 `1000–1019`，每个种子让候选策略分别出任 A、B 方，共 40 局。CSV 列出阵营、结果、对局长度、全队回报、命中和撞墙次数。训练可用 `0–999` 并保留评估种子。应把规则对规则、随机对规则和模型对规则的结果一起保存，并记录源码快照、编译器、环境版本、编码版本、模型版本和奖励系数。固定种子和动作序列在同一工具链下可复现。环境和两方策略使用独立随机流，出生位置仍会随可用格变化。旧版样例 `examples/seed42.txt` 属于早期规则。

## Python 采样接口

`skygrid_env.py` 启动一个常驻的无图形进程。并行采样时每个环境各开一个进程。采用 C++ 的训练方可直接链接 `skygrid_training` 并调用 `environment.hpp`。本项目提供环境和基线评估，具体训练算法和模型权重由训练方维护。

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

脚本放在 `training/` 下即可直接导入客户端。观测字典以棋子 ID 为键，便于关联动作、识别新棋子和清理阵亡棋子的轨迹。每步只向当前观测中的棋子提交动作，缺省动作是原地待命。ID 不进入网络。新棋子出生后可在同一 Tick 行动，因此会出现在该 Tick 的决策观测里。某个棋子阵亡不会结束全队回合。基地被摧毁时 `terminated=True`，双方同 Tick 归零记平局。在 1200 Tick 时基地仍存活则 `truncated=True`。两种终局都返回空观测。V1 按有限时长棋局训练，回合边界的 bootstrap 值取零。结束后需重新 `reset`。

`info["tick"]` 是已结算的 Tick，重置后为 0。每份原始观测的 Tick 是即将执行的 Tick，重置后为 1。这对出生和偶数 Tick 的规则策略射击有影响。

进程协议是逐行文本请求、逐行 JSON 响应。可发送 `reset 42 A rule`，随后发送 `step N id move1 move2 attack ...`，其中 `N` 是动作四元组数量。原生协议使用世界坐标方向，Python 客户端负责 B 方重映射。错误返回 `{"error":"..."}`，非法协议动作在结算前被拒绝。

## 观测与模型编码

源接口见 `include/skygrid/policy.hpp`。观测是值数据，可以在独立策略中使用。坐标使用世界格坐标，原点在左上。局部视野按曼哈顿距离，Ram 为 7，Laser 和 Bomber 为 4，障碍不遮挡视野。

- 自身含棋子类型、位置、当前与最大 HP、炸弹可用状态。基地含双方位置和当前 HP，始终按己方、敌方排列。
- 地图输入仅含视野内障碍格的坐标。对远处的未知障碍，编码与未观测区域一致。边界可由自身位置和棋盘尺寸推得。
- 直接观测含视野内所有敌人和队友。敌人提供坐标和类型，队友额外提供 HP 和炸弹状态。
- 广播沿用每枚棋子在 Tick 末自动报告最近敌人的机制。下一 Tick 只接收队友的报告，按敌人去重，直接看到的敌人优先。广播提供目击时的坐标与类型，当目标或发送者之后离开该处时仍保留该条历史目击。无跨 Tick 累积。

Python `encode` 是模型输入的参考实现。每枚棋子得到 559 个浮点特征和三个动作掩码。编码顺序固定如下。

| 块 | 长度 | 编码 |
|---|---:|---|
| 自身和时间 | 8 | 兵种 one-hot（Ram、Laser、Bomber）、归一化 x/y、HP 比例、炸弹位、Tick / 1200 |
| 两座基地 | 6 | 每座为相对 dx/23、dy/13、HP / 100 |
| 局部障碍 | 225 | 以棋子为中心的 15×15 二值图，先 y 后 x，视野内障碍置 1 |
| 可见队友 | 128 | 16 槽，每槽为有效位、兵种 one-hot、相对坐标、HP 比例、炸弹位 |
| 可见敌人 | 96 | 16 槽，每槽为有效位、兵种 one-hot、相对坐标 |
| 无线电报告 | 96 | 16 槽，同敌人格式 |

列表依次按相对曼哈顿距离、dx、dy、类型排序，不足 16 槽补零。B 方只镜像 x，动作和掩码同时交换左右。模型保存时应带上 V1 版本和特征长度。C++ 推理适配器按同一顺序、归一化和镜像规则编码，策略工厂收到所属阵营，可据此配置坐标变换。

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

本地 GUI 的仿真面板有 A、B 两个策略按钮，点击轮换当前注册的策略。切换从下一 Tick 生效，重开保留所选策略并新建实例。默认注册 `rule` 和 `random`。加载实际训练模型由训练方在策略模块中实现。联机对局继续使用服务器创建的仿真配置。

GUI 样式、速度、动画和日志展示可独立修改。仿真性能优化以同种子、同动作序列下的观测、动作结算和奖励一致为准。地图数据可以变化，模型仍取相同形状的局部障碍编码，但新地形应重新评估。如果改了兵种数值、可见性、广播延迟、动作顺序、张量字段或奖励，需要记录对应的新环境或策略版本。
