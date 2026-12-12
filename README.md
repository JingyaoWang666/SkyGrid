<div align="center">

<h1>SkyGrid</h1>

<p><b>24 × 14 棋盘上的双阵营多智能体对抗游戏</b></p>

<p>C++17 · raylib 5.5 · CMake —— 单机对 AI、局域网双人对战、无图形仿真、强化学习接口</p>

<p>
<a href="https://isocpp.org/"><img alt="C++17" src="https://img.shields.io/badge/C%2B%2B-17-00599C"></a>
<a href="https://github.com/raysan5/raylib/tree/5.5"><img alt="raylib 5.5" src="https://img.shields.io/badge/raylib-5.5-111111"></a>
<a href="https://cmake.org/"><img alt="CMake 3.20+" src="https://img.shields.io/badge/CMake-3.20%2B-064F8C"></a>
<img alt="Windows | Linux | macOS" src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-555555">
</p>

</div>

![SkyGrid 对局界面](docs/screenshots/arena.png)

SkyGrid 是一个 C++17 课程项目：两个阵营各守一座基地，三种虚构无人机在 24 × 14 的棋盘上按回合自动行动。玩家可以随时接管己方一枚棋子、亲手下达移动与攻击指令，也可以让 AI 继续代打。所有单位名称、数值和战斗效果均为虚构的棋盘游戏规则，与现实装备无关。

项目按「仿真核心 / 图形界面 / 网络 / 训练环境」四层解耦：规则只在 `World` 里实现一份，GUI、CLI、TCP 对战和 RL 采样共用同一套结算逻辑。

## 目录

- [特性](#特性)
- [界面预览](#界面预览)
- [快速开始](#快速开始)
- [操作说明](#操作说明)
- [人机协同指挥](#人机协同指挥)
- [游戏规则](#游戏规则)
- [局域网双人对战](#局域网双人对战)
- [无图形仿真与测试](#无图形仿真与测试)
- [强化学习接口](#强化学习接口)
- [项目结构](#项目结构)
- [架构说明](#架构说明)
- [常见问题](#常见问题)
- [文档索引](#文档索引)
- [第三方依赖与许可](#第三方依赖与许可)

## 特性

- **单一规则实现**：单机、联机和 RL 训练都调用同一个 `World::resolveTick`，不存在「训练环境和实机不一致」的问题。
- **可接管，也可放手**：单击棋子即接管，方向键下指令；再次点击或按 Esc 交还 AI，AI 从下一 Tick 继续。
- **策略可插拔**。Rule、Random、Collaborative、IPPO 和 MAPPO 通过同一 `IPolicy` 接口接收观测并返回动作。两个神经网络的执行参数已嵌入游戏。
- **队级协同指挥**：Collaborative 策略支持「全面进攻 / 基地防守 / 蜂群进攻 / 区域集结 / 原地待命」。鼠标和 Windows 中文语音共用 `submitTeamDirective`。
- **内置局域网对战**：房主进程内开 TCP 服务端并推进仿真，加入方只发指令、收快照，无需独立服务器。
- **无图形可运行**：`SKYGRID_GUI=OFF` 即可在没有显卡/窗口的环境里跑仿真、跑 CTest、跑 RL 采样。
- **结果可复现**：相同种子 + 相同指令序列，在同一工具链下得到相同棋局。

## 界面预览

启动、开房、加入房间三个界面（对局界面见本文顶部）：

| 启动菜单 | Host match | Join match |
| --- | --- | --- |
| ![启动菜单](docs/screenshots/start-menu.png) | ![开房](docs/screenshots/host-room.png) | ![加入房间](docs/screenshots/join-room.png) |

## 快速开始

### 环境要求

| 依赖 | 版本 | 说明 |
| --- | --- | --- |
| CMake | ≥ 3.20 | 唯一的构建系统 |
| C++ 编译器 | 支持 C++17 | Windows 用 Visual Studio 2022（「使用 C++ 的桌面开发」工作负载），Linux/macOS 用 GCC 9+ / Clang 10+ |
| raylib | 5.5 | **已随仓库附带** `third_party/raylib-5.5`，无需联网安装；缺失时 CMake 会自动下载同版本 |
| Python | ≥ 3.8 | 可选，只有 RL 采样客户端需要，且仅用标准库 |

> 以下命令都在 `SkyGrid_v1/` 目录下执行。

### Windows（PowerShell）

```powershell
cmake -S . -B build-gui -G "Visual Studio 17 2022" -A x64
cmake --build build-gui --config Release --target skygrid
.\build-gui\Release\skygrid.exe
```

如果构建目录继承了 Windows 的低完整性标签，请从普通用户目录启动语音测试版。具体步骤见 [Windows 语音引擎初始化失败](#windows-语音引擎初始化失败)。

### Linux 与 macOS

```sh
cmake -S . -B build-gui -DCMAKE_BUILD_TYPE=Release
cmake --build build-gui -j
./build-gui/skygrid
```

若 `find_package(raylib 5.5)` 找到了系统里的另一个版本，会优先使用系统版本；想强制用仓库自带的 5.5，在配置时加
`-DFETCHCONTENT_SOURCE_DIR_RAYLIB="$PWD/third_party/raylib-5.5"`。

### 构建选项

| 选项 | 默认 | 作用 |
| --- | --- | --- |
| `SKYGRID_GUI` | `ON` | 是否构建 raylib 图形界面 |
| `SKYGRID_NETWORK` | `ON` | 是否构建 TCP 联机模块及其测试 |
| `CMAKE_BUILD_TYPE` | 空 | 单配置生成器（Makefile/Ninja）需设 `Release`；Visual Studio 用 `--config Release` |

### 主要构建目标

| 目标 | 产物 | 说明 |
| --- | --- | --- |
| `skygrid` | 可执行文件 | 图形版游戏（唯一的 GUI 入口） |
| `skygrid_cli` | 可执行文件 | 无图形仿真，参数是随机种子，每 50 Tick 打印一次棋盘 |
| `skygrid_env` | 可执行文件 | RL 采样进程，逐行 JSON 协议 |
| `skygrid_train` | 可执行文件 | 固定种子基线评估，输出 CSV |
| `skygrid_neural_tests` / `skygrid_actor_probe` | 可执行文件 | 原生策略测试 / 对照 PyTorch 的测试程序（后者按依赖构建） |
| `skygrid_tests` / `skygrid_network_tests` / `skygrid_training_tests` | 可执行文件 | C++ 核心、联机和训练测试 |
| `skygrid_core` / `skygrid_gui` / `skygrid_network` / `skygrid_policies` / `skygrid_training` / `skygrid_simulation_api` | 静态库 | 供上述可执行文件与外部测试注入 |

## 操作说明

### 启动菜单

| 按键 | 动作 |
| --- | --- |
| `Enter` | 单机选图（双方由 AI 控制，可随时接管） |
| `H` | 房主选图并建房（本机控制 A 方） |
| `J` | 输入地址加入房间 |
| `Esc` | 返回上一层 |

菜单文字随窗口大小缩放；窗口默认 1500 × 940，会按显示器尺寸自动收窄，也可以自由拖拽缩放。

选择 **Single player** 或 **Host match** 后，点击地图卡片即可开局或建房。悬停时卡片会放大，缩略图显示实际地形和双方基地。「正在开发...」卡片不可点击，按 `Esc` 可返回模式选择。加入房间时使用房主选定的地图。

### 对局中

| 操作 | 说明 |
| --- | --- |
| 单击棋子 | 选中；己方棋子同时被接管，敌方棋子只查看状态 |
| 在棋盘上按住左键拖动 | 拉出选框，第一个被框住的棋子立即被选中（移动中的棋子也能框住） |
| 点击空格子 / 再次点击同一棋子 / `Esc` | 取消选择，交还 AI 控制 |
| 鼠标悬停 | 显示最近棋子的类型与生命值 |
| `方向键` | 让接管中的棋子移动一格（每 Tick 结算一次） |
| `Shift` + `方向键` | 激光棋子朝该方向射击 |
| `E`（自毁棋子） | 追击当前标出的目标；再按一次或直接按方向键取消追击 |
| `E`（携弹棋子） | 在当前格投放炸弹，下一 Tick 移动结算后起爆 |
| 短按 `Space`（单机） | 暂停 / 继续 |
| 长按 `Space`（Windows 人机协同指挥） | 录制中文宏观指令，松开后识别 |
| `N` | 暂停状态下单步推进一个 Tick |
| `R` | 换一个随机种子，在当前地图重开 |
| `1` / `2` / `3` | 切换速度：慢（450 ms/Tick）、正常（220 ms）、快（80 ms） |
| `F` | 切换 15× 阅读模式（放大棋盘查看细节） |
| `W` `A` `S` `D` / 拖动鼠标中键 | 阅读模式下平移画面 |
| `M` | 返回启动菜单 |

右侧面板的 A、B 按钮可独立循环切换 **Rule → Random → 人机协同指挥（Collaborative）→ IPPO → MAPPO**。选择从下一 Tick 生效。两边初始均为 Rule。若想从开局就观看双模型对战，先点击暂停，A 方点 3 次、B 方点 4 次，再点击 `New seed` 重开。新对局保留所选策略并自动运行。详见 [实机截图与模型接入验收](docs/双模型游戏接入验收.md)。

## 人机协同指挥

把某一方的策略切到 **人机协同指挥**（策略 ID `collaborative`）后，该方进入队级指挥模式。单击棋子只查看状态，棋盘下方会出现该方的指令面板，由同一个策略实例统一调度全队。另一方仍可独立使用 Rule、Random、IPPO、MAPPO 或手动接管。

| 指令 | 行为 | 需要补充的选择 |
| --- | --- | --- |
| **全面进攻** All-out | 完全复用 Rule 的逐棋子决策，效果与 Rule 相同 | 无 |
| **基地防守** Defend | 按 BFS 距离把全队分配到己方基地旁最近的空格并驻守 | 无 |
| **蜂群进攻** Swarm | 全队向首个框住的敌方棋子推进，松开时框内有敌方基地则优先攻打基地 | 拖框选择敌方棋子或基地 |
| **区域集结** Rally | 全队进入指定矩形内的可通行格并停下 | 拖框选择区域 |
| **原地待命** Hold | 不移动；激光棋子仍按 Rule 的两 Tick 节奏自动开火 | 无 |

- 指令只决定移动目标；移动、冲撞、激光、投弹和胜负结算仍由 `World::resolveTick` 统一执行。协同模式下棋子不会主动投弹或追击（全面进攻会继承 Rule 的完整行为），激光按 Rule 节奏自动射击。
- 蜂群进攻会持续追踪选中的棋子。棋子被击毁后，全队停下并等待重新框选。选中基地时，全队向基地推进，基地被摧毁后按现有规则结算对局。
- 区域集结要求区域内的可通行格不少于己方棋子数，且每个己方棋子都能走到区域内，否则指令会被拒绝并在底部提示重选。
- 等待框选时按 `Esc` 会取消选择并回到原地待命。切换策略、按 `R` 重开或按 `M` 返回菜单都会清空未完成的指令选择；重开保留「人机协同指挥」这一策略选择，但指令恢复为原地待命。
- 联机时，双方各自在右侧选择己方策略。选中人机协同指挥后，棋盘下方显示己方指令面板。加入方发送指令，由房主校验、执行并同步结果。

### 语音指挥（Windows）

切换到「人机协同指挥」，按住空格约 0.25 秒，看到窗口顶部的音量条后说出指令。松开空格后开始识别，识别成功后对应按钮高亮。一次说一条指令，录音上限约 8 秒。

- **单机**可以说「A 队全面进攻」或「B 队基地防守」。只有一队使用人机协同指挥时，可以直接说「基地防守」。两队都使用协同策略时，请说出队名。
- **联机**直接说「基地防守」等指令，语音只控制自己的队伍。
- 说「蜂群进攻」或「区域集结」后，继续用鼠标框选目标或区域。

| 标准指令 | 也可以说 |
| --- | --- |
| 全面进攻 | 全力进攻 |
| 基地防守 | 防守基地 |
| 蜂群进攻 | 蜂群攻击 |
| 区域集结 | 区域集合 |
| 原地待命 | 原地等待 |

使用默认麦克风和 Windows 简体中文（中国）语音识别组件，录音与识别在本机完成。Linux 和 macOS 可使用鼠标指挥。松开空格后若提示引擎不可用，见 [Windows 语音引擎初始化失败](#windows-语音引擎初始化失败)。若提示麦克风不可用，请检查默认输入设备和桌面应用的麦克风权限。

## 游戏规则

### 棋盘与基地

棋盘 24 × 14，A 方基地在 (0, 7)，B 方基地在 (23, 7)，双方基地初始 HP 均为 **100**。障碍格会阻挡移动和激光，视野仍按距离计算。开局每方各 3 枚棋子（三种类型各一），此后每 6 Tick 双方各尝试补充 1 枚同类型棋子，每方上限 20 枚。

| 地图 | 障碍格 | 布局 |
| --- | ---: | --- |
| 峡谷 | 28 | 原版地形，中央障碍带留有通道 |
| 平原 | 4 | 少量孤立障碍，大部分区域开阔 |
| 山地 | 68 | 多组山体障碍，组间保留绕行路线 |

### 三类棋子

| 棋子 | 生命 | 视野 | 每 Tick 移动 | 攻击方式 | 特点 |
| --- | ---: | ---: | ---: | --- | --- |
| **Ram**（自毁） | 4 | 7 | 最多 2 格 | 撞向敌方棋子造成 16 伤害，撞向敌方基地造成 28 | 撞击后自身被摧毁；可按 `E` 让 AI 追击目标 |
| **Laser**（激光） | 10 | 4 | 1 格 | 沿上下左右射出最多 3 格，首个命中目标受 4 伤害 | 障碍、己方棋子、己方基地会挡住激光；AI 每两 Tick 开一次火，接管后每 Tick 都能开火 |
| **Bomber**（携弹） | 12 | 4 | 1 格 | 投放炸弹：以中心格为中心的 3 × 3 范围内摧毁所有棋子，对基地造成 40 伤害 | 投放者不受自己主动投放的炸弹伤害；带着炸弹被击毁时会连锁引爆 |

生命值不会被「护甲」抵消：激光命中固定扣 4，冲撞固定扣 16，爆炸范围内的棋子直接被摧毁（无视剩余生命）。

### 胜负判定

- 基地 HP 归零即判负；同一 Tick 双方都归零判平局。
- 打到第 1200 Tick 仍未分胜负判平局。
- 冻结在最后一帧的画面会显示终局结果，按 `R` 或用新种子重开。

### 通信机制

每 Tick 结束时，能看到敌人的棋子会「广播」最近一次目击（发送者、目标、坐标）。队友在**下一 Tick** 通过 `Observation::radioContacts` 收到这些报告，去重后与直接看到的敌人合并。棋盘上的弧线标出本回合发出广播的棋子，右侧 Broadcasts 面板列出阵营、发送者编号、目标和回合。

## 局域网双人对战

1. 双方启动同一版本的游戏，连在同一个 Wi-Fi 或局域网。
2. 房主选择 **Host match** 并点击地图卡片，再点 **Copy address** 把房间地址（形如 `192.168.1.20:47624`）发给对方。
3. 加入方选择 **Join match**，地址框自动获得焦点：直接键入数字即可（输入法停在中文状态也能录入），也可按 `Ctrl+V` 或点 **Paste** 粘贴，按 `Enter` 或点 **Connect**。
4. 连接成功后自动开局。房主控制 A 方，加入方控制 B 方。双方各自在右侧循环选择己方策略。策略列表以房主提供的版本为准。新版包含 Rule、Random、人机协同指挥、IPPO 和 MAPPO。
5. 对局中按 `M` 或点 **Back to menu** 返回；任一端退出，本局结束。

补充说明：

- 房主进程内置 TCP 服务端，默认端口 `47624`；端口被占用时界面会显示实际分配到的端口，把界面上显示的完整地址发出去即可。
- 防火墙弹窗时请允许游戏在当前**专用网络**接收入站连接。
- 房主有多个网卡时，点 **Next address** 在候选 IPv4 地址之间切换，选当前 Wi-Fi 或有线网卡那条。
- 想在本机验证：开两个游戏窗口，加入方填 `127.0.0.1:47624` 即可。
- 跨网段联机要求加入方能直接访问房主的 IPv4 地址和端口；经过 NAT 的公网联机不在当前支持范围内。
- 房主可在右侧面板或用 `1` / `2` / `3` 设置速度。慢、正常和快分别为 450、220 和 80 ms/Tick，默认正常。加入方显示房主设置的速度。

## 无图形仿真与测试

不装 raylib、不开窗口也能跑完整的规则验证：

```sh
cmake -S . -B build-cli -DSKYGRID_GUI=OFF
cmake --build build-cli --config Release
ctest --test-dir build-cli -C Release --output-on-failure
```

跑一局固定种子的仿真（参数是随机种子，每 50 Tick 打印一次，终局必打印）：

```powershell
.\build-cli\Release\skygrid_cli.exe 42        # Windows 多配置生成器
```

```sh
./build-cli/skygrid_cli 42                    # Linux/macOS 单配置生成器
```

CTest 测试范围

| 用例 | 覆盖内容 |
| --- | --- |
| `core_tests` | 边界与障碍、工厂初始化、消息总线隔离与过期、指令校验、双阵营同时操作、20 个随机种子的全局不变量、终局停止与可复现性 |
| `network_tests` | TCP 回环：连接、握手、状态同步、分队策略切换、速度同步、远端指令及确认、断线 |
| `training_tests` | 三张地图双阵营决策帧与游戏规则对照、动态棋子、动作掩码、奖励和终局，以及协同策略的五种指令 |
| `training_client_tests` | Python 进程协议、满员采样、B 方镜像、局部与全局输入隔离、异常恢复和超时 |
| `training_replay` | 两个独立环境按同一动作序列逐步比对 A、B 方对局 |
| `ippo_tests` | 共享参数策略、条件掩码、动态轨迹、PPO 更新、真实对局、模型加载及续训 |
| `mappo_tests` | 集中式价值网络、局部执行、全局状态与动作样本对齐、模型契约和断点恢复 |
| `neural_policy_tests` | 纯 C++ 双模型选择、切换、重置、镜像、动作合法性、跨地图回放及完整对局 |
| `actor_exports` / `actor_parity` | 校验导出文件与正式模型一致，逐项核对 C++ 和 Python 特征、掩码、网络输出与动作 |
| `benchmark_tests` / `training_history_tests` | Python 3.10+ 标准库复算逐局回报、配对胜率和十组训练记录，检查不完整或错误的数据 |

加 `-DSKYGRID_NETWORK=OFF` 可关闭联机模块和联机测试。客户端与回放测试需要 Python 3.8 及以上。CMake 选用的 Python 为 3.10 及以上且已安装 PyTorch 时，还会注册 `ippo_tests`、`mappo_tests`、`actor_exports` 和 `actor_parity`。

`examples/seed42.txt` 是早期规则、旧格式（每行带 `|` 边框）的 CLI 输出样例，保留用于对比，**与当前版本输出不一致是正常的**。

## 强化学习接口

`training/` 提供 Environment V2。每枚棋子有 639 维局部特征和三个动作掩码，全队共享一份奖励。可按需启用 663 维全局状态，供 MAPPO 的集中式价值网络训练。C++ 可链接 `skygrid_training` 并调用 `environment.hpp`，Python 通过 `skygrid_env` 进程逐行 JSON 交互。升级环境后需重新构建该进程。

```python
from training.skygrid_env import SkyGridEnv

with SkyGridEnv("./build-rl/Release/skygrid_env.exe") as env:
    observations, info = env.reset(seed=42, side="A", opponent="rule")
    for _ in range(1200):
        actions = {agent_id: (0, 0, 0) for agent_id in observations}  # 原地待命
        observations, team_reward, terminated, truncated, info = env.step(actions)
        if terminated or truncated:
            break
```

观测编码、动作语义、奖励系数、固定种子评估流程和「模型接回 GUI」的步骤见 **[training/HANDOFF.md](training/HANDOFF.md)**。

共享参数 IPPO 使用每枚棋子的局部输入，按动作掩码采样，支持断点续训和验证。训练入口为 `python -m training.train_ppo`，需要先安装 [训练依赖](training/requirements.txt)。配置、复现实验和验证结果见 [IPPO 训练与验收](docs/IPPO训练与验收.md)。`skygrid_train` 可按 ID 选择已注册的模型。图形版和无图形版均使用 [嵌入式 Actor](assets/models/manifest.json)，游戏运行时无需 Python。

正式训练的 [IPPO 权重](training/results/ippo-v1/ippo.pt) 可由 `training.ippo.checkpoint.load_policy` 加载。五组调参、训练曲线、分地图与分阵营的独立验证结果见 [IPPO 正式训练与验证](docs/IPPO正式训练与验证.md)。

MAPPO 采用集中式训练、分散式执行。使用 `python -m training.train_ppo --algorithm mappo` 训练，集中式 Critic 额外读取当前决策帧的 663 维全局状态。验证时 Actor 独立运行。可使用同一个加载函数读取 [MAPPO 权重](training/results/mappo-v1/mappo.pt)，再调用 `choose_actions`。详见 [MAPPO 训练与验证](docs/MAPPO训练与验证.md)。

[策略对比实验](docs/策略对比实验.md) 使用 1000–1019 号种子，每图换边 40 局。三图合计，IPPO 和 MAPPO 对 Rule 分别获得 95 胜和 71 胜。直接交手 IPPO 取得 97 胜、20 负、3 平。详见 [逐局 CSV](training/results/benchmark-v1/games.csv) 和 [分地图统计](training/results/benchmark-v1/by_map.csv)。

无图形训练与基线评估

```powershell
cmake -S . -B build-rl -DSKYGRID_GUI=OFF -DSKYGRID_NETWORK=OFF
cmake --build build-rl --config Release
python training/smoke.py ./build-rl/Release/skygrid_env.exe
.\build-rl\Release\skygrid_train.exe rule rule > rule-vs-rule.csv
python -B -m training.compare_policies --benchmark build-rl/Release/skygrid_benchmark.exe --output build-rl/check-results --reference training/results/benchmark-v1
```

## 项目结构

```text
SkyGrid_v1/
├── CMakeLists.txt               # 唯一构建入口：目标、选项、依赖
├── README.md
├── 设计说明书.md                # 系统分析与设计文档
├── .gitignore
├── include/skygrid/             # 公共头文件：接口契约
│   ├── game_types.hpp           # 棋盘尺寸、Pos、Team、Kind
│   ├── map_catalog.hpp          # 地图定义、障碍格与目录接口
│   ├── simulation.hpp           # ISimulation / ITeamSimulation / IPlayerSimulation
│   ├── policy.hpp               # IPolicy 策略契约、观测与动作定义
│   ├── policy_catalog.hpp       # 策略注册表
│   ├── builtin_policies.hpp     # 内置 Rule / Random 策略
│   ├── team_command.hpp         # 队级指令、指令状态与协同策略 ID
│   ├── collaborative_policy.hpp # 人机协同策略
│   ├── online_match.hpp         # IOnlineMatch、OnlineMatchFactory、默认端口
│   ├── world.hpp                # World、Board、MessageBus、DroneFactory
│   ├── world_simulation.hpp     # WorldSimulation 工厂
│   └── gui.hpp                  # runGui 入口
├── src/
│   ├── gui.cpp                  # 启动菜单、地图弹窗、房间界面与对局交互
│   ├── gui_main.cpp             # 向 GUI 注入地图目录和对局工厂
│   ├── voice_commands.*         # 空格按键状态、中文词表与队级指令映射
│   ├── speech_input.hpp         # 录音与异步识别接口
│   ├── speech_input_windows.cpp # Windows 麦克风采集与 SAPI 识别
│   ├── map_catalog.cpp          # 内置地图布局
│   ├── world.cpp                # 规则核心：移动、伤害、广播、结算
│   ├── world_simulation.cpp     # World → ISimulation / ITeamSimulation 适配器
│   ├── simulation.cpp           # 枚举转字符串等公共实现
│   ├── online_match.*           # 房主 / 加入方会话与版本握手
│   ├── online_protocol.*        # 消息编码与解码
│   ├── online_transport.*       # 非阻塞 TCP 收发、本地地址枚举
│   ├── cli.cpp                  # 无图形入口
│   └── policies/                # 五种策略的实现与注册，含 C++ 编码和网络推理
├── training/                    # 无图形训练环境（C++ + Python）
│   ├── environment.hpp/.cpp     # Environment、RewardConfig
│   ├── main.cpp                 # 固定种子基线评估，输出 CSV
│   ├── benchmark.cpp            # 三图换边对战和游戏仿真复核
│   ├── compare_policies.py       # 对比策略、复算奖励和按种子配对
│   ├── training_history.py       # 汇总十组训练、验证和耗时日志
│   ├── protocol.cpp             # skygrid_env 逐行 JSON 协议
│   ├── skygrid_env.py           # Python 客户端与特征编码
│   ├── train_ppo.py             # 训练、续训和独立验证入口
│   ├── export_actors.py         # 将选定的 IPPO / MAPPO 权重导出至 assets/models
│   ├── validate_ppo.py          # 两种算法的配对筛选与独立验证
│   ├── validate_ippo.py         # 兼容任务三的命令
│   ├── check_ctde.py            # 检查局部执行和带全局状态的训练路径
│   ├── results/                 # 正式模型、训练曲线与评估明细
│   ├── ippo/                    # IPPO 与 MAPPO 共用的网络、采样、更新和检查点
│   ├── requirements.txt         # PyTorch 和 NumPy
│   ├── smoke.py                 # 冒烟测试
│   └── HANDOFF.md               # RL 交接说明
├── tests/                       # CTest 用例（核心 / 网络 / 训练）
├── examples/seed42.txt          # 早期 CLI 输出样例
├── docs/screenshots/            # README 使用的截图
└── third_party/raylib-5.5/      # 随仓库附带的 raylib 5.5 源码
```

## 架构说明

`gui_main.cpp` 将地图目录和创建对局的工厂回调注入 `runGui`。GUI 选出地图后，单机工厂创建 `ISimulation`，房主工厂创建 `IOnlineMatch`。两者均提供 `IPlayerSimulation`，供棋盘绘制和玩家操作共用。命令行与训练的默认地图为峡谷。

`VoiceCommands` 根据对局模式生成候选短语，通过 `SpeechInput` 录音并异步匹配，再将结果映射为队伍和 `TeamOrder`。Windows 后端优先使用 OneCore，加载失败时尝试桌面引擎。鼠标和语音都通过 GUI 的 `sendDirective` 提交，界面通过 `teamCommandStatus` 显示指令和框选阶段。

新增地图时，在 `src/map_catalog.cpp` 追加一项地图定义。选择界面自动生成预览，超过一页时自动分页。基地格、出生列和连通性要求见 [设计说明书的地图扩展一节](设计说明书.md#35-地图扩展)。

| 接口 | 文件 | 职责 |
| --- | --- | --- |
| `IPlayerSimulation` | `simulation.hpp` | 只读棋局视图 + 接管/释放/提交指令 |
| `ISimulation` | `simulation.hpp` | 再加上单步推进、按种子重置、策略列表与切换；队级指令的提交与状态查询（默认空实现） |
| `ITeamSimulation` | `simulation.hpp` | 按阵营校验权限，供房主服务端使用 |
| `IOnlineMatch` | `online_match.hpp` | 房间状态轮询、本地阵营、TCP 生命周期 |
| `IPolicy` | `policy.hpp` | 观测 → 动作的固定策略契约（V1，不随实现改变）；协同策略同样只实现 `decide()` |

`World` 持有 `std::unique_ptr<IPolicy>`，在 `resolveTick` 中调用策略的 `decide()`。当一方使用 `CollaborativePolicy` 时，`WorldSimulation` 额外保存一个指向该策略的非拥有指针，把 `submitTeamDirective` / `teamCommandStatus` 转发给它的 `submit` / `status`，并在 `World::step()` 前用本 Tick 快照调用 `prepare()` 计算全队目标，在结算后调用 `refreshTarget()` 处理目标阵亡。切回 Rule、Random、IPPO 或 MAPPO 时指针置空并恢复单击接管。切到协同策略时释放该方的手动控制。

一次 Tick 的结算顺序固定为：Tick 自增并按周期补充棋子 →（协同策略用该快照计算全队目标）→ 收集双方动作（AI 决策或被接管的玩家指令）→ 第一步移动与冲撞 → 第二步移动与冲撞（仅 Ram）→ 投弹 → 激光 → 广播 → 判定胜负。GUI、CLI 和训练环境共用这一顺序。

状态与事件都是「借用」的只读数据，必须在同一实例的下一次更新前读完；同一实例由调用方串行使用，不做内部加锁。

设计取舍、领域模型、设计模式的落点与测试清单见 [设计说明书.md](设计说明书.md)。

## 常见问题

### Windows 语音引擎初始化失败

长按空格有音量条，松开却提示 `Chinese speech unavailable` 时，先看提示中的错误码。已复现的一组是 OneCore `0x80045040` 和桌面引擎 `0x80070005`。工作区里的 `skygrid.exe` 继承了低完整性标签，导致游戏进程在初始化语音引擎时无法访问所需的注册表资源。即使从资源管理器双击，Windows 也会按文件的低完整性标签启动它。[Windows 完整性级别说明](https://learn.microsoft.com/windows/win32/secauthz/mandatory-integrity-control)

可用 `icacls .\build-gui\Release\skygrid.exe` 检查文件标签。若显示 `Low Mandatory Level`，关闭正在运行的 SkyGrid，从 Windows 开始菜单打开普通 PowerShell，进入 `SkyGrid_v1/` 后运行下面的命令。每次重新编译后再复制一次，以便启动最新版本。

```powershell
& {
    $runDir = Join-Path $env:LOCALAPPDATA 'SkyGrid'
    $exe = Join-Path $runDir 'skygrid.exe'
    New-Item -ItemType Directory -Path $runDir -Force -ErrorAction Stop | Out-Null
    Copy-Item -LiteralPath '.\build-gui\Release\skygrid.exe' -Destination $exe -Force -ErrorAction Stop
    & $exe
}
```

经常测试语音时，也可以把快速开始中前两条 `cmake` 命令的 `build-gui` 参数都换成 `"$env:LOCALAPPDATA\SkyGrid\build-gui"`，然后用 `& "$env:LOCALAPPDATA\SkyGrid\build-gui\Release\skygrid.exe"` 启动。

如果程序已在普通用户目录运行，仍提示引擎不可用，请在 Windows 语言选项中检查「中文（简体，中国）」的语音识别组件，并记录提示里的两个错误码。

### 其他问题

**Q：构建时报 `CMakeCache.txt directory ... is different`？**
说明构建目录被移动过。删掉该目录（例如 `build-gui/`）重新配置即可，构建产物不需要保留。

**Q：找不到 raylib / 配置卡在下载？**
仓库已附带 `third_party/raylib-5.5`，正常情况不需要联网。可显式指定：
`cmake -S . -B build-gui -DFETCHCONTENT_SOURCE_DIR_RAYLIB="$PWD/third_party/raylib-5.5"`。

**Q：Linux 上编译 raylib 缺头文件？**
安装 X11 与 GL 开发包，例如 Debian/Ubuntu：
`sudo apt install build-essential cmake libx11-dev libxrandr-dev libxi-dev libxcursor-dev libxinerama-dev libgl1-mesa-dev`。

**Q：房间地址里显示的不是我想要的网卡地址？**
在 Host match 界面点 **Next address** 轮换。端口被占用时端口号会自动变化，以界面显示为准。

**Q：加入方连接超时？**
先确认双方在同一网段、房主防火墙已放行该程序（专用网络），再用本机 `127.0.0.1:端口` 自测一次，排除程序本身问题。

**Q：CLI 输出和 `examples/seed42.txt` 不一样？**
样例来自早期规则版本，仅作历史对照，当前版本以实际运行结果为准。

## 文档索引

| 文档 | 内容 |
| --- | --- |
| [README.md](README.md) | 安装、操作、规则、结构与常见问题（本文） |
| [设计说明书.md](设计说明书.md) | 需求追踪、领域模型、系统架构、设计模式、复杂度与验证记录 |
| [training/HANDOFF.md](training/HANDOFF.md) | RL 观测/动作/奖励契约、基线评估、模型接回 GUI 的步骤 |
| [examples/seed42.txt](examples/seed42.txt) | 早期版本 CLI 输出样例 |

## 第三方依赖与许可

| 依赖 | 版本 | 许可 | 用途 |
| --- | --- | --- | --- |
| [raylib](https://github.com/raysan5/raylib/tree/5.5) | 5.5 | zlib/libpng | 窗口、输入、绘制 |
| [Noto Sans SC](https://github.com/google/fonts/tree/main/ofl/notosanssc) | 地图标签子集 | [SIL OFL 1.1](assets/map-font/OFL.txt) | 地图卡片上的中文字体 |
| [CMake FetchContent](https://cmake.org/cmake/help/latest/module/FetchContent.html) | CMake ≥ 3.20 | BSD-3-Clause | 依赖获取 |

raylib 以源码形式随仓库放在 `third_party/raylib-5.5/`，其许可文本见该目录下的 `LICENSE`。项目自身源码未复制任何外部示例代码；GUI 的绘制与交互为独立实现。

---

单局最多 40 枚棋子、1200 Tick，移动冲突检测与视野统计为 O(N²)。本地仿真与 GUI 在同一线程内串行执行。
