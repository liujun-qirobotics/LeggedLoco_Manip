# Go2-Piper 多任务场景与 Mission Control

使用本项目已经训练的 GO2-PIPER-WBC `policy.pt`，不改训练配置、奖励或策略网络。机械臂与四足始终由同一策略控制，夹爪使用独立的双指 PD 控制。没有冻结臂开关，也没有需要用户逐级确认的验收流程。

场景布局移植自本机 UNIFP_DEPLOY 的 Chitu Z1 v5：15×10 m 房间、连续坡道、带铰链和把手的门、固定碎石、抓取台、放置台和自由圆柱。门把手高度调整为 0.65 m；放置标记位于原放置台的前半部 `(0, 3.35)`，以满足 Piper 的工作范围和底盘净空。原有平地部署入口保持可用。

## 启动

在有图形桌面的终端运行：

```bash
cd /home/ub/software/LeggedManip_Lab
source ./activate_leggedmanip.sh
python mujoco/deploy/deploy_mujoco/go2_piper/go2_piper_scene.py
```

同时打开 MuJoCo 和深色 Mission Control 面板。前 3 个仿真秒由 PD 向 `config_wbc.yaml` 默认关节角站稳，随后进入策略控制。关节初值、零历史观测滚动及初始末端指令沿用原版，不再增加动作渐入。场景起点保持房间坐标，初始高度恢复为 0.5 m。

![Mission Control](../imgs/mission_panel.png)

- 左侧为俯视地图、路线预览及任务选择；右侧为手动控制、任务进度和状态记录。LIVE STATUS 显示末端 XYZ（link0 XY、世界 Z）、link0 RPY 和机身 Vx/Vy/Yaw 的指令、实际值与误差（指令减实际）；欧拉角误差逐轴包络至 ±180°。
- 右上角 **CONTROL MODE** 明确选择 **MANUAL / AUTO**。默认 MANUAL；切 AUTO 后待命，再选择任务并点击 **Run selected**。任务完成仍保持 AUTO，切 MANUAL 后恢复手动输入。自动模式下手动控件禁用。
- 点击 **Stop / take over** 或按空格中止任务，速度指令平滑归零，保留当前末端参考，然后交回手动控制。停止不会自动松开夹爪。
- 面板或 MuJoCo 窗口获得焦点时，按住 **W/S、A/D、Q/E** 控制前后、横移、转向。松开键或切到其他应用会停止键盘命令；在输入框中输入不会触发行走。速度滑块释放时回零。
- 末端 X/Y 为 `link0` 局部坐标，Z 为世界高度；姿态滑块是相对训练默认朝向的角度偏移。MuJoCo 中对应 Isaac Lab `link0` 的 body 名是 `Piper`。
- **Open fingers / Close / Hold** 在 MANUAL 模式单独控制夹爪。新增的方块指腹已删除，夹爪使用原来的网格外观和碰撞，保留独立开合关节。
- 底部 **Reset scene** 会显式重置整个仿真，并选择初始位置；活动任务或已验证持物状态下不能直接重置。自动流程不通过重置、吸附或修改物体位置来完成任务。

## 速度设置与字体

以下表格记录整理时本地配置，之后以 `config_scene.yaml` 和面板显示为准。右侧 **SPEED PROFILES** 选择配置组，填写 `Vx / Vy / Yaw` 后点 **Apply**，立即影响本次运行。前两个量单位为 m/s，Yaw 单位为 rad/s。它们是速度指令上限，实际速度显示在 **LIVE STATUS** 中。较小指令可能不触发该策略的步态。碎石入口对齐阶段有一个特殊规则：当 gravel 的 yaw 上限低于 0.45 rad/s 时，该阶段临时提升到 0.45 rad/s（仍受全局上限约束），防止策略原地缓慢转向；面板与任务日志会提示。其余阶段仍遵循所选上限。

| 配置组 | Vx | Vy | Yaw | 用途 |
|---|---:|---:|---:|---|
| manual | 1.00 | 1.00 | 1.00 | 手动键盘速度和滑块范围 |
| flat | 0.80 | 0.80 | 0.80 | 平地自动路线及普通接近 |
| ramp | 0.80 | 0.80 | 0.80 | 坡道自动路线 |
| gravel | 0.80 | 0.80 | 0.80 | 碎石自动路线 |
| carry | 0.80 | 0.80 | 0.80 | 普通持物搬运；在地形路线上与对应地形限制取较小值 |

手动驾驶爬坡时，修改 `manual` 组；自动执行 Ramp 时，读取 `ramp` 组。Apply 只改本次运行。需要长期保存时，修改 `config_scene.yaml` 的 `manual_velocity_limits` 或 `navigation.speed_profiles`；输入不能超过同文件的全局 `velocity_limits`。

全局上限默认按训练配置设为 `[1.0, 0.6, 1.0]`，所以横向设置为 0.8 会被限制到 0.6 m/s。速度配置是上限，规划器会根据距离和方向计算更小的命令；短路线和终点附近不会始终达到上限。连续通过的路径点会向下一点前瞻，不会主动插入零速度；标记停稳的路径点仍会停车。低指令时实际步态响应也取决于训练后的策略。

默认末端位置为 `[0.5, 0, 0.4]`，姿态按原版键盘控制器的固定安装高度 0.45 m 计算，不随底盘实测高度重新计算。手动接管保留精确的末端参考。

面板所有英文字体使用 Times New Roman。本机已安装原版字体到用户字体目录；字体文件不随仓库分发，换机需要安装对应字体。当前 Conda Tk 使用 X11 核心字体后端，面板会自动注册 `~/.local/share/fonts/TimesNewRoman/` 中已建立 `fonts.dir` 索引的字体。

面板任务顺序为 01 Flat、02 Ramp、03 Door、04 Gravel、05 Transfer，之后是 05-1 Approach、05-2 Pregrasp、05-3 Pick + lift 和 05-4 Place。**Full mission** 是将坡道、开门、碎石、抓取、返回、放置和回家串联执行的入口；开门策略尚需后续改进。

把手预抓取 TCP 位于把手前方 0.05 m。门板与铰链侧门框之间排除内部碰撞，机器人和门框的碰撞保持启用。推门结束条件为实际门角不大于 −1.1 rad 且底盘越过门轴 0.20 m。门两侧压杆共用旋转轴，向下压最多 45° 并由轻弹簧回弹。场景增加简化门闩约束：夹爪轨迹绕实测把手铰轴转动，实际把手压下且双指接触稳定后释放，或手动模式压下约 0.30 rad 后释放；释放后保持打开直到场景重置。

松开把手后直接回到默认末端姿态，实际位置和姿态达到容差并稳定后继续下一任务。回位的指令速率由 `config_scene.yaml` 中的 `door_home_speed_m_s` 和 `door_home_angular_speed_rad_s` 控制，不改变其他任务的末端速度。

## 任务与命令

所有命令都在已加载上述环境的项目根目录执行。可增加 `--duration 秒数`；这里的时长为仿真时间。

| 任务 | 行为 |
|---|---|
| `flat`、`ramp`、`gravel` | 世界坐标路径点跟随、航向调整和到位停稳；坡道/碎石中间点连续通过 |
| `approach` | 根据圆柱当前位置计算停靠点并接近 |
| `pregrasp` | 自动接近、张爪并移动至预抓取位置 |
| `pick` | 自动接近、预抓取、闭爪、抬升并验证双指接触与真实升高，然后收臂 |
| `place` | 将已验证抓持的物体放到放置台；空手时拒绝启动 |
| `transfer` | 抓取、沿北侧返回路线搬运、放置 |
| `home` | 朝初始点方向返回，接近目标后调整至初始航向 |
| `door` | 接近把手、末端 roll −45°、夹持、围绕把手轴追踪圆弧位姿、推门、松爪及末端复位 |
| `mission` | 实验入口：坡道→开门→碎石→抓取→返回→放置→回家 |

直接在抓取台附近启动界面：

```bash
python mujoco/deploy/deploy_mujoco/go2_piper/go2_piper_scene.py --spawn pick
```

启动后自动执行抓取，界面保留观察：

```bash
python mujoco/deploy/deploy_mujoco/go2_piper/go2_piper_scene.py --spawn pick --task pick
```

无界面执行并保存结果：

```bash
python mujoco/deploy/deploy_mujoco/go2_piper/go2_piper_scene.py \
  --headless --spawn pick --task pick --duration 120 \
  --report outputs/missions/pick.json
```

无界面搬运放置入口：

```bash
python mujoco/deploy/deploy_mujoco/go2_piper/go2_piper_scene.py \
  --headless --spawn pick --task transfer --duration 500 \
  --report outputs/missions/transfer.json
```

完整任务的实验入口：

```bash
python mujoco/deploy/deploy_mujoco/go2_piper/go2_piper_scene.py --task mission --duration 900
```

`--spawn` 可选 `start/ramp/gravel/pick/door/place`。无界面运行默认尽快计算，任务结束后退出；`--realtime` 按实时速度运行，`--keep-running` 在任务完成后继续保持到设定时长。失败或任务未完成时退出码为 2。不指定 `--report` 时自动保存到 `outputs/missions/`，包含阶段、错误原因、底盘/末端/物体状态、双指接触和门角度。

## 配置与实现

- `mujoco/deploy/deploy_mujoco/go2_piper/config_scene.yaml`：路线、任务门限、夹爪、停靠距离、末端反馈、出生点；通过 `policy_config` 读取现有 `config_wbc.yaml` 的策略和 PD 参数。
- `mujoco/robots/go2_piper/scene_task.xml`：场景入口；`go2piper_task.xml` 为保留原模型的任务变体，保留独立开合关节和不可见 TCP，使用原夹爪网格；原版地板纹理、材质和摩擦参数已恢复。
- `mujoco/scenes/multitask/`：房间、坡道、门、碎石及任务物体，来自 UNIFP_DEPLOY 的对应场景文件。
- `mujoco/deploy/task_planner/geometry.py`：世界位姿与 WBC 混合坐标变换，使用完整 `link0` 姿态。
- `controller.py`：按名称映射机器人关节和执行器，保持原部署的 210 维观测、18 维动作及历史顺序；门、物体和手指不混入策略观测。
- `planner.py`：导航、末端轨迹、抓取/放置和实验任务；只通过高层指令驱动策略。末端位置使用有界反馈补偿策略稳态偏差，任务成功根据实际物理状态判定。
- `panel.py`、`runtime.py`：桌面面板、指令控制权、物理主循环及运行报告。无需 ROS、网页服务或额外的 UI 包。

原部署命令仍为：

```bash
python mujoco/deploy/deploy_mujoco/go2_piper/go2_piper.py config_wbc.yaml
```

最新一次完整无界面运行以当前本地速度配置完成，仿真时间 207.88 s；开门阶段未记录到机器人腿部与门框接触。该结果是单次验证，不代表其他配置均无碰撞。抓取抬升后末端沿底盘前向反方向收回约 0.06 m，再开始搬运。底盘速度命令采用加速度和加加速度限幅，参数详见配置文件。

## 历史运行记录与范围

本机无界面全流程从起点运行至回家并显示 COMPLETE，本次目标门角 −1.1 rad、预抓取距离 0.05 m 的复测用时 276.40 仿真秒（本机当前速度配置，单次结果）。到达推门切换条件时门角为 −1.1015 rad；推门阶段夹爪较早失去接触，门由后续身体接触继续推开，尚未验证持续握持开门的鲁棒性。搬运放置入口同样依据实际接触与支撑状态决定成功，不会将轨迹执行结束视为物体已经放好。

规划器使用 MuJoCo 世界位姿真值，固定路线不包含 SLAM 或自动避障。从当前位置到路线入口必须可直达。碎石为固定地形；当前策略训练地形是平面，地形迁移能力取决于该策略。默认模型来自当前部署目录，不会修改或重训策略。

开发回归检查可运行 `python scripts/check_scene_planner.py`。当前 14 项检查覆盖启动初值与历史、静止末端参考、手自动接管、地形速度上限、原网格与地板、坐标转换、抓取成功条件和门后直接回位。另做 25 秒同条件原版对比：10–25 秒采样中，两版四足接触率均为 100%；修复版末端指令变化为零，实际末端 X/Y/Z 峰峰值约为 0.73/0.45/0.04 mm，与原版接近。

## 仓库存储

官方历史和现有资产保持普通 Git 存储；`.gitattributes` 对这些原有目录关闭 LFS 过滤，避免内容不变的资产被误报为修改。本次训练的 `mujoco/deploy/policy/go2_piper/wbc/policy.pt` 单独使用 LFS，Git 提交保存指针，真实模型随 LFS 上传并在正常 checkout 时下载。新增大资产可按具体路径配置 LFS，再提交规则和文件。

普通 Git 资产本身已经随 clone 下载到工作目录；`.git/objects` 是其版本数据库，`.git/lfs/objects` 是 LFS 缓存。两者都由 Git 管理，不作为运行时资产路径。训练日志和 checkpoint 保持忽略，当前部署模型、环境加载脚本和依赖约束随仓库保存。
