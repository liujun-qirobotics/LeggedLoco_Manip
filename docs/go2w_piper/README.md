# Go2-W + Piper 全身控制训练

本目录对应新的 Go2-W 四驱轮足底盘与 Piper 机械臂组合训练任务。它独立于现有 Go2-Piper WBC、多任务场景和 MuJoCo 螺旋测试；当前已建立 Isaac Lab 训练环境，并新增 [MuJoCo 基础部署与螺旋测试](MUJOCO_DEPLOY_CN.md)；策略质量和 MuJoCo 效果需要使用者自行验证，尚未实现实机部署。

## 模型来源与假设

- 底盘 URDF 与轮子网格来自宇树官方 [unitree_ros 的 go2w_description](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/go2w_description)，下载时版本 `de7f712acbe0b9dde77ca4e1c35183396c2a9b82`。原包声明 BSD，保留于 `go2w_package.xml`；原始 URDF 保留为 `go2w_official.urdf`。
- 机械臂、夹爪固定网格、关节和质量信息来自本项目现有 `mujoco/robots/go2_piper/go2piper.xml` 与其资源；安装姿态沿用该模型：机械臂 link0 在底盘 base 的 `(0, 0, 0.06) m`。这是仿真组合假设，不代表已核实实物支架。
- 组合 URDF 由 `scripts/tools/build_go2w_piper_urdf.py` 生成；通过 Isaac Lab URDF 转换得到相对引用的 USD。合并固定关节时保留 `link0` 和 `end_effector`，供现有 WBC 目标和奖励使用。机械臂网格路径相对于项目存储，不依赖本机其他工程。
- 四个轮关节沿用官方模型的连续关节与碰撞几何。轮电机的阻尼、延迟、动作范围与起始高度是初始仿真参数，需要根据实际底盘和训练结果调整；**不可直接用于实机控制**。

## 训练任务与动作

- 训练任务：`GO2W-PIPER-WBC`。
- 播放任务：`GO2W-PIPER-WBC-Play`。
- PPO 配置继承原 Go2-Piper WBC，实验日志独立保存在 `logs/rsl_rl/go2w_piper_wbc/`。
- 策略动作共 22 维：12 个腿关节和 6 个机械臂关节的目标位置，再加 4 个轮关节目标速度；腿臂动作比例为 0.25，轮速动作为 `8.0 rad/s × action`，均在对应执行器中受限。
- 策略观测包含 18 个腿臂关节位置、22 个关节速度（包括四个轮速）、22 个上一步动作和原有的机身、目标指令历史，共 234 维。连续轮关节角度不作为位置观测。
- 停用足式步行的空中时间、滑动惩罚和包含轮角度的旧镜像项。新增仅针对 12 个腿关节的左右镜像约束：Go2-W 在静止或直行时启用，横移和转向时关闭；Go2-W 停用原 0.35 rad 髋外展死区，新增世界坐标下轮轴侧倾惩罚。
- Go2-W 训练继承 Go2-Piper 的位置范围。环境重置时，位置课程函数将当前范围设为 `limit_ranges`，生效值为局部 X `[0.45, 0.70]`、局部 Y `[-0.35, 0.35]` 和世界 Z `[0.10, 0.80]`（米）。旧训练记录中的较窄 `ranges` 是重置前的配置。两种底盘采用相同的世界目标高度，轮式底盘的站高奖励单独设为 0.35 m。
- Go2-W 一半末端指令要求夹爪水平、偏航跟随机身，底盘水平奖励权重为 `-2.0`。新增的 `rear_wheel_x_alignment` 比较右后与左后轮轴心在底盘 X 方向的位置。站立或直行时对间距超过 3 cm 的部分施加平方惩罚，侧向指令超过 0.10 m/s 或偏航指令超过 0.10 rad/s 时关闭。

## 纯直行偏航角速度惩罚

纯前进或后退时，当前向速度指令绝对值不小于 0.05 m/s、横向与偏航角速度指令绝对值均不超过 0.001 时，额外惩罚实际机身偏航角速度，惩罚为 -0.5 × (实际偏航角速度 / 0.10 rad/s)²。横移、转向和站立时不启用，原始角速度跟踪奖励保持原值。TensorBoard 的 `Metrics/base_velocity/straight_yaw_abs_mean_rad_s` 为触发时的平均绝对偏航角速度，`straight_yaw_gated_samples` 为样本数。样本数为零时，平均值为零不代表偏航误差已消除。

## 四轮侧倾训练配置

Go2-W 的四个髋 Roll 默认角为 0 rad，前后大腿默认角均为 0.8 rad，小腿为 -1.5 rad。训练速度命令中约 20% 为站立，另外约 40% 为纯前后直行，其余为原有随机速度。直行、倒退或静止且横向速度指令不超过 0.10 m/s、偏航角速度指令不超过 0.10 rad/s 时，若末端目标局部 X 为 0.45～0.70 m、局部 Y 为 ±0.20 m、世界 Z 为 0.35～0.65 m，则轮轴相对世界水平面的侧倾超过 3° 的部分会受到惩罚。前轮单独计算，权重 -2.0，后轮权重 -0.25，两项尺度均为 0.1 rad。横移、转向或末端目标超出上述范围时该项关闭。

TensorBoard 的 Metrics/base_velocity/front_tilt_gate_fraction 表示奖励门控生效的步数占比；front_tilt_gated_samples 是参与统计的样本数，FR/FL_tilt_mean_deg 是门控生效时对应前轮侧倾绝对值平均角度，FR/FL_tilt_over_3deg_fraction 是超过 3° 的步数占比。如果参与样本数为 0，角度和比例显示为 0，不应解读为姿态达标。

新策略部署应使用 `config_wbc_wheel_level.yaml` 并通过 `--policy` 指定新导出的权重。原 `config_wbc.yaml` 保留旧策略对应的默认角。

## 运行

```bash
cd /home/ub/software/LeggedManip_Lab
source ./activate_leggedmanip.sh

# 检查关节数量、四个轮速响应和前向位移
python scripts/checks/check_go2w_piper.py --headless --device cuda:0

# 静态对比 URDF 与 MuJoCo 的轮中心、关节轴、限位和质量
python scripts/checks/compare_go2w_mujoco_urdf.py

# 检查 Isaac USD 轮中心、碰撞、关节和合并质量（环境需提供 pxr）
python scripts/checks/inspect_go2w_usd.py

# 小规模功能检查；输出 checkpoint 尚未训练到可用
python scripts/rsl_rl/train.py --headless --task GO2W-PIPER-WBC \
  --num_envs 16 --max_iterations 5 --device cuda:0 --seed 42

# 正式训练示例：环境数量和迭代数按显存、训练指标自行调整
python scripts/rsl_rl/train.py --headless --task GO2W-PIPER-WBC \
  --num_envs 1024 --max_iterations 10000 --device cuda:0 --seed 42

# 用训练生成的 checkpoint 播放，将路径替换为实际模型文件
python scripts/rsl_rl/play.py --task GO2W-PIPER-WBC-Play \
  --num_envs 1 --device cuda:0 --checkpoint /绝对路径/model_迭代号.pt
```

旧 Go2-Piper 的模型输入输出为 18 维动作，新任务为 22 维，**不能直接使用旧 checkpoint**。训练时需观察底盘高度、机身姿态、轮速、速度跟踪、末端误差和回合时长；小规模功能检查通过不代表完成训练或能适用于真实硬件。

## 重新生成 USD

先在项目根目录执行 `python scripts/tools/build_go2w_piper_urdf.py`，再在当前 Isaac Lab 环境运行：

```bash
python /home/ub/software/IsaacLab/scripts/tools/convert_urdf.py \
  source/LeggedManip_Lab/LeggedManip_Lab/assets/go2w_piper/go2w_piper.urdf \
  source/LeggedManip_Lab/LeggedManip_Lab/assets/go2w_piper/go2w_piper.usd \
  --headless --merge-joints --joint-target-type none --joint-stiffness 0 --joint-damping 0
```

转换器可能生成与当前机器路径相关的 `config.yaml`、`.asset_hash`，它们不是训练配置；USD 和 `configuration/` 需一同保留。重新生成后应再次运行轮驱动检查并核对关节与末端坐标。
