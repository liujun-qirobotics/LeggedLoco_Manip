# Go2-W + Piper 训练

本目录介绍 Go2-W 四驱轮足底盘与 Piper 机械臂的 Isaac Lab 全身控制（WBC）训练。机器人使用本项目组合模型；MuJoCo 平地部署和键盘控制见 [部署说明](MUJOCO_DEPLOY_CN.md)。本任务与 Go2-Piper 多任务场景和规划器独立。

## 与源仓库 Go2-Piper WBC 的主要区别

| 项目 | Go2-W + Piper 的实现 |
| --- | --- |
| 机器人和任务 | 新增 Go2-W 底盘、Piper 组合 URDF/USD，以及 `GO2W-PIPER-WBC` / `GO2W-PIPER-WBC-Play` 任务。Piper link0 相对底盘安装高度为 0.06 m。 |
| 动作与观测 | 22 维动作：12 个腿关节位置、6 个机械臂关节位置、4 个轮速；策略为三帧 234 维观测，包含四轮速度，不输入连续轮角度。 |
| 运动目标 | 保留底盘速度与末端位姿的 WBC 跟踪，增加纯前后、纯横移、纯偏航与混合指令采样；另有直行零偏航和左右轮目标速度差、纯横移进展及转向平移等约束。 |
| 轮足站姿 | 髋 Roll 默认 0、四个大腿默认 0.8 rad、小腿默认 −1.5 rad；常规站立/直行下约束站高、左右轮前后对齐和轮轴侧倾。 |
| 低位操作 | 低位且近静止时惩罚前小腿接触和过低机身高度；Piper joint1、2、3、6 支持分关节扩展动作范围。 |
| 轮子奖励 | 停用不适合直接用于滚轮的原足端滑动、腾空时间和轮角镜像奖励；当前没有启用固定侧移抬腿顺序奖励。 |

动作位置尺度为 0.25，轮速尺度为 8.0；常规腿、轮原始动作限幅为 ±8。扩展机械臂动作范围由 `--go2w_arm_limits` 启用，不改变腿和轮的限幅。底盘速度指令中站立、纯 X、纯 Y、纯偏航、混合分别约占 20%、25%、25%、15%、15%；纯 Y 样本中负方向比例为 65%。详细参数以 [训练配置](../../source/LeggedManip_Lab/LeggedManip_Lab/tasks/manager_based/leggedmanip_lab/config/go2w_piper/wbc_env_cfg.py) 为准。

末端目标 X、Y 是 link0 坐标，Z 是世界高度。当前训练的最终位置采样范围为 X `0.40～0.70 m`、Y `−0.35～0.35 m`、Z `0.10～0.80 m`；课程未启用时，重置过程将采样范围设为 `limit_ranges`，初始 `ranges` 不是长期采样范围。约一半姿态为世界水平，其他为位置相关的随机姿态。部署键盘允许的范围可以更宽，但不代表训练已覆盖所有这些位姿。

## 从头训练

不需要旧 checkpoint、`--resume` 或旧策略参考。建议以 **4096 环境、15000 次迭代**为初始预算，并从 8000、10000 次迭代开始查看中间 checkpoint；效果已满足需求时可以停止。该预算是起点，不是从头训练收敛的保证：已有的长训练是在旧策略基础上续训，不能把它的迭代数直接等同于从零训练。

```bash
cd /home/ub/software/LeggedManip_Lab
source ./activate_leggedmanip.sh

python scripts/rsl_rl/train.py \
  --headless \
  --task GO2W-PIPER-WBC \
  --num_envs 4096 \
  --max_iterations 15000 \
  --device cuda:0 \
  --seed 42 \
  --run_name scratch_arm_limits \
  --go2w_arm_limits \
  --arm_learning_rate 0.0003
```

从头训练直接使用完整分关节范围，**不使用旧策略行为保持或镜像教师**。先检查正负 Y、yaw、站立、前后直行、低位末端位置/姿态与前小腿接触，再选择 checkpoint；平均奖励不能单独证明低位抓取已经收敛。

日志和 checkpoint 位于 `logs/rsl_rl/go2w_piper_wbc/<时间>_scratch_arm_limits/`。需要可视化时运行：

```bash
tensorboard --logdir logs/rsl_rl/go2w_piper_wbc --port 6006
```

重点关注 `Metrics/ee_pose/position_error`、`orientation_error`、`Metrics/base_velocity/lateral_positive/negative_*`、`yaw_positive/negative_*`、`Episode_Reward/low_target_calf_contact` 和 `ArmActionLimit/expanded_fraction`。这些是训练采样下的汇总统计，侧移速度和低位接触仍需在固定目标下单独测试。

## Play 与导出

```bash
python scripts/rsl_rl/play.py \
  --task GO2W-PIPER-WBC-Play --num_envs 1 --device cuda:0 \
  --checkpoint /绝对路径/model_迭代号.pt --go2w_arm_limits
```

Play 会在 checkpoint 同级的 `exported/` 中生成 `policy.pt` 和 ONNX。该参数使 Play 使用与训练一致的分关节限幅；旧的 ±8 策略不要使用该参数。从头训练的扩展比例固定为 1；渐进扩展期的旧续训 checkpoint 则需要使用对应的 `--arm_ramp_fraction`。

## 模型与配置位置

- Isaac Lab 机器人：`source/LeggedManip_Lab/LeggedManip_Lab/assets/go2w_piper/`；MuJoCo 机器人：`mujoco/robots/go2w_piper/`。
- 底盘来源：[unitree_ros Go2-W 模型](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/go2w_description)；MuJoCo 底盘基础模型来自 [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco/tree/main/unitree_robots/go2w)，机械臂来自项目已有 Piper 模型。
- 奖励与采样：`mdp/rewards.py`、`mdp/go2w_velocity_command.py`；分关节限幅：`config/go2w_piper/agents/arm_action_limits.py`。
- `scripts/tools/build_go2w_piper_urdf.py` 和 `build_go2w_piper_mjcf.py` 用于生成组合模型；重新生成 USD 后应同时保留其 `configuration/` 依赖目录。

当前结论限于仿真；模型安装、轮驱动与接触参数尚需针对实机核对。
