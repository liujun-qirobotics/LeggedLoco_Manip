# Go2 + Piper WBC 训练

本目录记录 Go2 四足底盘与 Piper 机械臂的 Isaac Lab 全身控制训练。基础场景键盘部署见 [MuJoCo 部署说明](MUJOCO_DEPLOY_CN.md)。本次为已有的 `GO2-PIPER-WBC` / `GO2-PIPER-WBC-Play` 增强训练，并未新增机器人任务 ID。

## 相比源仓库的主要调整

| 项目 | 当前 Go2-Piper 实现 |
| --- | --- |
| 指令采样 | 在原有混合速度和站立采样中增加纯 X、纯 Y 样本；仍训练底盘速度和末端位姿跟踪。 |
| 末端目标 | X/Y 为 link0 局部坐标，Z 为世界高度。最终位置采样为 X `0.40～0.70 m`、Y `−0.35～0.35 m`、Z `0.10～0.80 m`；增加常规回收位姿和末端世界水平目标采样。 |
| 静止与机身 | 增加常规操作时的机身水平、左右足落点对齐和髋关节偏差约束；近静止时鼓励四足有效支撑。 |
| 前进和后退 | 增加纯 X/Y 零偏航角速度精度约束；纯前后直行时增加对角接触、单足持续支撑、四足共同相位和摆足高度约束。 |
| 足端滑动 | Go2 训练使用足端 link 原点相对世界的水平速度作为接地滑动近似，不再扣除机身速度；它不是精确的接触点速度。 |
| 机械臂动作 | 可选按关节扩展原始动作范围，覆盖 joint1 负向、joint2 正向和 joint3 负向；腿部动作基准不变。 |

速度课程和末端位置课程当前未启用；重置时采样范围会按 `limit_ranges` 设置。步态和静止约束有速度、末端位置等门控，是软约束，不代表所有工况强制执行固定对角步态。具体参数见 [训练配置](../../source/LeggedManip_Lab/LeggedManip_Lab/tasks/manager_based/leggedmanip_lab/config/go2_piper/wbc_env_cfg.py) 和同目录下的 `go2_rewards.py`。

Policy 为 `70 × 3 = 210` 维观测、18 维动作；Critic 为 102 维单帧观测。位置动作尺度为 `0.25`。物理步长 `0.005 s`，控制周期 `0.02 s`（50 Hz），每环境每次 PPO 采样 24 步。

## 从头训练

本轮已由用户在 MuJoCo 中完成初步验收：`logs/rsl_rl/go2_piper_wbc/2026-12-15_10-19-43_go2_fresh_trot_v2/`；该目录的 `exported/policy.pt` 与 `model_14999.pt` 的 actor 一致。

下次可按本轮配置从头训练；`15000` 次是训练预算，是否收敛需结合固定工况和中间 checkpoint 判断。

```bash
cd /home/ub/software/LeggedManip_Lab
source ./activate_leggedmanip.sh

python scripts/rsl_rl/train.py \
  --headless --task GO2-PIPER-WBC \
  --num_envs 4096 --max_iterations 15000 --device cuda:0 --seed 42 \
  --run_name go2_fresh_trot_v2 --go2_arm_limits --arm_learning_rate 0.0003
```

不指定 `--resume` 即从头训练；`--go2_arm_limits` 使完整分关节范围从第一步生效。日志位于 `logs/rsl_rl/go2_piper_wbc/<时间>_go2_fresh_trot_v2/`。用 `tensorboard --logdir logs/rsl_rl/go2_piper_wbc --port 6006` 查看训练曲线；奖励汇总不能代替固定指令下的足端、速度和姿态测试。

本轮日志在 10000 与 14999 次迭代的平均回报约为 `169.66` 与 `169.85`，但末端位置、姿态等指标变化不完全一致，不能仅凭回报认定某个更早 checkpoint 已达到相同效果。

## Play 与导出

```bash
python scripts/rsl_rl/play.py \
  --task GO2-PIPER-WBC-Play --num_envs 1 --device cuda:0 \
  --checkpoint /home/ub/software/LeggedManip_Lab/logs/rsl_rl/go2_piper_wbc/2026-12-15_10-19-43_go2_fresh_trot_v2/model_14999.pt \
  --go2_arm_limits
```

Play 在 checkpoint 同级 `exported/` 中导出 `policy.pt` 和 ONNX；重新导出会覆盖该目录中同名文件。过渡期续训模型需按实际扩展进度指定 `--arm_ramp_fraction`；本轮从头训练的完整范围为 `1.0`。

## 常用位置

- Isaac Lab 训练、奖励和采样：`source/LeggedManip_Lab/LeggedManip_Lab/tasks/manager_based/leggedmanip_lab/config/go2_piper/`。
- 机器人模型：`source/LeggedManip_Lab/LeggedManip_Lab/assets/go2_piper/` 和 `mujoco/robots/go2_piper/`。
- 基础部署配置：`mujoco/deploy/deploy_mujoco/go2_piper/config_wbc.yaml`。
- 多任务场景配置与入口：`config_scene.yaml`、`go2_piper_scene.py`，与基础场景键盘入口使用不同控制器。
