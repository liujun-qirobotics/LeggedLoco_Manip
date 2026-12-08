# Go2-W + Piper MuJoCo 基础部署与螺旋测试

该入口使用基础平地场景，不依赖多任务房间或桌面面板。默认策略是本机 `logs/rsl_rl/go2w_piper_wbc/2026-12-04_17-15-37/exported/policy.pt`，可在配置中修改或通过 `--policy` 覆盖。模型为 TorchScript，不是训练 checkpoint。

## 键盘部署

```bash
cd /home/ub/software/LeggedManip_Lab
source ./activate_leggedmanip.sh
python mujoco/deploy/deploy_mujoco/go2w_piper/go2w_piper.py config_wbc.yaml
```

打开 MuJoCo 窗口后：`W/S` 控制前后速度、`A/D` 控制横向速度、`Q/E` 控制转向；`I/K`、`J/L`、`U/O` 控制机械臂末端 X/Y/Z；`1/2`、`3/4`、`5/6` 调整姿态。沿用原项目键盘控制器：**松开方向键后当前速度指令保持，按 R 复位速度和末端目标，Esc 退出**。全局按键监听依赖图形桌面和 X11/pynput 环境。

也可指定策略与时长：

```bash
python mujoco/deploy/deploy_mujoco/go2w_piper/go2w_piper.py config_wbc.yaml \
  --policy /绝对路径/policy.pt --duration 120
```

配置文件为 `mujoco/deploy/deploy_mujoco/go2w_piper/config_wbc.yaml`，包含中文注释。wheel-level 配置的启动关节目标单独设置在 startup_angles：前大腿 0.8 rad、后大腿 1.0 rad，Piper 第五关节约 5°。PD 保持 3 秒后，策略输出在 startup_blend_s 指定的 0.5 秒内平滑接管；策略观测及动作的默认关节角基准不变。手动初始和 R 复位末端目标为 `[0.50, 0, 0.45]`，末端姿态相对于世界保持水平，偏航跟随机身。在这个目标下，旧策略的短时站立测试中机身平均 Pitch 约 +36°。重新训练后可用下列命令对比机身和夹爪 Pitch、前进速度及两后轮轴心的前后错位。

```bash
python scripts/checks/check_go2w_straight.py --policy /绝对路径/exported/policy.pt
python scripts/checks/check_go2w_straight.py --policy /绝对路径/exported/policy.pt --position 0.65 0 0.60
```

策略输入为三帧共 234 维观测，输出 22 维动作；18 个腿臂动作经位置 PD、四个轮动作经速度 PD 计算力矩。脚本使用关节名称匹配，轮速按 FR/FL/RR/RL 训练顺序排列。世界水平补偿改变的是目标姿态，不是底盘姿态控制器。

## 螺旋轨迹测试

统一入口支持 Go2-W + Piper 与 Go2 + Piper。机器人、部署配置、策略、轨迹、仿真和底盘反馈参数均在 `mujoco/deploy/test/config_helix.yaml` 中设置，路径相对于该 YAML 文件解析。

```bash
python mujoco/deploy/test/helix_test.py
python mujoco/deploy/test/helix_test.py --headless
python mujoco/deploy/test/helix_test.py --robot go2_piper
```

也可使用 `--config 其他配置.yaml` 或 `--policy 策略路径` 临时覆盖。黄色虚线为目标轨迹，红线为实际轨迹。结果包含 X-Z、Y-Z 投影图、误差曲线、逐帧 CSV 和统计 JSON。相同输出目录会覆盖已有结果。测量点为 MuJoCo `end_effector` 原点；测试包含底盘 PI 轨迹反馈，末端姿态使用原测试的位置相关朝向规则。

## 模型来源与差异

Go2-W 底盘基础 XML 和轮网格取自 [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco/tree/main/unitree_robots/go2w)，版本 `1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d`；机械臂来自本项目 Go2-Piper 模型。生成脚本 `scripts/tools/build_go2w_piper_mjcf.py` 将轮子和主要刚体的惯性参数按本项目 Go2-W 训练 URDF 调整，并保留 Piper 安装偏移。轮子网格和接触求解来自 MuJoCo 模型，和 Isaac Lab 中的 DAE 碰撞形状、接触求解以及执行器随机延迟并不完全相同；当前部署不模拟训练中的 0–4 步随机执行器延迟。故策略在此环境的表现需要另行观察，不能由训练收敛推断。

这些文件是仿真部署，未经实机参数标定；当前策略训练输出与新部署未由代码编写过程运行验证。
