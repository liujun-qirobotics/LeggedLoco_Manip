# Go2-W + Piper MuJoCo 部署

此入口使用平地场景 `mujoco/robots/go2w_piper/scene.xml`，不依赖多任务场景或面板。策略文件是 Play 导出的 TorchScript `exported/policy.pt`；训练见 [Go2-W 训练说明](README.md)。

## 启动与键盘控制

```bash
cd /home/ub/software/LeggedManip_Lab
source ./activate_leggedmanip.sh

python mujoco/deploy/deploy_mujoco/go2w_piper/go2w_piper.py \
  config_wbc_wheel_level.yaml \
  --policy /绝对路径/exported/policy.pt \
  --go2w-arm-limits
```

`--go2w-arm-limits` 用于启用了 Piper 分关节扩展范围训练的新策略；旧 ±8 策略不加此参数。也可以在 YAML 中设置 `enable_expanded_arm_action_limits: true`。配置中的 `policy_path` 可作为默认策略，`--policy` 会临时覆盖它；`--duration 120` 可指定最长运行秒数。

| 按键 | 功能 |
| --- | --- |
| W / S、A / D、Q / E | 前后、左右、偏航速度 |
| I / K、J / L、U / O | 末端 X、Y、Z 目标 |
| 1 / 2、3 / 4、5 / 6 | roll、pitch、yaw，每次按下改变 5° |
| R、Esc | 速度与末端目标复位；退出 |

松开速度按键后指令保持，方向反转会先经过零速。初始末端目标为 `[0.55, 0, 0.55]`；启动关节 PD 保持 3 秒，随后 0.5 秒过渡到策略。按键监听需要图形桌面环境。

## 动作和末端范围

所有部署参数位于 [config_wbc_wheel_level.yaml](../../mujoco/deploy/deploy_mujoco/go2w_piper/config_wbc_wheel_level.yaml)。策略输入为 234 维、输出为 22 维；腿和轮保持原始动作 `±8`，位置尺度 `0.25`，轮速尺度 `8.0`。启用扩展范围后，Piper 原始动作上下限分别为：

```yaml
# 顺序为 joint1 ～ joint6
expanded_arm_action_lower: [-10.472, -8.0, -11.868, -8.0, -8.0, -8.3776]
expanded_arm_action_upper: [8.672, 12.56, 8.0, 8.0, 8.0, 8.3776]
```

前 5000 次渐进扩展的旧续训 checkpoint，须按训练时进度指定 `--arm-ramp-fraction 0～1`；完成扩展或从头训练的模型使用默认 `1.0`。不要通过全局放大 `policy_action_clip` 或 `position_action_scale` 代替分关节处理。

当前键盘指令设置为：

```yaml
# X/Y 为 link0 局部坐标，Z 为世界高度（米）
ee_position_limits: [[0.4, 0.7], [-0.35, 0.35], [0.0, 0.8]]
# roll、pitch、yaw（度）
manual_rpy_offsets_deg: [[-90, 90], [-90, 90], [-30, 30]]
```

键盘姿态目标以世界为水平参考、偏航跟随机身，随后换算到当前 link0；`auto_point_orientation` 在此入口关闭。指令范围并不等于训练采样范围或物理可达范围。Z 是 `end_effector` 原点的世界高度，不等于夹爪指尖净空；测试贴近地面时需同时观察实际姿态和碰撞。

## 螺旋轨迹测试

统一测试配置为 [config_helix.yaml](../../mujoco/deploy/test/config_helix.yaml)，其中可选择 Go2-W/Go2、策略路径、轨迹和输出目录。Go2-W 的新策略测试前，确保部署 YAML 的 `enable_expanded_arm_action_limits` 设为 `true`；该测试入口没有 `--go2w-arm-limits` 参数。

```bash
python mujoco/deploy/test/helix_test.py --robot go2w_piper \
  --policy /绝对路径/exported/policy.pt

# 无窗口
python mujoco/deploy/test/helix_test.py --robot go2w_piper \
  --policy /绝对路径/exported/policy.pt --headless
```

测试输出投影图、误差曲线、逐帧 CSV 和统计 JSON；相同输出目录会覆盖已有结果。测量点是 MuJoCo `end_effector` 原点。
