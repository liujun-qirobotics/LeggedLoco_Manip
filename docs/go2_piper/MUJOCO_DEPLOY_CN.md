# Go2 + Piper MuJoCo 部署

基础场景使用 `mujoco/robots/go2_piper/scene.xml` 和键盘控制；训练与 Play 见 [训练说明](README.md)。本轮策略为用户确认达到初步验收的仿真版本。

## 启动

```bash
cd /home/ub/software/LeggedManip_Lab
source ./activate_leggedmanip.sh

python mujoco/deploy/deploy_mujoco/go2_piper/go2_piper.py \
  config_wbc.yaml \
  --policy /home/ub/software/LeggedManip_Lab/logs/rsl_rl/go2_piper_wbc/2026-12-15_10-19-43_go2_fresh_trot_v2/exported/policy.pt \
  --go2-arm-limits
```

`--policy` 临时覆盖 YAML 的 `policy_path`。当前 YAML 默认指向 `mujoco/deploy/policy/go2_piper/wbc/policy.pt`，其内容与本轮策略不同，因此不要省略上述 `--policy`，除非已自行更新默认策略路径或文件。

`--go2-arm-limits` 启用训练时的分关节动作限幅；也可将 YAML 中 `enable_expanded_arm_action_limits` 设为 `true`。旧策略如需保留旧限幅，不使用该参数并将配置设为 `false`。过渡期续训模型需按进度使用 `--arm-ramp-fraction`，本轮从头训练模型用默认 `1.0`。

| 按键 | 功能 |
| --- | --- |
| W / S、A / D、Q / E | 前后、左右、偏航速度 |
| I / K、J / L、U / O | 末端 X、Y、Z 目标 |
| 1 / 2、3 / 4、5 / 6 | roll、pitch、yaw 偏移；每次按下 5° |
| R | 停止速度并重置末端目标；当前重置位置为 `[0.5, 0, 0.4]` |

启动位置目标为 `[0.5, 0, 0.45]`，策略在启动约 3 秒**墙钟时间**后接管；程序不是以仿真时间定义这段等待。键盘指令松键后保持，速度方向切换会先经过零速。关闭 MuJoCo 窗口可退出。

## 动作、关节与末端范围

参数见 [config_wbc.yaml](../../mujoco/deploy/deploy_mujoco/go2_piper/config_wbc.yaml)。Policy 输入为 210 维，输出为 18 维；位置目标为 `默认角 + 0.25 × 动作`。启用分关节限幅后，腿部原始动作为 `±10`，Piper 顺序 joint1～joint6 为：

```yaml
expanded_arm_action_lower: [-10.472, -10.0, -11.868, -10.0, -10.0, -10.0]
expanded_arm_action_upper: [10.0, 12.56, 10.0, 10.0, 10.0, 10.0]
```

这是**策略原始动作范围**，不是机械臂实际可达角度；模型的物理关节限位、力矩和控制误差仍会影响实际运动。

```yaml
# link0 局部 X/Y 与世界 Z，单位 m
ee_position_limits: [[0.4, 0.7], [-0.35, 0.35], [0.0, 0.8]]
# roll、pitch、yaw 的键盘偏移范围，单位度
manual_rpy_offsets_deg: [[-90, 90], [-90, 90], [-30, 30]]
manual_orientation_world: true
manual_auto_point_orientation: false
```

当前键盘零姿态以世界水平为参考、航向跟随机身，程序每控制步转换至 link0。部署范围比训练目标范围更宽；指令允许不代表该姿态可达，也不保证训练已覆盖。世界 Z 是 `end_effector` 原点高度，不是夹爪指尖与地面的距离。

## 多任务场景和螺旋测试

多任务入口为 `python mujoco/deploy/deploy_mujoco/go2_piper/go2_piper_scene.py`，参数在 `config_scene.yaml`。它使用独立的 `task_planner` 控制器，不能假定基础入口的 `--go2-arm-limits` 与世界姿态转换自动适用；更换新策略前须另行对齐并验证。

螺旋测试入口和参数位于 `mujoco/deploy/test/helix_test.py`、`config_helix.yaml`。当前 Go2 螺旋驱动使用自身的全局动作裁剪，不自动应用基础入口的分关节限幅；与本轮策略做严格一致性测试前需先对齐控制器。
