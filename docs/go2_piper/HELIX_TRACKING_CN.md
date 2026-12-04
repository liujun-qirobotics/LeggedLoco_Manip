# Go2-Piper 螺旋轨迹跟踪测试

独立程序 `mujoco/deploy/test/helix_tracking.py` 使用原始 `scene.xml` 和 `config_wbc.yaml` 指定的 WBC 模型，不依赖多任务场景。目标为世界坐标系中的圆柱螺旋线：

```text
x(t) = x0 - v*t
y(t) = yc + r*cos(2*pi*t/T + phase)
z(t) = zc + r*sin(2*pi*t/T + phase)
```

参考论文仿真式（44），默认半径 `r=0.15 m`、周期 `T=5 s`、轴向速度 `v=0.2 m/s`，持续 25 秒；物理步长 0.002 秒、策略周期 0.02 秒。圆心和初相位采用程序默认值，可通过参数调整。测量点是模型 `end_effector` 刚体原点，不是指尖 TCP。

程序使用 Go2-Piper WBC 策略和底盘 PI 位置跟踪，**没有实现论文的 MPC、在线残差学习或异质模型**。因此本测试可以观察当前系统表现，但与论文数值不是严格同条件比较。末端混合坐标指令采用测试脚本内的限幅；数据中记录了未限幅指令、最终指令和限幅状态。

在图形桌面运行，黄色虚线为目标轨迹、红线为实际轨迹：

```bash
cd /home/ub/software/LeggedManip_Lab
source ./activate_leggedmanip.sh
python mujoco/deploy/test/helix_tracking.py
```

无界面运行：

```bash
python mujoco/deploy/test/helix_tracking.py --headless
```

使用 `--help` 查看半径、周期、圆心、时长和输出目录等选项。默认结果写入 `outputs/helix_tracking/`：`trajectory_projections.png` 为三维及 X-Z、Y-Z 投影，`tracking_error.png` 为位置及投影误差，`samples.csv` 为原始采样，`summary.json` 为参数和统计结果；同一路径的结果会被下一次运行覆盖。

一次默认配置的无界面测试得到平均三维位置误差约 `0.0466 m`、RMSE 约 `0.0487 m`，末端指令限幅采样比例约 `8.48%`。这些只是一次仿真的结果，并非实机性能或跨条件保证。
