# Go2-Piper 文档与配置索引

本目录集中保存本分支的 Go2-Piper 复现和多任务使用文档。运行命令均在项目根目录执行；本地使用的 Conda 环境为 `env_leggedmanip`。配置文件仍放在部署代码目录，因为程序按原位置读取；文档整理不改变模型、任务参数或启动入口。

## 应该先看哪份文档

| 文件 | 用途 |
| --- | --- |
| [安装与训练复现指南](README_REPRODUCTION_CN.md) | 本机环境、安装、训练、评估、导出及原版 MuJoCo 部署步骤。 |
| [多任务与面板运行指南](GO2_PIPER_MISSION_CN.md) | 多任务场景、面板、手自动切换、速度设置、任务流程、命令与验证记录。 |
| [螺旋轨迹跟踪测试](HELIX_TRACKING_CN.md) | 基础场景螺旋轨迹测试、运行命令、输出与适用范围。 |
| [官方项目中文说明](../../README_CN.md) / [英文说明](../../README.md) | 官方项目整体安装、支持的机器人和基础用法。 |
| [环境与项目结构](../ENV_DETAILS_CN.md) / [英文版](../ENV_DETAILS.md) | 官方通用环境、目录和关键代码说明，并非 Go2-Piper 专属。 |
| [WBC 混合坐标系](../WBC_MIXED_FRAME_CN.md) / [英文版](../WBC_MIXED_FRAME.md) | WBC 末端位置及姿态的坐标约定，适用于项目中的 WBC，不是另一套配置。 |

## Go2-Piper YAML：各自做什么

| 文件 | 性质和用途 | 何时修改 |
| --- | --- | --- |
| [多任务场景配置](../../mujoco/deploy/deploy_mujoco/go2_piper/config_scene.yaml) | **本次新增**。`go2_piper_scene.py` 默认读取：速度、导航、抓取、夹爪、门、出生点、路径点及场景路径；通过 `policy_config` 继续读取 WBC 策略配置。文件内已逐项注明中文含义和单位。 | 调整多任务行为或面板运行参数时。 |
| [WBC 部署配置](../../mujoco/deploy/deploy_mujoco/go2_piper/config_wbc.yaml) | 原项目配置。多任务入口和原版 `go2_piper.py config_wbc.yaml` 都会使用其 WBC 模型路径、仿真步长、18 关节 PD、动作缩放及默认关节角。 | 更换 WBC TorchScript 模型或确需调整部署 PD 时；应与训练策略的观测和关节顺序保持一致。 |
| [基础策略部署配置](../../mujoco/deploy/deploy_mujoco/go2_piper/config.yaml) | 原项目的普通策略部署配置，指向非 WBC 模型；不是多任务默认配置。 | 运行普通策略部署时按需修改；修改它不会调整多任务的速度和路线。 |
| [资产转换配置](../../source/LeggedManip_Lab/LeggedManip_Lab/assets/go2_piper/config.yaml) | Isaac Lab 的 URDF/USD 资产转换配置，描述关节驱动和碰撞设置；不是多任务规划器参数。 | 重新生成或研究训练侧机器人资产时查看。 |

其他机器人目录下的 `config.yaml`、`config_wbc.yaml` 分别服务各自的机器人部署；项目根目录的 `.pre-commit-config.yaml` 是代码格式和提交检查工具的配置，不是机器人控制参数。训练配置主要由 `source/` 中的 Python 配置类定义，并非都写在 YAML 中。

## 常用调参位置

- 平地、坡道、碎石和持物速度：`config_scene.yaml` 的 `navigation.speed_profiles`；手动控制速度：`manual_velocity_limits`。这些是上限，实际速度还受全局 `velocity_limits`、速度规划和策略响应影响。
- 平滑性：`acceleration_limits` 和 `velocity_jerk_limits` 分别限制速度指令的加速度和加加速度；调小通常更柔和但响应更慢。
- 路线和起点：`routes`、`spawns`；`routes.home` 当前只使用最后一个点作为回家目标，前两点是旧路线数据，不参与当前回程。
- 抓取/放置与门：`manipulation`、`gripper`、`door`。`door.minimum_open_angle_rad` 目前未被切换逻辑读取；门预抓取距离 0.05 m、实际切换门角 −1.10 rad 及收臂约 0.06 m 当前写在规划器中，不能通过该 YAML 直接调整。
- 面板中的速度 Apply 只影响本次运行；持久生效需修改 YAML。修改后重新启动并观察机器人和物体的实际状态。

## 其他 Markdown

根目录 `PROJECT_INTRO.md` 是项目介绍，`CONTRIBUTING.md` 是贡献方式，`CODE_OF_CONDUCT.md` 是社区行为准则；它们属于整个项目，保留在原位置。`docs/imgs/` 和 `docs/videos/` 保存通用文档素材，任务指南引用的面板图片也继续位于 `docs/imgs/`。
