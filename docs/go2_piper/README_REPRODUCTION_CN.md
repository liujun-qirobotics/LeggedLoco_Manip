# LeggedManip_Lab 安装与训练指南

适用于 Ubuntu 22.04、NVIDIA GPU，训练任务为 Go2-Piper WBC。原机已完成 GO2-PIPER-WBC 的 4096 环境 × 10000 轮训练、策略导出与 MuJoCo 部署。新主机从零安装流程仍需在目标机器验证。

## 1. 环境版本与路径

| 组件 | 版本 |
| --- | --- |
| Isaac Sim（Standalone） | 5.1.0 |
| Isaac Lab | commit `492751759a`（不是 `v2.3.2` tag） |
| Conda 环境 / Python | `env_leggedmanip` / 3.11 |
| PyTorch / torchvision | 2.7.0+cu128 / 0.22.0+cu128 |
| RSL-RL / TensorDict | 5.0.1 / 0.9.0 |
| Packaging | 23.2 |
| MuJoCo（本机实际版本） | 3.17.0 |

原机为 RTX 3090 24GB，驱动 580.173.02。Isaac Lab commit 为原机验证通过的复现版本，并非作者指定版本。无需卸载系统 CUDA 12.4 或另外安装完整 CUDA Toolkit 12.8。

新主机按实际情况修改以下路径，后续安装命令使用这些变量：

```bash
export WORKSPACE="$HOME/software"
export PROJECT_ROOT="$WORKSPACE/LeggedManip_Lab"
export LEGGEDMANIP_LAB_ROOT="$WORKSPACE/IsaacLab"
export LEGGEDMANIP_SIM_ROOT="$WORKSPACE/isaac-sim-5.1.0"
export LEGGEDMANIP_CONDA_SH="$HOME/miniconda3/etc/profile.d/conda.sh"
```

目录结构：

```text
software/
├── isaac-sim-5.1.0/
├── IsaacLab/
│   └── _isaac_sim -> Isaac Sim 安装目录
└── LeggedManip_Lab/
    ├── docs/go2_piper/README_REPRODUCTION_CN.md
    ├── activate_leggedmanip.sh       # 已有环境加载脚本
    ├── leggedmanip_constraints.txt   # 已有依赖约束
    ├── scripts/
    ├── source/
    └── mujoco/
```

## 2. 新主机安装（已安装的电脑跳过）

安装 NVIDIA 驱动及 [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install)，将 [Isaac Sim 5.1.0 Standalone](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/download.html) 解压至上面的 Sim 目录，按安装包说明运行 `post_install.sh`（若提供）。

```bash
sudo apt update
sudo apt install -y git git-lfs curl unzip cmake build-essential ninja-build libgl1 libglib2.0-0
mkdir -p "$WORKSPACE"
source "$LEGGEDMANIP_CONDA_SH"
conda init bash
conda config --set auto_activate_base false

git clone https://github.com/isaac-sim/IsaacLab.git "$LEGGEDMANIP_LAB_ROOT"
cd "$LEGGEDMANIP_LAB_ROOT"
git checkout --detach 492751759a
ln -s "$LEGGEDMANIP_SIM_ROOT" _isaac_sim

git lfs install
git clone https://github.com/liujun-qirobotics/LeggedLoco_Manip.git "$PROJECT_ROOT"
cd "$PROJECT_ROOT"
git lfs pull
```

将已有的 `activate_leggedmanip.sh`、`leggedmanip_constraints.txt` 及本文复制至项目根目录。若迁移已有仓库，重建指向新 Sim 目录的 `_isaac_sim` 软链接；不要重复 clone。建议在原机用 `git rev-parse HEAD` 记录 LeggedManip_Lab 的版本，新机切换至相同 commit 后再 `git lfs pull`。

### 镜像源（国内网络按需设置）

```bash
export no_proxy="localhost,127.0.0.1,.tsinghua.edu.cn,.ustc.edu.cn,.nju.edu.cn${no_proxy:+,$no_proxy}"
export NO_PROXY="$no_proxy"
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
```

如需 Conda 清华源，将以下配置合并进 `~/.condarc`（保留已有重要设置；网络正常可跳过）：

```yaml
channels: [conda-forge, defaults]
default_channels:
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main
  - https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/r
custom_channels:
  conda-forge: https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud
channel_priority: strict
ssl_verify: true
auto_activate_base: false
```

### 安装 Isaac Lab、RSL-RL 和项目

```bash
cd "$LEGGEDMANIP_LAB_ROOT"
./isaaclab.sh --conda env_leggedmanip
conda activate env_leggedmanip
PIP_CONSTRAINT="$PROJECT_ROOT/leggedmanip_constraints.txt" ./isaaclab.sh -i rsl_rl

cd "$PROJECT_ROOT"
source ./activate_leggedmanip.sh
python -m pip install -c leggedmanip_constraints.txt -e source/LeggedManip_Lab
python -m pip install -c leggedmanip_constraints.txt -r requirements.txt
```

始终使用已有约束文件，避免 TensorDict 拉高 Torch 版本。安装前传入约束是针对原机安装问题的预防方案，尚未在新机实测；如果依赖解析失败，按末节处理，不要直接升级 Torch。

## 3. 日常环境加载与路径迁移

以后每个新终端进入实际项目根目录，执行：

```bash
cd ~/software/LeggedManip_Lab  # 换电脑时修改此路径
source ./activate_leggedmanip.sh
```

已有脚本若支持 `LEGGEDMANIP_SIM_ROOT`、`LEGGEDMANIP_LAB_ROOT`、`LEGGEDMANIP_CONDA_SH`，非默认目录布局时在 source 前设置第 1 节对应变量即可。如果使用旧版硬编码脚本，修改其中的 Conda、Isaac Sim 路径；也可将项目和 Sim 的路径改为相对脚本位置推导：

```bash
# 原有 activate_leggedmanip.sh 内的路径设置，可按需替换
export LEGGEDMANIP_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export LEGGEDMANIP_SIM_ROOT="${LEGGEDMANIP_SIM_ROOT:-$(dirname "$LEGGEDMANIP_ROOT")/isaac-sim-5.1.0}"
export LEGGEDMANIP_LAB_ROOT="${LEGGEDMANIP_LAB_ROOT:-$(dirname "$LEGGEDMANIP_ROOT")/IsaacLab}"
```

保留原脚本的 Conda 激活、CUPTI、cuSPARSELt 和代理分流设置；不要全局写入 `.bashrc`。移动项目后需重新执行 editable 安装；移动主机建议重新创建 Conda 环境，不直接复制旧环境目录。

## 4. 正式训练

在已加载环境的项目根目录执行。采用本机已完成的 4096 环境 × 10000 轮，seed 42，每 1000 轮保存 checkpoint，不修改源码或奖励配置。

```bash
python scripts/rsl_rl/train.py \
    --task GO2-PIPER-WBC \
    --num_envs 4096 \
    --max_iterations 10000 \
    --device cuda:0 --headless --seed 42 \
    --logger tensorboard \
    --run_name GO2_PIPER_WBC_4096_10000 \
    agent.save_interval=1000
```

源码默认也是 10000 轮；官方 README 的 5000 轮是另一组示例参数。保存间隔默认已是 1000，此处显式指定。显存不足时降低 `--num_envs`（会改变总采样量）。

训练日志、配置和模型位于：

```text
logs/rsl_rl/go2_piper_wbc/日期时间_GO2_PIPER_WBC_4096_10000/
├── params/agent.yaml
├── params/env.yaml
├── events.out.tfevents...
├── model_0.pt
├── model_1000.pt
├── model_2000.pt
├── model_3000.pt
├── model_4000.pt
├── model_5000.pt
├── model_6000.pt
├── model_7000.pt
├── model_8000.pt
├── model_9000.pt
└── model_9999.pt   # 正常结束时的最终模型，编号从 0 开始
```

## 5. TensorBoard 与 GPU 监控

另开终端，进入项目根目录并加载环境：

```bash
source ./activate_leggedmanip.sh
tensorboard --logdir logs/rsl_rl/go2_piper_wbc --host 127.0.0.1 --port 6006
```

本地浏览器访问 <http://localhost:6006>，训练期间自动更新。比较不同任务时，将 `--logdir` 改成 `logs/rsl_rl`。

重点关注平均奖励、Episode Length、机械臂末端位置/姿态误差、底盘线速度/角速度跟踪误差。GPU 监控另开终端运行 `watch -n 1 nvidia-smi`。

## 6. Checkpoint 与断点续训

在项目根目录选择正式训练的运行目录及模型（以下选择最新的 10000 轮正式实验；也可以直接指定实际路径）：

```bash
RUN_DIR=$(find "$PWD/logs/rsl_rl/go2_piper_wbc" -maxdepth 1 -type d \
    -name '*_GO2_PIPER_WBC_4096_10000' | sort | tail -n 1)
CHECKPOINT="$RUN_DIR/model_9999.pt"
```

训练尚未结束时，将文件名换为已保存的 `model_1000.pt` 等。续训示例：从同一运行目录的 `model_2000.pt` 额外训练 1000 轮。

```bash
python scripts/rsl_rl/train.py --task GO2-PIPER-WBC \
    --num_envs 4096 --max_iterations 1000 --device cuda:0 --headless \
    --seed 42 --logger tensorboard --resume \
    --load_run "$(basename "$RUN_DIR")" --checkpoint model_2000.pt \
    --run_name resume_2000 agent.save_interval=1000
```

`--max_iterations` 为本次额外训练轮数，不是最终累计轮数。

## 7. 评估、Play 和导出

先停止大规模训练，释放 GPU 显存。在已加载环境的项目根目录，使用第 6 节设置的有效 `CHECKPOINT` 路径。

**可视化推理：**

```bash
python scripts/rsl_rl/play.py --task GO2-PIPER-WBC \
    --num_envs 1 --device cuda:0 --seed 123 --checkpoint "$CHECKPOINT"
```

**固定长度视频评估：**

```bash
python scripts/rsl_rl/play.py --task GO2-PIPER-WBC \
    --num_envs 1 --device cuda:0 --seed 123 --checkpoint "$CHECKPOINT" \
    --headless --video --video_length 500
```

视频保存在对应运行目录的 `videos/play/`。比较不同 checkpoint 时保持任务、seed、环境数及视频长度一致，观察行走稳定性、末端跟踪和跌倒情况。这是官方 Play 的推理评估，不更新策略；它不自动生成定量测试报告，TensorBoard 训练曲线也不等同独立测试结果。此精简版不引入额外评估代码。

**策略导出：** 官方 `play.py` 加载 checkpoint 后会尝试自动导出，无需额外脚本。导出位置为 `$RUN_DIR/exported/`：

- `policy.pt`：TorchScript 推理模型。
- `policy.onnx`：ONNX 推理模型。

导出完成后可关闭 Play；同一运行目录切换 checkpoint 会覆盖导出文件，需要保留时先复制到其他目录。

**MuJoCo Sim-to-Sim（可选）：** 将 `mujoco/deploy/deploy_mujoco/go2_piper/config_wbc.yaml` 的 `policy_path` 修改为本次导出的 `policy.pt` 绝对路径，再运行：

```bash
python mujoco/deploy/deploy_mujoco/go2_piper/go2_piper.py config_wbc.yaml
```

不要将训练 checkpoint `model_*.pt` 当作 TorchScript 部署模型。本机已完成策略导出与原版 MuJoCo 部署；视频评估命令不表示已有独立定量报告。多任务场景与新版面板见 [运行指南](GO2_PIPER_MISSION_CN.md)。

## 8. 常见问题（仅出现错误时处理）

- **清华源 SSL EOF：** 使用第 2 节的代理分流设置，保持 SSL 验证开启。
- **Torch / TensorDict / Packaging 冲突：** 固定表中版本，使用 `python -m pip install -c leggedmanip_constraints.txt tensordict==0.9.0 packaging==23.2 pytest==8.3.5 wheel==0.45.1`。如 Packaging 报 `no RECORD`，用 `python -m pip install --ignore-installed --no-deps packaging==23.2`；仅在确认 23.2 元数据完整、26.4 的 METADATA 和 RECORD 均缺失时，将损坏的 `packaging-26.4.dist-info` 移出当前 Conda 的 site-packages 备份，不删除 `packaging/`。
- **`libcusparseLt.so.0` 或 `cuptiActivityEnableDriverApi` 报错：** 确保环境加载脚本优先设置以下两个动态库目录（原机已验证）。若 Conda 中缺少 cuSPARSELt，可用 Isaac Sim 的 `exts/omni.isaac.ml_archive/pip_prebundle/cusparselt/lib`，或安装匹配版本 `python -m pip install --ignore-installed --no-deps nvidia-cusparselt-cu12==0.6.3`。

```bash
# 已激活 env_leggedmanip，且 SIM 路径已设置
export CUPTI_LIB="$LEGGEDMANIP_SIM_ROOT/exts/omni.isaac.ml_archive/pip_prebundle/nvidia/cuda_cupti/lib"
export CUSPARSELT_LIB="$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cusparselt/lib"
export LD_LIBRARY_PATH="$CUPTI_LIB:$CUSPARSELT_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

- **Conda 插件 `_pydantic_core` 报错：** 可在干净终端处理 Conda，避免 Isaac Sim 的 PYTHONPATH 污染 base；不盲目升级 Pydantic。
- **新终端自动进入 base / OpenVINO Python 警告：** 执行 `conda config --set auto_activate_base false`，重开终端。若仍报警，注释 `.bashrc` 的 `source /opt/intel/openvino_2022/setupvars.sh`，在需要 OpenVINO 的兼容 Python 环境中按需执行。不降级训练环境 Python。
- **pip check 的其他警告：** 原机仍存在 USD、FastAPI/Starlette 等非核心依赖警告，但 PPO 已跑通；不要为消除警告盲装 `usd-core` 或升级 Torch。

参考：[LeggedManip_Lab 官方仓库](https://github.com/zzzJie-Robot/LeggedManip_Lab) · [Isaac Lab 固定版本](https://github.com/isaac-sim/IsaacLab/commit/492751759a)。
