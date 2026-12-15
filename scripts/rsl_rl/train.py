# Copyright (c) 2025-2026, Junjie Zhu.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--behavior_teacher", type=str, default=None, help="Go2-W 续训行为保持参考 TorchScript 策略路径。")
parser.add_argument("--behavior_reference_checkpoint", type=str, default=None,
                    help="中断后续训时指定原始参考 checkpoint，用于校验参考策略及恢复镜像衰减进度。")
parser.add_argument("--behavior_weight", type=float, default=0.05, help="行为保持奖励的每秒权重，默认 0.05。")
parser.add_argument("--mirror_weight", type=float, default=0.8, help="负侧移镜像动作参考的初始权重，0 表示关闭。")
parser.add_argument("--mirror_decay_iterations", type=int, default=20000, help="镜像参考逐步衰减至 10%% 的迭代数。")
parser.add_argument("--go2w_arm_limits", action="store_true", help="启用 Piper 按关节动作限幅扩展。")
parser.add_argument("--go2_arm_limits", action="store_true", help="Go2-Piper 启用机械臂分关节动作范围。")
parser.add_argument("--go2_arm_start_iteration", type=int, default=0,
                    help="重启同一轮 Go2 续训时，已完成的动作范围扩展迭代数。")
parser.add_argument("--arm_ramp_iterations", type=int, default=5000, help="机械臂动作限幅从旧范围扩展至新范围的迭代数。")
parser.add_argument("--arm_learning_rate", type=float, default=1e-4, help="机械臂范围调整续训的 PPO 初始学习率。")
parser.add_argument("--preserve_optimizer", action="store_true", help="继续中断的同一轮训练时保留优化器状态。")
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
parser.add_argument("--export_io_descriptors", action="store_true", default=False, help="Export IO descriptors.")
parser.add_argument(
    "--ray-proc-id", "-rid", type=int, default=None, help="Automatically configured by Ray integration, otherwise None."
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Check for minimum supported RSL-RL version."""

import importlib.metadata as metadata
import platform

from packaging import version

# check minimum supported rsl-rl version
RSL_RL_VERSION = "3.0.1"
installed_version = metadata.version("rsl-rl-lib")
if version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    if platform.system() == "Windows":
        cmd = [r".\isaaclab.bat", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    else:
        cmd = ["./isaaclab.sh", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    print(
        f"Please install the correct version of RSL-RL.\nExisting version is: '{installed_version}'"
        f" and required version is: '{RSL_RL_VERSION}'.\nTo install the correct version, run:"
        f"\n\n\t{' '.join(cmd)}\n"
    )
    exit(1)

"""Rest everything follows."""

import logging
import os
import time
from datetime import datetime

import gymnasium as gym
import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# import logger
logger = logging.getLogger(__name__)

import LeggedManip_Lab.tasks  # noqa: F401

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    if args_cli.go2_arm_limits:
        if args_cli.task != 'GO2-PIPER-WBC':
            raise ValueError('--go2_arm_limits 仅支持 GO2-PIPER-WBC')
        if args_cli.go2w_arm_limits or args_cli.behavior_teacher:
            raise ValueError('Go2 续训不能混用 Go2-W 专用动作限幅或行为参考')
        if args_cli.arm_learning_rate <= 0 or args_cli.arm_ramp_iterations < 0 or args_cli.go2_arm_start_iteration < 0:
            raise ValueError('学习率必须大于零，机械臂扩展迭代数必须非负')
        from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.go2_piper.agents.arm_action_limits import configure_arm_limits
        configure_arm_limits(env_cfg)
        agent_cfg.clip_actions = None
        agent_cfg.algorithm.learning_rate = args_cli.arm_learning_rate
    if args_cli.go2w_arm_limits:
        if args_cli.task != 'GO2W-PIPER-WBC':
            raise ValueError('机械臂范围仅支持 GO2W-PIPER-WBC')
        if agent_cfg.resume and not args_cli.behavior_teacher:
            raise ValueError('机械臂范围续训需要原策略 --behavior_teacher 以保持原有行为和恢复扩展进度')
        # 全局包装器先放宽到 13，具体各维度仍由 Go2WActionLimitWrapper 单独限制。
        agent_cfg.clip_actions = 13.0
        if args_cli.arm_learning_rate <= 0:
            raise ValueError('--arm_learning_rate 必须大于零')
        agent_cfg.algorithm.learning_rate = args_cli.arm_learning_rate
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # handle deprecated configurations
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, installed_version)

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    # check for invalid combination of CPU device with distributed training
    if args_cli.distributed and args_cli.device is not None and "cpu" in args_cli.device:
        raise ValueError(
            "Distributed training is not supported when using CPU device. "
            "Please use GPU device (e.g., --device cuda) for distributed training."
        )

    # multi-gpu training configuration
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        # set seed to have diversity in different threads
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # The Ray Tune workflow extracts experiment name using the logging line below, hence, do not
    # change it (see PR #2346, comment-2819298849)
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    # set the IO descriptors export flag if requested
    if isinstance(env_cfg, ManagerBasedRLEnvCfg):
        env_cfg.export_io_descriptors = args_cli.export_io_descriptors
    else:
        logger.warning(
            "IO descriptors are only supported for manager based RL environments. No IO descriptors will be exported."
        )

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # save resume path before creating a new log_dir
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    start_time = time.time()

    # wrap around environment for rsl-rl
    if args_cli.go2_arm_limits:
        from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.go2_piper.agents.arm_action_limits import Go2ActionLimitWrapper
        env = Go2ActionLimitWrapper(env, ramp_iterations=args_cli.arm_ramp_iterations if agent_cfg.resume else 0,
                                    steps_per_iteration=agent_cfg.num_steps_per_env,
                                    start_iteration=args_cli.go2_arm_start_iteration)
        print('[INFO]: Go2 Piper per-joint action limits with gradual expansion enabled.')
    elif args_cli.behavior_teacher:
        if args_cli.task != "GO2W-PIPER-WBC" or not agent_cfg.resume:
            raise ValueError("行为保持仅支持 GO2W-PIPER-WBC 断点续训，请同时指定 --resume。")
        from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.go2w_piper.agents.behavior_reference import (
            BehaviorReferenceWrapper,
        )
        teacher_path = os.path.abspath(os.path.expanduser(args_cli.behavior_teacher))
        # 参考策略必须与续训 checkpoint 的 actor 一致，防止意外约束到其他版本。
        teacher_state = torch.jit.load(teacher_path, map_location="cpu").state_dict()
        reference_checkpoint = os.path.abspath(os.path.expanduser(args_cli.behavior_reference_checkpoint or resume_path))
        reference_data = torch.load(reference_checkpoint, map_location="cpu", weights_only=False)
        actor_state = reference_data["actor_state_dict"]
        if not teacher_state or any(k not in actor_state or not torch.equal(v, actor_state[k])
                                    for k, v in teacher_state.items()):
            raise ValueError("行为保持参考策略与原始参考 checkpoint 的 actor 不一致。")
        resume_data = torch.load(resume_path, map_location="cpu", weights_only=False)
        mirror_start = int(resume_data.get("iter", 0)) - int(reference_data.get("iter", 0))
        if mirror_start < 0:
            raise ValueError("续训 checkpoint 的迭代数早于原始参考 checkpoint。")
        print(f"[INFO]: Behavior reference: {teacher_path}, weight={args_cli.behavior_weight}")
        env = BehaviorReferenceWrapper(env, clip_actions=agent_cfg.clip_actions, teacher_path=teacher_path,
                                       weight=args_cli.behavior_weight, mirror_weight=args_cli.mirror_weight,
                                       mirror_decay_iterations=args_cli.mirror_decay_iterations,
                                       steps_per_iteration=agent_cfg.num_steps_per_env,
                                       mirror_start_iteration=mirror_start, arm_enabled=args_cli.go2w_arm_limits,
                                       arm_ramp_iterations=args_cli.arm_ramp_iterations)
    elif args_cli.go2w_arm_limits:
        # 从头训练直接使用完整分关节范围，不依赖旧 checkpoint 或参考策略。
        from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.go2w_piper.agents.arm_action_limits import (
            Go2WActionLimitWrapper,
        )
        print('[INFO]: Training from scratch with full Go2-W Piper per-joint action limits.')
        env = Go2WActionLimitWrapper(env, clip_actions=agent_cfg.clip_actions, arm_ramp_iterations=0)
    else:
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # create runner from rsl-rl
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # load the checkpoint
    if agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        if (args_cli.go2w_arm_limits or args_cli.go2_arm_limits) and not args_cli.preserve_optimizer:
            # 奖励与动作可用范围变化时，加载 actor/critic 与迭代数，但重置 Adam 动量。
            runner.load(resume_path, load_cfg={'actor': True, 'critic': True, 'optimizer': False,
                                               'iteration': True, 'rnd': False})
            print('[INFO]: Reset optimizer state for changed arm action limits.')
        else:
            runner.load(resume_path)

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    if args_cli.go2_arm_limits:
        dump_yaml(os.path.join(log_dir, "params", "go2_arm_limits.yaml"), {
            "说明": "从头训练直接使用完整范围；续训从原有±10动作范围渐进扩展机械臂范围。",
            "原始checkpoint": os.path.abspath(resume_path) if agent_cfg.resume else None,
            "扩展迭代数": args_cli.arm_ramp_iterations if agent_cfg.resume else 0,
            "已完成扩展迭代数": args_cli.go2_arm_start_iteration,
            "PPO初始学习率": args_cli.arm_learning_rate,
            "保留优化器": args_cli.preserve_optimizer,
        })
    if args_cli.go2w_arm_limits and not args_cli.behavior_teacher:
        dump_yaml(os.path.join(log_dir, "params", "arm_action_limits.yaml"), {
            "说明": "从头训练直接使用完整的 Piper 分关节动作范围，不加载旧策略或优化器。",
            "扩展比例": 1.0,
            "PPO初始学习率": args_cli.arm_learning_rate,
        })
    if args_cli.behavior_teacher:
        dump_yaml(os.path.join(log_dir, "params", "behavior_reference.yaml"), {
            "checkpoint": os.path.abspath(resume_path),
            "reference_checkpoint": reference_checkpoint,
            "teacher_policy": teacher_path,
            "weight_per_second": args_cli.behavior_weight,
            "command_tolerance": 0.001,
            "scope": "站立和纯前后速度指令，仅常规末端目标；低位目标不保持旧动作。",
            "description": "参考旧策略均值，惩罚采样动作与参考输出的均方误差；不冻结模型。",
            "mirror_weight_initial": args_cli.mirror_weight,
            "mirror_decay_iterations": args_cli.mirror_decay_iterations,
            "mirror_final_fraction": 0.1,
            "mirror_start_iteration": mirror_start,
            "mirror_scope": "常规居中末端目标的纯负侧移，仅参考腿和轮动作，不镜像机械臂关节。",
            "arm_action_limits_enabled": args_cli.go2w_arm_limits,
            "arm_ramp_iterations": args_cli.arm_ramp_iterations,
            "arm_initial_learning_rate": args_cli.arm_learning_rate,
            "optimizer_state_preserved": not (args_cli.go2w_arm_limits and not args_cli.preserve_optimizer),
        })

    # run training
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)

    print(f"Training time: {round(time.time() - start_time, 2)} seconds")

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
