#!/usr/bin/env python3
"""记录 Go2-W 在 Isaac Lab 中直行时的轮轴侧倾。"""
import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--policy', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--speed', type=float, choices=(0.0, 0.3, 0.6), required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
simulation_app = AppLauncher(args).app

import csv
import gymnasium as gym
import torch
import LeggedManip_Lab.tasks  # noqa: F401
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from isaaclab_tasks.utils import parse_env_cfg

policy = torch.jit.load(str(args.policy.resolve()), map_location=args.device).eval()
args.output.parent.mkdir(parents=True, exist_ok=True)
columns = ['speed_command', 'time_s', 'vx', 'vy', 'yaw_rate',
           'FR_deg', 'FL_deg', 'RR_deg', 'RL_deg', 'yaw_deg',
           'FR_x', 'FL_x', 'RR_x', 'RL_x',
           'FR_hip', 'FL_hip', 'RR_hip', 'RL_hip',
           'FR_thigh', 'FL_thigh', 'RR_thigh', 'RL_thigh',
           'FR_calf', 'FL_calf', 'RR_calf', 'RL_calf']
with args.output.open('w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(columns)
    for speed in (args.speed,):
        cfg = parse_env_cfg('GO2W-PIPER-WBC-Play', device=args.device, num_envs=1)
        cfg.seed = 42
        for name in ('physics_material', 'add_mass', 'base_com', 'randomize_actuator_gains',
                     'randomize_rigid_body_inertia', 'reset_robot_joints', 'push_robot'):
            setattr(cfg.events, name, None)
        cfg.events.reset_base.params['pose_range'] = {key: (0.0, 0.0) for key in ('x', 'y', 'yaw')}
        cfg.terminations.time_out = None
        cfg.commands.base_velocity.rel_standing_envs = 0.0
        cfg.commands.base_velocity.resampling_time_range = (1000.0, 1000.0)
        for ranges in (cfg.commands.base_velocity.ranges, cfg.commands.base_velocity.limit_ranges):
            ranges.lin_vel_x = (speed, speed)
            ranges.lin_vel_y = (0.0, 0.0)
            ranges.ang_vel_z = (0.0, 0.0)
        cfg.commands.ee_pose.resampling_time_range = (1000.0, 1000.0)
        cfg.commands.ee_pose.world_horizontal_probability = 1.0
        for ranges in (cfg.commands.ee_pose.ranges, cfg.commands.ee_pose.limit_ranges):
            ranges.pos_x = (0.55, 0.55)
            ranges.pos_y = (0.0, 0.0)
            ranges.pos_z = (0.55, 0.55)
        for actuator in cfg.scene.robot.actuators.values():
            if hasattr(actuator, 'max_delay'):
                actuator.min_delay = actuator.max_delay = 0
        env = gym.make('GO2W-PIPER-WBC-Play', cfg=cfg).unwrapped
        try:
            obs, _ = env.reset()
            robot = env.scene['robot']
            ids, _ = robot.find_bodies(['FR_foot', 'FL_foot', 'RR_foot', 'RL_foot'], preserve_order=True)
            joints, _ = robot.find_joints(
                [f'{leg}_{part}_joint' for part in ('hip', 'thigh', 'calf')
                 for leg in ('FR', 'FL', 'RR', 'RL')], preserve_order=True)
            for step in range(750):
                with torch.inference_mode():
                    action = policy(obs['policy'])
                    obs, _, terminated, truncated, _ = env.step(action)
                if bool((terminated | truncated).any()):
                    raise RuntimeError(f'机器人提前终止，速度 {speed}，步数 {step}')
                quat = robot.data.body_link_quat_w[0, ids]
                axes = torch.zeros((4, 3), device=quat.device)
                axes[:, 1] = 1.0
                tilt = torch.rad2deg(torch.asin(quat_apply(quat, axes)[:, 2].clamp(-1, 1)))
                vel = robot.data.root_lin_vel_b[0]
                yaw_rate = robot.data.root_ang_vel_b[0, 2]
                base_q = robot.data.root_quat_w[0].expand(4, -1)
                relative = robot.data.body_link_pos_w[0, ids] - robot.data.root_pos_w[0]
                foot_x = quat_apply_inverse(base_q, relative)[:, 0]
                yaw = torch.rad2deg(robot.data.heading_w[0])
                writer.writerow([speed, (step + 1) * env.step_dt, float(vel[0]), float(vel[1]),
                                 float(yaw_rate), *tilt.cpu().tolist(), float(yaw), *foot_x.cpu().tolist(),
                                 *robot.data.joint_pos[0, joints].cpu().tolist()])
            print(f'Isaac 速度 {speed} 完成', flush=True)
        finally:
            env.close()
simulation_app.close()
