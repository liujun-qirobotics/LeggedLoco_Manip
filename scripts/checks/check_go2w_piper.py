#!/usr/bin/env python3
"""Small GPU smoke check for the Go2-W+Piper articulation and action routing."""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch
import LeggedManip_Lab.tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

cfg = parse_env_cfg('GO2W-PIPER-WBC-Play', device=args.device, num_envs=1)
cfg.events.reset_robot_joints = None
cfg.events.randomize_actuator_gains = None
cfg.events.reset_base.params['pose_range'] = {key: (0.0, 0.0) for key in ('x', 'y', 'yaw')}
cfg.scene.robot.init_state.joint_vel = {'.*': 0.0}
env = gym.make('GO2W-PIPER-WBC-Play', cfg=cfg).unwrapped
try:
    env.reset()
    pose_ranges = env.command_manager.get_term('ee_pose').cfg.ranges
    assert (pose_ranges.pos_x, pose_ranges.pos_y, pose_ranges.pos_z) == (
        (0.45, 0.70), (-0.35, 0.35), (0.10, 0.80)
    ), f'重置后末端采样范围异常: {pose_ranges}'
    assert 'rear_wheel_x_alignment' in env.reward_manager.active_terms
    assert 'front_wheel_x_alignment' in env.reward_manager.active_terms
    assert 'wheel_x_stance' in env.reward_manager.active_terms
    assert 'normal_stance_height' in env.reward_manager.active_terms
    assert 'wheel_axle_tilt' in env.reward_manager.active_terms
    assert 'front_wheel_axle_tilt' in env.reward_manager.active_terms
    assert 'straight_yaw_rate' in env.reward_manager.active_terms
    assert 'straight_yaw_precision' in env.reward_manager.active_terms
    assert 'straight_wheel_target_difference' in env.reward_manager.active_terms
    assert 'pure_lateral_velocity' in env.reward_manager.active_terms
    assert 'pure_yaw_velocity' in env.reward_manager.active_terms
    assert 'lateral_alternating_step' in env.reward_manager.active_terms
    robot = env.scene['robot']
    leg_names = [f'{leg}_{part}_joint' for leg in ('FR', 'FL', 'RR', 'RL')
                 for part in ('hip', 'thigh', 'calf')]
    leg_indices, _ = robot.find_joints(leg_names, preserve_order=True)
    expected = torch.tensor([0.0, 0.8, -1.5] * 4, device=robot.device)
    assert torch.allclose(robot.data.default_joint_pos[0, leg_indices], expected, atol=1e-5)
    names = ['FR_foot_joint', 'FL_foot_joint', 'RR_foot_joint', 'RL_foot_joint']
    indices, found = robot.find_joints(names, preserve_order=True)
    assert list(found) == names, (names, found)
    for body_name in ('base', 'link0', 'end_effector', 'FR_foot', 'FL_foot', 'RR_foot', 'RL_foot'):
        assert len(robot.find_bodies(body_name)[0]) == 1, f'Missing robot body: {body_name}'
    assert env.action_manager.total_action_dim == 22
    terms = env.observation_manager.active_terms['policy']
    dims = env.observation_manager.group_obs_term_dim['policy']
    assert dims[terms.index('joint_vel')] == (66,), dims
    assert dims[terms.index('joint_pos')] == (54,), dims
    action = torch.zeros((1, 22), device=env.device)
    # Settle the legs, then request wheel rotation for 1 second.
    for _ in range(150):
        env.step(action)
    pos_before = robot.data.root_pos_w[0].clone()
    action[:, 18:] = 0.35
    for _ in range(50):
        env.step(action)
    wheel_vel = robot.data.joint_vel[0, indices].clone()
    displacement = robot.data.root_pos_w[0] - pos_before
    print('WHEEL_NAMES', found)
    print('ACTION_DIM', env.action_manager.total_action_dim)
    print('WHEEL_VELOCITY_RAD_S', wheel_vel.tolist())
    print('BASE_DISPLACEMENT_M', displacement.tolist())
    assert torch.isfinite(wheel_vel).all() and torch.isfinite(displacement).all()
    assert torch.all(wheel_vel.abs() > 0.05), 'Wheel motors did not respond'
    assert displacement[0].item() > 0.03, 'Positive wheel commands did not move the base forward'
    assert robot.data.root_pos_w[0, 2].item() > 0.20, 'Robot base is too low after wheel motion'
finally:
    env.close()
    app.close()
