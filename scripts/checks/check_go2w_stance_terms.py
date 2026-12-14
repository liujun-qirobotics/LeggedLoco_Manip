#!/usr/bin/env python3
"""检查 Go2-W 站高、支撑位置、门控和持续过低终止的关键边界。"""
import argparse
import traceback
from types import SimpleNamespace

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp import (
    normal_stance_height_penalty, wheel_x_stance_penalty, wheel_pair_x_alignment,
    sustained_low_stance, straight_yaw_rate_penalty, straight_yaw_precision_penalty,
    straight_wheel_target_difference,
    pure_axis_velocity_tracking, lateral_alternating_step,
)
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.mdp.go2w_velocity_command import sample_balanced_straight_speed


class Scene(dict):
    pass


try:
    device = args.device
    count = 4
    scene = Scene()
    scene.env_origins = torch.zeros((count, 3), device=device)
    root = torch.zeros((count, 3), device=device)
    root[:, 2] = torch.tensor([0.35, 0.21, 0.21, 0.21], device=device)
    pos = torch.zeros((count, 8, 3), device=device)
    # 第 1/2 组分别前伸和后伸相同距离；默认参考值接近零。
    pos[1, 4:, 0] = 0.20
    pos[2, 4:, 0] = -0.20
    quat = torch.zeros((count, 4), device=device)
    quat[:, 0] = 1.0
    scene['robot'] = SimpleNamespace(data=SimpleNamespace(
        root_pos_w=root, body_link_pos_w=pos, root_quat_w=quat,
    ))
    velocity = torch.zeros((count, 3), device=device)
    velocity[3, 1] = 0.3  # 横移应关闭常规站姿保护。
    pose = torch.zeros((count, 7), device=device)
    pose[:, :3] = torch.tensor([0.55, 0.0, 0.55], device=device)
    commands = {'base_velocity': velocity, 'ee_pose': pose}
    env = SimpleNamespace(scene=scene, command_manager=SimpleNamespace(get_command=commands.__getitem__),
                          step_dt=0.02, episode_length_buf=torch.full((count,), 100, device=device))
    gate = dict(command_name='base_velocity', pose_command_name='ee_pose', max_lateral_speed=0.1,
                max_yaw_rate=0.1, position_x_range=(0.45, 0.70), max_position_y=0.30,
                position_z_range=(0.35, 0.75))
    height = normal_stance_height_penalty(env, target_height=0.35, tolerance_m=0.015, scale_m=0.1, **gate)
    assert height[0] == 0 and height[1] > 0.5 and height[3] == 0, height
    asset = SimpleNamespace(name='robot', body_ids=list(range(8)))
    wheel = wheel_x_stance_penalty(env, asset, reference_x_m=0.0, tolerance_m=0.06, scale_m=0.1, **gate)
    assert wheel[0] == 0 and wheel[1] > 0 and torch.allclose(wheel[1], wheel[2]) and wheel[3] == 0, wheel
    pos[:, 4:, 0] = 0
    pos[1, 4, 0] = 0.02
    pos[2, 4, 0] = -0.02
    pos[3, 4, 0] = 0.02
    pair = wheel_pair_x_alignment(env, SimpleNamespace(name='robot', body_ids=[4, 5]),
                                  tolerance_m=0.008, scale_m=0.02, max_penalty=2.0, **gate)
    assert pair[0] == 0 and pair[1] > 0 and torch.allclose(pair[1], pair[2]) and pair[3] == 0, pair
    pos[1, 4, 0] = 0.005
    assert wheel_pair_x_alignment(env, SimpleNamespace(name='robot', body_ids=[4, 5]),
                                  tolerance_m=0.008, scale_m=0.02, max_penalty=2.0, **gate)[1] == 0
    velocity[3, 1], velocity[3, 2] = 0.0, 0.3
    assert wheel_pair_x_alignment(env, SimpleNamespace(name='robot', body_ids=[4, 5]),
                                  tolerance_m=0.008, scale_m=0.02, max_penalty=2.0, **gate)[3] == 0
    velocity[3, 2], pose[3, 2] = 0.0, 0.2
    assert wheel_pair_x_alignment(env, SimpleNamespace(name='robot', body_ids=[4, 5]),
                                  tolerance_m=0.008, scale_m=0.02, max_penalty=2.0, **gate)[3] == 0
    velocity[3, 1], pose[3, 2] = 0.3, 0.55

    term = sustained_low_stance.__new__(sustained_low_stance)
    term.low_steps = torch.zeros(count, dtype=torch.long, device=device)
    for _ in range(19):
        assert not term(env, min_height=0.22, hold_s=0.4, grace_s=1.5, **gate).any()
    done = term(env, min_height=0.22, hold_s=0.4, grace_s=1.5, **gate)
    assert done.tolist() == [False, True, True, False], done
    term.reset(torch.tensor([1], device=device))
    assert term.low_steps.tolist() == [0, 0, 20, 0]
    term.reset()
    env.episode_length_buf[:] = 0
    for _ in range(21):
        assert not term(env, min_height=0.22, hold_s=0.4, grace_s=1.5, **gate).any()
    env.episode_length_buf[:] = 100
    pose[1, 2] = 0.2  # 低位抓取时不应施加常规站姿限制。
    for _ in range(20):
        done = term(env, min_height=0.22, hold_s=0.4, grace_s=1.5, **gate)
    assert done.tolist() == [False, False, True, False], done

    scene['robot'].data.root_ang_vel_b = torch.zeros((count, 3), device=device)
    scene['robot'].data.root_ang_vel_b[:, 2] = torch.tensor([0.0, 0.1, 0.3, 1.0], device=device)
    velocity[:] = 0
    velocity[:, 0] = 0.3
    yaw = straight_yaw_rate_penalty(env, 'base_velocity', 0.05, 0.001, 0.15, 3.0)
    assert 0 == yaw[0] < yaw[1] < yaw[2] < yaw[3] < 3, yaw
    targets = torch.tensor([[1.2, 0.0, 0.1, 0.0], [-1.2, 0.0, -0.1, 0.0],
                            [1.2, 0.0, 0.1, 0.0], [1.2, 0.0, 0.1, 0.0]], device=device)
    env.action_manager = SimpleNamespace(get_term=lambda name: SimpleNamespace(processed_actions=targets))
    velocity[:, 0] = torch.tensor([0.3, -0.3, 0.3, 0.01], device=device)
    velocity[2, 1] = 0.3
    wheel_diff = straight_wheel_target_difference(env, 'base_velocity', 'wheel_vel', 0.05, 0.001, 0.2, 0.5, 2.0)
    assert wheel_diff[0] > 0 and torch.allclose(wheel_diff[0], wheel_diff[1]) and wheel_diff[2] == 0 and wheel_diff[3] == 0, wheel_diff
    targets[0, 0] = 0.1
    assert straight_wheel_target_difference(env, 'base_velocity', 'wheel_vel', 0.05, 0.001, 0.2, 0.5, 2.0)[0] == 0
    velocity[0, 2], targets[0, 0] = 0.3, 1.2
    assert straight_wheel_target_difference(env, 'base_velocity', 'wheel_vel', 0.05, 0.001, 0.2, 0.5, 2.0)[0] == 0
    velocity[:] = 0
    velocity[:, 0] = torch.tensor([0.2, -0.8, 0.4, 0.01], device=device)
    scene['robot'].data.root_ang_vel_b[:, 2] = torch.tensor([0.015, -0.015, 0.0, 0.1], device=device)
    precise = straight_yaw_precision_penalty(env, 'base_velocity', 0.05, 0.001, 0.05)
    assert precise[0] > 0 and torch.allclose(precise[0], precise[1]) and precise[2] == 0 and precise[3] == 0, precise
    velocity[0, 1] = 0.2
    velocity[1, 2] = 0.2
    assert not straight_yaw_precision_penalty(env, 'base_velocity', 0.05, 0.001, 0.05).any()

    bins = ((0.05, 0.3), (0.3, 0.6), (0.6, 1.0))
    torch.manual_seed(42)
    samples = sample_balanced_straight_speed(12000, -1.0, 1.0, bins, device)
    for low, high in bins:
        for sign in (-1, 1):
            fraction = (((samples * sign) >= low) & ((samples * sign) < high)).float().mean()
            assert 0.14 < fraction < 0.20, fraction
    narrowed = sample_balanced_straight_speed(1000, -0.2, 0.2, bins, device)
    assert (narrowed.abs() >= 0.05).all() and (narrowed.abs() <= 0.2).all()
    assert sample_balanced_straight_speed(1, 0.3, 0.3, bins, device) is None
    velocity[:] = 0
    velocity[:, 1] = torch.tensor([0.3, -0.3, 0.3, 0.0], device=device)
    velocity[2, 0] = 0.3
    velocity[3, 2] = 0.5
    scene['robot'].data.root_lin_vel_b = torch.zeros((count, 3), device=device)
    scene['robot'].data.root_lin_vel_b[0, 1] = 0.3
    scene['robot'].data.root_ang_vel_b[:, 2] = torch.tensor([0.0, 0.0, 0.0, 0.5], device=device)
    lateral = pure_axis_velocity_tracking(env, 'base_velocity', 'lateral', 0.05, 0.05, 0.2)
    turn = pure_axis_velocity_tracking(env, 'base_velocity', 'yaw', 0.05, 0.05, 0.2)
    assert torch.allclose(lateral[0], lateral.new_tensor(1.0)) and 0 < lateral[1] < 0.11 and lateral[2] == 0
    assert turn[0] == 0 and turn[3] == 1

    # 只有真实侧移进展且至少两轮支撑，左右交替落地才得到奖励。
    velocity[:] = 0
    velocity[:, 1] = 0.3
    velocity[2, 0] = 0.3
    scene['robot'].data.root_lin_vel_b[:, 1] = torch.tensor([0.3, 0.0, 0.3, 0.3], device=device)
    first = torch.zeros((count, 4), dtype=torch.bool, device=device)
    first[:, 0] = True
    air = torch.full((count, 4), 0.15, device=device)
    contact_time = torch.ones((count, 4), device=device)
    contact_time[3, 1:] = 0
    scene.sensors = {'contact_forces': SimpleNamespace(
        data=SimpleNamespace(last_air_time=air, current_contact_time=contact_time),
        compute_first_contact=lambda dt: first,
    )}
    step = lateral_alternating_step.__new__(lateral_alternating_step)
    step.last_side = torch.zeros(count, dtype=torch.int8, device=device)
    step_params = dict(command_name='base_velocity', sensor_cfg=SimpleNamespace(name='contact_forces', body_ids=list(range(4))),
                       min_command=0.1, other_tolerance=0.05, min_air_s=0.06, max_air_s=0.4,
                       min_progress_m_s=0.04, min_support=2)
    assert not step(env, **step_params).any()
    first[:] = False
    first[:, 1] = True
    stepping = step(env, **step_params)
    assert stepping[0] > 0 and stepping[1] == 0 and stepping[2] == 0 and stepping[3] == 0, stepping
    assert not step(env, **step_params).any()  # 连续同侧落地不得重复获得交替奖励。
    step.reset()
    first[:] = False
    first[:, 0] = first[:, 3] = True  # FR/RL 与 FL/RR 的对角轮组交替。
    assert not step(env, **step_params).any()
    first[:] = False
    first[:, 1] = first[:, 2] = True
    diagonal = step(env, **step_params)
    assert diagonal[0] > 0 and diagonal[1] == 0 and diagonal[2] == 0 and diagonal[3] == 0, diagonal
    first[:] = True  # 四轮同时落地不能刷取奖励。
    assert not step(env, **step_params).any()
    step.reset()
    velocity[1, 1] = -0.3
    scene['robot'].data.root_lin_vel_b[1, 1] = -0.3
    first[:] = False
    first[:, 0] = True
    assert not step(env, **step_params).any()
    first[:] = False
    first[:, 1] = True
    assert step(env, **step_params)[1] > 0  # 负方向横移也能获得奖励。
    print('PASS: 站姿、轮速差、纯 Y/偏航奖励、侧移交替门控及速度采样', flush=True)
except Exception:
    traceback.print_exc()
    raise
finally:
    app.close()
