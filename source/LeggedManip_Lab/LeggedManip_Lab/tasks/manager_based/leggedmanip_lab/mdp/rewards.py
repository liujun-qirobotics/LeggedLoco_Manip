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

"""Reward functions for the legged manipulation environment."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import isaaclab.utils.math as math_utils

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import (
    combine_frame_transforms,
    quat_error_magnitude,
    quat_mul,
    quat_apply_inverse,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# ---------------------------------------------------------------------------
# Task rewards — end-effector pose tracking
# ---------------------------------------------------------------------------


def position_command_b_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward end-effector position tracking in the robot's body frame (link0 frame)
    using an exponential kernel.

    The position error is computed in the body frame so the policy is invariant to
    the robot's world-frame orientation.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    root_idx = asset.find_bodies("link0")[0][0]
    end_effector_curr_pos_b = (
        asset.data.body_pos_w[:, asset_cfg.body_ids[0]]
        - asset.data.body_pos_w[:, root_idx]
    )
    end_effector_curr_pos_b = quat_apply_inverse(
        asset.data.body_quat_w[:, root_idx], end_effector_curr_pos_b
    )
    ee_pos_err = torch.abs(end_effector_curr_pos_b[:, :3] - command[:, :3])
    return torch.exp(-torch.sum(torch.square(ee_pos_err) / (std**2), dim=1))


def position_command_error_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg,
    link0_name: str = "link0",
) -> torch.Tensor:
    """Reward end-effector position tracking in a mixed coordinate frame.

    XY error is computed in the link0 frame, Z error is computed in the world frame.
    This is used for WBC (Whole-Body Control) where z commands are absolute heights.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    ee_id = asset_cfg.body_ids[0]
    link0_id, _ = asset.find_bodies(link0_name)
    link0_id = link0_id[0]
    command = env.command_manager.get_command(command_name)

    ee_pos_w = asset.data.body_pos_w[:, ee_id]
    link0_pos_w = asset.data.body_pos_w[:, link0_id]
    link0_quat_w = asset.data.body_quat_w[:, link0_id]

    # XY error in link0 frame
    end_effector_curr_pos_link0 = quat_apply_inverse(
        link0_quat_w, ee_pos_w - link0_pos_w
    )
    pos_error_xy = end_effector_curr_pos_link0[:, :2] - command[:, :2]
    # Z error in world frame
    pos_error_z = (ee_pos_w[:, 2] - command[:, 2]).unsqueeze(1)
    pos_error = torch.cat([pos_error_xy, pos_error_z], dim=-1)

    error_sq = torch.sum(torch.square(pos_error), dim=1)
    return torch.exp(-error_sq / (std**2))


def orientation_command_error(
    env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Penalize end-effector orientation error using the shortest-path quaternion distance."""
    asset: RigidObject = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_quat_b = command[:, 3:7]
    des_quat_w = quat_mul(asset.data.root_quat_w, des_quat_b)
    curr_quat_w = asset.data.body_quat_w[:, asset_cfg.body_ids[0]]
    return quat_error_magnitude(curr_quat_w, des_quat_w)


# ---------------------------------------------------------------------------
# Task rewards — base velocity / height tracking
# ---------------------------------------------------------------------------


def track_lin_vel_xy_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward base linear velocity tracking (xy axes) using an exponential kernel."""
    asset: RigidObject = env.scene[asset_cfg.name]
    lin_vel_error = torch.sum(
        torch.square(
            env.command_manager.get_command(command_name)[:, :2]
            - asset.data.root_lin_vel_b[:, :2]
        ),
        dim=1,
    )
    return torch.exp(-lin_vel_error / std**2)


def track_ang_vel_z_exp(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward base yaw-rate tracking using an exponential kernel."""
    asset: RigidObject = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(
        env.command_manager.get_command(command_name)[:, 2]
        - asset.data.root_ang_vel_b[:, 2]
    )
    return torch.exp(-ang_vel_error / std**2)


def straight_yaw_rate_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    min_forward_speed: float,
    command_tolerance: float,
    scale_rad_s: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """惩罚纯前进或后退时机身偏航角速度，转向与横移任务不受该项约束。"""
    command = env.command_manager.get_command(command_name)
    straight = ((command[:, 0].abs() >= min_forward_speed)
                & (command[:, 1].abs() <= command_tolerance)
                & (command[:, 2].abs() <= command_tolerance))
    yaw_rate = env.scene[asset_cfg.name].data.root_ang_vel_b[:, 2]
    return straight * (yaw_rate / scale_rad_s).square()


def base_height_tracking(
    env: ManagerBasedRLEnv,
    target_height: float,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward maintaining the base at a target height above the ground."""
    asset: RigidObject = env.scene[asset_cfg.name]
    curr_height = asset.data.root_pos_w[:, 2]
    height_error = torch.abs(target_height - curr_height)
    return torch.exp(-height_error / std)


# ---------------------------------------------------------------------------
# Root penalties
# ---------------------------------------------------------------------------


def lin_vel_z_l2(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize z-axis base linear velocity (undesired vertical motion)."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_lin_vel_b[:, 2])


def ang_vel_xy_l2(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize xy-axis base angular velocity (undesired roll/pitch rotation)."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_b[:, :2]), dim=1)


def flat_orientation_l2(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize non-flat base orientation by penalizing the xy-components of projected gravity."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)


# ---------------------------------------------------------------------------
# Joint penalties
# ---------------------------------------------------------------------------


def joint_torques_l2(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize summed joint torques using L2 squared kernel."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(
        torch.square(asset.data.applied_torque[:, asset_cfg.joint_ids]), dim=1
    )


def joint_torques_max(
    env: ManagerBasedRLEnv,
    joint_names: list[str],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize the maximum absolute torque within a joint group.

    Useful for applying different penalty strengths per joint group (hip, thigh, calf, arm).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    joint_indices, _ = asset.find_joints(joint_names)
    torques = asset.data.applied_torque[:, joint_indices]
    max_abs_torque = torch.max(torch.abs(torques), dim=1).values
    return torch.square(max_abs_torque)


def joint_acc_l2(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize joint accelerations using L2 squared kernel for smooth motion."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_acc[:, asset_cfg.joint_ids]), dim=1)


def joint_power(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize mechanical power (|torque * velocity|) to encourage energy efficiency."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(
        torch.abs(
            asset.data.joint_vel[:, asset_cfg.joint_ids]
            * asset.data.applied_torque[:, asset_cfg.joint_ids]
        ),
        dim=1,
    )


def joint_deviation_l1(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize joints deviating from their default positions using L1 kernel.

    Active only when the robot is upright (projected_gravity_z < -0.7).
    """
    asset: Articulation = env.scene[asset_cfg.name]
    angle = (
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    )
    reward = torch.sum(torch.abs(angle), dim=1)
    reward *= (-env.scene["robot"].data.projected_gravity_b[:, 2]) > 0.7
    return reward


def joint_mirror(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, mirror_joints: list[list[str]]
) -> torch.Tensor:
    """Penalize asymmetry between mirrored joint pairs (e.g. front-right vs rear-left).

    Uses cached joint indices for efficiency.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    if (
        not hasattr(env, "joint_mirror_joints_cache")
        or env.joint_mirror_joints_cache is None
    ):
        env.joint_mirror_joints_cache = [
            [asset.find_joints(joint_name) for joint_name in joint_pair]
            for joint_pair in mirror_joints
        ]
    reward = torch.zeros(env.num_envs, device=env.device)
    for joint_pair in env.joint_mirror_joints_cache:
        diff = torch.sum(
            torch.square(
                asset.data.joint_pos[:, joint_pair[0][0]]
                - asset.data.joint_pos[:, joint_pair[1][0]]
            ),
            dim=-1,
        )
        reward += diff
    reward *= 1 / len(mirror_joints) if len(mirror_joints) > 0 else 0
    reward *= (
        torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    )
    return reward


def left_right_leg_symmetry(env: ManagerBasedRLEnv, command_name: str,
                            max_forward_speed: float = 0.1,
                            max_lateral_speed: float = 0.1,
                            max_yaw_rate: float = 0.1,
                            asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """左右腿偏差镜像约束；仅在直行或静止时启用，不包含轮角。"""
    asset: Articulation = env.scene[asset_cfg.name]
    names = [f"{leg}_{part}_joint" for leg in ("FR", "FL", "RR", "RL")
             for part in ("hip", "thigh", "calf")]
    indices, _ = asset.find_joints(names, preserve_order=True)
    q = (asset.data.joint_pos[:, indices] - asset.data.default_joint_pos[:, indices]).reshape(-1, 4, 3)
    sign = q.new_tensor([-1.0, 1.0, 1.0])
    error = ((q[:, 0] - sign * q[:, 1]).square().sum(dim=1)
             + (q[:, 2] - sign * q[:, 3]).square().sum(dim=1)) * 0.5
    cmd = env.command_manager.get_command(command_name)
    eligible = ((cmd[:, 0].abs() <= max_forward_speed)
                & (cmd[:, 1].abs() <= max_lateral_speed)
                & (cmd[:, 2].abs() <= max_yaw_rate))
    return error * eligible


def rear_wheel_x_alignment(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg,
                           command_name: str, tolerance_m: float, scale_m: float,
                           max_lateral_speed: float, max_yaw_rate: float) -> torch.Tensor:
    """静止或直行时惩罚两个后轮轴心在底盘 X 方向的过大间距。"""
    robot = env.scene[asset_cfg.name]
    right, left = asset_cfg.body_ids
    centers = robot.data.body_link_pos_w
    delta = quat_apply_inverse(robot.data.root_quat_w, centers[:, right] - centers[:, left])
    excess = (delta[:, 0].abs() - tolerance_m).clamp_min(0.0)
    velocity = env.command_manager.get_command(command_name)
    straight = (velocity[:, 1].abs() <= max_lateral_speed) & (velocity[:, 2].abs() <= max_yaw_rate)
    return straight * (excess / scale_m).square()


def excessive_hip_abduction(env: ManagerBasedRLEnv, deadband_rad: float = 0.35,
                            asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """限制髋关节相对默认角的过大外展，保留自然摆动余量。"""
    asset: Articulation = env.scene[asset_cfg.name]
    names = [f"{leg}_hip_joint" for leg in ("FR", "FL", "RR", "RL")]
    ids, _ = asset.find_joints(names, preserve_order=True)
    delta = asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]
    return torch.clamp(delta.abs() - deadband_rad, min=0.0).square().sum(dim=1)


def wheel_axle_tilt(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg,
                    command_name: str, pose_command_name: str,
                    tolerance_deg: float, scale_rad: float,
                    max_lateral_speed: float, max_yaw_rate: float,
                    position_x_range: tuple[float, float], max_position_y: float,
                    position_z_range: tuple[float, float]) -> torch.Tensor:
    """惩罚常规操作且直行或静止时轮轴偏离世界水平面的角度。"""
    robot = env.scene[asset_cfg.name]
    quats = robot.data.body_link_quat_w[:, asset_cfg.body_ids]
    # 轮关节轴在轮体局部为 +Y，轮子自转不改变该轴的方向。
    local_axis = torch.zeros((*quats.shape[:-1], 3), device=quats.device, dtype=quats.dtype)
    local_axis[..., 1] = 1.0
    axis_w = math_utils.quat_apply(quats.reshape(-1, 4), local_axis.reshape(-1, 3))
    axis_z = axis_w[:, 2].reshape(quats.shape[:-1]).abs().clamp(max=1.0)
    tilt = torch.asin(axis_z)
    tolerance = tolerance_deg * (torch.pi / 180.0)
    penalty = ((tilt - tolerance).clamp_min(0.0) / scale_rad).square().mean(dim=1)
    velocity = env.command_manager.get_command(command_name)
    pose = env.command_manager.get_command(pose_command_name)
    straight = (velocity[:, 1].abs() <= max_lateral_speed) & (velocity[:, 2].abs() <= max_yaw_rate)
    normal = ((pose[:, 0] >= position_x_range[0]) & (pose[:, 0] <= position_x_range[1])
              & (pose[:, 1].abs() <= max_position_y)
              & (pose[:, 2] >= position_z_range[0]) & (pose[:, 2] <= position_z_range[1]))
    return penalty * straight * normal


def joint_pos_limits(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize joints that exceed their soft position limits."""
    asset: Articulation = env.scene[asset_cfg.name]
    out_of_limits = -(
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids, 0]
    ).clip(max=0.0)
    out_of_limits += (
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids, 1]
    ).clip(min=0.0)
    return torch.sum(out_of_limits, dim=1)


# ---------------------------------------------------------------------------
# Action penalties
# ---------------------------------------------------------------------------


def action_rate_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize the rate of change of actions for smooth control."""
    return torch.sum(
        torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1
    )


# ---------------------------------------------------------------------------
# Feet / gait rewards
# ---------------------------------------------------------------------------


def feet_slide(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize lateral foot sliding when feet are in contact with the ground."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = (
        contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
        .norm(dim=-1)
        .max(dim=1)[0]
        > 1.0
    )
    asset: RigidObject = env.scene[asset_cfg.name]
    cur_footvel_translated = asset.data.body_lin_vel_w[
        :, asset_cfg.body_ids, :
    ] - asset.data.root_lin_vel_w[:, :].unsqueeze(1)
    footvel_in_body_frame = torch.zeros(
        env.num_envs, len(asset_cfg.body_ids), 3, device=env.device
    )
    for i in range(len(asset_cfg.body_ids)):
        footvel_in_body_frame[:, i, :] = math_utils.quat_apply_inverse(
            asset.data.root_quat_w, cur_footvel_translated[:, i, :]
        )
    foot_leteral_vel = torch.sqrt(
        torch.sum(torch.square(footvel_in_body_frame[:, :, :2]), dim=2)
    ).view(env.num_envs, -1)
    reward = torch.sum(foot_leteral_vel * contacts, dim=1)
    reward *= (
        torch.clamp(-env.scene["robot"].data.projected_gravity_b[:, 2], 0, 0.7) / 0.7
    )
    return reward


def feet_air_time(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float,
) -> torch.Tensor:
    """Reward feet spending time in the air above a threshold (encourages stepping).

    No reward when the velocity command is near zero.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    first_contact = contact_sensor.compute_first_contact(env.step_dt)[
        :, sensor_cfg.body_ids
    ]
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    reward *= (
        torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    )
    return reward


def feet_long_air_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    max_air_time: float = 0.5,
) -> torch.Tensor:
    """Penalize feet that stay airborne longer than max_air_time."""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    if contact_sensor.data.current_air_time is None:
        return torch.zeros(env.num_envs, device=env.device)
    current_air = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    excess = torch.clamp(current_air - max_air_time, min=0.0)
    return torch.sum(torch.square(excess), dim=1)


def air_time_variance_penalty(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Penalize variance in foot air/contact times for symmetric gait."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    if contact_sensor.cfg.track_air_time is False:
        raise RuntimeError("Activate ContactSensor's track_air_time!")
    last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
    last_contact_time = contact_sensor.data.last_contact_time[:, sensor_cfg.body_ids]
    return torch.var(torch.clip(last_air_time, max=0.5), dim=1) + torch.var(
        torch.clip(last_contact_time, max=0.5), dim=1
    )
