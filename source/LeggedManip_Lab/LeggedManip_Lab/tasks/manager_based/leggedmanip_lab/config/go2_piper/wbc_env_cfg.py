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

from isaaclab.utils import configclass
from ...leggedmanip_lab_env_cfg import LeggedManipLabEnvCfg
from LeggedManip_Lab.assets.go2_piper.go2_piper_articulation_cfg import GO2_PIPER_CFG
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.leggedmanip_lab_env_cfg import *
from .go2_velocity_command import Go2AxisVelocityCommand
from .go2_rewards import (standing_foot_support, pure_linear_zero_yaw, normal_base_tilt,
                          standing_pair_alignment, diagonal_contact_mismatch, swing_height_balance,
                          foot_ground_slip, standing_hip_deviation, prolonged_foot_stance,
                          prolonged_common_phase)
from .go2_pose_command import Go2PoseWBCCommand


@configclass
class Go2PoseCommandCfg(mdp.command_cfg.UniformPoseWBCCommandCfg):
    class_type: type = Go2PoseWBCCommand
    # 单独增加常规回收位姿的世界水平目标，其余样本保持广域覆盖。
    normal_target_probability: float = 0.25


@configclass
class Go2AxisVelocityCommandCfg(mdp.command_cfg.UniformVelocityCommandCfg):
    class_type: type = Go2AxisVelocityCommand
    # 非站立样本中纯 X、纯 Y 的采样比例；其余保持原有混合采样。
    pure_x_probability: float = 0.30
    pure_y_probability: float = 0.30


@configclass
class WBCCommandsCfg:
    """Command specifications for the MDP."""

    ee_pose = Go2PoseCommandCfg(
        asset_name="robot",
        body_name="end_effector",
        resampling_time_range=(8.0, 10.0),
        debug_vis=True,
        # 常规操作区域中部分样本保持末端世界水平，其余仍为原有姿态采样。
        world_horizontal_probability=0.35,
        ranges=mdp.command_cfg.UniformPoseWBCCommandCfg.Ranges(
            pos_x=(0.4, 0.45),
            pos_y=(-0.05, 0.05),
            pos_z=(0.5, 0.5),  # World frame
            roll=(-0.0, 0.0),
            pitch=(-0.0, -0.0),  # depends on end-effector axis
            yaw=(-0.0, -0.0),
        ),
        limit_ranges=mdp.command_cfg.UniformPoseWBCCommandCfg.Ranges(
            pos_x=(0.4, 0.7),
            pos_y=(-0.35, 0.35),
            pos_z=(0.1, 0.8),  # World frame
            roll=(-3.14 / 3, 3.14 / 3),
            pitch=(-3.14 / 4, 3.14 / 4),  # depends on end-effector axis
            yaw=(-3.14 / 6, 3.14 / 6),
        ),
    )

    base_velocity = Go2AxisVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.1,
        debug_vis=True,
        heading_command=False,
        ranges=mdp.command_cfg.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.2, 0.2),
            lin_vel_y=(-0.2, 0.2),
            ang_vel_z=(-0.2, 0.2),
            heading=(-0.0, 0.0),
        ),
        limit_ranges=mdp.command_cfg.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0),
            lin_vel_y=(-0.6, 0.6),
            ang_vel_z=(-1.0, 1.0),
            heading=(-0.0, 0.0),
        ),
    )

@configclass
class Go2PiperWBCEnvCfg(LeggedManipLabEnvCfg):

    commands: WBCCommandsCfg = WBCCommandsCfg()
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # scene
        self.scene.robot: ArticulationCfg = GO2_PIPER_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot"
        )

        # observations

        # curriculum

        # events
        self.events.push_robot = None

        # commands
        # self.commands.ee_pose.curriculum_enabled = True
        
        # actions
        self.actions.joint_pos.scale = 0.25
        self.actions.joint_pos.clip = {".*": (-10.0, 10.0)}
        
        # rewards
        self.rewards.track_base_height_exp.params["target_height"] = 0.28
        self.rewards.end_effector_position_tracking_exp.func = mdp.position_command_error_exp
        self.rewards.end_effector_position_tracking_exp.weight = 4.5
        self.rewards.end_effector_orientation_tracking.weight = -4.0
        self.rewards.track_lin_vel_xy_exp.weight = 3.5
        self.rewards.track_ang_vel_z_exp.weight = 2.5

        self.rewards.track_base_height_exp.weight = 0.25
        self.rewards.flat_orientation_l2.weight = -0.5
        # 静止时对左右腿使用正确的镜像符号，行走时不限制摆腿。
        self.rewards.left_right_stance = RewTerm(
            func=mdp.left_right_leg_symmetry, weight=-0.4,
            params={"command_name": "base_velocity"},
        )
        self.rewards.excessive_hip_abduction = RewTerm(
            func=mdp.excessive_hip_abduction, weight=-2.0,
            params={"deadband_rad": 0.35},
        )
        self.rewards.feet_long_air.weight = -1.0
        self.rewards.air_time_variance.weight = -1.5
        # 原 0.5 s 阈值高于本机实测单次摆动时长，避免把正常抬步持续当作负收益。
        self.rewards.feet_air_time.weight = 0.35
        self.rewards.feet_air_time.params["threshold"] = 0.20
        # 使用足端相对世界的水平速度近似接地点滑动，不能减去机身速度。
        feet = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
        self.rewards.feet_slide.func = foot_ground_slip
        self.rewards.feet_slide.params = {
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=feet, preserve_order=True),
            "asset_cfg": SceneEntityCfg("robot", body_names=feet, preserve_order=True),
        }
        # 近静止操作时鼓励四足有效支撑，不约束行走摆腿。
        self.rewards.standing_foot_support = RewTerm(
            func=standing_foot_support, weight=-0.8,
            params={"command_name": "base_velocity", "min_force": 5.0,
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
        )
        # 纯前后或纯侧移时强化零偏航角速度精度，不限制转向指令。
        self.rewards.pure_linear_zero_yaw = RewTerm(
            func=pure_linear_zero_yaw, weight=-0.5,
            params={"command_name": "base_velocity", "scale_rad_s": 0.08},
        )
        self.rewards.normal_base_tilt = RewTerm(
            func=normal_base_tilt, weight=-0.5,
            params={"command_name": "base_velocity", "pose_name": "ee_pose"},
        )
        self.rewards.standing_pair_alignment = RewTerm(
            func=standing_pair_alignment, weight=-0.5,
            params={"command_name": "base_velocity", "pose_name": "ee_pose",
                    "asset_cfg": SceneEntityCfg("robot", body_names=feet, preserve_order=True)},
        )
        self.rewards.standing_hip_deviation = RewTerm(
            func=standing_hip_deviation, weight=-0.3,
            params={"command_name": "base_velocity", "pose_name": "ee_pose",
                    "asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_joint")},
        )
        self.rewards.diagonal_contact_mismatch = RewTerm(
            func=diagonal_contact_mismatch, weight=-0.15,
            params={"command_name": "base_velocity", "pose_name": "ee_pose",
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=feet, preserve_order=True)},
        )
        self.rewards.swing_height_balance = RewTerm(
            func=swing_height_balance, weight=-0.25,
            params={"command_name": "base_velocity", "pose_name": "ee_pose",
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=feet, preserve_order=True),
                    "asset_cfg": SceneEntityCfg("robot", body_names=feet, preserve_order=True)},
        )
        # 各足独立限制连续支撑时间，避免全接地或单足拖行成为对角项的零惩罚解。
        self.rewards.prolonged_foot_stance = RewTerm(
            func=prolonged_foot_stance, weight=-0.4,
            params={"command_name": "base_velocity", "pose_name": "ee_pose",
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=feet, preserve_order=True)},
        )
        # 防止四足长时间同时支撑或同时腾空绕过对角同步项；允许短暂过渡。
        self.rewards.prolonged_common_phase = RewTerm(
            func=prolonged_common_phase, weight=-0.15,
            params={"command_name": "base_velocity", "pose_name": "ee_pose",
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=feet, preserve_order=True)},
        )
        # terminals

        self.disable_zero_weight_rewards()


class Go2PiperWBCEnvCfg_PLAY(Go2PiperWBCEnvCfg):
    def __post_init__(self) -> None:
        # post init of parent
        super().__post_init__()
        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.0
        # disable randomization for play
        self.observations.policy.enable_corruption = False
        # remove random pushing event

        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges

        self.commands.ee_pose.ranges = self.commands.ee_pose.limit_ranges
        self.commands.ee_pose.limit_ranges.pos_y = (0.0,0.0)
        # self.commands.ee_pose.limit_ranges.roll = (0.0,0.0)
        # self.commands.ee_pose.limit_ranges.pitch = (0.0,0.0)
        # self.commands.ee_pose.limit_ranges.yaw = (0.0,0.0)
