# SPDX-License-Identifier: Apache-2.0
"""Wheeled Go2-W + Piper WBC: leg/arm position actions and wheel velocity actions."""
from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg, SceneEntityCfg

from LeggedManip_Lab.assets.go2w_piper.go2w_piper_articulation_cfg import GO2W_PIPER_CFG
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab import mdp
from LeggedManip_Lab.tasks.manager_based.leggedmanip_lab.config.go2_piper.wbc_env_cfg import Go2PiperWBCEnvCfg

LEG_ARM_JOINTS = [
    f'{leg}_{part}_joint' for leg in ('FR', 'FL', 'RR', 'RL') for part in ('hip', 'thigh', 'calf')
] + [f'joint{i}' for i in range(1, 7)]
WHEEL_JOINTS = [f'{leg}_foot_joint' for leg in ('FR', 'FL', 'RR', 'RL')]


@configclass
class Go2WPiperActionsCfg:
    # The action vector contains 18 position targets followed by 4 wheel velocities.
    joint_pos = mdp.JointPositionActionCfg(
        asset_name='robot', joint_names=LEG_ARM_JOINTS, scale=0.25,
        use_default_offset=True, preserve_order=True,
    )
    wheel_vel = mdp.JointVelocityActionCfg(
        asset_name='robot', joint_names=WHEEL_JOINTS, scale=8.0,
        use_default_offset=True, preserve_order=True,
    )


@configclass
class Go2WPiperWBCEnvCfg(Go2PiperWBCEnvCfg):
    actions: Go2WPiperActionsCfg = Go2WPiperActionsCfg()

    def __post_init__(self):
        super().__post_init__()
        # 20% 全站立；其余环境中 50% 纯前后直行，约占总样本的 40%。
        old_velocity = self.commands.base_velocity
        velocity_options = {key: value for key, value in vars(old_velocity).items() if key != 'class_type'}
        velocity_options['rel_standing_envs'] = 0.20
        self.commands.base_velocity = mdp.command_cfg.Go2WStraightVelocityCommandCfg(
            **velocity_options, straight_probability=0.5
        )
        self.scene.robot = GO2W_PIPER_CFG.replace(prim_path='{ENV_REGEX_NS}/Robot')
        # Continuous wheel angles should not be observations or position-limit penalties.
        joints = SceneEntityCfg('robot', joint_names=LEG_ARM_JOINTS, preserve_order=True)
        self.observations.policy.joint_pos.params = {'asset_cfg': joints, 'joint_names': LEG_ARM_JOINTS}
        self.observations.critic.joint_pos.params = {'asset_cfg': joints, 'joint_names': LEG_ARM_JOINTS}
        # Project-specific observation function defaults to 18 joints; explicitly
        # include all four wheel velocities while continuing to omit wheel angles.
        velocity = {'joint_names': LEG_ARM_JOINTS + WHEEL_JOINTS}
        self.observations.policy.joint_vel.params = velocity.copy()
        self.observations.critic.joint_vel.params = velocity.copy()
        self.rewards.dof_pos_limits.params = {'asset_cfg': joints}
        # Foot-slip and gait-air-time terms are for walking feet, not rolling wheels.
        self.rewards.feet_slide = None
        self.rewards.feet_air_time = None
        self.rewards.feet_long_air = None
        self.rewards.air_time_variance = None
        # Existing mirror term compares joint positions including unbounded wheel angles.
        self.rewards.joint_mirror = None
        # 轮轴侧倾约束替代仅以髋角衡量的 0.35 rad 死区。
        self.rewards.excessive_hip_abduction = None
        self.rewards.track_base_height_exp.params['target_height'] = 0.35
        # 位置采样直接继承 Go2-Piper；pos_cmd_levels 在 reset 时启用 limit_ranges。
        # 一半任务训练随航向的世界水平姿态，其余保留原始相对姿态采样。
        self.commands.ee_pose.world_horizontal_probability = 0.5
        # 更重视水平底盘；轮足在直行时也应保持合理左右姿态。
        self.rewards.flat_orientation_l2.weight = -2.0
        self.rewards.left_right_stance.weight = -0.6
        self.rewards.left_right_stance.params['max_forward_speed'] = 1.0
        # 纯前后直行时额外抑制偏航角速度；不干预横移、转向和站立指令。
        self.rewards.straight_yaw_rate = RewardTermCfg(
            func=mdp.straight_yaw_rate_penalty, weight=-0.5,
            params={
                'command_name': 'base_velocity', 'min_forward_speed': 0.05,
                'command_tolerance': 0.001, 'scale_rad_s': 0.10,
            },
        )
        # 直行与站立时，允许两后轮有 3 cm 前后差；超出部分以 10 cm 为尺度惩罚。
        self.rewards.rear_wheel_x_alignment = RewardTermCfg(
            func=mdp.rear_wheel_x_alignment, weight=-0.35,
            params={
                'asset_cfg': SceneEntityCfg('robot', body_names=['RR_foot', 'RL_foot'], preserve_order=True),
                'command_name': 'base_velocity', 'tolerance_m': 0.03, 'scale_m': 0.10,
                'max_lateral_speed': 0.10, 'max_yaw_rate': 0.10,
            },
        )
        # 常规操作、直行/倒退/静止时，四个轮轴相对世界水平面超过 3° 后平滑惩罚。
        self.rewards.front_wheel_axle_tilt = RewardTermCfg(
            func=mdp.wheel_axle_tilt, weight=-2.0,
            params={
                'asset_cfg': SceneEntityCfg('robot', body_names=['FR_foot', 'FL_foot'], preserve_order=True),
                'command_name': 'base_velocity', 'pose_command_name': 'ee_pose',
                'tolerance_deg': 3.0, 'scale_rad': 0.1,
                'max_lateral_speed': 0.10, 'max_yaw_rate': 0.10,
                'position_x_range': (0.45, 0.70), 'max_position_y': 0.20,
                'position_z_range': (0.35, 0.65),
            },
        )
        self.rewards.wheel_axle_tilt = RewardTermCfg(
            func=mdp.wheel_axle_tilt, weight=-0.25,
            params={
                **self.rewards.front_wheel_axle_tilt.params,
                'asset_cfg': SceneEntityCfg('robot', body_names=['RR_foot', 'RL_foot'], preserve_order=True),
            },
        )


@configclass
class Go2WPiperWBCEnvCfg_PLAY(Go2WPiperWBCEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
