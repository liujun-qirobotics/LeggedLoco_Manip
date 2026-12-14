# SPDX-License-Identifier: Apache-2.0
"""Wheeled Go2-W + Piper WBC: leg/arm position actions and wheel velocity actions."""
from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg, SceneEntityCfg, TerminationTermCfg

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
        # 占总样本：20% 站立、25% 纯 X、25% 纯 Y、15% 纯偏航、15% 混合。
        old_velocity = self.commands.base_velocity
        velocity_options = {key: value for key, value in vars(old_velocity).items() if key != 'class_type'}
        velocity_options['rel_standing_envs'] = 0.20
        self.commands.base_velocity = mdp.command_cfg.Go2WStraightVelocityCommandCfg(
            **velocity_options, straight_probability=0.3125, lateral_probability=0.3125, yaw_probability=0.1875,
            # 纯偏航均衡采样低、中、高速，低速区间覆盖 ±0.20 rad/s。
            yaw_speed_bins=((0.05, 0.30), (0.30, 0.55), (0.55, 1.0)),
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
        # 与部署侧 X 指令下限一致，保留既有上限和其他目标分布。
        self.commands.ee_pose.limit_ranges.pos_x = (0.40, 0.70)
        # 更重视水平底盘；轮足在直行时也应保持合理左右姿态。
        self.rewards.flat_orientation_l2.weight = -2.0
        self.rewards.left_right_stance.weight = -0.6
        self.rewards.left_right_stance.params['max_forward_speed'] = 1.0
        # 纯前后直行时额外抑制偏航角速度；不干预横移、转向和站立指令。
        self.rewards.straight_yaw_rate = RewardTermCfg(
            func=mdp.straight_yaw_rate_penalty, weight=-1.0,
            params={
                'command_name': 'base_velocity', 'min_forward_speed': 0.05,
                'command_tolerance': 0.001, 'scale_rad_s': 0.15, 'max_penalty': 3.0,
            },
        )
        # 针对直行时小偏航残差的有界精度项；大误差仍由原有宽尺度项处理。
        self.rewards.straight_yaw_precision = RewardTermCfg(
            func=mdp.straight_yaw_precision_penalty, weight=-0.25,
            params={'command_name': 'base_velocity', 'min_forward_speed': 0.05,
                    'command_tolerance': 0.001, 'scale_rad_s': 0.05},
        )
        # 纯前后直行时，同轴左右轮目标速度差超过 0.2 rad/s 后施加有界软惩罚。
        self.rewards.straight_wheel_target_difference = RewardTermCfg(
            func=mdp.straight_wheel_target_difference, weight=-0.75,
            params={
                'command_name': 'base_velocity', 'action_name': 'wheel_vel',
                'min_forward_speed': 0.05, 'command_tolerance': 0.001,
                'tolerance_rad_s': 0.2, 'scale_rad_s': 0.5, 'max_penalty': 2.0,
            },
        )
        # 补强纯 Y 和纯偏航的低速跟踪；转向和横移仍各自由自己的任务奖励驱动。
        self.rewards.pure_lateral_velocity = RewardTermCfg(
            func=mdp.pure_axis_velocity_tracking, weight=2.0,
            params={'command_name': 'base_velocity', 'axis': 'lateral',
                    'min_command': 0.05, 'other_tolerance': 0.05, 'std': 0.20},
        )
        # 仅纯侧移时提供连续的正确方向进展；速度误差项仍约束超速。
        self.rewards.pure_lateral_progress = RewardTermCfg(
            func=mdp.pure_lateral_progress, weight=0.8,
            params={'command_name': 'base_velocity', 'min_command': 0.05,
                    'other_tolerance': 0.05, 'speed_scale': 0.20},
        )
        self.rewards.pure_yaw_velocity = RewardTermCfg(
            func=mdp.pure_axis_velocity_tracking, weight=1.5,
            params={'command_name': 'base_velocity', 'axis': 'yaw',
                    'min_command': 0.05, 'other_tolerance': 0.05, 'std': 0.20},
        )
        # 纯转向连续误差项补足低速死区；限制附带平移而不限制左右轮速差。
        self.rewards.pure_yaw_error = RewardTermCfg(
            func=mdp.pure_yaw_error_penalty, weight=-0.35,
            params={'command_name': 'base_velocity', 'min_command': 0.05,
                    'other_tolerance': 0.05, 'scale_rad_s': 0.20},
        )
        self.rewards.pure_yaw_translation = RewardTermCfg(
            func=mdp.pure_yaw_translation_penalty, weight=-0.35,
            params={'command_name': 'base_velocity', 'min_command': 0.05,
                    'other_tolerance': 0.05, 'scale_m_s': 0.20},
        )
        # 侧移和转向允许自然摆腿；超过约 23° 才开始柔性惩罚。
        self.rewards.maneuver_hip_excess = RewardTermCfg(
            func=mdp.maneuver_hip_excess, weight=-0.5,
            params={'command_name': 'base_velocity', 'min_command': 0.10,
                    'tolerance_rad': 0.40, 'scale_rad': 0.25,
                    'asset_cfg': SceneEntityCfg('robot', joint_names=[f'{leg}_hip_joint' for leg in
                        ('FR', 'FL', 'RR', 'RL')], preserve_order=True)},
        )
        # 保留配置供既有接触统计读取，但不再强制指定侧移落足模式。
        self.rewards.lateral_alternating_step = RewardTermCfg(
            func=mdp.lateral_alternating_step, weight=0.0,
            params={
                'command_name': 'base_velocity', 'min_command': 0.10, 'other_tolerance': 0.05,
                'min_air_s': 0.06, 'max_air_s': 0.40, 'min_progress_m_s': 0.04, 'min_support': 2,
                'sensor_cfg': SceneEntityCfg('contact_forces', body_names=[
                    'FR_foot', 'FL_foot', 'RR_foot', 'RL_foot'], preserve_order=True),
            },
        )
        # 常规末端目标与静止/直行；低位抓取、横移和转向允许更多机身协调。
        stance_gate = {
            'command_name': 'base_velocity', 'pose_command_name': 'ee_pose',
            'max_lateral_speed': 0.10, 'max_yaw_rate': 0.10,
            'position_x_range': (0.45, 0.70), 'max_position_y': 0.30,
            'position_z_range': (0.35, 0.75),
        }
        # 同轴左右轮在底盘 X 方向容许 8 mm 差异；超限后平滑有界惩罚。
        self.rewards.front_wheel_x_alignment = RewardTermCfg(
            func=mdp.wheel_pair_x_alignment, weight=-1.5,
            params={**stance_gate, 'tolerance_m': 0.008, 'scale_m': 0.02, 'max_penalty': 2.0,
                    'asset_cfg': SceneEntityCfg('robot', body_names=['FR_foot', 'FL_foot'], preserve_order=True)},
        )
        self.rewards.rear_wheel_x_alignment = RewardTermCfg(
            func=mdp.wheel_pair_x_alignment, weight=-1.5,
            params={**stance_gate, 'tolerance_m': 0.008, 'scale_m': 0.02, 'max_penalty': 2.0,
                    'asset_cfg': SceneEntityCfg('robot', body_names=['RR_foot', 'RL_foot'], preserve_order=True)},
        )
        # 默认关节角正运动学得到四轮相对同侧髋部 X = -0.006946 m。
        self.rewards.wheel_x_stance = RewardTermCfg(
            func=mdp.wheel_x_stance_penalty, weight=-4.0,
            params={
                **stance_gate, 'reference_x_m': -0.006946,
                'tolerance_m': 0.06, 'scale_m': 0.06,
                'asset_cfg': SceneEntityCfg('robot', body_names=[
                    'FR_hip', 'FL_hip', 'RR_hip', 'RL_hip',
                    'FR_foot', 'FL_foot', 'RR_foot', 'RL_foot'], preserve_order=True),
            },
        )
        # 站高误差持续提供修正信号，允许 ±1.5 cm 自然起伏。
        self.rewards.normal_stance_height = RewardTermCfg(
            func=mdp.normal_stance_height_penalty, weight=-4.0,
            params={**stance_gate, 'target_height': 0.35, 'tolerance_m': 0.015, 'scale_m': 0.05},
        )
        # 仅低位、近静止操作：减少前小腿接地，允许屈腿但避免机身压得过低。
        low_gate = {'command_name': 'base_velocity', 'pose_command_name': 'ee_pose',
                    'max_target_z': 0.35, 'max_planar_speed': 0.10, 'max_yaw_rate': 0.10}
        self.rewards.low_target_calf_contact = RewardTermCfg(
            func=mdp.low_target_calf_contact, weight=-1.5,
            params={**low_gate, 'force_threshold': 2.0,
                    'sensor_cfg': SceneEntityCfg('contact_forces', body_names=['FR_calf', 'FL_calf'],
                                                 preserve_order=True)},
        )
        self.rewards.low_target_base_height = RewardTermCfg(
            func=mdp.low_target_base_height, weight=-1.5,
            params={**low_gate, 'min_height': 0.25, 'scale': 0.05},
        )
        # 常规操作、直行/倒退/静止时，四个轮轴相对世界水平面超过 3° 后平滑惩罚。
        self.rewards.front_wheel_axle_tilt = RewardTermCfg(
            func=mdp.wheel_axle_tilt, weight=-2.5,
            params={
                'asset_cfg': SceneEntityCfg('robot', body_names=['FR_foot', 'FL_foot'], preserve_order=True),
                'command_name': 'base_velocity', 'pose_command_name': 'ee_pose',
                'tolerance_deg': 3.0, 'scale_rad': 0.1,
                'max_lateral_speed': 0.10, 'max_yaw_rate': 0.10,
                'position_x_range': (0.45, 0.70), 'max_position_y': 0.30,
                'position_z_range': (0.20, 0.75), 'max_penalty': 2.0,
            },
        )
        self.rewards.wheel_axle_tilt = RewardTermCfg(
            func=mdp.wheel_axle_tilt, weight=-0.25,
            params={
                **self.rewards.front_wheel_axle_tilt.params,
                'asset_cfg': SceneEntityCfg('robot', body_names=['RR_foot', 'RL_foot'], preserve_order=True),
            },
        )
        # 非超时终止的一次性代价：RewardManager 会乘以 0.02 s，实际每次 -3。
        self.rewards.fall_termination = RewardTermCfg(func=mdp.is_terminated, weight=-150.0)
        # 启动 1.5 秒后仍持续 0.4 秒低于 0.22 m 才终止，仅常规静止/直行启用。
        self.terminations.low_stance = TerminationTermCfg(
            func=mdp.sustained_low_stance,
            params={**stance_gate, 'min_height': 0.22, 'hold_s': 0.4, 'grace_s': 1.5},
        )


@configclass
class Go2WPiperWBCEnvCfg_PLAY(Go2WPiperWBCEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
