"""Go2-Piper 静止支撑与纯轴运动的针对性训练信号。"""
import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg


def foot_ground_slip(env, sensor_cfg, asset_cfg, contact_force=1.0):
    """接触期间惩罚足端 link 原点相对世界的水平速度，不扣除机身速度。

    平地上将足端原点速度作为接触点速度的近似；并非精确接触点速度。
    两个配置必须使用相同的足端名称和顺序。
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    contact = forces.norm(dim=-1).amax(dim=1) > contact_force
    velocity = env.scene[asset_cfg.name].data.body_link_lin_vel_w[:, asset_cfg.body_ids, :2]
    return (torch.linalg.vector_norm(velocity, dim=-1) * contact).sum(dim=1)


def standing_foot_support(env, command_name, sensor_cfg, max_command=0.05,
                          max_actual_speed=0.15, min_force=5.0):
    """近静止时惩罚足端无支撑；不要求四足承重相等。"""
    command = env.command_manager.get_command(command_name)
    robot = env.scene['robot']
    eligible = ((torch.linalg.vector_norm(command[:, :2], dim=1) < max_command)
                & (command[:, 2].abs() < max_command)
                & (torch.linalg.vector_norm(robot.data.root_lin_vel_b[:, :2], dim=1) < max_actual_speed)
                & (robot.data.root_ang_vel_b[:, 2].abs() < 0.2))
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1)
    deficit = ((min_force - forces).clamp(min=0.0, max=min_force) / min_force).square()
    return deficit.mean(dim=1) * eligible


def pure_linear_zero_yaw(env, command_name, min_speed=0.05, axis_tolerance=0.02,
                         yaw_tolerance=0.02, scale_rad_s=0.08,
                         asset_cfg=SceneEntityCfg('robot')):
    """纯 X / Y 指令时精细惩罚零偏航残差；纯旋转和混合转向不受影响。"""
    command = env.command_manager.get_command(command_name)
    pure = (((command[:, 0].abs() >= min_speed) & (command[:, 1].abs() <= axis_tolerance))
            | ((command[:, 1].abs() >= min_speed) & (command[:, 0].abs() <= axis_tolerance)))
    pure &= command[:, 2].abs() <= yaw_tolerance
    error = (env.scene[asset_cfg.name].data.root_ang_vel_b[:, 2] - command[:, 2]) / scale_rad_s
    squared = error.square()
    return pure * squared / (1.0 + squared)


def _normal_stationary(env, command_name, pose_name):
    command = env.command_manager.get_command(command_name)
    pose = env.command_manager.get_command(pose_name)
    robot = env.scene['robot']
    return ((torch.linalg.vector_norm(command[:, :2], dim=1) < 0.05)
            & (command[:, 2].abs() < 0.05)
            & (torch.linalg.vector_norm(robot.data.root_lin_vel_b[:, :2], dim=1) < 0.15)
            & (robot.data.root_ang_vel_b[:, 2].abs() < 0.2)
            & (pose[:, 0] >= 0.4) & (pose[:, 0] <= 0.62)
            & (pose[:, 1].abs() <= 0.18) & (pose[:, 2] >= 0.35) & (pose[:, 2] <= 0.65))


def normal_base_tilt(env, command_name, pose_name, deadband_deg=3.0, scale_deg=8.0):
    """常规静止操作约束机身倾斜，低位和大范围协调动作不限制。"""
    import math
    gravity = env.scene['robot'].data.projected_gravity_b
    tilt = torch.asin(torch.linalg.vector_norm(gravity[:, :2], dim=1).clamp(max=1.0))
    error = (tilt - math.radians(deadband_deg)).clamp_min(0.0) / math.radians(scale_deg)
    return _normal_stationary(env, command_name, pose_name) * error.square() / (1.0 + error.square())


def standing_pair_alignment(env, command_name, pose_name, asset_cfg,
                            tolerance_x=0.015, tolerance_y=0.02, scale=0.04):
    """常规站立时对齐左右同轴足端，允许前后足处于不同纵向位置。"""
    from isaaclab.utils.math import quat_apply_inverse
    robot = env.scene[asset_cfg.name]
    feet = robot.data.body_pos_w[:, asset_cfg.body_ids, :]
    delta = torch.stack((feet[:, 0] - feet[:, 1], feet[:, 2] - feet[:, 3]), dim=1)
    quat = robot.data.root_quat_w[:, None, :].expand(-1, 2, -1)
    local = quat_apply_inverse(quat.reshape(-1, 4), delta.reshape(-1, 3)).reshape(-1, 2, 3)
    # Y 以机身中心为对称参考，而不是要求左右脚 Y 坐标相同。
    relative = feet - robot.data.root_pos_w[:, None, :]
    q4 = robot.data.root_quat_w[:, None, :].expand(-1, 4, -1)
    feet_b = quat_apply_inverse(q4.reshape(-1, 4), relative.reshape(-1, 3)).reshape(-1, 4, 3)
    ysum = torch.stack((feet_b[:, 0, 1] + feet_b[:, 1, 1],
                        feet_b[:, 2, 1] + feet_b[:, 3, 1]), dim=1)
    xerr = (local[:, :, 0].abs() - tolerance_x).clamp_min(0.0) / scale
    yerr = (ysum.abs() - tolerance_y).clamp_min(0.0) / scale
    sq = torch.cat((xerr.square(), yerr.square()), dim=1)
    return _normal_stationary(env, command_name, pose_name) * (sq / (1.0 + sq)).mean(dim=1)


def standing_hip_deviation(env, command_name, pose_name, asset_cfg,
                           deadband_rad=0.07, scale_rad=0.10):
    """常规静止时限制髋 Roll 相对原有默认角的过大偏差。"""
    robot = env.scene[asset_cfg.name]
    delta = (robot.data.joint_pos[:, asset_cfg.joint_ids]
             - robot.data.default_joint_pos[:, asset_cfg.joint_ids])
    excess = (delta.abs() - deadband_rad).clamp_min(0.0) / scale_rad
    squared = excess.square()
    return _normal_stationary(env, command_name, pose_name) * (squared / (1.0 + squared)).mean(dim=1)


def _straight_gait_mask(env, command_name, pose_name):
    command = env.command_manager.get_command(command_name)
    pose = env.command_manager.get_command(pose_name)
    speed = command[:, 0].abs()
    return ((speed >= 0.15) & (speed <= 0.65)
            & (command[:, 1].abs() <= 0.05) & (command[:, 2].abs() <= 0.05)
            & (pose[:, 0] >= 0.4) & (pose[:, 0] <= 0.70)
            & (pose[:, 1].abs() <= 0.2) & (pose[:, 2] >= 0.35) & (pose[:, 2] <= 0.65))


def diagonal_contact_mismatch(env, command_name, pose_name, sensor_cfg):
    """中低速纯前进/后退时约束对角足接触相位；其余运动不受约束。"""
    sensor = env.scene.sensors[sensor_cfg.name]
    # 按 FL、FR、RL、RR 配置；空中足与对角足应尽量同相。
    air = sensor.data.current_air_time[:, sensor_cfg.body_ids] > 0.0
    mismatch = ((air[:, 0] != air[:, 3]).float() + (air[:, 1] != air[:, 2]).float()) * 0.5
    return mismatch * _straight_gait_mask(env, command_name, pose_name)


class prolonged_foot_stance(ManagerTermBase):
    """每只足独立限制连续支撑时长；进入直行后允许一个启动宽限期。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.mode_time = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        self.mode_time[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(self, env, command_name, pose_name, sensor_cfg,
                 grace_s=0.8, max_stance_s=0.45, scale_s=0.25):
        mode = _straight_gait_mask(env, command_name, pose_name)
        self.mode_time = torch.where(mode, self.mode_time + env.step_dt, torch.zeros_like(self.mode_time))
        contact_time = env.scene.sensors[sensor_cfg.name].data.current_contact_time[:, sensor_cfg.body_ids]
        excess = (contact_time - max_stance_s).clamp_min(0.0) / scale_s
        squared = excess.square()
        return (mode & (self.mode_time >= grace_s)) * (squared / (1.0 + squared)).mean(dim=1)


class prolonged_common_phase(ManagerTermBase):
    """直行时限制四足长时间同为接触或腾空，允许短暂双支撑和腾空过渡。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.mode_time = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        self.mode_time[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(self, env, command_name, pose_name, sensor_cfg, grace_s=0.8,
                 max_all_contact_s=0.15, max_all_air_s=0.08, scale_s=0.15):
        mode = _straight_gait_mask(env, command_name, pose_name)
        self.mode_time = torch.where(mode, self.mode_time + env.step_dt, torch.zeros_like(self.mode_time))
        sensor = env.scene.sensors[sensor_cfg.name].data
        contact = sensor.current_contact_time[:, sensor_cfg.body_ids]
        air = sensor.current_air_time[:, sensor_cfg.body_ids]
        contact_time = torch.where((contact > 0).all(dim=1), contact.amin(dim=1), 0.0)
        air_time = torch.where((air > 0).all(dim=1), air.amin(dim=1), 0.0)
        excess = ((contact_time - max_all_contact_s).clamp_min(0.0)
                  + (air_time - max_all_air_s).clamp_min(0.0)) / scale_s
        squared = excess.square()
        return (mode & (self.mode_time >= grace_s)) * squared / (1.0 + squared)


class swing_height_balance(ManagerTermBase):
    """逐足记录摆动峰值；各足分别惩罚抬升不足，并轻量比较前后足。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.baseline = torch.zeros((env.num_envs, 4), device=env.device)
        self.peak = torch.zeros_like(self.baseline)
        self.last_peak = torch.zeros_like(self.baseline)
        self.was_air = torch.zeros_like(self.baseline, dtype=torch.bool)
        self.valid = torch.zeros_like(self.was_air)
        self.initialized = torch.zeros_like(self.was_air)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.baseline[ids] = 0.0
        self.peak[ids] = 0.0
        self.last_peak[ids] = 0.0
        self.was_air[ids] = False
        self.valid[ids] = False
        self.initialized[ids] = False

    def __call__(self, env, command_name, pose_name, sensor_cfg, asset_cfg,
                 tolerance_m=0.01, scale_m=0.025, min_clearance_m=0.015):
        sensor = env.scene.sensors[sensor_cfg.name]
        air = sensor.data.current_air_time[:, sensor_cfg.body_ids] > 0.0
        height = env.scene[asset_cfg.name].data.body_pos_w[:, asset_cfg.body_ids, 2]
        grounded = ~air
        landed = self.was_air & grounded & self.initialized
        self.baseline = torch.where(grounded, height, self.baseline)
        self.initialized |= grounded
        clearance = (height - self.baseline).clamp(min=0.0, max=0.20)
        self.peak = torch.where(air, torch.maximum(self.peak, clearance), self.peak)
        self.last_peak = torch.where(landed, self.peak, self.last_peak)
        self.valid |= landed
        self.peak = torch.where(grounded, torch.zeros_like(self.peak), self.peak)
        self.was_air = air.clone()
        gap = (self.last_peak[:, :2].mean(dim=1) - self.last_peak[:, 2:].mean(dim=1)).abs()
        err = (gap - tolerance_m).clamp_min(0.0) / scale_m
        mode = _straight_gait_mask(env, command_name, pose_name)
        self.valid &= mode[:, None]
        # 每只足单独计入，不再要求四足都完成摆动；长期不摆动由 prolonged_foot_stance 处理。
        shortfall = ((min_clearance_m - self.last_peak).clamp(min=0.0, max=min_clearance_m)
                     / min_clearance_m).square()
        shortfall = (shortfall * self.valid).sum(dim=1) / 4.0
        eligible_balance = self.valid.all(dim=1)
        balance = eligible_balance * err.square() / (1.0 + err.square())
        return mode * (shortfall + 0.5 * balance)
