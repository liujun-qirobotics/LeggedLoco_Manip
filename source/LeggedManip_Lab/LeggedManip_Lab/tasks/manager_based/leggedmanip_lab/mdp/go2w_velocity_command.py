# SPDX-License-Identifier: Apache-2.0
"""Go2-W 速度命令采样及直行轮轴侧倾统计。"""
import torch
import isaaclab.utils.math as math_utils
from isaaclab.envs.mdp.commands import UniformVelocityCommand


def sample_balanced_straight_speed(count, lower, upper, speed_bins, device, negative_probability=0.5):
    """按前/后及可用速度区间均衡采样，严格裁剪到当前课程范围。"""
    if lower >= upper:
        return None  # 固定指令或无有效区间时保留父类采样值。
    intervals = []
    for low, high in speed_bins:
        for a, b in ((low, high), (-high, -low)):
            lo, hi = max(lower, a), min(upper, b)
            if lo < hi:
                intervals.append((lo, hi))
    if not intervals:
        return None
    bounds = torch.tensor(intervals, device=device)
    negative = bounds[:, 1] <= 0
    if negative.any() and (~negative).any():
        weights = torch.where(negative, negative_probability / negative.sum(),
                              (1.0 - negative_probability) / (~negative).sum())
        choices = torch.multinomial(weights, count, replacement=True) if count else torch.empty(0, dtype=torch.long, device=device)
    else:
        choices = torch.randint(len(intervals), (count,), device=device)
    selected = bounds[choices]
    return selected[:, 0] + torch.rand(count, device=device) * (selected[:, 1] - selected[:, 0])


class Go2WStraightVelocityCommand(UniformVelocityCommand):
    """保留常规速度采样，并给非站立环境增加纯前后直行样本。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        probabilities = (cfg.straight_probability, cfg.lateral_probability, cfg.yaw_probability)
        if any(p < 0.0 or p > 1.0 for p in probabilities) or sum(probabilities) > 1.0:
            raise ValueError("纯 X、纯 Y 与纯偏航概率必须位于 [0, 1] 且总和不超过 1")
        if not 0 <= cfg.lateral_negative_probability <= 1:
            raise ValueError("负 Y 采样概率必须位于 [0, 1]")
        for name in ('straight_speed_bins', 'lateral_speed_bins', 'yaw_speed_bins'):
            bins = getattr(cfg, name)
            if len(bins) != 3 or any(low < 0 or low >= high for low, high in bins) or any(
                bins[i][1] > bins[i + 1][0] for i in range(2)
            ):
                raise ValueError(f"{name} 必须是三个非负、递增且不重叠的区间")
        self.front_ids, _ = self.robot.find_bodies(
            ["FR_foot", "FL_foot"], preserve_order=True
        )
        if len(self.front_ids) != 2:
            raise ValueError("Go2-W 必须包含 FR_foot 和 FL_foot")
        self.stance_ids, _ = self.robot.find_bodies(
            ["FR_hip", "FL_hip", "RR_hip", "RL_hip",
             "FR_foot", "FL_foot", "RR_foot", "RL_foot"], preserve_order=True
        )
        if len(self.stance_ids) != 8:
            raise ValueError("Go2-W 必须包含四个髋部和四个轮轴")
        self.wheel_joint_ids, _ = self.robot.find_joints(
            [f'{leg}_foot_joint' for leg in ('FR', 'FL', 'RR', 'RL')], preserve_order=True
        )
        if len(self.wheel_joint_ids) != 4:
            raise ValueError("Go2-W 必须包含四个轮关节")
        self.sample_count = torch.zeros(self.num_envs, device=self.device)
        self.gated_count = torch.zeros_like(self.sample_count)
        self.angle_sum = torch.zeros((self.num_envs, 2), device=self.device)
        self.exceed_count = torch.zeros_like(self.angle_sum)
        self.straight_count = torch.zeros_like(self.sample_count)
        self.straight_yaw_abs_sum = torch.zeros_like(self.sample_count)
        # 分别统计低、中、高速的前进与后退，避免不同方向的偏差互相抵消。
        self.straight_bin_count = torch.zeros((self.num_envs, 6), device=self.device)
        self.straight_bin_yaw_sum = torch.zeros_like(self.straight_bin_count)
        self.straight_bin_yaw_abs_sum = torch.zeros_like(self.straight_bin_count)
        self.straight_bin_yaw_sq_sum = torch.zeros_like(self.straight_bin_count)
        # 纯横移和纯原地转向，按正负方向分别统计实际速度与跟踪误差。
        self.axis_mode_count = torch.zeros((self.num_envs, 4), device=self.device)
        self.axis_mode_target_sum = torch.zeros_like(self.axis_mode_count)
        self.axis_mode_actual_sum = torch.zeros_like(self.axis_mode_count)
        self.axis_mode_abs_error_sum = torch.zeros_like(self.axis_mode_count)
        self.lateral_air_fraction_sum = torch.zeros_like(self.sample_count)
        self.lateral_support_fraction_sum = torch.zeros_like(self.sample_count)
        self.straight_wheel_target_signed_sum = torch.zeros((self.num_envs, 2), device=self.device)
        self.straight_wheel_target_abs_sum = torch.zeros_like(self.straight_wheel_target_signed_sum)
        self.straight_wheel_actual_signed_sum = torch.zeros_like(self.straight_wheel_target_signed_sum)
        self.straight_wheel_actual_abs_sum = torch.zeros_like(self.straight_wheel_target_signed_sum)
        self.stance_gate_count = torch.zeros_like(self.sample_count)
        self.stance_offset_sum = torch.zeros((self.num_envs, 4), device=self.device)
        self.stance_exceed_count = torch.zeros_like(self.stance_offset_sum)
        self.stance_height_sum = torch.zeros_like(self.sample_count)
        self.stance_low_count = torch.zeros_like(self.sample_count)
        self.pair_x_diff_sum = torch.zeros((self.num_envs, 2), device=self.device)
        self.pair_x_abs_sum = torch.zeros_like(self.pair_x_diff_sum)
        self.pair_x_exceed_count = torch.zeros_like(self.pair_x_diff_sum)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        # 类别互斥；不破坏只读测试/外部指定的固定非零速度范围。
        draw = torch.rand(len(env_ids), device=self.device)
        active = ~self.is_standing_env[env_ids]
        edges = (self.cfg.straight_probability,
                 self.cfg.straight_probability + self.cfg.lateral_probability,
                 self.cfg.straight_probability + self.cfg.lateral_probability + self.cfg.yaw_probability)
        ranges = (self.cfg.ranges.lin_vel_x, self.cfg.ranges.lin_vel_y, self.cfg.ranges.ang_vel_z)
        bins = (self.cfg.straight_speed_bins, self.cfg.lateral_speed_bins, self.cfg.yaw_speed_bins)
        for axis, mask in enumerate((draw < edges[0], (draw >= edges[0]) & (draw < edges[1]),
                                     (draw >= edges[1]) & (draw < edges[2]))):
            # 仅当其他两轴允许为零、目标轴可取非零时才覆盖父类指令。
            if not all(ranges[i][0] <= 0.0 <= ranges[i][1] for i in range(3) if i != axis):
                continue
            lo, hi = ranges[axis]
            if lo == 0.0 and hi == 0.0:
                continue
            selected = env_ids[active & mask]
            negative_probability = self.cfg.lateral_negative_probability if axis == 1 else 0.5
            sampled = sample_balanced_straight_speed(len(selected), lo, hi, bins[axis], self.device,
                                                    negative_probability)
            for other in range(3):
                if other != axis:
                    self.vel_command_b[selected, other] = 0.0
            if sampled is not None:
                self.vel_command_b[selected, axis] = sampled

    def _update_metrics(self):
        super()._update_metrics()
        reward_cfg = self._env.reward_manager.get_term_cfg("front_wheel_axle_tilt")
        params = reward_cfg.params
        pose = self._env.command_manager.get_command("ee_pose")
        velocity = self.vel_command_b
        eligible = (
            (velocity[:, 1].abs() <= params["max_lateral_speed"])
            & (velocity[:, 2].abs() <= params["max_yaw_rate"])
            & (pose[:, 0] >= params["position_x_range"][0])
            & (pose[:, 0] <= params["position_x_range"][1])
            & (pose[:, 1].abs() <= params["max_position_y"])
            & (pose[:, 2] >= params["position_z_range"][0])
            & (pose[:, 2] <= params["position_z_range"][1])
        )
        quats = self.robot.data.body_link_quat_w[:, self.front_ids]
        axes = torch.zeros((*quats.shape[:-1], 3), device=self.device)
        axes[..., 1] = 1.0
        world = math_utils.quat_apply(quats.reshape(-1, 4), axes.reshape(-1, 3))
        tilt = torch.rad2deg(torch.asin(world[:, 2].abs().clamp(max=1.0))).reshape(-1, 2)
        self.sample_count += 1
        self.gated_count += eligible
        self.angle_sum += tilt * eligible[:, None]
        self.exceed_count += (tilt > params["tolerance_deg"]) * eligible[:, None]
        yaw_params = self._env.reward_manager.get_term_cfg("straight_yaw_rate").params
        straight = ((velocity[:, 0].abs() >= yaw_params["min_forward_speed"])
                    & (velocity[:, 1].abs() <= yaw_params["command_tolerance"])
                    & (velocity[:, 2].abs() <= yaw_params["command_tolerance"]))
        self.straight_count += straight
        self.straight_yaw_abs_sum += self.robot.data.root_ang_vel_b[:, 2].abs() * straight
        # 独立统计 6 个速度/方向组合的带符号均值、绝对均值和 RMS。
        vx = velocity[:, 0]
        speed = vx.abs()
        yaw = self.robot.data.root_ang_vel_b[:, 2]
        for i, (low, high) in enumerate(self.cfg.straight_speed_bins):
            in_bin = (speed >= low) & ((speed <= high) if i == 2 else (speed < high)) & straight
            for direction, sign_mask in enumerate((vx > 0, vx < 0)):
                column = i * 2 + direction
                mask = in_bin & sign_mask
                self.straight_bin_count[:, column] += mask
                self.straight_bin_yaw_sum[:, column] += yaw * mask
                self.straight_bin_yaw_abs_sum[:, column] += yaw.abs() * mask
                self.straight_bin_yaw_sq_sum[:, column] += yaw.square() * mask
        target = self._env.action_manager.get_term('wheel_vel').processed_actions
        actual = self.robot.data.joint_vel[:, self.wheel_joint_ids]
        target_diff = torch.stack((target[:, 0] - target[:, 1], target[:, 2] - target[:, 3]), dim=1)
        actual_diff = torch.stack((actual[:, 0] - actual[:, 1], actual[:, 2] - actual[:, 3]), dim=1)
        self.straight_wheel_target_signed_sum += target_diff * straight[:, None]
        self.straight_wheel_target_abs_sum += target_diff.abs() * straight[:, None]
        self.straight_wheel_actual_signed_sum += actual_diff * straight[:, None]
        self.straight_wheel_actual_abs_sum += actual_diff.abs() * straight[:, None]
        y_params = self._env.reward_manager.get_term_cfg('pure_lateral_velocity').params
        turn_params = self._env.reward_manager.get_term_cfg('pure_yaw_velocity').params
        y_gate = ((velocity[:, 1].abs() >= y_params['min_command'])
                  & (velocity[:, 0].abs() <= y_params['other_tolerance'])
                  & (velocity[:, 2].abs() <= y_params['other_tolerance']))
        turn_gate = ((velocity[:, 2].abs() >= turn_params['min_command'])
                     & (velocity[:, 0].abs() <= turn_params['other_tolerance'])
                     & (velocity[:, 1].abs() <= turn_params['other_tolerance']))
        mode_masks = (y_gate & (velocity[:, 1] > 0), y_gate & (velocity[:, 1] < 0),
                      turn_gate & (velocity[:, 2] > 0), turn_gate & (velocity[:, 2] < 0))
        for i, mask in enumerate(mode_masks):
            target_speed = velocity[:, 1] if i < 2 else velocity[:, 2]
            actual_speed = self.robot.data.root_lin_vel_b[:, 1] if i < 2 else yaw
            self.axis_mode_count[:, i] += mask
            self.axis_mode_target_sum[:, i] += target_speed * mask
            self.axis_mode_actual_sum[:, i] += actual_speed * mask
            self.axis_mode_abs_error_sum[:, i] += (actual_speed - target_speed).abs() * mask
        step_params = self._env.reward_manager.get_term_cfg('lateral_alternating_step').params
        sensor_cfg = step_params['sensor_cfg']
        contact_sensor = self._env.scene.sensors[sensor_cfg.name]
        contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0.0
        self.lateral_air_fraction_sum += (~contact).float().mean(dim=1) * y_gate
        self.lateral_support_fraction_sum += (contact.sum(dim=1) >= step_params['min_support']) * y_gate
        stance_params = self._env.reward_manager.get_term_cfg("wheel_x_stance").params
        stance_gate = (
            (velocity[:, 1].abs() <= stance_params["max_lateral_speed"])
            & (velocity[:, 2].abs() <= stance_params["max_yaw_rate"])
            & (pose[:, 0] >= stance_params["position_x_range"][0])
            & (pose[:, 0] <= stance_params["position_x_range"][1])
            & (pose[:, 1].abs() <= stance_params["max_position_y"])
            & (pose[:, 2] >= stance_params["position_z_range"][0])
            & (pose[:, 2] <= stance_params["position_z_range"][1])
        )
        positions = self.robot.data.body_link_pos_w
        delta = positions[:, self.stance_ids[4:]] - positions[:, self.stance_ids[:4]]
        base_q = self.robot.data.root_quat_w[:, None, :].expand(-1, 4, -1)
        offsets = math_utils.quat_apply_inverse(base_q.reshape(-1, 4), delta.reshape(-1, 3)).reshape(-1, 4, 3)[:, :, 0]
        height = self.robot.data.root_pos_w[:, 2] - self._env.scene.env_origins[:, 2]
        self.stance_gate_count += stance_gate
        self.stance_offset_sum += offsets * stance_gate[:, None]
        self.stance_exceed_count += ((offsets - stance_params["reference_x_m"]).abs()
                                     > stance_params["tolerance_m"]) * stance_gate[:, None]
        self.stance_height_sum += height * stance_gate
        self.stance_low_count += (height < 0.27) * stance_gate
        feet = positions[:, self.stance_ids[4:]]
        pair_world = torch.stack((feet[:, 0] - feet[:, 1], feet[:, 2] - feet[:, 3]), dim=1)
        pair_quat = self.robot.data.root_quat_w[:, None, :].expand(-1, 2, -1)
        pair_diff = math_utils.quat_apply_inverse(pair_quat.reshape(-1, 4), pair_world.reshape(-1, 3)).reshape(-1, 2, 3)[:, :, 0]
        self.pair_x_diff_sum += pair_diff * stance_gate[:, None]
        self.pair_x_abs_sum += pair_diff.abs() * stance_gate[:, None]
        front_tol = self._env.reward_manager.get_term_cfg('front_wheel_x_alignment').params['tolerance_m']
        rear_tol = self._env.reward_manager.get_term_cfg('rear_wheel_x_alignment').params['tolerance_m']
        tolerances = pair_diff.new_tensor([front_tol, rear_tol])
        self.pair_x_exceed_count += (pair_diff.abs() > tolerances) * stance_gate[:, None]

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        # 对所有当前回合的累计样本作加权统计；只统计本次重置的环境会产生
        # 大量门控样本为零的批次，其零值进入 PPO 日志均值后会严重低估站高。
        samples = self.sample_count.sum()
        gated = self.gated_count.sum()
        angles = self.angle_sum.sum(dim=0)
        exceed = self.exceed_count.sum(dim=0)
        straight_count = self.straight_count.sum()
        yaw_sum = self.straight_yaw_abs_sum.sum()
        bin_count = self.straight_bin_count.sum(dim=0)
        bin_yaw = self.straight_bin_yaw_sum.sum(dim=0)
        bin_abs = self.straight_bin_yaw_abs_sum.sum(dim=0)
        bin_sq = self.straight_bin_yaw_sq_sum.sum(dim=0)
        mode_count = self.axis_mode_count.sum(dim=0)
        mode_target = self.axis_mode_target_sum.sum(dim=0)
        mode_actual = self.axis_mode_actual_sum.sum(dim=0)
        mode_error = self.axis_mode_abs_error_sum.sum(dim=0)
        lateral_air = self.lateral_air_fraction_sum.sum()
        lateral_support = self.lateral_support_fraction_sum.sum()
        target_signed = self.straight_wheel_target_signed_sum.sum(dim=0)
        target_abs = self.straight_wheel_target_abs_sum.sum(dim=0)
        actual_signed = self.straight_wheel_actual_signed_sum.sum(dim=0)
        actual_abs = self.straight_wheel_actual_abs_sum.sum(dim=0)
        stance_count = self.stance_gate_count.sum()
        stance_sum = self.stance_offset_sum.sum(dim=0)
        stance_exceed = self.stance_exceed_count.sum(dim=0)
        stance_height = self.stance_height_sum.sum()
        stance_low = self.stance_low_count.sum()
        pair_diff_sum = self.pair_x_diff_sum.sum(dim=0)
        pair_abs_sum = self.pair_x_abs_sum.sum(dim=0)
        pair_exceed = self.pair_x_exceed_count.sum(dim=0)
        extras = super().reset(env_ids)
        extras["front_tilt_gate_fraction"] = (gated / samples.clamp_min(1)).item()
        extras["front_tilt_gated_samples"] = gated.item()
        extras["straight_yaw_gated_samples"] = straight_count.item()
        extras["straight_yaw_abs_mean_rad_s"] = (yaw_sum / straight_count.clamp_min(1)).item()
        for index, name in enumerate(('low_forward', 'low_backward', 'mid_forward', 'mid_backward',
                                      'high_forward', 'high_backward')):
            divisor = bin_count[index].clamp_min(1)
            extras[f'straight_{name}_samples'] = bin_count[index].item()
            extras[f'straight_{name}_yaw_signed_mean_rad_s'] = (bin_yaw[index] / divisor).item()
            extras[f'straight_{name}_yaw_abs_mean_rad_s'] = (bin_abs[index] / divisor).item()
            extras[f'straight_{name}_yaw_rms_rad_s'] = torch.sqrt(bin_sq[index] / divisor).item()
        for i, name in enumerate(('lateral_positive', 'lateral_negative', 'yaw_positive', 'yaw_negative')):
            divisor = mode_count[i].clamp_min(1)
            extras[f'{name}_samples'] = mode_count[i].item()
            extras[f'{name}_command_mean'] = (mode_target[i] / divisor).item()
            extras[f'{name}_actual_mean'] = (mode_actual[i] / divisor).item()
            extras[f'{name}_abs_error_mean'] = (mode_error[i] / divisor).item()
        lateral_count = (mode_count[0] + mode_count[1]).clamp_min(1)
        extras['lateral_wheel_air_fraction'] = (lateral_air / lateral_count).item()
        extras['lateral_at_least_two_contact_fraction'] = (lateral_support / lateral_count).item()
        for index, axle in enumerate(('front', 'rear')):
            extras[f'straight_{axle}_wheel_target_diff_signed_rad_s'] = (target_signed[index] / straight_count.clamp_min(1)).item()
            extras[f'straight_{axle}_wheel_target_diff_abs_rad_s'] = (target_abs[index] / straight_count.clamp_min(1)).item()
            extras[f'straight_{axle}_wheel_actual_diff_signed_rad_s'] = (actual_signed[index] / straight_count.clamp_min(1)).item()
            extras[f'straight_{axle}_wheel_actual_diff_abs_rad_s'] = (actual_abs[index] / straight_count.clamp_min(1)).item()
        extras["stance_gate_fraction"] = (stance_count / samples.clamp_min(1)).item()
        extras["stance_gated_samples"] = stance_count.item()
        extras["stance_height_mean_m"] = (stance_height / stance_count.clamp_min(1)).item()
        extras["stance_height_below_027_fraction"] = (stance_low / stance_count.clamp_min(1)).item()
        for index, axle in enumerate(('front', 'rear')):
            extras[f'{axle}_wheel_x_right_minus_left_mean_m'] = (pair_diff_sum[index] / stance_count.clamp_min(1)).item()
            extras[f'{axle}_wheel_x_alignment_abs_mean_m'] = (pair_abs_sum[index] / stance_count.clamp_min(1)).item()
            extras[f'{axle}_wheel_x_alignment_over_tolerance_fraction'] = (pair_exceed[index] / stance_count.clamp_min(1)).item()
        for index, side in enumerate(("FR", "FL", "RR", "RL")):
            extras[f"{side}_wheel_x_offset_mean_m"] = (stance_sum[index] / stance_count.clamp_min(1)).item()
            extras[f"{side}_wheel_x_outside_tolerance_fraction"] = (stance_exceed[index] / stance_count.clamp_min(1)).item()
        for index, side in enumerate(("FR", "FL")):
            extras[f"{side}_tilt_mean_deg"] = (angles[index] / gated.clamp_min(1)).item()
            extras[f"{side}_tilt_over_3deg_fraction"] = (exceed[index] / gated.clamp_min(1)).item()
        self.sample_count[ids] = 0
        self.gated_count[ids] = 0
        self.angle_sum[ids] = 0
        self.exceed_count[ids] = 0
        self.straight_count[ids] = 0
        self.straight_yaw_abs_sum[ids] = 0
        self.straight_bin_count[ids] = 0
        self.straight_bin_yaw_sum[ids] = 0
        self.straight_bin_yaw_abs_sum[ids] = 0
        self.straight_bin_yaw_sq_sum[ids] = 0
        self.axis_mode_count[ids] = 0
        self.axis_mode_target_sum[ids] = 0
        self.axis_mode_actual_sum[ids] = 0
        self.axis_mode_abs_error_sum[ids] = 0
        self.lateral_air_fraction_sum[ids] = 0
        self.lateral_support_fraction_sum[ids] = 0
        self.straight_wheel_target_signed_sum[ids] = 0
        self.straight_wheel_target_abs_sum[ids] = 0
        self.straight_wheel_actual_signed_sum[ids] = 0
        self.straight_wheel_actual_abs_sum[ids] = 0
        self.stance_gate_count[ids] = 0
        self.stance_offset_sum[ids] = 0
        self.stance_exceed_count[ids] = 0
        self.stance_height_sum[ids] = 0
        self.stance_low_count[ids] = 0
        self.pair_x_diff_sum[ids] = 0
        self.pair_x_abs_sum[ids] = 0
        self.pair_x_exceed_count[ids] = 0
        return extras
