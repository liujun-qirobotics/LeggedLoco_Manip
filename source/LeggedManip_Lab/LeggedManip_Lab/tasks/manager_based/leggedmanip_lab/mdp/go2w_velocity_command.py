# SPDX-License-Identifier: Apache-2.0
"""Go2-W 速度命令采样及直行轮轴侧倾统计。"""
import torch
import isaaclab.utils.math as math_utils
from isaaclab.envs.mdp.commands import UniformVelocityCommand


class Go2WStraightVelocityCommand(UniformVelocityCommand):
    """保留常规速度采样，并给非站立环境增加纯前后直行样本。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not 0.0 <= cfg.straight_probability <= 1.0:
            raise ValueError("straight_probability 必须位于 [0, 1]")
        self.front_ids, _ = self.robot.find_bodies(
            ["FR_foot", "FL_foot"], preserve_order=True
        )
        if len(self.front_ids) != 2:
            raise ValueError("Go2-W 必须包含 FR_foot 和 FL_foot")
        self.sample_count = torch.zeros(self.num_envs, device=self.device)
        self.gated_count = torch.zeros_like(self.sample_count)
        self.angle_sum = torch.zeros((self.num_envs, 2), device=self.device)
        self.exceed_count = torch.zeros_like(self.angle_sum)
        self.straight_count = torch.zeros_like(self.sample_count)
        self.straight_yaw_abs_sum = torch.zeros_like(self.sample_count)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        # 原生 standing 按 rel_standing_envs 采样；直行比例针对剩余环境。
        straight = (torch.rand(len(env_ids), device=self.device) < self.cfg.straight_probability)
        straight &= ~self.is_standing_env[env_ids]
        selected = env_ids[straight]
        self.vel_command_b[selected, 1:] = 0.0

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

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        samples = self.sample_count[ids].sum()
        gated = self.gated_count[ids].sum()
        angles = self.angle_sum[ids].sum(dim=0)
        exceed = self.exceed_count[ids].sum(dim=0)
        straight_count = self.straight_count[ids].sum()
        yaw_sum = self.straight_yaw_abs_sum[ids].sum()
        extras = super().reset(env_ids)
        extras["front_tilt_gate_fraction"] = (gated / samples.clamp_min(1)).item()
        extras["front_tilt_gated_samples"] = gated.item()
        extras["straight_yaw_gated_samples"] = straight_count.item()
        extras["straight_yaw_abs_mean_rad_s"] = (yaw_sum / straight_count.clamp_min(1)).item()
        for index, side in enumerate(("FR", "FL")):
            extras[f"{side}_tilt_mean_deg"] = (angles[index] / gated.clamp_min(1)).item()
            extras[f"{side}_tilt_over_3deg_fraction"] = (exceed[index] / gated.clamp_min(1)).item()
        self.sample_count[ids] = 0
        self.gated_count[ids] = 0
        self.angle_sum[ids] = 0
        self.exceed_count[ids] = 0
        self.straight_count[ids] = 0
        self.straight_yaw_abs_sum[ids] = 0
        return extras
