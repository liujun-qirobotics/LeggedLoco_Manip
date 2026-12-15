"""Go2 指令采样：站立、纯前后、纯侧移及原有混合速度。"""
import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand


class Go2AxisVelocityCommand(UniformVelocityCommand):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        draw = torch.rand(len(env_ids), device=self.device)
        active = ~self.is_standing_env[env_ids]
        ranges = (self.cfg.ranges.lin_vel_x, self.cfg.ranges.lin_vel_y, self.cfg.ranges.ang_vel_z)
        # 固定命令测试不应被纯轴采样覆盖。
        if not (ranges[1][0] <= 0 <= ranges[1][1] and ranges[2][0] <= 0 <= ranges[2][1]):
            return
        x_mask = active & (draw < self.cfg.pure_x_probability)
        selected = env_ids[x_mask]
        self.vel_command_b[selected, 1:] = 0.0
        if ranges[0][0] <= 0 <= ranges[0][1]:
            y_mask = active & (draw >= self.cfg.pure_x_probability) & (
                draw < self.cfg.pure_x_probability + self.cfg.pure_y_probability)
            selected = env_ids[y_mask]
            self.vel_command_b[selected, 0] = 0.0
            self.vel_command_b[selected, 2] = 0.0
