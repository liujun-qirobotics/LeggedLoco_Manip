# SPDX-License-Identifier: Apache-2.0
"""Go2-W 常规站姿的低站高保护。"""
import math
import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from .rewards import normal_straight_mask


class sustained_low_stance(ManagerTermBase):
    """仅在常规静止/直行目标下，启动宽限期后持续过低才结束回合。"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.low_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            self.low_steps.zero_()
        else:
            self.low_steps[env_ids] = 0

    def __call__(self, env, min_height, hold_s, grace_s, command_name, pose_command_name,
                 max_lateral_speed, max_yaw_rate, position_x_range, max_position_y,
                 position_z_range, asset_cfg=SceneEntityCfg('robot')):
        eligible = normal_straight_mask(env, command_name, pose_command_name, max_lateral_speed,
                                        max_yaw_rate, position_x_range, max_position_y, position_z_range)
        height = env.scene[asset_cfg.name].data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
        after_grace = env.episode_length_buf * env.step_dt >= grace_s
        low = eligible & after_grace & (height < min_height)
        self.low_steps = torch.where(low, self.low_steps + 1, torch.zeros_like(self.low_steps))
        return self.low_steps >= math.ceil(hold_s / env.step_dt - 1e-9)
