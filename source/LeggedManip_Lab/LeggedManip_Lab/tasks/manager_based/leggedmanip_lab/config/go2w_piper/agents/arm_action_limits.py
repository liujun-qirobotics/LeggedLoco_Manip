# SPDX-License-Identifier: Apache-2.0
"""Go2-W 位置动作按关节限幅；保持原动作尺度和观测含义。"""
import torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

# 顺序：12 个腿关节、Piper joint1～6、四个轮子。单位为原始策略动作。
# joint1/2/3/6 逐步扩展；腿、joint4/5、轮子的限幅与旧策略一致。
ARM_LOWER = (-10.472, -8.0, -11.868, -8.0, -8.0, -8.3776)
ARM_UPPER = (8.672, 12.56, 8.0, 8.0, 8.0, 8.3776)


def limit_actions(actions, fraction=1.0):
    """在旧限幅与各关节扩展限幅之间插值，返回实际送入环境的动作。"""
    fraction = min(1.0, max(0.0, fraction))
    low = actions.new_full((22,), -8.0)
    high = actions.new_full((22,), 8.0)
    low[12:18] += (actions.new_tensor(ARM_LOWER) + 8.0) * fraction
    high[12:18] += (actions.new_tensor(ARM_UPPER) - 8.0) * fraction
    return torch.maximum(torch.minimum(actions, high), low)


class Go2WActionLimitWrapper(RslRlVecEnvWrapper):
    """训练时渐进扩展；Play 默认使用完整扩展后的范围。"""

    def __init__(self, env, clip_actions=13.0, arm_ramp_iterations=0, steps_per_iteration=24,
                 arm_start_iteration=0, arm_enabled=True, freeze_ramp=False):
        super().__init__(env, clip_actions=clip_actions)
        if arm_ramp_iterations < 0:
            raise ValueError('机械臂动作扩展迭代数不能为负')
        self.arm_ramp_steps = arm_ramp_iterations * steps_per_iteration
        self.arm_step = max(0, arm_start_iteration) * steps_per_iteration
        self.arm_enabled = arm_enabled
        self.freeze_ramp = freeze_ramp

    def action_fraction(self):
        if not self.arm_enabled:
            return 0.0
        return 1.0 if self.arm_ramp_steps == 0 else min(1.0, self.arm_step / self.arm_ramp_steps)

    def step(self, actions):
        fraction = self.action_fraction()
        actions = limit_actions(actions, fraction)
        obs, reward, done, extras = super().step(actions)
        if not self.freeze_ramp:
            self.arm_step += 1
        extras.setdefault('log', {})['ArmActionLimit/expanded_fraction'] = fraction
        return obs, reward, done, extras
