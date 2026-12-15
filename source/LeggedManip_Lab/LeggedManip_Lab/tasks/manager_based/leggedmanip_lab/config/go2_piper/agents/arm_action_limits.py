"""Go2-Piper WBC 分关节动作限幅；保持原有 18 维动作和观测顺序。"""
import torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

# 原始动作空间，实际位置目标 = 默认关节角 + 0.25 * 动作。
# 仅扩展原 ±10 未覆盖的 joint1、joint2、joint3 方向；其余维度不变。
ARM_LOWER = (-10.472, -10.0, -11.868, -10.0, -10.0, -10.0)
ARM_UPPER = (10.0, 12.56, 10.0, 10.0, 10.0, 10.0)


def limit_actions(actions, fraction=1.0):
    fraction = min(1.0, max(0.0, fraction))
    low = actions.new_full((18,), -10.0)
    high = actions.new_full((18,), 10.0)
    low[12:18] += (actions.new_tensor(ARM_LOWER) + 10.0) * fraction
    high[12:18] += (actions.new_tensor(ARM_UPPER) - 10.0) * fraction
    return torch.maximum(torch.minimum(actions, high), low)


def configure_arm_limits(env_cfg):
    """环境动作处理允许完整范围；逐步扩展由外层包装器执行。"""
    env_cfg.actions.joint_pos.clip = {
        '.*_(hip|thigh|calf)_joint': (-10.0, 10.0),
        **{f'joint{i + 1}': (ARM_LOWER[i], ARM_UPPER[i]) for i in range(6)},
    }


class Go2ActionLimitWrapper(RslRlVecEnvWrapper):
    def __init__(self, env, ramp_iterations=0, steps_per_iteration=24, start_iteration=0, freeze_ramp=False):
        super().__init__(env, clip_actions=None)
        if ramp_iterations < 0 or steps_per_iteration <= 0 or start_iteration < 0:
            raise ValueError('机械臂扩展迭代数和起始进度必须非负，步数必须为正')
        self.ramp_steps = ramp_iterations * steps_per_iteration
        self.step_count = start_iteration * steps_per_iteration
        self.freeze_ramp = freeze_ramp

    def action_fraction(self):
        return 1.0 if self.ramp_steps == 0 else min(1.0, self.step_count / self.ramp_steps)

    def step(self, actions):
        fraction = self.action_fraction()
        obs, reward, done, extras = super().step(limit_actions(actions, fraction))
        if not self.freeze_ramp:
            self.step_count += 1
        extras.setdefault('log', {})['ArmActionLimit/expanded_fraction'] = fraction
        return obs, reward, done, extras
