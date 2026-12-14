# SPDX-License-Identifier: Apache-2.0
"""可选的旧策略行为保持奖励，仅用于继续训练。"""
import torch
from .arm_action_limits import Go2WActionLimitWrapper, limit_actions


def mirror_leg_wheel(x):
    """FR/FL、RR/RL 对换；髋 roll 取反，pitch 与轮轴角速度保持符号。"""
    y = x.clone()
    index = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
    y[..., :12] = x[..., index]
    y[..., [0, 3, 6, 9]] *= -1
    if x.shape[-1] == 22:
        y[..., 18:22] = x[..., [19, 18, 21, 20]]
    return y


def mirror_policy_observations(obs, term_dims):
    """按每个观测项的三帧历史镜像；机械臂关节保留原值。"""
    sizes = {'base_ang_vel': 3, 'projected_gravity': 3, 'joint_pos': 18,
             'joint_vel': 22, 'actions': 22, 'velocity_commands': 3, 'pos_commands': 7}
    if set(term_dims) != set(sizes) or sum(term_dims.values()) != obs.shape[-1]:
        raise ValueError(f'不支持的策略观测布局: {term_dims}, shape={obs.shape}')
    result = obs.clone()
    start = 0
    for name, count in term_dims.items():
        dim = sizes[name]
        if count != 3 * dim:
            raise ValueError(f'{name} 的历史维度不匹配: {count}')
        source = obs[:, start:start + count].reshape(-1, 3, dim)
        target = result[:, start:start + count].reshape(-1, 3, dim)
        if name in ('joint_pos', 'joint_vel', 'actions'):
            target.copy_(mirror_leg_wheel(source))
        elif name == 'base_ang_vel':
            target[..., [0, 2]] *= -1
        elif name == 'projected_gravity':
            target[..., 1] *= -1
        elif name == 'velocity_commands':
            target[..., [1, 2]] *= -1
        elif name == 'pos_commands':
            # 相对 link0 的 Y 与四元数 x/z 分量左右反射；机械臂关节不镜像。
            target[..., [1, 4, 6]] *= -1
        start += count
    return result


def behavior_reference_mask(command, tolerance, pose=None):
    """仅常规末端目标下的站立和纯前后速度指令保持旧行为。"""
    keep = (command[:, 1].abs() <= tolerance) & (command[:, 2].abs() <= tolerance)
    if pose is not None:
        keep &= ((pose[:, 2] >= 0.35) & (pose[:, 2] <= 0.75) & (pose[:, 0] >= 0.45)
                 & (pose[:, 0] <= 0.70) & (pose[:, 1].abs() <= 0.30))
    return keep


class BehaviorReferenceWrapper(Go2WActionLimitWrapper):
    """在同一输入上比较采样动作与旧策略均值，不改变动作或冻结模型。"""

    def __init__(self, env, clip_actions, teacher_path, weight=0.05, command_tolerance=0.001,
                 mirror_weight=0.3, mirror_decay_iterations=20000, steps_per_iteration=24,
                 mirror_start_iteration=0, arm_enabled=False, arm_ramp_iterations=5000):
        super().__init__(env, clip_actions=clip_actions, arm_enabled=arm_enabled,
                         arm_ramp_iterations=arm_ramp_iterations, steps_per_iteration=steps_per_iteration,
                         arm_start_iteration=mirror_start_iteration)
        if weight < 0:
            raise ValueError('行为保持权重必须非负')
        self.teacher = torch.jit.load(teacher_path, map_location=self.device).eval()
        self.keep_weight = weight
        self.command_tolerance = command_tolerance
        self._previous_observations = None
        self.mirror_weight = mirror_weight
        self.mirror_decay_steps = max(1, mirror_decay_iterations * steps_per_iteration)
        self.mirror_step = max(0, mirror_start_iteration) * steps_per_iteration
        manager = self.unwrapped.observation_manager
        self.term_dims = {name: int(torch.tensor(dim).prod().item()) for name, dim in
                          zip(manager.active_terms['policy'], manager.group_obs_term_dim['policy'])}
        if mirror_weight < 0 or mirror_decay_iterations <= 0:
            raise ValueError('镜像保持权重必须非负，衰减迭代数必须为正')

    def get_observations(self):
        obs = super().get_observations()
        self._previous_observations = obs['policy'].clone()
        return obs

    def step(self, actions):
        if self._previous_observations is None:
            raise RuntimeError('行为保持需要先调用 get_observations')
        with torch.no_grad():
            command = self.unwrapped.command_manager.get_command('base_velocity')
            pose = self.unwrapped.command_manager.get_command('ee_pose')
            # 低位失败动作不再进入旧策略保持；只保护常规末端目标。
            keep = behavior_reference_mask(command, self.command_tolerance, pose)
            reference = self.teacher(self._previous_observations)
            if reference.shape != actions.shape:
                raise ValueError(f'参考策略动作形状 {reference.shape} 与当前动作 {actions.shape} 不一致')
            # 旧参考始终使用旧策略的 ±8 限幅；新动作使用当前实际限幅。
            reference = reference.clamp(-8.0, 8.0)
            compared_actions = limit_actions(actions, self.action_fraction())
            error = (compared_actions - reference).square().mean(dim=-1)
            keep_penalty = self.keep_weight * self.unwrapped.step_dt * error * keep
            # 仅对可靠的中等负 Y 指令和居中机械臂目标施加参考，不镜像机械臂动作。
            mirror_gate = ((command[:, 1] <= -0.25) & (command[:, 0].abs() <= 0.05)
                           & (command[:, 2].abs() <= 0.05) & (pose[:, 1].abs() <= 0.12)
                           & (pose[:, 0] >= 0.40) & (pose[:, 0] <= 0.70)
                           & (pose[:, 2] >= 0.35) & (pose[:, 2] <= 0.75))
            mirror_error = torch.zeros_like(error)
            if self.mirror_weight > 0 and mirror_gate.any():
                mirrored_obs = mirror_policy_observations(self._previous_observations[mirror_gate], self.term_dims)
                mirrored_action = mirror_leg_wheel(self.teacher(mirrored_obs))
                indices = list(range(12)) + list(range(18, 22))
                diff = compared_actions[mirror_gate][:, indices] - mirrored_action[:, indices]
                mirror_error[mirror_gate] = diff.square().clamp(max=4.0).mean(dim=-1)
            # 平滑衰减但保留 10%，避免长训练中无限制锁定参考动作。
            strength = self.mirror_weight * (0.1 + 0.9 * max(0.0, 1.0 - self.mirror_step / self.mirror_decay_steps))
            mirror_penalty = strength * self.unwrapped.step_dt * mirror_error
            penalty = keep_penalty + mirror_penalty
            self.mirror_step += 1
        obs, reward, done, extras = super().step(actions)
        self._previous_observations = obs['policy'].clone()
        # 保持项使用采样动作，因此包含探索噪声；只改变训练奖励，不改变策略输出。
        reward = reward - penalty
        log = extras.setdefault('log', {})
        log['BehaviorReference/gated_fraction'] = keep.float().mean()
        log['BehaviorReference/action_mse'] = (error * keep).sum() / keep.sum().clamp_min(1)
        log['BehaviorReference/penalty_per_second'] = keep_penalty.mean() / self.unwrapped.step_dt
        log['MirrorReference/gated_fraction'] = mirror_gate.float().mean()
        log['MirrorReference/action_mse_clipped'] = mirror_error.sum() / mirror_gate.sum().clamp_min(1)
        log['MirrorReference/weight'] = strength
        log['MirrorReference/penalty_per_second'] = mirror_penalty.mean() / self.unwrapped.step_dt
        return obs, reward, done, extras
