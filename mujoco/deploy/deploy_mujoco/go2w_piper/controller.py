# SPDX-License-Identifier: Apache-2.0
"""Named-joint MuJoCo adapter for Go2-W + Piper 234-observation WBC."""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml

MUJOCO_ROOT = Path(__file__).resolve().parents[3]
PROJECT_ROOT = MUJOCO_ROOT.parent
CONFIG = Path(__file__).resolve().parent / 'config_wbc.yaml'
LEG_ARM_JOINTS = [f'{leg}_{part}_joint' for leg in ('FR', 'FL', 'RR', 'RL')
                  for part in ('hip', 'thigh', 'calf')] + [f'joint{i}' for i in range(1, 7)]
WHEEL_JOINTS = [f'{leg}_foot_joint' for leg in ('FR', 'FL', 'RR', 'RL')]


def load_config(path=CONFIG, policy_override=None):
    path = Path(path).expanduser().resolve()
    cfg = yaml.safe_load(path.read_text())
    def resolve(value):
        value = value.replace('{PROJECT_ROOT_DIR}', str(PROJECT_ROOT)).replace('{CURRENT_ROOT_DIR}', str(MUJOCO_ROOT))
        item = Path(value).expanduser()
        return item.resolve() if item.is_absolute() else (path.parent / item).resolve()
    return cfg, resolve(cfg['xml_path']), resolve(str(policy_override or cfg['policy_path']))


class WBC:
    def __init__(self, model, data, cfg, policy_path):
        self.m, self.d, self.cfg = model, data, cfg
        if cfg['num_hist'] != 3 or cfg['num_actions'] != 22:
            raise ValueError('训练策略要求三帧历史和 22 维动作')
        self.policy = torch.jit.load(str(policy_path), map_location='cpu').eval()
        self.position_q, self.position_v, self.position_act = self._indices(LEG_ARM_JOINTS)
        self.wheel_q, self.wheel_v, self.wheel_act = self._indices(WHEEL_JOINTS)
        # These aliases keep the independently implemented helix driver concise.
        self.qadr, self.vadr = self.position_q, self.position_v
        self.default = np.asarray(cfg['default_angles'], dtype=np.float32)
        self.kp = np.asarray(cfg['kps'], dtype=float)
        self.kd = np.asarray(cfg['kds'], dtype=float)
        if self.default.shape != (18,) or self.kp.shape != (18,) or self.kd.shape != (18,):
            raise ValueError('腿臂默认角、kp、kd 必须各包含 18 个数值')
        self.target = self.default.copy()
        self.startup_target = np.asarray(cfg.get('startup_angles', self.default), dtype=np.float32).copy()
        if self.startup_target.shape != (18,) or not np.isfinite(self.startup_target).all():
            raise ValueError('startup_angles 必须包含 18 个有限关节角')
        if 'startup_angles' not in cfg:
            self.startup_target[16] = cfg.get('startup_joint5_rad', self.default[16])
        self.active_steps = 0
        self.wheel_target = np.zeros(4)
        self.action = np.zeros(22, dtype=np.float32)
        self.history = [np.zeros((3, n), dtype=np.float32) for n in (3, 3, 18, 22, 22, 3, 7)]
        self.link, self.ee, self.base = (model.body(n).id for n in ('Piper', 'end_effector', 'base_link'))
        j = int(model.body_jntadr[self.base])
        if j < 0 or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError('base_link 必须使用自由关节')
        self.base_q, self.base_v = int(model.jnt_qposadr[j]), int(model.jnt_dofadr[j])

    def _indices(self, names):
        joints = [self.m.joint(n).id for n in names]
        actuators = []
        for j, name in zip(joints, names):
            ids = np.flatnonzero((self.m.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
                                 & (self.m.actuator_trnid[:, 0] == j))
            if len(ids) != 1:
                raise ValueError(f'{name} 应有且仅有一个执行器')
            actuators.append(int(ids[0]))
        return self.m.jnt_qposadr[joints].copy(), self.m.jnt_dofadr[joints].copy(), np.asarray(actuators)

    def initialize(self):
        self.d.qpos[self.base_q:self.base_q + 7] = [*self.cfg['spawn_position'], 1, 0, 0, 0]
        self.d.qpos[self.position_q] = self.startup_target
        self.target = self.startup_target.copy()
        self.active_steps = 0
        self.d.qpos[self.wheel_q] = 0.0
        self.d.qvel[:] = 0.0
        mujoco.mj_forward(self.m, self.d)

    def torque(self):
        p = self.kp * (self.target - self.d.qpos[self.position_q]) - self.kd * self.d.qvel[self.position_v]
        w = self.cfg['wheel_kd'] * (self.wheel_target - self.d.qvel[self.wheel_v])
        self.d.ctrl[self.position_act] = p
        self.d.ctrl[self.wheel_act] = np.clip(w, -self.cfg['wheel_effort_limit'], self.cfg['wheel_effort_limit'])

    def update(self, command, active):
        command = np.asarray(command, dtype=np.float32)
        if command.shape != (10,) or not np.isfinite(command).all():
            raise ValueError('WBC 指令必须是 10 个有限值')
        d = self.d
        qw, qx, qy, qz = d.qpos[self.base_q + 3:self.base_q + 7]
        gravity = np.array([2*(-qz*qx + qw*qy), -2*(qz*qy + qw*qx),
                            1-2*(qw*qw + qz*qz)], dtype=np.float32)
        chunks = [d.qvel[self.base_v+3:self.base_v+6] * self.cfg['base_ang_vel_scale'], gravity,
                  d.qpos[self.position_q] - self.default,
                  np.r_[d.qvel[self.position_v], d.qvel[self.wheel_v]] * self.cfg['joint_vel_scale'],
                  self.action, command[:3], command[3:]]
        for hist, value in zip(self.history, chunks):
            hist[:-1] = hist[1:]
            hist[-1] = value
        obs = np.concatenate([h.ravel() for h in self.history]).astype(np.float32)
        if obs.shape != (234,) or not np.isfinite(obs).all():
            raise ValueError('策略观测必须是 234 个有限值')
        if active:
            with torch.inference_mode():
                action = self.policy(torch.from_numpy(obs).unsqueeze(0)).cpu().numpy().reshape(-1)
            if action.shape != (22,) or not np.isfinite(action).all():
                raise RuntimeError('策略输出必须是 22 个有限值')
            action_clip = self.cfg.get('policy_action_clip')
            self.action = np.clip(action, -action_clip, action_clip) if action_clip is not None else action
            if self.cfg.get('enable_expanded_arm_action_limits', False):
                lower = np.asarray(self.cfg['expanded_arm_action_lower'], dtype=np.float32)
                upper = np.asarray(self.cfg['expanded_arm_action_upper'], dtype=np.float32)
                if lower.shape != (6,) or upper.shape != (6,) or np.any(lower > upper):
                    raise ValueError('机械臂动作上下限必须各包含六个有效值')
                fraction = float(self.cfg.get('expanded_arm_limit_fraction', 1.0))
                if not 0.0 <= fraction <= 1.0:
                    raise ValueError('机械臂动作范围扩展比例必须在 0～1 之间')
                lower = -8.0 + (lower + 8.0) * fraction
                upper = 8.0 + (upper - 8.0) * fraction
                # 必须从未截断的网络输出取机械臂分量；腿和轮仍保持原有 ±8 限幅。
                self.action[12:18] = np.clip(action[12:18], lower, upper)
        policy_target = np.clip(self.default + self.action[:18] * self.cfg['position_action_scale'], -10.0, 10.0)
        if active:
            self.active_steps += 1
            blend_s = self.cfg.get('startup_blend_s', 0.0)
            control_dt = self.cfg['simulation_dt'] * self.cfg['control_decimation']
            blend = min(1.0, self.active_steps * control_dt / blend_s) if blend_s > 0 else 1.0
            self.target = (1.0 - blend) * self.startup_target + blend * policy_target
        else:
            self.active_steps = 0
            self.target = self.startup_target.copy()
        self.wheel_target = np.clip(self.action[18:] * self.cfg['wheel_action_scale'],
                                    -self.cfg['wheel_speed_limit'], self.cfg['wheel_speed_limit'])
