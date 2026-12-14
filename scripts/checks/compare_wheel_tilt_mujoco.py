#!/usr/bin/env python3
"""记录 Go2-W 在 MuJoCo 中直行时的轮轴侧倾。"""
import argparse
import csv
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'mujoco/deploy'))
from deploy_mujoco.go2w_piper.controller import WBC, load_config
from deploy_mujoco.go2w_piper.go2w_piper import world_orientation_to_link

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--policy', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parents[2] /
                    'mujoco/deploy/deploy_mujoco/go2w_piper/config_wbc_wheel_level.yaml')
args = parser.parse_args()
cfg, scene, policy = load_config(args.config, args.policy.resolve())
args.output.parent.mkdir(parents=True, exist_ok=True)
with args.output.open('w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['speed_command', 'time_s', 'vx', 'vy', 'yaw_rate',
                     'FR_deg', 'FL_deg', 'RR_deg', 'RL_deg', 'yaw_deg',
                     'FR_x', 'FL_x', 'RR_x', 'RL_x',
                     'FR_hip', 'FL_hip', 'RR_hip', 'RL_hip',
                     'FR_thigh', 'FL_thigh', 'RR_thigh', 'RL_thigh',
                     'FR_calf', 'FL_calf', 'RR_calf', 'RL_calf'])
    for speed in (0.0, 0.3, 0.6):
        model = mujoco.MjModel.from_xml_path(str(scene))
        model.opt.timestep = cfg['simulation_dt']
        data = mujoco.MjData(model)
        wbc = WBC(model, data, cfg, policy)
        wbc.initialize()
        wheels = [model.joint(f'{leg}_foot_joint').id for leg in ('FR', 'FL', 'RR', 'RL')]
        feet = [model.body(f'{leg}_foot').id for leg in ('FR', 'FL', 'RR', 'RL')]
        joint_indices = [wbc.position_q[leg * 3 + part] for part in range(3) for leg in range(4)]
        step = 0
        while data.time < cfg['startup_s'] + 15:
            wbc.torque()
            mujoco.mj_step(model, data)
            step += 1
            if step % cfg['control_decimation']:
                continue
            elapsed = data.time - cfg['startup_s']
            quat = world_orientation_to_link([1, 0, 0, 0], data.xquat[wbc.link])
            wbc.update(np.r_[[speed if elapsed >= 0 else 0, 0, 0], [0.55, 0, 0.55], quat], elapsed >= 0)
            if elapsed < 0:
                continue
            tilt = np.degrees(np.arcsin(np.clip(data.xaxis[wheels, 2], -1, 1)))
            vel = data.xmat[wbc.base].reshape(3, 3).T @ data.qvel[wbc.base_v:wbc.base_v + 3]
            yaw_rate = data.qvel[wbc.base_v + 5]
            rot = data.xmat[wbc.base].reshape(3, 3)
            foot_x = ((data.xpos[feet] - data.xpos[wbc.base]) @ rot)[:, 0]
            yaw = np.degrees(np.arctan2(rot[1, 0], rot[0, 0]))
            writer.writerow([speed, elapsed, vel[0], vel[1], yaw_rate, *tilt, yaw, *foot_x,
                             *data.qpos[joint_indices]])
        print(f'MuJoCo 速度 {speed} 完成', flush=True)
