"""用部署策略在平地测量站立、直行时的机身姿态与后轮前后错位。"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'mujoco/deploy'))
from deploy_mujoco.go2w_piper.controller import WBC, load_config
from deploy_mujoco.go2w_piper.go2w_piper import world_orientation_to_link


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', type=Path, help='待评估的 TorchScript 策略')
    parser.add_argument('--position', type=float, nargs=3, help='末端目标（米），默认读取键盘初始目标')
    args = parser.parse_args()
    cfg, scene, policy = load_config(policy_override=args.policy.resolve() if args.policy else None)
    model = mujoco.MjModel.from_xml_path(str(scene))
    model.opt.timestep = cfg['simulation_dt']
    data = mujoco.MjData(model)
    wbc = WBC(model, data, cfg, policy)
    wbc.initialize()
    position = args.position or cfg['manual_home_position']
    print(f'策略 {policy}\n末端目标 {position}')
    rear_right, rear_left = (model.body(n).id for n in ('RR_foot', 'RL_foot'))
    phases = {'站立': [], '直行': []}
    step = 0
    while data.time < cfg['startup_s'] + 12:
        wbc.torque()
        mujoco.mj_step(model, data)
        step += 1
        if step % cfg['control_decimation']:
            continue
        elapsed = data.time - cfg['startup_s']
        speed = 0.0 if elapsed < 5 else 0.3
        quat = [1, 0, 0, 0]
        if cfg['manual_orientation_world']:
            quat = world_orientation_to_link(quat, data.xquat[wbc.link])
        wbc.update(np.r_[[speed, 0, 0], position, quat], elapsed >= 0)
        if 2 <= elapsed < 5 or elapsed >= 8:
            rot = data.xmat[wbc.base].reshape(3, 3)
            pitch = Rotation.from_matrix(rot).as_euler('xyz', degrees=True)[1]
            ee_pitch = Rotation.from_matrix(data.xmat[wbc.ee].reshape(3, 3)).as_euler('xyz', degrees=True)[1]
            delta = rot.T @ (data.xpos[rear_right] - data.xpos[rear_left])
            velocity = rot.T @ data.qvel[wbc.base_v:wbc.base_v + 3]
            phases['直行' if speed else '站立'].append([velocity[0], pitch, ee_pitch, 100 * abs(delta[0])])
    for name, samples in phases.items():
        vx, pitch, ee_pitch, dx = np.mean(samples, axis=0)
        print(f'{name} 均值 vx={vx:.2f} m/s，机身 Pitch={pitch:.2f}°，'
              f'末端 Pitch={ee_pitch:.2f}°，两后轮 |ΔX|={dx:.2f} cm')


if __name__ == '__main__':
    main()
