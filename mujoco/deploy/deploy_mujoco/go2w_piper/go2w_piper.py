#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run the trained Go2-W + Piper WBC on the flat MuJoCo scene with keyboard control."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from scipy.spatial.transform import Rotation

DEPLOY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DEPLOY))
from deploy_mujoco.go2w_piper.controller import CONFIG, WBC, load_config  # noqa: E402


def world_orientation_to_link(target_wxyz, link_wxyz):
    """水平姿态相对世界，偏航随底盘；将目标换算到当前 link0。"""
    target = Rotation.from_quat(np.asarray(target_wxyz)[[1, 2, 3, 0]])
    link = Rotation.from_quat(np.asarray(link_wxyz)[[1, 2, 3, 0]])
    heading = Rotation.from_euler('z', link.as_euler('xyz')[2])
    return (link.inv() * heading * target).as_quat()[[3, 0, 1, 2]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('config', nargs='?', default=str(CONFIG), help='部署 YAML 路径')
    p.add_argument('--policy', help='覆盖 YAML 中的 TorchScript 策略路径')
    p.add_argument('--duration', type=float, help='最大仿真时间（秒）')
    p.add_argument('--go2w-arm-limits', action='store_true', help='启用续训策略的 Piper 分关节动作范围')
    p.add_argument('--arm-ramp-fraction', type=float, help='扩展过渡期 checkpoint 的范围比例，0～1')
    args = p.parse_args()
    config_path = Path(args.config)
    if not config_path.is_file() and config_path.parent == Path('.'):
        config_path = CONFIG.parent / config_path
    cfg, scene_path, policy_path = load_config(config_path, args.policy)
    if args.go2w_arm_limits:
        cfg['enable_expanded_arm_action_limits'] = True
    if args.arm_ramp_fraction is not None:
        cfg['expanded_arm_limit_fraction'] = args.arm_ramp_fraction
    if not scene_path.is_file() or not policy_path.is_file():
        raise FileNotFoundError(f'场景或策略不存在: {scene_path}, {policy_path}')
    from deploy_mujoco.keyboard_controller import ArmConfig, KeyboardController, LegConfig, RPYConfig  # noqa: E402
    limits = cfg['manual_velocity_limits']
    bounds = cfg['ee_position_limits']
    kb = KeyboardController(
        leg_cfg=LegConfig(vel_x_max=limits[0], vel_y_max=limits[1], vel_yaw_max=limits[2], accel=cfg['manual_accel']),
        arm_cfg=ArmConfig(x_range=bounds[0], y_range=bounds[1], z_range=bounds[2],
                          mount_z_offset=cfg['mount_z_offset']),
        rpy_cfg=RPYConfig(roll_range=cfg['manual_rpy_offsets_deg'][0],
                          pitch_range=cfg['manual_rpy_offsets_deg'][1],
                          yaw_range=cfg['manual_rpy_offsets_deg'][2]),
        initial_position=cfg['manual_home_position'],
        auto_point_orientation=False,
    )
    kb.start_display(fps=10)
    try:
        model = mujoco.MjModel.from_xml_path(str(scene_path))
        model.opt.timestep = cfg['simulation_dt']
        data = mujoco.MjData(model)
        wbc = WBC(model, data, cfg, policy_path)
        wbc.initialize()
        duration = args.duration if args.duration is not None else cfg['simulation_duration']
        if duration <= 0:
            raise ValueError('duration 必须大于零')
        print(f'[scene] {scene_path}\n[policy] {policy_path}\n[control] 234 observations -> 22 actions')
        print('[keyboard] 按键松开后速度保持；按 R 将速度和末端目标复位，Esc 退出。')
        step = 0
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = wbc.base
            viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 3.0, -20, 120
            while viewer.is_running() and kb.running and data.time < duration:
                tick = time.monotonic()
                wbc.torque()
                mujoco.mj_step(model, data)
                step += 1
                if step % cfg['control_decimation'] == 0:
                    raw = kb.get_command()
                    command = np.r_[raw['velocity'], raw['pos']]
                    if cfg.get('manual_orientation_world', False):
                        command[6:10] = world_orientation_to_link(command[6:10], data.xquat[wbc.link])
                    wbc.update(command, data.time >= cfg['startup_s'])
                    viewer.sync()
                if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                    raise RuntimeError('仿真状态包含非有限值，已停止')
                remaining = model.opt.timestep - (time.monotonic() - tick)
                if remaining > 0:
                    time.sleep(remaining)
    finally:
        kb.close()


if __name__ == '__main__':
    main()
