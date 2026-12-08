#!/usr/bin/env python3
# Copyright (c) 2026, liujun-qirobotics.
# SPDX-License-Identifier: Apache-2.0
"""Go2-Piper WBC helix benchmark on the original MuJoCo scene.

Reference: paper Eq. (44): x=x0-v*t, y=yc+r*cos(w*t+phase),
z=zc+r*sin(w*t+phase), w=2*pi/period. This evaluates the existing
policy, not the paper's MPC/online-learning methods.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/leggedmanip-matplotlib")
import numpy as np
import torch
import yaml

import mujoco

DEPLOY = Path(__file__).resolve().parents[1]
ROOT = DEPLOY.parents[1]
sys.path.insert(0, str(DEPLOY))
from task_planner.geometry import nominal_pose, rotation, world_to_mixed, yaw  # noqa: E402

CONFIG = DEPLOY / "deploy_mujoco/go2_piper/config_wbc.yaml"
REMAP = np.array([3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8])
POSITION_LIMITS = np.array([[0.40, 0.75], [-0.35, 0.35], [0.10, 0.80]])


def helix(t, origin, radius, period, speed, phase):
    t = np.asarray(t)
    a = 2 * np.pi * t / period + phase
    return np.stack(
        np.broadcast_arrays(origin[0] - speed * t, origin[1] + radius * np.cos(a), origin[2] + radius * np.sin(a)),
        axis=-1,
    )


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--headless", action="store_true", help="Run without a graphical viewer")
    p.add_argument("--duration", type=float, default=25.0, help="Tracking time in seconds (default: 25, five turns)")
    p.add_argument("--radius", type=float, default=0.15, help="Helix radius in metres (paper: 0.15)")
    p.add_argument("--period", type=float, default=5.0, help="Time per revolution in seconds (paper: 5)")
    p.add_argument("--speed", type=float, default=0.2, help="Positive magnitude of world -X speed in m/s (paper: 0.2)")
    p.add_argument("--phase", type=float, default=0.0, help="Initial phase in radians (paper does not specify)")
    p.add_argument("--center-x", type=float, default=0.55, help="Initial X center offset from the settled base, m")
    p.add_argument("--center-y", type=float, default=0.0, help="Y center offset from the settled base, m")
    p.add_argument("--center-z", type=float, default=0.50, help="Circle center world Z height, m")
    p.add_argument("--warmup", type=float, default=3.0, help="PD startup before policy begins, seconds")
    p.add_argument(
        "--prepare", type=float, default=5.0, help="Approach initial helix point before measurement, seconds"
    )
    p.add_argument("--physics-dt", type=float, default=0.002, help="Physics step in seconds (paper: 0.002)")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/helix_tracking", help="Output directory")
    p.add_argument("--no-realtime", action="store_true", help="Do not pace graphical simulation to real time")
    p.add_argument("--config", type=Path, default=CONFIG, help="Original Go2-Piper WBC YAML")
    p.add_argument("--policy", type=Path, help="Override the TorchScript policy path")
    return p


class WBC:
    def __init__(self, m, d, cfg, policy_path):
        self.m, self.d, self.cfg = m, d, cfg
        self.policy = torch.jit.load(str(policy_path), map_location="cpu").eval()
        names = [f"{leg}_{part}_joint" for leg in ("FL", "FR", "RL", "RR") for part in ("hip", "thigh", "calf")] + [
            f"joint{i}" for i in range(1, 7)
        ]
        joints = [m.joint(name).id for name in names]
        self.qadr, self.vadr = m.jnt_qposadr[joints], m.jnt_dofadr[joints]
        self.act = []
        for j in joints:
            matches = np.flatnonzero((m.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT) & (m.actuator_trnid[:, 0] == j))
            if len(matches) != 1:
                raise ValueError("Each robot joint must have exactly one joint actuator")
            self.act.append(int(matches[0]))
        self.default = np.asarray(cfg["default_angles"], dtype=np.float32)
        self.kp, self.kd = np.asarray(cfg["kps"]), np.asarray(cfg["kds"])
        self.scale = np.asarray(cfg["action_scale"], dtype=np.float32)
        self.target = self.default.copy()
        self.action = np.zeros(18, dtype=np.float32)
        self.history = [np.zeros((3, n), dtype=np.float32) for n in (3, 3, 18, 18, 18, 3, 7)]
        self.link = m.body("Piper").id
        self.ee = m.body("end_effector").id
        self.base = m.body("base_link").id
        j = int(m.body_jntadr[self.base])
        self.base_q, self.base_v = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])

    def torque(self):
        self.d.ctrl[self.act] = self.kp * (self.target - self.d.qpos[self.qadr]) - self.kd * self.d.qvel[self.vadr]

    def update(self, command, active):
        d = self.d
        q = d.qpos[self.base_q + 3 : self.base_q + 7]
        qw, qx, qy, qz = q
        gravity = np.array(
            [2 * (-qz * qx + qw * qy), -2 * (qz * qy + qw * qx), 1 - 2 * (qw * qw + qz * qz)], dtype=np.float32
        )
        order = np.r_[REMAP, np.arange(12, 18)]
        chunks = [
            d.qvel[self.base_v + 3 : self.base_v + 6] * self.cfg["base_ang_vel_scale"],
            gravity,
            (d.qpos[self.qadr] - self.default)[order],
            (d.qvel[self.vadr] * self.cfg["joint_vel_scale"])[order],
            self.action,
            command[:3],
            command[3:],
        ]
        for hist, chunk in zip(self.history, chunks):
            hist[:-1] = hist[1:]
            hist[-1] = chunk
        obs = np.concatenate([h.ravel() for h in self.history]).astype(np.float32)
        if active:
            with torch.inference_mode():
                self.action = self.policy(torch.from_numpy(obs).unsqueeze(0)).clamp(-20, 20).numpy()[0]
        self.target = self.default + self.action[order] * self.scale


def draw_line(scene, points, rgba, width, dashed=False):
    points = np.asarray(points)
    if len(points) < 2:
        return
    available = max(0, scene.maxgeom - scene.ngeom)
    stride = max(1, int(np.ceil((len(points) - 1) / max(available, 1))))
    for i in range(0, len(points) - stride, stride):
        if scene.ngeom >= scene.maxgeom:
            break
        if dashed and (i // stride) % 2:
            continue
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), rgba)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_LINE, width, points[i], points[i + stride])
        scene.ngeom += 1


def plot_results(out, rows, args, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a = np.asarray(rows)
    t, desired, actual = a[:, 0], a[:, 1:4], a[:, 4:7]
    err = actual - desired
    plt.rcParams.update(
        {"font.family": "serif", "font.size": 10, "axes.grid": True, "grid.alpha": 0.27, "figure.dpi": 150}
    )
    fig = plt.figure(figsize=(15, 5), layout="constrained")
    ax = fig.add_subplot(131, projection="3d")
    ax.plot(*desired.T, "k--", lw=1.3, label="Desired")
    ax.plot(*actual.T, color="#c62f30", lw=1.3, label="Go2-Piper WBC")
    ax.set(xlabel="World X [m]", ylabel="World Y [m]", zlabel="World Z [m]", title="3D trajectory")
    ax.legend(loc="best")
    for index, axis, title in ((132, 0, "X-Z projection"), (133, 1, "Y-Z projection (last revolution)")):
        ax = fig.add_subplot(index)
        selection = t >= max(t[0], t[-1] - args.period) if axis == 1 else np.ones(len(t), dtype=bool)
        ax.plot(desired[selection, axis], desired[selection, 2], "k--", lw=1.3, label="Desired")
        ax.plot(actual[selection, axis], actual[selection, 2], color="#c62f30", lw=1.3, label="Actual")
        ax.set(xlabel=f"World {'XY'[axis]} [m]", ylabel="World Z [m]", title=title)
        if axis == 1:
            ax.axis("equal")
        ax.legend()
    fig.savefig(out / "trajectory_projections.png", dpi=180)
    plt.close(fig)
    fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
    for i, label in enumerate("XYZ"):
        axs[0].plot(t, err[:, i], label=f"{label} error")
    axs[0].axhline(0, color="k", lw=0.7)
    axs[0].set(ylabel="Actual − desired [m]", title="Position tracking errors (world frame)")
    axs[0].legend(ncol=3)
    axs[1].plot(t, np.linalg.norm(err, axis=1), color="#c62f30", label="3D error norm")
    axs[1].set(ylabel="Position error [m]")
    axs[1].legend()
    axs[2].plot(t, np.linalg.norm(err[:, [0, 2]], axis=1), label="X-Z projected error")
    axs[2].plot(t, np.linalg.norm(err[:, [1, 2]], axis=1), label="Y-Z projected error")
    axs[2].set(xlabel="Tracking time [s]", ylabel="Projected error [m]")
    axs[2].legend()
    fig.savefig(out / "tracking_error.png", dpi=180)
    plt.close(fig)


def run(args):
    if (
        args.duration <= 0
        or args.period <= 0
        or args.radius <= 0
        or args.speed < 0
        or args.warmup <= 0
        or args.prepare <= 0
    ):
        raise ValueError("duration, period, radius, warmup and prepare must be positive; speed must be nonnegative")
    if args.physics_dt <= 0:
        raise ValueError("physics-dt must be positive")
    decimation = round(0.02 / args.physics_dt)
    if decimation < 1 or not np.isclose(decimation * args.physics_dt, 0.02):
        raise ValueError("physics-dt must divide 0.02 seconds exactly")
    cfg = yaml.safe_load(args.config.read_text())
    def resolve(p):
        return Path(p.replace("{CURRENT_ROOT_DIR}", str(DEPLOY.parent))).expanduser().resolve()
    model = mujoco.MjModel.from_xml_path(str(resolve(cfg["xml_path"])))
    model.opt.timestep = args.physics_dt
    data = mujoco.MjData(model)
    policy_path = args.policy.expanduser().resolve() if args.policy else resolve(cfg["policy_path"])
    controller = WBC(model, data, cfg, policy_path)
    # Fix heading along world +X so Eq. (44) has a reproducible world frame.
    data.qpos[controller.base_q : controller.base_q + 7] = [0, 0, 0.5, 1, 0, 0, 0]
    data.qpos[controller.qadr] = 0
    mujoco.mj_forward(model, data)
    duration = args.warmup + args.prepare + args.duration
    origin = base_start = None
    base_integral = np.zeros(2)
    desired_points = np.empty((0, 3))
    rows, actual_points = [], []
    command = np.r_[np.zeros(3), nominal_pose([0.5, 0, 0.4], 0.45)]
    target = command.copy()
    clipped_count = 0
    stopped_early = False
    if args.headless:
        context = nullcontext(None)
    else:
        from mujoco import viewer as mjviewer

        context = mjviewer.launch_passive(model, data)
    with context as viewer:
        if viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = controller.base
            viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 3.0, -20, 120
        step = 0
        while data.time < duration - 1e-9:
            if viewer and not viewer.is_running():
                stopped_early = True
                break
            start = time.monotonic()
            controller.torque()
            mujoco.mj_step(model, data)
            step += 1
            if step % decimation == 0:
                now = float(data.time)
                active = now >= args.warmup
                if active and origin is None:
                    base_start = data.xpos[controller.base].copy()
                    origin = np.array([base_start[0] + args.center_x, base_start[1] + args.center_y, args.center_z])
                    desired_points = helix(
                        np.linspace(0, args.duration, 501), origin, args.radius, args.period, args.speed, args.phase
                    )
                if active:
                    track_time = max(0.0, now - args.warmup - args.prepare)
                    in_track = now >= args.warmup + args.prepare
                    target_world = helix(track_time, origin, args.radius, args.period, args.speed, args.phase)
                    base = data.xpos[controller.base]
                    base_q = data.xquat[controller.base]
                    if in_track:
                        base_error = base_start[:2] + [-args.speed * track_time, 0.0] - base[:2]
                        base_integral = np.clip(base_integral + base_error * 0.02, -getattr(args, "integral_limit", 1.0), getattr(args, "integral_limit", 1.0))
                        world_velocity = np.r_[[-args.speed, 0.0] + getattr(args, "base_kp", 0.7) * base_error + getattr(args, "base_ki", 0.5) * base_integral, 0.0]
                        body_velocity = rotation(base_q).inv().apply(world_velocity)
                        target[:3] = np.clip(
                            [body_velocity[0], body_velocity[1], -getattr(args, "yaw_kp", 1.0) * yaw(base_q)],
                            -np.asarray(getattr(args, "velocity_limits", [0.8, 0.5, 0.8])),
                            np.asarray(getattr(args, "velocity_limits", [0.8, 0.5, 0.8])),
                        )
                    else:
                        target[:3] = 0
                    # WBC training uses local X/Y, world Z and link-local orientation.
                    linkpos, linkq = data.xpos[controller.link].copy(), data.xquat[controller.link].copy()
                    mixed = world_to_mixed(target_world, data.xquat[controller.ee], linkpos, linkq)
                    raw = mixed[:3].copy()
                    mixed[:3] = np.clip(raw, POSITION_LIMITS[:, 0], POSITION_LIMITS[:, 1])
                    # Match the original deployment's position-dependent orientation convention.
                    target[3:] = nominal_pose(mixed[:3], 0.45)
                    if in_track:
                        clipped = bool(np.any(np.abs(raw - mixed[:3]) > 1e-9))
                        clipped_count += int(clipped)
                        actual = data.xpos[controller.ee].copy()
                        actual_points.append(actual)
                        rows.append(
                            [track_time, *target_world, *actual, *base, *raw, *mixed[:3], *target[:3], int(clipped)]
                        )
                    # A gentle preparation transition; tracking uses the instantaneous reference.
                    blend = min(1.0, 0.02 / getattr(args, "prepare_smoothing", 0.5)) if not in_track else 1.0
                    command[:3] = target[:3]
                    command[3:6] += blend * (target[3:6] - command[3:6])
                    command[6:10] = target[6:10]
                controller.update(command, active)
                if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                    raise RuntimeError("Non-finite simulation state")
            if viewer and step % max(decimation, round(0.04 / args.physics_dt)) == 0:
                with viewer.lock():
                    viewer.user_scn.ngeom = 0
                    draw_line(
                        viewer.user_scn, desired_points, np.array([1.0, 0.8, 0.1, 1.0], dtype=np.float32), 3, True
                    )
                    draw_line(viewer.user_scn, actual_points, np.array([0.95, 0.1, 0.15, 1.0], dtype=np.float32), 3)
                viewer.sync()
            if viewer and not args.no_realtime:
                remaining = args.physics_dt - (time.monotonic() - start)
                if remaining > 0:
                    time.sleep(remaining)
    if not rows:
        raise RuntimeError("No tracking samples recorded; run longer and keep the viewer open")
    args.output.mkdir(parents=True, exist_ok=True)
    header = [
        "time_s",
        "desired_x_m",
        "desired_y_m",
        "desired_z_m",
        "actual_x_m",
        "actual_y_m",
        "actual_z_m",
        "base_x_m",
        "base_y_m",
        "base_z_m",
        "raw_local_x_m",
        "raw_local_y_m",
        "raw_world_z_m",
        "command_local_x_m",
        "command_local_y_m",
        "command_world_z_m",
        "command_vx_m_s",
        "command_vy_m_s",
        "command_yaw_rad_s",
        "position_clipped",
    ]
    with (args.output / "samples.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    arr = np.asarray(rows)
    err = arr[:, 4:7] - arr[:, 1:4]
    norm = np.linalg.norm(err, axis=1)
    summary = {
        "method": "Go2-Piper WBC policy + PI base reference feedback; not paper MPC",
        "reference": "x=x0-v*t; y=yc+r*cos(2*pi*t/T+phase); z=zc+r*sin(2*pi*t/T+phase)",
        "measured_point": "MuJoCo end_effector body origin (not finger TCP)",
        "scene": str(resolve(cfg["xml_path"])),
        "policy": str(policy_path),
        "origin_world_m": origin.tolist(),
        "radius_m": args.radius,
        "period_s": args.period,
        "speed_m_s": args.speed,
        "phase_rad": args.phase,
        "physics_dt_s": args.physics_dt,
        "policy_dt_s": 0.02,
        "tracking_duration_s": float(arr[-1, 0]),
        "samples": len(rows),
        "incomplete": stopped_early,
        "position_clipped_samples": clipped_count,
        "position_clipped_fraction": clipped_count / len(rows),
        "mean_position_error_m": float(np.mean(norm)),
        "rmse_position_error_m": float(np.sqrt(np.mean(norm**2))),
        "max_position_error_m": float(np.max(norm)),
        "axis_rmse_m": np.sqrt(np.mean(err**2, axis=0)).tolist(),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    plot_results(args.output, rows, args, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Outputs: {args.output.resolve()}")
    return 2 if stopped_early else 0


if __name__ == "__main__":
    sys.exit(run(args_parser().parse_args()))
