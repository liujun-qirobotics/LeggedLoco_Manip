# Copyright (c) 2026, liujun-qirobotics.
# SPDX-License-Identifier: Apache-2.0

"""MuJoCo physics loop, command arbitration, reporting and optional desktop UI."""

from __future__ import annotations

import argparse
import json
import threading
import time
from contextlib import contextmanager, nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

import mujoco

from .controller import PolicyController
from .planner import TaskPlanner

MUJOCO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = MUJOCO_ROOT.parent
CONFIG_DIR = MUJOCO_ROOT / "deploy/deploy_mujoco/go2_piper"


def load_configuration(path):
    path = Path(path).expanduser()
    if not path.exists() and path.parent == Path("."):
        path = CONFIG_DIR / path
    path = path.resolve()
    with path.open() as stream:
        cfg = yaml.safe_load(stream)
    with (path.parent / cfg["policy_config"]).open() as stream:
        policy = yaml.safe_load(stream)

    def resolved(value):
        p = Path(value.replace("{CURRENT_ROOT_DIR}", str(MUJOCO_ROOT))).expanduser()
        return p.resolve() if p.is_absolute() else (path.parent / p).resolve()

    for key in ("startup_s", "simulation_duration"):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    for key in ("door_home_speed_m_s", "door_home_angular_speed_rad_s"):
        if key in cfg and (not np.isfinite(cfg[key]) or cfg[key] <= 0):
            raise ValueError(f"{key} must be finite and positive")
    for key in ("velocity_limits", "acceleration_limits"):
        values = np.asarray(cfg[key])
        if values.shape != (3,) or not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f"{key} must contain three positive finite values")
    bounds = np.asarray(cfg["ee_position_limits"])
    if bounds.shape != (3, 2) or not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("ee_position_limits must contain three valid intervals")
    for name, points in cfg["routes"].items():
        if not points or not points[-1].get("stop", True):
            raise ValueError(f"Route {name} must end with a stopping waypoint")
        for point in points:
            if not np.isfinite([point["x"], point["y"], point["yaw"]]).all():
                raise ValueError(f"Invalid waypoint in {name}")
    return cfg, policy, resolved(cfg["scene_path"]), resolved(policy["policy_path"])


def build_parser():
    parser = argparse.ArgumentParser(description="Go2-Piper multitask room and Mission Control")
    parser.add_argument("config", nargs="?", type=Path, default=CONFIG_DIR / "config_scene.yaml")
    parser.add_argument("--headless", action="store_true", help="Run without display or keyboard dependencies")
    parser.add_argument("--no-panel", action="store_true", help="Show the MuJoCo viewer only")
    parser.add_argument("--duration", type=float, help="Maximum simulated seconds")
    parser.add_argument("--task", choices=TaskPlanner.TASKS, help="Start automatically after policy settles")
    parser.add_argument("--spawn", help="Initial location: start/ramp/gravel/pick/door/place")
    parser.add_argument("--realtime", action="store_true", help="Pace headless simulation to real time")
    parser.add_argument("--keep-running", action="store_true", help="Keep headless simulation after task finishes")
    parser.add_argument("--report", type=Path, help="JSON result path; defaults to outputs/missions/<timestamp>.json")
    parser.add_argument("--panel-preview", type=Path, help="Save a screenshot of the desktop panel and exit")
    return parser


class DeploymentSession:
    """One physics scene and its command owner, independent of GUI lifecycle."""

    def __init__(self, args):
        self.cfg, self.pcfg, self.xml, self.policy_path = load_configuration(args.config)
        self.spawn = args.spawn or self.cfg["spawn"]
        self.cfg["spawn"] = self.spawn
        self.duration = self.cfg["simulation_duration"] if args.duration is None else args.duration
        if not np.isfinite(self.duration) or self.duration <= 0:
            raise ValueError("duration must be finite and positive")
        self.model = mujoco.MjModel.from_xml_path(str(self.xml))
        self.model.opt.timestep = float(self.pcfg["simulation_dt"])
        self.data = mujoco.MjData(self.model)
        self.dt = float(self.model.opt.timestep)
        self.decimation = int(self.pcfg["control_decimation"])
        self.control_dt = self.dt * self.decimation
        self.records, self.timeline = [], []
        self.last_transition = None
        self.wall_start = time.monotonic()
        self.reset(self.spawn)
        self.pending_task = args.task

    @property
    def ready(self):
        return self.data.time > self.cfg["startup_s"]

    def reset(self, spawn):
        if spawn not in self.cfg["spawns"]:
            raise ValueError(f"Unknown spawn {spawn}; choose {', '.join(self.cfg['spawns'])}")
        self.spawn = spawn
        mujoco.mj_resetData(self.model, self.data)
        self.controller = PolicyController(self.model, self.data, self.policy_path, self.pcfg, self.cfg)
        self.controller.initialize(self.cfg["spawns"][spawn])
        self.planner = TaskPlanner(self.cfg)
        self.mode = "manual"
        self.manual = self.controller.command.copy()
        self.pending_task, self.task_started, self.step = None, False, 0
        self.timeline.append(dict(time=0.0, phase="RESET", message=spawn))

    def start_task(self, task):
        if not self.ready:
            raise ValueError("Wait for policy startup to finish")
        if self.mode != "auto":
            raise ValueError("Select AUTO before running a task")
        self.planner.start(task, self.controller.state(), self.controller.command)
        self.task_started = True
        self.pending_task = None

    def set_mode(self, mode):
        if mode not in ("manual", "auto"):
            raise ValueError("Unknown control mode")
        self.planner.stop(self.controller.command)
        self.manual = self.planner.command.copy()
        self.pending_task = None
        self.mode = mode
        self.planner.phase = "AUTO_IDLE" if mode == "auto" else "MANUAL"
        self.planner._event("Auto ready: select and run a task" if mode == "auto" else "Manual control")

    def apply_speed_profile(self, profile, values):
        values = np.asarray(values, dtype=float)
        if (
            values.shape != (3,)
            or not np.isfinite(values).all()
            or np.any(values <= 0.0)
            or np.any(values > np.asarray(self.cfg["velocity_limits"]) + 1e-9)
        ):
            raise ValueError(f"Speed caps must be positive and <= {self.cfg['velocity_limits']}")
        if profile == "manual":
            self.cfg["manual_velocity_limits"] = values.tolist()
        elif profile in self.cfg["navigation"]["speed_profiles"]:
            self.cfg["navigation"]["speed_profiles"][profile] = values.tolist()
        else:
            raise ValueError("Unknown speed profile")
        self.planner._event(f"Applied {profile} speed caps: {values.tolist()}")

    def record(self, state):
        p = self.planner
        transition = (p.phase, p.step.name if p.step else "")
        if transition != self.last_transition:
            self.last_transition = transition
            self.timeline.append(
                dict(
                    time=round(float(self.data.time), 3),
                    phase=p.phase,
                    message=p.message,
                    door_angle=state.door_angle,
                    handle_angle=state.handle_angle,
                )
            )
            print(f"[{self.data.time:7.2f}s] {p.phase}: {p.message}")
        if self.step % 20 == 0:
            self.records.append(
                dict(
                    time=round(float(self.data.time), 3),
                    base=state.base_position.tolist(),
                    object=state.object_position.tolist(),
                    command=self.controller.command.tolist(),
                    ee=state.ee_position.tolist(),
                    tcp=state.tcp_position.tolist(),
                    ee_quaternion=state.ee_quaternion.tolist(),
                    position_error=p.position_error,
                    orientation_error=p.yaw_error,
                    contacts=state.contacts,
                    handle_position=state.handle_position.tolist(),
                    handle_contacts=state.handle_contacts,
                    handle_angle=state.handle_angle,
                    mode=self.mode,
                    foot_contacts=state.foot_contacts,
                    foot_clearance=state.foot_clearance.tolist(),
                    door_angle=state.door_angle,
                    phase=p.phase,
                    step=p.step.name if p.step else None,
                )
            )

    def save_report(self, path, error):
        p, state = self.planner, self.controller.state()
        report = dict(
            task=p.task,
            phase=p.phase,
            message=p.message,
            completed=p.phase == "COMPLETE",
            progress=p.progress,
            error=error,
            sim_time=float(self.data.time),
            wall_time=time.monotonic() - self.wall_start,
            scene=str(self.xml),
            policy=str(self.policy_path),
            spawn=self.spawn,
            carrying=p.carrying,
            base_position=state.base_position.tolist(),
            object_position=state.object_position.tolist(),
            ee_position=state.ee_position.tolist(),
            tcp_position=state.tcp_position.tolist(),
            foot_contacts=state.foot_contacts,
            foot_clearance=state.foot_clearance.tolist(),
            door_angle=state.door_angle,
            timeline=self.timeline,
            samples=self.records,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(f"[result] {p.phase}  progress={p.progress:.0%}  sim={self.data.time:.2f}s\n[report] {path}")


def consume_panel_requests(panel, session):
    """All mutations happen here on the physics thread; UI callbacks only queue requests."""
    while panel.requests:
        request, value = panel.requests.popleft()
        try:
            if request == "stop":
                session.set_mode("manual")
                panel.sync_manual(session.manual, session.controller.state().link_position[2])
            elif request == "mode":
                session.set_mode(value)
                panel.keys.clear()
                panel.sync_manual(session.manual, session.cfg["mount_z_offset"])
            elif request == "speed":
                session.apply_speed_profile(value["profile"], value["limits"])
                if value["profile"] == "manual":
                    panel.refresh_manual_limits()
            elif request == "reset":
                if session.planner.active or session.planner.carrying:
                    raise ValueError("Stop and release the object before resetting the scene")
                session.reset(value)
                panel.sync_manual(session.manual, session.controller.state().link_position[2])
            elif request == "task":
                session.start_task(value)
                panel.keys.clear()
            elif request == "gripper":
                if session.mode != "manual":
                    raise ValueError("Select MANUAL before controlling fingers")
                session.controller.set_gripper(value)
                if value == "open":
                    session.planner.carrying = False
        except ValueError as exc:
            session.planner._event(str(exc))


def run_loop(session, args, panel, viewer):
    s = session
    while s.data.time < s.duration and (viewer is None or viewer.is_running()) and (panel is None or panel.alive):
        wall_step = time.monotonic()
        s.controller.apply_torques(s.dt)
        mujoco.mj_step(s.model, s.data)
        if not s.planner.active and s.data.qpos[s.controller.handle_q] >= 0.30:
            s.data.eq_active[s.controller.latch] = 0
        s.step += 1
        if not np.isfinite(s.data.qpos).all() or not np.isfinite(s.data.qvel).all():
            raise RuntimeError("Simulation became non-finite")
        if s.step % s.decimation == 0:
            if panel:
                panel.pump()
                if not panel.alive:
                    break
                consume_panel_requests(panel, s)
            state = s.controller.state()
            if s.ready and s.pending_task:
                s.mode = "auto"
                s.start_task(s.pending_task)
            if s.planner.active:
                turning_handle = bool(s.planner.step and s.planner.step.kind == "handle_turn")
                desired = s.planner.tick(state, s.control_dt)
                if turning_handle and s.planner.step is None and s.planner.phase != "FAILED":
                    s.data.eq_active[s.controller.latch] = 0
                if s.planner.gripper_request:
                    s.controller.set_gripper(s.planner.gripper_request)
                    s.planner.gripper_request = None
                if not s.planner.active:
                    s.manual = desired.copy()
                    if panel:
                        panel.sync_manual(s.manual, state.link_position[2])
            else:
                desired = panel.manual_command(state) if panel and s.ready and s.mode == "manual" else s.manual
            door_home = bool(s.planner.step and s.planner.step.kind == "door_home")
            s.controller.update(desired, s.control_dt, s.data.time - s.cfg["startup_s"], door_home=door_home)
            s.record(state)
            if panel and s.step % 20 == 0:
                panel.update(state, s.planner, float(s.data.time), s.ready, s.controller.command, s.mode)
            if args.headless and s.task_started and not s.planner.active and not args.keep_running:
                break
        if viewer and s.step % s.decimation == 0:
            viewer.sync()
        if not args.headless or args.realtime:
            remaining = s.dt - (time.monotonic() - wall_step)
            if remaining > 0:
                time.sleep(remaining)


def preview_panel(panel, session, path):
    from PIL import ImageGrab

    panel.root.attributes("-topmost", True)
    panel.root.lift()
    panel.pump()
    panel.update(session.controller.state(), session.planner, 0.0, False, session.controller.command)
    deadline = time.monotonic() + 0.8
    while time.monotonic() < deadline:
        panel.pump()
        time.sleep(0.02)
    x, y = panel.root.winfo_rootx(), panel.root.winfo_rooty()
    path.parent.mkdir(parents=True, exist_ok=True)
    ImageGrab.grab(bbox=(x, y, x + panel.root.winfo_width(), y + panel.root.winfo_height())).save(path)
    panel.close()
    print(f"Panel preview: {path}")


@contextmanager
def passive_viewer(model, data):
    """Wait for nonblocking viewer shutdown before GLFW's process-exit cleanup."""
    from mujoco import viewer as mj_viewer

    existing_threads = set(threading.enumerate())
    handle = mj_viewer.launch_passive(model, data)
    render_threads = set(threading.enumerate()) - existing_threads
    try:
        yield handle
    finally:
        handle.close()
        for thread in render_threads:
            thread.join(timeout=3.0)


def run(args):
    session = DeploymentSession(args)
    panel = None
    if args.panel_preview or (not args.headless and not args.no_panel):
        from .panel import MissionPanel

        panel = MissionPanel(session.cfg)
    if args.panel_preview:
        preview_panel(panel, session, args.panel_preview)
        return 0
    viewer_context = nullcontext(None)
    if not args.headless:
        viewer_context = passive_viewer(session.model, session.data)
    print(f"[scene] {session.xml}\n[policy] {session.policy_path}\n[control] 210 observations -> 18 actions")
    error = None
    try:
        with viewer_context as viewer:
            if viewer:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = session.controller.base
                viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 3.5, -25.0, 125.0
            run_loop(session, args, panel, viewer)
    except KeyboardInterrupt:
        session.planner.stop(session.controller.command, "Interrupted from terminal")
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        session.planner.stop(session.controller.command, error, failed=True)
        print(f"[error] {error}")
    finally:
        if panel and panel.alive:
            panel.close()
        if session.task_started and session.planner.active:
            error = error or "Simulation ended before task completion"
        if session.pending_task:
            error = error or "Simulation ended before task startup"
        path = args.report or PROJECT_ROOT / "outputs/missions" / f"{datetime.now():%Y%m%d_%H%M%S}.json"
        session.save_report(path, error)
    return 2 if error or session.planner.phase == "FAILED" else 0


def main():
    args = build_parser().parse_args()
    try:
        return run(args)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        print(f"[configuration] {exc}")
        return 2
