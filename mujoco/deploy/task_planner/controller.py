# Copyright (c) 2026, liujun-qirobotics.
# SPDX-License-Identifier: Apache-2.0

"""Named MuJoCo I/O and the existing 210 -> 18 TorchScript policy contract."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

import mujoco

from .geometry import blend_quaternion, mixed_to_world, nominal_pose, rotation

MODEL_JOINTS = [f"{leg}_{part}_joint" for leg in ("FL", "FR", "RL", "RR") for part in ("hip", "thigh", "calf")] + [
    f"joint{i}" for i in range(1, 7)
]
# Matches the established deploy script's observation remap and training action preserve_order.
POLICY_JOINTS = [f"{leg}_{part}_joint" for leg in ("FR", "FL", "RR", "RL") for part in ("hip", "thigh", "calf")] + [
    f"joint{i}" for i in range(1, 7)
]


@dataclass
class RobotState:
    base_position: np.ndarray
    base_quaternion: np.ndarray
    linear_velocity: np.ndarray  # world
    angular_velocity: np.ndarray  # world
    link_position: np.ndarray
    link_quaternion: np.ndarray
    ee_position: np.ndarray
    ee_quaternion: np.ndarray
    tcp_position: np.ndarray
    object_position: np.ndarray
    object_quaternion: np.ndarray
    object_velocity: np.ndarray
    contacts: tuple[bool, bool]
    door_angle: float
    object_supported: bool
    foot_contacts: tuple[bool, bool, bool, bool]  # FL, FR, RL, RR
    foot_clearance: np.ndarray  # sphere bottom above the flat floor, metres
    handle_position: np.ndarray
    handle_angle: float
    handle_contacts: tuple[bool, bool]
    handle_pivot: np.ndarray
    handle_axis: np.ndarray


class PolicyController:
    def __init__(self, model, data, policy_path, policy_cfg, scene_cfg):
        self.model, self.data, self.cfg = model, data, scene_cfg
        self.policy_path, self.policy_cfg = policy_path, policy_cfg
        if policy_cfg["num_actions"] != 18 or policy_cfg["num_hist"] != 3:
            raise ValueError("GO2-PIPER WBC requires 18 actions and 3 history frames")
        self.policy = torch.jit.load(str(policy_path), map_location="cpu").eval()
        self.qadr, self.vadr, self.act = self._indices(POLICY_JOINTS)
        order = [MODEL_JOINTS.index(n) for n in POLICY_JOINTS]
        self.default = np.asarray(policy_cfg["default_angles"], dtype=np.float32)[order]
        self.kp = np.asarray(policy_cfg["kps"], dtype=np.float32)[order]
        self.kd = np.asarray(policy_cfg["kds"], dtype=np.float32)[order]
        self.scale = np.asarray(policy_cfg["action_scale"], dtype=np.float32)[order]
        self.ang_scale, self.vel_scale = policy_cfg["base_ang_vel_scale"], policy_cfg["joint_vel_scale"]
        self.fq, self.fv, self.fa = self._indices(["finger_joint1", "finger_joint2"])
        self.base = model.body("base_link").id
        self.link = model.body(scene_cfg["link_body"]).id
        self.ee = model.body("end_effector").id
        self.tcp = model.site("grasp_tcp").id
        self.obj = model.body("pick_cylinder").id
        self.obj_geom = model.geom("pick_cylinder_geom").id
        self.finger_geoms = [model.geom(f"finger{i}_mesh").id for i in (1, 2)]
        self.feet = [model.geom(leg).id for leg in ("FL", "FR", "RL", "RR")]
        self.door_q = int(model.jnt_qposadr[model.joint("door_hinge").id])
        self.handle_joint = model.joint("door_handle_hinge").id
        self.handle_q = int(model.jnt_qposadr[self.handle_joint])
        self.handle_geom = model.geom("door_handle_front").id
        self.latch = model.equality("door_latch").id
        free = model.joint(int(model.body_jntadr[self.base])).id
        if model.jnt_type[free] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("base_link must have a free joint")
        self.base_q, self.base_v = int(model.jnt_qposadr[free]), int(model.jnt_dofadr[free])
        self.marker = int(model.body_mocapid[model.body("ee_target").id])
        self.history = [np.zeros((3, n), dtype=np.float32) for n in (3, 3, 18, 18, 18, 3, 7)]
        self.command = np.r_[np.zeros(3), nominal_pose(scene_cfg["home_pose"], scene_cfg["mount_z_offset"])]
        self.command_acceleration = np.zeros(3)
        self.action = np.zeros(18, dtype=np.float32)
        self.target = self.default.copy()
        self.finger_target = np.asarray(scene_cfg["gripper"]["initial"], dtype=float)
        self.finger_goal = self.finger_target.copy()
        self.last_contacts = (False, False)

    def _indices(self, names):
        joints = [self.model.joint(n).id for n in names]
        actuators = []
        for j, name in zip(joints, names):
            ids = np.flatnonzero(
                (self.model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT) & (self.model.actuator_trnid[:, 0] == j)
            )
            if len(ids) != 1:
                raise ValueError(f"Expected one joint motor for {name}")
            actuators.append(int(ids[0]))
        return self.model.jnt_qposadr[joints].copy(), self.model.jnt_dofadr[joints].copy(), np.array(actuators)

    def initialize(self, spawn):
        # MjData's original zero joint state, held toward config_wbc defaults by PD.
        self.data.qpos[self.qadr] = 0.0
        self.data.qpos[self.fq] = self.finger_target
        self.data.qpos[self.base_q : self.base_q + 3] = spawn[:3]
        from scipy.spatial.transform import Rotation

        from .geometry import quaternion

        self.data.qpos[self.base_q + 3 : self.base_q + 7] = quaternion(Rotation.from_euler("z", spawn[3]))
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.command[3:] = nominal_pose(self.cfg["home_pose"], self.cfg["mount_z_offset"])

    def state(self):
        d, m = self.data, self.model
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.base, velocity, 0)
        ov = np.zeros(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.obj, ov, 0)
        contacts, supported, foot_contacts, handle_contacts = [False, False], False, [False] * 4, [False, False]
        supports = {m.geom("floor").id, m.geom("pick_support").id, m.geom("place_support").id}
        for c in d.contact:
            pair = {int(c.geom1), int(c.geom2)}
            if c.dist <= 0.002:
                for i, foot in enumerate(self.feet):
                    foot_contacts[i] |= foot in pair
            if self.obj_geom in pair:
                for i, geom in enumerate(self.finger_geoms):
                    contacts[i] |= geom in pair
                supported |= bool(pair & supports)
            if self.handle_geom in pair:
                for i, geom in enumerate(self.finger_geoms):
                    handle_contacts[i] |= geom in pair and c.dist <= 0.002
        self.last_contacts = tuple(contacts)
        return RobotState(
            d.xpos[self.base].copy(),
            d.xquat[self.base].copy(),
            velocity[3:].copy(),
            velocity[:3].copy(),
            d.xpos[self.link].copy(),
            d.xquat[self.link].copy(),
            d.xpos[self.ee].copy(),
            d.xquat[self.ee].copy(),
            d.site_xpos[self.tcp].copy(),
            d.xpos[self.obj].copy(),
            d.xquat[self.obj].copy(),
            ov[3:].copy(),
            tuple(contacts),
            float(d.qpos[self.door_q]),
            supported,
            tuple(foot_contacts),
            d.geom_xpos[self.feet, 2] - m.geom_size[self.feet, 0],
            d.geom_xpos[self.handle_geom].copy(),
            float(d.qpos[self.handle_q]),
            tuple(handle_contacts),
            d.xanchor[self.handle_joint].copy(),
            d.xaxis[self.handle_joint].copy(),
        )

    def set_gripper(self, request):
        if request not in ("open", "close", "hold"):
            raise ValueError("Unknown gripper request")
        self.finger_goal = (
            self.data.qpos[self.fq].copy() if request == "hold" else np.array(self.cfg["gripper"][request], dtype=float)
        )

    def update(self, desired, dt, policy_elapsed, door_home=False):
        desired = np.asarray(desired, dtype=float)
        if desired.shape != (10,) or not np.isfinite(desired).all():
            raise ValueError("Policy command must contain ten finite values")
        target = np.clip(desired[:3], -np.asarray(self.cfg["velocity_limits"]), self.cfg["velocity_limits"])
        acceleration = np.asarray(self.cfg["acceleration_limits"])
        jerk = np.asarray(self.cfg.get("velocity_jerk_limits", [2.5, 2.5, 4.0]))
        error = target - self.command[:3]
        # Brake the acceleration before reaching the target, so changing setpoints
        # do not cause an instantaneous acceleration reversal or velocity overshoot.
        desired_acceleration = np.sign(error) * np.minimum(acceleration, np.sqrt(2 * jerk * np.abs(error)))
        self.command_acceleration += np.clip(
            desired_acceleration - self.command_acceleration, -jerk * dt, jerk * dt
        )
        change = self.command_acceleration * dt
        crossed = (error * (error - change) <= 0) & (np.abs(error) > 0)
        self.command[:3] += np.where(crossed, error, change)
        self.command_acceleration[crossed] = 0.0
        bounds = np.array(self.cfg["ee_position_limits"])
        target_xyz = np.clip(desired[3:6], bounds[:, 0], bounds[:, 1])
        delta = target_xyz - self.command[3:6]
        speed = self.cfg.get("door_home_speed_m_s", self.cfg["ee_speed_m_s"]) if door_home else self.cfg["ee_speed_m_s"]
        self.command[3:6] += delta * min(1.0, speed * dt / max(np.linalg.norm(delta), 1e-9))
        angle = np.linalg.norm((rotation(self.command[6:10]).inv() * rotation(desired[6:10])).as_rotvec())
        angular_speed = (
            self.cfg.get("door_home_angular_speed_rad_s", self.cfg["ee_angular_speed_rad_s"])
            if door_home
            else self.cfg["ee_angular_speed_rad_s"]
        )
        fraction = min(1.0, angular_speed * dt / max(angle, 1e-9))
        self.command[6:10] = blend_quaternion(self.command[6:10], desired[6:10], fraction)
        # Base free-joint rotational velocity is expressed in the body frame in MuJoCo.
        qw, qx, qy, qz = self.data.qpos[self.base_q + 3 : self.base_q + 7].astype(np.float32)
        two = np.float32(2.0)
        gravity = np.array(
            [two * (-qz * qx + qw * qy), -two * (qz * qy + qw * qx), np.float32(1.0) - two * (qw * qw + qz * qz)],
            dtype=np.float32,
        )
        chunks = [
            self.data.qvel[self.base_v + 3 : self.base_v + 6].astype(np.float32) * self.ang_scale,
            gravity,
            self.data.qpos[self.qadr].astype(np.float32) - self.default,
            self.data.qvel[self.vadr].astype(np.float32) * self.vel_scale,
            self.action,
            self.command[:3],
            self.command[3:],
        ]
        for history, values in zip(self.history, chunks):
            history[:-1] = history[1:]
            history[-1] = values
        obs = np.concatenate([h.ravel() for h in self.history]).clip(-100.0, 100.0)
        if policy_elapsed > 0.0:
            with torch.inference_mode():
                out = self.policy(torch.from_numpy(obs).reshape(1, -1)).numpy().reshape(-1)
            if out.shape != (18,) or not np.isfinite(out).all():
                raise RuntimeError("Policy returned invalid actions")
            self.action = np.clip(out, -20.0, 20.0)
        self.target = self.default + self.action * self.scale
        state = self.state()
        pos, q = mixed_to_world(self.command[3:], state.link_position, state.link_quaternion)
        self.data.mocap_pos[self.marker], self.data.mocap_quat[self.marker] = pos, q

    def apply_torques(self, dt):
        d, m = self.data, self.model
        tau = self.kp * (self.target - d.qpos[self.qadr]) - self.kd * d.qvel[self.vadr]
        d.ctrl[self.act] = np.clip(tau, m.actuator_ctrlrange[self.act, 0], m.actuator_ctrlrange[self.act, 1])
        gc = self.cfg["gripper"]
        self.finger_target += np.clip(
            self.finger_goal - self.finger_target, -gc["speed_m_s"] * dt, gc["speed_m_s"] * dt
        )
        ft = gc["kp"] * (self.finger_target - d.qpos[self.fq]) - gc["kd"] * d.qvel[self.fv]
        d.ctrl[self.fa] = np.clip(ft, -gc["max_effort"], gc["max_effort"])
