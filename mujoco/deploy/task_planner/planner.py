# Copyright (c) 2026, liujun-qirobotics.
# SPDX-License-Identifier: Apache-2.0

"""World-coordinate tasks; no neural-network or UI dependencies and no arm freeze.

Route-following design follows UNIFP_DEPLOY's Z1 v5 scene planner. This adapter
uses LeggedManip Lab's mixed Cartesian WBC commands instead of UniFP spheres.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import (
    blend_quaternion,
    mixed_to_world,
    nominal_pose,
    quaternion,
    rotate_pose_about_axis,
    rotation,
    world_to_mixed,
    wrap,
    yaw,
)


@dataclass
class Step:
    kind: str
    name: str
    value: object = None
    route: str = ""


class TaskPlanner:
    TASKS = ("flat", "ramp", "gravel", "approach", "pregrasp", "pick", "place", "transfer", "door", "mission", "home")

    def __init__(self, cfg):
        self.cfg, self.nav, self.manip = cfg, cfg["navigation"], cfg["manipulation"]
        self.phase, self.task, self.message = "MANUAL", "", "Ready for manual control"
        self.pending = deque()
        self.step = None
        self.command = None
        self.elapsed = self.stable = self.lost_contact = 0.0
        self.carrying = False
        self.object_offset = None
        self.progress = 0.0
        self.position_error = self.yaw_error = None
        self.events = deque(maxlen=80)
        self.gripper_request = None
        self.total_steps = self.finished_steps = 0
        self._start_pose = self._goal_pose = None
        self._grasp_height = 0.0

    @property
    def active(self):
        return self.step is not None or bool(self.pending)

    def _event(self, message):
        self.message = message
        self.events.append(message)

    def stop(self, command, message="Task stopped; velocity ramps to zero", failed=False):
        self.command = np.array(command, dtype=float).copy()
        self.command[:3] = 0.0
        self.pending.clear()
        self.step = None
        self.phase = "FAILED" if failed else "MANUAL"
        self._event(message)

    def _route(self, name):
        return [Step("nav", point["name"], dict(point), name) for point in self.cfg["routes"][name]]

    def _dock(self, target, state, name="dock", heading=None):
        heading = (
            (
                yaw(state.base_quaternion)
                if np.linalg.norm(target[:2] - state.base_position[:2]) < 0.1
                else np.arctan2(*(target[:2] - state.base_position[:2])[::-1])
            )
            if heading is None
            else heading
        )
        position = target[:2] - self.manip["standoff_m"] * np.array([np.cos(heading), np.sin(heading)])
        return Step(
            "nav",
            name,
            dict(
                x=float(position[0]),
                y=float(position[1]),
                yaw=float(heading),
                tolerance=self.manip["docking_tolerance_m"],
            ),
        )

    def _pick_steps(self):
        return [
            Step("dock_object", "Approach object"),
            Step("grip", "Open fingers", "open"),
            Step("ee", "Pregrasp", "pregrasp"),
            Step("ee", "Grasp pose", "grasp"),
            Step("grip", "Close fingers", "close"),
            Step("ee", "Lift object", "lift"),
            Step("verify_lift", "Verify physical grasp"),
            Step("ee", "Retract arm for carrying", "carry_retract"),
        ]

    def _home_steps(self):
        target = dict(self.cfg["routes"]["home"][-1])
        travel = dict(target, name="home_return", stop=False, heading_mode="travel")
        return [Step("nav", "home_return", travel, "home"), Step("nav", "home_align", target, "home")]

    def _place_steps(self):
        return [
            Step("dock_place", "Approach place table"),
            Step("ee", "Lower onto table", "place"),
            Step("grip", "Release object", "open"),
            Step("verify_place", "Verify placement"),
            Step("ee", "Retract from table", "retract"),
        ]

    def _door_steps(self):
        return [
            Step("dock_door", "Approach door handle"),
            Step("grip", "Open fingers", "open"),
            Step("ee", "Door pregrasp", "door_pregrasp"),
            Step("ee", "Roll -45 degrees", "door_roll_pregrasp"),
            Step("ee", "Door handle", "door_grasp"),
            Step("grip", "Hold door handle", "door_close"),
            Step("handle_turn", "Track handle hinge arc"),
            Step("door_arc", "Swing door"),
            Step("grip", "Release handle", "open"),
            Step("ee", "Retract from door", "door_retract"),
            Step("door_home", "Return arm to default"),
        ]

    def start(self, name, state, command):
        if self.active:
            raise ValueError("Stop the current task before starting another")
        if name not in self.TASKS:
            raise ValueError(f"Unknown task: {name}")
        if name in ("pick", "pregrasp", "transfer", "door", "mission") and self.carrying:
            raise ValueError("Place or release the carried object first")
        if name == "place" and not self.carrying:
            raise ValueError("A verified grasp is required before placement")
        if name == "flat":
            first = self.cfg["routes"][name][0]
            if np.linalg.norm(state.base_position[:2] - [first["x"], first["y"]]) > self.nav["max_start_distance_m"]:
                raise ValueError("Move closer to the flat route start or use Reset scene")
        self.task, self.phase = name, "AUTO"
        self.command = np.array(command, dtype=float).copy()
        self.command[:3] = 0.0
        if name == "home":
            steps = self._home_steps()
        elif name in self.cfg["routes"]:
            steps = self._route(name)
        elif name == "approach":
            steps = [Step("dock_object", "Approach object")]
        elif name == "pregrasp":
            steps = self._pick_steps()[:3]
        elif name == "pick":
            steps = self._pick_steps()
        elif name == "place":
            steps = self._place_steps()
        elif name == "transfer":
            steps = self._pick_steps() + self._route("return") + self._place_steps()
        elif name == "door":
            steps = self._door_steps()
        else:
            steps = (
                self._route("ramp")
                + self._door_steps()
                + self._route("gravel")
                + self._pick_steps()
                + self._route("return")
                + self._place_steps()
                + self._home_steps()
            )
        self.pending = deque(steps)
        self.total_steps, self.finished_steps, self.progress = len(steps), 0, 0.0
        self.lost_contact = 0.0
        self._event(f"Started {name}; direct waypoint tracking, no obstacle avoidance")

    def _handle_position(self, angle):
        door = self.cfg["door"]
        offset = np.asarray(door["handle_offset"])
        xy = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) @ offset[:2]
        return np.r_[np.asarray(door["hinge"]) + xy, offset[2]]

    def _begin(self, state):
        self.step = self.pending.popleft()
        step = self.step
        self.elapsed = self.stable = 0.0
        self._settling = False
        self.position_error = self.yaw_error = None
        if step.kind == "dock_object":
            self.step = self._dock(state.object_position, state)
        elif step.kind == "dock_place":
            self.step = self._dock(np.array([0.0, 3.5, 0.44]), state, heading=np.pi / 2)
            # The wider destination table needs more chassis/foot clearance.
            self.step.value["y"] = 3.5 - self.manip["place_standoff_m"]
            self.step.value["tolerance"] = self.manip["place_docking_tolerance_m"]
        elif step.kind == "dock_door":
            self.step = self._dock(state.handle_position, state, heading=0.0)
            self.step.value["x"] = float(state.handle_position[0] - 0.48)
            # Align with the measured handle, leaving room inside the XY command limits.
            self.step.value["y"] = float(state.handle_position[1] - 0.04)
        elif step.kind == "grip":
            self.gripper_request = "close" if step.value == "door_close" else step.value
            self._grasp_height = float(state.object_position[2]) if step.value == "close" else self._grasp_height
            if step.value == "open" and self.carrying:
                self.carrying = False
        elif step.kind == "ee":
            self.ee_bias = np.zeros(3)
            self._start_pose = mixed_to_world(self.command[3:], state.link_position, state.link_quaternion)
            self._goal_pose = self._ee_goal(step.value, state)
            if step.value in ("retract", "carry_retract"):
                local = world_to_mixed(*self._goal_pose, state.link_position, state.link_quaternion)
                local[0] = max(local[0], self.cfg["ee_position_limits"][0][0] + 0.02)
                self._goal_pose = mixed_to_world(local, state.link_position, state.link_quaternion)
            self._require_reachable(self._goal_pose, state)
        elif step.kind == "door_arc":
            self.door_start = state.door_angle
            self.door_orientation = state.ee_quaternion.copy()
            self.door_start_tcp = state.tcp_position.copy()
            self.door_progress = 0.0
        elif step.kind == "handle_turn":
            if not all(state.handle_contacts):
                raise ValueError("Both fingers must contact the handle before turning")
            self.turn_start_angle = state.handle_angle
            self.turn_start_tcp = state.tcp_position.copy()
            self.turn_start_quaternion = state.ee_quaternion.copy()
            self.turn_start_pivot = state.handle_pivot.copy()
            self.turn_start_axis = state.handle_axis.copy()
            self.turn_contact_lost = 0.0
            self.turn_trajectory_time = 0.0
            previous_reference, _ = mixed_to_world(self.command[3:], state.link_position, state.link_quaternion)
            bound = self.manip["max_feedback_bias_m"]
            self.ee_bias = np.clip(previous_reference - state.ee_position, -bound, bound)
        self.phase = self.step.kind.upper()
        if self.step.kind == "nav":
            target = self.step.value
            if target.get("heading_mode") == "travel":
                delta = np.array([target["x"], target["y"]]) - state.base_position[:2]
                target["yaw"] = (
                    float(np.arctan2(delta[1], delta[0])) if np.linalg.norm(delta) > 0.1 else yaw(state.base_quaternion)
                )
            distance = np.linalg.norm(state.base_position[:2] - [target["x"], target["y"]])
            self.step_timeout = max(
                self.nav["waypoint_timeout_s"], 1.5 * distance / self.nav["minimum_expected_speed_m_s"] + 15.0
            )
        if (
            self.step.route == "gravel"
            and self.step.name == "gravel_entry"
            and self.nav["speed_profiles"]["gravel"][2] < 0.45
        ):
            self._event(f"gravel_entry: yaw cap raised to {min(0.45, self.cfg['velocity_limits'][2]):.2f} rad/s")
        else:
            self._event(self.step.name)

    def _horizontal(self, state):
        return quaternion(Rotation.from_euler("z", yaw(state.base_quaternion)))

    def _ee_goal(self, mode, state):
        q = self._horizontal(state)
        tcp = state.object_position.copy()
        forward = rotation(q).apply([1.0, 0.0, 0.0])
        if mode == "carry_retract":
            return state.ee_position - 0.06 * forward, state.ee_quaternion.copy()
        if mode == "door_retract":
            # After crossing the doorway the handle can be outside lateral reach;
            # retract from the actual hand, not from the distant lever.
            return state.ee_position - 0.04 * forward, state.ee_quaternion.copy()
        if mode in ("door_pregrasp", "door_roll_pregrasp", "door_grasp"):
            tcp = state.handle_position.copy()
            if mode in ("door_pregrasp", "door_roll_pregrasp"):
                tcp -= forward * 0.05
            roll = -np.pi / 4 if mode in ("door_roll_pregrasp", "door_grasp") else 0.0
            q = quaternion(rotation(q) * Rotation.from_euler("x", roll))
        elif mode == "pregrasp":
            tcp -= forward * self.manip["approach_m"]
        elif mode == "lift":
            tcp = state.tcp_position + np.array([0.0, 0.0, self.manip["lift_m"]])
            q = state.ee_quaternion
        elif mode == "place":
            tcp = np.array(self.manip["place_target_xyz"]) - rotation(q).apply(self.object_offset)
        elif mode == "retract":
            tcp = state.tcp_position - forward * 0.10 + np.array([0.0, 0.0, 0.10])
        return tcp - rotation(q).apply(self.cfg["tcp_in_ee_m"]), q

    def _require_reachable(self, pose, state):
        cmd = world_to_mixed(*pose, state.link_position, state.link_quaternion)
        limits = np.asarray(self.cfg["ee_position_limits"])
        if np.any(cmd[:3] < limits[:, 0] - 1e-3) or np.any(cmd[:3] > limits[:, 1] + 1e-3):
            raise ValueError(f"EE target outside WBC command range: {np.round(cmd[:3], 3)}; adjust docking or target")
        cmd[:3] = np.clip(cmd[:3], limits[:, 0], limits[:, 1])
        return cmd

    def _finish(self):
        self.finished_steps += 1
        self.progress = self.finished_steps / self.total_steps
        self.step = None
        if not self.pending:
            self.phase = "COMPLETE"
            self.command[:3] = 0.0
            self._event(f"{self.task} complete" + ("; holding object" if self.carrying else ""))

    def _navigate(self, state, dt):
        point = self.step.value
        terrain_route = self.step.route in ("flat", "ramp", "gravel")
        profile = self.step.route if terrain_route else ("carry" if self.carrying else "flat")
        limits = np.asarray(self.nav["speed_profiles"][profile])
        if self.carrying and terrain_route:
            limits = np.minimum(limits, self.nav["speed_profiles"]["carry"])
        if self.step.route == "gravel" and point["name"] == "gravel_entry":
            # This policy barely turns in place at 0.3 rad/s. Apply a minimum
            # entry-alignment cap while still respecting the global policy limit.
            limits = limits.copy()
            limits[2] = min(max(limits[2], 0.45), self.cfg["velocity_limits"][2])
        error = np.array([point["x"], point["y"]]) - state.base_position[:2]
        distance = float(np.linalg.norm(error))
        heading = yaw(state.base_quaternion)
        tolerance = point.get("tolerance", self.nav["position_tolerance_m"])
        yaw_tolerance = self.nav["yaw_tolerance_rad"]
        # Face long approaches; close to the point, honor the configured final heading.
        target_yaw = (
            np.arctan2(error[1], error[0])
            if distance > 0.8 and point.get("heading_mode") != "travel"
            else point["yaw"]
        )
        ye = wrap(target_yaw - heading)
        self.position_error, self.yaw_error = distance, wrap(point["yaw"] - heading)
        # Once inside the goal, let the policy decelerate without repeatedly restarting
        # its gait on millimetre-scale crossings of the arrival boundary.
        arrival_tolerance = tolerance + (min(0.05, tolerance * 0.3) if self._settling else 0.0)
        if not point.get("stop", True) and distance < arrival_tolerance:
            # Preserve the current command while switching to the next waypoint.
            self._finish()
            return
        if distance < arrival_tolerance and abs(self.yaw_error) < yaw_tolerance:
            self._settling = True
            self.command[:3] = 0.0
            settled = (
                np.linalg.norm(state.linear_velocity[:2]) < self.nav["settle_speed_m_s"]
                and np.linalg.norm(state.angular_velocity) < self.nav["settle_yaw_rate_rad_s"]
            )
            self.stable = self.stable + dt if settled else 0.0
            if self.stable >= self.nav["settle_s"]:
                self._finish()
        else:
            self._settling = False
            self.stable = 0.0
            # For a pass-through point, steer toward the next point as well, so
            # proportional speed does not collapse before the waypoint boundary.
            if not point.get("stop", True) and self.pending and self.pending[0].kind == "nav":
                following = self.pending[0].value
                next_error = np.array([following["x"], following["y"]]) - state.base_position[:2]
                if np.dot(error, next_error) > 0:
                    error = next_error
            c, s = np.cos(heading), np.sin(heading)
            ex, ey = np.array([[c, s], [-s, c]]) @ error
            direction = max(0.0, np.cos(min(abs(ye), np.pi / 2)))
            self.command[:3] = np.clip(
                [0.8 * ex * direction, 0.8 * ey * direction, 1.2 * ye],
                -limits,
                limits,
            )
            minimum = self.nav["carrying_minimum_command"] if self.carrying else self.nav["minimum_moving_command"]
            # A position P-controller otherwise decays into this policy's standing region.
            for i, e in enumerate((ex, ey)):
                if abs(e) > tolerance * 0.65 and direction > 0.7:
                    self.command[i] = np.sign(e) * max(abs(self.command[i]), minimum[i])
            if abs(ye) > self.nav["yaw_tolerance_rad"]:
                yaw_minimum = minimum[2]
                if self.step.route == "gravel" and point["name"] == "gravel_entry":
                    # This policy responds slowly to weak in-place turning commands.
                    # Keep within the selected profile's cap, including when it is lower.
                    yaw_minimum = max(yaw_minimum, min(0.45, limits[2]))
                self.command[2] = np.sign(ye) * max(abs(self.command[2]), yaw_minimum)
            self.command[:3] = np.clip(self.command[:3], -limits, limits)
        corridor = self.cfg.get("corridors", {}).get(self.step.route if self.step else "")
        if corridor and self.finished_steps > 0:
            axis = 0 if corridor["axis"] == "x" else 1
            if corridor["start"] <= state.base_position[axis] <= corridor["end"]:
                if abs(state.base_position[1 - axis] - corridor["center"]) > corridor["max_deviation"]:
                    raise ValueError("Robot left the configured terrain corridor")

    def _tick_ee(self, state, dt):
        self.command[:3] = 0.0
        if self.step.value == "door_grasp":
            # Contact may swing the door while approaching: track the moving handle.
            self._goal_pose = self._ee_goal(self.step.value, state)
            desired_local = world_to_mixed(*self._goal_pose, state.link_position, state.link_quaternion)
            # The base can slide backwards when the hand meets the handle.
            # Follow it before the goal leaves the arm's forward workspace.
            if desired_local[0] > 0.62:
                self.command[0] = 0.32
        u = min(1.0, self.elapsed / self.manip["trajectory_s"])
        smooth = u**3 * (10.0 - 15.0 * u + 6.0 * u * u)
        start, goal = self._start_pose, self._goal_pose
        # Close the physical EE loop around the policy's steady-state bias.
        # This changes only its Cartesian command, never joint actions or physics.
        if u >= 1.0:
            self.ee_bias = np.clip(
                self.ee_bias + (goal[0] - state.ee_position) * self.manip["feedback_gain_s_inv"] * dt,
                -self.manip["max_feedback_bias_m"],
                self.manip["max_feedback_bias_m"],
            )
        pose = (start[0] + (goal[0] - start[0]) * smooth, blend_quaternion(start[1], goal[1], smooth))
        pose = (pose[0] + self.ee_bias, pose[1])
        if self.step.value == "door_grasp":
            mixed = world_to_mixed(*pose, state.link_position, state.link_quaternion)
            limits = np.asarray(self.cfg["ee_position_limits"])
            mixed[:3] = np.clip(mixed[:3], limits[:, 0], limits[:, 1])
            self.command[3:] = mixed
        else:
            self.command[3:] = self._require_reachable(pose, state)
        self.position_error = float(np.linalg.norm(state.ee_position - goal[0]))
        self.yaw_error = float(np.linalg.norm((rotation(state.ee_quaternion).inv() * rotation(goal[1])).as_rotvec()))
        good = (
            u >= 1.0
            and self.position_error
            < self.manip["grasp_tolerance_m" if self.step.value in ("grasp", "door_grasp") else "position_tolerance_m"]
            and self.yaw_error < self.manip["orientation_tolerance_rad"]
            and np.linalg.norm(state.linear_velocity[:2]) < self.nav["settle_speed_m_s"]
        )
        if self.step.value == "door_grasp":
            # A finger touching the lever is the approach endpoint; closing
            # the gripper must still establish two-sided physical contact.
            good = (
                u >= 1.0
                and any(state.handle_contacts)
                and self.position_error < 0.06
                and self.yaw_error < self.manip["orientation_tolerance_rad"]
            )
        self.stable = self.stable + dt if good else 0.0
        if self.stable >= self.manip["settle_s"]:
            self._finish()

    def _tick_handle_turn(self, state, dt):
        """Track the grasped TCP and orientation around the handle spindle."""
        self.command[:3] = 0.0
        self.turn_contact_lost = 0.0 if any(state.handle_contacts) else self.turn_contact_lost + dt
        # Allow a short grip-settling transient while holding the spindle pose.
        if self.turn_contact_lost > 1.5:
            raise ValueError("Lost handle contact while turning")
        # The model handle is limited to 45 degrees. This is a physical spindle
        # angle, not the 90 degree wrist-roll change used by the old planner.
        total_angle = max(0.0, 0.65 - self.turn_start_angle)
        if any(state.handle_contacts):
            self.turn_trajectory_time += dt
        u = min(1.0, self.turn_trajectory_time / 6.0)
        progress = u**3 * (10.0 - 15.0 * u + 6.0 * u * u)
        tcp, q = rotate_pose_about_axis(
            self.turn_start_tcp,
            self.turn_start_quaternion,
            self.turn_start_pivot,
            self.turn_start_axis,
            total_angle * progress,
        )
        goal = tcp - rotation(q).apply(self.cfg["tcp_in_ee_m"])
        # Tracking compensation is bounded; it does not redefine the spindle or
        # the geometric TCP trajectory and is reset for every turn.
        self.ee_bias = np.clip(
            self.ee_bias + (goal - state.ee_position) * self.manip["feedback_gain_s_inv"] * dt,
            -self.manip["max_feedback_bias_m"],
            self.manip["max_feedback_bias_m"],
        )
        mixed = world_to_mixed(goal + self.ee_bias, q, state.link_position, state.link_quaternion)
        limits = np.asarray(self.cfg["ee_position_limits"])
        if np.any(mixed[:3] < limits[:, 0] - 0.03) or np.any(mixed[:3] > limits[:, 1] + 0.03):
            raise ValueError("Handle arc exceeds WBC position workspace")
        mixed[:3] = np.clip(mixed[:3], limits[:, 0], limits[:, 1])
        self.command[3:] = mixed
        self.position_error = float(np.linalg.norm(tcp - state.tcp_position))
        self.yaw_error = float(np.linalg.norm((rotation(state.ee_quaternion).inv() * rotation(q)).as_rotvec()))
        good = (
            u >= 1.0
            and state.handle_angle >= 0.30
            and all(state.handle_contacts)
            and self.position_error < 0.06
            and self.yaw_error < self.manip["orientation_tolerance_rad"]
            and np.linalg.norm(state.linear_velocity[:2]) < self.nav["settle_speed_m_s"]
        )
        self.stable = self.stable + dt if good else 0.0
        if self.stable >= self.manip["settle_s"]:
            self._finish()

    def tick(self, state, dt):
        if not self.active:
            return self.command
        try:
            values = np.r_[
                state.base_position,
                state.base_quaternion,
                state.ee_position,
                state.object_position,
                state.linear_velocity,
                state.angular_velocity,
            ]
            if not np.isfinite(values).all():
                raise ValueError("Non-finite simulation state")
            tilt = rotation(state.base_quaternion).as_euler("xyz")[:2]
            if np.max(np.abs(tilt)) > self.nav["max_tilt_rad"] or state.base_position[2] < self.nav["min_height_m"]:
                raise ValueError("Base posture outside task limits")
            if self.carrying:
                self.lost_contact = 0.0 if all(state.contacts) else self.lost_contact + dt
                relative = rotation(state.ee_quaternion).inv().apply(state.object_position - state.tcp_position)
                if (
                    self.lost_contact > self.manip["contact_loss_s"]
                    or np.linalg.norm(relative - self.object_offset) > self.manip["max_slip_m"]
                ):
                    self.carrying = False
                    raise ValueError("Carried object lost finger contact or slipped")
            if self.step is None:
                self._begin(state)
            self.elapsed += dt
            kind = self.step.kind
            timeout = self.step_timeout if kind == "nav" else self.manip["timeout_s"]
            if self.elapsed > timeout:
                raise ValueError(f"{self.step.name} timed out")
            if kind == "nav":
                self._navigate(state, dt)
            elif kind == "ee":
                self._tick_ee(state, dt)
            elif kind == "handle_turn":
                self._tick_handle_turn(state, dt)
            elif kind == "grip":
                self.command[:3] = 0.0
                if self.step.value in ("close", "door_close"):
                    contacts = state.handle_contacts if self.step.value == "door_close" else state.contacts
                    self.stable = self.stable + dt if all(contacts) else 0.0
                    if self.stable > 0.25:
                        self._finish()
                elif self.elapsed > 2.0:
                    self._finish()
            elif kind == "verify_lift":
                lifted = state.object_position[2] - self._grasp_height > self.manip["min_lift_m"]
                good = all(state.contacts) and lifted and not state.object_supported
                self.stable = self.stable + dt if good else 0.0
                if self.stable >= self.manip["verify_s"]:
                    self.carrying = True
                    self.object_offset = (
                        rotation(state.ee_quaternion).inv().apply(state.object_position - state.tcp_position)
                    )
                    self._finish()
            elif kind == "verify_place":
                good = (
                    state.object_supported
                    and np.linalg.norm(state.object_position[:2] - self.manip["place_target_xyz"][:2]) < 0.10
                    and abs(state.object_position[2] - 0.44) < 0.025
                    and np.linalg.norm(state.object_velocity) < 0.035
                )
                self.stable = self.stable + dt if good else 0.0
                if self.stable >= self.manip["verify_s"]:
                    self._finish()
            elif kind == "door_arc":
                # Advance the handle reference only as the real door follows it.
                self.door_progress = min(1.0, self.door_progress + dt / self.cfg["door"]["arc_duration_s"])
                nominal = self.door_start + self.door_progress * (
                    self.cfg["door"]["opening_angle_rad"] - self.door_start
                )
                angle = max(nominal, state.door_angle - 0.10)
                door_pivot = np.r_[self.cfg["door"]["hinge"], 0.0]
                tcp, q = rotate_pose_about_axis(
                    self.door_start_tcp, self.door_orientation, door_pivot, [0.0, 0.0, 1.0], angle - self.door_start
                )
                ee_goal = tcp - rotation(q).apply(self.cfg["tcp_in_ee_m"])
                self.ee_bias = np.clip(
                    self.ee_bias + (ee_goal - state.ee_position) * self.manip["feedback_gain_s_inv"] * dt,
                    -self.manip["max_feedback_bias_m"],
                    self.manip["max_feedback_bias_m"],
                )
                goal = ee_goal + self.ee_bias
                # Reposition the base along the handle arc to keep the arm in its workspace.
                heading = angle
                dock = tcp[:2] - self.manip["standoff_m"] * np.array([np.cos(heading), np.sin(heading)])
                # Keep the chassis toward the opening, away from the latch-side post.
                dock -= self.cfg["door"]["dock_lateral_m"] * np.array([-np.sin(heading), np.cos(heading)])
                delta = rotation(state.base_quaternion).inv().apply(np.r_[dock - state.base_position[:2], 0.0])
                self.command[:3] = np.clip(
                    [0.32 + delta[0], -0.12 + delta[1], -0.18 + wrap(heading - yaw(state.base_quaternion))],
                    [-0.4, -0.3, -0.4],
                    [0.45, 0.15, 0.3],
                )
                for i in (0, 1):
                    if abs(delta[i]) > self.manip["docking_tolerance_m"]:
                        self.command[i] = np.sign(delta[i]) * max(
                            abs(self.command[i]), self.nav["minimum_moving_command"][i]
                        )
                if abs(self.command[2]) > self.nav["yaw_tolerance_rad"]:
                    self.command[2] = np.sign(self.command[2]) * max(
                        abs(self.command[2]), self.nav["minimum_moving_command"][2]
                    )
                mixed = world_to_mixed(goal, q, state.link_position, state.link_quaternion)
                limits = np.asarray(self.cfg["ee_position_limits"])
                # The base catches up while the EE reference stays inside trained position bounds.
                mixed[:3] = np.clip(mixed[:3], limits[:, 0], limits[:, 1])
                self.command[3:] = mixed
                if state.door_angle <= -1.10 and state.base_position[0] > self.cfg["door"]["hinge"][0] + 0.20:
                    self.command[:3] = 0.0
                    self._finish()
            elif kind == "door_home":
                self.command[:3] = 0.0
                target = nominal_pose(self.cfg["home_pose"], self.cfg["mount_z_offset"])
                self.command[3:] = target
                actual = world_to_mixed(
                    state.ee_position, state.ee_quaternion, state.link_position, state.link_quaternion
                )
                pos_error = np.linalg.norm(actual[:3] - target[:3])
                rot_error = np.linalg.norm((rotation(actual[3:]).inv() * rotation(target[3:])).as_rotvec())
                self.stable = self.stable + dt if pos_error < 0.04 and rot_error < 0.35 else 0.0
                if self.stable >= self.manip["settle_s"]:
                    self._finish()
        except (ValueError, np.linalg.LinAlgError) as exc:
            self.stop(self.command, str(exc), failed=True)
        return self.command.copy()
