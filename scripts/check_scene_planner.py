# Copyright (c) 2026, liujun-qirobotics.
# SPDX-License-Identifier: Apache-2.0

"""Regression checks for coordinate conversion, named I/O, and physical task completion.

Run from the repository root after sourcing activate_leggedmanip.sh.
"""

import sys
import unittest
from collections import deque
from copy import deepcopy
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mujoco/deploy"))

from task_planner.controller import POLICY_JOINTS, PolicyController
from task_planner.geometry import (
    mixed_to_world,
    nominal_pose,
    quaternion,
    rotate_pose_about_axis,
    rotation,
    world_to_mixed,
)
from task_planner.panel import MissionPanel
from task_planner.planner import Step, TaskPlanner
from task_planner.runtime import CONFIG_DIR, DeploymentSession, build_parser, consume_panel_requests, load_configuration


class ScenePlannerChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg, cls.policy_cfg, cls.xml, cls.policy = load_configuration(CONFIG_DIR / "config_scene.yaml")

    def setUp(self):
        self.model = mujoco.MjModel.from_xml_path(str(self.xml))
        self.data = mujoco.MjData(self.model)
        self.controller = PolicyController(self.model, self.data, self.policy, self.policy_cfg, self.cfg)
        self.controller.initialize(self.cfg["spawns"]["start"])

    def test_mixed_pose_round_trip_with_roll_pitch_and_yaw(self):
        rng = np.random.default_rng(42)
        for _ in range(40):
            link = rng.normal(size=3)
            link_q = quaternion(Rotation.from_euler("xyz", [*rng.uniform(-0.5, 0.5, 2), rng.uniform(-3.0, 3.0)]))
            xyz = rng.normal(size=3)
            q = quaternion(Rotation.random(random_state=rng))
            command = world_to_mixed(xyz, q, link, link_q)
            p2, q2 = mixed_to_world(command, link, link_q)
            np.testing.assert_allclose(xyz, p2, atol=1e-10)
            np.testing.assert_allclose(rotation(q).as_matrix(), rotation(q2).as_matrix(), atol=1e-10)

    def test_dynamic_objects_do_not_change_policy_joint_io(self):
        c, d, m = self.controller, self.data, self.model
        before = d.qpos[c.qadr].copy()
        oj = m.joint("pick_cylinder_free").id
        d.qpos[m.jnt_qposadr[oj] : m.jnt_qposadr[oj] + 3] = [2.0, 3.0, 0.5]
        d.qpos[c.door_q] = -0.8
        mujoco.mj_forward(m, d)
        np.testing.assert_array_equal(before, d.qpos[c.qadr])
        self.assertEqual(len(c.qadr), 18)
        self.assertEqual(m.nu, 20)
        c.target = before + np.linspace(-0.02, 0.02, 18)
        c.apply_torques(0.005)
        expected = c.kp * (c.target - before)
        np.testing.assert_allclose(d.ctrl[c.act], expected)
        for joint, actuator in zip(POLICY_JOINTS, c.act):
            self.assertEqual(m.joint(int(m.actuator_trnid[actuator, 0])).name, joint)
        c.update(c.command.copy(), 0.02, 1.0)
        self.assertEqual(sum(h.size for h in c.history), 210)
        self.assertTrue(np.isfinite(c.action).all())

    def test_stop_preserves_arm_reference_and_cancels_route(self):
        c = self.controller
        p = TaskPlanner(self.cfg)
        p.start("flat", c.state(), c.command)
        p.stop(c.command)
        self.assertFalse(p.active)
        np.testing.assert_array_equal(p.command[:3], [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(p.command[3:], c.command[3:])

    def test_no_verified_grasp_without_contacts_and_lift(self):
        p = TaskPlanner(self.cfg)
        p.command = self.controller.command.copy()
        p.step = Step("verify_lift", "Verify physical grasp")
        p.total_steps = 1
        state = self.controller.state()
        p._grasp_height = state.object_position[2]
        for _ in range(60):
            p.tick(state, 0.02)
        self.assertNotEqual(p.phase, "COMPLETE")
        self.assertFalse(p.carrying)
        with self.assertRaises(ValueError):
            TaskPlanner(self.cfg).start("place", state, self.controller.command)

    def test_invalid_command_does_not_reach_motors(self):
        c = self.controller
        target = c.target.copy()
        with self.assertRaises(ValueError):
            c.update(np.full(10, np.nan), 0.02, 1.0)
        np.testing.assert_array_equal(target, c.target)

    def test_door_release_returns_directly_home_from_lateral_limit(self):
        p, c = TaskPlanner(self.cfg), self.controller
        steps = p._door_steps()
        release = next(i for i, step in enumerate(steps) if step.name == "Release handle")
        self.assertEqual(steps[release + 1].kind, "door_home")
        p.command = c.command.copy()
        p.command[4] = self.cfg["ee_position_limits"][1][1]
        p.pending = deque([steps[release + 1], Step("nav", "next", {"x": 0, "y": 0, "yaw": 0})])
        p.total_steps = 2
        result = p.tick(c.state(), 0.02)
        self.assertEqual(p.phase, "DOOR_HOME")
        np.testing.assert_allclose(result[3:], nominal_pose(self.cfg["home_pose"], self.cfg["mount_z_offset"]))
        c.command[4] = self.cfg["ee_position_limits"][1][1]
        before = c.command[4]
        c.update(result, 0.02, 1.0, door_home=True)
        self.assertAlmostEqual(before - c.command[4], self.cfg["door_home_speed_m_s"] * 0.02)

    def test_door_handle_presses_down_and_springs_back(self):
        model, data = self.model, self.data
        joint = model.joint("door_handle_hinge").id
        pos, vel = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
        geom = model.geom("door_handle_front").id
        mujoco.mj_forward(model, data)
        height = data.geom_xpos[geom, 2]
        for _ in range(300):
            data.qfrc_applied[vel] = 0.08
            mujoco.mj_step(model, data)
        self.assertGreater(data.qpos[pos], 0.1)
        self.assertLess(data.geom_xpos[geom, 2], height)
        data.qfrc_applied[vel] = 0.0
        for _ in range(1500):
            mujoco.mj_step(model, data)
        self.assertLess(abs(data.qpos[pos]), 0.05)

    def test_door_leaf_does_not_collide_with_its_own_hinge_jamb(self):
        model, data = self.model, self.data
        joint = model.joint("door_hinge").id
        data.qpos[model.jnt_qposadr[joint]] = -1.1
        data.eq_active[model.equality("door_latch").id] = 0
        mujoco.mj_forward(model, data)
        pair = {model.geom("door_panel").id, model.geom("door_frame_hinge").id}
        self.assertFalse(any({int(c.geom1), int(c.geom2)} == pair for c in data.contact))
        jamb = model.geom("door_frame_hinge").id
        self.assertNotEqual(model.geom_contype[jamb], 0)
        self.assertNotEqual(model.geom_conaffinity[jamb], 0)

    def test_handle_trajectory_rotates_position_and_orientation_around_measured_axis(self):
        state = self.controller.state()
        axis, pivot = state.handle_axis, state.handle_pivot
        point = state.handle_position
        initial = quaternion(Rotation.from_euler("xyz", [-0.7, 0.2, 0.4]))
        angle = 0.65
        actual_point, actual_orientation = rotate_pose_about_axis(point, initial, pivot, axis, angle)
        turn = Rotation.from_rotvec(axis * angle)
        np.testing.assert_allclose(actual_point, pivot + turn.apply(point - pivot), atol=1e-10)
        np.testing.assert_allclose(
            rotation(actual_orientation).as_matrix(), (turn * rotation(initial)).as_matrix(), atol=1e-10
        )
        self.assertGreater(np.linalg.norm(actual_point - point), 0.02)
        self.assertLess(actual_point[2], point[2])

    def test_panel_task_takeover_and_explicit_scene_reset(self):
        session = DeploymentSession(build_parser().parse_args(["--headless"]))

        class PanelStub:
            requests = deque()
            keys = set()

            def sync_manual(self, command, height):
                self.last_command = command.copy()

        panel = PanelStub()
        session.data.time = 5.0
        panel.requests.append(("task", "flat"))
        consume_panel_requests(panel, session)
        self.assertFalse(session.planner.active)
        panel.requests.append(("mode", "auto"))
        panel.requests.append(("task", "flat"))
        consume_panel_requests(panel, session)
        self.assertTrue(session.planner.active)
        self.assertEqual(session.mode, "auto")
        panel.requests.append(("stop", None))
        consume_panel_requests(panel, session)
        self.assertFalse(session.planner.active)
        self.assertEqual(session.mode, "manual")
        panel.requests.append(("reset", "pick"))
        consume_panel_requests(panel, session)
        self.assertFalse(session.ready)
        self.assertEqual(session.spawn, "pick")
        np.testing.assert_allclose(session.controller.state().base_position, session.cfg["spawns"]["pick"][:3])

    def test_startup_uses_original_zero_state_command_and_history(self):
        c = self.controller
        np.testing.assert_array_equal(c.data.qpos[c.qadr], np.zeros(18))
        np.testing.assert_array_equal(c.data.qpos[c.fq], [0.0, 0.0])
        expected = np.r_[0.0, 0.0, 0.0, 0.5, 0.0, 0.4, np.cos(np.arctan(0.1) / 2), 0.0, np.sin(np.arctan(0.1) / 2), 0.0]
        np.testing.assert_allclose(c.command, expected, atol=1e-12)
        c.update(c.command.copy(), 0.02, -2.98)
        np.testing.assert_array_equal(c.action, np.zeros(18))
        np.testing.assert_array_equal(c.target, c.default)
        for history in c.history:
            np.testing.assert_array_equal(history[:2], 0.0)
        np.testing.assert_allclose(self.model.geom_friction[self.model.geom("floor").id], [1.5, 0.5, 0.5])
        for name in ("finger1_mesh", "finger2_mesh"):
            self.assertEqual(self.model.geom_type[self.model.geom(name).id], mujoco.mjtGeom.mjGEOM_MESH)
        self.assertFalse(any(self.model.geom(i).name.endswith("_pad") for i in range(self.model.ngeom)))

    def test_manual_target_does_not_change_with_body_height(self):
        class Var:
            def __init__(self, value):
                self.value = value

            def get(self):
                return self.value

        panel = MissionPanel.__new__(MissionPanel)
        panel.cfg, panel.keys = self.cfg, set()
        panel.values = [Var(v) for v in [0.0, 0.0, 0.0, *self.cfg["home_pose"], 0.0, 0.0, 0.0]]
        panel._pose_signature = tuple(v.get() for v in panel.values[3:])
        panel._manual_pose = nominal_pose(self.cfg["home_pose"], self.cfg["mount_z_offset"])
        state = self.controller.state()
        before = panel.manual_command(state)
        state.link_position[2] += 0.2
        np.testing.assert_array_equal(before, panel.manual_command(state))

    def test_terrain_caps_override_minimum_moving_command(self):
        session = DeploymentSession(build_parser().parse_args(["--headless"]))
        ramp_before = session.cfg["navigation"]["speed_profiles"]["ramp"].copy()
        session.apply_speed_profile("flat", [0.17, 0.08, 0.10])
        session.planner.start("flat", session.controller.state(), session.controller.command)
        command = session.planner.tick(session.controller.state(), 0.02)
        self.assertLessEqual(abs(command[0]), 0.17)
        self.assertLessEqual(abs(command[1]), 0.08)
        self.assertLessEqual(abs(command[2]), 0.10)
        np.testing.assert_allclose(session.cfg["navigation"]["speed_profiles"]["ramp"], ramp_before)
        with self.assertRaises(ValueError):
            session.apply_speed_profile("ramp", [2.0, 0.1, 0.2])

    def test_gravel_entry_yaw_minimum_is_scoped_and_globally_bounded(self):
        c = self.controller
        cfg = deepcopy(self.cfg)
        planner = TaskPlanner(cfg)
        cfg["navigation"]["speed_profiles"]["gravel"][2] = 0.2
        state = c.state()
        state.base_position[:2] = [11.4, -0.9]
        state.base_quaternion[:] = quaternion(Rotation.from_euler("z", 0.0))
        planner.command = c.command.copy()
        planner.step = Step("nav", "gravel_entry", dict(cfg["routes"]["gravel"][0]), "gravel")
        planner._settling = False
        planner._navigate(state, 0.02)
        self.assertAlmostEqual(planner.command[2], 0.45)
        cfg["velocity_limits"][2] = 0.3
        planner._navigate(state, 0.02)
        self.assertAlmostEqual(planner.command[2], 0.3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
