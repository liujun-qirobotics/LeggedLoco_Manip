# Copyright (c) 2026, liujun-qirobotics.
# SPDX-License-Identifier: Apache-2.0

"""Coordinate conventions used by LeggedManip Lab WBC (quaternions: wxyz)."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def rotation(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
        raise ValueError("Quaternion must be finite and nonzero")
    return Rotation.from_quat(q[[1, 2, 3, 0]])


def quaternion(r):
    q = r.as_quat()[[3, 0, 1, 2]]
    # The sampled training Euler ranges produce positive-w command quaternions.
    return q if q[0] >= 0.0 else -q


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def yaw(q):
    matrix = rotation(q).as_matrix()
    return float(np.arctan2(matrix[1, 0], matrix[0, 0]))


def blend_quaternion(a, b, fraction):
    r = rotation(a)
    return quaternion(r * Rotation.from_rotvec((r.inv() * rotation(b)).as_rotvec() * fraction))


def rotate_pose_about_axis(position, orientation, pivot, axis, angle):
    """Rotate a world-frame pose about a measured world-frame hinge line."""
    axis = np.asarray(axis, dtype=float)
    length = np.linalg.norm(axis)
    if not np.isfinite(axis).all() or length < 1e-8 or not np.isfinite(angle):
        raise ValueError("Invalid handle rotation axis or angle")
    turn = Rotation.from_rotvec(axis / length * angle)
    return pivot + turn.apply(np.asarray(position) - pivot), quaternion(turn * rotation(orientation))


def world_to_mixed(position, orientation, link_position, link_quaternion):
    """Match the actual WBC reward: local XY, world Z, local quaternion.

    Use the full link0 rotation (including body tilt), not only base yaw.
    """
    r = rotation(link_quaternion)
    local = r.inv().apply(np.asarray(position) - link_position)
    return np.r_[local[:2], position[2], quaternion(r.inv() * rotation(orientation))]


def mixed_to_world(command, link_position, link_quaternion):
    """Recover XYZ by solving local XY together with the world-height constraint."""
    r = rotation(link_quaternion)
    inverse = r.as_matrix().T
    system = np.vstack([inverse[:2], [0.0, 0.0, 1.0]])
    rhs = np.r_[command[:2] + inverse[:2] @ link_position, command[2]]
    if abs(np.linalg.det(system)) < 1e-6:
        raise ValueError("link0 is too tilted for the mixed coordinate frame")
    return np.linalg.solve(system, rhs), quaternion(r * rotation(command[3:7]))


def nominal_pose(xyz, link_height, offsets=(0.0, 0.0, 0.0)):
    """Original KeyboardController direction convention, with a fixed mount offset."""
    x, y, z = xyz
    rpy = np.array([0.0, -np.arctan2(z - link_height, np.hypot(x, y)), np.arctan2(y, x)])
    rpy = rpy + offsets
    return np.r_[xyz, quaternion(Rotation.from_euler("xyz", rpy))]
