"""Forward and inverse kinematics of the B601's arm, read straight off its URDF.

Pure numpy, no simulator: anything that plans in Cartesian space (a scripted expert, a
teleop mapping) computes joint targets the same way whether the arm is simulated or real.
Joint angles are the follower's `{motor}.pos` degrees, which equal the URDF's joint angles.
The tool frame is `end_link`: fingertips at its origin, fingers along its -x.
"""

import xml.etree.ElementTree as ET
from functools import cache
from pathlib import Path

import numpy as np

URDF = Path(__file__).resolve().parents[3] / "external/rebot_urdf/urdf/ReBot_Arm_DM.urdf"
JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
TOOL = "end_link"


def rpy_matrix(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle(axis, angle):
    x, y, z = axis
    c, s, t = np.cos(angle), np.sin(angle), 1 - np.cos(angle)
    return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                     [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                     [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


def _transform(rotation, translation):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rotation, translation
    return T


@cache
def _chain():
    """(origin transform, axis or None, (lower, upper) rad or None) per joint, base to tool."""
    joints = {j.find("child").get("link"): j for j in ET.parse(URDF).getroot().findall("joint")}
    chain, link = [], TOOL
    while link in joints:
        j = joints[link]
        o = j.find("origin")
        xyz = [float(v) for v in o.get("xyz", "0 0 0").split()]
        rpy = [float(v) for v in o.get("rpy", "0 0 0").split()]
        axis = j.find("axis")
        moving = j.get("type") != "fixed"
        assert not moving or j.get("name") in JOINTS, f"unexpected joint {j.get('name')} on the arm chain"
        limit = j.find("limit")
        chain.append((_transform(rpy_matrix(*rpy), xyz),
                      np.array([float(v) for v in axis.get("xyz").split()]) if moving else None,
                      (float(limit.get("lower")), float(limit.get("upper"))) if moving else None))
        link = j.find("parent").get("link")
    return chain[::-1]


def forward(q_deg, base=np.eye(4)):
    """4x4 pose of the tool frame for joint angles `q_deg` (6,), in the frame `base` maps from."""
    T, q = base.copy(), iter(np.radians(q_deg))
    for origin, axis, _ in _chain():
        T = T @ origin
        if axis is not None:
            T = T @ _transform(axis_angle(axis, next(q)), np.zeros(3))
    return T


def _error(T, pos, rot):
    dr = rot @ T[:3, :3].T
    angle = np.arccos(np.clip((np.trace(dr) - 1) / 2, -1.0, 1.0))
    if angle < 1e-9:
        w = np.zeros(3)
    else:
        w = angle / (2 * np.sin(angle)) * np.array([dr[2, 1] - dr[1, 2], dr[0, 2] - dr[2, 0], dr[1, 0] - dr[0, 1]])
    return np.concatenate([pos - T[:3, 3], w])


def limits_deg():
    """(6, 2) lower/upper joint limits from the URDF, degrees."""
    return np.degrees([lim for _, axis, lim in _chain() if axis is not None])


def inverse(pos, rot, seed_deg, base=np.eye(4), iters=200, tol=1e-4):
    """Joint angles (deg) within the URDF's limits putting the tool at `pos` with
    orientation `rot` (3x3), by damped least squares from `seed_deg`. Raises if it does not
    converge within `tol` (m, and 10 * tol rad)."""
    q = np.radians(np.asarray(seed_deg, dtype=float))
    lo, hi = np.radians(limits_deg()).T
    err = np.full(6, np.inf)
    pos, rot, eps, damping = np.asarray(pos, dtype=float), np.asarray(rot, dtype=float), 1e-6, 1e-3
    for _ in range(iters):
        err = _error(forward(np.degrees(q), base), pos, rot)
        if np.linalg.norm(err[:3]) < tol and np.linalg.norm(err[3:]) < 10 * tol:
            return np.degrees(q)
        J = np.empty((6, 6))
        for i in range(6):
            dq = q.copy()
            dq[i] += eps
            J[:, i] = (err - _error(forward(np.degrees(dq), base), pos, rot)) / eps
        q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), err), lo, hi)
    raise ValueError(f"IK did not converge to {pos} (residual {np.linalg.norm(err[:3]):.4f} m)")
