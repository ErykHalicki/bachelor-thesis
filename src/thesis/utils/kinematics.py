"""Forward and inverse kinematics of one serial chain, read straight off a URDF.

Pure numpy, no simulator: anything that plans in Cartesian space (a scripted expert, the
agent harness) computes joint targets the same way whether the arm is simulated or real.

A chain is described in data, by an embodiment's `effectors:` entry:

    urdf: assets/rebot_urdf/urdf/ReBot_Arm_DM.urdf     # relative to the repo root
    tool_link: end_link
    base_link: null                                     # null: the URDF's root
    joints: {joint1: shoulder_pan.pos, ...}             # URDF joint -> action key, base to tool
    base_pose: {xyz: [0, 0, 0], rpy: [0, 0, 0]}         # chain base in the shared frame (rpy deg)

Joint values are degrees, the convention of every action key the B601 speaks.
"""

import xml.etree.ElementTree as ET
from functools import cache
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]


def rpy_matrix(roll, pitch, yaw):
    """Rz(yaw) @ Ry(pitch) @ Rx(roll), radians."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def matrix_rpy(rot):
    """Inverse of rpy_matrix, radians. At pitch +-90 deg roll is folded into yaw."""
    sp = -rot[2, 0]
    pitch = np.arcsin(np.clip(sp, -1.0, 1.0))
    if abs(sp) > 1 - 1e-9:
        return np.array([0.0, pitch, np.arctan2(-rot[0, 1], rot[1, 1])])
    return np.array([np.arctan2(rot[2, 1], rot[2, 2]), pitch, np.arctan2(rot[1, 0], rot[0, 0])])


FREE_DIMS = ("x", "y", "z", "roll", "pitch", "yaw")


def axis_angle(axis, angle):
    x, y, z = axis
    c, s, t = np.cos(angle), np.sin(angle), 1 - np.cos(angle)
    return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                     [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                     [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


def transform(rotation, translation):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = rotation, translation
    return T


def rotation_error(rot, target):
    """Rotation vector taking `rot` to `target`."""
    dr = target @ rot.T
    angle = np.arccos(np.clip((np.trace(dr) - 1) / 2, -1.0, 1.0))
    if angle < 1e-9:
        return np.zeros(3)
    return angle / (2 * np.sin(angle)) * np.array([dr[2, 1] - dr[1, 2], dr[0, 2] - dr[2, 0], dr[1, 0] - dr[0, 1]])


@cache
def _links(urdf):
    """child link -> its joint element, for the whole URDF."""
    return {j.find("child").get("link"): j for j in ET.parse(urdf).getroot().findall("joint")}


class Chain:
    def __init__(self, urdf, tool_link, joints, base_link=None, base_pose=None):
        self.urdf = Path(urdf) if Path(urdf).is_absolute() else REPO_ROOT / urdf
        self.tool_link = tool_link
        self.joint_map = dict(joints)
        self.base = np.eye(4) if base_pose is None else transform(
            rpy_matrix(*np.radians(base_pose.get("rpy", (0, 0, 0)))), base_pose.get("xyz", (0, 0, 0)))
        by_child = _links(str(self.urdf))
        chain, link = [], tool_link
        while link in by_child and link != base_link:
            j = by_child[link]
            o = j.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            moving = j.get("type") != "fixed"
            if moving and j.get("name") not in self.joint_map:
                raise ValueError(f"{self.urdf.name}: joint {j.get('name')} moves the chain to {tool_link} "
                                 f"but is not in the effector's `joints` map")
            limit = j.find("limit")
            axis = j.find("axis")
            chain.append((transform(rpy_matrix(*rpy), xyz),
                          np.array([float(v) for v in axis.get("xyz").split()]) if moving else None,
                          (float(limit.get("lower")), float(limit.get("upper"))) if moving else None,
                          j.get("name") if moving else None))
            link = j.find("parent").get("link")
        if base_link is not None and link != base_link:
            raise ValueError(f"{self.urdf.name}: {base_link} is not an ancestor of {tool_link}")
        self._chain = chain[::-1]
        self.joint_names = [name for *_, name in self._chain if name is not None]
        extra = set(self.joint_map) - set(self.joint_names)
        if extra:
            raise ValueError(f"effector joints {sorted(extra)} are not on the chain to {tool_link}")
        self.keys = [self.joint_map[n] for n in self.joint_names]

    @classmethod
    def from_config(cls, cfg):
        return cls(cfg["urdf"], cfg["tool_link"], cfg["joints"], cfg.get("base_link"), cfg.get("base_pose"))

    def limits(self):
        """(n, 2) lower/upper joint limits from the URDF, degrees."""
        return np.degrees([lim for _, axis, lim, _ in self._chain if axis is not None])

    def frame_points(self, q_deg):
        """(k, 3) origins of every frame along the chain for joint angles `q_deg`, from the base
        to the tool link: the arm's skeleton, in the shared frame."""
        T, q, out = self.base.copy(), iter(np.radians(np.asarray(q_deg, dtype=float))), [self.base[:3, 3].copy()]
        for origin, axis, _, _ in self._chain:
            T = T @ origin
            if axis is not None:
                T = T @ transform(axis_angle(axis, next(q)), np.zeros(3))
            out.append(T[:3, 3].copy())
        return np.array(out)

    def forward(self, q_deg):
        """4x4 pose of the tool link for joint angles `q_deg` (n,), in the shared frame."""
        T, q = self.base.copy(), iter(np.radians(np.asarray(q_deg, dtype=float)))
        for origin, axis, _, _ in self._chain:
            T = T @ origin
            if axis is not None:
                T = T @ transform(axis_angle(axis, next(q)), np.zeros(3))
        return T

    def _error(self, T, pos, rot):
        return np.concatenate([pos - T[:3, 3], rotation_error(T[:3, :3], rot)])

    def closest(self, pos, rot, seed_deg, iters=200, tol=1e-4, free=(), restarts=16, rot_weight=0.1):
        """The joint angles (deg) within the URDF's limits that bring the tool closest to `pos`
        with orientation `rot` (3x3): (joint angles in deg, position error in m, orientation
        error in rad), which is the closest it gets when the pose is out of reach.

        Bounded nonlinear least squares (scipy's trust-region reflective) from `seed_deg`, so a
        solution stays near the seed when one is there. If that misses by more than `tol` (m,
        and 10 * tol rad), it tries again from `restarts` seeds drawn uniformly within the
        limits (a fixed stream, so the same call gives the same answer) and keeps the closest.
        The orientation error counts `rot_weight` metres per radian (0.1: 1 deg ~ 1.7 mm).
        `free` names the pose dimensions left unconstrained, any of FREE_DIMS: a free x, y or z
        is not matched, and a free roll, pitch or yaw (of rpy_matrix's angles) is searched along
        with the joints, so the orientation keeps only the angles that are not free; the errors
        returned leave the free dimensions out. `iters` caps the evaluations of each solve."""
        from scipy.optimize import least_squares

        free = set(free or ())
        unknown = free - set(FREE_DIMS)
        if unknown:
            raise ValueError(f"unknown free dimensions {sorted(unknown)}; they are {list(FREE_DIMS)}")
        lo, hi = np.radians(self.limits()).T
        n = len(lo)
        pos, rot = np.asarray(pos, dtype=float), np.asarray(rot, dtype=float)
        keep = np.array([axis not in free for axis in "xyz"], dtype=float)
        angles = matrix_rpy(rot)
        spin = [i for i, name in enumerate(("roll", "pitch", "yaw")) if name in free]
        any_rot = len(spin) == 3
        extra = [] if any_rot else angles[spin]

        def errors(x):
            T = self.forward(np.degrees(x[:n]))
            dp = keep * (pos - T[:3, 3])
            if any_rot:
                return dp, np.zeros(3)
            a = angles.copy()
            a[spin] = x[n:]
            return dp, rotation_error(T[:3, :3], rpy_matrix(*a))

        def residual(x):
            dp, dr = errors(x)
            return dp if any_rot else np.concatenate([dp, rot_weight * dr])

        bounds = (np.concatenate([lo, np.full(len(extra), -np.inf)]), np.concatenate([hi, np.full(len(extra), np.inf)]))

        def solve(q):
            x = least_squares(residual, np.concatenate([np.clip(q, lo, hi), extra]), bounds=bounds,
                              method="trf", max_nfev=iters).x
            dp, dr = errors(x)
            return x[:n], float(np.linalg.norm(dp)), float(np.linalg.norm(dr))

        best = solve(np.radians(np.asarray(seed_deg, dtype=float)))
        rng = np.random.default_rng(0)
        for _ in range(restarts):
            if best[1] < tol and best[2] < 10 * tol:
                break
            q, m, r = solve(rng.uniform(lo, hi))
            if m + rot_weight * r < best[1] + rot_weight * best[2]:
                best = (q, m, r)
        q, m, r = best
        return np.degrees(q), m, r

    def inverse(self, pos, rot, seed_deg, iters=200, tol=1e-4):
        """Joint angles (deg) within the URDF's limits putting the tool at `pos` with
        orientation `rot` (3x3), by damped least squares from `seed_deg` (closest). Raises
        ValueError if it does not converge within `tol` (m, and 10 * tol rad)."""
        q, pos_err, rot_err = self.closest(pos, rot, seed_deg, iters, tol)
        if pos_err < tol and rot_err < 10 * tol:
            return q
        raise ValueError(f"IK did not converge to {np.round(np.asarray(pos, dtype=float), 4).tolist()} "
                         f"(residual {pos_err:.4f} m, {np.degrees(rot_err):.1f} deg)")
