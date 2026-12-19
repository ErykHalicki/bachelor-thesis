"""The `arm` API, `show` and `done`: the handlers behind the namespace the model's code sees
(api.NAMESPACE_DOC, which this implements).

Each method here becomes a sandbox handler (`arm.<name>`, `show`, `done`): the model's code
runs in a subprocess, and a call there runs the method here, in the harness's server
thread, with whatever arguments the code passed. Anything raised comes back to the code
as a HandlerError at the call site, so every check below is also the model's error message.

Motion is joint-space: move_ee and move_to solve their straight-line legs into joint waypoints
(as ik_line does) and move through them like move_joints. A move is planned in full before anything is sent: every
waypoint is checked against the URDF joint limits, every interpolated tick's end
effector (by FK) against the workspace box, and the speed scale against (0, 1]. Only then is the
tick-by-tick target list handed to the control thread, which plays it and blocks the call
until the commanded motion is done; the measured joints can differ from the commanded ones
under load, and every move starts from the commanded joints. A list of waypoints is one motion: the path through them is
piecewise linear in joint space, measured by the largest joint change of each segment, and
eased once over its whole length (the cosine profile the scripted expert uses,
envs/scripted.py), so the arm doesn't stop at intermediate waypoints. It takes
max(pi/2 * path length / (max_joint_speed * speed), min_move_s); the cosine's peak speed is
pi/2 times its mean, so no joint exceeds the cap. The arm then settles for `settle_s`.

Values handed back are plain Python (lists, dicts, floats), so the code can print them and
the transcript can store them; `camera()` alone returns an array, for the code to process.
"""


import numpy as np

from thesis.utils.kinematics import FREE_DIMS, matrix_rpy, rpy_matrix

FLIP = np.diag([1.0, -1.0, -1.0])  # 180 deg about the gripper's x (along the fingers)

# set_gripper waits until the gripper motor turns slower than this
HOLD_STILL_DEG_S = 20.0


def plain(value):
    """numpy scalars and arrays -> Python floats, ints, bools and lists, recursively."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _ease(steps):
    """Weights 0 < w <= 1 for `steps` ticks of an eased cosine move, ending at 1."""
    t = np.arange(1, steps + 1)
    return 0.5 - 0.5 * np.cos(np.pi * t / steps)


ROTATION_DIMS = frozenset(("roll", "pitch", "yaw"))


def _free(free):
    """`free` as a frozenset of FREE_DIMS: None, one name or a list of them, where "xyz" and
    "rpy" stand for all three."""
    if free is None:
        return frozenset()
    names = [free] if isinstance(free, str) else free
    if not isinstance(names, list | tuple | set | frozenset):
        raise ValueError(f'free must be a name or a list of them ({", ".join(FREE_DIMS)}, "xyz", "rpy"), got {free!r}')
    out = set()
    for name in names:
        group = {"xyz": ("x", "y", "z"), "rpy": tuple(ROTATION_DIMS)}.get(name, (name,))
        for g in group:
            if g not in FREE_DIMS:
                raise ValueError(f'unknown free dimension {name!r}; they are {", ".join(FREE_DIMS)}, "xyz" and "rpy"')
            out.add(g)
    if len(out) == 6:
        raise ValueError("free cannot be every dimension")
    return frozenset(out)


POSE_KEYS = frozenset(("xyz", "rpy", "approach", "closing"))


def _check_pose(pose):
    """Refuse anything but a dict with "xyz" and optionally "rpy", naming any other key, so a
    pose like {"xyz": ..., "pitch": 90} is not silently read as "keep the orientation"."""
    if not isinstance(pose, dict) or "xyz" not in pose:
        raise ValueError(f'a pose is {{"xyz": [x, y, z], "rpy": [roll, pitch, yaw]}} (m, deg), got {pose!r}')
    unknown = sorted(set(pose) - POSE_KEYS)
    if unknown:
        raise ValueError(f"a pose has only 'xyz' and 'rpy', not {unknown}: give all three angles in 'rpy' and "
                         'name the ones that may change in free, e.g. {"xyz": [...], "rpy": [0, 90, 0]}, '
                         'free=["roll", "yaw"] for the fingers pointing straight down')


def _keepout(boxes):
    """agent.keepout as [(name, lo (3,), hi (3,))]: boxes in the base frame no part of the arm may
    enter, each {name, x: [min, max], y: [...], z: [...]}."""
    out = []
    for i, box in enumerate(boxes or []):
        name = str(box.get("name") or f"no-go box {i}")
        try:
            lo, hi = np.array([[float(v) for v in box[a]] for a in "xyz"]).T
        except (KeyError, TypeError, ValueError) as err:
            raise ValueError(f"agent.keepout {name!r} needs x, y and z as [min, max] in metres: {err}") from None
        if np.any(lo >= hi):
            raise ValueError(f"agent.keepout {name!r}: each min must be below its max, got {box}")
        out.append((name, lo, hi))
    return out


def _vector3(value, what):
    try:
        v = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{what} must be 3 numbers, got {value!r}") from err
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError(f"{what} must be 3 finite numbers, got {value!r}")
    return v


# what a call may not do, while it must move the arm, until it has
LOOKS = ("arm.camera", "arm.depth", "arm.points", "arm.segment", "arm.locate", "arm.annotate", "show")

class Arm:
    """One effector of the robot, steered through the control thread.

    `effector` is the embodiment's `effectors.<name>` entry (urdf, joints, gripper,
    workspace); `opts` the `agent:` config; `cameras` the camera names the model may use.
    annotate() draws the effector from it: `approach_axis` (the tool frame's axis the fingers
    point along, default x), `gripper.width_m` (the fingertip gap fully open; without it no
    fingertips are drawn) and `gripper.close_axis` (the way the fingers close, default y).
    """

    def __init__(self, controller, chain, effector, cameras, opts, stereo=None, intrinsics=None, distortion=None,
                 segmenter=None, mounts=None):
        self.controller = controller
        # utils.segment.Segmenter or RemoteSegmenter, for arm.segment / arm.locate
        self.segmenter = segmenter
        # {left camera: (right camera, utils.stereo.Stereo)}, for arm.depth / arm.points
        self.stereo = dict(stereo or {})
        # {camera: 3x3 K} and {camera: OpenCV's five distortion coefficients} (zero if not given)
        self.intrinsics = {k: np.asarray(v, dtype=float) for k, v in (intrinsics or {}).items()}
        self.distortion = {k: np.asarray((distortion or {}).get(k, np.zeros(5)), dtype=float) for k in self.intrinsics}
        self.chain = chain
        self.keys = list(chain.keys)
        self.names = [k.removesuffix(".pos") for k in self.keys]
        gripper = effector.get("gripper") or {}
        self.gripper_key = gripper.get("key")
        self.gripper_closed = float(gripper.get("closed", 0.0))
        self.gripper_open = float(gripper.get("open", 1.0))
        self.gripper_width = float(gripper["width_m"]) if gripper.get("width_m") else None
        self.close_axis = str(gripper.get("close_axis", "y"))
        self.approach_axis = str(effector.get("approach_axis", "x"))
        for what, spec in (("approach_axis", self.approach_axis), ("gripper.close_axis", self.close_axis)):
            if spec.lstrip("-") not in ("x", "y", "z"):
                raise ValueError(f"effector {what} must be x, y or z, optionally with a leading -, got {spec!r}")
        box = effector.get("workspace") or {}
        self.workspace = {axis: tuple(float(b) for b in box[axis]) for axis in "xyz" if axis in box}
        self.keepout = _keepout(opts.get("keepout"))
        self.limits_deg = chain.limits()
        self.camera_names = list(cameras)
        self.fps = controller.fps
        self.max_speed = float(opts.get("max_joint_speed_deg_s", 45.0))
        self.min_move_s = float(opts.get("min_move_s", 0.3))
        self.settle_s = float(opts.get("settle_s", 0.2))
        self.gripper_s = float(opts.get("gripper_s", 1.2))
        self.gripper_wait_s = float(opts.get("gripper_wait_s", 1.5))
        self.gripper_max_ratio = float(opts.get("gripper_max_torque_ratio", 0.07))
        if not 0 < self.gripper_max_ratio <= 1:
            raise ValueError(f"agent.gripper_max_torque_ratio must be in (0, 1], got {self.gripper_max_ratio}")
        self.default_ratio = None
        self.max_wait_s = float(opts.get("max_wait_s", 30.0))
        self.show_max_side = int(opts.get("show_max_side", 672))
        self.show_per_call = int(opts.get("show_per_call", 4))
        self.ik_tol_m = float(opts.get("ik_tol_m", 0.03))
        self.ik_tol_deg = float(opts.get("ik_tol_deg", 15.0))
        self.poses = self._camera_poses(opts.get("camera_poses") or {})
        # {camera: 4x4 camera-to-tool}: a camera on the gripper, whose base-frame pose is the tool's
        # (forward kinematics of the measured joints) composed with its mount
        self.mounts = {k: np.asarray(v, dtype=float) for k, v in (mounts or {}).items()
                       if k in self.camera_names and k in self.intrinsics and k not in self.poses}
        self.begin_call()

    def _camera_poses(self, poses):
        """agent.camera_poses ({camera: {pose: 4x4 camera-to-base} or the 4x4 itself}, from
        calibration.py) for the cameras the model may use, checked."""
        out = {}
        for name, entry in poses.items():
            if name not in self.camera_names:
                continue
            T = np.asarray(entry.get("pose") if isinstance(entry, dict) else entry, dtype=float)
            if T.shape != (4, 4) or not np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-3):
                raise ValueError(f"agent.camera_poses.{name} must be a 4x4 rigid transform, got {T.tolist()}")
            if name not in self.intrinsics:
                raise ValueError(f"agent.camera_poses.{name} is given but the camera's intrinsics are unknown")
            out[name] = T
        return out

    def handlers(self):
        """The sandbox's handler table."""
        methods = ("joint_names", "cameras", "state", "limits", "velocity", "torque", "camera", "depth_cameras", "depth", "points",
                   "camera_matrix", "calibrated_cameras", "camera_pose", "project", "pixel_to_plane", "annotate", "segment", "locate", "fk", "ik",
                   "ik_line", "move_joints", "move_ee", "move_to", "set_gripper", "wait")
        table = {**{f"arm.{m}": getattr(self, m) for m in methods}, "show": self.show, "done": self.done}
        for name in LOOKS:
            table[name] = self._until_moved(name, table[name])
        return table

    def _until_moved(self, name, method):
        """`method` refused while the harness requires this call to move (`must_move`, the
        number of calls in a row that left the arm still) and it has not yet: show() only when
        it would read a camera, not an image the code already has."""
        def guarded(*args, **kwargs):
            view = args[0] if args else kwargs.get("view")
            if self.must_move and not self.moved and (name != "show" or isinstance(view, str)):
                raise RuntimeError(
                    f"{name} refused: the last {self.must_move} calls left the arm still, so this call must move it "
                    "(arm.move_to, arm.move_ee, arm.move_joints or arm.set_gripper) before it reads a camera. Looking "
                    "again from the same place will not sharpen the estimate: move toward the object, then look.")
            return method(*args, **kwargs)
        guarded.__doc__ = method.__doc__
        return guarded

    def begin_episode(self):
        """Every episode starts at the robot's own grip force, whatever the last one set."""
        self.begin_call()
        if self.default_ratio is not None:
            ratio = self.default_ratio
            self.controller.call(lambda robot: robot.set_gripper_torque_ratio(ratio))

    def begin_call(self):
        self.shown, self.finished, self.moved, self.must_move = [], None, False, 0

    def end_call(self):
        """(shown images [{label, image}], (success, summary) or None) of the call just run."""
        out = (self.shown, self.finished)
        self.begin_call()
        return out

    # reading

    def _observation(self):
        obs, frame = self.controller.latest_observation()
        return obs, frame

    def _joints(self, obs=None):
        obs = obs if obs is not None else self._observation()[0]
        return np.array([float(obs[k]) for k in self.keys])

    def _opening(self, value):
        span = self.gripper_open - self.gripper_closed
        return float(np.clip((float(value) - self.gripper_closed) / span, 0.0, 1.0)) if span else 0.0

    def _pose(self, q):
        T = self.chain.forward(q)
        return {"xyz": [round(float(v), 4) for v in T[:3, 3]],
                "rpy": [round(float(v), 2) for v in np.degrees(matrix_rpy(T[:3, :3]))],
                "approach": [round(float(v), 3) + 0.0 for v in T[:3, 0]],
                "closing": [round(float(v), 3) + 0.0 for v in T[:3, 1]]}

    def joint_names(self):
        """Joint names, in the order joint vectors use."""
        return list(self.names)

    def cameras(self):
        """Camera names, for arm.camera() and show()."""
        return list(self.camera_names)

    def state(self):
        """{"joints": {name: deg}, "gripper": 0..1 (0 closed, 1 open), "end_effector": pose},
        the joints as measured."""
        obs = self._observation()[0]
        q = self._joints(obs)
        gripper = self._opening(obs[self.gripper_key]) if self.gripper_key in obs else None
        return plain({
            "joints": {n: round(float(v), 2) for n, v in zip(self.names, q)},
            "gripper": None if gripper is None else round(gripper, 3) + 0.0,
            "end_effector": self._pose(q),
        })

    def limits(self):
        """{"joints": {name: [min, max] deg}, "workspace": {axis: [min, max] m} (the box the
        end effector's position must stay in; not every orientation reaches all of it),
        "speed_deg_s": the joint speed of a move at speed=1, "tol": the default [metres, degrees] a
        pose must be reached within (a move's or ik's `tol` overrides it)}."""
        return plain({"joints": {n: [round(float(a), 2), round(float(b), 2)] for n, (a, b) in zip(self.names, self.limits_deg)},
                      "workspace": {axis: list(box) for axis, box in self.workspace.items()},
                      "speed_deg_s": self.max_speed, "tol": [self.ik_tol_m, self.ik_tol_deg]})

    def _motor_values(self, suffix, what):
        obs = self._observation()[0]
        names = self.names + ([self.gripper_key.removesuffix(".pos")] if self.gripper_key else [])
        values = {n: round(float(obs[f"{n}.{suffix}"]), 3) + 0.0 for n in names if f"{n}.{suffix}" in obs}
        if not values:
            raise ValueError(f"this robot does not report joint {what}")
        return values

    def velocity(self):
        """{name: deg/s} for the joints and the gripper, as the motors report it."""
        return self._motor_values("vel", "velocity")

    def torque(self):
        """{name: N.m} for the joints and the gripper, as the motors report it."""
        return self._motor_values("torq", "torque")

    def camera(self, name):
        """Latest frame of camera `name`: numpy uint8 HxWx3 in RGB order, for your code to process."""
        self._check_camera(name)
        return np.array(self._observation()[0][name], dtype=np.uint8, copy=True)

    def depth_cameras(self):
        """Cameras arm.depth() and arm.points() work on."""
        return [n for n in self.stereo if n in self.camera_names]

    def _stereo(self, name):
        self._check_camera(name)
        if name not in self.stereo:
            raise ValueError(f"no depth for camera {name!r}; depth cameras: {self.depth_cameras()}")
        right, stereo = self.stereo[name]
        obs = self._observation()[0]
        return stereo.compute(obs[name], obs[right])

    def depth(self, name):
        """Depth in metres along the camera's optical axis, float32 HxW on the same pixel
        grid as arm.camera(name); NaN where the stereo pair has no match (mostly the
        left edge, which the right camera does not see)."""
        return self._stereo(name)[0]

    def points(self, name, frame="camera"):
        """3D point per pixel, float32 HxWx3 metres, on the same grid as arm.camera(name); NaN
        where unknown. frame="camera" is the camera's own frame (x right, y down, z forward);
        frame="base" is the arm's base frame, for a calibrated camera."""
        if frame not in ("camera", "base"):
            raise ValueError(f'frame must be "camera" or "base", got {frame!r}')
        T = self._camera_T(name) if frame == "base" else None
        points = self._stereo(name)[1]
        return points if T is None else (points @ T[:3, :3].T + T[:3, 3]).astype(np.float32)

    def camera_matrix(self, name):
        """3x3 pinhole intrinsics K, as nested lists: a camera-frame point (x, y, z) is at
        pixel u = K[0][0] * x / z + K[0][2], v = K[1][1] * y / z + K[1][2], before lens
        distortion (project and pixel_to_plane account for it)."""
        self._check_camera(name)
        known = [n for n in self.camera_names if n in self.intrinsics]
        if name not in self.intrinsics:
            raise ValueError(f"the intrinsics of camera {name!r} are unknown; known for: {known}")
        return plain(np.round(self.intrinsics[name], 4))

    def calibrated_cameras(self):
        """Cameras whose pose relative to the base is known: a fixed camera's measured, a
        gripper camera's from its mount and the arm's joints."""
        return [n for n in self.camera_names if n in self.poses or n in self.mounts]

    def _camera_T(self, name):
        self._check_camera(name)
        if name in self.poses:
            return self.poses[name]
        if name in self.mounts:
            return self.chain.forward(self._joints()) @ self.mounts[name]
        raise ValueError(f"camera {name!r} is not calibrated; calibrated cameras: {self.calibrated_cameras()}")

    def camera_pose(self, name):
        """4x4 camera-to-base transform T, as nested lists: p_base = T[:3,:3] @ p_cam + T[:3,3].
        Camera axes are x right, y down, z forward. A gripper camera's is where the gripper is
        now, so it changes with every move."""
        return plain(np.round(self._camera_T(name), 6))

    def project(self, name, xyz):
        """Pixel [u, v] of a base-frame point in camera `name` (a list of points gives a list
        of pixels), lens distortion included. The pixel may lie outside the image; a point
        behind the camera raises."""
        import cv2

        T = self._camera_T(name)
        try:
            points = np.asarray(xyz, dtype=float)
            single = points.ndim == 1
            points = points.reshape(-1, 3)
        except (TypeError, ValueError) as err:
            raise ValueError(f"xyz must be [x, y, z] or a list of them, got {xyz!r}") from err
        cam = (points - T[:3, 3]) @ T[:3, :3]
        if (cam[:, 2] <= 1e-6).any():
            raise ValueError("a point is behind the camera")
        uv, _ = cv2.projectPoints(cam, np.zeros(3), np.zeros(3), self.intrinsics[name], self.distortion[name])
        uv = uv.reshape(-1, 2)
        return plain(np.round(uv[0] if single else uv, 2))

    def pixel_to_plane(self, name, u, v, z):
        """Base-frame [x, y, z] where the ray through pixel (u, v) of camera `name` meets the
        horizontal plane at base-frame height z. Raises if the ray never does."""
        import cv2

        T = self._camera_T(name)
        x, y = cv2.undistortPoints(np.array([[[float(u), float(v)]]]), self.intrinsics[name],
                                   self.distortion[name]).reshape(2)
        ray = T[:3, :3] @ np.array([x, y, 1.0])
        if abs(ray[2]) < 1e-9 or (float(z) - T[2, 3]) / ray[2] <= 0:
            raise ValueError(f"the ray through pixel ({u}, {v}) does not meet the plane z = {z}")
        return plain(np.round(T[:3, 3] + (float(z) - T[2, 3]) / ray[2] * ray, 4))

    def _check_camera(self, name):
        if name not in self.camera_names:
            raise ValueError(f"no camera {name!r}; cameras: {self.camera_names}")

    # finding things by name

    def _segment(self, text, camera):
        """(camera, its observation, instances) of what `text` names in that camera's latest frame."""
        if self.segmenter is None:
            raise ValueError("no segmenter on this harness (agent.segment is off)")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"text must name what to find, e.g. \"red cup\", got {text!r}")
        if camera is None:
            camera = next((n for n in self.depth_cameras() if n in self.poses), self.camera_names[0])
        self._check_camera(camera)
        obs = self._observation()[0]
        return camera, obs, self.segmenter(np.asarray(obs[camera], np.uint8), text.strip())

    def segment(self, text, name=None):
        """Instances of what `text` names in camera `name`'s latest frame, best first:
        [{"score", "box": [x0, y0, x1, y1] px, "mask": HxW bool array}]. Default camera: the
        first calibrated depth camera."""
        return [{"score": round(i["score"], 3), "box": [round(v, 1) for v in i["box"]],
                 "mask": np.asarray(i["mask"], bool)} for i in self._segment(text, name)[2]]

    def locate(self, text, name=None):
        """segment() as numbers: per instance, best first, {"score", "box", "center_px": the
        mask's centroid [u, v], "pixels": its area, "xyz": base-frame median of its points,
        "top_z": its 95th-percentile height, "size": [dx, dy, dz] m, the 5th-95th percentile
        extents}. xyz, top_z and size come from the mask eroded by 2 px (depth bleeds at
        edges) and are None for a camera without calibrated depth or too few depth points."""
        import cv2

        camera, obs, found = self._segment(text, name)
        points = None
        if camera in self.stereo and camera in self.poses and found:
            right, stereo = self.stereo[camera]
            T = self.poses[camera]
            points = stereo.compute(obs[camera], obs[right])[1] @ T[:3, :3].T + T[:3, 3]
        out = []
        for inst in found:
            mask = np.asarray(inst["mask"], bool)
            vs, us = np.nonzero(mask)
            entry = {"score": round(inst["score"], 3), "box": [round(v, 1) for v in inst["box"]],
                     "center_px": [round(float(us.mean()), 1), round(float(vs.mean()), 1)] if len(us) else None,
                     "pixels": int(len(us)), "xyz": None, "top_z": None, "size": None}
            if points is not None and len(us):
                inner = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                p = points[inner if inner.sum() >= 20 else mask]
                p = p[np.isfinite(p).all(axis=1)]
                if len(p) >= 10:
                    lo, hi = np.percentile(p, [5, 95], axis=0)
                    entry.update(xyz=np.round(np.median(p, axis=0), 4), top_z=round(float(hi[2]), 4),
                                 size=np.round(hi - lo, 4))
            out.append(plain(entry))
        return out

    # kinematics

    def _vector(self, q, base=None, relative=False):
        """A joint vector (list in joint order, or {name: deg}) as an absolute array. A dict
        may name some joints only: the rest keep `base` (absolute) or change by 0 (relative)."""
        base = self._joints() if base is None else np.asarray(base, dtype=float)
        if isinstance(q, dict):
            unknown = sorted(set(q) - set(self.names))
            if unknown:
                raise ValueError(f"unknown joints {unknown}; joints: {self.names}")
            out = np.zeros(len(self.names)) if relative else base.copy()
            for name, value in q.items():
                out[self.names.index(name)] = float(value)
        else:
            try:
                out = np.asarray(q, dtype=float).reshape(-1)
            except (TypeError, ValueError) as err:
                raise ValueError(f"a joint vector must be {len(self.names)} numbers or a "
                                 f"{{name: deg}} dict, got {q!r}") from err
            if out.shape != (len(self.names),):
                raise ValueError(f"a joint vector has {len(self.names)} entries ({self.names}), "
                                 f"got {out.size}")
        if not np.isfinite(out).all():
            raise ValueError(f"joint vector has non-finite values: {q!r}")
        return base + out if relative else out

    def _rotation(self, pose):
        if "rpy" not in pose:
            raise ValueError("a pose needs 'rpy' (degrees) as well as 'xyz'")
        return rpy_matrix(*np.radians(_vector3(pose["rpy"], "pose 'rpy'")))

    def _parse_pose(self, pose, free=frozenset()):
        _check_pose(pose)
        if "rpy" not in pose and free:
            return _vector3(pose["xyz"], "pose 'xyz'"), self.chain.forward(self._commanded_joints())[:3, :3]
        return _vector3(pose["xyz"], "pose 'xyz'"), self._rotation(pose)

    def fk(self, q=None):
        """End effector pose {"xyz": [m], "rpy": [deg]} for joint vector q (default: the
        current joints)."""
        q = self._joints() if q is None else self._vector(q)
        return plain(self._pose(q))

    def _at_limit(self, q):
        lo, hi = self.limits_deg.T
        return [n for n, v, a, b in zip(self.names, q, lo, hi) if v - a < 1.0 or b - v < 1.0]

    def _tol(self, tol):
        """(metres, degrees) a pose must be reached within: `tol` is None (the harness's
        ik_tol_m and ik_tol_deg) or [metres, degrees], either of which may be None to keep
        the harness's."""
        if tol is None:
            return self.ik_tol_m, self.ik_tol_deg
        try:
            m, deg = tol
            m = self.ik_tol_m if m is None else float(m)
            deg = self.ik_tol_deg if deg is None else float(deg)
        except (TypeError, ValueError):
            raise ValueError(f"tol must be [metres, degrees] (either may be None for the default), got {tol!r}") from None
        if not (np.isfinite(m) and np.isfinite(deg) and m > 0 and deg > 0):
            raise ValueError(f"tol must be two positive numbers [metres, degrees], got {tol!r}")
        return m, deg

    def _solve(self, pos, rot, seed, free=frozenset(), restarts=16, tol=None):
        """(joints, residual m, residual deg, reached): the closest the arm gets to the pose
        from `seed`, leaving the `free` dimensions unconstrained, reached when within `tol`
        (metres, degrees; default ik_tol_m and ik_tol_deg). The solver trades position for
        orientation error at the tolerances' ratio, so a miss is spread over both as the
        reached test weighs them. A miss from `seed` is retried from `restarts` random seeds
        (Chain.closest)."""
        tol_m, tol_deg = tol or (self.ik_tol_m, self.ik_tol_deg)
        q, res_m, res_rad = self.chain.closest(pos, rot, seed, free=free, restarts=restarts,
                                               rot_weight=tol_m / np.radians(tol_deg))
        res_deg = float(np.degrees(res_rad))
        error = self._keepout_error(q, f"the pose at xyz {np.round(pos, 4).tolist()}")
        if error:
            raise ValueError(error)
        return q, res_m, res_deg, res_m <= tol_m and res_deg <= tol_deg

    def _grasp(self, pos, rot, seed, free=frozenset(), tol=None):
        """`rot`, or `rot` turned 180 deg about the fingers when only that turn of it is in
        reach: the two fingers close symmetrically, so both are the same grasp. Left as is
        when an angle is free, which the solver already searches."""
        if free & {"roll", "pitch", "yaw"}:
            return rot
        if self._solve(pos, rot, seed, free, tol=tol)[3]:
            return rot
        flipped = rot @ FLIP
        try:
            reached = self._solve(pos, flipped, seed, free, tol=tol)[3]
        except ValueError:
            return rot
        return flipped if reached else rot

    def _round(self, q):
        """Joints rounded for the wire, clipped so rounding never pushes one past a limit."""
        lo, hi = self.limits_deg.T
        return np.clip(np.round(q, 3), lo, hi)

    def _out_of_reach(self, pos, q, res_m, res_deg, free=frozenset(), tol=None):
        tol_m, tol_deg = tol or (self.ik_tol_m, self.ik_tol_deg)
        lo, hi = self.limits_deg.T
        limits = [f"{n} at its limit ({a if v - a < 1.0 else b:.1f})" for n, v, a, b in zip(self.names, q, lo, hi)
                  if v - a < 1.0 or b - v < 1.0]
        return (f"out of reach: the closest the arm gets to xyz {np.round(pos, 4).tolist()} at that orientation"
                f"{' (' + ', '.join(sorted(free)) + ' free)' if free else ''} is "
                f"{res_m * 100:.1f} cm and {res_deg:.1f} deg off" + (f", with {', '.join(limits)}" if limits else "")
                + f" (tolerance {tol_m * 100:.1f} cm and {tol_deg:.1f} deg; tol=[metres, degrees] changes it)")

    def ik(self, pose, seed=None, free=None, tol=None):
        """The closest the arm gets to `pose`: {"q": [deg], "reached": bool, "residual_m",
        "residual_deg", "at_limit": [joint names within 1 deg of a limit]}. reached is True
        within `tol` ([metres, degrees]; default ik_tol_m and ik_tol_deg); otherwise q is the
        closest pose found and at_limit says what stops it. Does not move the arm. `seed` (a
        joint vector) is where the search starts; default the current joints. `free` leaves
        pose dimensions unconstrained (as move_to's); the pose then needs "rpy" only for the
        angles that are not free. A pose out of reach whose turn by 180 deg about the fingers
        (the same two-finger grasp) is in reach is solved turned, and "flipped" is True."""
        free, tol = _free(free), self._tol(tol)
        pos, rot = self._parse_pose(pose, free)
        seed = self._joints() if seed is None else self._vector(seed)
        grasp = self._grasp(pos, rot, seed, free, tol)
        q, res_m, res_deg, reached = self._solve(pos, grasp, seed, free, tol=tol)
        return plain({"q": self._round(q), "reached": reached, "residual_m": round(res_m, 5),
                      "residual_deg": round(res_deg, 2), "at_limit": self._at_limit(q),
                      "flipped": grasp is not rot})

    def ik_line(self, start, end, n=20, free=None, tol=None):
        """n joint vectors (lists, deg) along the straight line from pose `start` to pose
        `end`, endpoints included: positions interpolated linearly, orientation by slerp,
        each solved seeded from the one before (the first from the current joints). Raises
        if any point is out of reach, saying how far and which joints are at their limits.
        Does not move the arm. `free` leaves pose dimensions unconstrained and `tol` sets how
        close each point must be (as move_to's). Either end out of reach as asked but in reach
        turned 180 deg about the fingers (the same two-finger grasp) is taken turned."""
        if isinstance(n, bool) or int(n) != n or n < 2:
            raise ValueError(f"n must be an integer >= 2, got {n!r}")
        free, tol = _free(free), self._tol(tol)
        seed = self._joints()
        p0, r0 = self._parse_pose(start, free)
        p1, r1 = self._parse_pose(end, free)
        r0, r1 = self._grasp(p0, r0, seed, free, tol), self._grasp(p1, r1, seed, free, tol)
        return plain(self._line(p0, r0, p1, r1, int(n), seed, free, tol))

    def _line(self, p0, r0, p1, r1, n, seed, free=frozenset(), tol=None):
        from scipy.spatial.transform import Rotation, Slerp

        slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([r0, r1])))
        out = []
        for i, s in enumerate(np.linspace(0.0, 1.0, n)):
            pos = p0 + s * (p1 - p0)
            # no restarts along a line: one could land on another arm configuration mid-line
            seed, res_m, res_deg, reached = self._solve(pos, slerp([s]).as_matrix()[0], seed, free, restarts=0, tol=tol)
            if not reached:
                raise ValueError(f"point {i} of {n} on the line is {self._out_of_reach(pos, seed, res_m, res_deg, free, tol)}")
            out.append(self._round(seed))
        return out

    # motion

    def _waypoints(self, q, relative):
        """One joint vector or a list of them -> list of absolute arrays."""
        if isinstance(q, np.ndarray):
            q = q.tolist()
        if isinstance(q, dict) or (isinstance(q, list | tuple) and q and not isinstance(q[0], list | tuple | dict | np.ndarray)):
            many = [q]
        elif isinstance(q, list | tuple) and q:
            many = list(q)
        else:
            raise ValueError(f"move_joints takes a joint vector or a list of them, got {q!r}")
        start = self._commanded_joints()
        out, prev = [], start
        for i, v in enumerate(many):
            try:
                target = self._vector(v, base=start if relative else prev, relative=relative)
            except ValueError as err:
                raise ValueError(f"waypoint {i}: {err}") from None
            out.append(target)
            prev = target
        return out

    def _commanded_joints(self):
        target = self.controller.commanded()
        return np.array([target[k] for k in self.keys])

    def _check_limits(self, q, i):
        lo, hi = self.limits_deg.T
        bad = [f"{n}={v:.1f} (limits {a:.1f}..{b:.1f})" for n, v, a, b in zip(self.names, q, lo, hi)
               if v < a - 1e-6 or v > b + 1e-6]
        if bad:
            raise ValueError(f"waypoint {i} is outside the joint limits: {', '.join(bad)}")

    def _keepout_hit(self, q):
        """(zone name, the arm's point inside it) for the first no-go box (agent.keepout) any part
        of the arm enters at joints `q`, or None. The arm is its skeleton (Chain.frame_points)
        sampled every 2 cm along each link."""
        if not self.keepout:
            return None
        frames = self.chain.frame_points(q)
        pts = [frames[0]]
        for a, b in zip(frames[:-1], frames[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(b - a) / 0.02)))
            pts += [a + (b - a) * (k / n) for k in range(1, n + 1)]
        pts = np.array(pts)
        for name, lo, hi in self.keepout:
            inside = np.all((pts >= lo) & (pts <= hi), axis=1)
            if inside.any():
                return name, pts[np.flatnonzero(inside)[-1]]
        return None

    def _keepout_error(self, q, what):
        hit = self._keepout_hit(q)
        if hit is not None:
            name, p = hit
            part = "the end effector" if np.allclose(p, self.chain.forward(q)[:3, 3], atol=1e-6) else "the arm"
            box = next((lo, hi) for n, lo, hi in self.keepout if n == name)
            return (f"{what}: {part} would enter the no-go zone {name!r} (x {box[0][0]:.3f}..{box[1][0]:.3f}, "
                    f"y {box[0][1]:.3f}..{box[1][1]:.3f}, z {box[0][2]:.3f}..{box[1][2]:.3f} m) at "
                    f"{np.round(p, 3).tolist()}; nothing moved")
        return None

    def _check_workspace(self, q, what):
        error = self._keepout_error(q, what)
        if error:
            raise ValueError(error)
        xyz = self.chain.forward(q)[:3, 3]
        for axis, value in zip("xyz", xyz):
            if axis in self.workspace:
                lo, hi = self.workspace[axis]
                if not lo <= value <= hi:
                    raise ValueError(f"{what}: the end effector would reach {axis}={value:.3f} m, outside the "
                                     f"workspace {axis} in [{lo}, {hi}] (end effector {np.round(xyz, 3).tolist()})")

    def _steps(self, seconds):
        return max(1, int(round(seconds * self.fps)))

    def _execute(self, ticks):
        self.moved = True
        self.controller.execute(ticks)
        return self.state()

    def move_joints(self, q, relative=False, speed=None):
        """Move through one joint vector or a list of them (waypoints), blocking until the
        commanded motion is done; returns arm.state(). Vectors are lists in arm.joint_names() order or
        {name: deg} dicts (a dict may name some joints only). With relative=True every
        vector is an offset from where the arm is when the call starts. `speed` scales the
        default joint speed, in (0, 1]. Joint limits and the workspace box on the end effector
        are checked along the whole path first: a violation raises and nothing moves. A move
        starts from the commanded joints, which the measured ones can differ from."""
        if speed is None:
            speed = 1.0
        if isinstance(speed, bool) or not isinstance(speed, int | float | np.number) or not 0 < float(speed) <= 1:
            raise ValueError(f"speed must be a number in (0, 1], got {speed!r}")
        speed = float(speed)
        waypoints = self._waypoints(q, bool(relative))
        for i, w in enumerate(waypoints):
            self._check_limits(w, i)
        base = self.controller.commanded()
        nodes = np.stack([self._commanded_joints(), *waypoints])
        lengths = np.abs(np.diff(nodes, axis=0)).max(axis=1)
        arc = np.concatenate([[0.0], np.cumsum(lengths)])
        seconds = max(np.pi / 2 * float(arc[-1]) / (self.max_speed * speed), self.min_move_s)
        ticks = []
        for w in _ease(self._steps(seconds)):
            s = w * arc[-1]
            i = min(int(np.searchsorted(arc, s, side="right")) - 1, len(lengths) - 1)
            f = (s - arc[i]) / lengths[i] if lengths[i] > 0 else 1.0
            sample = nodes[i] + f * (nodes[i + 1] - nodes[i])
            self._check_workspace(sample, f"waypoint {i}")
            ticks.append({**base, **dict(zip(self.keys, map(float, sample)))})
        ticks += [ticks[-1]] * int(round(self.settle_s * self.fps))
        return self._execute(ticks)

    def move_ee(self, dxyz=(0.0, 0.0, 0.0), drpy=(0.0, 0.0, 0.0), frame="gripper", speed=None, free=None, tol=None):
        """Step the end effector from where it was commanded to be, in a straight line by `dxyz` (m) while
        turning it by `drpy` (deg; roll, pitch, yaw about the frame's x, y, z), blocking until the
        commanded motion is done; returns arm.state(). Frame "gripper" is the gripper's own (x along the fingers
        toward their tips, y the way they close, z = x cross y) and turns with it; frame "base"
        is the base frame, the turn about the end effector point. One waypoint per cm or 5 deg.
        `free` leaves pose dimensions unconstrained along the way (as move_to's), e.g.
        move_ee([0, 0, 0.1], frame="base", free="rpy") lifts 10 cm however the gripper must turn.
        `tol` ([metres, degrees]) sets how close each point must be (as move_to's). An end
        orientation out of reach whose turn by 180 deg about the fingers is in reach (the same
        two-finger grasp) is reached turned."""
        if frame not in ("gripper", "base"):
            raise ValueError(f'frame must be "gripper" or "base", got {frame!r}')
        free, tol = _free(free), self._tol(tol)
        d = _vector3(dxyz, "dxyz")
        turn = rpy_matrix(*np.radians(_vector3(drpy, "drpy")))
        start = self._commanded_joints()
        T = self.chain.forward(start)
        p0, r0 = T[:3, 3], T[:3, :3]
        p1, r1 = (p0 + r0 @ d, r0 @ turn) if frame == "gripper" else (p0 + d, turn @ r0)
        r1 = self._grasp(p1, r1, start, free, tol)
        angle = np.degrees(np.arccos(np.clip((np.trace(r0.T @ r1) - 1) / 2, -1.0, 1.0)))
        n = 1 + max(1, int(np.ceil(np.linalg.norm(d) / 0.01)), int(np.ceil(angle / 5.0)))
        return self.move_joints(self._line(p0, r0, p1, r1, n, start, free, tol)[1:], speed=speed)

    def move_to(self, pose, path="line", approach=0.0, clearance=None, speed=None, free=None, tol=None):
        """Move the end effector to `pose` in one motion, blocking until the commanded motion is
        done; returns arm.state(). Leaving "rpy" out of the pose keeps the commanded orientation.
        The motion is a chain of legs from where the arm was commanded to be:
            lift      with `clearance` (base-frame z, m) above the start: straight up to it
            transit   to the approach start, turning to the pose's orientation; with
                      `clearance` it ends above the approach start at the clearance height (or
                      at the approach start, if that is higher)
            descent   with `clearance` above the approach start: straight down to it
            approach  with `approach` > 0 (m): the last `approach` metres, straight along the
                      fingers (the pose's gripper x axis), as a grasp arrives
        path="line" makes every leg a straight line; path="joint" moves the transit in joint
        space (often reachable where a straight line is not; the path between is not
        straight), the other legs staying straight. The whole path is solved and checked
        (joint limits, workspace box) before anything moves, and timed as one move.
        `free` names pose dimensions left unconstrained: any of "x", "y", "z", "roll", "pitch",
        "yaw" (or "xyz", "rpy" for all three), e.g. free="rpy" to reach a position however the
        gripper must turn, or free="yaw" to keep only roll and pitch. The goal is solved first
        from the current joints, the closest the arm gets with those dimensions free, and the
        legs head for that pose, still free along the way. `tol` = [metres, degrees] is how close
        the goal and every point on the way must be reached, either None for the harness's
        default (ik_tol_m, ik_tol_deg). Tighter never moves more precisely, it only refuses more.
        A goal orientation out of reach whose turn by 180 deg about the fingers is in reach (the
        same two-finger grasp, e.g. with wrist_roll at its limit) is reached turned: check the
        returned rpy."""
        if path not in ("line", "joint"):
            raise ValueError(f'path must be "line" or "joint", got {path!r}')
        if isinstance(approach, bool) or not isinstance(approach, int | float | np.number) \
                or not np.isfinite(approach) or approach < 0:
            raise ValueError(f"approach must be a distance >= 0 in metres, got {approach!r}")
        if clearance is not None and (isinstance(clearance, bool) or not isinstance(clearance, int | float | np.number)
                                      or not np.isfinite(clearance)):
            raise ValueError(f"clearance must be a base-frame height in metres or None, got {clearance!r}")
        start = self._commanded_joints()
        T = self.chain.forward(start)
        p0, r0 = T[:3, 3], T[:3, :3]
        _check_pose(pose)
        goal = _vector3(pose["xyz"], "pose 'xyz'")
        rot = r0 if pose.get("rpy") is None else self._rotation(pose)
        free, tol = _free(free), self._tol(tol)
        rot = self._grasp(goal, rot, start, free, tol)
        if free:
            q, res_m, res_deg, reached = self._solve(goal, rot, start, free, tol=tol)
            if not reached:
                raise ValueError(f"the goal is {self._out_of_reach(goal, q, res_m, res_deg, free, tol)}")
            T = self.chain.forward(q)
            goal, rot = T[:3, 3], T[:3, :3]
        pre = goal - float(approach) * rot[:, 0]
        legs = []
        if clearance is not None:
            z = float(clearance)
            if p0[2] < z:
                legs.append(("lift", np.array([p0[0], p0[1], z]), r0))
            legs.append(("transit", np.array([pre[0], pre[1], max(z, pre[2])]), rot))
            if pre[2] < z:
                legs.append(("descent", pre, rot))
        else:
            legs.append(("transit", pre, rot))
        if approach > 0:
            legs.append(("approach", goal, rot))
        waypoints, q, p, r = [], start, p0, r0
        for name, p1, r1 in legs:
            angle = np.degrees(np.arccos(np.clip((np.trace(r.T @ r1) - 1) / 2, -1.0, 1.0)))
            if np.linalg.norm(p1 - p) < 1e-6 and angle < 1e-3:
                continue
            if name == "transit" and path == "joint":
                q, res_m, res_deg, reached = self._solve(p1, r1, q, free, tol=tol)
                if not reached:
                    raise ValueError(f"the transit's end is {self._out_of_reach(p1, q, res_m, res_deg, free, tol)}")
                waypoints.append(self._round(q))
            else:
                n = 1 + max(1, int(np.ceil(np.linalg.norm(p1 - p) / 0.01)), int(np.ceil(angle / 5.0)))
                try:
                    line = self._line(p, r, p1, r1, n, q, free, tol)[1:]
                except ValueError as err:
                    raise ValueError(f"the {name} leg: {err}") from None
                waypoints += line
                q = line[-1]
            p, r = p1, r1
            if free:
                T = self.chain.forward(q)
                p, r = T[:3, 3], T[:3, :3]
        return self.move_joints(waypoints or [start], speed=speed)

    def set_gripper(self, opening, force=None):
        """Open or close the gripper: 0 closed, 1 open, anything between. `force` (0..1) is how
        hard it may squeeze, a linear share of agent.gripper_max_torque_ratio of its motor's
        peak current; None keeps the current one, and each episode starts at the robot's own.
        Blocks until the gripper has stopped (it stalls on what it grips, or reaches the
        opening), at most agent.gripper_wait_s past its move; returns arm.state()."""
        if isinstance(opening, bool) or not isinstance(opening, int | float | np.number) or not 0 <= float(opening) <= 1:
            raise ValueError(f"opening must be a number in [0, 1] (0 closed, 1 open), got {opening!r}")
        if force is not None and (isinstance(force, bool) or not isinstance(force, int | float | np.number)
                                  or not 0 <= float(force) <= 1):
            raise ValueError(f"force must be a number in [0, 1] or None, got {force!r}")
        if self.gripper_key is None:
            raise ValueError("this arm has no gripper")
        if force is not None:
            self._set_force(float(force))
        base = self.controller.commanded()
        start = base[self.gripper_key]
        goal = self.gripper_closed + float(opening) * (self.gripper_open - self.gripper_closed)
        ticks = [{**base, self.gripper_key: float(start + w * (goal - start))}
                 for w in _ease(self._steps(self.gripper_s))]
        ticks += [ticks[-1]] * int(round(self.settle_s * self.fps))
        self._execute(ticks)
        speed_key = f"{self.gripper_key.removesuffix('.pos')}.vel"
        still = 0
        for _ in range(self._steps(self.gripper_wait_s)):
            speed = self._observation()[0].get(speed_key)
            if speed is None:
                break
            still = still + 1 if abs(float(speed)) < HOLD_STILL_DEG_S else 0
            if still >= 3:
                break
            self.controller.execute([ticks[-1]])
        return self.state()

    def _set_force(self, force):
        """Set the grip force on the control thread, between ticks (a simulator is not
        thread-safe, and nothing else reaches the robot from here); the first time, remember
        the robot's own so begin_episode can put it back."""
        ratio = force * self.gripper_max_ratio

        def apply(robot):
            if not hasattr(robot, "set_gripper_torque_ratio"):
                raise ValueError("this robot's gripper has no force setting; call set_gripper without force")
            default = robot.gripper_torque_ratio()
            robot.set_gripper_torque_ratio(ratio)
            return default

        default = self.controller.call(apply)
        if self.default_ratio is None:
            self.default_ratio = float(default)

    def wait(self, seconds):
        """Hold still for `seconds` of robot time (at most the harness's cap), e.g. to let
        something settle; returns arm.state()."""
        if isinstance(seconds, bool) or not isinstance(seconds, int | float | np.number) or not seconds >= 0:
            raise ValueError(f"seconds must be a number >= 0, got {seconds!r}")
        seconds = min(float(seconds), self.max_wait_s)
        n = int(round(seconds * self.fps))
        if n:
            self.controller.execute([self.controller.commanded()] * n)
        return self.state()

    # the model's view and the episode's end

    def show(self, view, crop=None, label=None):
        """Attach an image to this call's result so you can see it: a camera name (its latest
        frame) or any image array the code made (see to_rgb). crop = [x0, y0, x1, y1] in
        pixels zooms in; `label` names it. A few per call at most. The server sends and
        records the image exactly as the model gets it."""
        from PIL import Image

        if len(self.shown) >= self.show_per_call:
            raise ValueError(f"at most {self.show_per_call} show() calls per execute_code call")
        if isinstance(view, str):
            self._check_camera(view)
            image, name = np.asarray(self._observation()[0][view], dtype=np.uint8), view
        else:
            image, name = to_rgb(view), "image"
        h, w = image.shape[:2]
        full = (w, h)
        if crop is not None:
            try:
                box = [int(round(float(c))) for c in crop]
            except (TypeError, ValueError) as err:
                raise ValueError(f"crop must be [x0, y0, x1, y1] in pixels, got {crop!r}") from err
            if len(box) != 4:
                raise ValueError(f"crop must be [x0, y0, x1, y1] in pixels, got {crop!r}")
            x0, y0, x1, y1 = box
            if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
                raise ValueError(f"crop {box} is not inside the {w}x{h} image with x0 < x1, y0 < y1")
            image, crop = image[y0:y1, x0:x1], box
        name = str(label) if label is not None else name
        if crop is not None:
            name += f", crop {crop} of {full[0]}x{full[1]}"
        sent = downscale(image, self.show_max_side, Image)
        if sent.shape[:2] != image.shape[:2]:
            name += f", scaled from {image.shape[1]}x{image.shape[0]}"
        self.shown.append({"label": name, "image": sent})
        return f"shown {name}"

    def annotate(self, name, points=None, lines=None, boxes=None, masks=None, segments=None, effector=True,
                 label=None):
        """show() camera `name`'s latest frame with things drawn on it, to check by eye. Each of
        points, lines, boxes and masks is {label: item} or a list of items (labelled p0, l0, b0,
        m0, ...), each in its own colour: points base-frame [x, y, z] (crosses); lines base-frame
        [xyz0, xyz1] (arrows from the first to the second); boxes [x0, y0, x1, y1] and masks HxW
        bool or 0/1 arrays, both on the full frame's pixels (masks as a tint and an outline);
        segments arm.segment()'s list as it is (mask, box and "#i score"). effector=True adds
        where the arm is, from its measured joints: the end effector (magenta dot), its approach
        (yellow arrow) and, for a gripper of known width, the fingertips at their opening (cyan).
        Points, lines and the effector need a calibrated camera; boxes, masks and segments work on
        any. Counts as one show(). Returns {label: [u, v], or a pair of them for a line, None out
        of view} for the points, lines and effector ("ee", "approach", "fingertips")."""
        self._check_camera(name)
        obs = self._observation()[0]
        image = np.array(obs[name], dtype=np.uint8, copy=True)
        h, w = image.shape[:2]
        pts = _labelled(points, "p", 1, lambda v, k: _vector3(v, f"point {k!r}"))
        lns = _labelled(lines, "l", 2, lambda v, k: _line(v, k))
        bxs = _labelled(boxes, "b", 1, lambda v, k: _box(v, k))
        mks = _labelled(masks, "m", 2, lambda v, k: _mask(v, k, (h, w)))
        segs = [_segment_item(s, i, (h, w)) for i, s in enumerate(segments or [])]
        own = self._effector_items(obs) if effector else {}
        taken = sorted((set(pts) & set(lns)) | ((set(pts) | set(lns)) & set(own)))
        if taken:
            raise ValueError(f"labels {taken} are used twice" + (f" (the effector draws {sorted(own)})" if own else ""))
        if pts or lns or own:
            self._camera_T(name)
        inside = lambda p, m=0.0: -m * w <= p[0] < (1 + m) * w and -m * h <= p[1] < (1 + m) * h

        def project(xyz):
            uv, front, pinhole = self._pixels(name, xyz)
            seen = [p if f and inside(p) and inside(q, 0.2) else None for p, f, q in zip(uv, front, pinhole)]
            return seen, [tuple(int(round(c)) for c in np.clip(p, -1e4, 1e4)) if f else None for p, f in zip(uv, front)]

        legend, out, colours = [], {}, iter(PALETTE * 1000)
        for k, (mask, box, text) in [*((k, (m, None, k)) for k, m in mks.items()), *segs]:
            colour, cname = next(colours)
            _draw_mask(image, mask, colour, text)
            if box is not None:
                _draw_box(image, box, colour, None)
            legend.append(f"{text} {cname}")
        for k, box in bxs.items():
            colour, cname = next(colours)
            _draw_box(image, box, colour, k)
            legend.append(f"{k} {cname}")
        items = [*((k, "line", v, next(colours)) for k, v in lns.items()),
                 *((k, "point", v, next(colours)) for k, v in pts.items()), *((k, *v) for k, v in sorted(own.items(), key=lambda kv: kv[1][0] == "point"))]
        for k, kind, xyz, (colour, cname) in items:
            seen, draw = project(xyz)
            if kind == "point":
                if seen[0] is not None:
                    _draw_point(image, draw[0], colour, None if k in own else k, dot=k in own)
                out[k] = seen[0]
            else:
                if draw[0] is not None and draw[1] is not None:
                    _draw_line(image, draw[0], draw[1], colour, None if k in own else k, arrow=k != "fingertips")
                out[k] = seen
            legend.append(f"{k} {cname}")
        missing = [k for k, v in out.items() if v is None or (isinstance(v, list) and any(p is None for p in v))]
        title = str(label) if label is not None else f"{name} annotated: " + ", ".join(legend)
        self.show(image, label=title + (f"; out of view: {', '.join(missing)}" if missing else ""))
        return plain({k: None if v is None else [None if p is None else np.round(p, 1) for p in v]
                      if isinstance(v, list) else np.round(v, 1) for k, v in out.items()})

    def _effector_items(self, obs):
        """annotate()'s effector overlay from the measured joints, as its own primitives: the end
        effector point, the approach arrow (4 cm along the configured approach axis) and, with a
        gripper width in the config, the fingertip line at the measured opening."""
        E = self.chain.forward(self._joints(obs))
        ee = E[:3, 3]
        out = {"ee": ("point", ee, EFFECTOR_COLOURS["ee"]),
               "approach": ("line", np.stack([ee, ee + 0.04 * _axis(E, self.approach_axis)]), EFFECTOR_COLOURS["approach"])}
        if self.gripper_width and self.gripper_key in obs:
            half = self.gripper_width / 2 * self._opening(obs[self.gripper_key]) * _axis(E, self.close_axis)
            out["fingertips"] = ("line", np.stack([ee + half, ee - half]), EFFECTOR_COLOURS["fingertips"])
        return out

    def _pixels(self, name, points):
        """(N x 2 pixels with lens distortion, N in-front flags, N x 2 pixels without it) of
        base-frame points in camera `name`'s full frame. The undistorted ones catch a point far
        outside the view that the distortion model folds back into the image."""
        import cv2

        T, K = self._camera_T(name), self.intrinsics[name]
        cam = (np.asarray(points, dtype=float).reshape(-1, 3) - T[:3, 3]) @ T[:3, :3]
        front = cam[:, 2] > 1e-6
        uv, pinhole = np.full((len(cam), 2), np.nan), np.full((len(cam), 2), np.nan)
        if front.any():
            uv[front] = cv2.projectPoints(cam[front], np.zeros(3), np.zeros(3), K, self.distortion[name])[0].reshape(-1, 2)
            pinhole[front] = cam[front, :2] / cam[front, 2:] * K[[0, 1], [0, 1]] + K[[0, 1], [2, 2]]
        return uv, front, pinhole

    def done(self, success, summary=""):
        """End the episode when this call returns, saying whether the goal was reached."""
        if not isinstance(success, bool | np.bool_):
            raise ValueError(f"success must be True or False, got {success!r}")
        self.finished = (bool(success), str(summary))
        return "the episode ends when this call returns"


# annotate(): colours cycled over the items drawn, and the effector overlay's own, (RGB, name)
PALETTE = [((0, 230, 0), "green"), ((255, 140, 0), "orange"), ((40, 120, 255), "blue"), ((255, 255, 255), "white"),
           ((255, 40, 40), "red"), ((150, 90, 255), "purple")]
EFFECTOR_COLOURS = {"ee": ((255, 0, 255), "magenta"), "approach": ((255, 255, 0), "yellow"),
                    "fingertips": ((0, 255, 255), "cyan")}


def mount_pose(pos, lookat, up):
    """4x4 camera-to-link transform (camera axes x right, y down, z forward) of a camera at `pos`
    looking at `lookat` with `up` roughly up in its image, all in the link's frame."""
    z = np.subtract(lookat, pos).astype(float)
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    T[:3, 3] = pos
    return T


def _axis(T, spec):
    """Column of the rotation in 4x4 `T` that an axis spec ("x", "-z", ...) names, as a base-frame vector."""
    return (-1.0 if spec.startswith("-") else 1.0) * T[:3, "xyz".index(spec[-1])]


def _depth(value):
    d = 0
    while isinstance(value, list | tuple | np.ndarray) and len(value):
        value, d = value[0], d + 1
    return d


def _labelled(value, prefix, item_depth, parse):
    """annotate()'s {label: item} or list of items (one item alone too) as {label: parsed}."""
    if value is None:
        return {}
    if isinstance(value, dict):
        items = [(str(k), v) for k, v in value.items()]
    elif isinstance(value, list | tuple | np.ndarray):
        items = list(enumerate([value] if _depth(value) == item_depth else list(value)))
        items = [(f"{prefix}{i}", v) for i, v in items]
    else:
        raise ValueError(f"expected {{label: item}} or a list of items, got {type(value).__name__}")
    return {k: parse(v, k) for k, v in items}


def _line(value, label):
    try:
        ends = list(value)
    except TypeError:
        ends = []
    if len(ends) != 2:
        raise ValueError(f"line {label!r} must be [[x, y, z], [x, y, z]], got {value!r}")
    return np.stack([_vector3(e, f"line {label!r} end") for e in ends])


def _box(value, label):
    try:
        box = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        box = np.zeros(0)
    if box.shape != (4,) or not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(f"box {label!r} must be [x0, y0, x1, y1] pixels with x0 < x1, y0 < y1, got {value!r}")
    return box


def _mask(value, label, shape):
    m = np.asarray(value)
    if m.shape != shape:
        raise ValueError(f"mask {label!r} is {'x'.join(map(str, m.shape[::-1]))}; it must be on the camera's "
                         f"full frame, {shape[1]}x{shape[0]} (W x H)")
    return m.astype(bool) if m.dtype == bool else m > 0.5


def _segment_item(value, i, shape):
    """One of arm.segment()'s instances -> (label, (mask, box, text))."""
    if not isinstance(value, dict) or "mask" not in value:
        raise ValueError(f"segments[{i}] must be one of arm.segment()'s results, {{score, box, mask}}")
    box = _box(value["box"], f"#{i}") if value.get("box") is not None else None
    score = value.get("score")
    return f"#{i}", (_mask(value["mask"], f"#{i}", shape), box, f"#{i}" + (f" {float(score):.2f}" if score is not None else ""))


def _put(image, text, org, colour):
    import cv2

    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)


def _draw_point(image, p, colour, text, dot=False):
    import cv2

    if dot:
        cv2.circle(image, p, 6, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(image, p, 5, colour, -1, cv2.LINE_AA)
    else:
        cv2.drawMarker(image, p, (0, 0, 0), cv2.MARKER_CROSS, 14, 4, cv2.LINE_AA)
        cv2.drawMarker(image, p, colour, cv2.MARKER_CROSS, 12, 2, cv2.LINE_AA)
    if text:
        _put(image, text, (p[0] + 7, p[1] - 7), colour)


def _draw_line(image, p0, p1, colour, text, arrow=True):
    import cv2

    if arrow:
        cv2.arrowedLine(image, p0, p1, (0, 0, 0), 4, cv2.LINE_AA, tipLength=0.3)
        cv2.arrowedLine(image, p0, p1, colour, 2, cv2.LINE_AA, tipLength=0.3)
    else:
        cv2.line(image, p0, p1, colour, 1, cv2.LINE_AA)
        for p in (p0, p1):
            cv2.circle(image, p, 4, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(image, p, 3, colour, -1, cv2.LINE_AA)
    if text:
        _put(image, text, (p1[0] + 7, p1[1] - 7), colour)


def _draw_box(image, box, colour, text):
    import cv2

    x0, y0, x1, y1 = (int(round(c)) for c in box)
    cv2.rectangle(image, (x0, y0), (x1, y1), (0, 0, 0), 4)
    cv2.rectangle(image, (x0, y0), (x1, y1), colour, 2)
    if text:
        _put(image, text, (x0 + 2, max(12, y0 - 5)), colour)


def _draw_mask(image, mask, colour, text):
    import cv2

    if not mask.any():
        return
    image[mask] = (0.55 * image[mask] + 0.45 * np.array(colour)).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, colour, 1, cv2.LINE_AA)
    if text:
        vs, us = np.nonzero(mask)
        _put(image, text, (int(us.min()), max(12, int(vs.min()) - 5)), colour)


def to_rgb(value):
    """An image array as uint8 HxWx3 for show(): HxW (grey), HxWx1, HxWx3 (RGB) or HxWx4
    (alpha dropped). uint8 is kept as it is and bool becomes 0/255; any other number is
    scaled from its own min (0) to max (255), with NaN and inf black."""
    try:
        a = np.asarray(value)
    except Exception as err:  # noqa: BLE001 - anything the code passes must give a clear error
        raise ValueError(f"show() takes a camera name or an image array, got {type(value).__name__}") from err
    if a.ndim == 3 and a.shape[-1] in (1, 4):
        a = a[..., 0] if a.shape[-1] == 1 else a[..., :3]
    if a.ndim not in (2, 3) or (a.ndim == 3 and a.shape[-1] != 3) or 0 in a.shape:
        raise ValueError("show() takes a camera name or an image array HxW, HxWx1, HxWx3 or HxWx4, "
                         f"got {type(value).__name__} of shape {a.shape}")
    if a.dtype == bool:
        a = a.astype(np.uint8) * 255
    elif a.dtype != np.uint8:
        if not np.issubdtype(a.dtype, np.number) or np.iscomplexobj(a):
            raise ValueError(f"show() needs a numeric or bool image, got dtype {a.dtype}")
        f = a.astype(np.float64)
        ok = np.isfinite(f)
        out = np.zeros(f.shape, np.uint8)
        if ok.any():
            lo, hi = f[ok].min(), f[ok].max()
            if hi > lo:
                out[ok] = np.round((f[ok] - lo) / (hi - lo) * 255).astype(np.uint8)
        a = out
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=-1)
    return np.ascontiguousarray(a)


def downscale(image, max_side, Image=None):
    """`image` with its longest side at most `max_side` pixels (never upscaled)."""
    if Image is None:
        from PIL import Image
    h, w = image.shape[:2]
    if max(h, w) <= max_side:
        return np.ascontiguousarray(image)
    scale = max_side / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return np.asarray(Image.fromarray(np.ascontiguousarray(image)).resize(size, Image.BILINEAR))
