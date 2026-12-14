"""The `arm` API, `show` and `done`: the handlers behind the namespace the model's code sees
(api.NAMESPACE_DOC, which this implements).

Each method here becomes a sandbox handler (`arm.<name>`, `show`, `done`): the model's code
runs in a subprocess, and a call there runs the method here, in the harness's server
thread, with whatever arguments the code passed. Anything raised comes back to the code
as a HandlerError at the call site, so every check below is also the model's error message.

Motion is joint-space: move_ee solves its straight-line step into joint waypoints (as ik_line
does) and moves through them like move_joints. A move is planned in full before anything is sent: every
waypoint is checked against the URDF joint limits, every interpolated tick's end
effector (by FK) against the workspace box, and the speed scale against (0, 1]. Only then is the
tick-by-tick target list handed to the control thread, which plays it and blocks the call
until the arm is there. A list of waypoints is one motion: the path through them is
piecewise linear in joint space, measured by the largest joint change of each segment, and
eased once over its whole length (the cosine profile the scripted expert uses,
envs/scripted.py), so the arm doesn't stop at intermediate waypoints. It takes
max(pi/2 * path length / (max_joint_speed * speed), min_move_s); the cosine's peak speed is
pi/2 times its mean, so no joint exceeds the cap. The arm then settles for `settle_s`.

Values handed back are plain Python (lists, dicts, floats), so the code can print them and
the transcript can store them; `camera()` alone returns an array, for the code to process.
"""


import numpy as np

from thesis.utils.kinematics import matrix_rpy, rpy_matrix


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


def _vector3(value, what):
    try:
        v = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{what} must be 3 numbers, got {value!r}") from err
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError(f"{what} must be 3 finite numbers, got {value!r}")
    return v


class Arm:
    """One effector of the robot, steered through the control thread.

    `effector` is the embodiment's `effectors.<name>` entry (urdf, joints, gripper,
    workspace); `opts` the `agent:` config; `cameras` the camera names the model may use.
    """

    def __init__(self, controller, chain, effector, cameras, opts, stereo=None, intrinsics=None):
        self.controller = controller
        # {left camera: (right camera, utils.stereo.Stereo)}, for arm.depth / arm.points
        self.stereo = dict(stereo or {})
        # {camera: 3x3 K}; where a camera sits relative to the arm is never known here
        self.intrinsics = {k: np.asarray(v, dtype=float) for k, v in (intrinsics or {}).items()}
        self.chain = chain
        self.keys = list(chain.keys)
        self.names = [k.removesuffix(".pos") for k in self.keys]
        gripper = effector.get("gripper") or {}
        self.gripper_key = gripper.get("key")
        self.gripper_closed = float(gripper.get("closed", 0.0))
        self.gripper_open = float(gripper.get("open", 1.0))
        box = effector.get("workspace") or {}
        self.workspace = {axis: tuple(float(b) for b in box[axis]) for axis in "xyz" if axis in box}
        self.limits_deg = chain.limits()
        self.camera_names = list(cameras)
        self.fps = controller.fps
        self.max_speed = float(opts.get("max_joint_speed_deg_s", 45.0))
        self.min_move_s = float(opts.get("min_move_s", 0.3))
        self.settle_s = float(opts.get("settle_s", 0.2))
        self.gripper_s = float(opts.get("gripper_s", 1.2))
        self.max_wait_s = float(opts.get("max_wait_s", 30.0))
        self.show_max_side = int(opts.get("show_max_side", 672))
        self.show_per_call = int(opts.get("show_per_call", 4))
        self.begin_call()

    def handlers(self):
        """The sandbox's handler table."""
        methods = ("joint_names", "cameras", "state", "limits", "velocity", "torque", "camera", "depth_cameras", "depth", "points",
                   "camera_matrix", "fk", "ik",
                   "ik_line", "move_joints", "move_ee", "set_gripper", "wait")
        return {**{f"arm.{m}": getattr(self, m) for m in methods}, "show": self.show, "done": self.done}

    def begin_episode(self):
        self.begin_call()

    def begin_call(self):
        self.shown, self.finished = [], None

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
                "rpy": [round(float(v), 2) for v in np.degrees(matrix_rpy(T[:3, :3]))]}

    def joint_names(self):
        """Joint names, in the order joint vectors use."""
        return list(self.names)

    def cameras(self):
        """Camera names, for arm.camera() and show()."""
        return list(self.camera_names)

    def state(self):
        """{"joints": {name: deg}, "gripper": 0..1 (1 open), "end_effector": pose}."""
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
        end effector must stay in), "speed_deg_s": the joint speed of a move at speed=1}."""
        return plain({"joints": {n: [round(float(a), 2), round(float(b), 2)] for n, (a, b) in zip(self.names, self.limits_deg)},
                      "workspace": {axis: list(box) for axis, box in self.workspace.items()},
                      "speed_deg_s": self.max_speed})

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
        """Latest frame of camera `name`: numpy uint8 HxWx3, for your code to process."""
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

    def points(self, name):
        """3D point per pixel, float32 HxWx3 metres in the camera's own frame (x right, y down,
        z forward), on the same grid as arm.camera(name); NaN where unknown."""
        return self._stereo(name)[1]

    def camera_matrix(self, name):
        """3x3 pinhole intrinsics K, as nested lists: a camera-frame point (x, y, z) is at
        pixel u = K[0][0] * x / z + K[0][2], v = K[1][1] * y / z + K[1][2]."""
        self._check_camera(name)
        known = [n for n in self.camera_names if n in self.intrinsics]
        if name not in self.intrinsics:
            raise ValueError(f"the intrinsics of camera {name!r} are unknown; known for: {known}")
        return plain(np.round(self.intrinsics[name], 4))

    def _check_camera(self, name):
        if name not in self.camera_names:
            raise ValueError(f"no camera {name!r}; cameras: {self.camera_names}")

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

    def _parse_pose(self, pose):
        if not isinstance(pose, dict) or "xyz" not in pose:
            raise ValueError(f'a pose is {{"xyz": [x, y, z], "rpy": [roll, pitch, yaw]}} (m, deg), got {pose!r}')
        return _vector3(pose["xyz"], "pose 'xyz'"), self._rotation(pose)

    def fk(self, q=None):
        """End effector pose {"xyz": [m], "rpy": [deg]} for joint vector q (default: the
        current joints)."""
        q = self._joints() if q is None else self._vector(q)
        return plain(self._pose(q))

    def _at_limit(self, q):
        lo, hi = self.limits_deg.T
        return [n for n, v, a, b in zip(self.names, q, lo, hi) if v - a < 1.0 or b - v < 1.0]

    def _solve(self, pos, rot, seed):
        q = self.chain.inverse(pos, rot, seed)
        residual = float(np.linalg.norm(self.chain.forward(q)[:3, 3] - pos))
        return q, residual

    def ik(self, pose, seed=None):
        """Joints reaching `pose`: {"q": [deg], "residual_m": float, "at_limit": [joint names
        within 1 deg of a limit]}. Raises if the pose is unreachable. Does not move the arm.
        `seed` (a joint vector) is where the search starts; default the current joints."""
        pos, rot = self._parse_pose(pose)
        seed = self._joints() if seed is None else self._vector(seed)
        q, residual = self._solve(pos, rot, seed)
        return plain({"q": np.round(q, 3), "residual_m": round(residual, 6), "at_limit": self._at_limit(q)})

    def ik_line(self, start, end, n=20):
        """n joint vectors (lists, deg) along the straight line from pose `start` to pose
        `end`, endpoints included: positions interpolated linearly, orientation by slerp,
        each solved seeded from the one before (the first from the current joints). Raises
        if any point is unreachable. Does not move the arm."""
        if isinstance(n, bool) or int(n) != n or n < 2:
            raise ValueError(f"n must be an integer >= 2, got {n!r}")
        p0, r0 = self._parse_pose(start)
        p1, r1 = self._parse_pose(end)
        return plain(self._line(p0, r0, p1, r1, int(n), self._joints()))

    def _line(self, p0, r0, p1, r1, n, seed):
        from scipy.spatial.transform import Rotation, Slerp

        slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([r0, r1])))
        out = []
        for i, s in enumerate(np.linspace(0.0, 1.0, n)):
            try:
                seed = self.chain.inverse(p0 + s * (p1 - p0), slerp([s]).as_matrix()[0], seed)
            except ValueError as err:
                raise ValueError(f"point {i} of {n} on the line: {err}") from None
            out.append(np.round(seed, 3))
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

    def _check_workspace(self, q, what):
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
        self.controller.execute(ticks)
        return self.state()

    def move_joints(self, q, relative=False, speed=None):
        """Move through one joint vector or a list of them (waypoints), blocking until the
        arm arrives; returns arm.state(). Vectors are lists in arm.joint_names() order or
        {name: deg} dicts (a dict may name some joints only). With relative=True every
        vector is an offset from where the arm is when the call starts. `speed` scales the
        default joint speed, in (0, 1]. Joint limits and the workspace box on the end effector
        are checked along the whole path first: a violation raises and nothing moves."""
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

    def move_ee(self, dxyz=(0.0, 0.0, 0.0), drpy=(0.0, 0.0, 0.0), frame="gripper", speed=None):
        """Step the end effector from where it is now, in a straight line by `dxyz` (m) while
        turning it by `drpy` (deg; roll, pitch, yaw about the frame's x, y, z), blocking until it
        arrives; returns arm.state(). Frame "gripper" is the gripper's own (x along the fingers
        toward their tips, y the way they close, z = x cross y) and turns with it; frame "base"
        is the base frame, the turn about the end effector point. One waypoint per cm or 5 deg."""
        if frame not in ("gripper", "base"):
            raise ValueError(f'frame must be "gripper" or "base", got {frame!r}')
        d = _vector3(dxyz, "dxyz")
        turn = rpy_matrix(*np.radians(_vector3(drpy, "drpy")))
        start = self._commanded_joints()
        T = self.chain.forward(start)
        p0, r0 = T[:3, 3], T[:3, :3]
        p1, r1 = (p0 + r0 @ d, r0 @ turn) if frame == "gripper" else (p0 + d, turn @ r0)
        angle = np.degrees(np.arccos(np.clip((np.trace(turn) - 1) / 2, -1.0, 1.0)))
        n = 1 + max(1, int(np.ceil(np.linalg.norm(d) / 0.01)), int(np.ceil(angle / 5.0)))
        return self.move_joints(self._line(p0, r0, p1, r1, n, start)[1:], speed=speed)

    def set_gripper(self, opening):
        """Open or close the gripper: 0 closed, 1 open, anything between. Blocks until done;
        returns arm.state()."""
        if isinstance(opening, bool) or not isinstance(opening, int | float | np.number) or not 0 <= float(opening) <= 1:
            raise ValueError(f"opening must be a number in [0, 1] (0 closed, 1 open), got {opening!r}")
        if self.gripper_key is None:
            raise ValueError("this arm has no gripper")
        base = self.controller.commanded()
        start = base[self.gripper_key]
        goal = self.gripper_closed + float(opening) * (self.gripper_open - self.gripper_closed)
        ticks = [{**base, self.gripper_key: float(start + w * (goal - start))}
                 for w in _ease(self._steps(self.gripper_s))]
        ticks += [ticks[-1]] * int(round(self.settle_s * self.fps))
        return self._execute(ticks)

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
        name = str(label) if label is not None else (name if crop is None else f"{name} {crop}")
        self.shown.append({"label": name, "image": downscale(image, self.show_max_side, Image)})
        return f"shown {name}"

    def done(self, success, summary=""):
        """End the episode when this call returns, saying whether the goal was reached."""
        if not isinstance(success, bool | np.bool_):
            raise ValueError(f"success must be True or False, got {success!r}")
        self.finished = (bool(success), str(summary))
        return "the episode ends when this call returns"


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
