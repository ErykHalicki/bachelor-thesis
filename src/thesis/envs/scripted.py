"""Scripted experts: policies that act from privileged simulator state instead of a learned
model, for demonstrations and as reference behaviour.

A scripted expert is an actor like any other (the rollout drives it through `reset` /
`step`), and it declares what it reads in `requires`. Its privileged keys are what keep
it in simulation: a real robot provides none, so the environment contract refuses it
there before anything moves. Select one with `eval.actor: {type: scripted, name: <key of
SCRIPTED>, ...its keyword arguments}`.
"""

from functools import cache

import numpy as np

from thesis.utils.kinematics import Chain, rpy_matrix

OPEN_DEG, CLOSED_DEG = -270.0, 0.0
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll")
# end_link's x pointing straight down: a top-down grasp, fingers closing along world y
TOP_DOWN = rpy_matrix(0.0, np.pi / 2, 0.0)


@cache
def _chain():
    return Chain("assets/rebot_urdf/urdf/ReBot_Arm_DM.urdf", "end_link",
                 {f"joint{i + 1}": f"{m}.pos" for i, m in enumerate(ARM)})


def _yaw(quat_wxyz):
    w, x, y, z = quat_wxyz
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class B601PickPlace:
    """Top-down grasp of the cube, a lift, and a set-down on the place target, as eased
    joint-space moves between IK waypoints planned once, from the first frame of the
    episode. The grasp turns with the cube's yaw (modulo its 90 degree symmetry).

    Reads the arm's joints, the cube's pose and the place target, both in the arm's base
    frame. `done` turns true once the gripper has let go and backed off, and with
    `return_home` once the arm is back at its zero pose, so an episode ends in the scene a
    goal image of the solved task shows (B601Genesis renders it at home).
    """

    requires = {"observation.state", "privileged.cube_pose", "privileged.place_target"}

    def __init__(self, obs_features, action_names, fps, approach=0.10, lift=0.15, speed=1.0, settle_s=0.5,
                 return_home=True):
        self.state_names = list(obs_features["observation.state"]["names"])
        self.action_names = list(action_names)
        self.visual = {k for k in obs_features if k.startswith("observation.images.")}
        self.fps, self.approach, self.lift, self.speed, self.settle_s = float(fps), approach, lift, speed, settle_s
        self.return_home = return_home
        self.reset()

    def reset(self, hold_action=None):
        self.segments, self.t, self.done = None, 0, False

    def _ik(self, pos, yaw, seed):
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ TOP_DOWN
        return _chain().inverse(pos, rot, seed)

    def _plan(self, frame):
        state = dict(zip(self.state_names, np.asarray(frame["observation.state"], dtype=float)))
        start = np.array([state[f"{m}.pos"] for m in ARM])
        gripper = state["gripper.pos"]
        cube = np.asarray(frame["privileged.cube_pose"], dtype=float)
        x, y, z = cube[:3]
        tx, ty = np.asarray(frame["privileged.place_target"], dtype=float)[:2]
        yaw = (_yaw(cube[3:]) + np.pi / 4) % (np.pi / 2) - np.pi / 4
        # fingertips a quarter of the cube's height below its centre; the cube rests with its centre at z
        grasp_z = z / 2
        above = self._ik((x, y, z + self.approach), yaw, start)
        grasp = self._ik((x, y, grasp_z), yaw, above)
        lifted = self._ik((x, y, z + self.lift), yaw, grasp)
        over = self._ik((tx, ty, z + self.lift), yaw, lifted)
        place = self._ik((tx, ty, grasp_z + 0.005), yaw, over)
        retreat = self._ik((tx, ty, z + self.approach), yaw, place)
        waypoints = [
            (start, OPEN_DEG, 0.5), (above, OPEN_DEG, 2.0), (grasp, OPEN_DEG, 1.0), (grasp, CLOSED_DEG, 0.8),
            (lifted, CLOSED_DEG, 1.5), (over, CLOSED_DEG, 2.0), (place, CLOSED_DEG, 1.0), (place, OPEN_DEG, 0.6),
            (retreat, OPEN_DEG, 1.0),
        ]
        if self.return_home:
            waypoints.append((np.zeros(len(ARM)), CLOSED_DEG, 1.5))
        segments, prev = [], np.array([*start, gripper])
        for arm, grip, seconds in waypoints:
            goal = np.array([*arm, grip])
            segments.append((prev, goal, max(1, round(seconds / self.speed * self.fps))))
            prev = goal
        return segments

    def step(self, frame):
        if self.segments is None:
            self.segments = self._plan(frame)
        t = self.t
        self.t += 1
        for start, goal, steps in self.segments:
            if t < steps:
                w = 0.5 - 0.5 * np.cos(np.pi * (t + 1) / steps)
                return self._action(start + w * (goal - start))
            t -= steps
        self.done = t >= round(self.settle_s * self.fps)
        return self._action(self.segments[-1][1])

    def _action(self, joints):
        by_name = {f"{m}.pos": v for m, v in zip((*ARM, "gripper"), joints)}
        return np.array([by_name[n] for n in self.action_names], dtype=np.float32)

    def close(self):
        pass


CUBE = 0.04
# where a wandering or misplacing expert may take the cube, in the arm's base frame (m)
WORKSPACE_X, WORKSPACE_Y = (0.18, 0.36), (-0.18, 0.18)
PICK_MISTAKES = ("miss", "early_close", "knock")
CARRY_MISTAKES = ("drop", "wrong_place", "off_target")
FAILURES = ("give_up", "stall")


class B601Varied:
    """A closed-loop pick-and-place expert that varies how it moves, makes mistakes on
    purpose, and sometimes fails, for data whose episodes are not all clean demonstrations
    (a value function has to see what going wrong looks like). Modelled on OCBench's cube
    oracle (external/ocbench/ocbench/oracles): randomised approach heights, grasp offsets,
    tilts and curved carries, retries of a grasp that did not lift, and mistake subgoals.

    Each episode draws a mode:
      clean    no deliberate mistake (a grasp that slips is still retried)
      recover  1 or 2 mistakes, each noticed and put right from what the cube does next
      fail     a mistake left uncorrected, or a give-up or a stall partway through

    Mistakes: `miss` grasps beside the cube, `early_close` shuts the fingers above it,
    `knock` sweeps through it with the fingers open, `drop` lets go mid-carry,
    `wrong_place` sets it down somewhere else, `off_target` sets it down just off the
    target. Variation in every episode: speed, approach and lift heights, the grasp's
    yaw (any of the cube's four faces), tilt, offset and depth, how wide the fingers
    open, a carry curved through a side waypoint, hesitations, an occasional wander
    before starting, a release height, small smooth joint noise, and whether it goes home.

    It replans after every phase from the cube's pose then (privileged.cube_pose), so a
    knocked or dropped cube is picked up from where it landed. `task` says where the cube
    goes: on the target (place, color), on the target cube (stack), or dropped into the bin
    at the target (bin). `episode_info()` says what it did: the mode, the mistakes, and the
    step each phase began at.
    """

    requires = {"observation.state", "privileged.cube_pose", "privileged.place_target"}

    def __init__(self, obs_features, action_names, fps, task="place", p_clean=0.35, p_fail=0.25,
                 mistakes=None, failures=None, speed=(0.6, 1.5), max_retries=2, p_hesitate=0.15,
                 p_wander=0.15, p_home=0.85, joint_noise_deg=(0.0, 0.8), place_tolerance=0.025,
                 bin_height=0.04, bin_inner=0.12, settle_s=0.5, seed=None):
        self.state_names = list(obs_features["observation.state"]["names"])
        self.action_names = list(action_names)
        self.visual = {k for k in obs_features if k.startswith("observation.images.")}
        self.fps, self.task, self.settle_s = float(fps), task, settle_s
        self.p_clean, self.p_fail, self.max_retries = p_clean, p_fail, max_retries
        self.mistakes = dict(mistakes or {m: 1.0 for m in PICK_MISTAKES + CARRY_MISTAKES})
        self.failures = dict(failures or {"uncorrected": 2.0, "give_up": 1.0, "stall": 1.0})
        self.speed_range, self.p_hesitate, self.p_wander, self.p_home = speed, p_hesitate, p_wander, p_home
        self.noise_range, self.place_tolerance = joint_noise_deg, place_tolerance
        self.bin_height, self.bin_inner = bin_height, bin_inner
        self.rng = np.random.default_rng(seed)
        self.reset()

    # -- episode ------------------------------------------------------------------------

    def reset(self, hold_action=None):
        r = self.rng
        mode = r.choice(["clean", "recover", "fail"], p=[self.p_clean, 1 - self.p_clean - self.p_fail, self.p_fail])
        names, w = list(self.mistakes), np.array(list(self.mistakes.values()), dtype=float)
        n = {"clean": 0, "recover": int(r.integers(1, 3)), "fail": 1}[mode]
        drawn = [str(m) for m in r.choice(names, size=n, p=w / w.sum())]
        failure = None
        if mode == "fail":
            kinds, fw = list(self.failures), np.array(list(self.failures.values()), dtype=float)
            failure = str(r.choice(kinds, p=fw / fw.sum()))
        self.plan = {
            "mode": str(mode),
            # a pick mistake has to come before a carry mistake: the episode meets them in order
            "mistakes": sorted(drawn, key=lambda m: m in CARRY_MISTAKES),
            "failure": failure,
            # where a give-up or stall happens: hovering over the cube, holding it, or over the target;
            # never before the arm has moved, which would leave an episode of the arm at rest
            "fail_at": str(r.choice(["approach", "lifted", "over"])) if failure in FAILURES else None,
            "speed": float(r.uniform(*self.speed_range)),
            "noise_deg": float(r.uniform(*self.noise_range)),
            "home": bool(r.random() < self.p_home),
            "wander": bool(r.random() < self.p_wander),
        }
        self.events, self.t, self.done = [], 0, False
        self.queue, self.end, self.script, self.frame = [], None, None, None
        self.noise = np.zeros(len(ARM))

    def episode_info(self) -> dict:
        return self.plan | {"events": list(self.events)}

    def step(self, frame):
        self.frame = frame
        if self.script is None:
            state = self._state()
            self.end = np.array([*(state[f"{m}.pos"] for m in ARM), state["gripper.pos"]])
            self.script = self._episode()
        while not self.queue and self.script is not None:
            try:
                next(self.script)
            except StopIteration:
                self.script = None
                self._wait(self.settle_s)
                self.queue.append(None)
        target = self.queue.pop(0) if self.queue else None
        if target is None:
            self.done = True
            target = self.end
        self.t += 1
        theta = 1.0 / self.fps / 0.3
        self.noise += -theta * self.noise + np.sqrt(2 * theta) * self.plan["noise_deg"] * self.rng.normal(size=len(ARM))
        return self._action(np.concatenate([target[:6] + self.noise, target[6:]]))

    def _episode(self):
        p, pending, retries, failed = self.plan, list(self.plan["mistakes"]), 0, False
        uncorrected = p["failure"] == "uncorrected"
        if p["wander"]:
            yield from self._wander()
        while True:
            mistake = pending.pop(0) if pending and pending[0] in PICK_MISTAKES else None
            lifted = yield from self._pick(mistake)
            if lifted == "ended":
                return
            if lifted is None:
                self._log("unreachable")
                failed = True
                break
            if not lifted:
                retries += mistake is None
                if (mistake and uncorrected) or retries > self.max_retries:
                    self._log("abandon")
                    failed = True
                    break
                continue
            if (yield from self._maybe_fail("lifted")):
                return
            mistake = pending.pop(0) if pending and pending[0] in CARRY_MISTAKES else None
            placed = yield from self._carry(mistake)
            if placed is None:
                return
            if placed:
                break
            retries += mistake is None
            if (mistake and uncorrected) or retries > self.max_retries:
                self._log("abandon")
                failed = True
                break
        yield from self._finish(linger=failed)

    def _maybe_fail(self, where):
        """A give-up or a stall, if this episode's failure happens here: True ends it."""
        p = self.plan
        if p["fail_at"] != where or p.get("failed"):
            return False
        p["failed"] = True
        self._log(p["failure"])
        if where != "approach" and p["failure"] == "give_up" and self.rng.random() < 0.6:
            # let go of the cube where it is before giving up
            self._go(self.end[:6], OPEN_DEG, 0.4)
            self._wait(0.5)
        if p["failure"] == "stall":
            # frozen in place, as a stuck policy is until the rollout times out
            self._wait(self.rng.uniform(8.0, 25.0))
            yield
            return True
        yield from self._finish(linger=True)
        return True

    def _finish(self, linger=False):
        """Lift clear and maybe go home. After a failure the arm first lingers where it gave
        up, so the failed state stays on camera rather than the episode cutting off."""
        r = self.rng
        if linger:
            self._wait(r.uniform(2.0, 6.0))
        grip = self.end[6]
        up = self._fk_pos(self.end[:6])
        if up is not None and up[2] < 0.12:
            q = self._ik_or_none((up[0], up[1], up[2] + r.uniform(0.05, 0.10)), self._yaw_of(self.end[:6]))
            if q is not None:
                self._go(q, grip, 0.8)
        if self.plan["home"]:
            self._log("home")
            self._go(np.zeros(len(ARM)), CLOSED_DEG if r.random() < 0.7 else grip, r.uniform(1.2, 2.0))
        yield

    # -- phases -------------------------------------------------------------------------

    def _pick(self, mistake):
        """Approach, grasp and lift the cube: True if it came up, False if not, None if out of
        reach, "ended" if the episode's give-up or stall happened on the approach."""
        r = self.rng
        cube, cube_yaw = self._cube()
        z0 = cube[2]
        self._log("pick" + (f":{mistake}" if mistake else ""))
        yaw = (cube_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
        if r.random() < 0.25:
            yaw += r.choice([-1, 1]) * np.pi / 2
        yaw += r.uniform(-0.06, 0.06)
        tilt = r.uniform(0, np.radians(12)) * np.array([np.cos(a := r.uniform(-np.pi, np.pi)), np.sin(a)])
        open_deg = r.uniform(OPEN_DEG, 0.89 * OPEN_DEG)
        offset = r.uniform(0, 0.006) * self._unit()
        grasp_z = cube[2] - CUBE / 4 + r.uniform(-0.004, 0.006)
        if mistake == "miss":
            # wide of the open jaws (up to 2 x 5 cm apart) in any direction, or the cube is still caught
            offset = r.uniform(0.06, 0.08) * self._unit()
        elif mistake == "early_close":
            grasp_z = cube[2] + CUBE / 2 + r.uniform(0.01, 0.04)
        elif mistake == "knock":
            if (yield from self._knock(cube, yaw)):
                self._log("knocked")
                return False
            # no sweep reaches the cube from this side: a plain pick instead
            self._log("knock_unreachable")
        approach = cube[2] + r.uniform(0.06, 0.16)
        above = self._ik_or_none((*(cube[:2] + offset), approach), yaw, tilt)
        grasp = self._ik_or_none((*(cube[:2] + offset), grasp_z), yaw, tilt, seed=above)
        if above is None or grasp is None:
            yaw = (cube_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
            above = self._ik_or_none((*cube[:2], approach), yaw)
            grasp = self._ik_or_none((*cube[:2], cube[2] - CUBE / 4), yaw, seed=above)
            if above is None or grasp is None:
                return None
        self._go(above, open_deg, r.uniform(1.4, 2.4))
        self._hesitate()
        if self.plan["fail_at"] == "approach":
            yield
            if (yield from self._maybe_fail("approach")):
                return "ended"
        self._go(grasp, open_deg, r.uniform(0.7, 1.3))
        if r.random() < 0.3:
            self._wait(r.uniform(0.1, 0.4))
        self._go(grasp, CLOSED_DEG, r.uniform(0.6, 1.0))
        self._wait(r.uniform(0.0, 0.3))
        lift = self._ik_or_none((*(cube[:2] + offset), z0 + r.uniform(0.08, 0.18)), yaw, tilt * 0.5, seed=grasp)
        self._go(lift if lift is not None else above, CLOSED_DEG, r.uniform(1.0, 1.8))
        yield
        lifted = bool(self._cube()[0][2] > z0 + 0.03)
        if not lifted:
            self._log("not_lifted")
            # open where it is, and look again once the cube has settled
            self._go(self.end[:6], open_deg, 0.5)
            yield
        return lifted

    def _knock(self, cube, yaw):
        """Sweep the open fingers through the cube at its height, pushing it aside: False,
        without moving, when the sweep is out of reach."""
        r = self.rng
        d = self._unit()
        start = (*(cube[:2] + 0.06 * d), CUBE / 2)
        through = (*(cube[:2] - r.uniform(0.0, 0.02) * d), CUBE / 2)
        q_above = self._ik_or_none((start[0], start[1], 0.10), yaw)
        q_start = self._ik_or_none(start, yaw, seed=q_above)
        q_through = self._ik_or_none(through, yaw, seed=q_start)
        if q_above is None or q_start is None or q_through is None:
            return False
        self._go(q_above, OPEN_DEG, r.uniform(1.2, 2.0))
        self._go(q_start, OPEN_DEG, r.uniform(0.6, 1.0))
        self._go(q_through, OPEN_DEG, r.uniform(0.3, 0.6))
        self._go(q_above, OPEN_DEG, 0.8)
        yield
        return True

    def _carry(self, mistake):
        """Carry the lifted cube and set it down: True on the target, False elsewhere, None
        when the episode ended here (a give-up or stall over the target)."""
        r = self.rng
        cube, _ = self._cube()
        yaw = self._yaw_of(self.end[:6])
        target = self._target()
        dest = target.copy()
        self._log("carry" + (f":{mistake}" if mistake else ""))
        if mistake == "wrong_place":
            clearance = 0.13 if self.task == "bin" else 0.09
            dest[:2] = self._random_xy(away_from=[target[:2]], clearance=clearance)
            dest[2] = CUBE / 2
        elif mistake == "off_target":
            dest[:2] += r.uniform(0.04, 0.07) * self._unit()
        else:
            dest[:2] += r.uniform(0, 0.008 if self.task == "bin" else 0.012) * self._unit()
        # the cube's centre over the destination: high enough to clear the bin's rim or the
        # bottom cube, lowered until the arm reaches it
        low = max(dest[2], CUBE / 2) + (self.bin_height + 0.03 if self.task == "bin" else 0.04)
        carry_z, over = max(low, cube[2] - r.uniform(0.0, 0.05)), None
        for z in np.linspace(carry_z, low, 4):
            if (over := self._ik_or_none((*dest[:2], z), yaw)) is not None:
                carry_z = z
                break
        if over is None:
            self._log("unreachable")
            yield from self._finish()
            return None
        via = None
        if r.random() < 0.5:
            mid = 0.5 * (cube[:2] + dest[:2])
            side = np.array([-(dest[1] - cube[1]), dest[0] - cube[0]])
            side = side / (np.linalg.norm(side) + 1e-9)
            p = np.clip(mid + r.choice([-1, 1]) * r.uniform(0.03, 0.10) * side, *np.array([WORKSPACE_X, WORKSPACE_Y]).T)
            via = self._ik_or_none((*p, carry_z + r.uniform(0.0, 0.05)), yaw + r.uniform(-0.3, 0.3))
        seconds = r.uniform(1.5, 2.6)
        if mistake == "drop":
            # let go partway along the carry
            path = [via, over] if via is not None else [over]
            self._go_through(path, CLOSED_DEG, seconds * 0.6, stop=r.uniform(0.3, 0.7))
            self._go(self.end[:6], OPEN_DEG, 0.3)
            self._wait(r.uniform(0.3, 0.8))
            yield
            self._log("dropped")
            return False
        self._go_through([via, over] if via is not None else [over], CLOSED_DEG, seconds)
        self._hesitate()
        yield
        if (yield from self._maybe_fail("over")):
            return None
        if self.task == "bin":
            release_z = self.bin_height + CUBE / 2 + r.uniform(0.01, 0.03) - CUBE / 4
        else:
            release_z = dest[2] - CUBE / 4 + 0.004 + (r.uniform(0.0, 0.02) if r.random() < 0.3 else 0.0)
        place = self._ik_or_none((*dest[:2], release_z), yaw, seed=over)
        if place is not None:
            self._go(place, CLOSED_DEG, r.uniform(0.8, 1.4))
        open_deg = r.uniform(OPEN_DEG, 0.89 * OPEN_DEG)
        self._go(self.end[:6], open_deg, r.uniform(0.4, 0.8))
        retreat = self._ik_or_none((*dest[:2], dest[2] + r.uniform(0.06, 0.12)), yaw, seed=place)
        if retreat is not None:
            self._go(retreat, open_deg, r.uniform(0.6, 1.2))
        yield
        on = self._on_target()
        self._log("placed" if on else "missed")
        return on

    def _wander(self):
        """A detour through a random point over the workspace before starting."""
        r = self.rng
        self._log("wander")
        for _ in range(int(r.integers(1, 3))):
            q = self._ik_or_none((*self._random_xy(), r.uniform(0.08, 0.20)), r.uniform(-0.8, 0.8))
            if q is not None:
                self._go(q, self.end[6], r.uniform(1.0, 2.0))
                self._hesitate(always=True)
        yield

    # -- reading the scene --------------------------------------------------------------

    def _state(self):
        return dict(zip(self.state_names, np.asarray(self.frame["observation.state"], dtype=float)))

    def _cube(self):
        cube = np.asarray(self.frame["privileged.cube_pose"], dtype=float)
        return cube[:3], _yaw(cube[3:])

    def _target(self):
        t = np.asarray(self.frame["privileged.place_target"], dtype=float).copy()
        if self.task == "stack":
            t[2] = 1.5 * CUBE
        return t

    def _on_target(self):
        cube, t = self._cube()[0], self._target()
        off = np.abs(cube[:2] - t[:2])
        if self.task == "bin":
            return bool(np.all(off < self.bin_inner / 2 - 0.01) and cube[2] < self.bin_height)
        return bool(np.linalg.norm(off) < self.place_tolerance and abs(cube[2] - t[2]) < 0.01)

    def _random_xy(self, away_from=(), clearance=0.0):
        for _ in range(1000):
            p = np.array([self.rng.uniform(*WORKSPACE_X), self.rng.uniform(*WORKSPACE_Y)])
            if all(np.linalg.norm(p - np.asarray(q)) >= clearance for q in away_from):
                return p
        return p

    def _unit(self):
        a = self.rng.uniform(-np.pi, np.pi)
        return np.array([np.cos(a), np.sin(a)])

    # -- motion -------------------------------------------------------------------------

    def _ik_or_none(self, pos, yaw, tilt=(0.0, 0.0), seed=None):
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ rpy_matrix(tilt[0], tilt[1], 0.0) @ TOP_DOWN
        try:
            return _chain().inverse(pos, rot, self.end[:6] if seed is None else seed)
        except ValueError:
            return None

    def _fk_pos(self, q):
        return _chain().forward(q)[:3, 3]

    def _yaw_of(self, q):
        """The grasp yaw a top-down pose at joints `q` holds (the angle of its fingers' axis)."""
        R = _chain().forward(q)[:3, :3] @ TOP_DOWN.T
        return float(np.arctan2(R[1, 0], R[0, 0]))

    def _steps(self, seconds):
        return max(1, round(seconds / self.plan["speed"] * self.fps))

    def _go(self, arm, grip, seconds):
        self._go_through([arm], grip, seconds)

    def _go_through(self, arms, grip, seconds, stop=1.0):
        """One eased move through joint waypoints `arms` (the gripper going to `grip`), at rest
        only at its two ends: the easing runs along the joint-space path's length. `stop` < 1
        halts that fraction of the way along the path."""
        points = np.array([self.end] + [[*a, grip] for a in arms])
        lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points[:, :6], axis=0), axis=1))]
        total = lengths[-1] * stop
        n = self._steps(seconds)
        frame = points[-1].copy()
        for i in range(1, n + 1):
            w = 0.5 - 0.5 * np.cos(np.pi * i / n)
            if total < 1e-9:
                frame = points[0] + w * stop * (points[-1] - points[0])
            else:
                k = min(int(np.searchsorted(lengths, w * total, side="right")) - 1, len(points) - 2)
                u = (w * total - lengths[k]) / max(lengths[k + 1] - lengths[k], 1e-9)
                arm = points[k, :6] + u * (points[k + 1, :6] - points[k, :6])
                frame = np.array([*arm, points[0, 6] + w * (grip - points[0, 6])])
            self.queue.append(frame)
        self.end = frame.copy()

    def _wait(self, seconds):
        self.queue.extend([self.end.copy()] * self._steps(seconds))

    def _hesitate(self, always=False):
        if always or self.rng.random() < self.p_hesitate:
            self._wait(self.rng.uniform(0.2, 1.2))

    def _log(self, name):
        # the step the queued motion so far ends at: where this phase starts
        self.events.append({"step": self.t + len(self.queue), "event": name})

    def _action(self, joints):
        by_name = {f"{m}.pos": v for m, v in zip((*ARM, "gripper"), joints)}
        return np.array([by_name[n] for n in self.action_names], dtype=np.float32)

    def close(self):
        pass


SCRIPTED = {"b601_pick_place": B601PickPlace, "b601_varied": B601Varied}


def make_scripted(name, obs_features, action_names, fps, **kwargs):
    if name not in SCRIPTED:
        raise ValueError(f"unknown scripted expert {name!r}; known: {sorted(SCRIPTED)}")
    return SCRIPTED[name](obs_features, action_names, fps, **kwargs)
