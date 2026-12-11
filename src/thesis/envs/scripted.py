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


SCRIPTED = {"b601_pick_place": B601PickPlace}


def make_scripted(name, obs_features, action_names, fps, **kwargs):
    if name not in SCRIPTED:
        raise ValueError(f"unknown scripted expert {name!r}; known: {sorted(SCRIPTED)}")
    return SCRIPTED[name](obs_features, action_names, fps, **kwargs)
