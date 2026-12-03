"""`type: b601_genesis`: the cube scene as a lerobot Robot, a drop-in for the real
B601 follower in eval (configs/embodiment/b601_genesis.yaml).

Observations carry the follower's keys (`.pos`, `.torq`, `.vel` per motor) plus
one rendered image per configured camera, under the names the real rig records
(zed_left, wrist_cam, ...), so a policy reads the same columns it trained on.
Nothing privileged leaves the sim: no object poses, no rewards.

Time is the control loop's, not the wall clock's: each send_action advances
the sim by exactly 1/fps, however long rendering or inference took, so a slow
policy sees the world it would at the right rate, only later.

go_home() is the episode reset. The real follower ramps home and the operator
puts the scene back; here the arm is put at zero and the cube at a random spot
in the workspace, both applied on the next observation so the sim is only ever
touched from the control thread.
"""

from dataclasses import dataclass, field

import numpy as np
from lerobot.robots.config import RobotConfig
from lerobot.robots.rebot_b601_follower.config_rebot_b601_follower import RebotB601FollowerConfig
from lerobot.robots.robot import Robot

from thesis.sim.b601 import HOME, MOTORS
from thesis.sim.cube_scene import place_cube

JOINT_LIMITS = RebotB601FollowerConfig.__dataclass_fields__["joint_limits"].default_factory()


@dataclass
class SimCameraConfig:
    width: int = 640
    height: int = 480
    fov: float = 60.0
    near: float = 0.01
    pos: tuple[float, float, float] = (0.7, 0.0, 0.45)
    lookat: tuple[float, float, float] = (0.25, 0.0, 0.05)
    up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    # attach to this link (e.g. end_link): pos/lookat/up are then in its frame
    link: str | None = None


@dataclass
class SimSceneConfig:
    """The world around the arm: what is on the table, where it is randomised to, and the
    cameras that look at it from fixed places (configs/sim_scene/)."""

    views: dict[str, SimCameraConfig] = field(default_factory=dict)
    # cube: the arm on a bare floor (cube_scene); room: on a table in a furnished room (room_scene)
    world: str = "cube"
    cube_x: tuple[float, float] = (0.22, 0.34)
    cube_y: tuple[float, float] = (-0.10, 0.10)
    seed: int | None = None
    viewer: bool = False


@RobotConfig.register_subclass("b601_genesis")
@dataclass
class B601GenesisConfig(RobotConfig):
    """The robot: control rate, motor smoothing, and the cameras bolted to it (`views`, each
    with a `link`). The `scene` is swapped independently of it."""

    fps: int = 30
    steps_per_action: int = 3
    views: dict[str, SimCameraConfig] = field(default_factory=dict)
    scene: SimSceneConfig = field(default_factory=SimSceneConfig)
    # the follower smooths its goal with this time constant before the motors see it
    smoothing_time_constant_s: float = 0.02

    def __post_init__(self):
        assert all(v.link for v in self.views.values()), "robot views are mounted on a link"
        assert not any(v.link for v in self.scene.views.values()), "scene views are fixed in the world"
        assert not set(self.views) & set(self.scene.views), "a camera name is in both robot and scene"

    @property
    def all_views(self) -> dict[str, SimCameraConfig]:
        return self.scene.views | self.views


def _look_at(pos, lookat, up) -> np.ndarray:
    """4x4 camera pose (OpenGL: looks down -z, y up) from pos/lookat/up."""
    z = np.subtract(pos, lookat)
    z = z / np.linalg.norm(z)
    x = np.cross(up, z)
    x = x / np.linalg.norm(x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    T[:3, 3] = pos
    return T


class _View:
    """What the eval's camera stream needs from a camera: the latest frame."""

    def __init__(self, camera, link):
        self.camera, self.link, self.frame = camera, link, None

    def render(self):
        if self.link is not None:
            self.camera.move_to_attach()
        self.frame = np.asarray(self.camera.render(rgb=True)[0], dtype=np.uint8)
        return self.frame

    def read_latest(self):
        return self.frame


class B601Genesis(Robot):
    config_class = B601GenesisConfig
    name = "b601_genesis"

    def __init__(self, config: B601GenesisConfig):
        super().__init__(config)
        self.config = config
        self.cameras: dict[str, _View] = {}
        self.scene = None
        self.rng = np.random.default_rng(config.scene.seed)

    @property
    def observation_features(self) -> dict:
        motors = {f"{m}.{k}": float for k in ("pos", "torq", "vel") for m in MOTORS}
        return motors | {name: (v.height, v.width, 3) for name, v in self.config.all_views.items()}

    @property
    def action_features(self) -> dict:
        return {f"{m}.pos": float for m in MOTORS}

    @property
    def is_connected(self) -> bool:
        return self.scene is not None

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    def connect(self, calibrate: bool = True) -> None:
        c = self.config
        cameras = {
            name: {"res": (v.width, v.height), "fov": v.fov, "near": v.near}
            | ({} if v.link else {"pos": v.pos, "lookat": v.lookat, "up": v.up})
            for name, v in c.all_views.items()
        }
        dt = 1.0 / (c.fps * c.steps_per_action)
        if c.scene.world == "cube":
            from thesis.sim.cube_scene import build
        elif c.scene.world == "room":
            from thesis.sim.room_scene import build
        else:
            raise ValueError(f"unknown sim world {c.scene.world!r}: cube or room")
        self.scene, self.arm, self.cube, cams = build(viewer=c.scene.viewer, dt=dt, cameras=cameras)
        for name, v in c.views.items():
            cams[name].attach(self.arm.entity.get_link(v.link), _look_at(v.pos, v.lookat, v.up))
        self.cameras = {name: _View(cams[name], c.all_views[name].link) for name in c.all_views}
        self.go_home()
        self.get_observation()

    def go_home(self) -> None:
        self._reset_pending = True

    def _reset(self):
        c = self.config
        self.arm.reset(HOME)
        place_cube(self.cube, self.rng.uniform(*c.scene.cube_x), self.rng.uniform(*c.scene.cube_y), self.rng.uniform(-np.pi, np.pi))
        self.goal = self.smoothed = np.array([HOME[f"{m}.pos"] for m in MOTORS])
        self.scene.visualizer.update()
        self._reset_pending = False

    def get_observation(self) -> dict:
        if self._reset_pending:
            self._reset()
        return self.arm.get_observation() | {name: view.render() for name, view in self.cameras.items()}

    def send_action(self, action: dict) -> dict:
        self.goal = np.array([np.clip(action[f"{m}.pos"], *JOINT_LIMITS[m]) for m in MOTORS])
        alpha = min(1.0, self.scene.dt / self.config.smoothing_time_constant_s)
        for _ in range(self.config.steps_per_action):
            self.smoothed = self.smoothed + alpha * (self.goal - self.smoothed)
            self.arm.send_action({f"{m}.pos": x for m, x in zip(MOTORS, self.smoothed)})
            self.scene.step()
        return {f"{m}.pos": float(x) for m, x in zip(MOTORS, self.goal)}

    def disconnect(self) -> None:
        self.scene = None
        self.cameras = {}
