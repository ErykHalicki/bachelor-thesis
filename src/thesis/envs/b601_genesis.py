"""`type: b601_genesis`: the cube scene as a lerobot Robot, a drop-in for the real
B601 follower in eval (configs/embodiment/b601_genesis.yaml).

Observations carry the follower's keys (`.pos`, `.torq`, `.vel` per motor) plus
one rendered image per configured camera, under the names the real rig records
(zed_left, wrist_cam, ...), so a policy reads the same columns it trained on.

The task (`scene.task`): `place` puts the red cube on the green square, `bin` puts it in an
open grey bin, `stack` puts it on a blue cube, and `color` puts the cube of a named colour
(drawn per episode) on the green square among other-coloured cubes. task_instruction()
says it in words for the drawn scene. What only the sim knows stays out of
the observation and is declared separately, so the environment contract
(thesis.utils.spec) can keep it from anything that will meet a real robot:
`privileged_features` (the cube's pose and the place target, in the arm's base
frame, and `privileged.goal_image.<camera>`, each camera's view of the solved
scene: the cube on the target, the arm at home; all read with
privileged_observation()) and `privileged_capabilities` (it resets its own
scene, and it judges success with task_success()).

Time is the control loop's, not the wall clock's: each send_action advances
the sim by exactly 1/fps, however long rendering or inference took, so a slow
policy sees the world it would at the right rate, only later.

episode_report() says how far an episode got, in numbers (closest the fingertips came to
the cube, how high it was lifted, how close it came to the target), which the rollout
session keeps beside each episode's score.

go_home() is the episode reset. The real follower ramps home and the operator
puts the scene back; here the arm is put at zero, the cube at a random spot in
the workspace and the place target at another, all applied on the next
observation so the sim is only ever touched from the control thread.
"""

from dataclasses import dataclass, field

import numpy as np
from lerobot.robots.config import RobotConfig
from lerobot.robots.rebot_b601_follower.config_rebot_b601_follower import RebotB601FollowerConfig
from lerobot.robots.robot import Robot

from thesis.envs.b601 import HOME, MOTORS
from thesis.envs.cube_scene import CUBE

COLORS = {"red": (0.85, 0.2, 0.2), "blue": (0.2, 0.35, 0.85), "yellow": (0.95, 0.8, 0.1),
          "purple": (0.55, 0.25, 0.7), "white": (0.92, 0.92, 0.92)}
TASKS = ("place", "bin", "stack", "color")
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
    # the place target is drawn from the same region, at least `place_clearance` from the cube
    place_x: tuple[float, float] = (0.20, 0.34)
    place_y: tuple[float, float] = (-0.15, 0.15)
    place_clearance: float = 0.10
    # success: the cube rests within this of the target, with the gripper clear of it
    place_tolerance: float = 0.03
    seed: int | None = None
    viewer: bool = False
    # place | bin | stack | color (see the module docstring)
    task: str = "place"
    # bin: inner side and wall height and thickness (m)
    bin_inner: float = 0.12
    bin_height: float = 0.04
    bin_wall: float = 0.008
    # stack: the top cube's centre within this of the bottom one's, in xy
    stack_tolerance: float = 0.02
    # color: the cubes on the table, one of them named per episode
    colors: tuple[str, ...] = ("red", "blue", "yellow")
    # Genesis backend: gpu (CUDA, or Metal on a Mac) or cpu, which is faster for one small
    # scene on a Mac (one action, 3 substeps: Metal ~99 ms)
    backend: str = "gpu"
    # render the cameras at most this often (Hz of sim time), reusing the last frames in
    # between like a slower camera; null renders on every observation
    render_fps: float | None = None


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
    state_features = {
        "privileged.cube_pose": {"dtype": "float32", "shape": (7,), "names": ["x", "y", "z", "qw", "qx", "qy", "qz"]},
        "privileged.place_target": {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
    }
    privileged_capabilities = {"privileged.reset_scene", "privileged.task_success"}

    def __init__(self, config: B601GenesisConfig):
        super().__init__(config)
        self.config = config
        self.cameras: dict[str, _View] = {}
        self.scene = None
        self.rng = np.random.default_rng(config.scene.seed)

    @property
    def privileged_features(self) -> dict:
        goals = {f"privileged.goal_image.{name}": {"dtype": "image", "shape": (v.height, v.width, 3),
                                                   "names": ["height", "width", "channels"]}
                 for name, v in self.config.all_views.items()}
        return self.state_features | goals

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

    def reseed(self, seed: int | None = None) -> None:
        """Start the scene draw over (from `seed`, default the config's), so a kept-connected
        sim scores the same scenes again."""
        self.rng = np.random.default_rng(self.config.scene.seed if seed is None else seed)

    def connect(self, calibrate: bool = True) -> None:
        c = self.config
        cameras = {
            name: {"res": (v.width, v.height), "fov": v.fov, "near": v.near}
            | ({} if v.link else {"pos": v.pos, "lookat": v.lookat, "up": v.up})
            for name, v in c.all_views.items()
        }
        dt = 1.0 / (c.fps * c.steps_per_action)
        if c.scene.world == "cube":
            from thesis.envs.cube_scene import build
        elif c.scene.world == "room":
            from thesis.envs.room_scene import build
        else:
            raise ValueError(f"unknown sim world {c.scene.world!r}: cube or room")
        if c.scene.task not in TASKS:
            raise ValueError(f"unknown scene.task {c.scene.task!r}: one of {TASKS}")
        self.scene, self.arm, self.cube, cams = build(viewer=c.scene.viewer, dt=dt, cameras=cameras, backend=c.scene.backend,
                                                      extra=self._add_target)
        for name, v in c.views.items():
            cams[name].attach(self.arm.entity.get_link(v.link), _look_at(v.pos, v.lookat, v.up))
        self.cameras = {name: _View(cams[name], c.all_views[name].link) for name in c.all_views}
        self.cubes = {"red": self.cube, **self.extra_cubes}
        self.go_home()
        self.get_observation()

    def _add_target(self, scene):
        """The task's own entities: the green square, the bin's walls, the other cubes."""
        import genesis as gs

        sc = self.config.scene
        self.target_marker, self.bin_walls, self.extra_cubes = None, [], {}
        if sc.task in ("place", "color"):
            self.target_marker = scene.add_entity(
                gs.morphs.Box(size=(0.06, 0.06, 0.001), pos=(0.3, 0.15, 0.0005), fixed=True, collision=False),
                surface=gs.surfaces.Rough(color=(0.25, 0.65, 0.3)),
            )
        if sc.task == "bin":
            for i in range(4):
                along = sc.bin_inner + 2 * sc.bin_wall
                size = (along, sc.bin_wall, sc.bin_height) if i % 2 == 0 else (sc.bin_wall, along, sc.bin_height)
                self.bin_walls.append(scene.add_entity(
                    gs.morphs.Box(size=size, pos=(0.3, 0.3 + 0.2 * i, sc.bin_height / 2), fixed=True),
                    material=gs.materials.Rigid(friction=0.8),
                    surface=gs.surfaces.Plastic(color=(0.78, 0.8, 0.82), roughness=0.5)))
        others = {"stack": ["blue"], "color": [k for k in sc.colors if k != "red"]}.get(sc.task, [])
        for i, name in enumerate(others):
            self.extra_cubes[name] = scene.add_entity(
                gs.morphs.Box(size=(CUBE,) * 3, pos=(0.1 + 0.06 * i, -0.3, CUBE / 2)),
                material=gs.materials.Rigid(rho=625.0, friction=1.5),
                surface=gs.surfaces.Plastic(color=COLORS[name], roughness=0.35))

    def _draw(self, n, x, y, clearance, taken=()):
        """n points uniform in the box x * y, each at least `clearance` from the others and from `taken`."""
        for _ in range(10_000):
            out = list(taken)
            for _ in range(n):
                p = np.array([self.rng.uniform(*x), self.rng.uniform(*y)])
                if all(np.linalg.norm(p - q) >= clearance for q in out):
                    out.append(p)
            if len(out) == len(taken) + n:
                return out[len(taken):]
        raise RuntimeError("could not place the scene's objects apart: widen the regions")

    def _set_bin(self, xy):
        sc = self.config.scene
        h = sc.bin_inner / 2 + sc.bin_wall / 2
        for wall, (dx, dy) in zip(self.bin_walls, [(0, -h), (h, 0), (0, h), (-h, 0)]):
            wall.set_pos(np.array([xy[0] + dx, xy[1] + dy, sc.bin_height / 2]))

    def _layout(self):
        """Draw the task's scene: {cube name: (x, y, yaw)} at the start and when solved, the
        object to move, and the target (the green square, the bin, or the bottom cube)."""
        sc = self.config.scene
        if sc.task == "place":
            cube = np.array([self.rng.uniform(*sc.cube_x), self.rng.uniform(*sc.cube_y)])
            while True:
                target = np.array([self.rng.uniform(*sc.place_x), self.rng.uniform(*sc.place_y)])
                if np.linalg.norm(target - cube) >= sc.place_clearance:
                    break
            self.goal_name = "red"
            start = {"red": cube}
        elif sc.task == "bin":
            (cube,) = self._draw(1, sc.cube_x, sc.cube_y, 0.0)
            (target,) = self._draw(1, sc.place_x, sc.place_y, sc.bin_inner / 2 + sc.bin_wall + 0.05, [cube])
            self.goal_name = "red"
            start = {"red": cube}
        elif sc.task == "stack":
            red, blue = self._draw(2, sc.cube_x, sc.place_y, sc.place_clearance)
            target = blue
            self.goal_name = "red"
            start = {"red": red, "blue": blue}
        else:
            cubes = self._draw(len(self.cubes), sc.cube_x, sc.place_y, 0.07)
            (target,) = self._draw(1, sc.place_x, sc.place_y, 0.08, cubes)
            names = list(self.cubes)
            self.goal_name = names[int(self.rng.integers(len(names)))]
            start = dict(zip(names, cubes))
        # drawn after the positions, so `place` draws the same scenes as before the other tasks existed
        yaws = {name: self.rng.uniform(-np.pi, np.pi) for name in start}
        solved = dict(start)
        solved[self.goal_name] = np.asarray(target)
        return {k: (*v, yaws[k]) for k, v in start.items()}, {k: (*v, yaws[k]) for k, v in solved.items()}, target

    def _place_all(self, poses):
        for name, (x, y, yaw) in poses.items():
            z = 1.5 * CUBE if (self.config.scene.task == "stack" and name == "red"
                               and np.allclose((x, y), self.target[:2])) else CUBE / 2
            self.cubes[name].set_qpos(np.array([x, y, z, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]),
                                      zero_velocity=True)

    def task_instruction(self) -> str:
        """The task in words, for the scene drawn at the last reset."""
        task = self.config.scene.task
        if task == "bin":
            return "Put the red cube in the grey bin."
        if task == "stack":
            return "Stack the red cube on top of the blue cube."
        return f"Put the {self.goal_name} cube on the green square."

    def go_home(self) -> None:
        self._reset_pending = True

    def _reset(self):
        self.arm.reset(HOME)
        start, solved, target = self._layout()
        self.obj = self.cubes[self.goal_name]
        self.target = np.array([*target, CUBE / 2])
        if self.target_marker is not None:
            self.target_marker.set_pos(np.array([*target, 0.0005]))
        if self.bin_walls:
            self._set_bin(target)
        self.goal = self.smoothed = np.array([HOME[f"{m}.pos"] for m in MOTORS])
        # the solved scene, rendered before the cubes go to their start: on the target, same yaw
        self._place_all(solved)
        self.scene.visualizer.update()
        self.goal_images = {name: view.render().copy() for name, view in self.cameras.items()}
        self._place_all(start)
        self.scene.visualizer.update()
        self._report = {"min_tcp_to_cube_m": np.inf, "max_cube_lift_m": 0.0, "min_cube_to_target_m": np.inf}
        self._reset_pending = False

    def get_observation(self) -> dict:
        if self._reset_pending:
            self._reset()
            self._frames = None
        every = self.config.scene.render_fps and self.config.fps / self.config.scene.render_fps
        if getattr(self, "_frames", None) is None or not every or self._since_render >= every:
            self._frames = {name: view.render() for name, view in self.cameras.items()}
            self._since_render = 0
        return self.arm.get_observation() | self._frames

    def privileged_observation(self) -> dict:
        """The privileged features, in the arm's base frame (the arm stands at the world origin)."""
        return {
            "privileged.cube_pose": np.concatenate([self.obj.get_pos().cpu().numpy(), self.obj.get_quat().cpu().numpy()]).astype(np.float32),
            "privileged.place_target": self.target.astype(np.float32),
        } | {f"privileged.goal_image.{name}": frame for name, frame in self.goal_images.items()}

    def _target_xy(self):
        if self.config.scene.task == "stack":
            return self.cubes["blue"].get_pos().cpu().numpy()[:2]
        return self.target[:2]

    def task_success(self) -> bool:
        """The cube is where the task wants it and the gripper has let go of it: on the
        square (place, color), inside the bin and below its rim (bin), or resting on the
        blue cube, which is still on the table (stack)."""
        sc = self.config.scene
        cube = self.obj.get_pos().cpu().numpy()
        tcp = self.arm.tcp.get_pos().cpu().numpy()
        released = tcp[2] > cube[2] + 0.03
        offset = cube[:2] - self._target_xy()
        if sc.task == "bin":
            inside = bool(np.all(np.abs(offset) < sc.bin_inner / 2 - 0.01) and cube[2] < sc.bin_height)
            return bool(inside and released)
        if sc.task == "stack":
            bottom = self.cubes["blue"].get_pos().cpu().numpy()
            return bool(np.linalg.norm(offset) < sc.stack_tolerance and abs(cube[2] - bottom[2] - CUBE) < 0.01
                        and bottom[2] < 0.75 * CUBE and released)
        return bool(np.linalg.norm(offset) < sc.place_tolerance and cube[2] < 0.75 * CUBE and released)

    def send_action(self, action: dict) -> dict:
        self.goal = np.array([np.clip(action[f"{m}.pos"], *JOINT_LIMITS[m]) for m in MOTORS])
        alpha = min(1.0, self.scene.dt / self.config.smoothing_time_constant_s)
        for _ in range(self.config.steps_per_action):
            self.smoothed = self.smoothed + alpha * (self.goal - self.smoothed)
            self.arm.send_action({f"{m}.pos": x for m, x in zip(MOTORS, self.smoothed)})
            self.scene.step()
        self._track()
        self._since_render = getattr(self, "_since_render", 0) + 1
        return {f"{m}.pos": float(x) for m, x in zip(MOTORS, self.goal)}

    def _track(self):
        cube = self.obj.get_pos().cpu().numpy()
        tcp = self.arm.tcp.get_pos().cpu().numpy()
        r = self._report
        r["min_tcp_to_cube_m"] = min(r["min_tcp_to_cube_m"], float(np.linalg.norm(tcp - cube)))
        r["max_cube_lift_m"] = max(r["max_cube_lift_m"], float(cube[2] - CUBE / 2))
        r["min_cube_to_target_m"] = min(r["min_cube_to_target_m"], float(np.linalg.norm(cube[:2] - self._target_xy())))

    def episode_report(self) -> dict:
        """How far the episode got: the closest the fingertips came to the cube, the cube's
        highest lift off the floor, and its closest and final distance to the target (m)."""
        cube = self.obj.get_pos().cpu().numpy()
        out = {k: round(v, 4) for k, v in self._report.items()}
        return out | {"task": self.config.scene.task, "object": self.goal_name,
                      "final_cube_to_target_m": round(float(np.linalg.norm(cube[:2] - self._target_xy())), 4),
                      "final_cube_z_m": round(float(cube[2]), 4)}

    def disconnect(self) -> None:
        self.scene = None
        self.cameras = {}
